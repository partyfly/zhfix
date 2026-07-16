"""L2 语法纠错：ChineseErrorCorrector4-4B（2026 ACL，NaCGEC/CSCD SOTA），
量化版经本地 ollama 推理。逐句送入，diff 出最小编辑。

模型经 RL 训练抑制过度纠正，但仍设两道防线：
- 相似度 < 0.7 或改动字符数超限 → 整句建议丢弃（视为改写）
- 与上游层（规则/拼写模型）重叠的编辑由 merge 按优先级去重
"""

import difflib
import json
import os
import pathlib
import urllib.error
import urllib.request

from .csc import load_whitelist
from .edits import Edit
from .extract import is_cjk, checkable_runs, split_sentences

_WHITELIST = pathlib.Path(__file__).parent / "whitelist.txt"

OLLAMA = os.environ.get("ZHFIX_OLLAMA", "http://127.0.0.1:11434")
MODEL = os.environ.get("ZHFIX_CGEC_MODEL",
                       "hf.co/mradermacher/ChineseErrorCorrector4-4B-GGUF:Q5_K_M")

# 官方系统提示词（TW-NLP/ChineseErrorCorrector）
SYSTEM = ("假如你是一名专业的纠错专家，请分析输入句子的语法错误类型和修改原因，"
          "并只输出纠正后的语句，错误类型如下：错别字、词语搭配错误、词性错误、语序错误、"
          "成分残缺、成分赘余、关联词使用错误、指代不明、语义逻辑不通、无误。")

MIN_RATIO = 0.70       # 纠正句与原句相似度下限，低于视为改写
MAX_CHANGED = 10       # 单句最大改动字符数
MAX_OPS = 2            # 单句最大独立改动处数——改写往往是多处小改动的组合


class CGECUnavailable(RuntimeError):
    pass


def _ollama(path: str, payload: dict | None = None, timeout: int = 120):
    url = OLLAMA + path
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data,
                                 headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def ensure_ready():
    try:
        _ollama("/api/version", timeout=3)
    except (urllib.error.URLError, OSError):
        raise CGECUnavailable("ollama 未运行：先执行 `ollama serve`")
    try:
        _ollama("/api/show", {"model": MODEL}, timeout=10)
    except urllib.error.HTTPError:
        raise CGECUnavailable(f"语法模型未下载：`ollama pull {MODEL}`")


def _correct_sentence(sent: str) -> str:
    resp = _ollama("/api/chat", {
        "model": MODEL,
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": sent}],
        "stream": False,
        "options": {"temperature": 0, "num_predict": 512},
    })
    out = resp.get("message", {}).get("content", "")
    return out.strip().split("\n")[0].strip()


def _wl_spans(sent: str, terms: set[str]) -> list[tuple[int, int]]:
    spans = []
    for t in terms:
        i = sent.find(t)
        while i >= 0:
            spans.append((i, i + len(t)))
            i = sent.find(t, i + 1)
    return spans


def _diff_edits(sent_start: int, sent: str, fixed: str,
                wl: list[tuple[int, int]] = ()) -> list[Edit]:
    sm = difflib.SequenceMatcher(None, sent, fixed, autojunk=False)
    if sm.ratio() < MIN_RATIO:
        return []
    edits, changed = [], 0
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            continue
        orig, repl = sent[i1:i2], fixed[j1:j2]
        changed += max(len(orig), len(repl))
        # 只接受动到中文的改动：标点归 L0，英文非其所长；白名单词不许碰。
        # 被过滤的改动仍计入改写信号。
        if not any(is_cjk(c) for c in orig + repl):
            continue
        if any(a < i2 + 1 and i1 < b for a, b in wl):
            continue
        if op == "insert":
            cat, msg = "漏字", f"疑似漏了「{repl}」"
        elif op == "delete":
            cat, msg = "多字", f"「{orig}」疑似多余"
        elif len(orig) == 1 and len(repl) == 1:
            cat, msg = "错字", f"「{orig}」→「{repl}」"
        else:
            cat, msg = "语法", f"「{orig}」→「{repl}」"
        edits.append(Edit(sent_start + i1, sent_start + i2, orig, repl,
                          cat, "warn", msg + "（语法模型）", "cgec", 0.85))
    if changed > MAX_CHANGED or len(edits) > MAX_OPS:
        return []  # 改动过大或过散，视为改写，整句丢弃
    return edits


def check(text: str, mask: list[bool], progress=None) -> list[Edit]:
    ensure_ready()
    edits = []
    sents = []
    for run_start, run_text in checkable_runs(text, mask):
        for sent_start, sent in split_sentences(run_start, run_text):
            s = sent.strip()
            if len(s) >= 4 and sum(is_cjk(c) for c in s) >= 4:
                lead = len(sent) - len(sent.lstrip())
                sents.append((sent_start + lead, s))
    terms = load_whitelist(_WHITELIST)
    for k, (sent_start, sent) in enumerate(sents):
        fixed = _correct_sentence(sent)
        if fixed and fixed != sent:
            edits += _diff_edits(sent_start, sent, fixed, _wl_spans(sent, terms))
        if progress:
            progress(k + 1, len(sents))
    return edits
