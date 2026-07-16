"""L3 终审：让 LLM 当裁判扫残余语病（杂糅/搭配/关联词/代词一致性/漏字多字）。

铁律：裁判不是作者。模型只能返回带原文锚点的最小编辑，服务端再做三道防线——
snippet 必须在原文唯一命中、掐掉公共前后缀取最小改动核、改动核超长即丢弃。
风格改写没有任何进入管线的通道。

后端按序探测：
1. 环境变量 ZHFIX_LLM_CMD —— 任意命令，stdin 进 prompt、stdout 出回答（可接本地模型）
2. claude CLI（Claude Code 命令行版，用已登录的订阅）
3. ANTHROPIC_API_KEY —— 直连 Anthropic API（默认 claude-sonnet-5）
"""

import json
import os
import re
import shutil
import subprocess
import urllib.request

from .edits import Edit

TIMEOUT = 180
MAX_CHARS = 12_000
MAX_CORE = 20  # 最小编辑核的长度上限，超过视为改写，丢弃

PROMPT = """你是一名严格的中文校对员，只标注语法硬伤。你不是编辑：不改风格、不润色、不优化表达。

只报以下类别（各附一例，例子仅示意判断口径）：
- 杂糅：两种句式缠在一起。例：「之所以迟到的原因，是因为堵车」
- 赘余：语义重复的成分。例：「涉及到大约30多个国家」（「大约」与「多」重复）；「项目开始在推进」（「开始」与「在」叠用）
- 搭配：动宾/主宾不搭。例：「提高了工作效率和范围」（「提高」不与「范围」搭配）
- 关联词：错配或缺失。例：「尽管天气怎么变，他都坚持晨跑」（应为「不管」）
- 残缺：缺必要成分。例：「通过这次活动，使我们增长了见识」（主语被吞掉）；「这个功能已经在手机实现了」（缺「上」）
- 代词：同段内指代同一对象的代词不一致。例：前句用「它」指公司，后句突然写「他们」
- 词序：语序颠倒
- 拼写：错别字，含英文单词拼错。例：「他在 Githbu 上开了仓库」（应为 GitHub）

绝对不报（报了即违规）：
- 同义替换：「很」→「十分」、「达到」→「取得」这类
- 口语和作者风格：「拽拽的」「稳稳地接住你」这类表达保持原样
- 断句、节奏、句子结构的调整；「更通顺」但原文不违反语法的任何改动
- 标点、全角半角、空格（另有工具处理）

判断标准：中学语文老师批改时会明确判错的才报；可改可不改的不报。

每处问题输出一个对象：
- "snippet"：从原文逐字复制的片段，含错误，尽量短但必须全文唯一
- "replacement"：修改后的片段，相比 snippet 只做最小改动
- "reason"：一句话说明错在哪
- "category"：杂糅|赘余|搭配|关联词|残缺|代词|词序|拼写

只输出 JSON 数组（全文无问题就输出 []），不要输出任何其他文字。

文章：
<<<
{text}
>>>"""


class LLMUnavailable(RuntimeError):
    pass


def _call(prompt: str) -> str:
    cmd = os.environ.get("ZHFIX_LLM_CMD")
    if cmd:
        r = subprocess.run(cmd, shell=True, input=prompt, capture_output=True,
                           text=True, timeout=TIMEOUT)
        if r.returncode != 0:
            raise RuntimeError(f"ZHFIX_LLM_CMD 失败：{r.stderr.strip()[:200]}")
        return r.stdout

    claude = shutil.which("claude")
    if claude:
        # 实测（2026-07，见 README）：opus 10/10 召回零违规，sonnet 9/10 且偶有越界
        model = os.environ.get("ZHFIX_LLM_MODEL", "opus")
        r = subprocess.run([claude, "-p", "--output-format", "json", "--model", model],
                           input=prompt, capture_output=True, text=True, timeout=TIMEOUT)
        if r.returncode != 0:
            raise RuntimeError(f"claude CLI 失败：{r.stderr.strip()[:200]}")
        try:
            return json.loads(r.stdout).get("result", "")
        except json.JSONDecodeError:
            return r.stdout

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if api_key:
        model = os.environ.get("ZHFIX_LLM_MODEL", "claude-opus-4-8")
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=json.dumps({
                "model": model, "max_tokens": 3000, "temperature": 0,
                "messages": [{"role": "user", "content": prompt}],
            }).encode(),
            headers={"x-api-key": api_key, "anthropic-version": "2023-06-01",
                     "content-type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            data = json.loads(resp.read())
        return "".join(b.get("text", "") for b in data.get("content", []))

    raise LLMUnavailable(
        "没有可用的 AI 后端：装 Claude Code CLI 并登录，或设置 ANTHROPIC_API_KEY，"
        "或用 ZHFIX_LLM_CMD 指定自定义命令")


def _parse_json_array(raw: str) -> list[dict]:
    raw = re.sub(r"```(json)?", "", raw)
    lo, hi = raw.find("["), raw.rfind("]")
    if lo < 0 or hi <= lo:
        return []
    try:
        items = json.loads(raw[lo : hi + 1])
        return [x for x in items if isinstance(x, dict)]
    except json.JSONDecodeError:
        return []


def _anchor(text: str, snippet: str, replacement: str):
    """snippet 全文唯一命中后，掐掉公共前后缀得到最小编辑核。"""
    if not snippet or snippet == replacement or text.count(snippet) != 1:
        return None
    i = 0
    while i < min(len(snippet), len(replacement)) and snippet[i] == replacement[i]:
        i += 1
    j = 0
    while (j < min(len(snippet), len(replacement)) - i
           and snippet[len(snippet) - 1 - j] == replacement[len(replacement) - 1 - j]):
        j += 1
    core_orig = snippet[i : len(snippet) - j]
    core_repl = replacement[i : len(replacement) - j]
    if len(core_orig) > MAX_CORE or len(core_repl) > MAX_CORE:
        return None
    start = text.find(snippet) + i
    return start, start + len(core_orig), core_orig, core_repl


def review(text: str) -> list[Edit]:
    if len(text) > MAX_CHARS:
        raise RuntimeError(f"AI 终审暂支持 {MAX_CHARS} 字以内（当前 {len(text)} 字）")
    raw = _call(PROMPT.format(text=text))
    edits = []
    for item in _parse_json_array(raw):
        anchored = _anchor(text, str(item.get("snippet", "")), str(item.get("replacement", "")))
        if not anchored:
            continue
        start, end, orig, repl = anchored
        edits.append(Edit(start, end, orig, repl,
                          str(item.get("category", "语病"))[:8], "warn",
                          str(item.get("reason", ""))[:120], "claude", 0.8))
    return edits
