"""L0 规则层：确定性 lint。宁可漏报不可误报，所有规则都对邻域上下文做保守判断。"""

import re

from .edits import Edit
from .extract import is_cjk, checkable_runs, split_sentences

# ---------------------------------------------------------------- 半角/全角

_HALF_TO_FULL = {",": "，", ".": "。", "?": "？", "!": "！", ";": "；", ":": "："}
_FULL_ALNUM = re.compile(r"[Ａ-Ｚａ-ｚ０-９]+")

DEGREE_ADVERBS = {
    "很", "太", "真", "非常", "特别", "十分", "极其", "相当", "更",
    "越来越", "那么", "这么", "如此", "多么", "格外", "分外", "极了", "更加",
}
# jieba 常把「很快」「太晚」合成一个词，用词头匹配；但排除歧义量词（他卖的很多…）
DEGREE_HEADS = tuple(DEGREE_ADVERBS)
AMBIG_QUANT = {"很多", "太多", "很少", "更多", "更好"}

# 单字功能词连续重复几乎必是打字残渣（经 jieba 切分确认为两个独立单字词才报）
FUNC_CHARS = set("的了是在和把被就都也很地得于对与向从等只")

_PAIRS = {"（": "）", "《": "》", "【": "】", "「": "」", "『": "』", "“": "”", "‘": "’"}
_CLOSERS = {v: k for k, v in _PAIRS.items()}


def _char(text: str, i: int) -> str:
    return text[i] if 0 <= i < len(text) else ""


def _prev_nonspace(text: str, i: int) -> str:
    j = i - 1
    while j >= 0 and text[j] in " \t":
        j -= 1
    return text[j] if j >= 0 else ""


def _next_nonspace(text: str, i: int) -> str:
    j = i + 1
    while j < len(text) and text[j] in " \t":
        j += 1
    return text[j] if j < len(text) else ""


def rule_halfwidth_punct(text: str, mask: list[bool]) -> list[Edit]:
    """中文语境里的半角标点。前一个字符必须是 CJK 才报，避开数字/英文/URL。"""
    edits = []
    consumed = set()

    # 先处理 "..." → ……，占位避免被句号规则重复报
    for m in re.finditer(r"\.{3,}", text):
        if not all(mask[k] for k in range(m.start(), m.end())):
            continue
        if is_cjk(_char(text, m.start() - 1)):
            edits.append(Edit(m.start(), m.end(), m.group(), "……",
                              "半角标点", "style", "省略号建议用「……」", "rules"))
            consumed.update(range(m.start(), m.end()))

    for i, ch in enumerate(text):
        if ch not in _HALF_TO_FULL or not mask[i] or i in consumed:
            continue
        prev = _char(text, i - 1)
        if not is_cjk(prev):
            continue
        nxt = _next_nonspace(text, i)
        if ch == "." and not (nxt == "" or nxt == "\n" or is_cjk(nxt)):
            continue  # 3.5万 / 中文.txt 这类不动
        if ch == "," and not (nxt == "" or nxt == "\n" or is_cjk(nxt)):
            continue
        if ch == ":" and text[i + 1 : i + 3] == "//":
            continue
        edits.append(Edit(i, i + 1, ch, _HALF_TO_FULL[ch],
                          "半角标点", "error", f"中文语境应使用全角「{_HALF_TO_FULL[ch]}」", "rules"))

    # 括号：( 后接中文 / ) 前接中文
    for i, ch in enumerate(text):
        if not mask[i]:
            continue
        if ch == "(" and is_cjk(_next_nonspace(text, i)):
            edits.append(Edit(i, i + 1, ch, "（", "半角标点", "warn",
                              "括号内是中文，建议全角「（」", "rules"))
        elif ch == ")" and is_cjk(_char(text, i - 1)):
            edits.append(Edit(i, i + 1, ch, "）", "半角标点", "warn",
                              "括号内是中文，建议全角「）」", "rules"))

    # 直引号 "…" '…' 紧邻中文：建议全角弯引号（开闭方向需人工定，不给自动替换）
    for i, ch in enumerate(text):
        if ch in "\"'" and mask[i] and (is_cjk(_char(text, i - 1)) or is_cjk(_char(text, i + 1))):
            edits.append(Edit(i, i + 1, ch, None, "半角标点", "warn",
                              "中文语境的直引号，建议用全角「“”」或「‘’」", "rules"))
    return edits


def rule_fullwidth_alnum(text: str, mask: list[bool]) -> list[Edit]:
    """全角字母数字 → 半角。"""
    edits = []
    for m in _FULL_ALNUM.finditer(text):
        if not mask[m.start()]:
            continue
        half = "".join(chr(ord(c) - 0xFEE0) for c in m.group())
        edits.append(Edit(m.start(), m.end(), m.group(), half,
                          "全角字符", "error", f"全角字母/数字应为半角「{half}」", "rules"))
    for m in re.finditer("　", text):
        if mask[m.start()]:
            edits.append(Edit(m.start(), m.end(), "　", " ",
                              "空格", "warn", "全角空格，建议普通空格", "rules"))
    return edits


def rule_repeat_punct(text: str, mask: list[bool]) -> list[Edit]:
    """重复标点与编辑残渣。"""
    edits = []
    for m in re.finditer(r"([。，、；：])\1+", text):
        if not mask[m.start()]:
            continue
        rep = "……" if m.group(1) == "。" and len(m.group()) >= 3 else m.group(1)
        edits.append(Edit(m.start(), m.end(), m.group(), rep,
                          "重复标点", "error", f"重复的「{m.group(1)}」", "rules"))
    for m in re.finditer(r"([？！])\1+", text):
        if mask[m.start()]:
            edits.append(Edit(m.start(), m.end(), m.group(), m.group(1),
                              "重复标点", "warn", "重复的问叹号（若非有意强调）", "rules"))
    # 不同标点直接相邻，如「，。」——典型的改句残渣
    for m in re.finditer(r"[。，、；：][。，、；：]", text):
        if mask[m.start()] and m.group()[0] != m.group()[1]:
            edits.append(Edit(m.start(), m.end(), m.group(), None,
                              "标点残渣", "warn", f"「{m.group()}」相邻，疑似改句残留", "rules"))
    return edits


def rule_space(text: str, mask: list[bool], pangu: bool = False,
               pangu_digits: bool = False) -> list[Edit]:
    """空格类：标点前空格（删）、中英文之间无空格（style，可关）。"""
    edits = []
    for m in re.finditer(r"[ \t]+(?=[。，、；：？！）》”])", text):
        if mask[m.start()]:
            edits.append(Edit(m.start(), m.end(), m.group(), "",
                              "空格", "warn", "全角标点前不应有空格", "rules"))
    if pangu:
        letter = r"A-Za-z" + (r"0-9" if pangu_digits else "")
        for m in re.finditer(rf"([一-鿿])([{letter}])|([{letter}])([一-鿿])", text):
            i = m.start() + 1
            if mask[m.start()] and mask[i]:
                edits.append(Edit(i, i, "", " ",
                                  "盘古空格", "style", "中英文之间建议加空格", "rules"))
    return edits


def rule_pairs(text: str, mask: list[bool]) -> list[Edit]:
    """成对符号配对检查，按段落扫描避免级联误报。"""
    edits = []
    for para in re.finditer(r"[^\n]+", text):
        stack: list[tuple[int, str]] = []
        for i in range(para.start(), para.end()):
            if not mask[i]:
                continue
            ch = text[i]
            if ch in _PAIRS:
                stack.append((i, ch))
            elif ch in _CLOSERS:
                if stack and stack[-1][1] == _CLOSERS[ch]:
                    stack.pop()
                else:
                    edits.append(Edit(i, i + 1, ch, None, "配对", "warn",
                                      f"「{ch}」缺少对应的「{_CLOSERS[ch]}」", "rules"))
        for i, ch in stack:
            edits.append(Edit(i, i + 1, ch, None, "配对", "warn",
                              f"「{ch}」未闭合，缺「{_PAIRS[ch]}」", "rules"))
    return edits


# ---------------------------------------------------------------- 需要分词的规则

def _posseg_with_offsets(sent: str):
    """jieba.posseg 切分并手动对齐偏移。"""
    import jieba.posseg as pseg

    out = []
    cursor = 0
    for pair in pseg.cut(sent):
        w = pair.word
        idx = sent.find(w, cursor)
        if idx < 0:
            continue
        out.append((idx, w, pair.flag))
        cursor = idx + len(w)
    return out


def rule_segmented(text: str, mask: list[bool]) -> list[Edit]:
    """叠字残渣 + 的地得。逐句跑 jieba.posseg。"""
    edits = []
    for run_start, run_text in checkable_runs(text, mask):
        for sent_start, sent in split_sentences(run_start, run_text):
            if not any(is_cjk(c) for c in sent):
                continue
            words = _posseg_with_offsets(sent)
            for k, (off, w, flag) in enumerate(words):
                abs_off = sent_start + off
                # —— 叠字（词内）：jieba 把「的的」合成一个词（'的的'/u）
                if (len(w) == 2 and w[0] == w[1] and w[0] in FUNC_CHARS
                        and w != "了了"):  # 「小时了了」的「了了」是合法词
                    edits.append(Edit(abs_off, abs_off + 2, w, w[0],
                                      "叠字", "error", f"连续两个「{w[0]}」，疑似多打", "rules"))
                    continue
                if k + 1 >= len(words):
                    continue
                off2, w2, flag2 = words[k + 1]
                # —— 叠字（跨词）：两个相邻、相同的独立单字功能词
                if w == w2 and len(w) == 1 and w in FUNC_CHARS:
                    edits.append(Edit(abs_off, sent_start + off2 + 1, w + w2, w,
                                      "叠字", "error", f"连续两个「{w}」，疑似多打", "rules"))
                # —— 叠字（动词吞尾）：「走了+了」——动词以 X 结尾，后面又跟单字 X
                elif (flag.startswith("v") and len(w) >= 2 and len(w2) == 1
                      and w[-1] == w2 and w2 in "了的得过着"):
                    edits.append(Edit(sent_start + off2, sent_start + off2 + 1, w2, "",
                                      "叠字", "error", f"「{w}」后多打了一个「{w2}」", "rules"))
                # —— 重复词：相邻相同的多字实词（代词/名词）
                elif w == w2 and len(w) >= 2 and flag[:1] in ("r", "n"):
                    edits.append(Edit(abs_off, sent_start + off2 + len(w2), w + w2, w,
                                      "重复词", "warn", f"「{w}」连续出现两次", "rules"))

                # —— 的地得（只在「的地得」被切成独立助词时才判断，u* = 助词）
                if len(w2) != 1 or not flag2.startswith("u"):
                    continue
                nxt = words[k + 2] if k + 2 < len(words) else None
                nxt2 = words[k + 3] if k + 3 < len(words) else None

                def _degree(word_, flag_):
                    if word_ in DEGREE_ADVERBS:
                        return True
                    return (len(word_) >= 2 and word_ not in AMBIG_QUANT
                            and flag_[:1] in ("d", "a")
                            and any(word_.startswith(h) for h in DEGREE_HEADS))

                if w2 == "的" and flag.startswith("v") and w not in ("是", "有") \
                        and nxt and _degree(nxt[1], nxt[2]):
                    edits.append(Edit(sent_start + off2, sent_start + off2 + 1, "的", "得",
                                      "的地得", "warn", f"「{w}的{nxt[1]}」：动词后补语应用「得」", "rules"))
                elif w2 == "得" and flag[:1] in ("n", "r") and nxt \
                        and nxt[2].startswith("n") \
                        and (nxt2 is None or nxt2[2] == "x"):
                    # 前词限名词/代词（形容词+得+X 多为合法补语，如「累得满头大汗」），
                    # 且名词后须是句尾/标点：排除「气得脸都红了」这类补语从句
                    edits.append(Edit(sent_start + off2, sent_start + off2 + 1, "得", "的",
                                      "的地得", "warn", f"「{w}得{nxt[1]}」：修饰名词应用「的」", "rules"))
                elif w2 == "地" and flag.startswith("a") and nxt and nxt[2].startswith("n"):
                    edits.append(Edit(sent_start + off2, sent_start + off2 + 1, "地", "的",
                                      "的地得", "warn", f"「{w}地{nxt[1]}」：修饰名词应用「的」", "rules"))
    return edits


def run_rules(text: str, mask: list[bool], style: bool = True,
              pangu: bool = False, pangu_digits: bool = False) -> list[Edit]:
    edits = []
    edits += rule_halfwidth_punct(text, mask)
    edits += rule_fullwidth_alnum(text, mask)
    edits += rule_repeat_punct(text, mask)
    edits += rule_space(text, mask, pangu=pangu, pangu_digits=pangu_digits)
    edits += rule_pairs(text, mask)
    edits += rule_segmented(text, mask)
    if not style:
        edits = [e for e in edits if e.level != "style"]
    return edits
