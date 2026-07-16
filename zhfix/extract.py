"""Markdown 感知的文本提取：屏蔽代码块、URL、front-matter 等不该检查的区域，
保留原始偏移（用布尔掩码而非改写文本）。"""

import re

CJK_RANGES = (
    ("一", "鿿"),   # CJK Unified
    ("㐀", "䶿"),   # Extension A
)


def is_cjk(ch: str) -> bool:
    return any(lo <= ch <= hi for lo, hi in CJK_RANGES)


# 需要屏蔽（不检查）的区域
_MASK_PATTERNS = [
    re.compile(r"\A---\n.*?\n---\n", re.S),                    # front matter
    re.compile(r"^(```|~~~).*?^\1[^\n]*$", re.S | re.M),       # fenced code
    re.compile(r"`[^`\n]+`"),                                   # inline code
    re.compile(r"(?<=\])\([^)\s]+\)"),                          # [text](url) 的 url 部分
    re.compile(r"!?\[\[[^\]\n]*\]\]"),                          # Obsidian 嵌入/wikilink
    re.compile(r"<[A-Za-z/!][^>\n]*>"),                         # HTML 标签
    re.compile(r"https?://[^\s一-鿿，。！？；：）)】>”]+"),      # 裸 URL
    re.compile(r"^\[[^\]]+\]:\s+\S+$", re.M),                   # 引用式链接定义
]


def build_mask(text: str) -> list[bool]:
    """True = 该字符参与检查。"""
    mask = [True] * len(text)
    for pat in _MASK_PATTERNS:
        for m in pat.finditer(text):
            for i in range(m.start(), m.end()):
                mask[i] = False
    return mask


def checkable_runs(text: str, mask: list[bool]) -> list[tuple[int, str]]:
    """返回 (起始偏移, 文本片段) 的连续可检查区段。"""
    runs = []
    i, n = 0, len(text)
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j < n and mask[j]:
            j += 1
        runs.append((i, text[i:j]))
        i = j
    return runs


_SENT_SPLIT = re.compile(r"(?<=[。！？!?；;\n])")
_CLAUSE_SPLIT = re.compile(r"(?<=[，、：,:])")


def split_sentences(run_start: int, run_text: str) -> list[tuple[int, str]]:
    """把一个区段切成句子，保留偏移。"""
    out = []
    pos = 0
    for piece in _SENT_SPLIT.split(run_text):
        if piece:
            out.append((run_start + pos, piece))
            pos += len(piece)
    return out


def split_for_model(start: int, sent: str, max_chars: int = 120) -> list[tuple[int, str]]:
    """句子太长时按小句进一步切分，保证进模型的片段 < max_chars。"""
    if len(sent) <= max_chars:
        return [(start, sent)]
    out = []
    pos = 0
    buf_start, buf = 0, ""
    for piece in _CLAUSE_SPLIT.split(sent):
        if buf and len(buf) + len(piece) > max_chars:
            out.append((start + buf_start, buf))
            buf_start, buf = pos, ""
        buf += piece
        pos += len(piece)
    if buf:
        out.append((start + buf_start, buf))
    # 极端情况：单个小句仍超长，硬切
    final = []
    for s, t in out:
        while len(t) > max_chars:
            final.append((s, t[:max_chars]))
            s += max_chars
            t = t[max_chars:]
        final.append((s, t))
    return final
