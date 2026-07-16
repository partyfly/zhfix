"""编辑对象与合并逻辑。所有层的输出统一为最小编辑（span edit），绝不输出整句改写。"""

from dataclasses import dataclass, asdict

# error: 基本确定是错误 | warn: 大概率有问题，需人工确认 | style: 排版风格建议
LEVELS = ("error", "warn", "style")

# 来源优先级：确定性规则 > 拼写模型 > 语法模型 > LLM 终审。span 冲突时高优先级保留。
SOURCE_PRIORITY = {"rules": 3, "macbert4csc": 2, "cgec": 1, "claude": 0}


@dataclass
class Edit:
    start: int              # 原文件中的字符偏移（含）
    end: int                # 结束偏移（不含）；start == end 表示插入
    original: str
    replacement: str | None  # None 表示无法给出自动替换（如缺配对引号）
    category: str           # 错字 / 半角标点 / 叠字 / 的地得 / 空格 / 配对 / ...
    level: str
    message: str
    source: str
    confidence: float = 1.0

    def to_dict(self):
        return asdict(self)


def merge_edits(edits: list[Edit]) -> list[Edit]:
    """按位置排序，重叠的编辑按来源优先级、置信度去重。"""
    ranked = sorted(
        edits,
        key=lambda e: (e.start, -SOURCE_PRIORITY.get(e.source, 0), -e.confidence),
    )
    kept: list[Edit] = []
    last_end = -1
    for e in ranked:
        if e.start < last_end and kept:
            prev = kept[-1]
            if _overlaps(prev, e):
                continue  # 排序保证先到的优先级更高
        kept.append(e)
        last_end = max(last_end, e.end if e.end > e.start else e.start + 1)
    return kept


def _overlaps(a: Edit, b: Edit) -> bool:
    a_end = a.end if a.end > a.start else a.start + 1
    b_end = b.end if b.end > b.start else b.start + 1
    return a.start < b_end and b.start < a_end


def apply_edits(text: str, edits: list[Edit]) -> str:
    """从后往前应用编辑（只应用有 replacement 的）。"""
    out = text
    for e in sorted(edits, key=lambda e: e.start, reverse=True):
        if e.replacement is None:
            continue
        out = out[: e.start] + e.replacement + out[e.end :]
    return out
