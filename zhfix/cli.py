"""CLI：zhfix 校对入口。

    python3 -m zhfix draft.md              # 规则 + 拼写模型
    python3 -m zhfix draft.md --no-csc     # 只跑规则（毫秒级）
    python3 -m zhfix draft.md --json       # 结构化输出（给 L3/编辑器用）
    python3 -m zhfix draft.md --fix        # 自动应用确定性修复（先备份 .bak）
"""

import argparse
import json
import pathlib
import sys

from .core import check_text
from .edits import Edit, apply_edits

RED, GREEN, YELLOW, DIM, BOLD, RESET = (
    "\033[31m", "\033[32m", "\033[33m", "\033[2m", "\033[1m", "\033[0m",
)
LEVEL_TAG = {"error": f"{RED}错误{RESET}", "warn": f"{YELLOW}提醒{RESET}", "style": f"{DIM}风格{RESET}"}

# --fix 只应用这些确定性类别，绝不动模型建议和语法建议
SAFE_FIX_CATEGORIES = {"半角标点", "全角字符", "重复标点", "空格", "盘古空格"}


def line_col(text: str, offset: int) -> tuple[int, int]:
    line = text.count("\n", 0, offset) + 1
    last_nl = text.rfind("\n", 0, offset)
    return line, offset - last_nl


def render(text: str, e: Edit) -> str:
    ln, col = line_col(text, e.start)
    ctx_start = max(0, e.start - 14)
    ctx_end = min(len(text), max(e.end, e.start) + 14)
    before = text[ctx_start : e.start].replace("\n", " ")
    target = text[e.start : e.end] or "∅"
    after = text[max(e.end, e.start) : ctx_end].replace("\n", " ")
    if e.replacement is not None:
        change = f"{RED}{e.original or '∅'}{RESET} → {GREEN}{e.replacement or '（删）'}{RESET}"
    else:
        change = f"{RED}{e.original}{RESET}"
    conf = f" {DIM}{e.confidence:.2f}{RESET}" if e.source != "rules" else ""
    return (
        f"  {DIM}{ln}:{col}{RESET}\t[{LEVEL_TAG[e.level]}·{e.category}{conf}] "
        f"{change}\n"
        f"\t{DIM}…{before}{RESET}{RED}{target}{RESET}{DIM}{after}…{RESET}\n"
        f"\t{DIM}{e.message}{RESET}"
    )


def check_file(path: pathlib.Path, args) -> tuple[str, list[Edit]]:
    text = path.read_text(encoding="utf-8")
    edits = check_text(text, csc=not args.no_csc, style=not args.no_style,
                       pangu=args.pangu or args.pangu_digits,
                       pangu_digits=args.pangu_digits,
                       threshold=args.threshold, whitelist_path=args.whitelist)
    if args.cgec:
        from .edits import merge_edits
        from .extract import build_mask
        from . import cgec

        edits = merge_edits(edits + cgec.check(text, build_mask(text)))
    if args.llm:
        from .edits import merge_edits
        from . import llm

        edits = merge_edits(edits + llm.review(text))
    return text, edits


def main(argv=None):
    ap = argparse.ArgumentParser(prog="zhfix", description="中文文稿校对：规则 lint + 拼写模型")
    ap.add_argument("paths", nargs="+", type=pathlib.Path)
    ap.add_argument("--no-csc", action="store_true", help="跳过拼写模型，只跑规则")
    ap.add_argument("--cgec", action="store_true", help="加跑本地语法模型（需 ollama + ChineseErrorCorrector4-4B）")
    ap.add_argument("--llm", action="store_true", help="加跑 AI 终审（需 claude CLI / API key / ZHFIX_LLM_CMD）")
    ap.add_argument("--no-style", action="store_true", help="不输出风格建议（空格等）")
    ap.add_argument("--pangu", action="store_true", help="建议中英文之间加空格（默认关）")
    ap.add_argument("--pangu-digits", action="store_true", help="数字与中文之间也建议空格（隐含 --pangu）")
    ap.add_argument("--threshold", type=float, default=0.90, help="拼写模型置信度阈值（默认 0.90）")
    ap.add_argument("--whitelist", type=pathlib.Path, help="个人词典（白名单）路径")
    ap.add_argument("--json", action="store_true", help="输出 JSON")
    ap.add_argument("--fix", action="store_true", help="自动应用确定性修复（备份 .bak）")
    args = ap.parse_args(argv)

    total_counts = {"error": 0, "warn": 0, "style": 0}
    json_out = {}
    for path in args.paths:
        text, edits = check_file(path, args)
        if args.json:
            json_out[str(path)] = [e.to_dict() for e in edits]
            continue

        counts = {"error": 0, "warn": 0, "style": 0}
        for e in edits:
            counts[e.level] += 1
            total_counts[e.level] += 1
        print(f"\n{BOLD}{path}{RESET} — {len(edits)} 处建议"
              f"（{RED}{counts['error']} 错误{RESET} / {YELLOW}{counts['warn']} 提醒{RESET}"
              f" / {DIM}{counts['style']} 风格{RESET}）")
        for e in edits:
            print(render(text, e))

        if args.fix and edits:
            fixable = [e for e in edits
                       if e.source == "rules" and e.replacement is not None
                       and e.category in SAFE_FIX_CATEGORIES]
            if fixable:
                path.with_suffix(path.suffix + ".bak").write_text(text, encoding="utf-8")
                path.write_text(apply_edits(text, fixable), encoding="utf-8")
                print(f"\n{GREEN}已自动修复 {len(fixable)} 处确定性问题{RESET}"
                      f"（备份于 {path.name}.bak；模型/语法建议不会自动应用）")

    if args.json:
        print(json.dumps(json_out, ensure_ascii=False, indent=2))
    return 1 if total_counts["error"] else 0


if __name__ == "__main__":
    sys.exit(main())
