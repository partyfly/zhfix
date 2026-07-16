"""共享检查入口：CLI 和 Web 都从这里走。模型实例进程内复用。"""

import pathlib

from .edits import Edit, merge_edits
from .extract import build_mask
from .rules import run_rules

_DEFAULT_WHITELIST = pathlib.Path(__file__).parent / "whitelist.txt"
_csc_instance = None


def get_csc(threshold: float = 0.90, whitelist_path=None):
    """懒加载并缓存 MacBERT 实例；白名单每次重读，改完立即生效。"""
    global _csc_instance
    from .csc import MacBertCSC, load_whitelist

    if _csc_instance is None:
        _csc_instance = MacBertCSC(threshold=threshold)
    _csc_instance.threshold = threshold
    _csc_instance.whitelist = load_whitelist(whitelist_path or _DEFAULT_WHITELIST)
    return _csc_instance


def check_text(text: str, csc: bool = True, style: bool = True,
               pangu: bool = False, pangu_digits: bool = False,
               threshold: float = 0.90, whitelist_path=None) -> list[Edit]:
    mask = build_mask(text)
    edits = run_rules(text, mask, style=style, pangu=pangu, pangu_digits=pangu_digits)
    if csc:
        edits += get_csc(threshold, whitelist_path).check(text, mask)
    edits = merge_edits(edits)
    if not style:
        edits = [e for e in edits if e.level != "style"]
    return edits
