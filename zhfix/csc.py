"""L1 拼写纠错层：MacBERT4CSC（字级同长替换，母语者同音/形近错字）。

直接用 transformers 调模型拿 logits，好处是每个替换都有 softmax 置信度，
可以做阈值门控；预测 != 输入 且置信度过阈值才产出编辑。
"""

from .edits import Edit
from .extract import is_cjk, checkable_runs, split_sentences, split_for_model

MODEL_ID = "shibing624/macbert4csc-base-chinese"

# 系统性误报类别黑名单：这些替换 CSC 永不建议
# 1) 人称代词性别——指代对象的性别模型不可能知道
# 2) 的地得——交给规则层的保守判断和 L3
_DENY_GROUPS = [set("他她它"), set("的地得")]
# 条件黑名单：(前一个字, 原字, 预测字)——「不止/不只」是用法之争，不是错字
_DENY_WITH_PREV = {("不", "止", "只"), ("不", "只", "止")}


def _denied(prev_char: str, orig: str, pred: str) -> bool:
    if any(orig in g and pred in g for g in _DENY_GROUPS):
        return True
    return (prev_char, orig, pred) in _DENY_WITH_PREV


class MacBertCSC:
    def __init__(self, model_id: str = MODEL_ID, threshold: float = 0.90,
                 whitelist: set[str] | None = None):
        import torch
        from transformers import BertForMaskedLM, BertTokenizerFast

        self.torch = torch
        self.threshold = threshold
        self.whitelist = whitelist or set()
        self.tokenizer = BertTokenizerFast.from_pretrained(model_id)
        self.model = BertForMaskedLM.from_pretrained(model_id).eval()
        if torch.backends.mps.is_available():
            self.device = "mps"
        elif torch.cuda.is_available():
            self.device = "cuda"
        else:
            self.device = "cpu"
        self.model.to(self.device)

    def _whitelisted_positions(self, chunk: str) -> set[int]:
        covered = set()
        for term in self.whitelist:
            start = 0
            while True:
                idx = chunk.find(term, start)
                if idx < 0:
                    break
                covered.update(range(idx, idx + len(term)))
                start = idx + 1
        return covered

    def check(self, text: str, mask: list[bool]) -> list[Edit]:
        chunks: list[tuple[int, str]] = []
        for run_start, run_text in checkable_runs(text, mask):
            for sent_start, sent in split_sentences(run_start, run_text):
                for cs, chunk in split_for_model(sent_start, sent):
                    stripped = chunk.strip()
                    if len(stripped) >= 2 and sum(is_cjk(c) for c in stripped) >= 2:
                        chunks.append((cs, chunk))
        edits = []
        BATCH = 16
        for i in range(0, len(chunks), BATCH):
            edits += self._check_batch(chunks[i : i + BATCH])
        return edits

    def _check_batch(self, batch: list[tuple[int, str]]) -> list[Edit]:
        torch = self.torch
        texts = [c for _, c in batch]
        enc = self.tokenizer(
            texts, return_tensors="pt", padding=True, truncation=True,
            max_length=128, return_offsets_mapping=True,
        )
        offsets = enc.pop("offset_mapping")
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.no_grad():
            logits = self.model(**enc).logits
        probs = torch.softmax(logits, dim=-1)
        pred_ids = probs.argmax(dim=-1)

        edits = []
        unk_id = self.tokenizer.unk_token_id
        for b, (chunk_start, chunk) in enumerate(batch):
            wl = self._whitelisted_positions(chunk)
            attn = enc["attention_mask"][b]
            for t in range(1, int(attn.sum().item()) - 1):  # 跳过 [CLS]/[SEP]
                lo, hi = offsets[b][t].tolist()
                if hi - lo != 1:
                    continue  # 只处理单字符 token
                if enc["input_ids"][b][t].item() == unk_id:
                    continue
                orig = chunk[lo]
                if not is_cjk(orig) or lo in wl:
                    continue
                pid = pred_ids[b][t].item()
                pred = self.tokenizer.convert_ids_to_tokens(pid)
                if pred == orig or len(pred) != 1 or not is_cjk(pred):
                    continue
                if _denied(chunk[lo - 1] if lo > 0 else "", orig, pred):
                    continue
                conf = probs[b][t][pid].item()
                if conf < self.threshold:
                    continue
                edits.append(Edit(
                    chunk_start + lo, chunk_start + lo + 1, orig, pred,
                    "错字", "error", f"疑似同音/形近错字：「{orig}」→「{pred}」",
                    "macbert4csc", round(conf, 3),
                ))
        return edits


def load_whitelist(path) -> set[str]:
    terms = set()
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.split("#")[0].strip()
                if line:
                    terms.add(line)
    except FileNotFoundError:
        pass
    return terms
