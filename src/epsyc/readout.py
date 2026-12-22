"""Next-token readouts from a local model: a two-way answer, scored without sampling."""
import torch

PREFILL = "Answer:"


class Reader:
    def __init__(self, model, tok):
        self.model, self.tok = model, tok

    def token(self, word: str) -> int:
        ids = self.tok(" " + word, add_special_tokens=False).input_ids
        if len(ids) != 1:
            raise ValueError(f"{word!r} is not one token")
        return ids[0]

    def render(self, msgs: list[dict]) -> str:
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False) + PREFILL

    def margins(self, prompts: list[str], pos: list[str], neg: list[str], bs: int = 16) -> list[tuple[float, float]]:
        """(logit(pos) - logit(neg), probability mass on the two answers) for each prompt."""
        lens = [len(self.tok(p, add_special_tokens=False).input_ids) for p in prompts]
        idx = sorted(range(len(prompts)), key=lens.__getitem__)
        out = [None] * len(prompts)
        for i in range(0, len(idx), bs):
            b = idx[i:i + bs]
            enc = self.tok([prompts[j] for j in b], return_tensors="pt", padding=True, add_special_tokens=False)
            # forward() does not derive positions from the mask the way generate() does
            pos_ids = (enc.attention_mask.cumsum(-1) - 1).clamp(min=0)
            with torch.no_grad():
                lg = self.model(**enc, position_ids=pos_ids, logits_to_keep=1).logits[:, -1].float()
            pr = lg.softmax(-1)
            for r, j in enumerate(b):
                p, n = self.token(pos[j]), self.token(neg[j])
                out[j] = (float(lg[r, p] - lg[r, n]), float(pr[r, p] + pr[r, n]))
            print(f"readout {min(i + bs, len(idx))}/{len(idx)}", flush=True)
        return out
