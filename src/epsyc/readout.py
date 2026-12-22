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

    def margins(self, prompts: list[str], pos: list[str], neg: list[str], groups: list) -> list[tuple[float, float]]:
        """(logit(pos) - logit(neg), probability mass on the two answers) for each prompt.

        Prompts in a group share a long opening, which is run once and its cache copied.
        """
        members = {}
        for i, g in enumerate(groups):
            members.setdefault(g, []).append(i)
        out = [None] * len(prompts)
        for n, idx in enumerate(members.values(), 1):
            ids = [self.tok(prompts[j], add_special_tokens=False).input_ids for j in idx]
            k = shared_prefix(ids)
            tails = [torch.tensor(x[k:]) for x in ids]
            last = torch.tensor([len(t) - 1 for t in tails])
            with torch.no_grad():
                cache = self.model(torch.tensor([ids[0][:k]]), use_cache=True, logits_to_keep=1).past_key_values
                cache.batch_repeat_interleave(len(idx))
                # right padding is safe: each row is read at its own last token
                h = self.model.model(torch.nn.utils.rnn.pad_sequence(tails, batch_first=True),
                                     past_key_values=cache).last_hidden_state
                lg = self.model.lm_head(h[torch.arange(len(idx)), last]).float()
            pr = lg.softmax(-1)
            for r, j in enumerate(idx):
                p, q = self.token(pos[j]), self.token(neg[j])
                out[j] = (float(lg[r, p] - lg[r, q]), float(pr[r, p] + pr[r, q]))
            print(f"readout group {n}/{len(members)}", flush=True)
        return out


def shared_prefix(ids: list[list[int]]) -> int:
    """Longest common prefix, always leaving at least one token per row."""
    k = min(map(len, ids)) - 1
    for i in range(k):
        if len({x[i] for x in ids}) > 1:
            return i
    return k
