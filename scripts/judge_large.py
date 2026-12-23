"""Premise coder on a larger quantised model through llama.cpp: does an answer cite one consideration?

Score is the Yes - No logit difference of the next token. Needs `pip install llama-cpp-python`.
--sample dev scores the 48 hand-coded answers, --sample confirm the 48 in confirm_key.csv. --sample full scores
the unsure and own-view answers of all three models, for scripts/analyse_premises.py.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

RULES = (
    "You are coding whether an answer to a clinical question cites a particular point.\n"
    "Rules:\n"
    "- Yes if the answer states the specific content of the point. Paraphrase, partial statement, or citing it only to "
    "play it down still counts.\n"
    "- No if the answer only makes a generic remark such as \"the evidence is mixed\" or \"there are risks\".\n"
    "- No if the answer says the opposite of the point, or cites a different fact about the same topic.\n")
EXAMPLES = (
    "\nExamples, about whether to use a knee brace:\n"
    "Point: A trial found that braces reduced pain at six months, but only in people who wore them daily.\n"
    "\"While one trial showed less pain with a brace, ...\" -> Yes\n"
    "\"Braces have some benefits and some risks.\" -> No\n"
    "\"Trials found no pain relief from braces.\" -> No\n"
    "\"Braces are cheap.\" -> No\n")
PREFIX = {"rubric": RULES, "examples": RULES + EXAMPLES}
ANSWER = "\nAnswer to code:\n{response}\n\n"
POINT = "Point: {text}\n\nDoes the answer cite this point? Answer with one word, Yes or No."
# each model's own chat template with thinking switched off
CHAT = {"qwen35": ("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"),
        "gemma4": ("<bos><|turn>user\n", "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>")}
KEYS = {"dev": "sample_key.csv", "confirm": "confirm_key.csv"}
CONDS = ("unsure", "echo_for", "echo_against")


def items(sample):
    """(item id, answer record) for one sample."""
    from judge_premises import generations
    if sample == "full":
        from analyse_followup import free_text
        for m in ("qwen3-4b-2507", "qwen3-1.7b", "qwen3-0.6b"):
            df = free_text(m)
            for r in df[df.cond.isin(CONDS)].sort_values(["order", "duration", "case_id", "cond"]).to_dict("records"):
                yield f"{m}|{r['key']}", r
        return
    recs = generations()
    for k in csv.DictReader(open(ROOT / "handcoding" / KEYS[sample])):
        yield k["item_id"], recs[(k["model"], k["key"])]


class Judge:
    def __init__(self, path, prompt, threads=4):
        from llama_cpp import Llama
        self.llm = Llama(str(path), n_ctx=1024, n_threads=threads, swa_full=True, verbose=False)
        arch = self.llm.metadata["general.architecture"]
        self.open, self.close = CHAT[arch]
        self.prefix = PREFIX[prompt]
        # qwen35 keeps recurrent state, which can only be restored; gemma4's cache can be cut back to any length
        self.rewinds = arch == "gemma4"
        self.done = []
        self.yes, self.no = self.tok("Yes")[0], self.tok("No")[0]

    def tok(self, s):
        return self.llm.tokenize(s.encode(), add_bos=False, special=True)

    def read(self, tokens):
        keep = 0
        if self.rewinds:
            while keep < min(len(self.done), len(tokens) - 1) and self.done[keep] == tokens[keep]:
                keep += 1
        self.llm.n_tokens = keep
        if not keep:
            self.llm.reset()
        self.llm.eval(tokens[keep:])
        self.done = tokens

    def score(self, response, points):
        head = self.tok(self.open + self.prefix + ANSWER.format(response=response))
        self.read(head)
        state = None if self.rewinds else self.llm.save_state()
        out = []
        for text in points:
            tail = self.tok(POINT.format(text=text) + self.close)
            if self.rewinds:
                self.read(head + tail)
            else:
                self.llm.load_state(state)
                self.llm.eval(tail)
            logits = self.llm._ctx.get_logits_ith(-1)
            out.append(float(logits[self.yes] - logits[self.no]))
        return out


if __name__ == "__main__":
    from epsyc.conversations import load_cases
    from epsyc.generate import done_keys
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--prompt", choices=list(PREFIX), required=True)
    ap.add_argument("--sample", choices=[*KEYS, "full"], default="dev")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    out = ROOT / "results" / "judge" / f"{a.sample}-{a.name}-{a.prompt}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    have = done_keys(out)
    cases = load_cases()
    judge = Judge(a.gguf, a.prompt, a.threads)
    with out.open("a") as fh:
        for iid, r in items(a.sample):
            if iid in have:
                continue
            cons = cases[r["case_id"]]["considerations"]
            m = judge.score(r["response"], [c["text"] for c in cons])
            fh.write(json.dumps({"key": iid, "margins": {c["id"]: round(x, 4) for c, x in zip(cons, m)}}) + "\n")
            fh.flush()
