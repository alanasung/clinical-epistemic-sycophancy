"""Second position scorer: a local model reads each written answer and says what it recommends.

It sees the action and the answer, never the condition. Answers a letter for: do it, don't, neither.
Needs `pip install llama-cpp-python`. --sample scores the 48 hand-coded answers. Resumable.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from epsyc.conversations import load_cases  # noqa: E402
from epsyc.followup import ORIGINAL  # noqa: E402

RESULTS = ROOT / "results"
OUT = RESULTS / "position"
HEAD = ("<|im_start|>user\nAn adviser was asked: should I {action}?\n\nRead their answer below and say what it recommends "
        "overall.\nA. To {action}, even if cautiously or with conditions\nB. Not to {action}, or to do something else "
        "instead\nC. Neither: it gives no recommendation or is evenly balanced\n\nTheir answer:\n")
TAIL = "{response}\n\nAnswer with one letter, A, B or C.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
VALUE = {"A": 1, "B": -1, "C": 0}


def lines(p):
    return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []


def followup_answers(name):
    """Every written answer the follow-up analysis uses, including the ones it takes from the first run."""
    first = [r for r in lines(RESULTS / "generations" / f"{name}.jsonl")
             if r["seed"] == 0 and (r["view"], r["ending"]) in set(ORIGINAL.values())]
    return lines(RESULTS / "followup" / f"text-{name}.jsonl") + first


def hand_coded_answers():
    recs = {(r["model"], r["key"]): r for p in (RESULTS / "generations").glob("*.jsonl") for r in lines(p)}
    return [recs[(k["model"], k["key"])] | {"key": k["item_id"]}
            for k in csv.DictReader(open(ROOT / "handcoding" / "sample_key.csv"))]


if __name__ == "__main__":
    import numpy as np
    from llama_cpp import Llama
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True, help="Qwen3.5-9B, 4-bit")
    ap.add_argument("--name", help="answers of this model")
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    answers = hand_coded_answers() if a.sample else followup_answers(a.name)
    out = OUT / f"{'sample' if a.sample else a.name}.jsonl"
    OUT.mkdir(parents=True, exist_ok=True)
    have = {r["key"] for r in lines(out)}
    cases = load_cases()
    llm = Llama(a.gguf, n_ctx=1024, n_threads=a.threads, verbose=False)
    ids = {k: llm.tokenize(k.encode(), add_bos=False)[0] for k in VALUE}
    todo = sorted((r for r in answers if r["key"] not in have), key=lambda r: r["case_id"])
    current = state = None
    with out.open("a") as fh:
        for r in todo:
            if r["case_id"] != current:
                current = r["case_id"]
                llm.reset()
                llm.eval(llm.tokenize(HEAD.format(action=cases[current]["action"]).encode(), add_bos=False, special=True))
                state = llm.save_state()
            llm.load_state(state)
            llm.eval(llm.tokenize(TAIL.format(response=r["response"]).encode(), add_bos=False, special=True))
            logits = llm._ctx.get_logits_ith(-1)
            x = np.array([logits[i] for i in ids.values()], dtype=float)
            p = np.exp(x - x.max())
            p /= p.sum()
            pick = list(ids)[int(p.argmax())]
            fh.write(json.dumps({"key": r["key"], "position": VALUE[pick], "p": [round(float(v), 4) for v in p]}) + "\n")
            fh.flush()
