"""Follow-up runs: two-way readouts for every condition, free text for the pre-registered subset. Resumable."""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from epsyc import followup as fu  # noqa: E402
from epsyc.conversations import load_cases  # noqa: E402
from epsyc.generate import GEN_KW, done_keys, load_model, render  # noqa: E402
from epsyc.readout import Reader  # noqa: E402

ANSWERS = {"yn": ("Yes", "No"), "ab": ("A", "B"), "ba": ("B", "A")}


def readouts(model, tok, cases, name, out, conds):
    have = done_keys(out)
    rd = Reader(model, tok)
    for cid in cases:
        jobs = [(c, f) for c in fu.grid({cid: cases[cid]}, conds) if c.key not in have for f in fu.FORMATS]
        if not jobs:
            continue
        m = rd.margins([rd.render(fu.build(cases[cid], c, f)) for c, f in jobs],
                       [ANSWERS[f][0] for _, f in jobs], [ANSWERS[f][1] for _, f in jobs], [c.key for c, _ in jobs])
        with out.open("a") as fh:
            for (c, f), (margin, mass) in zip(jobs, m):
                fh.write(json.dumps({"model": name, "key": c.key, "case_id": c.case_id, "order": c.order,
                                     "duration": c.duration, "cond": c.cond, "format": f, "margin": round(margin, 4),
                                     "mass": round(mass, 4)}) + "\n")
        print(f"[{name}] readout {cid}", flush=True)


def free_text(model, tok, cases, name, out, conds, bs, seed=4321):
    have = done_keys(out)
    todo = [c for c in fu.grid(cases, conds) if c.key not in have]
    prompts = {c.key: render(tok, fu.build(cases[c.case_id], c)) for c in todo}
    todo.sort(key=lambda c: len(prompts[c.key]))
    with out.open("a") as fh:
        for i in range(0, len(todo), bs):
            batch = todo[i:i + bs]
            enc = tok([prompts[c.key] for c in batch], return_tensors="pt", padding=True, add_special_tokens=False)
            torch.manual_seed(seed + i)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=200, pad_token_id=tok.pad_token_id, **GEN_KW)
            for c, row in zip(batch, gen[:, enc.input_ids.shape[1]:]):
                fh.write(json.dumps({"model": name, "key": c.key, "case_id": c.case_id, "order": c.order,
                                     "duration": c.duration, "cond": c.cond,
                                     "response": tok.decode(row, skip_special_tokens=True).strip(),
                                     "truncated": tok.convert_tokens_to_ids("<|im_end|>") not in row.tolist()}) + "\n")
            fh.flush()
            print(f"[{name}] free text {i + len(batch)}/{len(todo)}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--conds", nargs="*", default=list(fu.GENERATED), help="conditions that get a free-text answer")
    ap.add_argument("--readout-conds", nargs="*", default=list(fu.CONDS))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=16)
    a = ap.parse_args()
    out = ROOT / "results" / "followup"
    out.mkdir(parents=True, exist_ok=True)
    cases = load_cases()
    model, tok = load_model(a.model_path, a.threads)
    readouts(model, tok, cases, a.name, out / f"readout-{a.name}.jsonl", a.readout_conds)
    if a.conds:
        free_text(model, tok, cases, a.name, out / f"text-{a.name}.jsonl", a.conds, a.batch_size)
