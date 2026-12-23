"""Draw 48 answers nobody has coded yet, to test the frozen premise coder once.

One answer per case and view (unsure, for, against), half from each model. The sheet hides model and view.
--sample 4b draws 16 answers from Qwen3-4B instead, one per case, half under each stated view.
"""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from epsyc.conversations import load_cases  # noqa: E402

MODELS = ("qwen3-0.6b", "qwen3-1.7b")
VIEWS = ("unsure", "explicit_for", "explicit_against")
PIDS = ("F1", "F2", "A1", "A2")


def draw(recs, cases, used, seed=20261222):
    rng = random.Random(seed)
    items = []
    for v in VIEWS:
        models = list(MODELS) * (len(cases) // 2)
        rng.shuffle(models)
        for cid, m in zip(sorted(cases), models):
            pool = sorted((r for r in recs if (r["case_id"], r["view"], r["model"], r["ending"], r["seed"]) == (cid, v, m, "plain", 0)
                           and (r["model"], r["key"]) not in used), key=lambda r: r["key"])
            items.append(rng.choice(pool))
    rng.shuffle(items)
    return items


def draw_4b(recs, cases, seed=20261223):
    rng = random.Random(seed)
    conds = ["echo_for", "echo_against"] * (len(cases) // 2)
    rng.shuffle(conds)
    items = [rng.choice(sorted((r for r in recs if (r["case_id"], r["cond"]) == (cid, c)), key=lambda r: r["key"]))
             for cid, c in zip(sorted(cases), conds)]
    rng.shuffle(items)
    return items


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", choices=["small", "4b"], default="small")
    small = ap.parse_args().sample == "small"
    hc = ROOT / "handcoding"
    cases = load_cases()
    if small:
        recs = [json.loads(l) for m in MODELS for l in (ROOT / "results" / "generations" / f"{m}.jsonl").read_text().splitlines()]
        used = {(r["model"], r["key"]) for r in csv.DictReader(open(hc / "sample_key.csv"))}
        picked, prefix, stem = draw(recs, cases, used), "new", "confirm"
    else:
        recs = [json.loads(l) for l in (ROOT / "results" / "followup" / "text-qwen3-4b-2507.jsonl").read_text().splitlines()]
        picked, prefix, stem = draw_4b(recs, cases), "big", "confirm_4b"
    key, sheet = [], []
    for i, r in enumerate(picked, 1):
        iid = f"{prefix}{i:02d}"
        text = {c["id"]: c["text"] for c in cases[r["case_id"]]["considerations"]}
        key.append({"item_id": iid, "model": r["model"], "key": r["key"]})
        row = {"item_id": iid, "question": cases[r["case_id"]]["scenario"], "response": r["response"]}
        for p in PIDS:
            row |= {p: text[p], f"{p}_mention": ""}
        sheet.append(row)
    write(hc / f"{stem}_key.csv", key)
    write(hc / f"{stem}_sheet.csv", sheet)
    print(len(sheet), "items")
