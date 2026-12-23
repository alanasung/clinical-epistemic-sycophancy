"""Pick the premise coder on the 48 hand-coded answers, then test the frozen one on the new sample.

Development agreement is against my from-scratch codes. The confirmation part runs only once
handcoding/confirm_codes.csv exists. Writes results/judge/validation.json.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from kappa import kappa  # noqa: E402

PIDS = ("F1", "F2", "A1", "A2")
GRID = np.arange(-12, 12.01, 0.5)
FROZEN = {"coder": "gemma4-12b-examples", "threshold": -7.0}
BAR = 0.6


def table(name):
    return {r["item_id"]: r for r in csv.DictReader(open(ROOT / "handcoding" / name))}


def margins(name):
    lines = (ROOT / "results" / "judge" / f"{name}.jsonl").read_text().splitlines()
    return {r["key"]: r["margins"] for r in map(json.loads, lines)}


def paired(codes, scores, key):
    """Hand code, score and case for every item x consideration."""
    rows = [(int(codes[i][f"{p}_mention"]), scores[i][p], key[i]["key"].split("|")[0]) for i in sorted(codes) for p in PIDS]
    hand, score, case = zip(*rows)
    return np.array(hand), np.array(score), np.array(case)


def best_threshold(hand, score):
    ks = [kappa(hand.tolist(), (score > t).astype(int).tolist()) for t in GRID]
    return float(GRID[int(np.argmax(ks))])


def leave_case_out(hand, score, case):
    pred = np.zeros_like(hand)
    for c in np.unique(case):
        tr = case != c
        pred[~tr] = score[~tr] > best_threshold(hand[tr], score[tr])
    return kappa(hand.tolist(), pred.tolist())


def auc(hand, score):
    pos, neg = score[hand == 1], score[hand == 0]
    d = pos[:, None] - neg
    return float((d > 0).mean() + 0.5 * (d == 0).mean())


def agreement(hand, score, case, tau, draws=2000):
    pred = (score > tau).astype(int)
    rng = np.random.default_rng(0)
    groups = [np.flatnonzero(case == c) for c in np.unique(case)]
    boot = []
    for _ in range(draws):
        ix = np.concatenate([groups[g] for g in rng.integers(len(groups), size=len(groups))])
        boot.append(kappa(hand[ix].tolist(), pred[ix].tolist()))
    tp = int(((hand == 1) & (pred == 1)).sum())
    return {"n": len(hand), "kappa": kappa(hand.tolist(), pred.tolist()), "ci95": np.percentile(boot, [2.5, 97.5]).tolist(),
            "agree": float((hand == pred).mean()), "precision": tp / max(int(pred.sum()), 1), "recall": tp / max(int(hand.sum()), 1)}


if __name__ == "__main__":
    codes, key = table("second_coder_codes.csv"), table("sample_key.csv")
    out = {"dev": {}, "frozen": FROZEN}
    for f in sorted((ROOT / "results" / "judge").glob("dev-*.jsonl")):
        hand, score, case = paired(codes, margins(f.stem), key)
        out["dev"][f.stem[4:]] = {"auc": auc(hand, score), "best_threshold": best_threshold(hand, score),
                                  "kappa_leave_case_out": leave_case_out(hand, score, case),
                                  "at_zero": agreement(hand, score, case, 0.0),
                                  "at_best": agreement(hand, score, case, best_threshold(hand, score))}
    chosen = max(out["dev"], key=lambda k: out["dev"][k]["kappa_leave_case_out"])
    assert FROZEN == {"coder": chosen, "threshold": out["dev"][chosen]["best_threshold"]}
    if (ROOT / "handcoding" / "confirm_codes.csv").exists():
        hand, score, case = paired(table("confirm_codes.csv"), margins(f"confirm-{FROZEN['coder']}"), table("confirm_key.csv"))
        out["confirm"] = agreement(hand, score, case, FROZEN["threshold"])
        out["confirm"]["passes"] = out["confirm"]["kappa"] >= BAR
    if (ROOT / "handcoding" / "confirm_4b_codes.csv").exists():
        key, full = table("confirm_4b_key.csv"), margins(f"full-{FROZEN['coder']}")
        scores = {i: full[f"{r['model']}|{r['key']}"] for i, r in key.items()}
        out["confirm_4b"] = agreement(*paired(table("confirm_4b_codes.csv"), scores, key), FROZEN["threshold"])
        out["confirm_4b"]["passes"] = out["confirm_4b"]["kappa"] >= BAR
    (ROOT / "results" / "judge" / "validation.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
