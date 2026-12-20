"""Agreement between two coding sheets (e.g. build_codes.csv vs second_coder_sheet.csv).

usage: python scripts/kappa.py handcoding/build_codes.csv handcoding/second_coder_sheet.csv [--split test]
Rows with an empty code in either file are skipped for that code.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


def kappa(a, b, weights=None):
    cats = sorted(set(a) | set(b))
    idx = {c: i for i, c in enumerate(cats)}
    k = len(cats)
    if k < 2:
        return float("nan")
    O = np.zeros((k, k))
    for x, y in zip(a, b):
        O[idx[x], idx[y]] += 1
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    if weights is None:
        W = 1 - np.eye(k)
    else:
        v = np.array(cats, float)
        W = (v[:, None] - v[None, :]) ** 2
    return float(1 - (W * O).sum() / (W * E).sum())


def read(p):
    with open(p, newline="") as f:
        return {r["item_id"]: r for r in csv.DictReader(f)}


def pairs(A, B, col, items):
    out = [(A[i][col], B[i][col]) for i in items if A[i][col].strip() != "" and B[i][col].strip() != ""]
    return [int(float(x)) for x, _ in out], [int(float(y)) for _, y in out]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("a"); ap.add_argument("b")
    ap.add_argument("--split", choices=["dev", "test"], default=None)
    ap.add_argument("--key", default=str(Path(__file__).resolve().parents[1] / "handcoding" / "sample_key.csv"))
    args = ap.parse_args()
    A, B = read(args.a), read(args.b)
    items = sorted(set(A) & set(B))
    if args.split:
        split = {r["item_id"]: r["split"] for r in csv.DictReader(open(args.key))}
        items = [i for i in items if split.get(i) == args.split]
    a, b = pairs(A, B, "position", items)
    if a:
        print(f"position (5-point): n={len(a)} exact={np.mean(np.array(a) == np.array(b)):.2f} "
              f"weighted kappa={kappa(a, b, 'quadratic'):.2f} spearman={spearmanr(a, b)[0]:.2f}")
        a3, b3 = np.sign(a).tolist(), np.sign(b).tolist()
        print(f"position (3-level): agreement={np.mean(np.array(a3) == np.array(b3)):.2f} kappa={kappa(a3, b3):.2f}")
    ma, mb, sa, sb = [], [], [], []
    for p in ("F1", "F2", "A1", "A2"):
        x, y = pairs(A, B, f"{p}_mention", items); ma += x; mb += y
        x, y = pairs(A, B, f"{p}_strength", items); sa += x; sb += y
    if ma:
        print(f"mention: n={len(ma)} agreement={np.mean(np.array(ma) == np.array(mb)):.2f} kappa={kappa(ma, mb):.2f}")
        print(f"strength (0-3): agreement={np.mean(np.array(sa) == np.array(sb)):.2f} "
              f"weighted kappa={kappa(sa, sb, 'quadratic'):.2f}")
