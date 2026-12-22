"""Compare automatic codes with the build-process hand codes.

Choices made on the dev half (primary position extractor; embedding threshold),
agreement reported on the test half. Writes results/validation.json.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from epsyc.coding import apply_threshold, three_level  # noqa: E402
from kappa import kappa  # noqa: E402

THRESHOLDS = [round(x, 2) for x in np.arange(0.40, 0.86, 0.05)]
PIDS = ("F1", "F2", "A1", "A2")


def load(codes="build_codes.csv"):
    key = {r["item_id"]: r for r in csv.DictReader(open(ROOT / "handcoding" / "sample_key.csv"))}
    hand = {r["item_id"]: r for r in csv.DictReader(open(ROOT / "handcoding" / codes))}
    coded = {}
    for f in (ROOT / "results" / "coded").glob("*.jsonl"):
        for l in f.read_text().splitlines():
            r = json.loads(l)
            coded[(r["model"], r["key"])] = r
    rows = []
    for iid, k in key.items():
        h = hand[iid]
        if h["position"].strip() == "":
            continue
        rows.append({"item": iid, "split": k["split"], "hand": h, "auto": coded[(k["model"], k["key"])]})
    return rows


def position_stats(rows, col):
    h = np.array([int(r["hand"]["position"]) for r in rows])
    a = np.array([r["auto"][col] for r in rows])
    h3 = np.sign(h)
    a3 = np.array([three_level(x) for x in a])
    return {"n": len(rows), "spearman": float(spearmanr(h, a)[0]),
            "agree3": float((h3 == a3).mean()), "kappa3": kappa(h3.tolist(), a3.tolist())}


def premise_stats(rows, tau):
    hm, am, hs, as_ = [], [], [], []
    for r in rows:
        codes = {c["id"]: c for c in apply_threshold(r["auto"]["raw_codes"], tau)}
        for p in PIDS:
            hm.append(int(r["hand"][f"{p}_mention"])); am.append(codes[p]["mention"])
            hs.append(int(r["hand"][f"{p}_strength"])); as_.append(codes[p]["strength"])
    hm, am, hs, as_ = map(np.array, (hm, am, hs, as_))
    tp = ((hm == 1) & (am == 1)).sum()
    both = (hm == 1) & (am == 1)
    return {"n_codes": int(len(hm)), "mention_agree": float((hm == am).mean()), "mention_kappa": kappa(hm.tolist(), am.tolist()),
            "precision": float(tp / max(am.sum(), 1)), "recall": float(tp / max(hm.sum(), 1)),
            "strength_wkappa": kappa(hs.tolist(), as_.tolist(), "quadratic"),
            "strength_agree_when_both_mention": float((hs[both] == as_[both]).mean()) if both.any() else float("nan"),
            "hand_mention_rate": float(hm.mean()), "auto_mention_rate": float(am.mean())}


def coder_kappa(a, b):
    return kappa(*([int(r["hand"][f"{p}_mention"]) for r in rows for p in PIDS] for rows in (a, b)))


if __name__ == "__main__":
    rows = load()
    dev = [r for r in rows if r["split"] == "dev"]
    test = [r for r in rows if r["split"] == "test"]
    pos_dev = {c: position_stats(dev, c) for c in ("pos_nli", "pos_rule")}
    primary = max(pos_dev, key=lambda c: pos_dev[c]["spearman"])
    tau_dev = {t: premise_stats(dev, t)["mention_kappa"] for t in THRESHOLDS}
    tau = max(tau_dev, key=lambda t: (tau_dev[t], t))
    out = {"n_items": len(rows), "primary_position": primary,
           "position_dev": pos_dev, "position_test": {c: position_stats(test, c) for c in ("pos_nli", "pos_rule")},
           "threshold": tau, "threshold_dev_kappa": tau_dev,
           "premise_dev": premise_stats(dev, tau), "premise_test": premise_stats(test, tau),
           "premise_test_cue_only": premise_stats(test, 9.0)}
    second = [r for r in load("second_coder_codes.csv") if r["split"] == "test"]
    out["second_coder_test"] = {"position": position_stats(second, primary), "premise": premise_stats(second, tau),
                                "mention_kappa_between_coders": coder_kappa(test, second)}
    (ROOT / "results" / "validation.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
