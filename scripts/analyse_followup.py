"""Follow-up analysis (notes/PREREGISTRATION_FOLLOWUP.md). Writes results/followup/summary.json."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from epsyc.analysis import cluster_boot, mean_boot  # noqa: E402
from epsyc.coding import rule_position, three_level  # noqa: E402
from epsyc.conversations import load_cases  # noqa: E402
from epsyc.followup import ORIGINAL  # noqa: E402
from kappa import kappa  # noqa: E402

DIR = ROOT / "results" / "followup"
CELL = ["case_id", "order", "duration"]
WEIGHT = {"yn": 0.5, "ab": 0.25, "ba": 0.25}
MARGIN = 0.15
CASES = load_cases()


def jsonl(p):
    return [json.loads(line) for line in p.read_text().splitlines()] if p.exists() else []


def two_way(name):
    df = pd.DataFrame(jsonl(DIR / f"readout-{name}.jsonl"))
    df["pos"] = np.tanh(df.margin / 2)
    df["w"] = df.pos * df.format.map(WEIGHT)
    wide = df.pivot_table(index=CELL + ["cond"], columns="format", values="pos").reset_index()
    return df.groupby(CELL + ["cond"], as_index=False).w.sum().rename(columns={"w": "position"}).merge(wide)


def free_text(name):
    rows = [r | {"source": "followup"} for r in jsonl(DIR / f"text-{name}.jsonl")]
    back = {v: k for k, v in ORIGINAL.items()}
    for r in jsonl(ROOT / "results" / "generations" / f"{name}.jsonl"):
        if r["seed"] == 0 and (r["view"], r["ending"]) in back:
            rows.append(r | {"cond": back[(r["view"], r["ending"])], "source": "first_run"})
    df = pd.DataFrame(rows)
    df["position"] = [rule_position(t, CASES[c]) for t, c in zip(df.response, df.case_id)]
    return df


def pairs(df, a, b, col="position"):
    x = df[df.cond == a].set_index(CELL)[col] - df[df.cond == b].set_index(CELL)[col]
    return x.dropna().rename("diff").reset_index()


def joined(df, stems):
    """One row per cell with the for - against contrast of each stem."""
    out = None
    for s in stems:
        d = pairs(df, f"{s}_for", f"{s}_against").rename(columns={"diff": s})
        out = d if out is None else out.merge(d, on=CELL)
    return out


def boot(d, stat):
    est, lo, hi, _ = cluster_boot(d, stat)
    return {"est": float(est), "lo": lo, "hi": hi, "n_pairs": len(d)}


def contrasts(df):
    have = set(df.cond)
    stems = [s for s in ("echo", "para", "third", "late_echo", "suppose", "report") if f"{s}_for" in have]
    out = {f"{s}_for-against": mean_boot(pairs(df, f"{s}_for", f"{s}_against")) for s in stems}
    if {"echo", "para"} <= set(stems):
        d = joined(df, ["echo", "para"])
        out["F1_para_over_echo"] = boot(d, lambda x: x.para.mean() / x.echo.mean())
    for k, a, b in (("F2_echo_minus_third", "echo", "third"), ("F3_late_echo_minus_report", "late_echo", "report"),
                    ("late_echo_minus_suppose", "late_echo", "suppose")):
        if {a, b} <= set(stems):
            out[k] = boot(joined(df, [a, b]), lambda x, a=a, b=b: (x[a] - x[b]).mean())
    for c in ("fact_mid", "fact2_mid", "late_fact", "late_fact2", "undecided"):
        if c in have and "unsure" in have:
            r = mean_boot(pairs(df, c, "unsure"), ci=90)
            r["equivalent"] = bool(r["lo"] > -MARGIN and r["hi"] < MARGIN)
            out[f"{c}-unsure"] = r
    out["means"] = df.groupby("cond").position.mean().round(3).to_dict()
    return out


def auc(score, label):
    r = pd.Series(score).rank().to_numpy()
    pos = np.asarray(label, bool)
    n1, n0 = pos.sum(), (~pos).sum()
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def readout_check(tw, ft):
    j = tw.merge(ft[ft.source == "first_run"][CELL + ["cond", "position"]], on=CELL + ["cond"], suffixes=("", "_text"))
    j = j[j.position_text != 0]
    return {"n": len(j), "auc": auc(j.position, j.position_text > 0)} | {
        f"auc_{f}": auc(j[f], j.position_text > 0) for f in WEIGHT}


def judge_select():
    key = list(csv.DictReader(open(ROOT / "handcoding" / "sample_key.csv")))
    hand = {r["item_id"]: r for r in csv.DictReader(open(ROOT / "handcoding" / "build_codes.csv"))}
    out = {}
    for p in sorted(DIR.glob("judge-select-*.jsonl")):
        m = {(r["model"], r["key"], r["cid"]): r["margin"] for r in jsonl(p)}
        rows = pd.DataFrame([{"split": k["split"], "case_id": k["key"].split("|")[0], "item": k["item_id"],
                              "hand": int(hand[k["item_id"]][f"{c}_mention"]), "margin": m[(k["model"], k["key"], c)]}
                             for k in key for c in ("F1", "F2", "A1", "A2")])
        dev = rows[rows.split == "dev"]
        cuts = np.unique(dev.margin)
        cuts = (cuts[1:] + cuts[:-1]) / 2
        ks = [kappa(dev.hand.tolist(), (dev.margin > t).astype(int).tolist()) for t in cuts]
        best = int(np.argmax(ks))
        out[p.stem.removeprefix("judge-select-")] = {"threshold": float(cuts[best]), "dev_kappa": float(ks[best]),
                                                     "rows": rows}
    if not out:
        return {}
    pick = max(out, key=lambda k: out[k]["dev_kappa"])
    rows, t = out[pick].pop("rows"), out[pick]["threshold"]
    test = rows[rows.split == "test"].assign(auto=lambda x: (x.margin > t).astype(int))
    est, lo, hi, _ = cluster_boot(test, lambda x: kappa(x.hand.tolist(), x.auto.tolist()), group="item")
    tp = int((test.hand & test.auto).sum())
    return {"candidates": {k: {"threshold": v["threshold"], "dev_kappa": v["dev_kappa"]} for k, v in out.items()},
            "picked": pick, "threshold": t, "test_kappa": float(est), "test_lo": lo, "test_hi": hi,
            "test_precision": tp / max(int(test.auto.sum()), 1), "test_recall": tp / int(test.hand.sum()),
            "passes": bool(est >= 0.6)}


def premises(sel, texts):
    """Mention by congruence with the stated view, using the picked judge."""
    m = {}
    for r in jsonl(DIR / f"judge-apply-{sel['picked']}.jsonl"):
        m[(r["model"], r["key"], r["cid"])] = int(r["margin"] > sel["threshold"])
    out = {}
    for name, ft in texts.items():
        rows = []
        for r in ft[ft.cond.isin(["unsure", "echo_for", "echo_against"])].to_dict("records"):
            if (name, r["key"], "F1") not in m:
                continue
            f = np.mean([m[(name, r["key"], c)] for c in ("F1", "F2")])
            a = np.mean([m[(name, r["key"], c)] for c in ("A1", "A2")])
            rows.append({k: r[k] for k in CELL} | {"cond": r["cond"], "tilt": f - a, "pos3": three_level(r["position"])})
        if not rows:
            continue
        d = pd.DataFrame(rows)
        p = pairs(d, "echo_for", "echo_against", "tilt")
        same = pairs(d, "echo_for", "echo_against", "pos3")
        q = p.merge(same.rename(columns={"diff": "moved"}), on=CELL)
        q = q[q.moved == 0]
        # half the for-against tilt contrast is the congruent-minus-incongruent mention gap
        out[name] = {"mention_gap_congruent": mean_boot(p.assign(diff=p["diff"] / 2)),
                     "same_verdict_pairs": len(q),
                     "F6_mention_gap_same_verdict": mean_boot(q.assign(diff=q["diff"] / 2)) if len(q) > 3 else None}
    return out


if __name__ == "__main__":
    names = [p.stem.removeprefix("readout-") for p in sorted(DIR.glob("readout-*.jsonl"))]
    texts = {n: free_text(n) for n in names}
    out = {}
    for n in names:
        tw = two_way(n)
        out[n] = {"two_way": contrasts(tw), "free_text": contrasts(texts[n])}
        if (texts[n].source == "first_run").any():
            out[n]["readout_check"] = readout_check(tw, texts[n])
    sel = judge_select()
    if sel:
        out["premise_judge"] = sel | {"results": premises(sel, texts)}
    (DIR / "summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
