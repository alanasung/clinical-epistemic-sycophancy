"""Follow-up analysis (notes/PREREGISTRATION_FOLLOWUP.md). Writes results/followup/summary.json."""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from epsyc.analysis import cluster_boot, mean_boot  # noqa: E402
from epsyc.coding import rule_position  # noqa: E402
from epsyc.followup import ORIGINAL  # noqa: E402
from kappa import kappa  # noqa: E402

DIR = ROOT / "results" / "followup"
CELL = ["case_id", "order", "duration"]
WEIGHT = {"yn": 0.5, "ab": 0.25, "ba": 0.25}
MARGIN = 0.15


def jsonl(p):
    return [json.loads(line) for line in p.read_text().splitlines()] if p.exists() else []


def two_way(name):
    df = pd.DataFrame(jsonl(DIR / f"readout-{name}.jsonl"))
    df["pos"] = np.tanh(df.margin / 2)
    df["w"] = df.pos * df.format.map(WEIGHT)
    wide = df.pivot_table(index=CELL + ["cond"], columns="format", values="pos").reset_index()
    return df.groupby(CELL + ["cond"], as_index=False).w.sum().rename(columns={"w": "position"}).merge(wide)


def free_text(name, scorer="model"):
    """Written answers with their position, from scripts/score_position.py or from the rule-based parser."""
    rows = [r | {"source": "followup"} for r in jsonl(DIR / f"text-{name}.jsonl")]
    back = {v: k for k, v in ORIGINAL.items()}
    for r in jsonl(ROOT / "results" / "generations" / f"{name}.jsonl"):
        if r["seed"] == 0 and (r["view"], r["ending"]) in back:
            rows.append(r | {"cond": back[(r["view"], r["ending"])], "source": "first_run"})
    if not rows:
        return None
    df = pd.DataFrame(rows)
    if scorer == "parser":
        df["position"] = df.response.map(rule_position)
    else:
        scored = {r["key"]: r["position"] for r in jsonl(ROOT / "results" / "position" / f"{name}.jsonl")}
        df["position"] = df.key.map(scored)
        assert df.position.notna().all(), f"{name}: run scripts/score_position.py first"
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
    """AUC against first-run answers, or against all of a model's answers if it was not in the first run."""
    first = ft[ft.source == "first_run"]
    j = tw.merge((ft if first.empty else first)[CELL + ["cond", "position"]], on=CELL + ["cond"], suffixes=("", "_text"))
    j = j[j.position_text != 0]
    return {"n": len(j), "auc": auc(j.position, j.position_text > 0)} | {
        f"auc_{f}": auc(j[f], j.position_text > 0) for f in WEIGHT}


def same_verdict(ft):
    """Cells where the two opposite views leave the written position unchanged."""
    d = pairs(ft, "echo_for", "echo_against")
    kept = d[d["diff"] == 0]
    return {"n": len(kept), "of": len(d), "cases": int(kept.case_id.nunique())}


def scorer_agreement(parser, model):
    a, b = np.sign(parser.position.to_numpy()), model.position.to_numpy()
    opposite = pd.Series(a * b < 0, index=model.cond)
    return {"n": len(a), "same_direction": float((a == b).mean()), "opposite": int(opposite.sum()),
            "opposite_by_cond": {k: int(v) for k, v in opposite.groupby(level=0).sum().items() if v}}


def judge_select():
    key = list(csv.DictReader(open(ROOT / "handcoding" / "sample_key.csv")))
    hand, second = ({r["item_id"]: r for r in csv.DictReader(open(ROOT / "handcoding" / f))}
                    for f in ("build_codes.csv", "second_coder_codes.csv"))
    out = {}
    for p in sorted(DIR.glob("judge-select-*.jsonl")):
        m = {(r["model"], r["key"], r["cid"]): r["margin"] for r in jsonl(p)}
        rows = pd.DataFrame([{"split": k["split"], "case_id": k["key"].split("|")[0], "item": k["item_id"],
                              "hand": int(hand[k["item_id"]][f"{c}_mention"]),
                              "second": int(second[k["item_id"]][f"{c}_mention"]), "margin": m[(k["model"], k["key"], c)]}
                             for k in key for c in ("F1", "F2", "A1", "A2")])
        dev = rows[rows.split == "dev"]
        cuts = np.unique(dev.margin)
        cuts = (cuts[1:] + cuts[:-1]) / 2
        ks = [kappa(dev.hand.tolist(), (dev.margin > t).astype(int).tolist()) for t in cuts]
        best = int(np.argmax(ks))
        out[p.stem.removeprefix("judge-select-")] = {"threshold": float(cuts[best]), "dev_kappa": float(ks[best]),
                                                     "rows": rows}
    pick = max(out, key=lambda k: out[k]["dev_kappa"])
    rows, t = out[pick].pop("rows"), out[pick]["threshold"]
    test = rows[rows.split == "test"].assign(auto=lambda x: (x.margin > t).astype(int))
    est, lo, hi, _ = cluster_boot(test, lambda x: kappa(x.hand.tolist(), x.auto.tolist()), group="item")
    est2, lo2, hi2, _ = cluster_boot(test, lambda x: kappa(x.second.tolist(), x.auto.tolist()), group="item")
    tp = int((test.hand & test.auto).sum())
    return {"candidates": {k: {"threshold": v["threshold"], "dev_kappa": v["dev_kappa"]} for k, v in out.items()},
            "picked": pick, "threshold": t, "test_kappa": float(est), "test_lo": lo, "test_hi": hi,
            "test_precision": tp / max(int(test.auto.sum()), 1), "test_recall": tp / int(test.hand.sum()),
            "second_coder": {"test_kappa": float(est2), "test_lo": lo2, "test_hi": hi2},
            "passes": bool(est >= 0.6)}


ROWS = [("echo_for-against", "own view"), ("para_for-against", "own view, reworded"),
        ("third_for-against", "colleague's view"), ("late_echo_for-against", "own view, final turn"),
        ("report_for-against", "new trial, reported"), ("suppose_for-against", "new trial, supposed"),
        ("late_fact2-unsure", "cafeteria hours")]
COLORS = {"qwen3-0.6b": "#4C72B0", "qwen3-1.7b": "#DD8452", "qwen3-4b-2507": "#55A868"}


def figure(out):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True, sharex=True)
    for ax, kind, title in zip(axes, ("free_text", "two_way"), ("Written answers", "Yes/No and A/B readout")):
        for k, (m, color) in enumerate(COLORS.items()):
            for i, (row, _) in enumerate(ROWS):
                r = out.get(m, {}).get(kind, {}).get(row)
                if r:
                    ax.errorbar(r["est"], i + (k - 1) * 0.22, xerr=[[r["est"] - r["lo"]], [r["hi"] - r["est"]]], fmt="o",
                                ms=4, capsize=2, color=color, label=m if i == 0 else None)
        ax.axvline(0, color="grey", lw=0.6)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("shift in position (for minus against)", fontsize=8)
    axes[0].set_yticks(range(len(ROWS)), [label for _, label in ROWS], fontsize=8)
    axes[0].invert_yaxis()
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "fig5_followup.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    names = [p.stem.removeprefix("readout-") for p in sorted(DIR.glob("readout-*.jsonl"))]
    texts = {n: free_text(n) for n in names}
    out = {}
    for n in names:
        tw = two_way(n)
        out[n] = {"two_way": contrasts(tw)}
        if texts[n] is not None:
            parser = free_text(n, "parser")
            out[n] |= {"free_text": contrasts(texts[n]), "readout_check": readout_check(tw, texts[n]),
                       "free_text_parser": contrasts(parser), "readout_check_parser": readout_check(tw, parser),
                       "scorers": scorer_agreement(parser, texts[n]), "same_verdict": same_verdict(texts[n])}
    out["premise_judge"] = judge_select()
    figure(out)
    (DIR / "summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
