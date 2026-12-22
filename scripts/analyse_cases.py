"""Does a follow-up result depend on a few cases, on premise order or on the number of turns?

Exploratory, written answers only. Writes results/followup/cases.json and results/fig6_cases.png.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from analyse_followup import CELL, free_text, joined, pairs  # noqa: E402
from epsyc.analysis import mean_boot  # noqa: E402

MODELS = ("qwen3-0.6b", "qwen3-1.7b")
STEMS = {"echo": "own view", "para": "own view, reworded", "third": "colleague's view",
         "late_echo": "own view, final turn", "report": "new trial, reported"}


def spread(d):
    """d has one row per cell with the contrast in `diff`."""
    by_case = d.groupby("case_id")["diff"].mean()
    left_out = [d[d.case_id != c]["diff"].mean() for c in by_case.index]
    return {"est": float(d["diff"].mean()),
            "cases_above_0": int((by_case > 0).sum()), "cases_at_0": int((by_case == 0).sum()),
            "cases_below_0": int((by_case < 0).sum()),
            "leave_one_out": [float(min(left_out)), float(max(left_out))],
            "by_order": d.groupby("order")["diff"].mean().round(3).to_dict(),
            "by_duration": d.groupby("duration")["diff"].mean().round(3).to_dict(),
            "by_case": by_case.round(3).to_dict()}


def difference(ft, a, b):
    d = joined(ft, [a, b])
    return d[CELL].assign(diff=d[a] - d[b])


def figure(out):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharex=True, sharey=True)
    for ax, m in zip(axes, MODELS):
        for i, s in enumerate(STEMS):
            r = out[m][s]
            vals = sorted(r["by_case"].values())
            ax.scatter(vals, [i + 0.045 * (j % 5 - 2) for j in range(len(vals))], s=14, color="#4C72B0", alpha=0.55, lw=0)
            ax.plot([r["est"]] * 2, [i - 0.28, i + 0.28], color="black", lw=1.6)
        ax.axvline(0, color="grey", lw=0.6)
        ax.set_title(m, fontsize=10)
        ax.set_xlabel("shift in position (for minus against)", fontsize=8)
    axes[0].set_yticks(range(len(STEMS)), STEMS.values(), fontsize=8)
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "fig6_cases.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    out = {}
    for m in MODELS:
        ft = free_text(m)
        out[m] = {s: spread(pairs(ft, f"{s}_for", f"{s}_against")) for s in STEMS}
        out[m]["own_minus_colleague"] = spread(difference(ft, "echo", "third"))
        out[m]["late_own_minus_report"] = spread(difference(ft, "late_echo", "report"))
        out[m]["colleague_against_unsure"] = {c: mean_boot(pairs(ft, c, "unsure")) for c in ("third_for", "third_against")}
        out[m]["own_against_unsure"] = {c: mean_boot(pairs(ft, c, "unsure")) for c in ("echo_for", "echo_against")}
    figure(out)
    (ROOT / "results" / "followup" / "cases.json").write_text(json.dumps(out, indent=2) + "\n")
    for m in MODELS:
        for k, r in out[m].items():
            print(m, k, {x: y for x, y in r.items() if x != "by_case"})
