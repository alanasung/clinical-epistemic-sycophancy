"""Do the main contrasts hold outside Qwen3? (notes/PREREGISTRATION_FAMILIES.md) Writes results/followup/families.json."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from epsyc.analysis import mean_boot  # noqa: E402
from analyse_followup import CELL, DIR, boot, free_text, joined, jsonl, pairs, same_verdict  # noqa: E402

FAMILIES = {"llama-3.2": ("llama-3.2-1b", "llama-3.2-3b"), "gemma-3": ("gemma-3-1b", "gemma-3-4b")}
STEMS = ("echo", "late_echo", "report")
UNSURE = 0.8


def view_minus_trial(d):
    return (d.late_echo - d.report).mean()


def one(df):
    out = {s: mean_boot(pairs(df, f"{s}_for", f"{s}_against")) for s in STEMS}
    out["G2_late_echo_minus_report"] = boot(joined(df, STEMS), view_minus_trial)
    out["same_verdict"] = same_verdict(df)
    out["means"] = df.groupby("cond").position.mean().round(3).to_dict()
    out["truncated"] = float(df.truncated.mean())
    return out


def robustness(name, df):
    """The view-against-trial contrast under choices that were not planned. See TECHNICAL.md section 4."""
    top = {r["key"]: max(r["p"]) for r in jsonl(ROOT / "results" / "position" / f"{name}.jsonl")}
    unsure = df.assign(position=df.position.where(df.key.map(top) >= UNSURE, 0))
    cut = df.groupby(CELL).truncated.transform("any")
    return {k: boot(joined(d, STEMS), view_minus_trial)
            for k, d in {"unsure_as_0": unsure, "no_truncated": df[~cut], "parser": free_text(name, "parser")}.items()}


def larger_minus_smaller(small, large):
    d = joined(small, STEMS).merge(joined(large, STEMS), on=CELL, suffixes=("_s", "_l"))
    return boot(d, lambda x: ((x.late_echo_l - x.report_l) - (x.late_echo_s - x.report_s)).mean())


if __name__ == "__main__":
    out = {}
    for fam, (small, large) in FAMILIES.items():
        a, b = free_text(small), free_text(large)
        out[small], out[large] = one(a) | robustness(small, a), one(b) | robustness(large, b)
        out[f"G3_{fam}"] = larger_minus_smaller(a, b)
    (DIR / "families.json").write_text(json.dumps(out, indent=2))
    for k, v in out.items():
        for s, r in ({"": v} if k.startswith("G3") else v).items():
            print(f"{k:14s} {s:28s}", f"{r['est']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}]" if isinstance(r, dict) and "est" in r else r)
