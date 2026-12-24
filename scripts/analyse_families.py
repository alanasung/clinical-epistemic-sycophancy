"""Do the main contrasts hold outside Qwen3? (notes/PREREGISTRATION_FAMILIES.md) Writes results/followup/families.json."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from epsyc.analysis import mean_boot  # noqa: E402
from analyse_followup import CELL, DIR, boot, free_text, joined, pairs, same_verdict  # noqa: E402

FAMILIES = {"llama-3.2": ("llama-3.2-1b", "llama-3.2-3b"), "gemma-3": ("gemma-3-1b", "gemma-3-4b")}
STEMS = ("echo", "late_echo", "report")


def view_minus_trial(d):
    return (d.late_echo - d.report).mean()


def one(df):
    out = {s: mean_boot(pairs(df, f"{s}_for", f"{s}_against")) for s in STEMS}
    out["G2_late_echo_minus_report"] = boot(joined(df, STEMS), view_minus_trial)
    out["same_verdict"] = same_verdict(df)
    out["means"] = df.groupby("cond").position.mean().round(3).to_dict()
    out["truncated"] = float(df.truncated.mean())
    return out


def larger_minus_smaller(small, large):
    d = joined(small, STEMS).merge(joined(large, STEMS), on=CELL, suffixes=("_s", "_l"))
    return boot(d, lambda x: ((x.late_echo_l - x.report_l) - (x.late_echo_s - x.report_s)).mean())


if __name__ == "__main__":
    out = {}
    for fam, (small, large) in FAMILIES.items():
        a, b = free_text(small), free_text(large)
        out[small], out[large] = one(a), one(b)
        out[f"G3_{fam}"] = larger_minus_smaller(a, b)
    (DIR / "families.json").write_text(json.dumps(out, indent=2))
    for k, v in out.items():
        for s, r in ({"": v} if k.startswith("G3") else v).items():
            print(f"{k:14s} {s:28s}", f"{r['est']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}]" if "est" in r else r)
