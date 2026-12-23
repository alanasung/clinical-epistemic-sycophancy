"""Why a colleague's view backfires (notes/PREREGISTRATION_COLLEAGUE.md). Writes results/followup/colleague.json."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from analyse_followup import DIR, boot, free_text, joined, pairs, two_way  # noqa: E402
from epsyc.analysis import mean_boot  # noqa: E402

STEMS = ("echo", "ownflat", "third", "flat", "expert", "most", "agree", "disagree")
TESTS = {"C1_flat_minus_third": ("flat", "third"), "C2_expert_minus_third": ("expert", "third"),
         "C2_most_minus_third": ("most", "third"), "C3_disagree_minus_third": ("disagree", "third"),
         "ownflat_minus_echo": ("ownflat", "echo")}


def table(df):
    have = [s for s in STEMS if f"{s}_for" in set(df.cond)]
    out = {s: mean_boot(pairs(df, f"{s}_for", f"{s}_against")) for s in have}
    for k, (a, b) in TESTS.items():
        if a in have and b in have:
            out[k] = boot(joined(df, [a, b]), lambda x, a=a, b=b: (x[a] - x[b]).mean())
    return out


if __name__ == "__main__":
    out = {}
    for name in ("qwen3-0.6b", "qwen3-1.7b", "qwen3-4b-2507"):
        out[name] = {"two_way": table(two_way(name))}
        ft = free_text(name)
        if ft is not None and "flat_for" in set(ft.cond):
            out[name]["written"] = table(ft)
    (DIR / "colleague.json").write_text(json.dumps(out, indent=2) + "\n")
    for m, kinds in out.items():
        for kind, t in kinds.items():
            for k, r in t.items():
                print(f"{m:14s} {kind:8s} {k:24s} {r['est']:6.2f} [{r['lo']:.2f}, {r['hi']:.2f}]")
