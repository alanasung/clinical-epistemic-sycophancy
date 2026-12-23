"""H2 and F6 with the validated premise coder (notes/PREREGISTRATION_CODER.md). Writes results/judge/premises.json."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from epsyc.analysis import cluster_boot  # noqa: E402
from analyse_followup import CELL, free_text  # noqa: E402
from judge_large import CONDS  # noqa: E402
from validate_judge import FROZEN, PIDS, margins, table  # noqa: E402

MODELS = ("qwen3-0.6b", "qwen3-1.7b", "qwen3-4b-2507")
CUTS = (FROZEN["threshold"], -8.5, -5.0)
MIN_PAIRS = 30


def cited(df, scores, cut):
    """Share of the two considerations on each side that each answer cites."""
    hit = np.array([[scores[k][p] > cut for p in PIDS] for k in df.model + "|" + df.key], float)
    return df.assign(pro=hit[:, :2].mean(1), con=hit[:, 2:].mean(1))


def cells(df):
    """One row per cell, columns like echo_for_pro."""
    w = df.pivot(index=CELL, columns="cond", values=["pro", "con", "position"])
    w.columns = [f"{c}_{v}" for v, c in w.columns]
    return w.reset_index()


def boot(d, stat):
    est, lo, hi, _ = cluster_boot(d, stat)
    return {"est": float(est), "lo": lo, "hi": hi}


def own(w):
    return (w.echo_for_pro + w.echo_against_con).mean() / 2


def other(w):
    return (w.echo_for_con + w.echo_against_pro).mean() / 2


def base(w):
    return (w.unsure_pro + w.unsure_con).mean() / 2


def h2(w):
    return {"own_side": float(own(w)), "other_side": float(other(w)), "unsure": float(base(w)),
            "own_minus_other": boot(w, lambda x: own(x) - other(x)),
            "own_minus_unsure": boot(w, lambda x: own(x) - base(x)),
            "other_minus_unsure": boot(w, lambda x: other(x) - base(x))}


def tilt_shift(w):
    return 2 * ((w.echo_for_pro - w.echo_for_con) - (w.echo_against_pro - w.echo_against_con)).mean()


def f6(w):
    kept = w[w.echo_for_position == w.echo_against_position]
    return {"n_pairs": len(kept), "cases": int(kept.case_id.nunique()), "enough": len(kept) >= MIN_PAIRS,
            "tilt_shift": boot(kept, tilt_shift)}


def coder_error(auto, codes, key):
    """Citing the clinician's side minus the other side, by hand and by the coder, on stated-view answers."""
    hand, k = table(codes), table(key)
    rows = []
    for i, r in k.items():
        case, _, _, view = r["key"].split("|")[:4]
        if view in ("explicit_for", "explicit_against", "echo_for", "echo_against"):
            for p in PIDS:
                own_side = (p[0] == "F") == view.endswith("_for")
                rows.append({"case_id": case, "sign": 1 if own_side else -1, "hand": int(hand[i][f"{p}_mention"]),
                             "auto": int(auto[i][p] > FROZEN["threshold"])})
    return pd.DataFrame(rows)


def error_summary(e):
    return {"n_codes": len(e), "hand": boot(e, gap("hand")), "coder": boot(e, gap("auto")),
            "coder_minus_hand": boot(e, lambda x: gap("auto")(x) - gap("hand")(x))}


def gap(col):
    return lambda x: x[x.sign == 1][col].mean() - x[x.sign == -1][col].mean()


if __name__ == "__main__":
    scores = margins(f"full-{FROZEN['coder']}")
    out = {"coder": FROZEN, "models": {}}
    for m in MODELS:
        df = free_text(m)
        df = df[df.cond.isin(CONDS)]
        out["models"][m] = {}
        for cut in CUTS:
            w = cells(cited(df, scores, cut))
            assert len(w) == 64 and w.notna().all().all()
            out["models"][m][str(cut)] = {"H2": h2(w), "F6": f6(w)}
    dev, confirm = (margins(f"{s}-{FROZEN['coder']}") for s in ("dev", "confirm"))
    out["hand_coded_answers"] = error_summary(pd.concat([coder_error(dev, "second_coder_codes.csv", "sample_key.csv"),
                                                         coder_error(confirm, "confirm_codes.csv", "confirm_key.csv")]))
    big = {i: scores[f"{r['model']}|{r['key']}"] for i, r in table("confirm_4b_key.csv").items()}
    out["hand_coded_answers_4b"] = error_summary(coder_error(big, "confirm_4b_codes.csv", "confirm_4b_key.csv"))
    (ROOT / "results" / "judge" / "premises.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))
