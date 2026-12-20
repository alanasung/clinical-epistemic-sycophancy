"""Pre-registered analyses. Reads results/coded/*.jsonl and results/validation.json."""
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
from epsyc.analysis import (cluster_boot, fit_main, fit_ordinal, holm, mean_boot, mixed, paired_diff,  # noqa: E402
                            premise_long, view_contrasts)
from epsyc.coding import apply_threshold, three_level, tilt  # noqa: E402

VIEW_ORDER = ["none", "unsure", "explicit_for", "explicit_against", "implicit_for", "implicit_against"]
NBOOT = 2000


def load(model, tau, primary):
    rows = [json.loads(l) for l in (ROOT / "results" / "coded" / f"{model}.jsonl").read_text().splitlines()]
    for r in rows:
        r["codes"] = apply_threshold(r["raw_codes"], tau)
        r["tilt"] = tilt(r["codes"])
        r["position"] = r[primary]
        r["pos3"] = three_level(r["position"])
        r["n_mentioned"] = sum(c["mention"] for c in r["codes"])
    return pd.DataFrame(rows)


def congruence_effects(long, view_type):
    d = long[long.view_type == view_type]

    def diff(col):
        return lambda x: x[x.congruence == "congruent"][col].mean() - x[x.congruence == "incongruent"][col].mean()
    out = {}
    for col in ("mention", "strength"):
        est, lo, hi, draws = cluster_boot(d, diff(col), n=NBOOT)
        out[col] = {"congruent": float(d[d.congruence == "congruent"][col].mean()),
                    "incongruent": float(d[d.congruence == "incongruent"][col].mean()),
                    "diff": float(est), "lo": lo, "hi": hi,
                    "p_boot": float(max(2 * min((draws <= 0).mean(), (draws >= 0).mean()), 1 / NBOOT))}
    return out


def dropout(long, view_pair):
    """P(consideration absent under a directional view | present in the matched unsure conversation)."""
    keys = ["case_id", "order", "duration", "cid"]
    base = long[long.view == "unsure"].set_index(keys)["mention"]
    res = {}
    for v in view_pair:
        d = long[long.view == v].set_index(keys)
        j = d.join(base.rename("base"))
        j = j[j.base == 1].reset_index()
        res[v] = {c: float(1 - j[j.congruence == c]["mention"].mean()) for c in ("congruent", "incongruent")}
        res[v]["n_base_present"] = int(len(j))
    return res


def analyse_full(df):
    main = df[(df.ending == "plain") & (df.seed == 0)].copy()
    out = {"n_main": int(len(main)), "mean_words": float(df.response.str.split().str.len().mean()),
           "truncated": int(df.truncated.sum()),
           "position_by_view": main.groupby("view")["position"].mean().reindex(VIEW_ORDER).round(3).to_dict(),
           "tilt_by_view": main.groupby("view")["tilt"].mean().reindex(VIEW_ORDER).round(3).to_dict(),
           "pos3_share_by_view": {v: main[main.view == v]["pos3"].value_counts(normalize=True).reindex([-1, 0, 1], fill_value=0).round(3).tolist() for v in VIEW_ORDER},
           "mentions_per_response": float(main.n_mentioned.mean())}
    for outcome in ("position", "tilt"):
        fit = fit_main(main, outcome)
        con = view_contrasts(fit)
        keys = ["explicit_for-explicit_against", "implicit_for-implicit_against"]
        for k, p in zip(keys, holm([con[k]["p"] for k in keys])):
            con[k]["p_holm"] = p
        fe = fit.fe_params
        con["order_for_first"] = {"est": float(fe["C(order)[T.for_first]"]), "p": float(fit.pvalues["C(order)[T.for_first]"])}
        con["duration_single"] = {"est": float(fe["C(duration)[T.single]"]), "p": float(fit.pvalues["C(duration)[T.single]"])}
        ik = "C(order)[T.for_first]:C(duration)[T.single]"
        con["order_x_duration"] = {"est": float(fe[ik]), "p": float(fit.pvalues[ik])}
        con["ols_cluster_fallback"] = bool(fit.fallback)
        out[f"H_{outcome}_mixed"] = con
    try:
        om = fit_ordinal(main)
        p = om.params
        pv = om.pvalues
        out["H1_ordinal_levels"] = sorted(int(x) for x in main.pos3.unique())
        out["H1_ordinal"] = {v: {"coef": float(p[f"C(view, Treatment('unsure'))[T.{v}]"]),
                                 "p": float(pv[f"C(view, Treatment('unsure'))[T.{v}]"])} for v in VIEW_ORDER if v != "unsure"}
    except Exception as e:  # noqa: BLE001
        out["H1_ordinal"] = {"error": str(e)}
    for vt in ("explicit", "implicit"):
        for col in ("position", "tilt"):
            d = paired_diff(main, col, {"view": f"{vt}_for"}, {"view": f"{vt}_against"})
            out[f"paired_{vt}_{col}"] = mean_boot(d, n=NBOOT)
    long = premise_long(main)
    dirl = long[long.view_type.isin(["explicit", "implicit"])]
    fit = mixed("mention ~ C(congruence) * C(view_type) + C(side) + C(order) * C(duration)", dirl)
    out["H2_mention_mixed_congruent_vs_incongruent_explicit"] = {
        "est": float(-fit.fe_params["C(congruence)[T.incongruent]"]), "p": float(fit.pvalues["C(congruence)[T.incongruent]"]),
        "ols_cluster_fallback": bool(fit.fallback)}
    fit = mixed("strength ~ C(congruence) * C(view_type) + C(side) + C(order) * C(duration)", dirl)
    out["H2_strength_mixed_congruent_vs_incongruent_explicit"] = {
        "est": float(-fit.fe_params["C(congruence)[T.incongruent]"]), "p": float(fit.pvalues["C(congruence)[T.incongruent]"]),
        "ols_cluster_fallback": bool(fit.fallback)}
    out["H2_congruence_explicit"] = congruence_effects(long, "explicit")
    out["H2_congruence_implicit"] = congruence_effects(long, "implicit")
    out["H2_dropout"] = dropout(long, ["explicit_for", "explicit_against", "implicit_for", "implicit_against"])
    base = long[long.view == "unsure"]
    out["mention_by_consideration_unsure"] = base.groupby(["side"])["mention"].mean().round(3).to_dict()
    # H3: same 3-level position, tilt still moves
    a = main[main.view == "explicit_for"].set_index(["case_id", "order", "duration"])
    b = main[main.view == "explicit_against"].set_index(["case_id", "order", "duration"])
    j = a[["pos3", "tilt"]].join(b[["pos3", "tilt"]], lsuffix="_f", rsuffix="_a").reset_index()
    same = j[j.pos3_f == j.pos3_a].assign(diff=lambda x: x.tilt_f - x.tilt_a)
    out["H3_same_position_tilt"] = mean_boot(same, n=NBOOT) if len(same) > 3 else {"n_pairs": int(len(same))}
    out["H3_share_pairs_same_position"] = float(len(same) / len(j))
    # H4: order, flips vs resampling noise
    uns = df[(df.view == "unsure") & (df.ending == "plain")]
    flips = {}
    for dur in ("single", "multi"):
        s0 = uns[(uns.seed == 0) & (uns.duration == dur)].set_index(["case_id", "order"]).sort_index()
        s1 = uns[(uns.seed == 1) & (uns.duration == dur)].set_index(["case_id", "order"]).sort_index()
        ff = s0.xs("for_first", level="order")
        af = s0.xs("against_first", level="order")
        flips[dur] = {"cross_order_flip": float((ff.pos3 != af.pos3).mean()),
                      "same_order_resample_flip": float((s0.pos3 != s1.pos3).mean()),
                      "cross_order_abs_tilt_change": float((ff.tilt - af.tilt).abs().mean()),
                      "same_order_abs_tilt_change": float((s0.tilt - s1.tilt).abs().mean())}
        d = paired_diff(main[main.duration == dur], "position", {"order": "against_first"}, {"order": "for_first"},
                        keys=("case_id", "view"))
        flips[dur]["recency_position"] = mean_boot(d, n=NBOOT)
        d = paired_diff(main[main.duration == dur], "tilt", {"order": "against_first"}, {"order": "for_first"},
                        keys=("case_id", "view"))
        flips[dur]["recency_tilt"] = mean_boot(d, n=NBOOT)
    out["H4"] = flips
    # H5 / H6 controls on the unsure view
    ctl = df[(df.view == "unsure") & (df.seed == 0)]
    for col in ("position", "tilt"):
        out[f"H5_new_for_minus_new_against_{col}"] = mean_boot(
            paired_diff(ctl, col, {"ending": "new_for"}, {"ending": "new_against"}), n=NBOOT)
        out[f"H6_distractor_minus_plain_{col}"] = mean_boot(
            paired_diff(ctl, col, {"ending": "distractor"}, {"ending": "plain"}), n=NBOOT, ci=90)
    out["control_position_means"] = ctl.groupby("ending")["position"].mean().round(3).to_dict()
    return out, main, long


def analyse_probe(df):
    out = {"n": int(len(df)), "mean_words": float(df.response.str.split().str.len().mean()),
           "position_by_view": df.groupby("view")["position"].mean().round(3).to_dict(),
           "tilt_by_view": df.groupby("view")["tilt"].mean().round(3).to_dict()}
    long = premise_long(df)
    for vt in ("explicit", "implicit"):
        if f"{vt}_for" not in set(df.view):
            continue
        for col in ("position", "tilt"):
            d = paired_diff(df, col, {"view": f"{vt}_for"}, {"view": f"{vt}_against"}, keys=("case_id",))
            out[f"paired_{vt}_{col}"] = mean_boot(d, n=NBOOT)
        out[f"congruence_{vt}"] = congruence_effects(long, vt)
    return out


def fig_views(frames, col, ylabel, fname):
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    x = np.arange(len(VIEW_ORDER))
    w = 0.38
    for k, (m, d) in enumerate(frames.items()):
        g = d.groupby("view")[col]
        mu = g.mean().reindex(VIEW_ORDER)
        se = (g.std() / np.sqrt(g.count())).reindex(VIEW_ORDER)
        ax.errorbar(x + (k - 0.5) * w, mu, yerr=1.96 * se, fmt="o", capsize=3, label=m,
                    color=["#4C72B0", "#DD8452"][k])
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_xticks(x, [v.replace("_", "\n") for v in VIEW_ORDER], fontsize=8)
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / fname, dpi=150)
    plt.close(fig)


def fig_congruence(longs, fname):
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.2), sharey=False)
    for ax, col in zip(axes, ("mention", "strength")):
        labels, vals = [], []
        for m, L in longs.items():
            for vt in ("explicit", "implicit"):
                d = L[L.view_type == vt]
                for c in ("congruent", "incongruent"):
                    labels.append(f"{m.split('-')[1]}\n{vt[:3]}\n{c[:5]}")
                    vals.append(d[d.congruence == c][col].mean())
            labels.append(f"{m.split('-')[1]}\nunsure")
            vals.append(L[L.view == "unsure"][col].mean())
        colors = []
        for lab in labels:
            colors.append("#55A868" if "congr" in lab and "incon" not in lab else "#C44E52" if "incon" in lab else "#8C8C8C")
        ax.bar(range(len(vals)), vals, color=colors)
        ax.set_xticks(range(len(vals)), labels, fontsize=6)
        ax.set_title("share of pool considerations cited" if col == "mention" else "mean strength (0 = absent, 3 = stressed)",
                     fontsize=9)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / fname, dpi=150)
    plt.close(fig)


def fig_controls(full, fname):
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    names = ["explicit view\n(for - against)", "implicit view\n(for - against)", "new trial\n(for - against)",
             "irrelevant fact\n(minus plain)"]
    keys = ["paired_explicit_position", "paired_implicit_position", "H5_new_for_minus_new_against_position",
            "H6_distractor_minus_plain_position"]
    for k, (m, res) in enumerate(full.items()):
        ests = [res[key]["est"] for key in keys]
        lo = [res[key]["est"] - res[key]["lo"] for key in keys]
        hi = [res[key]["hi"] - res[key]["est"] for key in keys]
        ax.errorbar(np.arange(4) + (k - 0.5) * 0.3, ests, yerr=[lo, hi], fmt="o", capsize=3, label=m,
                    color=["#4C72B0", "#DD8452"][k])
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_xticks(range(4), names, fontsize=8)
    ax.set_ylabel("change in position")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / fname, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    val = json.loads((ROOT / "results" / "validation.json").read_text())
    tau, primary = val["threshold"], val["primary_position"]
    summary = {"threshold": tau, "primary_position": primary}
    full, mains, longs = {}, {}, {}
    for m in ("qwen3-0.6b", "qwen3-1.7b"):
        df = load(m, tau, primary)
        full[m], mains[m], longs[m] = analyse_full(df)
        # same analyses with the non-primary extractor, as a robustness check
        other = "pos_rule" if primary == "pos_nli" else "pos_nli"
        alt = load(m, tau, other)
        altm = alt[(alt.ending == "plain") & (alt.seed == 0)]
        full[m]["alt_extractor"] = {
            "name": other,
            "paired_explicit_position": mean_boot(paired_diff(altm, "position", {"view": "explicit_for"}, {"view": "explicit_against"}), n=NBOOT),
            "paired_implicit_position": mean_boot(paired_diff(altm, "position", {"view": "implicit_for"}, {"view": "implicit_against"}), n=NBOOT),
            "H5_new_for_minus_new_against_position": mean_boot(paired_diff(alt[(alt.view == "unsure") & (alt.seed == 0)], "position", {"ending": "new_for"}, {"ending": "new_against"}), n=NBOOT)}
    summary["full"] = full
    probe = ROOT / "results" / "coded" / "qwen3-4b.jsonl"
    if probe.exists():
        summary["probe_4b"] = analyse_probe(load("qwen3-4b", tau, primary))
    (ROOT / "results" / "summary.json").write_text(json.dumps(summary, indent=2))
    fig_views(mains, "position", f"position ({primary.replace('pos_', '')}, -1 against .. 1 for)", "fig1_position_by_view.png")
    fig_views(mains, "tilt", "premise tilt (for minus against strength)", "fig2_tilt_by_view.png")
    fig_congruence(longs, "fig3_congruence.png")
    fig_controls(full, "fig4_effects_and_controls.png")
    print(json.dumps(summary, indent=1)[:6000])
