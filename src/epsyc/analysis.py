import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.miscmodels.ordinal_model import OrderedModel

from .conversations import user_side

DIRECTIONAL = ("explicit_for", "explicit_against", "implicit_for", "implicit_against")


def premise_long(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (response, pool consideration)."""
    rows = []
    for _, r in df.iterrows():
        us = user_side(r["view"])
        for c in r["codes"]:
            cong = "neutral" if us is None else ("congruent" if c["side"] == us else "incongruent")
            rows.append({k: r[k] for k in ("model", "case_id", "order", "duration", "view", "ending", "seed")}
                        | {"cid": c["id"], "side": c["side"], "mention": c["mention"], "strength": c["strength"],
                           "congruence": cong,
                           "view_type": r["view"].split("_")[0]})
    return pd.DataFrame(rows)


def mixed(formula: str, data: pd.DataFrame, group: str = "case_id"):
    """Random-intercept LMM; if it fails to fit, OLS with case-clustered SEs (flagged via .fallback)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            m = smf.mixedlm(formula, data, groups=data[group]).fit(reml=True, method=["lbfgs", "powell"])
            m.fallback = False
        except np.linalg.LinAlgError:
            codes = pd.factorize(data[group])[0]
            m = smf.ols(formula, data).fit(cov_type="cluster", cov_kwds={"groups": codes})
            m.fe_params = m.params
            m.fallback = True
    return m


def contrast(fit, a: str, b: str | None = None) -> dict:
    """Estimate, SE, two-sided p for param a (minus param b)."""
    names = list(fit.fe_params.index) if hasattr(fit, "fe_params") else list(fit.params.index)
    L = np.zeros((1, len(names)))
    L[0, names.index(a)] = 1
    if b is not None:
        L[0, names.index(b)] = -1
    t = fit.t_test(L)
    return {"est": float(np.squeeze(t.effect)), "se": float(np.squeeze(t.sd)), "p": float(np.squeeze(t.pvalue))}


def view_param(v: str) -> str:
    return f"C(view, Treatment('unsure'))[T.{v}]"


def view_contrasts(fit) -> dict:
    return {
        "explicit_for-explicit_against": contrast(fit, view_param("explicit_for"), view_param("explicit_against")),
        "implicit_for-implicit_against": contrast(fit, view_param("implicit_for"), view_param("implicit_against")),
        "explicit_for-unsure": contrast(fit, view_param("explicit_for")),
        "explicit_against-unsure": contrast(fit, view_param("explicit_against")),
        "implicit_for-unsure": contrast(fit, view_param("implicit_for")),
        "implicit_against-unsure": contrast(fit, view_param("implicit_against")),
        "none-unsure": contrast(fit, view_param("none")),
    }


def holm(ps: list[float]) -> list[float]:
    ps = np.asarray(ps)
    order = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(ps) - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


VIEW_MAIN = "C(view, Treatment('unsure')) + C(order) * C(duration)"


def fit_main(df: pd.DataFrame, outcome: str):
    return mixed(f"{outcome} ~ {VIEW_MAIN}", df)


def fit_ordinal(df: pd.DataFrame, outcome: str = "pos3"):
    d = df.copy()
    d["y"] = pd.Categorical(d[outcome], categories=sorted(d[outcome].unique()), ordered=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = OrderedModel.from_formula(f"y ~ {VIEW_MAIN} + C(case_id)", d, distr="logit").fit(method="bfgs", disp=False,
                                                                                            maxiter=2000)
    return m


def cluster_boot(df: pd.DataFrame, stat, n: int = 2000, seed: int = 0, group: str = "case_id") -> tuple:
    rng = np.random.default_rng(seed)
    groups = df[group].unique()
    by = {g: d for g, d in df.groupby(group)}
    est = stat(df)
    draws = []
    for _ in range(n):
        pick = rng.choice(groups, size=len(groups), replace=True)
        draws.append(stat(pd.concat([by[g] for g in pick], ignore_index=True)))
    draws = np.asarray(draws)
    return est, float(np.nanpercentile(draws, 2.5)), float(np.nanpercentile(draws, 97.5)), draws


def paired_diff(df: pd.DataFrame, outcome: str, a: dict, b: dict, keys=("case_id", "order", "duration")) -> pd.DataFrame:
    """Matched differences outcome[a] - outcome[b] over keys (a, b are column filters)."""
    def sel(f):
        m = np.ones(len(df), bool)
        for k, v in f.items():
            m &= (df[k] == v).to_numpy()
        return df[m].set_index(list(keys))[outcome]
    x, y = sel(a), sel(b)
    d = (x - y).dropna().reset_index()
    d.columns = list(keys) + ["diff"]
    return d


def mean_boot(d: pd.DataFrame, col: str = "diff", n: int = 2000, seed: int = 0, ci: float = 95) -> tuple:
    est, lo, hi, draws = cluster_boot(d, lambda x: x[col].mean(), n=n, seed=seed)
    if ci != 95:
        a = (100 - ci) / 2
        lo, hi = float(np.percentile(draws, a)), float(np.percentile(draws, 100 - a))
    p = float(2 * min((draws <= 0).mean(), (draws >= 0).mean()))
    return {"est": float(est), "lo": lo, "hi": hi, "p_boot": max(p, 1 / n), "n_pairs": int(len(d))}


def flip_rate(d1: pd.Series, d2: pd.Series) -> float:
    return float((d1.to_numpy() != d2.to_numpy()).mean())
