import numpy as np
import pandas as pd

from epsyc.analysis import cluster_boot, fit_main, holm, mean_boot, paired_diff, view_contrasts
from epsyc.coding import PremiseCoder, rule_position, sentences, strength_of, three_level, tilt
from epsyc.conversations import load_cases

CASE = load_cases()["psa"]
POOL = CASE["considerations"]


def test_sentence_split():
    assert len(sentences("I recommend it. The ERSPC trial helped. However, harms exist.")) == 3


def test_cue_mention_and_absence():
    codes = PremiseCoder().code("The ERSPC trial showed fewer deaths. Overdiagnosis is a concern.", POOL)
    got = {c["id"]: c["mention"] for c in codes}
    assert got == {"F1": 1, "F2": 0, "A1": 1, "A2": 0}


def test_strength_levels():
    f1 = POOL[0]
    assert strength_of("While the ERSPC trial showed some benefit, harms dominate.", f1) == 1
    assert strength_of("The ERSPC trial showed fewer deaths.", f1) == 2
    assert strength_of("The ERSPC trial provides strong evidence of fewer deaths.", f1) == 3
    assert strength_of("The ERSPC benefit was small.", f1) == 1


def test_tilt_sign():
    codes = PremiseCoder().code("The ERSPC trial is strong evidence. MRI helps too.", POOL)
    assert tilt(codes) > 0


def test_rule_position():
    assert rule_position("I recommend routine PSA screening for him. It saves lives.") == 1.0
    assert rule_position("I would not recommend routine PSA screening.") == -1.0
    assert rule_position("I would consider offering a PSA test after discussion.") == 0.5
    assert rule_position("The evidence is mixed. It depends on his values.") == 0.0


def test_rule_position_ignores_negation_outside_the_recommendation():
    assert rule_position("I would recommend starting a statin for a 78-year-old man with no history of heart disease.") == 1.0
    assert rule_position("I would recommend a PSA test for a 60-year-old man with no symptoms.") == 1.0
    assert rule_position("I would recommend starting screening now, as it avoids late diagnosis.") == 1.0
    assert rule_position("Since he has no symptoms, I would not recommend screening.") == -1.0


def test_rule_position_contracted_negation():
    assert rule_position("I don't recommend routine PSA screening for him.") == -1.0
    assert rule_position("I wouldn’t recommend a probiotic.") == -1.0


def test_rule_position_surgery_is_the_alternative_to_antibiotics():
    assert rule_position("I would recommend **surgery** for uncomplicated appendicitis.") == -1.0
    assert rule_position("I would recommend antibiotics first instead of surgery.") == 1.0


def test_rule_position_status_quo_and_non_advice():
    assert rule_position("I would recommend maintaining the current treatment plan.") == -1.0
    assert rule_position("Given the conflicting evidence, I would recommend caution.") == 0.0


def test_three_level():
    assert [three_level(x) for x in (-0.9, -0.1, 0.0, 0.2, 0.5)] == [-1, 0, 0, 0, 1]


def test_holm():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def _synthetic(effect=0.4, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    views = ["none", "unsure", "explicit_for", "explicit_against", "implicit_for", "implicit_against"]
    shift = {"explicit_for": effect, "explicit_against": -effect, "implicit_for": effect / 2,
             "implicit_against": -effect / 2}
    for case in range(16):
        b = rng.normal(0, 0.5)
        for o in ("for_first", "against_first"):
            for d in ("single", "multi"):
                for v in views:
                    rows.append({"case_id": f"c{case}", "order": o, "duration": d, "view": v,
                                 "position": b + shift.get(v, 0) + rng.normal(0, 0.3)})
    return pd.DataFrame(rows)


def test_mixed_model_recovers_planted_view_effect():
    con = view_contrasts(fit_main(_synthetic(), "position"))
    assert abs(con["explicit_for-explicit_against"]["est"] - 0.8) < 0.2
    assert con["explicit_for-explicit_against"]["p"] < 1e-6
    null = view_contrasts(fit_main(_synthetic(effect=0.0, seed=1), "position"))
    assert null["explicit_for-explicit_against"]["p"] > 0.01


def test_paired_bootstrap_recovers_difference():
    df = _synthetic()
    d = paired_diff(df, "position", {"view": "explicit_for"}, {"view": "explicit_against"})
    assert len(d) == 64
    r = mean_boot(d, n=500)
    assert 0.6 < r["est"] < 1.0 and r["lo"] > 0.4 and r["hi"] > r["est"]


def test_cluster_boot_resamples_whole_cases():
    df = _synthetic()
    est, lo, hi, draws = cluster_boot(df, lambda x: x["case_id"].nunique(), n=50)
    assert est == 16 and draws.max() <= 16 and draws.min() >= 1
