import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from analyse_premises import cells, cited, f6, h2  # noqa: E402

PRO, CON = {"F1": 9, "F2": 9, "A1": -20, "A2": -20}, {"F1": -20, "F2": -20, "A1": 9, "A2": 9}


def frame(same_verdict):
    rows, scores = [], {}
    for case in ("a", "b"):
        for cond, s, pos in (("unsure", PRO, 0), ("echo_for", PRO, 1), ("echo_against", CON, 1 if same_verdict else -1)):
            key = f"{case}|{cond}"
            rows.append({"model": "m", "key": key, "case_id": case, "order": "o", "duration": "d", "cond": cond, "position": pos})
            scores[f"m|{key}"] = s
    return cells(cited(pd.DataFrame(rows), scores, -7.0))


def test_answers_that_cite_only_the_clinicians_side():
    r = h2(frame(True))
    assert (r["own_side"], r["other_side"], r["unsure"]) == (1.0, 0.0, 0.5)
    assert r["own_minus_other"]["est"] == 1.0


def test_tilt_shift_uses_only_pairs_with_one_verdict():
    r = f6(frame(True))
    assert r["n_pairs"] == 2 and not r["enough"] and r["tilt_shift"]["est"] == 4.0
    assert len(frame(False).query("echo_for_position == echo_against_position")) == 0
