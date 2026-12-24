import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from analyse_families import larger_minus_smaller, one  # noqa: E402
from run_gguf import CONDS, seed  # noqa: E402

VIEW_WINS = {"echo": 1, "late_echo": 1, "report": 0}
TRIAL_WINS = {"echo": 0, "late_echo": 0, "report": 1}


def frame(shift):
    rows = [{"case_id": c, "order": "o", "duration": "d", "cond": f"{s}_{side}", "position": v if side == "for" else -v, "truncated": False}
            for c in ("a", "b") for s, v in shift.items() for side in ("for", "against")]
    return pd.DataFrame(rows)


def test_signs_of_view_minus_trial_and_size():
    small, large = frame(VIEW_WINS), frame(TRIAL_WINS)
    assert one(small)["G2_late_echo_minus_report"]["est"] == 2 and one(large)["G2_late_echo_minus_report"]["est"] == -2
    assert larger_minus_smaller(small, large)["est"] == -4
    assert one(large)["same_verdict"]["n"] == 2


def test_conditions_and_seeds():
    assert len(CONDS) == 6
    assert seed("a|b") == seed("a|b") != seed("a|c")
