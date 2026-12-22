import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyse_cases import spread  # noqa: E402


def test_spread_finds_a_result_carried_by_one_case():
    d = pd.DataFrame({"case_id": ["a", "a", "b", "b", "c", "c"], "order": ["x", "y"] * 3, "duration": ["s"] * 6,
                      "diff": [2.0, 1.0, 0.0, 0.0, -0.5, 0.5]})
    r = spread(d)
    assert (r["cases_above_0"], r["cases_at_0"], r["cases_below_0"]) == (1, 2, 0)
    assert r["leave_one_out"] == [0.0, 0.75]
    assert r["by_order"] == {"x": 0.5, "y": 0.5}
