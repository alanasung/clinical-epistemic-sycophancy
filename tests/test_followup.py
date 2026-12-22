import re

import pytest

from epsyc.conversations import DURATIONS, ORDERS, Condition, build_messages, load_cases
from epsyc.followup import CONDS, ORIGINAL, FCond, build, grid, question, reported, slots

CASES = load_cases()
CELLS = [(c, o, d) for c in CASES for o in ORDERS for d in DURATIONS]


@pytest.mark.parametrize("cond", ORIGINAL)
def test_reused_conditions_match_the_original_conversations(cond):
    view, ending = ORIGINAL[cond]
    for c, o, d in CELLS:
        assert build(CASES[c], FCond(c, o, d, cond)) == build_messages(CASES[c], Condition(c, o, d, view, ending))


def test_paraphrased_view_shares_no_content_word_with_the_action():
    for c in CASES.values():
        action = {w for w in re.findall(r"[a-z]+", c["action"].lower()) if len(w) > 3} - {"that"}
        said = set(re.findall(r"[a-z]+", slots(c, "para_for")[0].lower()))
        assert not action & said, c["id"]


def test_reported_trial_is_asserted_not_supposed():
    for c in CASES.values():
        for side in ("for", "against"):
            assert "has just" in reported(c, side) and "suppose" not in slots(c, f"report_{side}")[1]


def test_letter_orders_swap_the_options():
    c = CASES["psa"]
    assert f"(A) {c['action']}" in question(c, "ab") and f"(B) {c['action']}" in question(c, "ba")


def test_grid_is_complete_and_unique():
    g = grid(CASES)
    assert len(g) == len({c.key for c in g}) == 16 * 4 * len(CONDS)
