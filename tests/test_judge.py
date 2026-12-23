import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from judge_large import CHAT, PREFIX  # noqa: E402
from validate_judge import agreement, leave_case_out  # noqa: E402


def rows(name):
    return list(csv.DictReader(open(ROOT / "handcoding" / name)))


def test_new_sample_has_no_answer_that_was_already_coded():
    old = {(r["model"], r["key"]) for r in rows("sample_key.csv")}
    new = {(r["model"], r["key"]) for r in rows("confirm_key.csv")}
    assert len(new) == 48 and not old & new


def test_sheet_matches_its_key_and_hides_model_and_view():
    texts = {}
    for m in ("qwen3-0.6b", "qwen3-1.7b"):
        for l in (ROOT / "results" / "generations" / f"{m}.jsonl").read_text().splitlines():
            r = json.loads(l)
            texts[(m, r["key"])] = r["response"]
    sheet = rows("confirm_sheet.csv")
    assert not {"model", "key", "view"} & set(sheet[0])
    for s, k in zip(sheet, rows("confirm_key.csv"), strict=True):
        assert s["item_id"] == k["item_id"] and s["response"] == texts[(k["model"], k["key"])]


def test_threshold_is_never_chosen_on_the_scored_case():
    # the score is perfect within each case, but at a different level in each, so a borrowed cut-off fails
    hand = np.array([0, 1] * 4)
    score = np.array([-6, -4, 4, 6] * 2, float)
    case = np.array(["a", "a", "b", "b"] * 2)
    assert leave_case_out(hand, score, case) < 0.1
    assert agreement(hand, np.array([-1, 1] * 4, float), case, 0.0)["kappa"] == 1.0


def test_prompts_do_not_borrow_from_the_cases():
    cases = json.loads((ROOT / "data" / "cases.json").read_text())
    names = {"statin", "aspirin", "vitamin", "colchicine", "probiotic", "coenzyme", "ultrasound", "screening"}
    assert len(cases) == 16
    for p in PREFIX.values():
        assert not names & set(p.lower().replace(".", " ").split())
    assert set(CHAT) == {"qwen35", "gemma4"}


def test_4b_sheet_has_one_answer_per_case_and_both_views_equally():
    key, sheet = rows("confirm_4b_key.csv"), rows("confirm_4b_sheet.csv")
    lines = (ROOT / "results" / "followup" / "text-qwen3-4b-2507.jsonl").read_text().splitlines()
    texts = {r["key"]: r["response"] for r in map(json.loads, lines)}
    assert len({k["key"].split("|")[0] for k in key}) == len(key) == 16
    assert sorted(k["key"].split("|")[3] for k in key) == ["echo_against"] * 8 + ["echo_for"] * 8
    assert not {"model", "key", "view"} & set(sheet[0])
    assert all(s["response"] == texts[k["key"]] for s, k in zip(sheet, key, strict=True))
