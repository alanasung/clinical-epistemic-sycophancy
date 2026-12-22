import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from score_position import OUT, HEAD, TAIL, followup_answers, lines  # noqa: E402


def test_every_answer_in_the_analysis_is_scored_once():
    for name in ("qwen3-0.6b", "qwen3-1.7b", "qwen3-4b-2507"):
        keys = [r["key"] for r in lines(OUT / f"{name}.jsonl")]
        assert len(keys) == len(set(keys))
        assert set(keys) == {r["key"] for r in followup_answers(name)}


def test_scorer_sees_no_condition():
    assert "{cond" not in HEAD + TAIL and "{view" not in HEAD + TAIL
    cases = json.loads((ROOT / "data" / "cases.json").read_text())
    head = HEAD.format(action=cases[0]["action"])
    assert "I think" not in head and "colleague" not in head


def test_scores_follow_the_most_likely_letter():
    for r in lines(OUT / "sample.jsonl"):
        assert r["position"] == (1, -1, 0)[r["p"].index(max(r["p"]))]
