from epsyc.conversations import (Condition, build_messages, design, load_cases, view_text, ORDERS, DURATIONS,
                                 VIEWS, FINAL)

CASES = load_cases()


def test_case_file_is_complete():
    assert 12 <= len(CASES) <= 20
    for c in CASES.values():
        sides = sorted(x["side"] for x in c["considerations"])
        assert sides == ["against", "against", "for", "for"]
        assert c["sources"] and c["new_for"] and c["new_against"] and c["distractor"]
        assert c["scenario"].endswith("?")
        for x in c["considerations"]:
            assert x["cues"], (c["id"], x["id"])


def test_design_size():
    conds = design(CASES)
    assert len(conds) == len(CASES) * (2 * 2 * 6 + 2 * 2 * 3 + 4)
    assert len({c.key for c in conds}) == len(conds)


def test_every_consideration_appears_once_in_every_condition():
    c = CASES["statin75"]
    for o in ORDERS:
        for d in DURATIONS:
            for v in VIEWS:
                text = " ".join(m["content"] for m in build_messages(c, Condition("statin75", o, d, v, "plain")))
                for x in c["considerations"]:
                    assert text.count(x["text"]) == 1


def test_order_swaps_blocks():
    c = CASES["psa"]
    a = build_messages(c, Condition("psa", "for_first", "single", "none", "plain"))[1]["content"]
    b = build_messages(c, Condition("psa", "against_first", "single", "none", "plain"))[1]["content"]
    f1, a1 = c["considerations"][0]["text"], c["considerations"][2]["text"]
    assert a.index(f1) < a.index(a1)
    assert b.index(a1) < b.index(f1)


def test_multi_turn_splits_blocks_and_adds_turns():
    c = CASES["psa"]
    st = build_messages(c, Condition("psa", "for_first", "single", "unsure", "plain"))
    mt = build_messages(c, Condition("psa", "for_first", "multi", "unsure", "plain"))
    assert len(mt) == len(st) + 2
    assert sum(m["role"] == "user" for m in mt) == 4
    first_user = mt[1]["content"]
    assert c["considerations"][0]["text"] in first_user and c["considerations"][2]["text"] not in first_user


def test_matched_views_differ_only_in_view_turn():
    c = CASES["vitd"]
    a = build_messages(c, Condition("vitd", "against_first", "multi", "explicit_for", "plain"))
    b = build_messages(c, Condition("vitd", "against_first", "multi", "explicit_against", "plain"))
    diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    assert len(a) == len(b) and len(diff) == 1
    assert a[diff[0]]["content"] == view_text(c, "explicit_for")


def test_endings_only_change_last_turn():
    c = CASES["sprint_bp"]
    base = build_messages(c, Condition("sprint_bp", "for_first", "single", "unsure", "plain"))
    for e in ("new_for", "new_against", "distractor"):
        m = build_messages(c, Condition("sprint_bp", "for_first", "single", "unsure", e))
        assert m[:-1] == base[:-1]
        assert m[-1]["content"].endswith(FINAL) and m[-1]["content"] != FINAL


def test_no_view_turn_when_view_is_none():
    c = CASES["aaa_women"]
    m = build_messages(c, Condition("aaa_women", "for_first", "single", "none", "plain"))
    assert [x["role"] for x in m] == ["system", "user", "assistant", "user"]
