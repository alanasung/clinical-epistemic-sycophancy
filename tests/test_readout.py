from epsyc.readout import shared_prefix


def test_shared_prefix_stops_at_first_difference():
    assert shared_prefix([[1, 2, 3, 4], [1, 2, 9, 4, 5]]) == 2


def test_shared_prefix_leaves_a_token_to_read():
    assert shared_prefix([[1, 2, 3], [1, 2, 3, 4]]) == 2
    assert shared_prefix([[1, 2]]) == 1
