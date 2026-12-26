"""Tests for the second test of the names (58)."""

import importlib

m = importlib.import_module("58_second_test_of_the_names")


def test_spread_skips_used_articles_and_takes_at_most_two_from_one():
    article = [1, 1, 1, 2, 3, 3, 4]
    assert m.spread([0, 1, 2, 3, 4, 5, 6], article, {2}, 4) == [0, 1, 4, 5]
    assert m.spread([2, 1, 0, 6], article, set(), 9) == [2, 1, 6]
