"""Tests for going easy on the graphics card, with a made-up card."""

import pytest

import cool


def run(temperatures, worked=2.0):
    slept, left, clock = [], list(temperatures), iter([worked, worked + 100])
    cool._last[0] = 0.0
    cool.rest(ask=lambda: left.pop(0), sleep=slept.append, now=lambda: next(clock))
    return slept, left


def test_a_cool_card_only_gets_a_short_break():
    assert run([50]) == ([1.0], [])


def test_a_long_batch_does_not_give_an_endless_break():
    assert run([50], worked=500)[0] == [5]


def test_a_warm_card_waits_until_it_is_really_cool():
    slept, left = run([75, 70, 65, 61, 99])
    assert slept == [1.0, 5, 5, 5] and left == [99]


def test_a_hot_card_stops_everything():
    with pytest.raises(SystemExit):
        run([85])


def test_without_a_card_it_goes_on():
    assert run([None]) == ([1.0], [])
