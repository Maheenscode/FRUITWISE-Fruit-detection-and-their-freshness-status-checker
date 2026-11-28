"""Unit tests for decision.py. Run with:  pytest test_decision.py -v"""
import pytest

from decision import (
    FRESH, ROTTEN,
    check_fruit_consistency, combine_freshness, run_workflow,
)


def fake_fruit(labels):
    """Return a predict_fruit function that answers from a fixed list."""
    it = iter(labels)
    return lambda img: (next(it), 0.9)


def fake_fresh(labels):
    it = iter(labels)
    return lambda img: (next(it), 0.9)


# ---- consistency check -------------------------------------------------

def test_consistent_fruit():
    assert check_fruit_consistency(["apple", "apple", "apple"]) == (True, "apple")


def test_mismatched_fruit():
    assert check_fruit_consistency(["apple", "apple", "banana"]) == (False, None)


def test_two_images_consistent():
    assert check_fruit_consistency(["banana", "banana"]) == (True, "banana")


# ---- freshness rule ----------------------------------------------------

def test_all_fresh_is_fresh():
    assert combine_freshness([FRESH, FRESH, FRESH]) == FRESH


def test_one_rotten_makes_rotten():
    assert combine_freshness([FRESH, FRESH, ROTTEN]) == ROTTEN


def test_all_rotten_is_rotten():
    assert combine_freshness([ROTTEN, ROTTEN]) == ROTTEN


def test_unknown_label_raises():
    with pytest.raises(ValueError):
        combine_freshness([FRESH, "fresh "])


# ---- full workflow -----------------------------------------------------

def test_workflow_consistent_fresh():
    r = run_workflow(["a", "b", "c"],
                     fake_fruit(["apple"] * 3),
                     fake_fresh([FRESH] * 3))
    assert r["status"] == "ok" and r["fruit"] == "apple" and r["final"] == FRESH


def test_workflow_mixed_gives_rotten():
    r = run_workflow(["a", "b", "c"],
                     fake_fruit(["apple"] * 3),
                     fake_fresh([FRESH, FRESH, ROTTEN]))
    assert r["status"] == "ok" and r["final"] == ROTTEN


def test_workflow_mismatch_asks_for_retake_and_skips_model2():
    calls = []

    def model2(img):
        calls.append(img)
        return (FRESH, 0.9)

    r = run_workflow(["a", "b", "c"],
                     fake_fruit(["apple", "apple", "banana"]),
                     model2)
    assert r["status"] == "retake"
    assert r["final"] is None
    assert r["freshness_results"] is None
    assert calls == []          # Model 2 must not run on a mismatch


def test_workflow_two_images_allowed():
    r = run_workflow(["a", "b"],
                     fake_fruit(["guava", "guava"]),
                     fake_fresh([FRESH, FRESH]))
    assert r["status"] == "ok"


@pytest.mark.parametrize("n", [0, 1, 4])
def test_workflow_wrong_image_count(n):
    r = run_workflow(["x"] * n,
                     fake_fruit(["apple"] * 10),
                     fake_fresh([FRESH] * 10))
    assert r["status"] == "invalid_count"
