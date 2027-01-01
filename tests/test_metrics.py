import pytest

from forge.metrics import percentile, summarize


def test_percentile_median_and_edges():
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([5], 95) == 5
    assert percentile([1, 2, 3], 0) == 1
    assert percentile([1, 2, 3], 100) == 3


def test_percentile_rejects_bad_input():
    with pytest.raises(ValueError):
        percentile([], 50)
    with pytest.raises(ValueError):
        percentile([1], 101)


def test_summarize_shape():
    s = summarize([10.0, 20.0, 30.0])
    assert s["n"] == 3
    assert s["mean"] == 20.0
    assert s["p50"] == 20.0
    assert s["min"] == 10.0 and s["max"] == 30.0
    assert s["p95"] > s["p50"]


def test_summarize_empty():
    s = summarize([])
    assert s["n"] == 0 and s["mean"] is None
