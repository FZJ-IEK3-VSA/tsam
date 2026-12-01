"""Joint-distribution and chronology metrics score what per-column accuracy cannot."""

import numpy as np
import pandas as pd
import pytest

from conftest import TESTDATA_CSV
from tsam import ClusterConfig, Distribution, aggregate
from tsam.metrics import chronology_statistics, combination_accuracy


def test_combination_accuracy_is_zero_for_identical_series():
    data = pd.DataFrame({"a": [0.0, 1.0, 2.0, 3.0], "b": [5.0, 1.0, 4.0, 2.0]})
    scores = combination_accuracy(data, data.copy())
    assert list(scores.columns) == [
        "rmse",
        "rmse_duration",
        "peak_error",
        "trough_error",
    ]
    assert scores.index.name == "combination"
    np.testing.assert_allclose(scores.to_numpy(), 0.0, atol=1e-15)


def test_combination_accuracy_sees_what_single_columns_cannot():
    """Reversing one column keeps both columns' values but flattens their sum."""
    original = pd.DataFrame({"a": [0.0, 1.0, 2.0, 3.0], "b": [0.0, 1.0, 2.0, 3.0]})
    reconstructed = pd.DataFrame({"a": [0.0, 1.0, 2.0, 3.0], "b": [3.0, 2.0, 1.0, 0.0]})
    for column in original:
        np.testing.assert_array_equal(
            np.sort(original[column]), np.sort(reconstructed[column])
        )

    scores = combination_accuracy(
        original, reconstructed, {"total": {"a": 1.0, "b": 1.0}}
    )
    # Original sum [0, 2, 4, 6] (range 6) became [3, 3, 3, 3].
    assert scores.loc["total", "rmse_duration"] == pytest.approx(np.sqrt(5) / 6)
    assert scores.loc["total", "rmse"] == pytest.approx(np.sqrt(5) / 6)
    assert scores.loc["total", "peak_error"] == pytest.approx(-0.5)
    assert scores.loc["total", "trough_error"] == pytest.approx(0.5)


def test_combination_accuracy_default_is_every_pairwise_sum_and_difference():
    original = pd.DataFrame(
        {
            "a": [0.0, 1.0, 2.0, 3.0],
            "b": [4.0, 0.0, 8.0, 2.0],
            "c": [1.0, 3.0, 0.0, 2.0],
            "flat": [7.0, 7.0, 7.0, 7.0],
        }
    )
    reconstructed = original.iloc[::-1].reset_index(drop=True)
    scores = combination_accuracy(original, reconstructed)
    # The constant column has no range to normalise by and is left out.
    assert list(scores.index) == ["a + b", "a - b", "a + c", "a - c", "b + c", "b - c"]

    # Default combinations are built on range-normalised columns, so a change
    # of units in one column changes nothing.
    rescaled = combination_accuracy(
        original.assign(b=original["b"] * 1000.0),
        reconstructed.assign(b=reconstructed["b"] * 1000.0),
    )
    np.testing.assert_allclose(rescaled.to_numpy(), scores.to_numpy(), atol=1e-12)


def test_combination_accuracy_constant_combination_is_nan():
    original = pd.DataFrame({"a": [0.0, 1.0, 2.0], "b": [2.0, 1.0, 0.0]})
    scores = combination_accuracy(original, original, {"a + b": {"a": 1.0, "b": 1.0}})
    assert scores.loc["a + b"].isna().all()


def test_combination_accuracy_chunks_agree_with_one_block(monkeypatch):
    """Evaluating combinations in blocks must not change any score."""
    import tsam.metrics as metrics

    rng = np.random.default_rng(0)
    original = pd.DataFrame(rng.random((48, 5)), columns=list("abcde"))
    reconstructed = pd.DataFrame(rng.random((48, 5)), columns=list("abcde"))
    whole = combination_accuracy(original, reconstructed)
    monkeypatch.setattr(metrics, "_COMBINATION_CHUNK", 3)
    np.testing.assert_array_equal(
        combination_accuracy(original, reconstructed).to_numpy(), whole.to_numpy()
    )


def test_combination_accuracy_rejects_bad_input():
    data = pd.DataFrame({"a": [0.0, 1.0, 2.0], "b": [2.0, 1.0, 5.0]})
    with pytest.raises(ValueError, match="same time steps"):
        combination_accuracy(data, data.iloc[:2])
    with pytest.raises(ValueError, match="missing columns"):
        combination_accuracy(data, data, {"x": {"a": 1.0, "nope": 1.0}})
    with pytest.raises(ValueError, match="name no columns"):
        combination_accuracy(data, data, {"x": {}})
    with pytest.raises(ValueError, match="non-finite"):
        combination_accuracy(data.assign(a=[0.0, np.nan, 2.0]), data)
    with pytest.raises(ValueError, match="non-finite"):
        combination_accuracy(
            data, data.assign(b=[0.0, np.inf, 2.0]), {"x": {"a": 1.0, "b": 1.0}}
        )


def test_chronology_statistics_ignores_the_step_between_periods():
    sawtooth = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0] * 2, "flat": [5.0] * 8})
    stats = chronology_statistics({"saw": sawtooth}, n_timesteps_per_period=4)
    assert stats.index.name == "series"
    assert stats.columns.names == ["attribute", "statistic"]
    # Inside a period every step is +1; the 3 -> 0 drop joins two periods.
    assert stats.loc["saw", ("x", "mean_abs_ramp")] == pytest.approx(1.0)
    # Centred period [-1.5, -0.5, 0.5, 1.5]: lag products 1.25, energy 5.
    assert stats.loc["saw", ("x", "lag1_autocorrelation")] == pytest.approx(0.25)
    assert stats.loc["saw", ("flat", "mean_abs_ramp")] == 0.0
    assert np.isnan(stats.loc["saw", ("flat", "lag1_autocorrelation")])


def test_chronology_statistics_handles_a_trailing_partial_period():
    series = pd.DataFrame({"x": [0.0, 2.0, 0.0, 2.0, 10.0, 13.0]})
    stats = chronology_statistics({"s": series}, n_timesteps_per_period=4)
    # Steps inside periods: 2, 2, 2 (first period) and 3 (partial second one).
    assert stats.loc["s", ("x", "mean_abs_ramp")] == pytest.approx(9 / 4)


def test_chronology_statistics_rejects_bad_input():
    frame = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match="series is empty"):
        chronology_statistics({}, n_timesteps_per_period=2)
    with pytest.raises(ValueError, match="at least 2"):
        chronology_statistics({"s": frame}, n_timesteps_per_period=1)
    with pytest.raises(ValueError, match="missing columns"):
        chronology_statistics({"s": frame}, n_timesteps_per_period=2, columns=["y"])
    with pytest.raises(ValueError, match="non-finite"):
        chronology_statistics(
            {"s": frame.assign(x=[0.0, np.nan, 2.0, 3.0])}, n_timesteps_per_period=2
        )


@pytest.fixture(scope="module")
def testdata():
    return pd.read_csv(TESTDATA_CSV, index_col=0)


def _aggregate(raw, representation):
    return aggregate(
        raw,
        n_clusters=8,
        period_duration=24,
        cluster=ClusterConfig(method="hierarchical", representation=representation),
        preserve_column_means=False,
    )


def test_mean_representation_never_ramps_faster_than_the_original(testdata):
    """A cluster mean's step is the mean of its members' steps, so its absolute
    size cannot exceed the members' mean absolute step."""
    result = _aggregate(testdata, "mean")
    stats = chronology_statistics(
        {"original": result.original, "aggregated": result.reconstructed},
        n_timesteps_per_period=result.n_timesteps_per_period,
    )
    ramps = stats.xs("mean_abs_ramp", axis=1, level="statistic")
    assert (ramps.loc["aggregated"] <= ramps.loc["original"] + 1e-12).all()


def test_medoid_ordering_fits_pairwise_combinations_better_than_independent(testdata):
    """Both orderings keep every column's duration curve; only the medoid
    ordering pairs values the way a real period did."""
    scores = {}
    for name in ("independent", "medoid"):
        result = _aggregate(testdata, Distribution(concurrency=name))
        table = combination_accuracy(result.original, result.reconstructed)
        scores[name] = float(np.sqrt((table["rmse_duration"] ** 2).mean()))
    assert scores["medoid"] < scores["independent"]
