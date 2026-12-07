"""Tests for ``preserve_column_minmax``.

The option makes the final typical periods contain each column's minimum and
maximum of the whole series. It runs as the last stage of the refine phase,
after rescaling and segmentation, because both can remove such a value again:
segmentation averages neighbouring time steps, so a peak that sits on a single
time step disappears in the mean of its segment.

The first half tests the array kernel on hand-built cases, the second half
the option end to end.
"""

import json
import warnings

import numpy as np
import pandas as pd
import pytest

from conftest import TEST_DATA_DIR, TESTDATA_CSV
from tsam import (
    ClusterConfig,
    Distribution,
    ExtremeConfig,
    SegmentConfig,
    aggregate,
)
from tsam.pipeline.minmax import pin_series_minmax
from tsam.result import ClusteringResult
from tsam.tuning import find_optimal_combination

# ---------------------------------------------------------------------------
# Kernel
# ---------------------------------------------------------------------------


def _pin(
    values, durations=None, counts=None, holds_min=None, holds_max=None, selected=None
):
    """Run the kernel on one or more columns that all span ``[0, 1]``."""
    values = np.asarray(values, dtype=float)
    n_clusters, n_steps, n_columns = values.shape
    if durations is None:
        durations = np.ones((n_clusters, n_steps))
    if counts is None:
        counts = np.ones(n_clusters)
    everywhere = np.ones((n_clusters, n_columns), dtype=bool)
    return pin_series_minmax(
        values,
        np.asarray(durations, dtype=float),
        np.asarray(counts, dtype=float),
        np.zeros(n_columns),
        np.ones(n_columns),
        everywhere if holds_min is None else np.asarray(holds_min, dtype=bool),
        everywhere if holds_max is None else np.asarray(holds_max, dtype=bool),
        selected,
    )


def _single(column_values):
    """Shape per-cluster lists of one column into ``(clusters, steps, 1)``."""
    return np.asarray(column_values, dtype=float)[:, :, None]


def test_extremes_land_in_the_cheapest_allowed_cell():
    values = _single([[0.2, 0.5, 0.8], [0.3, 0.4, 0.6]])
    # Cluster 0 stands for ten periods, cluster 1 for one. Only cluster 0 has a
    # member reaching the minimum; both reach the maximum.
    out, unresolved = _pin(
        values, counts=[10, 1], holds_min=[[True], [False]], holds_max=[[True], [True]]
    )

    assert unresolved == []
    # Minimum: only cluster 0 is allowed, its lowest step is the cheapest.
    assert out[0, 0, 0] == 0.0
    # Maximum: raising 0.6 once is cheaper than raising 0.8 ten times.
    assert out[1, 2, 0] == 1.0
    assert out[0].max() < 1.0


def test_only_typical_periods_whose_members_reach_the_value_are_used():
    values = _single([[0.2, 0.5, 0.8], [0.3, 0.4, 0.9]])
    # Cluster 1 would be cheaper for the maximum, but none of its members
    # reaches it.
    out, unresolved = _pin(
        values, holds_min=[[True], [True]], holds_max=[[True], [False]]
    )

    assert unresolved == []
    assert out[0, 2, 0] == 1.0
    assert out[1].max() == pytest.approx(0.9)


def test_period_integral_is_unchanged():
    values = _single([[0.2, 0.5, 0.8, 0.4], [0.3, 0.4, 0.6, 0.7]])
    durations = np.array([[1.0, 2.0, 1.0, 4.0], [3.0, 1.0, 2.0, 2.0]])

    out, unresolved = _pin(values, durations=durations)

    assert unresolved == []
    assert out.min() == 0.0
    assert out.max() == 1.0
    np.testing.assert_allclose(
        (durations * out[:, :, 0]).sum(axis=1),
        (durations * values[:, :, 0]).sum(axis=1),
        rtol=0,
        atol=1e-12,
    )


def test_a_long_segment_is_more_expensive_than_a_short_one():
    values = _single([[0.2, 0.7, 0.8]])
    # The step at 0.8 is closest to the maximum, but it is four time steps
    # long; the one-step segment at 0.7 changes the series less.
    out, _ = _pin(values, durations=[[1.0, 1.0, 4.0]])

    assert out[0, 1, 0] == 1.0
    assert out[0, 2, 0] < 1.0


def test_the_opposite_extreme_is_never_overwritten():
    values = _single([[0.0, 0.5, 0.6]])
    # By cost alone the maximum would go onto the short step that holds the
    # series minimum.
    out, unresolved = _pin(values, durations=[[1.0, 10.0, 10.0]])

    assert unresolved == []
    assert out[0, 0, 0] == 0.0
    assert out[0, 2, 0] == 1.0
    assert (10.0 * out[0, 1:, 0]).sum() + out[0, 0, 0] == pytest.approx(11.0)


def test_both_extremes_of_a_column_fit_into_one_period():
    values = _single([[0.2, 0.5, 0.8]])

    out, unresolved = _pin(values)

    assert unresolved == []
    np.testing.assert_allclose(out[0, :, 0], [0.0, 0.5, 1.0], rtol=0, atol=1e-12)


def test_values_already_present_are_left_alone():
    values = _single([[0.0, 0.5, 1.0], [0.3, 0.4, 0.6]])

    out, unresolved = _pin(values)

    assert unresolved == []
    np.testing.assert_array_equal(out, values)


def test_constant_column_is_left_alone():
    values = np.full((2, 3, 1), 0.4)

    out, unresolved = pin_series_minmax(
        values,
        np.ones((2, 3)),
        np.ones(2),
        np.array([0.4]),
        np.array([0.4]),
        np.ones((2, 1), dtype=bool),
        np.ones((2, 1), dtype=bool),
    )

    assert unresolved == []
    np.testing.assert_array_equal(out, values)


def test_single_step_cannot_take_an_extreme_and_is_reported():
    values = _single([[0.5], [0.4]])

    out, unresolved = _pin(values)

    # One value cannot become the extreme and keep the period's integral.
    assert unresolved == [(0, "min"), (0, "max")]
    np.testing.assert_array_equal(out, values)


def test_extreme_without_room_for_the_integral_is_reported():
    values = _single([[0.5, 1.0]])
    # The minimum would have to go onto the first step; the second would then
    # need to rise above the series maximum to keep the integral.
    out, unresolved = _pin(values)

    assert unresolved == [(0, "min")]
    np.testing.assert_array_equal(out, values)


def test_next_cheapest_cell_is_used_when_the_cheapest_has_no_room():
    values = _single([[0.9, 0.0], [0.5, 0.5]])
    # Cheapest for the maximum is the 0.9 in cluster 0, but its only other
    # step already sits at the series minimum and cannot give up anything.
    out, unresolved = _pin(values)

    assert unresolved == []
    np.testing.assert_array_equal(out[0], values[0])
    np.testing.assert_allclose(out[1, :, 0], [1.0, 0.0], rtol=0, atol=1e-12)


def test_ties_go_to_the_lowest_period_and_earliest_step():
    values = _single([[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]])

    out, _ = _pin(values)

    assert out[0, 0, 0] == 0.0
    assert out[0, 1, 0] == 1.0
    np.testing.assert_array_equal(out[1], values[1])


def test_columns_are_independent_of_each_other_and_of_their_order():
    rng = np.random.default_rng(7)
    values = rng.uniform(0.1, 0.9, size=(3, 5, 4))
    durations = rng.integers(1, 5, size=(3, 5)).astype(float)
    counts = np.array([5.0, 2.0, 9.0])
    order = [2, 0, 3, 1]

    out, _ = _pin(values, durations=durations, counts=counts)
    permuted, _ = _pin(values[:, :, order], durations=durations, counts=counts)

    np.testing.assert_array_equal(permuted, out[:, :, order])
    for a in range(values.shape[2]):
        alone, _ = _pin(values[:, :, [a]], durations=durations, counts=counts)
        np.testing.assert_array_equal(alone[:, :, 0], out[:, :, a])


def test_unselected_columns_keep_exactly_their_values():
    rng = np.random.default_rng(3)
    values = rng.uniform(0.1, 0.9, size=(3, 5, 4))
    selected = np.array([True, False, True, False])

    everything, _ = _pin(values)
    out, unresolved = _pin(values, selected=selected)

    assert unresolved == []
    np.testing.assert_array_equal(out[:, :, ~selected], values[:, :, ~selected])
    np.testing.assert_array_equal(out[:, :, selected], everything[:, :, selected])


def test_input_is_not_modified():
    values = _single([[0.2, 0.5, 0.8]])
    before = values.copy()

    _pin(values)

    np.testing.assert_array_equal(values, before)


# ---------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------

_CORRELATION = ClusterConfig(
    method="hierarchical", representation=Distribution(concurrency="correlation")
)


@pytest.fixture(scope="module")
def testdata():
    return pd.read_csv(TESTDATA_CSV, index_col=0, parse_dates=True)


@pytest.fixture(scope="module")
def wide():
    return pd.read_csv(TEST_DATA_DIR / "wide.csv", index_col=0, parse_dates=True)


def _assert_series_minmax(result, data):
    """Min and max of every column match the input, to float rounding."""
    span = data.max() - data.min()
    for frame in (result.reconstructed, result.cluster_representatives):
        frame = frame[data.columns]
        np.testing.assert_allclose(
            (frame.min() - data.min()) / span, 0.0, rtol=0, atol=1e-9
        )
        np.testing.assert_allclose(
            (frame.max() - data.max()) / span, 0.0, rtol=0, atol=1e-9
        )


def _run_pair(data, **kwargs):
    """The same aggregation without and with the option."""
    return (
        aggregate(data, **kwargs),
        aggregate(data, preserve_column_minmax=True, **kwargs),
    )


@pytest.mark.parametrize("dataset", ["testdata", "wide"])
@pytest.mark.parametrize("n_segments", [None, 4, 6, 12])
def test_series_minmax_and_integral_are_kept(dataset, n_segments, request):
    data = request.getfixturevalue(dataset)
    segments = None if n_segments is None else SegmentConfig(n_segments=n_segments)

    plain, pinned = _run_pair(
        data, n_clusters=8, cluster=_CORRELATION, segments=segments
    )

    _assert_series_minmax(pinned, data)
    # The integral: unchanged by the option, and equal to the input's.
    np.testing.assert_allclose(
        pinned.reconstructed.mean(), plain.reconstructed.mean(), rtol=1e-9
    )
    np.testing.assert_allclose(pinned.reconstructed.mean(), data.mean(), rtol=1e-9)


def test_segmentation_alone_loses_the_extremes(testdata):
    """The situation the option exists for."""
    kwargs = {
        "n_clusters": 8,
        "cluster": ClusterConfig(
            method="hierarchical",
            representation=Distribution(
                concurrency="correlation", preserve_minmax=True
            ),
        ),
        "segments": SegmentConfig(n_segments=6),
    }
    with pytest.warns(UserWarning, match="preserve_column_minmax=True"):
        plain = aggregate(testdata, **kwargs)
    pinned = aggregate(testdata, preserve_column_minmax=True, **kwargs)

    span = testdata.max() - testdata.min()
    shortfall = (testdata.max() - plain.reconstructed.max()) / span
    assert shortfall.max() > 0.05
    _assert_series_minmax(pinned, testdata)


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"cluster": ClusterConfig(method="hierarchical")}, id="medoid"),
        pytest.param(
            {"cluster": ClusterConfig(method="hierarchical", representation="mean")},
            id="mean",
        ),
        pytest.param(
            {
                "cluster": ClusterConfig(method="hierarchical"),
                "extremes": ExtremeConfig(method="append", max_value=["Load"]),
            },
            id="extremes_append",
        ),
        pytest.param(
            {
                "cluster": _CORRELATION,
                "extremes": ExtremeConfig(
                    method="new_cluster", max_value=["Load"], min_value=["T"]
                ),
            },
            id="extremes_new_cluster",
        ),
        pytest.param(
            {"cluster": _CORRELATION, "weights": {"Load": 3.0, "GHI": 0.5}},
            id="weights",
        ),
        pytest.param(
            {
                "cluster": ClusterConfig(
                    method="hierarchical",
                    representation=Distribution(concurrency="correlation"),
                    scale_by_column_means=True,
                )
            },
            id="scale_by_column_means",
        ),
        pytest.param({"cluster": _CORRELATION, "n_clusters": 1}, id="one_cluster"),
        pytest.param(
            {"cluster": _CORRELATION, "preserve_column_means": False},
            id="no_rescale",
        ),
    ],
)
@pytest.mark.parametrize("n_segments", [None, 6])
def test_holds_across_representations_and_options(testdata, kwargs, n_segments):
    kwargs = {"n_clusters": 8, **kwargs}
    if n_segments is not None:
        kwargs["segments"] = SegmentConfig(n_segments=n_segments)

    plain, pinned = _run_pair(testdata, **kwargs)

    _assert_series_minmax(pinned, testdata)
    np.testing.assert_allclose(
        pinned.reconstructed.mean(), plain.reconstructed.mean(), rtol=1e-9
    )


def test_two_segments_are_enough(testdata):
    _, pinned = _run_pair(
        testdata,
        n_clusters=8,
        cluster=_CORRELATION,
        segments=SegmentConfig(n_segments=2),
    )

    _assert_series_minmax(pinned, testdata)


def test_one_segment_warns_and_changes_nothing(testdata):
    kwargs = {
        "n_clusters": 8,
        "cluster": _CORRELATION,
        "segments": SegmentConfig(n_segments=1),
    }
    plain = aggregate(testdata, **kwargs)

    with pytest.warns(UserWarning, match="could not place"):
        pinned = aggregate(testdata, preserve_column_minmax=True, **kwargs)

    pd.testing.assert_frame_equal(pinned.reconstructed, plain.reconstructed)


def test_an_extreme_only_goes_to_a_period_whose_members_reach_it(testdata):
    result = aggregate(
        testdata,
        n_clusters=8,
        cluster=_CORRELATION,
        segments=SegmentConfig(n_segments=6),
        preserve_column_minmax=True,
    )
    assignments = np.asarray(result.cluster_assignments)
    representatives = result.cluster_representatives
    cluster_ids = representatives.index.get_level_values(0)

    for column in testdata.columns:
        days = testdata[column].to_numpy().reshape(len(assignments), -1)
        span = testdata[column].max() - testdata[column].min()
        for extreme, per_day in (
            (testdata[column].min(), days.min(axis=1)),
            (testdata[column].max(), days.max(axis=1)),
        ):
            holders = cluster_ids[
                np.abs(representatives[column].to_numpy() - extreme) <= 1e-9 * span
            ].unique()
            assert len(holders) > 0
            for cluster in holders:
                assert extreme in per_day[assignments == cluster]


def test_typical_periods_stay_inside_the_series_range(wide):
    result = aggregate(
        wide,
        n_clusters=8,
        cluster=_CORRELATION,
        segments=SegmentConfig(n_segments=6),
        preserve_column_minmax=True,
    )
    span = wide.max() - wide.min()
    representatives = result.cluster_representatives[wide.columns]

    assert (representatives.min() >= wide.min() - 1e-9 * span).all()
    assert (representatives.max() <= wide.max() + 1e-9 * span).all()


def test_is_off_by_default(testdata):
    kwargs = {
        "n_clusters": 8,
        "cluster": _CORRELATION,
        "segments": SegmentConfig(n_segments=6),
    }

    default = aggregate(testdata, **kwargs)
    off = aggregate(testdata, preserve_column_minmax=False, **kwargs)

    pd.testing.assert_frame_equal(default.reconstructed, off.reconstructed)
    assert default.clustering.preserve_column_minmax is False
    assert "preserve_column_minmax" not in default.clustering.to_dict()


@pytest.mark.parametrize("n_segments", [None, 6])
def test_stored_result_replays_the_option(testdata, n_segments):
    segments = None if n_segments is None else SegmentConfig(n_segments=n_segments)
    result = aggregate(
        testdata,
        n_clusters=8,
        cluster=_CORRELATION,
        segments=segments,
        preserve_column_minmax=True,
    )

    stored = json.loads(json.dumps(result.clustering.to_dict()))
    assert stored["preserve_column_minmax"] is True
    restored = ClusteringResult.from_dict(stored)
    assert restored.preserve_column_minmax is True

    replayed = restored.apply(testdata)
    pd.testing.assert_frame_equal(
        replayed.reconstructed, result.reconstructed, check_exact=False, rtol=1e-12
    )
    _assert_series_minmax(replayed, testdata)


def test_result_stored_before_the_option_existed_still_loads(testdata):
    result = aggregate(testdata, n_clusters=8, segments=SegmentConfig(n_segments=6))
    stored = result.clustering.to_dict()
    assert "preserve_column_minmax" not in stored

    assert ClusteringResult.from_dict(stored).preserve_column_minmax is False


_PINNING = Distribution(preserve_minmax=True)
_HINT = "preserve_column_minmax=True"


def _hints(testdata, **kwargs):
    """Warnings of one run that point the caller to the option."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        aggregate(testdata.iloc[: 28 * 24], n_clusters=4, **kwargs)
    return [w for w in caught if _HINT in str(w.message)]


@pytest.mark.parametrize("representation", [_PINNING, "distribution_minmax"])
def test_warns_when_segmentation_would_drop_pinned_minmax(testdata, representation):
    hints = _hints(
        testdata,
        cluster=ClusterConfig(method="hierarchical", representation=representation),
        segments=SegmentConfig(n_segments=6),
    )

    assert len(hints) == 1
    assert issubclass(hints[0].category, UserWarning)


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param(
            {"segments": SegmentConfig(n_segments=6), "preserve_column_minmax": True},
            id="option_on",
        ),
        pytest.param(
            {
                "segments": SegmentConfig(n_segments=6),
                "preserve_column_minmax": ["Load"],
            },
            id="option_on_for_some_columns",
        ),
        pytest.param({}, id="no_segmentation"),
        pytest.param(
            {"segments": SegmentConfig(n_segments=24)}, id="one_step_per_segment"
        ),
        pytest.param(
            {
                "segments": SegmentConfig(
                    n_segments=6,
                    representation=Distribution(scope="global", preserve_minmax=True),
                )
            },
            id="segments_keep_period_minmax",
        ),
    ],
)
def test_no_warning_when_minmax_is_not_at_risk(testdata, kwargs):
    cluster = ClusterConfig(method="hierarchical", representation=_PINNING)

    assert _hints(testdata, cluster=cluster, **kwargs) == []


def test_no_warning_without_a_pinning_representation(testdata):
    assert _hints(testdata, segments=SegmentConfig(n_segments=6)) == []


@pytest.mark.parametrize(
    ("setting", "stored"), [(True, True), (["Load", "T"], ("Load", "T"))]
)
def test_tuning_passes_the_option_on(testdata, setting, stored):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tuned = find_optimal_combination(
            testdata.iloc[: 28 * 24],
            data_reduction=0.1,
            period_duration=24,
            cluster=ClusterConfig(method="hierarchical"),
            preserve_column_minmax=setting,
            show_progress=False,
        )

    assert tuned.best_result.clustering.preserve_column_minmax == stored


# ---------------------------------------------------------------------------
# Column selection
# ---------------------------------------------------------------------------


def _peak_and_other_columns(data):
    """Load and temperature columns, and everything else."""
    peak = [c for c in data.columns if c.endswith(("Load", "T"))]
    return peak, [c for c in data.columns if c not in peak]


@pytest.mark.parametrize("dataset", ["testdata", "wide"])
@pytest.mark.parametrize("n_segments", [None, 6])
def test_selection_only_touches_the_selected_columns(dataset, n_segments, request):
    data = request.getfixturevalue(dataset)
    peak, other = _peak_and_other_columns(data)
    kwargs = {
        "n_clusters": 8,
        "cluster": _CORRELATION,
        "segments": None
        if n_segments is None
        else SegmentConfig(n_segments=n_segments),
    }

    off = aggregate(data, **kwargs)
    everything = aggregate(data, preserve_column_minmax=True, **kwargs)
    chosen = aggregate(data, preserve_column_minmax=peak, **kwargs)

    # The selected columns get exactly what the option gives them on its own
    # and the others exactly what they have without it: columns do not interact.
    pd.testing.assert_frame_equal(
        chosen.reconstructed[peak], everything.reconstructed[peak]
    )
    pd.testing.assert_frame_equal(chosen.reconstructed[other], off.reconstructed[other])
    _assert_series_minmax(chosen, data[peak])
    np.testing.assert_allclose(
        chosen.reconstructed.mean(), off.reconstructed.mean(), rtol=1e-9
    )


def test_selection_spares_the_other_columns_the_cost(wide):
    """Why the selection exists: the unselected columns keep their fit."""
    peak, other = _peak_and_other_columns(wide)
    kwargs = {
        "n_clusters": 8,
        "cluster": _CORRELATION,
        "segments": SegmentConfig(n_segments=6),
    }

    def correlation_error(result):
        return np.linalg.norm(
            wide[other].corr().to_numpy()
            - result.reconstructed[other].corr().to_numpy()
        )

    everything = aggregate(wide, preserve_column_minmax=True, **kwargs)
    chosen = aggregate(wide, preserve_column_minmax=peak, **kwargs)

    assert correlation_error(chosen) < 0.6 * correlation_error(everything)
    assert (
        chosen.accuracy.rmse_duration[other].mean()
        < everything.accuracy.rmse_duration[other].mean()
    )


def test_selection_is_validated(testdata):
    with pytest.raises(TypeError, match="list of column names"):
        aggregate(testdata, n_clusters=8, preserve_column_minmax="Load")
    with pytest.raises(TypeError, match="list of column names"):
        aggregate(testdata, n_clusters=8, preserve_column_minmax=3)
    with pytest.raises(ValueError, match="not found in data"):
        aggregate(testdata, n_clusters=8, preserve_column_minmax=["Load", "Price"])


def test_empty_selection_is_off(testdata):
    default = aggregate(testdata, n_clusters=8)
    empty = aggregate(testdata, n_clusters=8, preserve_column_minmax=[])

    pd.testing.assert_frame_equal(empty.reconstructed, default.reconstructed)
    assert empty.clustering.preserve_column_minmax is False


def test_duplicate_names_count_once(testdata):
    result = aggregate(testdata, n_clusters=8, preserve_column_minmax=["Load", "Load"])

    assert result.clustering.preserve_column_minmax == ("Load",)


def test_stored_result_replays_the_selection(testdata):
    result = aggregate(
        testdata,
        n_clusters=8,
        cluster=_CORRELATION,
        segments=SegmentConfig(n_segments=6),
        preserve_column_minmax=["Load", "T"],
    )

    stored = json.loads(json.dumps(result.clustering.to_dict()))
    assert stored["preserve_column_minmax"] == ["Load", "T"]
    restored = ClusteringResult.from_dict(stored)
    assert restored.preserve_column_minmax == ("Load", "T")

    replayed = restored.apply(testdata)
    pd.testing.assert_frame_equal(
        replayed.reconstructed, result.reconstructed, check_exact=False, rtol=1e-12
    )
    _assert_series_minmax(replayed, testdata[["Load", "T"]])


def test_stored_selection_needs_its_columns_in_the_new_data(testdata):
    result = aggregate(testdata, n_clusters=8, preserve_column_minmax=["Load"])

    with pytest.raises(ValueError, match="not found in data"):
        result.clustering.apply(testdata.drop(columns="Load"))
