"""Tests for ``Distribution(segment_aware=True)``."""

from __future__ import annotations

import json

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
from tsam.algorithms.concurrency import CONCURRENCY_METHODS
from tsam.result import ClusteringResult


@pytest.fixture(scope="module")
def testdata() -> pd.DataFrame:
    return pd.read_csv(TESTDATA_CSV, index_col=0, parse_dates=True)


@pytest.fixture(scope="module")
def wide() -> pd.DataFrame:
    return pd.read_csv(TEST_DATA_DIR / "wide.csv", index_col=0, parse_dates=True)


@pytest.mark.parametrize("dataset_name", ["testdata", "wide"])
def test_segment_aware_improves_segmented_distribution_and_concurrency(
    dataset_name: str, request: pytest.FixtureRequest
) -> None:
    data: pd.DataFrame = request.getfixturevalue(dataset_name)
    base = aggregate(
        data,
        n_clusters=8,
        period_duration=24,
        cluster=ClusterConfig(
            method="hierarchical",
            representation=Distribution(concurrency="correlation"),
        ),
        segments=SegmentConfig(n_segments=6),
    )
    aware = aggregate(
        data,
        n_clusters=8,
        period_duration=24,
        cluster=ClusterConfig(
            method="hierarchical",
            representation=Distribution(concurrency="balanced", segment_aware=True),
        ),
        segments=SegmentConfig(n_segments=6),
    )

    assert aware.accuracy.weighted_rmse_duration < base.accuracy.weighted_rmse_duration
    assert aware.concurrency.correlation_error < base.concurrency.correlation_error
    np.testing.assert_allclose(aware.reconstructed.mean(), data.mean(), rtol=1e-9)


@pytest.mark.parametrize("method", CONCURRENCY_METHODS)
def test_segment_aware_supports_every_concurrency_strategy(
    testdata: pd.DataFrame, method: str
) -> None:
    extra = {"reference_attribute": "Load"} if method == "reference" else {}
    res = aggregate(
        testdata,
        n_clusters=6,
        period_duration=24,
        cluster=ClusterConfig(
            method="hierarchical",
            representation=Distribution(
                concurrency=method, segment_aware=True, **extra
            ),
        ),
        segments=SegmentConfig(n_segments=6),
    )
    np.testing.assert_allclose(res.reconstructed.mean(), testdata.mean(), rtol=1e-9)


def test_segment_aware_is_noop_without_segmentation_or_at_boundary_counts(
    testdata: pd.DataFrame,
) -> None:
    plain = aggregate(
        testdata,
        n_clusters=6,
        period_duration=24,
        cluster=ClusterConfig(
            method="hierarchical",
            representation=Distribution(concurrency="balanced"),
        ),
    )
    aware = aggregate(
        testdata,
        n_clusters=6,
        period_duration=24,
        cluster=ClusterConfig(
            method="hierarchical",
            representation=Distribution(concurrency="balanced", segment_aware=True),
        ),
    )
    pd.testing.assert_frame_equal(plain.reconstructed, aware.reconstructed)

    for n_seg in (1, 24):
        p_seg = aggregate(
            testdata,
            n_clusters=6,
            period_duration=24,
            cluster=ClusterConfig(
                method="hierarchical",
                representation=Distribution(concurrency="balanced"),
            ),
            segments=SegmentConfig(n_segments=n_seg),
        )
        a_seg = aggregate(
            testdata,
            n_clusters=6,
            period_duration=24,
            cluster=ClusterConfig(
                method="hierarchical",
                representation=Distribution(concurrency="balanced", segment_aware=True),
            ),
            segments=SegmentConfig(n_segments=n_seg),
        )
        pd.testing.assert_frame_equal(
            p_seg.reconstructed, a_seg.reconstructed, check_exact=False, rtol=1e-12
        )


def test_segment_aware_composes_with_courses_extremes_and_minmax(
    testdata: pd.DataFrame,
) -> None:
    rep = Distribution(
        concurrency="balanced",
        segment_aware=True,
        fitted_columns=["Wind"],
        concurrency_weights={"T": 0.0},
    )
    res = aggregate(
        testdata,
        n_clusters=6,
        period_duration=24,
        cluster=ClusterConfig(method="hierarchical", representation=rep),
        extremes=ExtremeConfig(method="append", max_value=["Load"]),
        segments=SegmentConfig(n_segments=6),
        weights={"Load": 2.0},
        preserve_column_minmax=["Load", "T"],
    )

    rec = res.reconstructed
    np.testing.assert_allclose(rec.mean(), testdata.mean(), rtol=1e-6)
    assert rec["Load"].max() == pytest.approx(testdata["Load"].max(), rel=1e-9)
    assert rec["Load"].min() == pytest.approx(testdata["Load"].min(), rel=1e-9)
    assert rec["T"].max() == pytest.approx(testdata["T"].max(), rel=1e-9)
    assert rec["T"].min() == pytest.approx(testdata["T"].min(), rel=1e-9)


def test_segment_aware_replays_identically_via_apply(
    testdata: pd.DataFrame,
) -> None:
    rep = Distribution(
        concurrency="balanced",
        segment_aware=True,
        fitted_columns=["Wind"],
        concurrency_weights={"T": 0.0},
    )
    res = aggregate(
        testdata,
        n_clusters=6,
        period_duration=24,
        cluster=ClusterConfig(method="hierarchical", representation=rep),
        segments=SegmentConfig(n_segments=6),
        weights={"Load": 2.0},
        preserve_column_minmax=["Load", "T"],
    )

    stored = json.loads(json.dumps(res.clustering.to_dict()))
    replayed = ClusteringResult.from_dict(stored).apply(testdata)
    pd.testing.assert_frame_equal(
        replayed.reconstructed, res.reconstructed, check_exact=False, rtol=1e-12
    )


def test_segment_aware_validation() -> None:
    with pytest.raises(TypeError, match="bool"):
        Distribution(segment_aware="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="scope='local'"):
        Distribution(scope="global", segment_aware=True)
    with pytest.raises(ValueError, match="not supported for segment"):
        SegmentConfig(n_segments=6, representation=Distribution(segment_aware=True))
    d = Distribution(concurrency="balanced", segment_aware=True)
    assert d.to_dict()["segment_aware"] is True
    assert Distribution.from_dict(d.to_dict()) == d


@pytest.mark.parametrize("segment_aware", [False, True])
def test_balanced_zero_variance_fitted_column_no_runtime_warning(
    testdata: pd.DataFrame,
    segment_aware: bool,
) -> None:
    """Flat fitted/course columns inside a cluster must not divide by zero or poison 2-opt swaps."""
    import warnings

    df = testdata.iloc[: 24 * 14].copy()
    df["FlatTariff"] = 120.0
    # Give one day a tiny offset if clustering isolates flat clusters, plus an exact constant column.
    df["SemiFlat"] = 50.0
    df.iloc[:24, df.columns.get_loc("SemiFlat")] = 55.0

    rep = Distribution(
        concurrency="balanced",
        segment_aware=segment_aware,
        fitted_columns=["FlatTariff", "SemiFlat"],
        concurrency_weights={"T": 0.0},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        res = aggregate(
            df,
            n_clusters=4,
            period_duration=24,
            cluster=ClusterConfig(method="hierarchical", representation=rep),
            segments=SegmentConfig(n_segments=6),
            preserve_column_minmax=["Load"],
        )

    assert not res.cluster_representatives.isna().any().any()
    assert not res.reconstructed.isna().any().any()
