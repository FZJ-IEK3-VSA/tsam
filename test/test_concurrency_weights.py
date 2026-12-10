"""Tests for ``Distribution(concurrency_weights=...)``."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from conftest import TEST_DATA_DIR, TESTDATA_CSV
from tsam import ClusterConfig, Distribution, SegmentConfig, aggregate
from tsam.metrics import combination_accuracy
from tsam.result import ClusteringResult


@pytest.fixture(scope="module")
def testdata() -> pd.DataFrame:
    return pd.read_csv(TESTDATA_CSV, index_col=0, parse_dates=True)


@pytest.fixture(scope="module")
def wide() -> pd.DataFrame:
    return pd.read_csv(TEST_DATA_DIR / "wide.csv", index_col=0, parse_dates=True)


@pytest.mark.parametrize("method", ["best_member", "correlation", "balanced"])
def test_zero_weight_column_keeps_smooth_independent_ordering(
    testdata: pd.DataFrame, method: str
) -> None:
    indep = aggregate(
        testdata,
        n_clusters=8,
        period_duration=24,
        cluster=ClusterConfig(
            method="hierarchical",
            representation=Distribution(concurrency="independent"),
        ),
    )
    weighted = aggregate(
        testdata,
        n_clusters=8,
        period_duration=24,
        cluster=ClusterConfig(
            method="hierarchical",
            representation=Distribution(
                concurrency=method,
                concurrency_weights={"T": 0.0},
            ),
        ),
    )
    pd.testing.assert_series_equal(
        weighted.reconstructed["T"],
        indep.reconstructed["T"],
        check_exact=False,
        rtol=1e-12,
    )


def test_excluding_temperature_improves_wide_residual_load(wide: pd.DataFrame) -> None:
    spans = wide.max() - wide.min()
    resid = {}
    for col in wide.columns:
        for suf, sign in (("Load", 1.0), ("GHI", -1.0), ("Wind", -1.0)):
            if str(col).endswith(suf):
                resid[col] = sign / spans[col]

    unweighted = aggregate(
        wide,
        n_clusters=8,
        period_duration=24,
        cluster=ClusterConfig(
            method="hierarchical",
            representation=Distribution(concurrency="balanced"),
        ),
    )
    no_temp_weights = {c: 0.0 for c in wide.columns if str(c).endswith("T")}
    weighted = aggregate(
        wide,
        n_clusters=8,
        period_duration=24,
        cluster=ClusterConfig(
            method="hierarchical",
            representation=Distribution(
                concurrency="balanced",
                concurrency_weights=no_temp_weights,
            ),
        ),
    )

    err_unw = combination_accuracy(
        wide, unweighted.reconstructed, {"resid": resid}
    ).loc["resid", "rmse_duration"]
    err_w = combination_accuracy(wide, weighted.reconstructed, {"resid": resid}).loc[
        "resid", "rmse_duration"
    ]
    assert err_w < err_unw


@pytest.mark.parametrize("method", ["best_member", "correlation", "balanced"])
def test_concurrency_weights_are_scale_invariant(
    testdata: pd.DataFrame, method: str
) -> None:
    small = aggregate(
        testdata,
        n_clusters=6,
        period_duration=24,
        cluster=ClusterConfig(
            method="hierarchical",
            representation=Distribution(
                concurrency=method,
                concurrency_weights={"Load": 0.2, "GHI": 0.1, "Wind": 0.1, "T": 0.0},
            ),
        ),
    )
    large = aggregate(
        testdata,
        n_clusters=6,
        period_duration=24,
        cluster=ClusterConfig(
            method="hierarchical",
            representation=Distribution(
                concurrency=method,
                concurrency_weights={
                    "Load": 20.0,
                    "GHI": 10.0,
                    "Wind": 10.0,
                    "T": 0.0,
                },
            ),
        ),
    )
    pd.testing.assert_frame_equal(
        small.reconstructed, large.reconstructed, check_exact=False, rtol=1e-12
    )


def test_explicit_pair_weights_and_json_roundtrip(testdata: pd.DataFrame) -> None:
    d1 = Distribution(
        concurrency="balanced",
        concurrency_weights={
            "T": 0.0,
            ("Load", "GHI"): 3.0,
            ("Wind", "Load"): 2.5,
        },
    )
    d2 = Distribution(
        concurrency="balanced",
        concurrency_weights={
            ("GHI", "Load"): 3.0,
            ("Load", "Wind"): 2.5,
            "T": 0.0,
        },
    )
    assert d1 == d2
    assert hash(d1) == hash(d2)

    payload = json.loads(json.dumps(d1.to_dict()))
    assert Distribution.from_dict(payload) == d1

    res = aggregate(
        testdata,
        n_clusters=6,
        period_duration=24,
        cluster=ClusterConfig(method="hierarchical", representation=d1),
    )
    stored = json.loads(json.dumps(res.clustering.to_dict()))
    replayed = ClusteringResult.from_dict(stored).apply(testdata)
    pd.testing.assert_frame_equal(
        replayed.reconstructed, res.reconstructed, check_exact=False, rtol=1e-12
    )


def test_validation_and_warnings(testdata: pd.DataFrame) -> None:
    with pytest.raises(TypeError, match="mapping"):
        Distribution(concurrency="correlation", concurrency_weights=["Load"])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="numbers"):
        Distribution(concurrency="correlation", concurrency_weights={"Load": True})
    with pytest.raises(ValueError, match="non-negative"):
        Distribution(concurrency="correlation", concurrency_weights={"Load": -1.0})
    with pytest.raises(ValueError, match="non-negative"):
        Distribution(
            concurrency="correlation", concurrency_weights={"Load": float("nan")}
        )
    with pytest.raises(ValueError, match="against itself"):
        Distribution(
            concurrency="correlation", concurrency_weights={("Load", "Load"): 1.0}
        )
    with pytest.raises(ValueError, match="Duplicate symmetric pair"):
        Distribution(
            concurrency="correlation",
            concurrency_weights={("Load", "GHI"): 1.0, ("GHI", "Load"): 2.0},
        )
    with pytest.raises(ValueError, match="scope='local'"):
        Distribution(scope="global", concurrency_weights={"Load": 1.0})
    with pytest.raises(ValueError, match="not supported for segment"):
        SegmentConfig(
            n_segments=6,
            representation=Distribution(
                concurrency="independent", concurrency_weights={"Load": 1.0}
            ),
        )
    with pytest.warns(UserWarning, match="concurrency_weights has no effect"):
        Distribution(concurrency="independent", concurrency_weights={"Load": 2.0})
    with pytest.raises(ValueError, match="not in the data"):
        aggregate(
            testdata,
            n_clusters=4,
            period_duration=24,
            cluster=ClusterConfig(
                method="hierarchical",
                representation=Distribution(
                    concurrency="correlation", concurrency_weights={"Missing": 1.0}
                ),
            ),
        )
