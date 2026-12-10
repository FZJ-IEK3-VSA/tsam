"""Tests for ``Distribution(mean_columns=..., medoid_columns=...)``.

The distribution representation gives every column the right set of values and
then decides when to place them. For some columns the value at each moment
matters more than the set of values, a price curve for example. Those columns
can keep a time course instead: the mean of the cluster's periods, or the
course of one real period of the cluster. All other columns stay as they are,
and the strategies that fit the pairing of columns order them to fit these
courses as well.
"""

import json

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import cdist

from conftest import TESTDATA_CSV
from tsam import ClusterConfig, Distribution, SegmentConfig, aggregate
from tsam.algorithms.concurrency import CONCURRENCY_METHODS
from tsam.algorithms.duration_representation import duration_representation
from tsam.result import ClusteringResult

# ---------------------------------------------------------------------------
# Representation kernel: one cluster of five members, three attributes
# ---------------------------------------------------------------------------

_N_MEMBERS, _N_ATTRS, _N_STEPS = 5, 3, 6
_MEMBERS = np.random.default_rng(11).uniform(0.0, 1.0, (_N_MEMBERS, _N_ATTRS, _N_STEPS))
_CANDIDATES = _MEMBERS.reshape(_N_MEMBERS, -1)
_ONE_CLUSTER = np.zeros(_N_MEMBERS, dtype=int)
_FITTING = ["best_member", "correlation", "balanced"]


def _represent(method, course_attributes=None):
    """The single cluster's typical period, shape ``(attributes, steps)``."""
    kwargs = {"reference_attribute_idx": 0} if method == "reference" else {}
    centers = duration_representation(
        _CANDIDATES,
        _ONE_CLUSTER,
        True,
        _N_STEPS,
        concurrency_method=method,
        course_attributes=course_attributes,
        **kwargs,
    )
    return np.asarray(centers[0]).reshape(_N_ATTRS, _N_STEPS)


def _medoid_member(attributes):
    """Member with the smallest summed distance to the others on ``attributes``."""
    rows = _MEMBERS[:, attributes, :].reshape(_N_MEMBERS, -1)
    return int(np.argmin(cdist(rows, rows).sum(axis=0)))


@pytest.mark.parametrize("method", CONCURRENCY_METHODS)
def test_mean_course_is_the_mean_of_the_members(method):
    out = _represent(method, {1: "mean"})

    np.testing.assert_allclose(out[1], _MEMBERS[:, 1, :].mean(axis=0), rtol=1e-12)


@pytest.mark.parametrize("method", CONCURRENCY_METHODS)
def test_medoid_course_is_the_most_central_real_member(method):
    out = _represent(method, {1: "medoid"})

    np.testing.assert_array_equal(out[1], _MEMBERS[_medoid_member([1]), 1, :])


def test_medoid_columns_all_come_from_the_same_member():
    out = _represent("correlation", {0: "medoid", 2: "medoid"})

    member = _medoid_member([0, 2])
    np.testing.assert_array_equal(out[0], _MEMBERS[member, 0, :])
    np.testing.assert_array_equal(out[2], _MEMBERS[member, 2, :])
    # Judged together, not column by column: here the two would disagree.
    assert _medoid_member([0]) != _medoid_member([2])


def test_mean_and_medoid_columns_can_be_combined():
    out = _represent("correlation", {0: "mean", 2: "medoid"})

    np.testing.assert_allclose(out[0], _MEMBERS[:, 0, :].mean(axis=0), rtol=1e-12)
    np.testing.assert_array_equal(out[2], _MEMBERS[_medoid_member([2]), 2, :])


@pytest.mark.parametrize("method", CONCURRENCY_METHODS)
@pytest.mark.parametrize("course", ["mean", "medoid", "fitted"])
def test_other_attributes_keep_their_duration_curve(method, course):
    plain = _represent(method)
    out = _represent(method, {1: course})

    for a in (0, 2):
        np.testing.assert_array_equal(np.sort(out[a]), np.sort(plain[a]))


@pytest.mark.parametrize("method", CONCURRENCY_METHODS)
def test_fitted_course_is_always_a_real_member(method):
    out = _represent(method, {1: "fitted"})
    assert np.isclose(_MEMBERS[:, 1, :], out[1], rtol=0, atol=1e-12).all(axis=1).any()


@pytest.mark.parametrize(
    "method", [m for m in CONCURRENCY_METHODS if m not in _FITTING]
)
@pytest.mark.parametrize("course", ["mean", "medoid", "fitted"])
def test_strategies_without_a_fit_leave_the_other_attributes_untouched(method, course):
    plain = _represent(method)
    out = _represent(method, {1: course})

    np.testing.assert_array_equal(out[[0, 2]], plain[[0, 2]])


def test_courses_need_the_cluster_scope():
    with pytest.raises(ValueError, match="scope='local'"):
        duration_representation(
            _CANDIDATES, _ONE_CLUSTER, False, _N_STEPS, course_attributes={1: "mean"}
        )


def test_unknown_course_is_rejected():
    with pytest.raises(ValueError, match="Unknown course"):
        _represent("independent", {1: "maxoid"})


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def test_column_lists_are_stored_as_tuples_without_duplicates():
    representation = Distribution(
        mean_columns=["Wind", "Wind"], medoid_columns=["Load"]
    )

    assert representation.mean_columns == ("Wind",)
    assert representation.medoid_columns == ("Load",)
    assert hash(representation) == hash(
        Distribution(mean_columns=("Wind",), medoid_columns=("Load",))
    )


def test_bare_string_is_rejected():
    with pytest.raises(TypeError, match="list of column names"):
        Distribution(mean_columns="Wind")
    with pytest.raises(TypeError, match="list of column names"):
        Distribution(medoid_columns="Wind")
    with pytest.raises(TypeError, match="list of column names"):
        Distribution(fitted_columns="Wind")


def test_column_cannot_follow_two_courses():
    with pytest.raises(ValueError, match="both mean_columns and medoid_columns"):
        Distribution(mean_columns=["Wind"], medoid_columns=["Wind", "Load"])
    with pytest.raises(ValueError, match="both mean_columns and fitted_columns"):
        Distribution(mean_columns=["Wind"], fitted_columns=["Wind"])
    with pytest.raises(ValueError, match="both medoid_columns and fitted_columns"):
        Distribution(medoid_columns=["Wind"], fitted_columns=["Wind"])


def test_global_scope_is_rejected():
    with pytest.raises(ValueError, match="scope='local'"):
        Distribution(scope="global", mean_columns=["Wind"])
    with pytest.raises(ValueError, match="scope='local'"):
        Distribution(scope="global", fitted_columns=["Wind"])


def test_segment_representation_is_rejected():
    with pytest.raises(ValueError, match="not supported for segment"):
        SegmentConfig(n_segments=6, representation=Distribution(mean_columns=["Wind"]))
    with pytest.raises(ValueError, match="not supported for segment"):
        SegmentConfig(
            n_segments=6, representation=Distribution(fitted_columns=["Wind"])
        )


def test_config_round_trip():
    representation = Distribution(
        concurrency="correlation",
        mean_columns=["Wind"],
        medoid_columns=["Load"],
        fitted_columns=["T"],
    )

    stored = json.loads(json.dumps(representation.to_dict()))
    assert stored["mean_columns"] == ["Wind"]
    assert stored["medoid_columns"] == ["Load"]
    assert stored["fitted_columns"] == ["T"]
    assert Distribution.from_dict(stored) == representation

    cluster = ClusterConfig(method="hierarchical", representation=representation)
    assert ClusterConfig.from_dict(json.loads(json.dumps(cluster.to_dict()))) == cluster


def test_plain_distribution_serializes_as_before():
    assert Distribution(concurrency="correlation").to_dict() == {
        "type": "distribution",
        "concurrency": "correlation",
    }


# ---------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def testdata():
    return pd.read_csv(TESTDATA_CSV, index_col=0, parse_dates=True)


def _aggregate(data, representation, **kwargs):
    return aggregate(
        data,
        n_clusters=8,
        cluster=ClusterConfig(method="hierarchical", representation=representation),
        **kwargs,
    )


def test_mean_column_matches_the_mean_representation(testdata):
    """Same clustering, so the column must equal a plain mean representation."""
    mixed = _aggregate(
        testdata, Distribution(concurrency="correlation", mean_columns=["Wind"])
    )
    mean = _aggregate(testdata, "mean")

    np.testing.assert_allclose(
        mixed.reconstructed["Wind"], mean.reconstructed["Wind"], rtol=1e-9, atol=1e-9
    )
    np.testing.assert_allclose(
        mixed.reconstructed["Wind"].mean(), testdata["Wind"].mean(), rtol=1e-9
    )


def test_medoid_column_is_a_real_day_of_its_cluster(testdata):
    result = _aggregate(
        testdata,
        Distribution(concurrency="correlation", medoid_columns=["Wind"]),
        preserve_column_means=False,
    )
    days = testdata["Wind"].to_numpy().reshape(-1, 24)
    assignments = np.asarray(result.cluster_assignments)
    courses = result.cluster_representatives["Wind"].unstack().to_numpy()

    for cluster, course in enumerate(courses):
        members = days[assignments == cluster]
        assert np.isclose(members, course, rtol=0, atol=1e-9).all(axis=1).any()


@pytest.mark.parametrize("concurrency", ["best_member", "correlation", "balanced"])
def test_fitted_column_is_a_real_day_and_improves_co_occurrence_over_medoid(
    testdata, concurrency
):
    fitted = _aggregate(
        testdata,
        Distribution(concurrency=concurrency, fitted_columns=["Wind"]),
        preserve_column_means=False,
    )
    medoid = _aggregate(
        testdata,
        Distribution(concurrency=concurrency, medoid_columns=["Wind"]),
        preserve_column_means=False,
    )
    days = testdata["Wind"].to_numpy().reshape(-1, 24)
    assignments = np.asarray(fitted.cluster_assignments)
    courses = fitted.cluster_representatives["Wind"].unstack().to_numpy()
    for cluster, course in enumerate(courses):
        members = days[assignments == cluster]
        assert np.isclose(members, course, rtol=0, atol=1e-9).all(axis=1).any()

    assert fitted.concurrency.correlation_error < medoid.concurrency.correlation_error


def test_other_columns_keep_their_distribution_fit(testdata):
    plain = _aggregate(testdata, Distribution(concurrency="correlation"))
    mixed = _aggregate(
        testdata, Distribution(concurrency="correlation", mean_columns=["Wind"])
    )

    others = ["GHI", "T", "Load"]
    np.testing.assert_allclose(
        mixed.accuracy.rmse_duration[others],
        plain.accuracy.rmse_duration[others],
        rtol=1e-9,
    )


@pytest.mark.parametrize("columns", ["mean_columns", "medoid_columns"])
def test_course_lowers_the_time_step_error_of_its_column(testdata, columns):
    """What the option is for."""
    plain = _aggregate(testdata, Distribution(concurrency="correlation"))
    mixed = _aggregate(
        testdata, Distribution(concurrency="correlation", **{columns: ["Wind"]})
    )

    assert mixed.accuracy.rmse["Wind"] < 0.9 * plain.accuracy.rmse["Wind"]


def test_fit_pairs_the_other_columns_with_the_course(testdata):
    def pair_error(concurrency):
        rec = _aggregate(
            testdata, Distribution(concurrency=concurrency, mean_columns=["Load"])
        ).reconstructed
        return np.sqrt(
            np.mean(
                [
                    (testdata["Load"].corr(testdata[c]) - rec["Load"].corr(rec[c])) ** 2
                    for c in ("GHI", "T", "Wind")
                ]
            )
        )

    assert pair_error("correlation") < 0.5 * pair_error("independent")
    assert pair_error("best_member") < 0.5 * pair_error("independent")


def test_unknown_column_is_rejected(testdata):
    with pytest.raises(ValueError, match="not in the data"):
        _aggregate(testdata, Distribution(mean_columns=["Price"]))


def test_combines_with_segments_weights_and_minmax(testdata):
    result = _aggregate(
        testdata,
        Distribution(
            concurrency="correlation", mean_columns=["Wind"], medoid_columns=["T"]
        ),
        segments=SegmentConfig(n_segments=6),
        weights={"Load": 2.0},
        preserve_column_minmax=["Load"],
    )

    rec = result.reconstructed
    assert rec["Load"].max() == pytest.approx(testdata["Load"].max(), rel=1e-9)
    assert rec["Load"].min() == pytest.approx(testdata["Load"].min(), rel=1e-9)
    np.testing.assert_allclose(rec.mean(), testdata.mean(), rtol=1e-6)


@pytest.mark.parametrize("n_segments", [None, 6])
def test_stored_result_replays_the_courses(testdata, n_segments):
    result = _aggregate(
        testdata,
        Distribution(
            concurrency="balanced",
            mean_columns=["Wind"],
            medoid_columns=["T"],
            fitted_columns=["Load"],
        ),
        segments=None if n_segments is None else SegmentConfig(n_segments=n_segments),
    )

    stored = json.loads(json.dumps(result.clustering.to_dict()))
    replayed = ClusteringResult.from_dict(stored).apply(testdata)

    pd.testing.assert_frame_equal(
        replayed.reconstructed, result.reconstructed, check_exact=False, rtol=1e-12
    )
