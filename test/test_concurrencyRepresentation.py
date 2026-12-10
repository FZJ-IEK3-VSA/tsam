"""Tests for the ``concurrency`` ordering strategies of the distribution
representation.

The distribution representation builds each cluster's typical period from
per-attribute duration curves and then re-orders those values along a synthetic
time axis. ``Distribution.concurrency`` selects how that ordering is derived.
All strategies preserve every attribute's marginal distribution (duration
curve); they differ only in how the attributes' concurrency (co-incidence in
time) across a common time axis is preserved:

- ``independent``: each attribute by its own mean profile (no concurrency);
- ``reference``:   one attribute's ordering, broadcast to all;
- ``medoid``:      the cluster medoid's per-attribute ranks (a real period);
- ``consensus``:   first principal component of all mean profiles;
- ``assignment``:  optimal single ordering vs the mean profile;
- ``best_member``: the per-attribute ranks of the member whose timing best
  reproduces the cluster's correlations;
- ``correlation``: one such member per attribute, chosen jointly.
"""

import numpy as np
import pandas as pd
import pytest

from conftest import TESTDATA_CSV
from tsam import ClusterConfig, Distribution, aggregate
from tsam.algorithms.concurrency import (
    CONCURRENCY_METHODS,
    _order_from_template,
    compute_ordering,
)
from tsam.algorithms.duration_representation import duration_representation

# A small multi-attribute, multi-member cluster: 2 attributes, 3 time steps,
# 3 candidates assigned to a single cluster.
_CANDIDATES = np.array(
    [
        [1.0, 2.0, 3.0, 30.0, 20.0, 10.0],
        [2.0, 4.0, 1.0, 5.0, 25.0, 15.0],
        [3.0, 1.0, 2.0, 12.0, 8.0, 40.0],
    ]
)
_CLUSTER_ORDER = np.array([0, 0, 0])
_TS_PER_PERIOD = 3


def _run(method, **kwargs):
    return np.array(
        duration_representation(
            _CANDIDATES,
            _CLUSTER_ORDER,
            True,
            _TS_PER_PERIOD,
            concurrency_method=method,
            **kwargs,
        )
    )


@pytest.mark.parametrize("method", CONCURRENCY_METHODS)
def test_all_strategies_preserve_marginals(method):
    """Every strategy yields the same per-attribute duration curve (same multiset
    of values per attribute and cluster); only the ordering differs."""
    kwargs = {"reference_attribute_idx": 0} if method == "reference" else {}
    result = _run(method, **kwargs)
    independent = _run("independent")
    for attr in range(2):
        block = slice(attr * _TS_PER_PERIOD, (attr + 1) * _TS_PER_PERIOD)
        np.testing.assert_array_almost_equal(
            np.sort(result[0, block]),
            np.sort(independent[0, block]),
        )


def test_default_matches_independent():
    """No concurrency / no reference == 'independent' (back-compat default)."""
    default = np.array(
        duration_representation(_CANDIDATES, _CLUSTER_ORDER, True, _TS_PER_PERIOD)
    )
    np.testing.assert_array_almost_equal(default, _run("independent"))


def test_reference_default_uses_reference_when_idx_given():
    """No explicit method + a reference index resolves to 'reference'."""
    implicit = np.array(
        duration_representation(
            _CANDIDATES,
            _CLUSTER_ORDER,
            True,
            _TS_PER_PERIOD,
            reference_attribute_idx=1,
        )
    )
    explicit = _run("reference", reference_attribute_idx=1)
    np.testing.assert_array_almost_equal(implicit, explicit)


@pytest.mark.parametrize("method", ["reference", "consensus", "assignment"])
def test_shared_axis_methods_are_comonotone(method):
    """Single-shared-axis strategies place all attributes on one ordering, so
    within the period every attribute is co-monotone with attribute 0."""
    kwargs = {"reference_attribute_idx": 0} if method == "reference" else {}
    result = _run(method, **kwargs)
    order = np.argsort(result[0, 0:_TS_PER_PERIOD], kind="stable")
    for attr in range(2):
        block = slice(attr * _TS_PER_PERIOD, (attr + 1) * _TS_PER_PERIOD)
        ordered = result[0, block][order]
        assert np.all(np.diff(ordered) >= -1e-9)


def test_medoid_method_reproduces_medoid_ordering():
    """The medoid strategy orders each attribute by the medoid period's own
    per-attribute ranks."""
    result = _run("medoid")
    dist = np.linalg.norm(_CANDIDATES[:, None, :] - _CANDIDATES[None, :, :], axis=2)
    medoid = _CANDIDATES[np.argmin(dist.sum(axis=0))]
    for attr in range(2):
        block = slice(attr * _TS_PER_PERIOD, (attr + 1) * _TS_PER_PERIOD)
        medoid_order = np.argsort(medoid[block], kind="stable")
        assert np.all(np.diff(result[0, block][medoid_order]) >= -1e-9)


@pytest.mark.parametrize(
    "method", ["medoid", "consensus", "best_member", "correlation", "balanced"]
)
def test_svd_and_medoid_are_deterministic(method):
    """medoid, best_member and correlation (argmin tie-break) and consensus (SVD
    sign) must be reproducible."""
    a = _run(method)
    b = _run(method)
    np.testing.assert_array_equal(a, b)


def _cluster_inputs(candidates, n_timesteps):
    """The arrays ``duration_representation`` hands to ``compute_ordering``."""
    n_attrs = candidates.shape[1] // n_timesteps
    cluster_data = candidates.reshape(-1, n_attrs, n_timesteps).transpose(1, 0, 2)
    flat = np.sort(cluster_data.reshape(n_attrs, -1), axis=1, kind="stable")
    repr_values = flat.reshape(n_attrs, n_timesteps, len(candidates)).mean(axis=2)
    means = np.round(cluster_data.mean(axis=1), 10)
    return cluster_data, means, repr_values


# The exact order each strategy returned for ``_CANDIDATES`` before
# ``best_member`` was added. Golden files only compare reconstructions to 1e-7;
# this pins the permutations themselves, so a new strategy cannot shift an
# existing one unnoticed.
_PINNED_ORDERS = {
    "independent": [[0, 2, 1], [0, 1, 2]],
    "reference": [[0, 2, 1], [0, 2, 1]],
    "medoid": [[2, 0, 1], [0, 2, 1]],
    "consensus": [[1, 0, 2], [1, 0, 2]],
    "assignment": [[0, 1, 2], [0, 1, 2]],
}


@pytest.mark.parametrize("method", list(_PINNED_ORDERS))
def test_existing_strategies_keep_their_exact_order(method):
    cluster_data, means, repr_values = _cluster_inputs(_CANDIDATES, _TS_PER_PERIOD)
    order = compute_ordering(
        cluster_data, means, repr_values, method, 0 if method == "reference" else None
    )
    np.testing.assert_array_equal(order, _PINNED_ORDERS[method])


def test_template_ties_follow_the_tie_break_profile():
    """Where the template holds one value at several steps, the tie-break
    profile orders them; steps tied in both keep their time order."""
    template = np.array([0.0, 5.0, 0.0, 0.0, 0.0])
    tie_break = np.array([1.0, 9.0, 3.0, 2.0, 1.0])
    np.testing.assert_array_equal(
        _order_from_template(template, tie_break), [0, 4, 3, 2, 1]
    )
    # Plain time order would have put the surplus at the end instead.
    np.testing.assert_array_equal(template.argsort(kind="stable"), [0, 2, 3, 4, 1])


def _correlation_distance(candidate, cluster_data):
    """Squared Frobenius distance between the correlation matrix of one
    candidate period and that of the pooled cluster, computed directly."""
    pooled = cluster_data.reshape(cluster_data.shape[0], -1)
    centre = pooled.mean(axis=1, keepdims=True)
    scale = pooled.std(axis=1, keepdims=True)
    scale[scale == 0] = 1.0
    z = (candidate - centre) / scale
    y = (pooled - centre) / scale
    return ((z @ z.T / z.shape[1] - y @ y.T / y.shape[1]) ** 2).sum()


def _best_member_by_brute_force(cluster_data, means, repr_values):
    n_attrs, n_cands, _ = cluster_data.shape
    rows = np.arange(n_attrs)[:, None]
    orders, errors = [], []
    for member in range(n_cands):
        order = _order_from_template(cluster_data[:, member, :], means)
        candidate = np.empty_like(repr_values)
        candidate[rows, order] = repr_values
        orders.append(order)
        errors.append(_correlation_distance(candidate, cluster_data))
    return orders[int(np.argmin(errors))], np.array(errors)


def test_best_member_picks_the_member_with_the_closest_correlations():
    rng = np.random.default_rng(7)
    candidates = rng.random((6, 3 * 8))  # 6 members, 3 attributes, 8 time steps
    cluster_data, means, repr_values = _cluster_inputs(candidates, 8)
    expected, errors = _best_member_by_brute_force(cluster_data, means, repr_values)
    # The members must really differ in fit, or the test would prove nothing.
    assert np.ptp(errors) > 1e-3

    order = compute_ordering(cluster_data, means, repr_values, "best_member", None)
    np.testing.assert_array_equal(order, expected)


_MEMBER_STRATEGIES = ["best_member", "correlation", "balanced"]


def _fit_error(order, cluster_data, repr_values):
    """Correlation distance of the typical period that ``order`` produces."""
    candidate = np.empty_like(repr_values)
    candidate[np.arange(order.shape[0])[:, None], order] = repr_values
    return _correlation_distance(candidate, cluster_data)


def _random_cluster(seed, n_members=8, n_attrs=5, n_timesteps=6):
    rng = np.random.default_rng(seed)
    candidates = rng.random((n_members, n_attrs * n_timesteps))
    return _cluster_inputs(candidates, n_timesteps)


@pytest.mark.parametrize("seed", range(4))
def test_correlation_fits_better_than_any_single_member(seed):
    """Letting attributes follow different members can only lower the error
    that the best single member leaves, and on unstructured data it does."""
    cluster_data, means, repr_values = _random_cluster(seed)
    single = compute_ordering(cluster_data, means, repr_values, "best_member", None)
    mixed = compute_ordering(cluster_data, means, repr_values, "correlation", None)
    assert _fit_error(mixed, cluster_data, repr_values) < _fit_error(
        single, cluster_data, repr_values
    )


@pytest.mark.parametrize("seed", range(4))
def test_correlation_keeps_every_attribute_on_a_real_members_timing(seed):
    cluster_data, means, repr_values = _random_cluster(seed)
    order = compute_ordering(cluster_data, means, repr_values, "correlation", None)
    member_orders = [
        _order_from_template(cluster_data[:, member, :], means)
        for member in range(cluster_data.shape[1])
    ]
    used = set()
    for attr in range(cluster_data.shape[0]):
        matches = [
            member
            for member, candidate in enumerate(member_orders)
            if np.array_equal(order[attr], candidate[attr])
        ]
        assert matches, f"attribute {attr} follows no member"
        used.add(matches[0])
    # Otherwise it would be best_member, and the test above could not hold.
    assert len(used) > 1


@pytest.mark.parametrize("seed", range(4))
def test_correlation_stops_where_no_single_change_helps(seed):
    """At the result, giving any one attribute any other member's timing does
    not bring the correlations closer."""
    cluster_data, means, repr_values = _random_cluster(seed)
    order = compute_ordering(cluster_data, means, repr_values, "correlation", None)
    reached = _fit_error(order, cluster_data, repr_values)
    for member in range(cluster_data.shape[1]):
        member_order = _order_from_template(cluster_data[:, member, :], means)
        for attr in range(cluster_data.shape[0]):
            trial = order.copy()
            trial[attr] = member_order[attr]
            assert _fit_error(trial, cluster_data, repr_values) >= reached - 1e-8


@pytest.mark.parametrize("method", _MEMBER_STRATEGIES)
def test_member_strategies_do_not_depend_on_the_column_order(method):
    cluster_data, means, repr_values = _random_cluster(5)
    order = compute_ordering(cluster_data, means, repr_values, method, None)
    shuffled = [2, 0, 4, 1, 3]
    reordered = compute_ordering(
        cluster_data[shuffled], means[shuffled], repr_values[shuffled], method, None
    )
    np.testing.assert_array_equal(reordered, order[shuffled])


@pytest.mark.parametrize("method", _MEMBER_STRATEGIES)
def test_member_choice_ignores_column_scaling(method):
    """Column weights rescale attributes before the representation runs; the
    chosen members must not depend on them."""
    rng = np.random.default_rng(11)
    candidates = rng.random((7, 3 * 6))
    cluster_data, means, repr_values = _cluster_inputs(candidates, 6)
    order = compute_ordering(cluster_data, means, repr_values, method, None)

    factors = np.array([1000.0, 1.0, 1e-3])[:, None]
    scaled = compute_ordering(
        cluster_data * factors[:, :, None],
        np.round(means * factors, 10),
        repr_values * factors,
        method,
        None,
    )
    np.testing.assert_array_equal(scaled, order)


@pytest.mark.parametrize("method", _MEMBER_STRATEGIES)
def test_member_strategies_with_one_attribute_match_independent(method):
    """A single attribute has nothing to be concurrent with."""
    candidates = _CANDIDATES[:, :_TS_PER_PERIOD]
    result = duration_representation(
        candidates,
        _CLUSTER_ORDER,
        True,
        _TS_PER_PERIOD,
        concurrency_method=method,
    )
    expected = duration_representation(
        candidates,
        _CLUSTER_ORDER,
        True,
        _TS_PER_PERIOD,
        concurrency_method="independent",
    )
    np.testing.assert_array_equal(np.array(result), np.array(expected))


@pytest.mark.parametrize("method", _MEMBER_STRATEGIES)
def test_member_strategies_reproduce_a_one_member_cluster(method):
    member = np.array([[0.0, 3.0, 0.0, 2.0, 9.0, 4.0, 4.0, 1.0]])
    result = duration_representation(
        member, np.array([0]), True, 4, concurrency_method=method
    )
    np.testing.assert_array_equal(np.array(result), member)


@pytest.mark.parametrize("method", _MEMBER_STRATEGIES)
def test_member_strategies_tolerate_a_constant_attribute(method):
    """A constant attribute has no co-variation; it must not break the fit of
    the others (no division by its zero spread)."""
    rng = np.random.default_rng(3)
    candidates = rng.random((5, 3 * 6))
    candidates[:, 6:12] = 0.25  # the middle attribute is constant
    result = np.array(
        duration_representation(
            candidates,
            np.zeros(5, dtype=int),
            True,
            6,
            concurrency_method=method,
        )
    )
    assert np.isfinite(result).all()
    np.testing.assert_array_equal(result[0, 6:12], 0.25)

    # The choice is the one the two varying attributes alone would make.
    varying = np.delete(candidates, np.s_[6:12], axis=1)
    reduced = np.array(
        duration_representation(
            varying, np.zeros(5, dtype=int), True, 6, concurrency_method=method
        )
    )
    np.testing.assert_array_equal(np.delete(result, np.s_[6:12], axis=1), reduced)


def _aggregate(raw, concurrency, *, preserve_minmax=False, rescale=False, **rep_kw):
    return aggregate(
        raw,
        n_clusters=8,
        period_duration=24,
        cluster=ClusterConfig(
            method="hierarchical",
            use_duration_curves=False,
            representation=Distribution(
                scope="local",
                preserve_minmax=preserve_minmax,
                concurrency=concurrency,
                **rep_kw,
            ),
        ),
        preserve_column_means=rescale,
    )


def test_medoid_improves_concurrency_over_independent():
    """On real, multi-attribute data the medoid strategy preserves the
    cross-attribute correlation structure better than independent ordering,
    while keeping the same marginal (duration-curve) error."""
    raw = pd.read_csv(TESTDATA_CSV, index_col=0)
    independent = _aggregate(raw, "independent")
    medoid = _aggregate(raw, "medoid")

    assert (
        medoid.concurrency.correlation_error < independent.concurrency.correlation_error
    )
    np.testing.assert_allclose(
        medoid.accuracy.rmse_duration.values,
        independent.accuracy.rmse_duration.values,
        rtol=1e-9,
        atol=1e-12,
    )


def _pairwise_duration_error(result):
    """Duration-curve error of every pairwise sum and difference of the
    range-normalised columns: what a model that adds or subtracts two columns at
    each time step would see."""
    span = result.original.max() - result.original.min()
    original = ((result.original - result.original.min()) / span).to_numpy()
    aggregated = ((result.reconstructed - result.original.min()) / span).to_numpy()
    squared = []
    for i in range(original.shape[1]):
        for j in range(i + 1, original.shape[1]):
            for sign in (1.0, -1.0):
                a = np.sort(original[:, i] + sign * original[:, j])
                b = np.sort(aggregated[:, i] + sign * aggregated[:, j])
                squared.append(((a - b) ** 2).mean())
    return float(np.sqrt(np.mean(squared)))


def test_best_member_improves_on_medoid_at_the_same_marginal_error():
    """Choosing the template period for its joint fit rather than for being
    central reproduces the co-occurrence of attributes better, and still keeps
    every attribute's duration curve."""
    raw = pd.read_csv(TESTDATA_CSV, index_col=0)
    independent = _aggregate(raw, "independent")
    medoid = _aggregate(raw, "medoid")
    best = _aggregate(raw, "best_member")

    np.testing.assert_allclose(
        best.accuracy.rmse_duration.values,
        independent.accuracy.rmse_duration.values,
        rtol=1e-9,
        atol=1e-12,
    )
    assert best.concurrency.correlation_error < medoid.concurrency.correlation_error
    assert (
        best.concurrency.rank_correlation_error
        < medoid.concurrency.rank_correlation_error
    )
    assert _pairwise_duration_error(best) < _pairwise_duration_error(medoid)
    assert _pairwise_duration_error(best) < _pairwise_duration_error(independent)


def test_correlation_improves_on_best_member_at_the_same_marginal_error():
    """One member per attribute reproduces the co-occurrence of attributes
    better than one member for all, and still keeps every attribute's duration
    curve."""
    raw = pd.read_csv(TESTDATA_CSV, index_col=0)
    independent = _aggregate(raw, "independent")
    medoid = _aggregate(raw, "medoid")
    best = _aggregate(raw, "best_member")
    correlation = _aggregate(raw, "correlation")

    np.testing.assert_allclose(
        correlation.accuracy.rmse_duration.values,
        independent.accuracy.rmse_duration.values,
        rtol=1e-9,
        atol=1e-12,
    )
    assert (
        correlation.concurrency.correlation_error < best.concurrency.correlation_error
    )
    assert (
        correlation.concurrency.rank_correlation_error
        < best.concurrency.rank_correlation_error
    )
    assert _pairwise_duration_error(correlation) < _pairwise_duration_error(best)
    assert _pairwise_duration_error(correlation) < _pairwise_duration_error(medoid)


def test_balanced_smooths_ramps_and_improves_segmented_concurrency():
    """balanced preserves the exact same marginal duration curves as correlation
    while reducing intra-period step roughness and surviving segmentation better."""
    from tsam import SegmentConfig
    from tsam.metrics import chronology_statistics

    raw = pd.read_csv(TESTDATA_CSV, index_col=0)
    correlation = _aggregate(raw, "correlation")
    balanced = _aggregate(raw, "balanced")

    np.testing.assert_allclose(
        balanced.accuracy.rmse_duration.values,
        correlation.accuracy.rmse_duration.values,
        rtol=1e-9,
        atol=1e-12,
    )
    assert (
        balanced.concurrency.correlation_error
        < correlation.concurrency.correlation_error
    )
    assert balanced.accuracy.weighted_rmse < correlation.accuracy.weighted_rmse

    chrono = chronology_statistics(
        {
            "original": raw,
            "correlation": correlation.reconstructed,
            "balanced": balanced.reconstructed,
        },
        n_timesteps_per_period=24,
    )
    ramps = chrono.xs("mean_abs_ramp", axis=1, level="statistic")
    corr_ratio = float((ramps.loc["correlation"] / ramps.loc["original"]).mean())
    bal_ratio = float((ramps.loc["balanced"] / ramps.loc["original"]).mean())
    assert abs(bal_ratio - 1.0) < abs(corr_ratio - 1.0)

    # Also verify segmented correlation improves over correlation ordering
    seg_corr = aggregate(
        raw,
        n_clusters=8,
        period_duration=24,
        cluster=ClusterConfig(
            method="hierarchical",
            representation=Distribution(concurrency="correlation"),
        ),
        segments=SegmentConfig(n_segments=6),
    )
    seg_bal = aggregate(
        raw,
        n_clusters=8,
        period_duration=24,
        cluster=ClusterConfig(
            method="hierarchical",
            representation=Distribution(concurrency="balanced"),
        ),
        segments=SegmentConfig(n_segments=6),
    )
    assert (
        seg_bal.concurrency.correlation_error < seg_corr.concurrency.correlation_error
    )


@pytest.mark.parametrize("method", _MEMBER_STRATEGIES)
def test_member_strategies_put_no_sunshine_where_there_is_never_any(method):
    """A template day with a long night has fewer sunny hours than the cluster's
    duration curve has non-zero values. The surplus must go to dawn and dusk,
    not to the end of the day."""
    raw = pd.read_csv(TESTDATA_CSV, index_col=0)
    best = _aggregate(raw, method)

    original = raw["GHI"].to_numpy().reshape(-1, 24)
    always_dark = original.max(axis=0) == 0
    assert always_dark.any()
    aggregated = best.reconstructed["GHI"].to_numpy().reshape(-1, 24)
    np.testing.assert_array_equal(aggregated[:, always_dark], 0.0)


@pytest.mark.filterwarnings("ignore:The cluster is too small:UserWarning")
def test_medoid_with_minmax_preserves_envelope_and_integral():
    """medoid + preserve_minmax + rescale stays inside the input envelope and
    preserves the integral."""
    raw = pd.read_csv(TESTDATA_CSV, index_col=0)
    predicted = _aggregate(
        raw, "medoid", preserve_minmax=True, rescale=True
    ).reconstructed

    assert (predicted.max() <= raw.max() + 1e-10).all()
    assert (predicted.min() >= raw.min() - 1e-10).all()
    np.testing.assert_allclose(raw.sum(), predicted.sum(), rtol=5e-3)


@pytest.mark.filterwarnings("ignore:The cluster is too small:UserWarning")
@pytest.mark.parametrize(
    "concurrency", ["independent", "medoid", "best_member", "correlation", "balanced"]
)
def test_periodwise_minmax_preserves_integral_without_rescaling(concurrency):
    """Period-wise distribution + min/max preserves the integral on its own
    (even with rescaling off), while still pinning the peaks. Holds for every
    ordering strategy, since the ordering is only a permutation."""
    raw = pd.read_csv(TESTDATA_CSV, index_col=0)
    predicted = _aggregate(
        raw, concurrency, preserve_minmax=True, rescale=False
    ).reconstructed

    np.testing.assert_allclose(raw.sum(), predicted.sum(), rtol=1e-9)
    assert (predicted.max() <= raw.max() + 1e-9).all()
    assert (predicted.min() >= raw.min() - 1e-9).all()


def test_concurrency_validation_errors():
    raw = pd.read_csv(TESTDATA_CSV, index_col=0)

    # concurrency (non-independent) requires scope='local' — caught in config
    with pytest.raises(ValueError, match="scope='local'"):
        Distribution(scope="global", concurrency="medoid")
    for name in ("best_member", "correlation", "balanced"):
        with pytest.raises(ValueError, match="scope='local'"):
            Distribution(scope="global", concurrency=name)

    # global scope reaches the algorithm guard for an explicit non-independent
    # method only if config validation is bypassed; verify the reference-name
    # check at aggregation time instead.
    with pytest.raises(ValueError, match="not one of the data columns"):
        _aggregate(raw, "reference", reference_attribute="NOPE")


def test_distribution_config_concurrency_roundtrip():
    for name in ("medoid", "best_member", "correlation", "balanced"):
        dist = Distribution(concurrency=name)
        assert dist.to_dict()["concurrency"] == name
        assert Distribution.from_dict(dist.to_dict()).concurrency == name

    dist_ref = Distribution(reference_attribute="Load")
    assert dist_ref.to_dict()["reference_attribute"] == "Load"
    assert Distribution.from_dict(dist_ref.to_dict()).reference_attribute == "Load"

    with pytest.raises(ValueError, match="scope='local'"):
        Distribution(scope="global", concurrency="medoid")

    with pytest.raises(ValueError, match="requires reference_attribute"):
        Distribution(concurrency="reference")


def test_config_and_algorithm_list_the_same_strategies():
    """The config validates against the names the algorithm registry accepts."""
    from tsam.config import CONCURRENCY_METHODS as config_methods

    assert config_methods == CONCURRENCY_METHODS


def test_unknown_concurrency_method_is_rejected_at_construction():
    """A misspelt strategy fails when the config is built, not mid-aggregation."""
    with pytest.raises(ValueError, match="Unknown concurrency method 'mediod'"):
        Distribution(concurrency="mediod")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "method",
    [
        "independent",
        "medoid",
        "consensus",
        "assignment",
        "best_member",
        "correlation",
        "balanced",
    ],
)
def test_reference_attribute_warns_when_the_strategy_ignores_it(method):
    """Only ``reference`` uses reference_attribute; elsewhere it is ignored."""
    with pytest.warns(UserWarning, match="reference_attribute='Load' has no effect"):
        dist = Distribution(concurrency=method, reference_attribute="Load")
    # A warning, not an error: a stored configuration carrying both keeps loading.
    with pytest.warns(UserWarning, match="has no effect"):
        assert Distribution.from_dict(dist.to_dict()) == dist


def test_reference_attribute_without_strategy_does_not_warn():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Distribution(reference_attribute="Load")
        Distribution(concurrency="reference", reference_attribute="Load")


@pytest.mark.parametrize(
    "method", ["medoid", "reference", "best_member", "correlation", "balanced"]
)
def test_concurrency_rejected_on_segment_representation(method):
    """concurrency / reference_attribute belong on the cluster representation,
    not the segment representation."""
    from tsam import SegmentConfig

    raw = pd.read_csv(TESTDATA_CSV, index_col=0)
    kw = {"reference_attribute": "Load"} if method == "reference" else {}
    with pytest.raises(ValueError, match="not supported for segment"):
        aggregate(
            raw,
            n_clusters=8,
            period_duration=24,
            cluster=ClusterConfig(method="hierarchical", representation="mean"),
            segments=SegmentConfig(
                n_segments=8,
                representation=Distribution(concurrency=method, **kw),
            ),
            preserve_column_means=False,
        )
