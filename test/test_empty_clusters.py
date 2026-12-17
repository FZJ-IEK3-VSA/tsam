"""Empty clusters must never arise in the pipeline.

Extreme periods used to be moved out of the clusters they had been clustered
into, and ``method="new_cluster"`` reassigned every period that sat closer to an
extreme profile than to its own center, with nothing to stop it from taking all
of them. The cluster it emptied survived with a representative standing for no
periods (issues #478 and #480), and was later dropped in silence, returning
fewer typical periods than requested.

Extremes are now held out of clustering, and every regular cluster keeps an
anchor that ``new_cluster`` may not take, so no cluster can be emptied.
"""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from conftest import TESTDATA_CSV
from tsam import ClusterConfig, ExtremeConfig, aggregate
from tsam.algorithms.clustering import assign_clusters
from tsam.algorithms.representations import representations

# The combination that used to empty a regular cluster on this dataset: the
# distribution_minmax representatives are extreme enough for the peak-Load day
# to absorb every member of one cluster, but for its anchor.
EMPTYING_CASE = {
    "n_clusters": 8,
    "period_duration": 24,
    "cluster": ClusterConfig(
        method="hierarchical", representation="distribution_minmax"
    ),
    "extremes": ExtremeConfig(method="new_cluster", max_value=["Load"]),
}


@pytest.fixture
def raw():
    return pd.read_csv(TESTDATA_CSV, index_col=0)


def test_every_cluster_represents_at_least_one_period(raw):
    result = aggregate(raw, **EMPTYING_CASE)
    assert result.n_clusters == 8 + 1  # every regular cluster plus the extreme

    representative_ids = set(
        result.cluster_representatives.index.get_level_values(0).unique().tolist()
    )
    used_labels = {int(label) for label in result.cluster_assignments}

    assert representative_ids == used_labels
    assert representative_ids == set(range(len(representative_ids)))
    assert result.n_clusters == result.clustering.n_clusters


def test_clustering_that_used_to_empty_a_cluster_transfers(raw):
    for preserve_column_means in (True, False):
        result = aggregate(
            raw, preserve_column_means=preserve_column_means, **EMPTYING_CASE
        )
        transferred = result.clustering.apply(raw)

        assert transferred.n_clusters == result.n_clusters
        np.testing.assert_array_equal(
            transferred.cluster_assignments, result.cluster_assignments
        )


def test_representations_rejects_a_label_space_with_holes():
    candidates = np.arange(6 * 4, dtype=float).reshape(6, 4)
    order = np.array([0, 0, 1, 1, 3, 3])  # label 2 unused, 3 is the highest

    with pytest.raises(ValueError, match="every label from 0 to 3"):
        representations(
            candidates,
            order,
            default="mean",
            representation_method="mean",
            representation_dict=None,
            n_timesteps_per_period=4,
        )


# --- clustering alone, no extremes configured -----------------------------
#
# Twenty days over three distinct day shapes. No clustering method can fill
# eight clusters from three shapes, so some are left empty — with no
# ExtremeConfig anywhere in sight.
SHAPE_STARVED_CASE = {
    "n_clusters": 8,
    "cluster": ClusterConfig(method="kmaxoids", representation="mean"),
}


@pytest.fixture
def three_shapes():
    index = pd.date_range("2020-01-01", periods=24 * 20, freq="h")
    values = np.concatenate([[1.0, 5.0, 9.0][i % 3] * np.ones(24) for i in range(20)])
    return pd.DataFrame({"x": values, "y": values * 2}, index=index)


def test_clustering_alone_cannot_leave_a_hole(three_shapes):
    np.random.seed(0)  # kmaxoids draws from numpy.random
    with pytest.warns(UserWarning, match="non-empty clusters"):
        result = aggregate(three_shapes, **SHAPE_STARVED_CASE)

    used_labels = {int(label) for label in result.cluster_assignments}

    assert used_labels == set(range(result.n_clusters))
    assert result.n_clusters == result.clustering.n_clusters
    assert result.n_clusters < SHAPE_STARVED_CASE["n_clusters"]
    # Every period is still accounted for by exactly one cluster.
    assert sum(result.cluster_counts.values()) == pytest.approx(20)


@pytest.mark.parametrize("preserve_column_means", [True, False])
def test_shape_starved_clustering_still_transfers(three_shapes, preserve_column_means):
    np.random.seed(0)
    with pytest.warns(UserWarning, match="non-empty clusters"):
        result = aggregate(
            three_shapes,
            preserve_column_means=preserve_column_means,
            **SHAPE_STARVED_CASE,
        )

    transferred = result.clustering.apply(three_shapes)

    assert transferred.n_clusters == result.n_clusters
    np.testing.assert_array_equal(
        transferred.cluster_assignments, result.cluster_assignments
    )


def test_assign_clusters_closes_gaps_in_the_label_space():
    # Three distinct rows, eight clusters asked for: kmaxoids cannot fill them.
    candidates = np.repeat([[0.0, 0.0], [5.0, 5.0], [9.0, 9.0]], 4, axis=0)

    np.random.seed(0)
    order = assign_clusters(candidates, n_clusters=8, cluster_method="kmaxoids")

    labels = np.unique(order)
    np.testing.assert_array_equal(labels, np.arange(labels.size))
    assert labels.size < 8


def test_assign_clusters_leaves_a_dense_label_space_alone():
    candidates = np.repeat([[0.0, 0.0], [5.0, 5.0], [9.0, 9.0]], 4, axis=0)

    order = assign_clusters(candidates, n_clusters=3, cluster_method="hierarchical")

    np.testing.assert_array_equal(np.unique(order), np.arange(3))


# --- transfer path: a stored assignment is validated, not repaired ----------
#
# A clustering tsam produced always has a dense label space, so a gap means a
# hand-built or hand-edited ClusteringResult. apply() must reject it instead of
# silently returning fewer clusters than the stored clustering declares
# (issue #493).


def _merge_cluster(clustering, source, target):
    """Hand-edit a clustering: move every period of ``source`` into ``target``."""
    assignments = tuple(
        target if cluster == source else cluster
        for cluster in clustering.cluster_assignments
    )
    return replace(clustering, cluster_assignments=assignments)


@pytest.mark.parametrize(
    ("source", "target", "position"),
    [(0, 1, "start"), (3, 0, "middle"), (7, 0, "end")],
)
def test_apply_rejects_an_empty_cluster_with_stored_centers(
    raw, source, target, position
):
    clustering = aggregate(raw, n_clusters=8, period_duration=24).clustering
    assert clustering.cluster_centers is not None  # medoid stores its centers

    edited = _merge_cluster(clustering, source, target)

    # The trailing case is only visible through the stored centers; the error
    # must still name the empty cluster rather than blame cluster_centers.
    with pytest.raises(
        ValueError,
        match=rf"declares 8 clusters.*no period to cluster\(s\) \[{source}\]",
    ):
        edited.apply(raw)


@pytest.mark.parametrize(("source", "target"), [(0, 1), (3, 0)])
def test_apply_rejects_an_empty_cluster_without_stored_centers(raw, source, target):
    clustering = aggregate(
        raw,
        n_clusters=8,
        period_duration=24,
        cluster=ClusterConfig(method="hierarchical", representation="mean"),
    ).clustering
    assert clustering.cluster_centers is None  # recomputed on apply

    edited = _merge_cluster(clustering, source, target)

    with pytest.raises(ValueError, match=rf"no period to cluster\(s\) \[{source}\]"):
        edited.apply(raw)


def test_apply_rejects_too_few_stored_centers(raw):
    clustering = aggregate(raw, n_clusters=8, period_duration=24).clustering
    edited = replace(clustering, cluster_centers=clustering.cluster_centers[:-1])

    with pytest.raises(ValueError, match="cluster_centers holds 7 indices"):
        edited.apply(raw)


def test_apply_rejects_negative_cluster_ids(raw):
    clustering = aggregate(raw, n_clusters=8, period_duration=24).clustering
    edited = _merge_cluster(clustering, 0, -1)

    with pytest.raises(ValueError, match=r"negative cluster ids \[-1\]"):
        edited.apply(raw)


@pytest.mark.parametrize("method", ["append", "new_cluster"])
@pytest.mark.parametrize("representation", ["medoid", "mean"])
def test_clustering_with_extreme_clusters_still_transfers(raw, method, representation):
    # Extreme clusters add ids and, for a stored-center representation,
    # center indices; the validation must count both the same way.
    result = aggregate(
        raw,
        n_clusters=8,
        period_duration=24,
        cluster=ClusterConfig(method="hierarchical", representation=representation),
        extremes=ExtremeConfig(method=method, max_value=["Load"], min_value=["T"]),
    )

    transferred = result.clustering.apply(raw)

    assert transferred.n_clusters == result.n_clusters
    np.testing.assert_array_equal(
        transferred.cluster_assignments, result.cluster_assignments
    )


# --- extremes are held out of clustering -----------------------------------


@pytest.mark.parametrize("method", ["append", "new_cluster"])
@pytest.mark.parametrize(
    "representation",
    ["medoid", "maxoid", "mean", "distribution", "distribution_minmax"],
)
@pytest.mark.parametrize("n_clusters", [2, 8, 16])
def test_extremes_never_empty_a_regular_cluster(
    raw, method, representation, n_clusters
):
    extremes = ExtremeConfig(
        method=method, max_value=["Load", "GHI"], min_value=["T", "Wind"]
    )
    result = aggregate(
        raw,
        n_clusters=n_clusters,
        period_duration=24,
        cluster=ClusterConfig(method="hierarchical", representation=representation),
        extremes=extremes,
    )

    n_extremes = len(result.clustering.extreme_cluster_indices)
    assert n_extremes > 0
    assert result.n_clusters == n_clusters + n_extremes
    assert set(result.cluster_assignments) == set(range(result.n_clusters))


def test_append_does_not_count_an_extreme_in_its_former_cluster(raw):
    """A regular cluster is represented by exactly the periods it keeps (#552)."""
    result = aggregate(
        raw,
        n_clusters=4,
        period_duration=24,
        cluster=ClusterConfig(method="hierarchical", representation="mean"),
        extremes=ExtremeConfig(method="append", max_value=["Load"], min_value=["T"]),
        preserve_column_means=False,
    )

    periods = raw.to_numpy().reshape(-1, 24, raw.shape[1])
    assignments = np.asarray(result.cluster_assignments)
    extreme_ids = set(result.clustering.extreme_cluster_indices)
    representatives = result.cluster_representatives
    for cluster_id in range(result.n_clusters):
        if cluster_id in extreme_ids:
            continue
        expected = periods[assignments == cluster_id].mean(axis=0)
        np.testing.assert_allclose(
            representatives.loc[cluster_id, raw.columns].to_numpy(),
            expected,
            rtol=1e-6,
            atol=1e-6,
        )


def test_append_with_one_cluster_per_period(raw):
    """Asking for as many clusters as periods still works when extremes are held out."""
    days = raw.iloc[: 24 * 6]
    result = aggregate(
        days,
        n_clusters=6,
        period_duration=24,
        extremes=ExtremeConfig(method="append", max_value=["Load"]),
    )

    assert result.n_clusters == 6
    assert set(result.cluster_assignments) == set(range(6))


def test_preserve_n_clusters_rejects_more_clusters_than_remaining_periods(raw):
    days = raw.iloc[: 24 * 6]
    with pytest.raises(ValueError, match="non-extreme periods cannot form"):
        aggregate(
            days,
            n_clusters=7,
            period_duration=24,
            extremes=ExtremeConfig(
                method="append", max_value=["Load"], preserve_n_clusters=True
            ),
        )
