"""Thin wrapper around tsam.algorithms.segmentation plus segment-aware distribution refinement."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from tsam.algorithms.concurrency import (
    _first_principal_component,
    _order_from_template,
)
from tsam.algorithms.segmentation import segmentation
from tsam.algorithms.selection import deterministic_argmax, deterministic_argmin
from tsam.commons import bounded_water_fill
from tsam.config import Distribution, resolve_concurrency_pair_weights
from tsam.options import options

if TYPE_CHECKING:
    from tsam.config import SegmentConfig
    from tsam.pipeline.types import PredefParams

_SEG_MIN_IMPROVEMENT = 1e-9
_SEG_BALANCED_TIME_WEIGHT = 0.08


def segment_typical_periods(
    normalized_typical_periods: pd.DataFrame,
    n_timesteps_per_period: int,
    segments: SegmentConfig,
    representation_dict: dict | None,
    predef: PredefParams | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    """Merge adjacent timesteps within each typical period into fewer segments.

    Optional stage, configured by `SegmentConfig`.

    **Problem.** After clustering, each typical period still has the full
    temporal resolution (e.g. 24 hourly timesteps). Some optimization models
    need fewer timesteps.

    **Solution.** Within each typical period, adjacent timesteps with similar
    values are merged into segments of variable duration. With ``n_segments=8``
    each 24-hour period collapses to 8 segments. The same constrained
    agglomerative clustering machinery as the main clustering step is used;
    ``SegmentConfig.representation`` controls how segment values are computed
    (typically ``"mean"``).

    **Weights.** The ``normalized_typical_periods`` arriving here are
    unweighted; the orchestrator multiplies column weights into a copy before
    calling this function so high-weight columns influence segment boundaries,
    then strips the weights from the outputs before denormalization. Two
    DataFrames come back: a segmented one (for denormalization) and a predicted
    one (for reconstruction).

    Args:
        normalized_typical_periods: The formatted typical periods to segment
            (weighted by the caller).
        n_timesteps_per_period: Timesteps per period before segmentation.
        segments: Segmentation configuration: ``n_segments`` and
            ``representation``.
        representation_dict: Per-column representation overrides.
        predef: Predefined segment structure, supplied on the transfer path.

    Returns:
        ``(segmented_df, predicted_segmented_df, segment_center_indices)``.

    Note:
        `reconstruct` expands the segmented periods back to a full series, and
        `denormalize` converts the segmented periods to original units.
    """
    return segmentation(  # type: ignore[no-any-return]
        normalized_typical_periods,
        segments.n_segments,
        n_timesteps_per_period,
        representation_method=segments.representation,
        representation_dict=representation_dict,
        predef_segment_order=predef.segment_order if predef is not None else None,
        predef_segment_durations=predef.segment_durations
        if predef is not None
        else None,
        predef_segment_centers=predef.segment_centers if predef is not None else None,
    )


def _duration_weighted_quantiles(
    sorted_flat: np.ndarray,
    seg_durations: np.ndarray,
    seg_rank_order: np.ndarray,
    n_cands: int,
    target_sum: float,
    lo_bound: float,
    hi_bound: float,
) -> np.ndarray:
    """Slice ``sorted_flat`` into duration-weighted segment quantile means matching ``target_sum``."""
    n_segments = len(seg_durations)
    seg_vals = np.empty(n_segments, dtype=float)
    pos = 0
    for seg_idx in seg_rank_order:
        width = int(n_cands * seg_durations[seg_idx])
        seg_vals[seg_idx] = float(sorted_flat[pos : pos + width].mean())
        pos += width

    raw_sum = float(seg_durations @ seg_vals)
    if abs(raw_sum - target_sum) <= 1e-12 * max(1.0, abs(target_sum)):
        return seg_vals

    durs_f = seg_durations.astype(float)
    if raw_sum > 0.0 and target_sum > 0.0:
        seg_vals *= target_sum / raw_sum
    adjusted, _, _ = bounded_water_fill(
        seg_vals,
        durs_f,
        lo_bound,
        hi_bound,
        target_sum,
        rel_tolerance=options.rescale_tolerance,
        max_passes=options.rescale_max_iterations,
    )
    return adjusted


def refine_segmented_distribution(
    segmented_df: pd.DataFrame,
    normalized_typical_periods: pd.DataFrame,
    profiles_df: pd.DataFrame,
    cluster_order: np.ndarray,
    extreme_cluster_idx: list[int],
    n_timesteps_per_period: int,
    distribution: Distribution,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rebuild segmented typical periods from duration-weighted cluster quantiles.

    Optional stage, enabled by ``Distribution(segment_aware=True)`` when
    segmentation is active. Averaging adjacent hours of a pre-ordered typical
    period inside each segment damps value distributions and erodes cross-column
    concurrency. Given the segment boundaries already determined by
    `segment_typical_periods`, this stage slices each non-extreme cluster's
    sorted member values directly into duration-weighted quantile blocks matching
    the segment durations, orders those segment values under the configured
    ``Distribution.concurrency`` strategy and ``concurrency_weights``, and keeps
    each typical period's rescaled integral unchanged.

    Columns listed in ``mean_columns``, ``medoid_columns`` or ``fitted_columns``
    keep their segmented course values and act as fixed profiles during the
    segment-level concurrency fit. Extreme clusters in ``extreme_cluster_idx``
    are left untouched.

    Args:
        segmented_df: Unweighted segmented typical periods from
            `segment_typical_periods`.
        normalized_typical_periods: Unweighted full-resolution typical periods
            after rescaling, supplying each period's target integral.
        profiles_df: Normalized, unweighted period profiles of the input series.
        cluster_order: Final cluster assignment per original period.
        extreme_cluster_idx: Cluster ids holding injected extreme periods.
        n_timesteps_per_period: Timesteps per period before segmentation.
        distribution: Cluster `Distribution` configuration with
            ``segment_aware=True``.

    Returns:
        Updated ``(segmented_df, predicted_segmented_df)`` DataFrames.
    """
    columns = list(normalized_typical_periods.columns)
    n_attrs = len(columns)
    period_indices = normalized_typical_periods.index.get_level_values(0).unique()
    n_clusters = len(period_indices)
    n_segments = len(segmented_df) // n_clusters
    if n_segments < 2 or n_segments >= n_timesteps_per_period:
        repeats = (
            segmented_df.index.get_level_values("Segment Duration")
            .to_numpy(dtype=int)
            .reshape(n_clusters, n_segments)
        )
        raw_vals = segmented_df.to_numpy(dtype=float).reshape(
            n_clusters, n_segments, n_attrs
        )
        exp = np.concatenate(
            [np.repeat(raw_vals[k], repeats[k], axis=0) for k in range(n_clusters)]
        )
        return segmented_df, pd.DataFrame(
            exp,
            index=normalized_typical_periods.index,
            columns=normalized_typical_periods.columns,
        )

    course_cols = (
        set(distribution.mean_columns)
        | set(distribution.medoid_columns)
        | set(distribution.fitted_columns)
    )
    method = distribution.concurrency
    if method is None:
        method = (
            "reference"
            if distribution.reference_attribute is not None
            else "independent"
        )
    ref_idx = (
        columns.index(distribution.reference_attribute)
        if distribution.reference_attribute is not None
        else None
    )

    pair_w_base = resolve_concurrency_pair_weights(
        distribution.concurrency_weights, columns
    )
    if pair_w_base is None:
        pair_w_base = np.ones((n_attrs, n_attrs), dtype=float)
        np.fill_diagonal(pair_w_base, 0.0)

    block_order = list(profiles_df.columns.get_level_values(0).unique())
    pos = [block_order.index(col) for col in columns]
    all_blocks = profiles_df.to_numpy(dtype=float).reshape(
        len(profiles_df), len(block_order), n_timesteps_per_period
    )[:, pos, :]

    durations_all = (
        segmented_df.index.get_level_values("Segment Duration")
        .to_numpy(dtype=int)
        .reshape(n_clusters, n_segments)
    )
    seg_vals_all = (
        segmented_df.to_numpy(dtype=float)
        .reshape(n_clusters, n_segments, n_attrs)
        .copy()
    )
    extreme_set = set(extreme_cluster_idx)

    for k in range(n_clusters):
        if k in extreme_set:
            continue
        member_mask = cluster_order == k
        n_cands = int(member_mask.sum())
        if n_cands == 0:
            continue

        cdata = all_blocks[member_mask].transpose(1, 0, 2)
        durs = durations_all[k]
        seg_labels = np.repeat(np.arange(n_segments), durs)

        period_tp = normalized_typical_periods.loc[period_indices[k]].to_numpy(
            dtype=float
        )
        target_sums = period_tp.sum(axis=0)

        means = np.round(cdata.mean(axis=1), 10)
        member_seg = np.empty((n_attrs, n_cands, n_segments))
        mean_seg = np.empty((n_attrs, n_segments))
        for s in range(n_segments):
            m_s = seg_labels == s
            member_seg[:, :, s] = cdata[:, :, m_s].mean(axis=2)
            mean_seg[:, s] = means[:, m_s].mean(axis=1)

        sorted_flats = np.sort(cdata.reshape(n_attrs, -1), axis=1, kind="stable")
        lo_bounds = np.minimum(
            0.0, np.minimum(period_tp.min(axis=0), sorted_flats[:, 0])
        )
        hi_bounds = np.maximum(
            1.0, np.maximum(period_tp.max(axis=0), sorted_flats[:, -1])
        )
        indep_order = mean_seg.argsort(axis=1, kind="stable")

        # Non-fitting strategies determine segment rank orders directly.
        if method not in ("best_member", "correlation", "balanced") or n_attrs < 2:
            if method == "reference" and ref_idx is not None:
                shared = mean_seg[ref_idx].argsort(kind="stable")
                chosen_orders = np.broadcast_to(shared, (n_attrs, n_segments))
            elif method == "medoid":
                flat_mem = cdata.transpose(1, 0, 2).reshape(n_cands, -1)
                dists = np.linalg.norm(
                    flat_mem[:, None, :] - flat_mem[None, :, :], axis=2
                )
                med = deterministic_argmin(dists.sum(axis=0))
                chosen_orders = _order_from_template(member_seg[:, med, :], mean_seg)
            elif method == "consensus":
                std_s = mean_seg.std(axis=1, keepdims=True)
                std_s[std_s == 0] = 1.0
                z_s = (mean_seg - mean_seg.mean(axis=1, keepdims=True)) / std_s
                scores = z_s.T @ _first_principal_component(z_s.T)
                shared = np.round(scores, 10).argsort(kind="stable")
                chosen_orders = np.broadcast_to(shared, (n_attrs, n_segments))
            elif method == "assignment":
                equal_q = np.array(
                    [
                        np.array_split(sorted_flats[a], n_segments)[s].mean()
                        for a in range(n_attrs)
                        for s in range(n_segments)
                    ]
                ).reshape(n_attrs, n_segments)
                cost_mat = ((equal_q[:, :, None] - mean_seg[:, None, :]) ** 2).sum(
                    axis=0
                )
                r_idx, t_idx = linear_sum_assignment(cost_mat)
                shared = np.empty(n_segments, dtype=int)
                shared[r_idx] = t_idx
                chosen_orders = np.broadcast_to(shared, (n_attrs, n_segments))
            else:
                chosen_orders = indep_order

            for a, col in enumerate(columns):
                if col not in course_cols:
                    seg_vals_all[k, :, a] = _duration_weighted_quantiles(
                        sorted_flats[a],
                        durs,
                        chosen_orders[a],
                        n_cands,
                        float(target_sums[a]),
                        float(lo_bounds[a]),
                        float(hi_bounds[a]),
                    )
            continue

        # Fitting strategies ("best_member", "correlation", "balanced")
        pooled = cdata.reshape(n_attrs, -1)
        varying = np.ptp(pooled, axis=1) > 0
        for a, col in enumerate(columns):
            if col in course_cols and np.ptp(seg_vals_all[k, :, a]) > 0:
                varying[a] = True

        pair_w = pair_w_base.copy()
        pair_w[~varying, :] = 0.0
        pair_w[:, ~varying] = 0.0
        active = pair_w.sum(axis=1) > 0
        n_active = int(active.sum())
        if n_active < 2:
            for a, col in enumerate(columns):
                if col not in course_cols:
                    seg_vals_all[k, :, a] = _duration_weighted_quantiles(
                        sorted_flats[a],
                        durs,
                        indep_order[a],
                        n_cands,
                        float(target_sums[a]),
                        float(lo_bounds[a]),
                        float(hi_bounds[a]),
                    )
            continue

        mean_deg = float(pair_w.sum()) / n_active
        w_norm = pair_w / mean_deg if mean_deg > 0 else pair_w

        centre = pooled.mean(axis=1)
        scale = pooled.std(axis=1)
        scale[~varying] = 1.0
        standardised = (pooled - centre[:, None]) / scale[:, None]
        target_corr = standardised @ standardised.T / pooled.shape[1]
        raw_mean_seg = np.array(
            [cdata[:, :, seg_labels == s].mean(axis=(1, 2)) for s in range(n_segments)]
        ).T
        z_mean_exp = (raw_mean_seg[:, seg_labels] - centre[:, None]) / scale[:, None]

        seg_orders = _order_from_template(
            member_seg, np.broadcast_to(mean_seg[:, None, :], member_seg.shape)
        )
        cand_seg = np.empty((n_attrs, n_cands, n_segments))
        for a, col in enumerate(columns):
            if col in course_cols:
                cand_seg[a] = seg_vals_all[k, :, a][None, :]
            else:
                for m in range(n_cands):
                    cand_seg[a, m] = _duration_weighted_quantiles(
                        sorted_flats[a],
                        durs,
                        seg_orders[a, m],
                        n_cands,
                        float(target_sums[a]),
                        float(lo_bounds[a]),
                        float(hi_bounds[a]),
                    )

        cand_exp = cand_seg[:, :, seg_labels]
        z = (cand_exp - centre[:, None, None]) / scale[:, None, None]

        # Best single member initialisation
        m_errs = np.empty(n_cands, dtype=float)
        time_w = _SEG_BALANCED_TIME_WEIGHT if method == "balanced" else 0.0
        for m in range(n_cands):
            zm = z[:, m, :]
            rm = zm @ zm.T / n_timesteps_per_period
            m_errs[m] = float((w_norm * (rm - target_corr) ** 2).sum())
            if time_w > 0:
                m_errs[m] += time_w * float(
                    ((zm[active] - z_mean_exp[active]) ** 2).mean()
                )
        best_m = deterministic_argmin(m_errs)

        attrs = np.arange(n_attrs)
        choice = np.full(n_attrs, best_m)
        cur_seg = cand_seg[attrs, choice, :].copy()
        cur_rank = seg_orders[attrs, choice, :].copy()
        for a, col in enumerate(columns):
            if col not in course_cols and not active[a]:
                cur_seg[a] = _duration_weighted_quantiles(
                    sorted_flats[a],
                    durs,
                    indep_order[a],
                    n_cands,
                    float(target_sums[a]),
                    float(lo_bounds[a]),
                    float(hi_bounds[a]),
                )
                cur_rank[a] = indep_order[a]

        if method == "best_member" or n_cands == 1:
            seg_vals_all[k] = cur_seg.T
            continue

        # Coordinate-best member selection ("correlation" & "balanced")
        cur_z = (cur_seg[:, seg_labels] - centre[:, None]) / scale[:, None]
        cost = np.zeros((n_attrs, n_cands))
        for a in range(n_attrs):
            if not active[a] or columns[a] in course_cols:
                continue
            dev = (
                w_norm[a][None, :]
                * (z[a] @ cur_z.T / n_timesteps_per_period - target_corr[a]) ** 2
            )
            dev[:, a] = 0.0
            cost[a] = dev.sum(axis=1)

        for _ in range(50 * n_attrs):
            gain = cost[attrs, choice][:, None] - cost
            gain[~active] = -np.inf
            for a, col in enumerate(columns):
                if col in course_cols:
                    gain[a] = -np.inf
            attr, member = divmod(deterministic_argmax(gain), n_cands)
            if gain[attr, member] <= _SEG_MIN_IMPROVEMENT:
                break
            replaced = cur_z[attr].copy()
            cur_z[attr] = z[attr, member]
            cur_seg[attr] = cand_seg[attr, member]
            cur_rank[attr] = seg_orders[attr, member]
            shift = w_norm[:, attr, None] * (
                (z @ cur_z[attr] / n_timesteps_per_period - target_corr[:, attr, None])
                ** 2
                - (z @ replaced / n_timesteps_per_period - target_corr[:, attr, None])
                ** 2
            )
            shift[attr] = 0.0
            shift[~active] = 0.0
            cost += shift
            choice[attr] = member

        # Pairwise segment rank swap refinement for "balanced"
        if method == "balanced":
            movable = [
                a
                for a, col in enumerate(columns)
                if col not in course_cols and active[a] and np.ptp(sorted_flats[a]) > 0
            ]
            for _ in range(10 * max(len(movable), 1) * n_segments):
                best_g = _SEG_MIN_IMPROVEMENT
                best_swap: tuple[int, np.ndarray, np.ndarray, np.ndarray] | None = None
                cur_corr = cur_z @ cur_z.T / n_timesteps_per_period
                for a in movable:
                    w_row = 2.0 * w_norm[a].copy()
                    w_row[a] = 0.0
                    row_old = float(
                        (w_row * (cur_corr[a] - target_corr[a]) ** 2).sum()
                    ) + _SEG_BALANCED_TIME_WEIGHT * float(
                        ((cur_z[a] - z_mean_exp[a]) ** 2).mean()
                    )
                    ro = cur_rank[a]
                    for i in range(n_segments):
                        for j in range(i + 1, n_segments):
                            ro_try = ro.copy()
                            ro_try[i], ro_try[j] = ro_try[j], ro_try[i]
                            sv_try = _duration_weighted_quantiles(
                                sorted_flats[a],
                                durs,
                                ro_try,
                                n_cands,
                                float(target_sums[a]),
                                float(lo_bounds[a]),
                                float(hi_bounds[a]),
                            )
                            z_try = (sv_try[seg_labels] - centre[a]) / scale[a]
                            r_new = z_try @ cur_z.T / n_timesteps_per_period
                            row_new = float(
                                (w_row * (r_new - target_corr[a]) ** 2).sum()
                            ) + _SEG_BALANCED_TIME_WEIGHT * float(
                                ((z_try - z_mean_exp[a]) ** 2).mean()
                            )
                            g_val = float(np.round(row_old - row_new, 10))
                            if g_val > best_g:
                                best_g = g_val
                                best_swap = (a, ro_try, sv_try, z_try)
                if best_swap is None:
                    break
                a_sw, ro_new, sv_new, z_new = best_swap
                cur_rank[a_sw] = ro_new
                cur_seg[a_sw] = sv_new
                cur_z[a_sw] = z_new

        seg_vals_all[k] = cur_seg.T

    expanded = np.concatenate(
        [
            np.repeat(seg_vals_all[k], durations_all[k], axis=0)
            for k in range(n_clusters)
        ]
    )
    new_segmented_df = pd.DataFrame(
        seg_vals_all.reshape(-1, n_attrs),
        index=segmented_df.index,
        columns=segmented_df.columns,
    )
    new_predicted_df = pd.DataFrame(
        expanded,
        index=normalized_typical_periods.index,
        columns=normalized_typical_periods.columns,
    )
    return new_segmented_df, new_predicted_df
