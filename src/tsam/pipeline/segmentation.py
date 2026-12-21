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


def _duration_weighted_quantiles_batch(
    sorted_csum: np.ndarray,
    seg_durations: np.ndarray,
    durs_f: np.ndarray,
    ro_batch: np.ndarray,
    n_cands: int,
    target_sum: float,
    lo_bound: float,
    hi_bound: float,
) -> np.ndarray:
    """Vectorized ``_duration_weighted_quantiles`` over a ``(B, S)`` batch of segment rank orders."""
    n_batch, n_segments = ro_batch.shape
    widths = n_cands * seg_durations[ro_batch]
    ends = np.cumsum(widths, axis=1)
    starts = ends - widths
    means_by_rank = (sorted_csum[ends] - sorted_csum[starts]) / widths

    seg_vals = np.empty((n_batch, n_segments), dtype=float)
    seg_vals[np.arange(n_batch)[:, None], ro_batch] = means_by_rank

    raw_sums = seg_vals @ durs_f
    raw_tol = 1e-12 * max(1.0, abs(target_sum))
    need_wf = np.abs(raw_sums - target_sum) > raw_tol
    if not np.any(need_wf):
        return seg_vals

    wf_idx = np.flatnonzero(need_wf)
    sub = seg_vals[wf_idx]
    r_sub = raw_sums[wf_idx]
    if target_sum > 0.0:
        pos_r = r_sub > 0.0
        if np.any(pos_r):
            sub[pos_r] *= (target_sum / r_sub[pos_r])[:, None]

    wf_tol = max(abs(target_sum), 1.0) * options.rescale_tolerance
    np.clip(sub, lo_bound, hi_bound, out=sub)
    active_rows = np.arange(len(wf_idx))
    for _ in range(options.rescale_max_iterations):
        res = target_sum - (sub[active_rows] @ durs_f)
        still = np.abs(res) > wf_tol
        if not np.any(still):
            break
        active_rows = active_rows[still]
        res = res[still]
        cur = sub[active_rows]
        room = np.where(res[:, None] > 0.0, hi_bound - cur, cur - lo_bound)
        cap = room @ durs_f
        ok = cap > wf_tol
        if not np.any(ok):
            break
        active_rows = active_rows[ok]
        res = res[ok]
        room = room[ok]
        cap = cap[ok]
        step = np.minimum(np.abs(res), cap)
        updated = sub[active_rows] + (np.sign(res) * step / cap)[:, None] * room
        sub[active_rows] = np.clip(updated, lo_bound, hi_bound)

    seg_vals[wf_idx] = sub
    return seg_vals


def _duration_weighted_quantiles(
    sorted_flat: np.ndarray,
    seg_durations: np.ndarray,
    seg_rank_order: np.ndarray,
    n_cands: int,
    target_sum: float,
    lo_bound: float,
    hi_bound: float,
    sorted_csum: np.ndarray | None = None,
) -> np.ndarray:
    """Slice ``sorted_flat`` into duration-weighted segment quantile means matching ``target_sum``."""
    if sorted_csum is None:
        sorted_csum = np.empty(len(sorted_flat) + 1, dtype=float)
        sorted_csum[0] = 0.0
        np.cumsum(sorted_flat, out=sorted_csum[1:])
    durs_f = seg_durations.astype(float)
    return _duration_weighted_quantiles_batch(
        sorted_csum,
        seg_durations,
        durs_f,
        seg_rank_order[None, :],
        n_cands,
        target_sum,
        lo_bound,
        hi_bound,
    )[0]


def _build_seg_swap_candidates(
    ro: np.ndarray,
    cur_seg_a: np.ndarray,
    sorted_csum_a: np.ndarray,
    durs: np.ndarray,
    durs_f: np.ndarray,
    tri_si: np.ndarray,
    tri_sj: np.ndarray,
    pair_row_idx: np.ndarray,
    n_cands: int,
    target_sum: float,
    lo_bound: float,
    hi_bound: float,
    centre_a: float,
    scale_a: float,
    z_mean_seg_sum_a: np.ndarray,
    z_mean_sq_mean_a: float,
    inv_nt: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build candidate rank orders, segment values, standardized z, and time penalties for all segment swaps."""
    n_pairs = len(tri_si)
    n_segments = len(durs)
    ro_cands = np.broadcast_to(ro, (n_pairs, n_segments)).copy()
    s_i = ro[tri_si]
    s_j = ro[tri_sj]
    ro_cands[pair_row_idx, tri_si] = s_j
    ro_cands[pair_row_idx, tri_sj] = s_i

    sv_cands = np.empty((n_pairs, n_segments), dtype=float)
    eq_dur = durs[s_i] == durs[s_j]
    if np.any(eq_dur):
        eq_idx = np.flatnonzero(eq_dur)
        sv_eq = np.broadcast_to(cur_seg_a, (len(eq_idx), n_segments)).copy()
        si_eq = s_i[eq_idx]
        sj_eq = s_j[eq_idx]
        r_eq = np.arange(len(eq_idx))
        sv_eq[r_eq, si_eq], sv_eq[r_eq, sj_eq] = (
            sv_eq[r_eq, sj_eq].copy(),
            sv_eq[r_eq, si_eq].copy(),
        )
        sv_cands[eq_idx] = sv_eq

    neq_idx = np.flatnonzero(~eq_dur)
    if len(neq_idx):
        sv_cands[neq_idx] = _duration_weighted_quantiles_batch(
            sorted_csum_a,
            durs,
            durs_f,
            ro_cands[neq_idx],
            n_cands,
            target_sum,
            lo_bound,
            hi_bound,
        )

    z_seg = (sv_cands - centre_a) / scale_a
    t_pen = _SEG_BALANCED_TIME_WEIGHT * (
        ((z_seg**2) @ durs_f - 2.0 * (z_seg @ z_mean_seg_sum_a)) * inv_nt
        + z_mean_sq_mean_a
    )
    return ro_cands, sv_cands, z_seg, t_pen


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
        sorted_csums = np.zeros((n_attrs, sorted_flats.shape[1] + 1), dtype=float)
        np.cumsum(sorted_flats, axis=1, out=sorted_csums[:, 1:])
        durs_f = durs.astype(float)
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
                        sorted_csums[a],
                    )
            continue

        # Fitting strategies ("best_member", "correlation", "balanced")
        pooled = cdata.reshape(n_attrs, -1)
        varying = np.ptp(pooled, axis=1) > 0
        centre = pooled.mean(axis=1)
        scale = pooled.std(axis=1)
        for a, col in enumerate(columns):
            if (
                col in course_cols
                and not varying[a]
                and np.ptp(seg_vals_all[k, :, a]) > 0
            ):
                c_exp = seg_vals_all[k, :, a][seg_labels]
                c_std = float(c_exp.std())
                if c_std > 0:
                    varying[a] = True
                    centre[a] = float(c_exp.mean())
                    scale[a] = c_std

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
                        sorted_csums[a],
                    )
            continue

        mean_deg = float(pair_w.sum()) / n_active
        w_norm = pair_w / mean_deg if mean_deg > 0 else pair_w

        scale[~varying | (scale == 0)] = 1.0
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
                cand_seg[a] = _duration_weighted_quantiles_batch(
                    sorted_csums[a],
                    durs,
                    durs_f,
                    seg_orders[a],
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
                    sorted_csums[a],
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
            if movable:
                seg_starts = np.zeros(n_segments, dtype=int)
                if n_segments > 1:
                    np.cumsum(durs[:-1], out=seg_starts[1:])
                inv_nt = 1.0 / n_timesteps_per_period
                tri_si, tri_sj = np.triu_indices(n_segments, k=1)
                n_pairs = len(tri_si)
                pair_row_idx = np.arange(n_pairs)

                z_mean_seg_sum = np.add.reduceat(z_mean_exp, seg_starts, axis=1)
                z_mean_sq_mean = (z_mean_exp**2).mean(axis=1)

                w_rows_seg: dict[int, np.ndarray] = {}
                for a in movable:
                    wr = 2.0 * w_norm[a].copy()
                    wr[a] = 0.0
                    w_rows_seg[a] = wr

                ro_cands_by_a: dict[int, np.ndarray] = {}
                sv_cands_by_a: dict[int, np.ndarray] = {}
                z_seg_cands_by_a: dict[int, np.ndarray] = {}
                time_pen_by_a: dict[int, np.ndarray] = {}

                for a in movable:
                    (
                        ro_cands_by_a[a],
                        sv_cands_by_a[a],
                        z_seg_cands_by_a[a],
                        time_pen_by_a[a],
                    ) = _build_seg_swap_candidates(
                        cur_rank[a],
                        cur_seg[a],
                        sorted_csums[a],
                        durs,
                        durs_f,
                        tri_si,
                        tri_sj,
                        pair_row_idx,
                        n_cands,
                        float(target_sums[a]),
                        float(lo_bounds[a]),
                        float(hi_bounds[a]),
                        float(centre[a]),
                        float(scale[a]),
                        z_mean_seg_sum[a],
                        float(z_mean_sq_mean[a]),
                        inv_nt,
                    )

                cur_z_seg_sum = np.add.reduceat(cur_z, seg_starts, axis=1)
                cur_corr = (cur_z @ cur_z.T) * inv_nt

                for _ in range(10 * len(movable) * n_segments):
                    best_g = _SEG_MIN_IMPROVEMENT
                    best_choice: tuple[int, int] | None = None
                    for a in movable:
                        w_row = w_rows_seg[a]
                        row_old = float(
                            (w_row * (cur_corr[a] - target_corr[a]) ** 2).sum()
                        ) + _SEG_BALANCED_TIME_WEIGHT * float(
                            ((cur_z[a] - z_mean_exp[a]) ** 2).mean()
                        )
                        r_new_mat = (z_seg_cands_by_a[a] @ cur_z_seg_sum.T) * inv_nt
                        corr_err = ((r_new_mat - target_corr[a][None, :]) ** 2) @ w_row
                        rows_new = corr_err + time_pen_by_a[a]
                        gains = np.round(row_old - rows_new, 10)
                        p_best = int(np.argmax(gains))
                        g_val = float(gains[p_best])
                        if g_val > best_g:
                            best_g = g_val
                            best_choice = (a, p_best)
                    if best_choice is None:
                        break
                    a_sw, p_sw = best_choice
                    cur_rank[a_sw] = ro_cands_by_a[a_sw][p_sw]
                    cur_seg[a_sw] = sv_cands_by_a[a_sw][p_sw]
                    z_seg_new = z_seg_cands_by_a[a_sw][p_sw]
                    cur_z[a_sw] = z_seg_new[seg_labels]
                    cur_z_seg_sum[a_sw] = z_seg_new * durs_f
                    new_corr_row = (cur_z_seg_sum @ z_seg_new) * inv_nt
                    # For course_cols cur_z may vary inside segments, use exact cur_z @ cur_z[a_sw]
                    if course_cols:
                        new_corr_row = (cur_z @ cur_z[a_sw]) * inv_nt
                    cur_corr[a_sw, :] = new_corr_row
                    cur_corr[:, a_sw] = new_corr_row
                    (
                        ro_cands_by_a[a_sw],
                        sv_cands_by_a[a_sw],
                        z_seg_cands_by_a[a_sw],
                        time_pen_by_a[a_sw],
                    ) = _build_seg_swap_candidates(
                        cur_rank[a_sw],
                        cur_seg[a_sw],
                        sorted_csums[a_sw],
                        durs,
                        durs_f,
                        tri_si,
                        tri_sj,
                        pair_row_idx,
                        n_cands,
                        float(target_sums[a_sw]),
                        float(lo_bounds[a_sw]),
                        float(hi_bounds[a_sw]),
                        float(centre[a_sw]),
                        float(scale[a_sw]),
                        z_mean_seg_sum[a_sw],
                        float(z_mean_sq_mean[a_sw]),
                        inv_nt,
                    )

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
