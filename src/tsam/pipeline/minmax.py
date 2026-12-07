"""Keeps every column's series minimum and maximum in the typical periods."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from tsam.commons import bounded_water_fill
from tsam.options import options

if TYPE_CHECKING:
    from collections.abc import Hashable, Sequence

# A value counts as "the extreme is already there" within this share of the
# column's range. Wide enough to absorb float rounding from unweighting and
# rescaling, far too narrow to mistake a neighbouring value for the extreme.
_PRESENT_TOLERANCE = 1e-9

# Costs are compared after rounding so that float noise cannot reorder two
# cells that are equally cheap; the stable sort then picks the lowest typical
# period and the earliest step.
_COST_DECIMALS = 10


def pin_series_minmax(
    values: np.ndarray,
    durations: np.ndarray,
    counts: np.ndarray,
    series_min: np.ndarray,
    series_max: np.ndarray,
    holds_min: np.ndarray,
    holds_max: np.ndarray,
) -> tuple[np.ndarray, list[tuple[int, str]]]:
    """Put each column's series minimum and maximum into one cell each.

    A cell is one step (a time step, or a segment) of one typical period. For
    every column and each of its two extremes that the typical periods do not
    reach yet, one cell takes the value, and the other steps of that typical
    period are shifted so that the period's duration-weighted sum, and with it
    the integral, stays what it was.

    The cell is chosen among the typical periods whose member periods really
    reach the value (``holds_min`` / ``holds_max``), so no typical period ends
    up with a value none of its members had. Among those, the cell with the
    smallest ``count * duration * |change|`` wins: the one that alters the
    aggregated series least. If its typical period cannot absorb the shift
    inside ``[series_min, series_max]``, the next cheapest cell is tried.

    A cell that already holds the column's opposite extreme, or that this
    function pinned before, is never chosen and never shifted. Columns are
    handled independently of each other.

    Args:
        values: Typical-period values, shape ``(n_clusters, n_steps,
            n_columns)``. Not modified.
        durations: Length of each step in time steps, shape ``(n_clusters,
            n_steps)``. All ones without segmentation.
        counts: Occurrences of each typical period, shape ``(n_clusters,)``.
        series_min: Minimum of each column over the whole series, shape
            ``(n_columns,)``.
        series_max: Maximum of each column over the whole series, shape
            ``(n_columns,)``.
        holds_min: Whether the members of a typical period reach the column's
            series minimum, shape ``(n_clusters, n_columns)``.
        holds_max: Same for the series maximum.

    Returns:
        The adjusted values and the list of ``(column index, "min" | "max")``
        pairs that could not be placed without changing an integral. The
        values of such a column are left as they were for that extreme.
    """
    out = np.array(values, dtype=float)
    n_steps = out.shape[1]
    unresolved: list[tuple[int, str]] = []

    for a in range(out.shape[2]):
        lower, upper = float(series_min[a]), float(series_max[a])
        span = upper - lower
        if not span > 0:
            continue
        tolerance = _PRESENT_TOLERANCE * span
        # A contiguous copy, written back below: sums over a strided view can
        # round differently, and the result must not depend on where a column
        # sits among the others.
        column = np.ascontiguousarray(out[:, :, a])
        pinned = np.zeros(column.shape, dtype=bool)

        for kind, target, opposite, allowed in (
            ("min", lower, upper, holds_min[:, a]),
            ("max", upper, lower, holds_max[:, a]),
        ):
            if np.abs(column - target).min() <= tolerance:
                continue

            cost = counts[:, None] * durations * np.abs(target - column)
            cost[~allowed] = np.inf
            cost[pinned] = np.inf
            cost[np.abs(column - opposite) <= tolerance] = np.inf

            for flat in np.argsort(
                np.round(cost, _COST_DECIMALS), axis=None, kind="stable"
            ):
                k, s = divmod(int(flat), n_steps)
                if not np.isfinite(cost[k, s]):
                    unresolved.append((a, kind))
                    break
                free = ~pinned[k]
                free[s] = False
                if not free.any():
                    continue
                fixed = pinned[k]
                remaining = float(
                    durations[k] @ column[k]
                    - durations[k, s] * target
                    - durations[k, fixed] @ column[k, fixed]
                )
                shifted, feasible, _ = bounded_water_fill(
                    column[k, free],
                    durations[k, free],
                    lower,
                    upper,
                    remaining,
                    rel_tolerance=options.minmax_tolerance,
                    max_passes=options.minmax_max_passes,
                )
                if feasible:
                    column[k, free] = shifted
                    column[k, s] = target
                    pinned[k, s] = True
                    break
            else:
                unresolved.append((a, kind))

        out[:, :, a] = column

    return out, unresolved


def preserve_column_minmax(
    normalized_typical_periods: pd.DataFrame,
    segmented_df: pd.DataFrame | None,
    predicted_segmented_df: pd.DataFrame | None,
    profiles_df: pd.DataFrame,
    cluster_order: np.ndarray,
    cluster_counts: dict[int, float],
    n_timesteps_per_period: int,
) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None]:
    """Make the final typical periods contain every column's series min and max.

    Optional stage, enabled by ``preserve_column_minmax``. It runs last in the
    refine phase, after rescaling and segmentation, so no later stage can move
    the values again.

    **Problem.** A representative rarely reaches the most extreme value of the
    series, and what it does reach is lost again when segmentation averages
    neighbouring time steps: a peak that sits on one time step disappears in
    the mean of its segment.

    **Solution.** For each column, the series minimum and maximum are each
    written into one cell of the final typical periods (a time step, or a
    segment when segmentation ran), and the rest of that typical period is
    shifted to keep its integral. See `pin_series_minmax` for how the cell is
    chosen. Everything happens in the unweighted, normalized space, so column
    weights do not influence the choice.

    Without segmentation the full-resolution typical periods are adjusted.
    With segmentation only the segmented frames are, and
    ``normalized_typical_periods`` is returned as it came in.

    Args:
        normalized_typical_periods: Typical periods at full resolution, indexed
            by ``(PeriodNum, TimeStep)``.
        segmented_df: Segmented typical periods, if segmentation ran.
        predicted_segmented_df: Segment values expanded to full period length,
            if segmentation ran.
        profiles_df: Normalized, unweighted period profiles, the source of the
            series extremes and of which cluster reaches them.
        cluster_order: Final cluster assignment per original period.
        cluster_counts: Occurrence count per cluster id.
        n_timesteps_per_period: Time steps per period.

    Returns:
        ``(normalized_typical_periods, segmented_df, predicted_segmented_df)``
        with the extremes in place.

    Warns:
        UserWarning: If an extreme cannot be placed without changing an
            integral, for example with a single segment per period. The integral
            takes priority and the column keeps its values.
    """
    columns = list(normalized_typical_periods.columns)
    n_clusters = len(cluster_counts)
    counts = np.array([float(cluster_counts[k]) for k in range(n_clusters)])

    series_min, series_max, holds_min, holds_max = _series_extremes(
        profiles_df, np.asarray(cluster_order), columns, n_clusters
    )

    if segmented_df is None or predicted_segmented_df is None:
        values = normalized_typical_periods.to_numpy(dtype=float).reshape(
            n_clusters, n_timesteps_per_period, len(columns)
        )
        durations = np.ones((n_clusters, n_timesteps_per_period))
        pinned, unresolved = pin_series_minmax(
            values, durations, counts, series_min, series_max, holds_min, holds_max
        )
        _warn_unresolved(unresolved, columns)
        adjusted = pd.DataFrame(
            pinned.reshape(-1, len(columns)),
            index=normalized_typical_periods.index,
            columns=normalized_typical_periods.columns,
        )
        return adjusted, segmented_df, predicted_segmented_df

    # Every typical period has the same number of segments, in temporal order.
    n_segments = len(segmented_df) // n_clusters
    durations = (
        segmented_df.index.get_level_values("Segment Duration")
        .to_numpy(dtype=float)
        .reshape(n_clusters, n_segments)
    )
    values = segmented_df.to_numpy(dtype=float).reshape(
        n_clusters, n_segments, len(columns)
    )
    pinned, unresolved = pin_series_minmax(
        values, durations, counts, series_min, series_max, holds_min, holds_max
    )
    _warn_unresolved(unresolved, columns)

    repeats = durations.astype(int)
    expanded = np.concatenate(
        [np.repeat(pinned[k], repeats[k], axis=0) for k in range(n_clusters)]
    )
    return (
        normalized_typical_periods,
        pd.DataFrame(
            pinned.reshape(-1, len(columns)),
            index=segmented_df.index,
            columns=segmented_df.columns,
        ),
        pd.DataFrame(
            expanded,
            index=predicted_segmented_df.index,
            columns=predicted_segmented_df.columns,
        ),
    )


def _series_extremes(
    profiles_df: pd.DataFrame,
    cluster_order: np.ndarray,
    columns: Sequence[Hashable],
    n_clusters: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Series min/max per column and which cluster's members reach them.

    The profiles hold one contiguous block of time steps per column; the blocks
    are looked up by name because the typical periods may list the columns in
    a different order.
    """
    block_order = list(profiles_df.columns.get_level_values(0).unique())
    blocks = profiles_df.to_numpy(dtype=float).reshape(
        len(profiles_df), len(block_order), -1
    )
    position = [block_order.index(column) for column in columns]
    period_min = blocks.min(axis=2)[:, position]
    period_max = blocks.max(axis=2)[:, position]
    series_min = period_min.min(axis=0)
    series_max = period_max.max(axis=0)

    holds_min = np.zeros((n_clusters, len(columns)), dtype=bool)
    holds_max = np.zeros((n_clusters, len(columns)), dtype=bool)
    for k in range(n_clusters):
        members = cluster_order == k
        if members.any():
            holds_min[k] = period_min[members].min(axis=0) == series_min
            holds_max[k] = period_max[members].max(axis=0) == series_max
    return series_min, series_max, holds_min, holds_max


def _warn_unresolved(
    unresolved: list[tuple[int, str]], columns: Sequence[Hashable]
) -> None:
    """Report the extremes that could not be placed."""
    if not unresolved:
        return
    listed = ", ".join(f"{kind} of {columns[a]!r}" for a, kind in unresolved)
    warnings.warn(
        "preserve_column_minmax could not place the following series extremes "
        f"without changing the integral of a typical period: {listed}. These "
        "columns keep their values. A typical period needs at least one other "
        "step with room to take up the difference, so this usually means too "
        "few segments per period.",
        stacklevel=2,
    )
