"""Joint-distribution and chronology metrics for aggregated time series.

The per-column accuracy of an aggregation (``result.accuracy``) says nothing
about how columns behave *together*. ``combination_accuracy`` scores weighted
sums of columns — a net load, a combined peak, any pairwise sum or difference —
as if each were a column of its own. ``chronology_statistics`` reports how fast
each column changes inside a period and how strongly neighbouring time steps
resemble each other, which a synthetic ordering of values can distort.
"""

from __future__ import annotations

from itertools import combinations as _pairs
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from collections.abc import Hashable, Mapping

# Combinations are evaluated in blocks of this many, so that the default set
# (all pairwise sums and differences, quadratic in the number of columns) never
# materialises a (timesteps x combinations) array for hundreds of columns.
_COMBINATION_CHUNK = 256

_COMBINATION_COLUMNS = ["rmse", "rmse_duration", "peak_error", "trough_error"]


def _finite_values(
    frame: pd.DataFrame, columns: list[Hashable], name: str
) -> np.ndarray:
    """Return ``frame[columns]`` as a float array, rejecting gaps and infinities."""
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{name} is missing columns: {missing}.")
    values = frame[columns].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains non-finite values.")
    return values


def _pairwise_combinations(
    original: pd.DataFrame,
) -> dict[str, dict[Hashable, float]]:
    """All pairwise sums and differences of the range-normalised columns."""
    spans = original.max() - original.min()
    columns = [column for column in original.columns if spans[column] > 0]
    result: dict[str, dict[Hashable, float]] = {}
    for first, second in _pairs(columns, 2):
        result[f"{first} + {second}"] = {
            first: 1.0 / spans[first],
            second: 1.0 / spans[second],
        }
        result[f"{first} - {second}"] = {
            first: 1.0 / spans[first],
            second: -1.0 / spans[second],
        }
    return result


def combination_accuracy(
    original: pd.DataFrame,
    reconstructed: pd.DataFrame,
    combinations: Mapping[str, Mapping[Hashable, float]] | None = None,
) -> pd.DataFrame:
    """Score how well weighted sums of columns survive an aggregation.

    An optimisation model couples its columns at every time step — a net load
    is demand minus generation, a grid connection sees the sum of its loads —
    so what it sees is the distribution of such combinations, not of each
    column alone. Each combination is treated here as a derived column and
    scored like a real one; all errors are relative to that derived column's
    range in the original data, so they are comparable across combinations and
    with the normalised per-column metrics in ``result.accuracy``.

    Args:
        original: The original time series, e.g. ``result.original``.
        reconstructed: The aggregated series laid out over the original time
            steps, e.g. ``result.reconstructed``. Must have as many rows as
            ``original``; rows are compared by position.
        combinations: Named combinations, each mapping column names to their
            weights in physical units, e.g. ``{"net load": {"load": 1.0,
            "pv": -0.4}}``. If omitted, every pairwise sum and difference of
            the range-normalised columns is scored (``"a + b"``, ``"a - b"``);
            columns that are constant in ``original`` are left out.

    Returns:
        One row per combination with ``rmse`` (time step by time step),
        ``rmse_duration`` (on sorted values, i.e. the duration-curve fit),
        ``peak_error`` and ``trough_error`` (reconstructed maximum / minimum
        minus the original one; negative ``peak_error`` means the peak is
        underestimated). A combination that is constant in ``original`` has no
        range to relate to and yields ``NaN``.

    Raises:
        ValueError: If the frames differ in length, a combination is empty or
            names a missing column, or the data contain non-finite values.
    """
    if len(original) != len(reconstructed):
        raise ValueError(
            f"original has {len(original)} rows but reconstructed has "
            f"{len(reconstructed)}; both must cover the same time steps."
        )
    if len(original) == 0:
        raise ValueError("original is empty.")

    if combinations is None:
        # Check every column up front: a gap would otherwise silently drop the
        # column from the pairwise set instead of being reported.
        _finite_values(original, list(original.columns), "original")
        combinations = _pairwise_combinations(original)
    empty = [name for name, weights in combinations.items() if not weights]
    if empty:
        raise ValueError(f"These combinations name no columns: {empty}.")

    columns = list(dict.fromkeys(c for w in combinations.values() for c in w))
    names = list(combinations)
    if not names:
        return pd.DataFrame(
            columns=_COMBINATION_COLUMNS, index=pd.Index([], name="combination")
        )

    orig = _finite_values(original, columns, "original")
    recon = _finite_values(reconstructed, columns, "reconstructed")
    position = {column: i for i, column in enumerate(columns)}
    weights = np.zeros((len(names), len(columns)))
    for row, name in enumerate(names):
        for column, weight in combinations[name].items():
            weights[row, position[column]] = weight

    scores = np.empty((len(names), len(_COMBINATION_COLUMNS)))
    for start in range(0, len(names), _COMBINATION_CHUNK):
        block = weights[start : start + _COMBINATION_CHUNK].T
        o = orig @ block
        r = recon @ block
        o_min, o_max = o.min(axis=0), o.max(axis=0)
        span = o_max - o_min
        with np.errstate(divide="ignore", invalid="ignore"):
            scale = np.where(span > 0, 1.0 / span, np.nan)
        duration = np.sort(o, axis=0) - np.sort(r, axis=0)
        scores[start : start + _COMBINATION_CHUNK] = np.column_stack(
            [
                np.sqrt(((o - r) ** 2).mean(axis=0)) * scale,
                np.sqrt((duration**2).mean(axis=0)) * scale,
                (r.max(axis=0) - o_max) * scale,
                (r.min(axis=0) - o_min) * scale,
            ]
        )

    return pd.DataFrame(
        scores, index=pd.Index(names, name="combination"), columns=_COMBINATION_COLUMNS
    )


def chronology_statistics(
    series: Mapping[str, pd.DataFrame],
    *,
    n_timesteps_per_period: int,
    columns: list[Hashable] | None = None,
) -> pd.DataFrame:
    """Measure how each column moves from one time step to the next.

    Representations that rearrange values in time (the distribution
    representation and its ordering strategies) keep a column's set of values
    but can make it change faster, or less smoothly, than it really does —
    which matters wherever time steps are coupled, as in storage or ramping
    constraints. Comparing these statistics between the original and the
    reconstructed series shows by how much.

    Both statistics look inside periods only: the step from the last time step
    of one period to the first of the next is ignored, since in an aggregated
    series that step joins two unrelated typical periods.

    Args:
        series: Named time series to compare, e.g. ``{"original":
            result.original, "aggregated": result.reconstructed}``.
        n_timesteps_per_period: Time steps per period, e.g.
            ``result.n_timesteps_per_period``. A trailing partial period is
            included.
        columns: Columns to include, taken from the first frame if omitted.

    Returns:
        One row per named series, with two-level columns (attribute,
        statistic): ``mean_abs_ramp``, the mean absolute change between
        neighbouring time steps in the column's physical units, and
        ``lag1_autocorrelation``, the correlation between neighbouring time
        steps around each period's own mean (``NaN`` for a column that is
        constant within every period). Input order is retained.

    Raises:
        ValueError: If the mapping or a frame is empty, a column is missing,
            the data contain non-finite values, or ``n_timesteps_per_period``
            is smaller than two.
    """
    if not series:
        raise ValueError("series is empty — pass at least one named data frame.")
    if n_timesteps_per_period < 2:
        raise ValueError(
            "n_timesteps_per_period must be at least 2: a one-step period has "
            "no step inside it to measure."
        )
    if columns is None:
        columns = list(next(iter(series.values())).columns)
    if not columns:
        raise ValueError("Select at least one column to compare.")

    rows: dict[str, dict[tuple[Hashable, str], float]] = {}
    for name, frame in series.items():
        if frame.empty:
            raise ValueError(f"Series {name!r} is empty.")
        values = _finite_values(frame, columns, f"Series {name!r}")
        n_steps = len(values)
        # True where a step stays inside one period.
        inside = (np.arange(1, n_steps) % n_timesteps_per_period) != 0
        period = np.arange(n_steps) // n_timesteps_per_period
        starts = np.arange(0, n_steps, n_timesteps_per_period)
        means = np.add.reduceat(values, starts, axis=0) / np.bincount(period)[:, None]
        centred = values - means[period]
        with np.errstate(divide="ignore", invalid="ignore"):
            if inside.any():
                ramp = np.abs(np.diff(values, axis=0))[inside].mean(axis=0)
            else:
                ramp = np.full(len(columns), np.nan)
            energy = (centred**2).sum(axis=0)
            lag1 = np.where(
                energy > 0,
                (centred[:-1] * centred[1:])[inside].sum(axis=0) / energy,
                np.nan,
            )
        rows[name] = {}
        for i, column in enumerate(columns):
            rows[name][(column, "mean_abs_ramp")] = float(ramp[i])
            rows[name][(column, "lag1_autocorrelation")] = float(lag1[i])

    return pd.DataFrame.from_dict(rows, orient="index").rename_axis(
        index="series", columns=["attribute", "statistic"]
    )
