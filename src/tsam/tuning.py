"""Hyperparameter tuning for tsam aggregation.

This module provides functions for finding optimal aggregation parameters.
"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypedDict, cast, get_args

import numpy as np
import pandas as pd
import tqdm

from tsam.api import aggregate
from tsam.commons import parse_duration_hours
from tsam.config import (
    ClusterConfig,
    ExtremeConfig,
    RepresentationMethod,
    SegmentConfig,
)
from tsam.metrics import chronology_statistics

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from tsam.result import AggregationResult

TuningObjectiveName = Literal["rmse", "rmse_duration", "correlation", "combined"]
TUNING_OBJECTIVES: tuple[str, ...] = get_args(TuningObjectiveName)
TuningObjective = TuningObjectiveName | Callable[["AggregationResult"], float]


class _AggregateOpts(TypedDict):
    """Internal TypedDict for aggregate options passed through tuning functions."""

    period_duration: float
    temporal_resolution: float
    cluster: ClusterConfig
    segment_representation: RepresentationMethod
    extremes: ExtremeConfig | None
    weights: dict[str, float] | None
    preserve_column_means: bool
    preserve_column_minmax: bool | list[str]
    round_decimals: int | None
    numerical_tolerance: float
    objective: TuningObjective


logger = logging.getLogger(__name__)


def _validate_objective(objective: TuningObjective, n_workers: int) -> None:
    """Validate *objective* and ensure compatibility with *n_workers*."""
    if isinstance(objective, str):
        if objective not in TUNING_OBJECTIVES:
            raise ValueError(
                f"Unknown tuning objective {objective!r}. "
                f"Valid options: {list(TUNING_OBJECTIVES)}"
            )
    elif callable(objective):
        if n_workers > 1:
            raise ValueError(
                "A custom callable objective cannot be used with parallel "
                "execution (n_jobs != 1); pass n_jobs=1 or use one of the "
                f"built-in objective names {list(TUNING_OBJECTIVES)}."
            )
    else:
        raise TypeError(
            "objective must be a built-in objective name or a callable "
            f"taking an AggregationResult, got {type(objective).__name__}."
        )


def _score_result(result: AggregationResult, objective: TuningObjective) -> float:
    """Evaluate *objective* on *result* (lower is better)."""
    if callable(objective):
        return float(objective(result))
    if objective == "rmse":
        return float(result.accuracy.weighted_rmse)
    if objective == "rmse_duration":
        return float(result.accuracy.weighted_rmse_duration)
    if objective == "correlation":
        return (
            0.0
            if result.original.shape[1] < 2
            else float(result.concurrency.correlation_error)
        )
    if objective == "combined":
        rmse_dur = float(result.accuracy.weighted_rmse_duration)
        n_cols = result.original.shape[1]
        corr_norm = (
            0.0
            if n_cols < 2
            else float(result.concurrency.correlation_error) / (n_cols - 1)
        )
        rmse_ts = float(result.accuracy.weighted_rmse)
        ramp_dev = 0.0
        if result.n_timesteps_per_period >= 2:
            chrono = chronology_statistics(
                {"original": result.original, "aggregated": result.reconstructed},
                n_timesteps_per_period=result.n_timesteps_per_period,
            )
            ramps = chrono.xs("mean_abs_ramp", axis=1, level="statistic")
            orig_ramps = np.asarray(ramps.loc["original"], dtype=float)
            agg_ramps = np.asarray(ramps.loc["aggregated"], dtype=float)
            moving = orig_ramps > 0
            if bool(moving.any()):
                ratio = float((agg_ramps[moving] / orig_ramps[moving]).mean())
                ramp_dev = abs(ratio - 1.0)
        return rmse_dur + 0.25 * corr_norm + 0.25 * rmse_ts + 0.10 * ramp_dev
    raise ValueError(f"Unknown tuning objective {objective!r}.")


def _history_entry(
    n_clusters: int,
    n_segments: int,
    score: float,
    result: AggregationResult,
    objective: TuningObjective,
) -> dict:
    """Build a history record keeping ``rmse`` always present alongside ``score``."""
    rmse_val = float(result.accuracy.weighted_rmse)
    if objective == "rmse":
        return {
            "n_clusters": n_clusters,
            "n_segments": n_segments,
            "rmse": rmse_val,
        }
    corr_val = (
        0.0
        if result.original.shape[1] < 2
        else float(result.concurrency.correlation_error)
    )
    return {
        "n_clusters": n_clusters,
        "n_segments": n_segments,
        "rmse": rmse_val,
        "rmse_duration": float(result.accuracy.weighted_rmse_duration),
        "correlation_error": corr_val,
        "score": score,
    }


def _objective_label(objective: TuningObjective) -> str:
    return (
        objective
        if isinstance(objective, str)
        else getattr(objective, "__name__", "custom")
    )


def _test_single_config_file(
    args: dict,
) -> tuple[int, int, float, AggregationResult | None]:
    """Test a single configuration for parallel execution.

    Loads data from file - no DataFrame pickling.
    Args contains n_clusters, n_segments, data_path, and serialized aggregate options.

    Returns (n_clusters, n_segments, rmse, result).
    """
    n_clusters = args["n_clusters"]
    n_segments = args["n_segments"]
    data_path = args["data_path"]
    opts = args["opts"]

    try:
        # Load data fresh from file - no pickling
        data = pd.read_csv(
            data_path, index_col=0, parse_dates=True, sep=",", decimal="."
        )

        # Reconstruct configs from serialized dicts
        cluster = ClusterConfig.from_dict(opts["cluster_dict"])
        extremes = (
            ExtremeConfig.from_dict(opts["extremes_dict"])
            if opts["extremes_dict"] is not None
            else None
        )
        segments = SegmentConfig(
            n_segments=n_segments,
            representation=opts["segment_representation"],
        )

        result = aggregate(
            data,
            n_clusters=n_clusters,
            period_duration=opts["period_duration"],
            temporal_resolution=opts["temporal_resolution"],
            cluster=cluster,
            segments=segments,
            extremes=extremes,
            weights=opts.get("weights"),
            preserve_column_means=opts["preserve_column_means"],
            preserve_column_minmax=opts["preserve_column_minmax"],
            round_decimals=opts["round_decimals"],
            numerical_tolerance=opts["numerical_tolerance"],
        )
        score = _score_result(result, opts["objective"])
        return (n_clusters, n_segments, score, result)
    except Exception as e:
        logger.warning(
            "Config (n_clusters=%d, n_segments=%d) failed: %s: %s",
            n_clusters,
            n_segments,
            type(e).__name__,
            e,
        )
        return (n_clusters, n_segments, float("inf"), None)


def _infer_temporal_resolution(data: pd.DataFrame) -> float:
    """Infer time temporal_resolution in hours from DataFrame datetime index."""
    if len(data) < 2:
        return 1.0  # Default to hourly
    try:
        timedelta = data.index[1] - data.index[0]
        return float(timedelta.total_seconds()) / 3600
    except (AttributeError, TypeError):
        # Try converting to datetime
        try:
            index = pd.to_datetime(data.index)
            timedelta = index[1] - index[0]
            return float(timedelta.total_seconds()) / 3600
        except (ValueError, TypeError, AttributeError):
            # Default to hourly if can't infer
            return 1.0


@contextmanager
def _parallel_context(
    data: pd.DataFrame,
    aggregate_opts: _AggregateOpts,
    prefix: str = "tsam_",
) -> Iterator[tuple[str, dict]]:
    """Context manager for parallel execution setup.

    Saves data to temp file and yields (data_path, serialized_opts).
    Cleans up temp files on exit.
    """
    temp_dir = tempfile.mkdtemp(prefix=prefix)
    data_path = str(Path(temp_dir) / "data.csv")
    data.to_csv(data_path, sep=",", decimal=".")

    # Serialize configs to dicts for pickling
    serialized_opts = {
        "period_duration": aggregate_opts["period_duration"],
        "temporal_resolution": aggregate_opts["temporal_resolution"],
        "cluster_dict": aggregate_opts["cluster"].to_dict(),
        "segment_representation": aggregate_opts["segment_representation"],
        "extremes_dict": (
            aggregate_opts["extremes"].to_dict()
            if aggregate_opts["extremes"] is not None
            else None
        ),
        "weights": aggregate_opts["weights"],
        "preserve_column_means": aggregate_opts["preserve_column_means"],
        "preserve_column_minmax": aggregate_opts["preserve_column_minmax"],
        "round_decimals": aggregate_opts["round_decimals"],
        "numerical_tolerance": aggregate_opts["numerical_tolerance"],
        "objective": aggregate_opts["objective"],
    }

    try:
        yield data_path, serialized_opts
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def _test_configs(
    configs: list[tuple[int, int]],
    data: pd.DataFrame,
    aggregate_opts: _AggregateOpts,
    n_workers: int,
    show_progress: bool = False,
    progress_desc: str = "Testing configurations",
) -> list[tuple[int, int, float, AggregationResult | None]]:
    """Test a batch of configurations, either sequentially or in parallel.

    Args:
        configs: List of (n_clusters, n_segments) tuples to test.
        data: Input time series data.
        aggregate_opts: Dict with fixed aggregate parameters (period_duration,
            temporal_resolution, cluster, segment_representation, extremes,
            preserve_column_means, round_decimals, numerical_tolerance).
        n_workers: Number of parallel workers (1 for sequential).
        show_progress: Whether to show progress bar.
        progress_desc: Description for progress bar.

    Returns:
        List of (n_clusters, n_segments, rmse, result) tuples.
    """
    if not configs:
        return []

    results: list[tuple[int, int, float, AggregationResult | None]] = []

    if n_workers > 1:
        with _parallel_context(data, aggregate_opts) as (data_path, serialized_opts):
            full_configs = [
                {
                    "n_clusters": n_per,
                    "n_segments": n_seg,
                    "data_path": data_path,
                    "opts": serialized_opts,
                }
                for n_per, n_seg in configs
            ]
            with ProcessPoolExecutor(max_workers=n_workers) as executor:
                if show_progress:
                    results_iter = tqdm.tqdm(
                        executor.map(_test_single_config_file, full_configs),
                        total=len(full_configs),
                        desc=f"{progress_desc} ({n_workers} workers)",
                    )
                else:
                    results_iter = executor.map(_test_single_config_file, full_configs)
                results = list(results_iter)
    else:
        iterator: list[tuple[int, int]] | tqdm.tqdm[tuple[int, int]] = configs
        if show_progress:
            iterator = tqdm.tqdm(configs, desc=progress_desc)

        for n_per, n_seg in iterator:
            try:
                segments = SegmentConfig(
                    n_segments=n_seg,
                    representation=aggregate_opts["segment_representation"],
                )
                result = aggregate(
                    data,
                    n_clusters=n_per,
                    period_duration=aggregate_opts["period_duration"],
                    temporal_resolution=aggregate_opts["temporal_resolution"],
                    cluster=aggregate_opts["cluster"],
                    segments=segments,
                    extremes=aggregate_opts["extremes"],
                    weights=aggregate_opts["weights"],
                    preserve_column_means=aggregate_opts["preserve_column_means"],
                    preserve_column_minmax=aggregate_opts["preserve_column_minmax"],
                    round_decimals=aggregate_opts["round_decimals"],
                    numerical_tolerance=aggregate_opts["numerical_tolerance"],
                )
                score = _score_result(result, aggregate_opts["objective"])
                results.append((n_per, n_seg, score, result))
            except Exception as e:
                logger.debug("Config (%d, %d) failed: %s", n_per, n_seg, e)
                results.append((n_per, n_seg, float("inf"), None))

    return results


def _get_n_workers(n_jobs: int | None) -> int:
    """Convert n_jobs parameter to actual worker count.

    Follows joblib convention for negative values:
    - n_jobs=None or 1: single worker (no parallelization)
    - n_jobs=-1: all CPUs
    - n_jobs=-2: all CPUs minus 1
    - n_jobs=-N: all CPUs minus (N-1)
    - n_jobs>1: exactly that many workers
    """
    if n_jobs is None or n_jobs == 1:
        return 1
    elif n_jobs < 0:
        # Negative values: all CPUs + n_jobs + 1 (e.g., -1 = all, -2 = all-1)
        cpu_count = os.cpu_count() or 1
        return max(1, cpu_count + n_jobs + 1)
    else:
        return max(1, n_jobs)


@dataclass
class TuningResult:
    """Result of hyperparameter tuning.

    Attributes:
        n_clusters: Optimal number of typical periods.
        n_segments: Optimal number of segments per period.
        rmse: RMSE of the optimal configuration.
        history: History of all tested configurations with their RMSE values.
        best_result: The AggregationResult for the optimal configuration.
        all_results: All AggregationResults from tuning.

    Examples:
        >>> result = find_optimal_combination(df, data_reduction=0.01)
        >>> result.summary  # DataFrame of all tested configs
        >>> result.plot()   # Visualize results

        >>> pareto = find_pareto_front(df, max_timesteps=500)
        >>> pareto.find_by_timesteps(100)  # Find config closest to 100 timesteps
        >>> for agg_result in pareto:      # Iterate over AggregationResults
        ...     print(agg_result.accuracy.rmse.mean())
    """

    n_clusters: int
    n_segments: int
    rmse: float
    history: list[dict]
    best_result: AggregationResult
    all_results: list[AggregationResult] = field(default_factory=list)
    score: float | None = None
    objective: str = "rmse"

    def __post_init__(self) -> None:
        if self.score is None:
            self.score = self.rmse

    @property
    def summary(self) -> pd.DataFrame:
        """Summary DataFrame of all tested configurations."""
        df = pd.DataFrame(self.history)
        if "timesteps" not in df.columns and len(df) > 0:
            df["timesteps"] = df["n_clusters"] * df["n_segments"]
        return cast("pd.DataFrame", df)

    def find_by_timesteps(self, target: int) -> AggregationResult:
        """Find the result closest to a target timestep count."""
        if not self.all_results:
            raise ValueError(
                "No results available. Use save_all_results=True in "
                "find_optimal_combination() or use find_pareto_front() instead."
            )

        if len(self.all_results) != len(self.history):
            raise ValueError(
                f"Results/history mismatch: {len(self.all_results)} results vs "
                f"{len(self.history)} history entries. This may indicate "
                "save_all_results was not enabled."
            )

        best_idx = 0
        best_diff = float("inf")

        for i, h in enumerate(self.history):
            diff = abs(h["n_clusters"] * h["n_segments"] - target)
            if diff < best_diff:
                best_diff = diff
                best_idx = i

        return self.all_results[best_idx]

    def find_by_rmse(self, threshold: float) -> AggregationResult:
        """Find the smallest configuration that achieves a target RMSE."""
        if not self.all_results:
            raise ValueError(
                "No results available. Use save_all_results=True in "
                "find_optimal_combination() or use find_pareto_front() instead."
            )

        if len(self.all_results) != len(self.history):
            raise ValueError(
                f"Results/history mismatch: {len(self.all_results)} results vs "
                f"{len(self.history)} history entries. This may indicate "
                "save_all_results was not enabled."
            )

        # Find all configurations meeting the threshold
        candidates: list[tuple[int, int]] = []  # (timesteps, index)
        for i, h in enumerate(self.history):
            if h["rmse"] <= threshold:
                timesteps = h.get("timesteps", h["n_clusters"] * h["n_segments"])
                candidates.append((timesteps, i))

        if not candidates:
            raise ValueError(
                f"No configuration achieves RMSE <= {threshold}. "
                f"Best available: {min(h['rmse'] for h in self.history):.4f}"
            )

        # Return the smallest configuration (by timesteps)
        candidates.sort(key=lambda x: x[0])
        return self.all_results[candidates[0][1]]

    def find_by_score(self, threshold: float) -> AggregationResult:
        """Find the smallest configuration whose tuning objective ``score <= threshold``."""
        if not self.all_results:
            raise ValueError(
                "No results available. Use save_all_results=True in "
                "find_optimal_combination() or use find_pareto_front() instead."
            )
        if len(self.all_results) != len(self.history):
            raise ValueError(
                f"Results/history mismatch: {len(self.all_results)} results vs "
                f"{len(self.history)} history entries. This may indicate "
                "save_all_results was not enabled."
            )
        candidates: list[tuple[int, int]] = []
        for i, h in enumerate(self.history):
            val = float(h.get("score", h["rmse"]))
            if val <= threshold:
                timesteps = h.get("timesteps", h["n_clusters"] * h["n_segments"])
                candidates.append((timesteps, i))
        if not candidates:
            best_avail = min(float(h.get("score", h["rmse"])) for h in self.history)
            raise ValueError(
                f"No configuration achieves score <= {threshold}. "
                f"Best available: {best_avail:.4f}"
            )
        candidates.sort(key=lambda x: x[0])
        return self.all_results[candidates[0][1]]

    def plot(
        self, show_labels: bool = True, annotate: bool = True, **kwargs: object
    ) -> object:
        """Plot results (RMSE vs timesteps).

        Parameters
        ----------
        show_labels : bool, default True
            Show the configuration details on hover.
        annotate : bool, default True
            Print the recommended ``periods x segments`` combination next to
            each point, so each step's configuration is readable without hovering.
        """
        import plotly.graph_objects as go

        summary = self.summary
        hover_text = [
            f"{row['n_clusters']}x{row['n_segments']}<br>"
            f"Timesteps: {row['timesteps']}<br>"
            f"RMSE: {row['rmse']:.4f}"
            for _, row in summary.iterrows()
        ]
        point_labels = [
            f"{int(row['n_clusters'])}x{int(row['n_segments'])}"
            for _, row in summary.iterrows()
        ]

        if annotate:
            mode = "lines+markers+text" if len(summary) > 1 else "markers+text"
        else:
            mode = "lines+markers" if len(summary) > 1 else "markers"

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=summary["timesteps"],
                y=summary["rmse"],
                mode=mode,
                marker={"size": 10},
                text=point_labels if annotate else None,
                textposition="top center",
                hovertext=hover_text if show_labels else None,
                hoverinfo="text" if show_labels else "x+y",
                **kwargs,
            )
        )
        fig.update_layout(
            title="Tuning Results: Complexity vs Accuracy "
            "(label = typical periods x segments)",
            xaxis_title="Timesteps (n_clusters x n_segments)",
            yaxis_title="RMSE",
            hovermode="closest",
        )
        return fig

    def __len__(self) -> int:
        return len(self.all_results)

    def __getitem__(self, index: int) -> AggregationResult:
        return self.all_results[index]

    def __iter__(self) -> Iterator[AggregationResult]:
        return iter(self.all_results)


def find_clusters_for_reduction(
    n_timesteps: int,
    n_segments: int,
    data_reduction: float,
) -> int:
    """Calculate max clusters for a target data reduction.

    Args:
        n_timesteps: Number of original timesteps.
        n_segments: Number of segments per period.
        data_reduction: Target reduction factor (e.g., 0.1 for 10% of original size).

    Returns:
        Maximum number of clusters that achieves the reduction.

    Examples:
        >>> find_clusters_for_reduction(8760, 24, 0.01)  # 1% of hourly year
        3
    """
    return int(np.floor(data_reduction * float(n_timesteps) / n_segments))


def find_segments_for_reduction(
    n_timesteps: int,
    n_clusters: int,
    data_reduction: float,
) -> int:
    """Calculate max segments for a target data reduction.

    Args:
        n_timesteps: Number of original timesteps.
        n_clusters: Number of typical periods.
        data_reduction: Target reduction factor (e.g., 0.1 for 10% of original size).

    Returns:
        Maximum number of segments that achieves the reduction.

    Examples:
        >>> find_segments_for_reduction(8760, 8, 0.01)  # 1% with 8 periods
        10
    """
    return int(np.floor(data_reduction * float(n_timesteps) / n_clusters))


def find_optimal_combination(
    data: pd.DataFrame,
    data_reduction: float,
    *,
    period_duration: int | float | str = 24,
    temporal_resolution: float | str | None = None,
    cluster: ClusterConfig | None = None,
    segment_representation: RepresentationMethod = "mean",
    extremes: ExtremeConfig | None = None,
    weights: dict[str, float] | None = None,
    preserve_column_means: bool = True,
    preserve_column_minmax: bool | list[str] = False,
    round_decimals: int | None = None,
    numerical_tolerance: float = 1e-13,
    objective: TuningObjective = "rmse",
    show_progress: bool = True,
    save_all_results: bool = False,
    n_jobs: int | None = None,
) -> TuningResult:
    """Find optimal period/segment combination for a target data reduction.

    Searches the Pareto-optimal frontier of period/segment combinations
    that achieve the specified data reduction, returning the one with
    minimum RMSE.

    Args:
        data: Input time series data.
        data_reduction: Target reduction factor (e.g., 0.01 for 1% of original size).
        period_duration: Length of each period. Accepts int/float
            hours (e.g., 24 for daily, 168 for weekly) or a pandas Timedelta
            string (e.g., '24h', '1d', '1w').
        temporal_resolution: Time resolution of input data. Accepts float hours
            (e.g., 1.0 for hourly, 0.25 for 15-minute) or a pandas Timedelta
            string (e.g., '1h', '15min', '30min'). If not provided, inferred
            from the datetime index.
        cluster: Clustering configuration.
        segment_representation: How to represent each segment, "mean" or "medoid".
        extremes: Configuration for preserving extreme periods.
        weights: Per-column weights that influence all pipeline stages.
        preserve_column_means: Whether to rescale results to preserve original
            column means.
        preserve_column_minmax: Whether every tested aggregation must contain
            each column's series minimum and maximum: ``True`` for all columns
            or a list of column names (see `aggregate`).
        round_decimals: Round results to this many decimal places.
        numerical_tolerance: Numerical tolerance for floating-point comparisons.
        objective: Scoring objective to minimize across tested combinations:
            ``"rmse"`` (default, time-step ``weighted_rmse``),
            ``"rmse_duration"`` (duration-curve ``weighted_rmse_duration``),
            ``"correlation"`` (Frobenius ``correlation_error``),
            ``"combined"`` (multi-axis sum of duration, correlation, time-step
            and ramp deviations), or a custom ``Callable[[AggregationResult], float]``
            (sequential ``n_jobs=1`` only).
        show_progress: Show progress bar during search.
        save_all_results: If True, save all AggregationResults in the all_results
            attribute. Useful for detailed analysis but increases memory usage.
        n_jobs: Number of parallel jobs. If None or 1, runs sequentially.
            Use -1 for all available CPUs, or a positive integer for
            a specific number of workers. Parallel execution uses a file-based
            approach where data is saved to a temp file and workers load from
            disk - no DataFrame pickling, safe for sensitive data.

    Returns:
        Result containing optimal parameters and history.

    Examples:
        >>> result = find_optimal_combination(df, data_reduction=0.01)
        >>> print(f"Optimal: {result.n_clusters} periods, "
        ...       f"{result.n_segments} segments")

        >>> # Use all CPUs for faster search (file-based, no DataFrame pickling)
        >>> result = find_optimal_combination(df, data_reduction=0.01, n_jobs=-1)
    """
    if cluster is None:
        cluster = ClusterConfig()

    # Parse duration parameters to hours
    period_duration_hours = parse_duration_hours(period_duration, "period_duration")
    temporal_resolution_hours = (
        parse_duration_hours(temporal_resolution, "temporal_resolution")
        if temporal_resolution is not None
        else _infer_temporal_resolution(data)
    )

    if temporal_resolution_hours <= 0:
        raise ValueError(
            f"temporal_resolution must be positive, got {temporal_resolution_hours}"
        )

    n_timesteps = len(data)
    timesteps_per_period = int(period_duration_hours / temporal_resolution_hours)

    max_periods = n_timesteps // timesteps_per_period
    max_segments = timesteps_per_period

    # Find valid combinations on the Pareto frontier
    possible_segments = np.arange(1, max_segments + 1)
    possible_periods = np.arange(1, max_periods + 1)

    combined_timesteps = np.outer(possible_segments, possible_periods)
    valid_mask = combined_timesteps <= n_timesteps * data_reduction
    valid_timesteps = combined_timesteps * valid_mask

    optimal_periods_idx = np.zeros_like(valid_timesteps, dtype=bool)
    optimal_periods_idx[
        np.arange(valid_timesteps.shape[0]),
        valid_timesteps.argmax(axis=1),
    ] = True

    optimal_segments_idx = np.zeros_like(valid_timesteps, dtype=bool)
    optimal_segments_idx[
        valid_timesteps.argmax(axis=0),
        np.arange(valid_timesteps.shape[1]),
    ] = True

    pareto_mask = optimal_periods_idx & optimal_segments_idx
    pareto_points = np.nonzero(pareto_mask)

    configs_to_test = [
        (int(possible_periods[per_idx]), int(possible_segments[seg_idx]))
        for seg_idx, per_idx in zip(pareto_points[0], pareto_points[1])
    ]

    n_workers = _get_n_workers(n_jobs)
    _validate_objective(objective, n_workers)

    # Bundle fixed aggregate parameters
    aggregate_opts: _AggregateOpts = {
        "period_duration": period_duration_hours,
        "temporal_resolution": temporal_resolution_hours,
        "cluster": cluster,
        "segment_representation": segment_representation,
        "extremes": extremes,
        "weights": weights,
        "preserve_column_means": preserve_column_means,
        "preserve_column_minmax": preserve_column_minmax,
        "round_decimals": round_decimals,
        "numerical_tolerance": numerical_tolerance,
        "objective": objective,
    }

    results = _test_configs(
        configs_to_test,
        data,
        aggregate_opts,
        n_workers,
        show_progress=show_progress,
        progress_desc="Searching configurations",
    )

    history: list[dict] = []
    all_results: list[AggregationResult] = []
    best_score = float("inf")
    best_result = None
    best_periods = 1
    best_segments = 1

    for n_clusters, n_segments, score, result in results:
        if result is not None:
            history.append(
                _history_entry(n_clusters, n_segments, score, result, objective)
            )
            if save_all_results:
                all_results.append(result)
            if score < best_score:
                best_score = score
                best_result = result
                best_periods = n_clusters
                best_segments = n_segments

    if best_result is None:
        raise ValueError("No valid configuration found")

    return TuningResult(
        n_clusters=best_periods,
        n_segments=best_segments,
        rmse=float(best_result.accuracy.weighted_rmse),
        history=history,
        best_result=best_result,
        all_results=all_results,
        score=best_score,
        objective=_objective_label(objective),
    )


def find_pareto_front(
    data: pd.DataFrame,
    *,
    period_duration: int | float | str = 24,
    temporal_resolution: float | str | None = None,
    max_timesteps: int | None = None,
    timesteps: Sequence[int] | None = None,
    cluster: ClusterConfig | None = None,
    segment_representation: RepresentationMethod = "mean",
    extremes: ExtremeConfig | None = None,
    weights: dict[str, float] | None = None,
    preserve_column_means: bool = True,
    preserve_column_minmax: bool | list[str] = False,
    round_decimals: int | None = None,
    numerical_tolerance: float = 1e-13,
    objective: TuningObjective = "rmse",
    show_progress: bool = True,
    n_jobs: int | None = None,
) -> TuningResult:
    """Find all Pareto-optimal aggregations from 1 period to full resolution.

    Uses a steepest-descent approach to efficiently explore the
    period/segment space, finding configurations that are optimal
    for their complexity level.

    Args:
        data: Input time series data.
        period_duration: Length of each period. Accepts int/float
            hours (e.g., 24 for daily, 168 for weekly) or a pandas Timedelta
            string (e.g., '24h', '1d', '1w').
        temporal_resolution: Time resolution of input data. Accepts float hours
            (e.g., 1.0 for hourly, 0.25 for 15-minute) or a pandas Timedelta
            string (e.g., '1h', '15min', '30min'). If not provided, inferred
            from the datetime index.
        max_timesteps: Stop when reaching this many timesteps. If None, explores
            up to full resolution. Ignored if `timesteps` is provided.
        timesteps: Specific timestep counts to explore. If provided, only
            evaluates configurations that produce approximately these timestep
            counts. Useful for faster exploration with large steps or specific
            ranges. Examples: range(10, 500, 10), [10, 50, 100, 200, 500].
        cluster: Clustering configuration.
        segment_representation: How to represent each segment, "mean" or "medoid".
        extremes: Configuration for preserving extreme periods.
        weights: Per-column weights that influence all pipeline stages.
        preserve_column_means: Whether to rescale results to preserve original
            column means.
        preserve_column_minmax: Whether every tested aggregation must contain
            each column's series minimum and maximum: ``True`` for all columns
            or a list of column names (see `aggregate`).
        round_decimals: Round results to this many decimal places.
        numerical_tolerance: Numerical tolerance for floating-point comparisons.
        objective: Scoring objective to minimize at each step and complexity
            level: ``"rmse"`` (default), ``"rmse_duration"``, ``"correlation"``,
            ``"combined"``, or a custom ``Callable[[AggregationResult], float]``
            (sequential ``n_jobs=1`` only).
        show_progress: Show progress bar.
        n_jobs: Number of parallel jobs for testing configurations.
            If None or 1, runs sequentially. Use -1 for all available CPUs.
            During steepest-descent phase, tests both directions in parallel.

    Returns:
        Result object containing Pareto-optimal configurations with
        convenience methods for analysis and visualization.

    Examples:
        >>> pareto = find_pareto_front(df, max_timesteps=500)
        >>> pareto.summary  # DataFrame of all Pareto-optimal points
        >>> pareto.plot()   # Visualize the Pareto front
        >>> pareto.find_by_timesteps(100)  # Find config closest to 100 timesteps
        >>> pareto.find_by_rmse(0.05)      # Find smallest config with RMSE <= 0.05

        >>> # Iterate over AggregationResults
        >>> for agg_result in pareto:
        ...     print(f"RMSE: {agg_result.accuracy.rmse.mean():.4f}")

        >>> # Use parallel execution for faster search
        >>> pareto = find_pareto_front(df, max_timesteps=500, n_jobs=-1)

        >>> # Explore only specific timestep counts (faster)
        >>> pareto = find_pareto_front(df, timesteps=range(10, 500, 50))

        >>> # Explore a specific list of timestep targets
        >>> pareto = find_pareto_front(df, timesteps=[10, 50, 100, 200, 500])
    """
    if cluster is None:
        cluster = ClusterConfig()

    # Parse duration parameters to hours
    period_duration_hours = parse_duration_hours(period_duration, "period_duration")
    temporal_resolution_hours = (
        parse_duration_hours(temporal_resolution, "temporal_resolution")
        if temporal_resolution is not None
        else _infer_temporal_resolution(data)
    )

    if temporal_resolution_hours <= 0:
        raise ValueError(
            f"temporal_resolution must be positive, got {temporal_resolution_hours}"
        )

    n_timesteps = len(data)
    timesteps_per_period = int(period_duration_hours / temporal_resolution_hours)

    max_periods = n_timesteps // timesteps_per_period
    max_segments = timesteps_per_period

    if max_timesteps is None:
        max_timesteps = n_timesteps

    n_workers = _get_n_workers(n_jobs)
    _validate_objective(objective, n_workers)

    # Bundle fixed aggregate parameters
    aggregate_opts: _AggregateOpts = {
        "period_duration": period_duration_hours,
        "temporal_resolution": temporal_resolution_hours,
        "cluster": cluster,
        "segment_representation": segment_representation,
        "extremes": extremes,
        "weights": weights,
        "preserve_column_means": preserve_column_means,
        "preserve_column_minmax": preserve_column_minmax,
        "round_decimals": round_decimals,
        "numerical_tolerance": numerical_tolerance,
        "objective": objective,
    }

    # If specific timesteps are provided, use targeted exploration
    if timesteps is not None:
        return _find_pareto_front_targeted(
            data=data,
            timesteps=timesteps,
            max_periods=max_periods,
            max_segments=max_segments,
            aggregate_opts=aggregate_opts,
            show_progress=show_progress,
            n_workers=n_workers,
        )

    # Steepest descent exploration
    return _find_pareto_front_steepest(
        data=data,
        max_periods=max_periods,
        max_segments=max_segments,
        max_timesteps=max_timesteps,
        aggregate_opts=aggregate_opts,
        show_progress=show_progress,
        n_workers=n_workers,
    )


def _find_pareto_front_targeted(
    data: pd.DataFrame,
    timesteps: Sequence[int],
    max_periods: int,
    max_segments: int,
    aggregate_opts: _AggregateOpts,
    show_progress: bool,
    n_workers: int,
) -> TuningResult:
    """Find Pareto front for specific target timestep counts."""
    # Build all configurations to test
    configs_with_target: list[tuple[int, int, int]] = []  # (target, n_per, n_seg)

    for target in sorted(set(timesteps)):
        if target < 1:
            continue
        for n_seg in range(1, min(target, max_segments) + 1):
            if target % n_seg == 0:
                n_per = target // n_seg
                if 1 <= n_per <= max_periods:
                    configs_with_target.append((target, n_per, n_seg))

    if not configs_with_target:
        raise ValueError("No valid configurations found for given timesteps")

    # Test all configurations
    configs = [(n_per, n_seg) for _, n_per, n_seg in configs_with_target]
    results = _test_configs(
        configs,
        data,
        aggregate_opts,
        n_workers,
        show_progress=show_progress,
        progress_desc="Testing configurations",
    )

    # Group results by target timestep
    results_by_target: dict[
        int, list[tuple[int, int, float, AggregationResult | None]]
    ] = {}
    for (target, _, _), result in zip(configs_with_target, results):
        if target not in results_by_target:
            results_by_target[target] = []
        results_by_target[target].append(result)

    # For each target, pick the best configuration
    history: list[dict] = []
    all_results: list[AggregationResult] = []
    best_score = float("inf")
    best_result: AggregationResult | None = None
    best_n_clusters = 0
    best_n_segments = 0
    objective = aggregate_opts["objective"]

    for target in sorted(results_by_target.keys()):
        target_best_score = float("inf")
        target_best_result: AggregationResult | None = None
        target_best_n_per = 0
        target_best_n_seg = 0

        for n_per, n_seg, score, agg_result in results_by_target[target]:
            if agg_result is not None and score < target_best_score:
                target_best_score = score
                target_best_result = agg_result
                target_best_n_per = n_per
                target_best_n_seg = n_seg

        if target_best_result is not None:
            history.append(
                _history_entry(
                    target_best_n_per,
                    target_best_n_seg,
                    target_best_score,
                    target_best_result,
                    objective,
                )
            )
            all_results.append(target_best_result)

            if target_best_score < best_score:
                best_score = target_best_score
                best_result = target_best_result
                best_n_clusters = target_best_n_per
                best_n_segments = target_best_n_seg

    if best_result is None:
        raise ValueError("No valid configuration found")

    return TuningResult(
        n_clusters=best_n_clusters,
        n_segments=best_n_segments,
        rmse=float(best_result.accuracy.weighted_rmse),
        history=history,
        best_result=best_result,
        all_results=all_results,
        score=best_score,
        objective=_objective_label(objective),
    )


def _find_pareto_front_steepest(
    data: pd.DataFrame,
    max_periods: int,
    max_segments: int,
    max_timesteps: int,
    aggregate_opts: _AggregateOpts,
    show_progress: bool,
    n_workers: int,
) -> TuningResult:
    """Find Pareto front using steepest descent exploration."""
    history: list[dict] = []
    all_results: list[AggregationResult] = []
    best_score = float("inf")
    best_result: AggregationResult | None = None
    best_n_clusters = 1
    best_n_segments = 1
    current_score = float("inf")
    objective = aggregate_opts["objective"]

    n_clusters = 1
    n_segments = 1

    pbar = None
    if show_progress:
        pbar = tqdm.tqdm(total=max_timesteps, desc="Building Pareto front")

    def add_result(n_c: int, n_s: int, score: float, result: AggregationResult) -> None:
        nonlocal \
            best_score, \
            best_result, \
            best_n_clusters, \
            best_n_segments, \
            current_score
        history.append(_history_entry(n_c, n_s, score, result, objective))
        all_results.append(result)
        current_score = score
        if score < best_score:
            best_score = score
            best_result = result
            best_n_clusters = n_c
            best_n_segments = n_s

    def update_progress() -> None:
        if pbar is not None:
            pbar.update(n_segments * n_clusters - pbar.n)

    # Start with (1, 1)
    results = _test_configs(
        [(n_clusters, n_segments)],
        data,
        aggregate_opts,
        n_workers=1,
    )
    if results:
        _, _, rmse, agg_result = results[0]
        if agg_result is not None:
            add_result(n_clusters, n_segments, rmse, agg_result)

    # Steepest descent phase
    while (
        n_clusters < max_periods
        and n_segments < max_segments
        and (n_segments + 1) * n_clusters <= max_timesteps
        and n_segments * (n_clusters + 1) <= max_timesteps
    ):
        candidates = [
            (n_clusters, n_segments + 1),
            (n_clusters + 1, n_segments),
        ]
        results = _test_configs(
            candidates,
            data,
            aggregate_opts,
            n_workers=min(n_workers, 2),
        )
        _, _, rmse_seg, result_seg = results[0]
        _, _, rmse_per, result_per = results[1]

        gradient_seg = (
            (current_score - rmse_seg) / n_clusters if rmse_seg < float("inf") else 0
        )
        gradient_per = (
            (current_score - rmse_per) / n_segments if rmse_per < float("inf") else 0
        )

        if gradient_per > gradient_seg and result_per:
            n_clusters += 1
            add_result(n_clusters, n_segments, rmse_per, result_per)
        elif result_seg:
            n_segments += 1
            add_result(n_clusters, n_segments, rmse_seg, result_seg)
        else:
            break

        update_progress()

    # Continue with periods only
    remaining_periods = []
    while n_clusters < max_periods and n_segments * (n_clusters + 1) <= max_timesteps:
        n_clusters += 1
        remaining_periods.append((n_clusters, n_segments))

    if remaining_periods:
        results = _test_configs(
            remaining_periods,
            data,
            aggregate_opts,
            n_workers,
        )
        for n_c, n_s, rmse, result in results:
            if result is not None:
                add_result(n_c, n_s, rmse, result)
            if pbar is not None:
                pbar.update(n_s * n_c - pbar.n)

    # Continue with segments only
    remaining_segments = []
    while n_segments < max_segments and (n_segments + 1) * n_clusters <= max_timesteps:
        n_segments += 1
        remaining_segments.append((n_clusters, n_segments))

    if remaining_segments:
        results = _test_configs(
            remaining_segments,
            data,
            aggregate_opts,
            n_workers,
        )
        for n_c, n_s, rmse, result in results:
            if result is not None:
                add_result(n_c, n_s, rmse, result)
            if pbar is not None:
                pbar.update(n_s * n_c - pbar.n)

    if pbar is not None:
        pbar.close()

    if best_result is None:
        raise ValueError("No valid configuration found")

    return TuningResult(
        n_clusters=best_n_clusters,
        n_segments=best_n_segments,
        rmse=float(best_result.accuracy.weighted_rmse),
        history=history,
        best_result=best_result,
        all_results=all_results,
        score=best_score,
        objective=_objective_label(objective),
    )
