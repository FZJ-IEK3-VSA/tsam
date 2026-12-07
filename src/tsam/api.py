"""New simplified API for tsam aggregation."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, cast

import pandas as pd

from tsam.commons import parse_duration_hours
from tsam.config import (
    ClusterConfig,
    Distribution,
    ExtremeConfig,
    SegmentConfig,
)
from tsam.pipeline import run_pipeline
from tsam.pipeline.minmax import resolve_minmax_columns
from tsam.pipeline.types import PipelineConfig
from tsam.result import AggregationResult
from tsam.weights import validate_weights

if TYPE_CHECKING:
    from tsam.pipeline.types import PipelineResult


def aggregate(
    data: pd.DataFrame,
    n_clusters: int,
    *,
    period_duration: int | float | str = 24,
    temporal_resolution: float | str | None = None,
    cluster: ClusterConfig | None = None,
    segments: SegmentConfig | None = None,
    extremes: ExtremeConfig | None = None,
    weights: dict[str, float] | None = None,
    preserve_column_means: bool = True,
    rescale_exclude_columns: list[str] | None = None,
    preserve_column_minmax: bool | list[str] = False,
    round_decimals: int | None = None,
    numerical_tolerance: float = 1e-13,
) -> AggregationResult:
    """Aggregate time series data into typical periods.

    This function reduces a time series dataset to a smaller set of
    representative "typical periods" using clustering algorithms.

    Args:
        data: Input time series data with a datetime index. Each column
            represents a different variable (e.g., solar, wind, demand). The
            index should be a DatetimeIndex with regular intervals.
        n_clusters: Number of clusters (typical periods) to create. Higher
            values mean more accuracy but less data reduction. Typical range:
            4-20 for energy system models.
        period_duration: Length of each period. Accepts an int/float in hours
            (e.g., 24 for daily, 168 for weekly) or a pandas Timedelta string
            (e.g., '24h', '1d', '1w').
        temporal_resolution: Time resolution of input data. Accepts a float in
            hours (e.g., 1.0 for hourly, 0.25 for 15-minute) or a pandas
            Timedelta string (e.g., '1h', '15min', '30min'). If not provided,
            inferred from the datetime index.
        cluster: Clustering configuration. If not provided, uses defaults:
            method "hierarchical" and representation "medoid".
        segments: Segmentation configuration for reducing temporal resolution
            within periods. If not provided, no segmentation is applied.
        extremes: Configuration for preserving extreme periods. If not provided,
            no extreme period handling is applied.
        weights: Per-column weights that influence all pipeline stages
            (clustering, segmentation, representation, rescaling). Higher weight
            means more influence on distance calculations, e.g.
            ``{"demand": 2.0, "solar": 1.0}``.
        preserve_column_means: Rescale typical periods so each column's weighted
            mean matches the original data's mean. Ensures total energy/load is
            preserved when weights represent occurrence counts.
        rescale_exclude_columns: Column names to exclude from rescaling when
            ``preserve_column_means`` is True. Useful for binary/indicator
            columns (0/1 values) that should not be rescaled. If None,
            all columns are rescaled.
        preserve_column_minmax: Make the typical periods contain each column's
            minimum and maximum of the whole series, for example the annual
            peak load. Applied last, after rescaling and segmentation, so it
            also holds when segments average neighbouring time steps. Each
            extreme is written into one time step or segment of a typical
            period whose member periods reach it, and the rest of that typical
            period is shifted so its integral, and with it the column mean,
            stays the same. Needs at least two segments per period. ``True``
            applies it to every column. A list of column names, e.g.
            ``["load", "temperature"]``, applies it to those columns only and
            leaves all others exactly as they are without the option; use this
            when only some columns need their peaks, since writing an extreme
            into a segment costs a column some of its distribution and of its
            co-occurrence with other columns.
        round_decimals: Round output values to this many decimal places. If not
            provided, no rounding is applied.
        numerical_tolerance: Tolerance for numerical precision issues. Controls
            when warnings are raised for aggregated values exceeding the original
            time series bounds. Increase this value to silence warnings caused by
            floating-point precision errors.

    Returns:
        An object containing the aggregated periods
        (``cluster_representatives``), the cluster assignment of each original
        period, the occurrence count per cluster (``cluster_counts``), accuracy
        metrics (RMSE, MAE), and a ``to_dict()`` method.

    Raises:
        ValueError: If input data is invalid or parameters are inconsistent.
        TypeError: If parameter types are incorrect.

    Examples:
        Basic usage with defaults:

        >>> import tsam
        >>> result = tsam.aggregate(df, n_clusters=8)
        >>> typical = result.cluster_representatives

        With custom clustering:

        >>> from tsam import aggregate, ClusterConfig
        >>> result = aggregate(
        ...     df,
        ...     n_clusters=8,
        ...     cluster=ClusterConfig(method="kmeans", representation="mean"),
        ... )

        With segmentation (reduce to 12 timesteps per period):

        >>> from tsam import aggregate, SegmentConfig
        >>> result = aggregate(
        ...     df,
        ...     n_clusters=8,
        ...     segments=SegmentConfig(n_segments=12),
        ... )

        Preserving peak demand periods:

        >>> from tsam import aggregate, ExtremeConfig
        >>> result = aggregate(
        ...     df,
        ...     n_clusters=8,
        ...     extremes=ExtremeConfig(max_value=["demand"]),
        ... )

        Transferring assignments to new data:

        >>> result1 = aggregate(df_wind, n_clusters=8)
        >>> result2 = result1.clustering.apply(df_all)

    Note:
        See ``ClusterConfig``, ``SegmentConfig``, ``ExtremeConfig``, and
        ``AggregationResult`` for related configuration and result objects.
    """
    # Validate input
    if not isinstance(data, pd.DataFrame):
        raise TypeError(f"data must be a pandas DataFrame, got {type(data).__name__}")

    if not isinstance(n_clusters, int) or n_clusters < 1:
        raise ValueError(f"n_clusters must be a positive integer, got {n_clusters}")

    # Parse duration parameters to hours
    period_duration = parse_duration_hours(period_duration, "period_duration")
    if period_duration <= 0:
        raise ValueError(f"period_duration must be positive, got {period_duration}")

    temporal_resolution = (
        parse_duration_hours(temporal_resolution, "temporal_resolution")
        if temporal_resolution is not None
        else None
    )
    if temporal_resolution is not None and temporal_resolution <= 0:
        raise ValueError(
            f"temporal_resolution must be positive, got {temporal_resolution}"
        )

    # Apply defaults
    if cluster is None:
        cluster = ClusterConfig()

    preserve_column_minmax = resolve_minmax_columns(
        preserve_column_minmax, data.columns
    )

    # Compute n_timesteps_per_period
    if temporal_resolution is not None:
        resolution = temporal_resolution
    else:
        # Infer resolution from data index
        if isinstance(data.index, pd.DatetimeIndex) and len(data.index) > 1:
            resolution = (data.index[1] - data.index[0]).total_seconds() / 3600
        else:
            resolution = 1.0  # Default to hourly

    timesteps_per_period = period_duration / resolution
    n_timesteps_per_period = round(timesteps_per_period)
    if abs(timesteps_per_period - n_timesteps_per_period) > 1e-9 * max(
        1.0, timesteps_per_period
    ):
        raise ValueError(
            "The combination of period_duration and temporal_resolution "
            "does not result in an integer number of time steps per period"
        )
    n_timesteps_per_period = int(n_timesteps_per_period)

    # Validate segments against data
    if segments is not None:
        if segments.n_segments > n_timesteps_per_period:
            raise ValueError(
                f"n_segments ({segments.n_segments}) cannot exceed "
                f"timesteps per period ({n_timesteps_per_period})"
            )
        seg_rep = segments.representation
        if isinstance(seg_rep, Distribution) and (
            seg_rep.reference_attribute is not None
            or (
                seg_rep.concurrency is not None and seg_rep.concurrency != "independent"
            )
        ):
            raise ValueError(
                "concurrency / reference_attribute are not supported for segment "
                "representations: each segment collapses to a single value per "
                "attribute (one time step), so there is no within-period time "
                "axis left to order. Set them on the cluster representation "
                "instead — the ordering is applied before segmentation."
            )

        # A min/max pinned by the cluster representation sits on single time
        # steps, and the segment mean averages it away again. Say so rather
        # than return typical periods that silently lack the values.
        cluster_rep = cluster.get_representation()
        pins_minmax = cluster_rep == "distribution_minmax" or (
            isinstance(cluster_rep, Distribution) and cluster_rep.preserve_minmax
        )
        segments_keep_minmax = (
            isinstance(seg_rep, Distribution)
            and seg_rep.scope == "global"
            and seg_rep.preserve_minmax
        )
        if (
            pins_minmax
            and not preserve_column_minmax
            and not segments_keep_minmax
            and segments.n_segments < n_timesteps_per_period
        ):
            warnings.warn(
                "The cluster representation preserves min/max values, but "
                "segmentation averages neighbouring time steps and does not "
                "keep them. Pass preserve_column_minmax=True to keep each "
                "column's minimum and maximum of the whole series in the "
                "segmented typical periods.",
                UserWarning,
                stacklevel=2,
            )

    # Validate extreme columns exist in data
    if extremes is not None:
        all_extreme_cols = (
            extremes.max_value
            + extremes.min_value
            + extremes.max_period
            + extremes.min_period
        )
        missing = set(all_extreme_cols) - set(data.columns)
        if missing:
            raise ValueError(f"Extreme period columns not found in data: {missing}")

    # Validate and normalize weights (a pipeline input, not part of ClusterConfig)
    validated_weights = validate_weights(data.columns, weights)

    # Build pipeline config
    cfg = PipelineConfig(
        n_clusters=n_clusters,
        n_timesteps_per_period=n_timesteps_per_period,
        cluster=cluster,
        weights=validated_weights,
        extremes=extremes if extremes and extremes.has_extremes() else None,
        segments=segments,
        rescale_cluster_periods=preserve_column_means,
        rescale_exclude_columns=rescale_exclude_columns,
        preserve_column_minmax=preserve_column_minmax,
        round_decimals=round_decimals,
        numerical_tolerance=numerical_tolerance,
        temporal_resolution=temporal_resolution,
    )

    result = run_pipeline(data=data, cfg=cfg)

    return _build_aggregation_result(result, is_transferred=False)


def _build_aggregation_result(
    result: PipelineResult,
    is_transferred: bool,
) -> AggregationResult:
    """Convert PipelineResult to the user-facing AggregationResult."""
    # Rename index levels
    cluster_representatives = result.typical_periods.rename_axis(
        index={"PeriodNum": "cluster", "TimeStep": "timestep"}
    )

    # Build rescale deviations DataFrame
    if result.rescale_deviations:
        rescale_deviations = pd.DataFrame.from_dict(
            result.rescale_deviations, orient="index"
        )
        rescale_deviations.index.name = "column"
    else:
        rescale_deviations = pd.DataFrame(
            columns=["deviation_pct", "converged", "iterations"]
        )

    # Get segment_durations from ClusteringResult
    segment_durations = result.clustering_result.segment_durations

    return AggregationResult(
        cluster_representatives=cluster_representatives,
        cluster_counts=result.cluster_counts,
        n_timesteps_per_period=result.n_timesteps_per_period,
        segment_durations=segment_durations,
        clustering_duration=result.clustering_duration,
        clustering=result.clustering_result,
        is_transferred=is_transferred,
        _original_data=result.original_data,
        _reconstructed_data=result.reconstructed_data,
        _norm_values=result._norm_values,
        _normalized_predicted=result._normalized_predicted,
        _rescale_deviations=rescale_deviations,
        _segmented_df=result.segmented_df,
        _weights=result.clustering_result.weights,
    )


def unstack_to_periods(
    data: pd.DataFrame,
    period_duration: int | float | str = 24,
) -> pd.DataFrame:
    """Reshape time series data into period structure for visualization.

    Transforms a flat time series into a DataFrame with periods as rows and
    timesteps as a MultiIndex level, suitable for creating heatmaps with plotly.

    Args:
        data: Time series data with datetime index.
        period_duration: Length of each period. Accepts an int/float in hours
            (e.g., 24 for daily, 168 for weekly) or a pandas Timedelta string
            (e.g., '24h', '1d', '1w').

    Returns:
        Reshaped data with shape (n_periods, n_timesteps_per_period) for each
        column. Suitable for ``px.imshow(result["column"].values.T)`` to create
        heatmaps.

    Examples:
        >>> import tsam
        >>> import plotly.express as px
        >>>
        >>> # Reshape data for heatmap visualization
        >>> unstacked = tsam.unstack_to_periods(df, period_duration=24)
        >>>
        >>> # Create heatmap with plotly
        >>> px.imshow(
        ...     unstacked["Load"].values.T,
        ...     labels={"x": "Day", "y": "Hour", "color": "Load"},
        ...     title="Load Heatmap"
        ... )
    """
    period_hours = parse_duration_hours(period_duration, "period_duration")

    # Infer timestep resolution from data index
    timestep_hours = 1.0  # Default to hourly
    if isinstance(data.index, pd.DatetimeIndex) and len(data.index) > 1:
        timestep_hours = (data.index[1] - data.index[0]).total_seconds() / 3600

    # Calculate timesteps per period
    timesteps_per_period = round(period_hours / timestep_hours)
    if timesteps_per_period < 1:
        raise ValueError(
            f"period_duration ({period_hours}h) is smaller than "
            f"data timestep resolution ({timestep_hours}h)"
        )

    from tsam.pipeline.periods import unstack_to_periods as _unstack

    profiles = _unstack(data.copy(), timesteps_per_period)
    return cast("pd.DataFrame", profiles.profiles_dataframe)
