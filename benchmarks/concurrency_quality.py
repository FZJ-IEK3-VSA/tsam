#!/usr/bin/env python
"""Compare the ordering strategies of the distribution representation.

Every ``Distribution(concurrency=...)`` strategy keeps each column's duration
curve; they differ in which values of different columns share a time step and
in how the resulting typical periods move over time. This script aggregates the
shared example datasets with every strategy and reports the competing error
axes side by side, so a strategy is judged on what a downstream model sees
rather than on one number:

- ``rmse_duration``: per-column duration-curve fit (weighted, normalised).
- ``corr_err`` / ``rank_corr_err``: Frobenius error of the Pearson / Spearman
  correlation matrices (``result.concurrency``).
- ``pair_duration``: duration-curve error of every pairwise sum and difference
  of the columns (root mean square over the pairs).
- ``resid_duration`` / ``resid_peak``: duration-curve error and peak error of a
  residual load, load minus solar minus wind on range-normalised columns.
- ``rmse``: time step by time step error (weighted, normalised).
- ``ramp_ratio``: mean absolute step inside periods, aggregated over original
  (1.0 means the typical periods change as fast as the real ones).
- ``lag1``: correlation between neighbouring time steps inside periods.
- ``min_err`` / ``max_err``: how far the aggregated series misses a column's
  minimum / maximum, largest value over the columns.
- ``integral_err``: largest relative deviation of a column mean. A period length
  that does not divide the series leaves a small value here in every variant,
  because the last period is padded.

All errors are relative to the range of the column or combination; lower is
better except ``ramp_ratio`` and ``lag1``, where closer to the original is
better. Besides the ordering strategies the table carries four baselines:
``Distribution(scope="global")``, the plain ``mean`` and ``medoid``
representations, and ``minmax per period``: the ``correlation`` ordering with
every cluster's min/max pinned and, when segmented, a global-scope distribution
as segment representation, which was the only way to keep min/max through
segmentation before ``preserve_column_minmax``.

``--preserve-minmax`` runs every variant with ``preserve_column_minmax=True``;
compare its ``min_err``, ``max_err`` and ``rmse_duration`` against a run without
it and against the ``minmax per period`` row. ``--minmax-columns Load T`` keeps
min/max only for the columns whose name ends that way; ``min_err`` and
``max_err`` then cover those columns only, while the other axes still cover all
columns and show what the selection spares the rest.

Usage:
    python benchmarks/concurrency_quality.py
    python benchmarks/concurrency_quality.py --datasets testdata --clusters 8 16
    python benchmarks/concurrency_quality.py --no-rescale --csv results.csv
    python benchmarks/concurrency_quality.py --periods 24 --segments 6 12 --preserve-minmax
    python benchmarks/concurrency_quality.py --periods 24 --segments 6 --minmax-columns Load T
"""

from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from tsam import ClusterConfig, Distribution, SegmentConfig, aggregate
from tsam.algorithms.concurrency import CONCURRENCY_METHODS
from tsam.metrics import chronology_statistics, combination_accuracy

ROOT = Path(__file__).resolve().parent.parent

# name -> (csv path, column used by the "reference" strategy,
#          column-name suffixes entering the residual load with their sign)
DATASETS: dict[str, tuple[Path, str, dict[str, float]]] = {
    "testdata": (
        ROOT / "docs" / "data" / "testdata.csv",
        "Load",
        {"Load": 1.0, "GHI": -1.0, "Wind": -1.0},
    ),
    "wide": (
        ROOT / "test" / "data" / "wide.csv",
        "DE_Load",
        {"Load": 1.0, "GHI": -1.0, "Wind": -1.0},
    ),
}

METRICS = [
    "rmse_duration",
    "corr_err",
    "rank_corr_err",
    "pair_duration",
    "resid_duration",
    "resid_peak",
    "rmse",
    "ramp_ratio",
    "lag1",
    "min_err",
    "max_err",
    "integral_err",
    "seconds",
]


def _residual_load(data: pd.DataFrame, signs: dict[str, float]) -> dict[str, float]:
    """Load minus solar minus wind, each column divided by its own range."""
    spans = data.max() - data.min()
    weights: dict[str, float] = {}
    for column in data.columns:
        for suffix, sign in signs.items():
            if str(column).endswith(suffix) and spans[column] > 0:
                weights[column] = sign / spans[column]
    return weights


def _variants(reference: str) -> dict[str, tuple[object, object]]:
    """Cluster and segment representation of every variant to compare.

    Every ordering strategy plus the baselines; all but one use the default
    ``mean`` segments.
    """
    variants: dict[str, tuple[object, object]] = {}
    for method in CONCURRENCY_METHODS:
        kwargs = {"reference_attribute": reference} if method == "reference" else {}
        variants[method] = (Distribution(concurrency=method, **kwargs), "mean")
    variants["global scope"] = (Distribution(scope="global"), "mean")
    variants["mean repr."] = ("mean", "mean")
    variants["medoid repr."] = ("medoid", "mean")
    variants["minmax per period"] = (
        Distribution(concurrency="correlation", preserve_minmax=True),
        Distribution(scope="global", preserve_minmax=True),
    )
    return variants


def _score(
    result, residual: dict[str, float], minmax_columns: list[str] | None = None
) -> dict[str, float]:
    original, reconstructed = result.original, result.reconstructed
    pairs = combination_accuracy(original, reconstructed)
    resid = combination_accuracy(original, reconstructed, {"residual": residual})
    chrono = chronology_statistics(
        {"original": original, "aggregated": reconstructed},
        n_timesteps_per_period=result.n_timesteps_per_period,
    )
    ramps = chrono.xs("mean_abs_ramp", axis=1, level="statistic")
    lag1 = chrono.xs("lag1_autocorrelation", axis=1, level="statistic")
    moving = ramps.loc["original"] > 0
    spans = (original.max() - original.min()).replace(0, np.nan)
    checked = list(original.columns) if minmax_columns is None else minmax_columns
    min_miss = (reconstructed.min() - original.min()).abs() / spans
    max_miss = (reconstructed.max() - original.max()).abs() / spans
    return {
        "min_err": float(min_miss[checked].max()),
        "max_err": float(max_miss[checked].max()),
        "integral_err": float(
            (reconstructed.mean() / original.mean().replace(0, np.nan) - 1).abs().max()
        ),
        "rmse_duration": float(result.accuracy.weighted_rmse_duration),
        "corr_err": result.concurrency.correlation_error,
        "rank_corr_err": result.concurrency.rank_correlation_error,
        "pair_duration": float(np.sqrt((pairs["rmse_duration"] ** 2).mean())),
        "resid_duration": float(resid.loc["residual", "rmse_duration"]),
        "resid_peak": float(resid.loc["residual", "peak_error"]),
        "rmse": float(result.accuracy.weighted_rmse),
        "ramp_ratio": float(
            (ramps.loc["aggregated"][moving] / ramps.loc["original"][moving]).mean()
        ),
        "lag1": float(lag1.loc["aggregated"].mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare the ordering strategies of the distribution representation"
    )
    parser.add_argument(
        "--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS)
    )
    parser.add_argument("--clusters", nargs="+", type=int, default=[4, 8, 16, 32])
    parser.add_argument(
        "--periods",
        nargs="+",
        type=int,
        default=[24, 168],
        help="Period lengths in hours (default: 24 168)",
    )
    parser.add_argument(
        "--method",
        default="hierarchical",
        help="Clustering method (default: hierarchical, which is deterministic)",
    )
    parser.add_argument(
        "--no-segments",
        action="store_true",
        help="Skip the segmented runs (one segment per four time steps)",
    )
    parser.add_argument(
        "--segments",
        nargs="+",
        type=int,
        help="Segment counts to run instead of one segment per four time steps",
    )
    parser.add_argument(
        "--preserve-minmax",
        action="store_true",
        help="Run with preserve_column_minmax=True",
    )
    parser.add_argument(
        "--minmax-columns",
        nargs="+",
        metavar="SUFFIX",
        help="Keep min/max only for columns whose name ends with one of these",
    )
    parser.add_argument(
        "--no-rescale",
        action="store_true",
        help="Run with preserve_column_means=False",
    )
    parser.add_argument("--csv", type=Path, help="Also write all rows to this file")
    args = parser.parse_args()

    rows = []
    for name in args.datasets:
        path, reference, signs = DATASETS[name]
        data = pd.read_csv(path, index_col=0, parse_dates=True)
        residual = _residual_load(data, signs)
        minmax_columns = (
            [
                column
                for column in data.columns
                if str(column).endswith(tuple(args.minmax_columns))
            ]
            if args.minmax_columns
            else None
        )
        for period in args.periods:
            segment_options: list[int | None] = [None]
            if not args.no_segments:
                segment_options += args.segments or [period // 4]
            for n_segments in segment_options:
                for n_clusters in args.clusters:
                    for label, (representation, segment_representation) in _variants(
                        reference
                    ).items():
                        segments = (
                            None
                            if n_segments is None
                            else SegmentConfig(
                                n_segments=n_segments,
                                representation=segment_representation,
                            )
                        )
                        start = time.perf_counter()
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            result = aggregate(
                                data,
                                n_clusters=n_clusters,
                                period_duration=period,
                                cluster=ClusterConfig(
                                    method=args.method,
                                    representation=representation,
                                ),
                                segments=segments,
                                preserve_column_means=not args.no_rescale,
                                preserve_column_minmax=(
                                    minmax_columns or args.preserve_minmax
                                ),
                            )
                        seconds = time.perf_counter() - start
                        rows.append(
                            {
                                "dataset": name,
                                "period_h": period,
                                "segments": n_segments or 0,
                                "n_clusters": n_clusters,
                                "variant": label,
                                **_score(result, residual, minmax_columns),
                                "seconds": seconds,
                            }
                        )

    table = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", lambda value: f"{value:8.4f}")
    order = list(dict.fromkeys(table["variant"]))
    for (name, period, n_segments), block in table.groupby(
        ["dataset", "period_h", "segments"], sort=False
    ):
        title = f"{name}, {period} h periods, " + (
            f"{n_segments} segments" if n_segments else "no segmentation"
        )
        print(f"\n=== {title}: mean over cluster counts {args.clusters} ===")
        print(block.groupby("variant")[METRICS].mean().loc[order].to_string())

    if args.csv is not None:
        table.to_csv(args.csv, index=False)
        print(f"\nAll {len(table)} rows written to {args.csv}")


if __name__ == "__main__":
    main()
