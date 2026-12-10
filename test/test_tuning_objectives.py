"""Tests for multi-axis ``objective`` scoring in ``tsam.tuning``."""

from __future__ import annotations

import pandas as pd
import pytest

from conftest import TESTDATA_CSV
from tsam import ClusterConfig, Distribution
from tsam.tuning import find_optimal_combination, find_pareto_front


@pytest.fixture(scope="module")
def short_testdata() -> pd.DataFrame:
    return pd.read_csv(TESTDATA_CSV, index_col=0, parse_dates=True).iloc[: 24 * 12]


@pytest.mark.parametrize(
    "objective", ["rmse", "rmse_duration", "correlation", "combined"]
)
def test_find_optimal_combination_supports_all_builtin_objectives(
    short_testdata: pd.DataFrame, objective: str
) -> None:
    cluster = ClusterConfig(
        method="hierarchical",
        representation=Distribution(concurrency="balanced", segment_aware=True),
    )
    tuned = find_optimal_combination(
        short_testdata,
        data_reduction=0.10,
        period_duration=24,
        cluster=cluster,
        objective=objective,  # type: ignore[arg-type]
        show_progress=False,
        save_all_results=True,
    )
    assert tuned.objective == objective
    assert tuned.score is not None
    assert tuned.n_clusters * tuned.n_segments <= int(len(short_testdata) * 0.10)
    if objective != "rmse":
        assert "score" in tuned.summary.columns
        assert "rmse_duration" in tuned.summary.columns
        assert "correlation_error" in tuned.summary.columns
        chosen = tuned.find_by_score(float(tuned.score) + 1e-9)
        assert chosen is not None


def test_combined_objective_reaches_zero_at_full_resolution_and_works_in_parallel(
    short_testdata: pd.DataFrame,
) -> None:
    tiny = short_testdata.iloc[: 12 * 6]
    pareto = find_pareto_front(
        tiny,
        period_duration=12,
        cluster=ClusterConfig(
            method="hierarchical",
            representation=Distribution(concurrency="balanced"),
        ),
        objective="combined",
        show_progress=False,
        n_jobs=2,
    )
    assert pareto.objective == "combined"
    assert pareto.history[-1]["score"] == pytest.approx(0.0, abs=1e-9)


def test_custom_callable_objective_and_validation(
    short_testdata: pd.DataFrame,
) -> None:
    def my_objective(result) -> float:
        return float(
            result.accuracy.weighted_rmse_duration
            + 0.1 * result.concurrency.correlation_error
        )

    tuned = find_optimal_combination(
        short_testdata,
        data_reduction=0.10,
        period_duration=24,
        cluster=ClusterConfig(
            method="hierarchical",
            representation=Distribution(concurrency="correlation"),
        ),
        objective=my_objective,
        show_progress=False,
    )
    assert tuned.objective == "my_objective"
    assert tuned.score == pytest.approx(my_objective(tuned.best_result))

    with pytest.raises(ValueError, match="Unknown tuning objective"):
        find_optimal_combination(
            short_testdata,
            data_reduction=0.10,
            objective="nope",  # type: ignore[arg-type]
            show_progress=False,
        )
    with pytest.raises(ValueError, match="parallel execution"):
        find_optimal_combination(
            short_testdata,
            data_reduction=0.10,
            objective=my_objective,
            n_jobs=2,
            show_progress=False,
        )
    with pytest.raises(TypeError, match="objective must be"):
        find_optimal_combination(
            short_testdata,
            data_reduction=0.10,
            objective=123,  # type: ignore[arg-type]
            show_progress=False,
        )
