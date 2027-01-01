import os
import time
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn import preprocessing

from conftest import TESTDATA_CSV
from tsam import ClusterConfig, aggregate


@pytest.mark.filterwarnings("ignore::RuntimeWarning:threadpoolctl")
@pytest.mark.filterwarnings(
    "ignore:KMeans is known to have a memory leak on Windows with MKL.*:UserWarning"
)
def test_samemean():
    raw = pd.read_csv(TESTDATA_CSV, index_col=0)
    # get all columns as floats to avoid warning
    for col in raw.columns:
        raw[col] = raw[col].astype(float)

    starttime = time.time()

    # Silence warning on machines that cannot detect their physical cpu cores
    os.environ["OMP_NUM_THREADS"] = "1"
    aggregation = aggregate(
        raw,
        n_clusters=8,
        period_duration=24,
        cluster=ClusterConfig(method="kmeans", scale_by_column_means=True),
    )

    print("Clustering took " + str(time.time() - starttime))

    # test if the normalized time series all have the same mean. The normalization
    # mirrors what scale_by_column_means=True does internally: min-max scale each
    # column, then divide by its mean so every column ends up with the same mean.
    min_max_scaler = preprocessing.MinMaxScaler()
    normalized = pd.DataFrame(
        min_max_scaler.fit_transform(raw),
        columns=raw.columns,
        index=raw.index,
    )
    normalized /= normalized.mean()
    means = normalized.mean().values
    np.testing.assert_allclose(means, np.array([means[0]] * len(means)), rtol=1e-5)

    # repredict the original data
    rearangedData = aggregation.reconstructed

    # test if the mean fits the mean of the raw time series --> should always hold for k-means independent from sameMean True or False
    np.testing.assert_array_almost_equal(
        raw.mean(), rearangedData[raw.columns].mean(), decimal=4
    )


def test_scale_by_column_means_constant_column() -> None:
    """A constant column must not produce NaN under scale_by_column_means=True."""
    idx = pd.date_range("2025-01-01", periods=96, freq="h")
    df = pd.DataFrame(
        {
            "load": np.tile(np.linspace(10.0, 50.0, 24), 4),
            "flat": np.full(96, 5.0),
        },
        index=idx,
    )
    res = aggregate(
        df,
        n_clusters=2,
        period_duration=24,
        cluster=ClusterConfig(scale_by_column_means=True),
    )
    np.testing.assert_allclose(res.reconstructed["flat"].to_numpy(), 5.0)
    assert not res.reconstructed.isna().any().any()


@pytest.mark.parametrize(
    ("name", "values"),
    [
        (
            "offset_positive",
            np.concatenate(
                [
                    np.linspace(100.0, 110.0, 24),
                    np.linspace(101.0, 109.0, 24),
                    np.linspace(100.0, 104.0, 24),
                    np.linspace(106.0, 110.0, 24),
                ]
            ),
        ),
        (
            "negative_mean",
            np.concatenate(
                [
                    np.linspace(-20.0, 5.0, 24),
                    np.linspace(-18.0, 2.0, 24),
                    np.linspace(-15.0, 0.0, 24),
                    np.linspace(-12.0, 4.0, 24),
                ]
            ),
        ),
        (
            "zero_mean",
            np.concatenate(
                [
                    np.linspace(-10.0, 10.0, 24),
                    np.linspace(-8.0, 8.0, 24),
                    np.linspace(-5.0, 5.0, 24),
                    np.linspace(-10.0, 10.0, 24),
                ]
            ),
        ),
    ],
)
def test_scale_by_column_means_rescale_bounds(name: str, values: np.ndarray) -> None:
    """Rescaling with scale_by_column_means=True must preserve means and stay within
    original column bounds for offset, negative-mean, and zero-mean columns."""
    idx = pd.date_range("2025-01-01", periods=len(values), freq="h")
    df = pd.DataFrame(
        {
            name: values,
            "pv": np.tile(np.linspace(0.0, 1.0, 24), 4),
        },
        index=idx,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = aggregate(
            df,
            n_clusters=2,
            period_duration=24,
            cluster=ClusterConfig(scale_by_column_means=True),
            preserve_column_means=True,
        )
    assert not [w for w in caught if issubclass(w.category, UserWarning)]
    rec = res.reconstructed[name]
    assert np.isfinite(rec).all()
    assert rec.min() >= df[name].min() - 1e-9
    assert rec.max() <= df[name].max() + 1e-9
    np.testing.assert_allclose(rec.mean(), df[name].mean(), atol=1e-6)
    # Offset/shifted signals must not be artificially flat-topped near their mean
    assert rec.max() - rec.min() > 0.5 * (df[name].max() - df[name].min())


if __name__ == "__main__":
    test_samemean()
