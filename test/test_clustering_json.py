"""Tests for the on-disk layout of ClusteringResult.to_json()."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from conftest import TESTDATA_CSV
from tsam import ClusteringResult, SegmentConfig, aggregate
from tsam.commons import dumps_compact_json


@pytest.fixture(scope="module")
def sample_data() -> pd.DataFrame:
    return pd.read_csv(TESTDATA_CSV, index_col=0, parse_dates=True)


@pytest.fixture(scope="module")
def segmented_clustering(sample_data) -> ClusteringResult:
    result = aggregate(sample_data, n_clusters=8, segments=SegmentConfig(n_segments=6))
    return result.clustering


class TestDumpsCompactJson:
    def test_output_is_valid_json(self):
        obj = {"a": [1, 2, 3], "b": {"c": [[1, 2], [3, 4]], "d": "x"}, "e": []}
        assert json.loads(dumps_compact_json(obj)) == obj

    def test_scalar_arrays_inline(self):
        text = dumps_compact_json({"a": [1, 2, 3]})
        assert text == '{\n  "a": [1, 2, 3]\n}\n'

    def test_nested_arrays_one_row_per_line(self):
        text = dumps_compact_json({"a": [[1, 2], [3, 4]]})
        assert text == '{\n  "a": [\n    [1, 2],\n    [3, 4]\n  ]\n}\n'

    def test_long_arrays_wrap_at_width(self):
        obj = {"a": list(range(1000))}
        text = dumps_compact_json(obj, width=88)
        assert json.loads(text) == obj
        assert max(len(line) for line in text.splitlines()) <= 88
        assert len(text.splitlines()) < 70


class TestClusteringJsonLayout:
    def test_file_is_short(self, segmented_clustering, tmp_path):
        """A year of daily periods must not take one line per number."""
        path = tmp_path / "clustering.json"
        segmented_clustering.to_json(str(path))
        lines = path.read_text().splitlines()
        assert len(lines) < 80
        assert max(len(line) for line in lines) <= 88

    def test_segment_assignments_not_written_when_derivable(self, segmented_clustering):
        data = segmented_clustering.to_dict()
        assert "segment_assignments" not in data
        assert "segment_durations" in data

    def test_segment_assignments_rebuilt_on_load(self, segmented_clustering, tmp_path):
        path = tmp_path / "clustering.json"
        segmented_clustering.to_json(str(path))
        loaded = ClusteringResult.from_json(str(path))
        assert loaded.segment_assignments == segmented_clustering.segment_assignments
        assert loaded.segment_durations == segmented_clustering.segment_durations

    def test_old_files_with_segment_assignments_still_load(self, segmented_clustering):
        data = segmented_clustering.to_dict()
        data["segment_assignments"] = [
            list(s) for s in segmented_clustering.segment_assignments
        ]
        loaded = ClusteringResult.from_dict(data)
        assert loaded.segment_assignments == segmented_clustering.segment_assignments

    def test_non_derivable_segment_assignments_are_kept(self):
        clustering = ClusteringResult(
            period_duration=4.0,
            cluster_assignments=(0, 0),
            n_timesteps_per_period=4,
            segment_assignments=((1, 1, 0, 0),),
            segment_durations=((2, 2),),
        )
        data = clustering.to_dict()
        assert data["segment_assignments"] == [[1, 1, 0, 0]]
        loaded = ClusteringResult.from_dict(data)
        assert loaded.segment_assignments == clustering.segment_assignments

    def test_irregular_time_index_roundtrip(self, sample_data, tmp_path):
        """A gap in the data is stored as a few runs, not one line per timestamp."""
        data = sample_data.drop(sample_data.index[[100, 101]])
        result = aggregate(data, n_clusters=4)
        path = tmp_path / "clustering.json"
        result.clustering.to_json(str(path))
        assert len(path.read_text().splitlines()) < 80
        loaded = ClusteringResult.from_json(str(path))
        pd.testing.assert_index_equal(loaded.time_index, data.index, exact=False)
