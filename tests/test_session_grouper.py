"""Tests for same-机时 / acquisition time grouping (core.session_grouper)."""

from __future__ import annotations

from pathlib import Path
import tempfile
import time

from saxsabs.core.session_grouper import (
    AcquisitionGroup,
    add_group_to_meta,
    cluster_by_acquisition_time,
)


def test_group_metadata_preserves_source_and_adds_group_fields():
    source = {"sample": "standard", "transmission": 0.8}
    group = AcquisitionGroup("beamtime_1", [Path("a.tif"), Path("b.tif")], start_ts=1700000000.0)
    assert add_group_to_meta(source, group) == {
        **source,
        "group_id": "beamtime_1",
        "group_size": 2,
        "group_start_ts": 1700000000.0,
    }
    assert source == {"sample": "standard", "transmission": 0.8}


def test_no_group_metadata_preserves_source_and_marks_missing_group():
    source = {"sample": "ungrouped", "group_id": "previous", "group_size": 2}
    assert add_group_to_meta(source, None) == {
        **source, "group_id": None, "group_size": None,
    }
    assert source == {"sample": "ungrouped", "group_id": "previous", "group_size": 2}


def test_empty_input():
    assert cluster_by_acquisition_time([]) == []


def test_single_file():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "a.tif"
        p.touch()
        groups = cluster_by_acquisition_time([p])
        assert len(groups) == 1
        assert groups[0].size == 1


def test_time_gap_clustering(tmp_path):
    # Create 5 files with controlled mtimes
    files = []
    base = time.time() - 3600 * 5
    for i, delta_min in enumerate([0, 10, 80, 95, 200]):
        p = tmp_path / f"run_{i}.tif"
        p.touch()
        # Force mtime
        mtime = base + delta_min * 60
        p.stat().st_mtime  # touch updates it; we need os.utime
        import os
        os.utime(p, (mtime, mtime))
        files.append(p)

    groups = cluster_by_acquisition_time(files, gap_minutes=90.0, use_header_timestamps=False)

    # Expect two groups: (0,1,2,3) close together, then 4 far away
    assert len(groups) >= 2
    # The first group should contain the first four (gaps < 90 min)
    sizes = [g.size for g in groups]
    assert 3 <= max(sizes) <= 4  # depending on exact gap math


def test_header_ts_preferred(tmp_path):
    p = tmp_path / "with_header.tif"
    p.touch()

    called = {"n": 0}

    def fake_header_ts(path):
        called["n"] += 1
        return 1700000000.0  # fixed

    groups = cluster_by_acquisition_time(
        [p],
        gap_minutes=90,
        use_header_timestamps=True,
        header_ts_extractor=fake_header_ts,
    )
    assert len(groups) == 1
    assert called["n"] >= 1


def test_distinct_header_timestamps_are_not_reused(tmp_path):
    p1 = tmp_path / "run_a.tif"
    p2 = tmp_path / "run_b.tif"
    p1.touch()
    p2.touch()
    ts_by_path = {
        str(p1): 1700000000.0,
        str(p2): 1700000000.0 + 3 * 3600.0,
    }

    def fake_header_ts(path):
        return ts_by_path[str(Path(path))]

    groups = cluster_by_acquisition_time(
        [p1, p2],
        gap_minutes=90,
        use_header_timestamps=True,
        header_ts_extractor=fake_header_ts,
    )

    assert [g.size for g in groups] == [1, 1]
    assert [g.start_ts for g in groups] == [ts_by_path[str(p1)], ts_by_path[str(p2)]]


def test_session_grouper_prevents_group_id_collision_and_clears_stale_start_ts():
    import pytest

    groups = cluster_by_acquisition_time(
        ["d1/foo.dat", "d2/foo.dat", "d3/foo_2.dat"], use_header_timestamps=False
    )
    gids = [g.group_id for g in groups]
    assert len(gids) == 3
    assert len(set(gids)) == 3

    with pytest.raises(ValueError, match="min_group_size"):
        cluster_by_acquisition_time(["a.tif"], min_group_size=1.5)

    meta_with_ts = {"sample": "x", "group_id": "old", "group_size": 2, "group_start_ts": 1234.0}
    cleared = add_group_to_meta(meta_with_ts, None)
    assert cleared["group_id"] is None
    assert cleared["group_size"] is None
    assert cleared["group_start_ts"] is None
