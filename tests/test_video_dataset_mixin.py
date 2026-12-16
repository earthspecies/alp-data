"""Tests for `VideoDatasetMixin`, using an example video dataset whose rows are not decoded."""

import logging
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from alp_data import Dataset, DatasetConfig, DatasetInfo, VideoDatasetMixin
from alp_data.backends import BackendType
from alp_data.transforms.video_sample import SplitClipConfig

# Two 2 s videos: one at 30 fps, which 10 fps divides, and one at 25 fps, which it doesn't
VIDEO_PATHS = ["a.mp4", "b.mp4"]
NATIVE_FPS = [30.0, 25.0]


class ExampleVideoDataset(VideoDatasetMixin, Dataset):
    """A video dataset whose `_process` returns the row without decoding the video."""

    info = DatasetInfo(
        name="example_video_dataset",
        owner="test",
        split_paths={"train": "set by the `train_split` fixture"},
        version="0.1.0",
        description="Example video dataset for testing VideoDatasetMixin.",
        sources=["test"],
        license="CC0",
    )

    def __init__(
        self,
        split: str = "train",
        frames_per_second: float | None = None,
        backend: BackendType = "pandas",
    ) -> None:
        self._validate_frames_per_second(frames_per_second)
        super().__init__(backend=backend)
        self.split = split
        self.frames_per_second = frames_per_second
        self._data = None
        self._load()

    def _load(self) -> None:
        data = self._backend_class.from_csv(self.info.split_paths[self.split])
        self._data = self._prepare_video_table(data)

    @classmethod
    def from_config(cls, dataset_config: DatasetConfig) -> tuple["ExampleVideoDataset", dict]:
        raise NotImplementedError

    def _process(self, row: dict[str, Any]) -> dict[str, Any]:
        return dict(row)


def _write_table(path: Path, video_paths: list[str], native_fps: list[float]) -> None:
    """Write a table of 2 s videos at their native frame rate."""
    pd.DataFrame(
        {
            "video_path": video_paths,
            "start_frame": 0,
            "end_frame": [round(2 * f) for f in native_fps],
            "frame_stride": 1,
            "native_fps": native_fps,
            "sampled_fps": native_fps,
        }
    ).to_csv(path, index=False)


@pytest.fixture
def train_split(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the example dataset's "train" split at a table of `VIDEO_PATHS`.

    Returns
    -------
    Path
        The table's path, so tests can rewrite it.
    """
    csv_path = tmp_path / "train.csv"
    _write_table(csv_path, VIDEO_PATHS, NATIVE_FPS)
    monkeypatch.setitem(ExampleVideoDataset.info.split_paths, "train", str(csv_path))
    return csv_path


def _column(ds: ExampleVideoDataset, name: str) -> list[Any]:
    return [row[name] for row in ds]


# -- _prepare_video_table ----------------------------------------------------------


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_no_frame_rate_keeps_native_rate(train_split: Path, backend: BackendType) -> None:
    """Test if the table keeps stride 1 and `sampled_fps` = `native_fps` without a frame rate."""
    ds = ExampleVideoDataset(backend=backend)
    assert _column(ds, "frame_stride") == [1, 1]
    assert _column(ds, "sampled_fps") == NATIVE_FPS


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_frame_rate_sets_stride_and_sampled_fps(train_split: Path, backend: BackendType) -> None:
    """Test if `frame_stride` and `sampled_fps` are set from `native_fps` and the frame rate."""
    ds = ExampleVideoDataset(frames_per_second=10, backend=backend)
    # 25 / 10 rounds to stride 2 (banker's rounding), sampling at 12.5 fps
    assert _column(ds, "frame_stride") == [3, 2]
    assert _column(ds, "sampled_fps") == [10.0, 12.5]
    assert _column(ds, "native_fps") == NATIVE_FPS


@pytest.mark.parametrize(
    "frames_per_second, expected",
    [
        (5, []),
        (
            10,
            ["frames_per_second=10 does not divide native_fps=25; sampling at 12.5 fps (stride 2)"],
        ),
        (
            60,
            [
                "frames_per_second=60 does not divide native_fps=25; sampling at 25 fps (stride 1)",
                "frames_per_second=60 does not divide native_fps=30; sampling at 30 fps (stride 1)",
            ],
        ),
    ],
)
def test_frame_rate_warns_for_each_off_target_rate(
    train_split: Path,
    caplog: pytest.LogCaptureFixture,
    frames_per_second: float,
    expected: list[str],
) -> None:
    """Test if one warning is logged for each native rate that the frame rate doesn't divide."""
    with caplog.at_level(logging.WARNING, logger="alp_data"):
        ExampleVideoDataset(frames_per_second=frames_per_second)
    assert [r.getMessage() for r in caplog.records] == expected


def test_frame_rate_warns_once_for_float_noise(
    train_split: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Test if native rates that differ only by float noise give a single warning."""
    _write_table(train_split, ["a.mp4"] * 3, [29.999999999999996, 30.0, 30.000000000000004])
    with caplog.at_level(logging.WARNING, logger="alp_data"):
        ExampleVideoDataset(frames_per_second=7)
    assert [r.getMessage() for r in caplog.records] == [
        "frames_per_second=7 does not divide native_fps=30; sampling at 7.5 fps (stride 4)"
    ]


@pytest.mark.parametrize("frames_per_second", [None, 10])
def test_invalid_table_is_rejected(train_split: Path, frames_per_second: float | None) -> None:
    """Test if a table with a non-positive `native_fps` raises, with or without a frame rate."""
    _write_table(train_split, VIDEO_PATHS, [30.0, 0.0])
    with pytest.raises(ValueError, match="native_fps must be > 0"):
        ExampleVideoDataset(frames_per_second=frames_per_second)


# -- Inherited Dataset methods --------------------------------------------------


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_len_getitem_iter(train_split: Path, backend: BackendType) -> None:
    """Test if `__len__`, `__getitem__` and `__iter__` read the loaded table."""
    ds = ExampleVideoDataset(backend=backend)
    assert len(ds) == 2
    assert ds.available_splits == ["train"]
    assert ds[0]["video_path"] == "a.mp4"
    assert ds[-1]["video_path"] == "b.mp4"
    assert _column(ds, "video_path") == VIDEO_PATHS


@pytest.mark.parametrize("idx", [2, -3])
def test_getitem_out_of_range(train_split: Path, idx: int) -> None:
    """Test if indices outside `[-len, len)` raise `IndexError`."""
    ds = ExampleVideoDataset()
    with pytest.raises(IndexError):
        ds[idx]


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_inherited_methods_follow_transformations(train_split: Path, backend: BackendType) -> None:
    """Test if the inherited methods read the table that transformations replace `_data` with."""
    ds = ExampleVideoDataset(backend=backend)
    ds.apply_transformations([SplitClipConfig(type="split_clip", clip_length=4)])
    # 60 frames give 15 clips of 4 frames and 50 frames give 12, dropping the last 2 frames
    assert len(ds) == 27
    assert ds.columns == list(ds._data.columns)
    assert _column(ds, "video_path") == ["a.mp4"] * 15 + ["b.mp4"] * 12
    assert (ds[0]["start_frame"], ds[0]["end_frame"]) == (0, 4)
    assert (ds[-1]["start_frame"], ds[-1]["end_frame"]) == (44, 48)
