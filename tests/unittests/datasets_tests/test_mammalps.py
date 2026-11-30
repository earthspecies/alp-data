"""Test suite for the MammAlps camera-trap video dataset."""

import hashlib
import json
import logging
import random
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alp_data import DatasetConfig
from alp_data.datasets import MammAlps
from alp_data.datasets.mammalps import MammAlpsConfig
from alp_data.io import exists

# Local sample: 2 s, 30 fps, 64x48 clip, see tests/test_read_video.py
SAMPLE_VIDEO = Path("tests/samples/video.mp4").resolve()
LOCAL_SPLIT = "local-test"
CSV_COLUMNS = [
    "split",
    "video_path",
    "segmap_path",
    "audio_path",
    "start_s",
    "end_s",
    "activity",
    "actions",
    "species",
    "num_frames",
    "duration_seconds",
    "average_fps",
    "width",
    "height",
]
CLIP_COLUMNS = ["start_frame", "end_frame", "frame_stride", "native_fps", "sampled_fps"]

# --- Dataset snapshot (GCS) ---
# To regenerate:
#   from alp_data.datasets import MammAlps
#   for s in MammAlps.info.split_paths: print(s, len(MammAlps(split=s)))
EXPECTED_LEN = {
    "benchmark-1-all": 6135,
    "benchmark-1-train": 4205,
    "benchmark-1-val": 686,
    "benchmark-1-test": 1244,
}

# To regenerate:
#   import hashlib
#   from alp_data.datasets import MammAlps
#   video = MammAlps(split="benchmark-1-train", backend="pandas")[0]["video"]
#   print(hashlib.sha256(np.ascontiguousarray(video).tobytes()).hexdigest())
EXPECTED_FIRST_ITEM_VIDEO_SHA256 = (
    "5807ef673d8d62165c7be4635811bd949c198fbc3548c11a30ba6e49e5204e4f"
)

# Computed from the table at `gs://esp-data-ingestion/mammalps/v0.1.0/benchmark_1/metadata/train.csv`,
# which has the full set of columns and hasn't been copied to `DATA_HOME` yet. Until it
# is, `test_reference_item_metadata_stability` fails against `DATA_HOME`.
# To regenerate:
#   import hashlib, json
#   from alp_data.datasets import MammAlps
#   row = MammAlps(split="benchmark-1-train", backend="pandas")._data[0]
#   print(hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest())
EXPECTED_FIRST_ITEM_METADATA_SHA256 = (
    "0e178f7c734b3c6660a54430e40c84229c98b994794de55e371bc0d5451eb217"
)


def _write_split(path: Path, video_paths: list[str]) -> None:
    rows = [
        {
            "split": "train",
            "video_path": video_path,
            "segmap_path": "",
            "audio_path": "",
            "start_s": 0.0,
            "end_s": 2.0,
            "activity": "foraging",
            "actions": "grazing;none",
            "species": "red_deer",
            "num_frames": 60,
            "duration_seconds": 2.0,
            "average_fps": 30.0,
            "width": 64,
            "height": 48,
            # Columns added by `mammalps_frame_info.py`
            "start_frame": 0,
            "end_frame": 60,
            "native_fps": 30.0,
            "frame_stride": 1,
            "sampled_fps": 30.0,
        }
        for video_path in video_paths
    ]
    pd.DataFrame(rows, columns=CSV_COLUMNS + CLIP_COLUMNS).to_csv(path, index=False)


@pytest.fixture
def local_split(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Register a 3-row split whose clips all point at the local sample video.

    The default `data_root` is pointed at the sample's directory, so the split's
    relative `video_path`s resolve locally.

    Returns
    -------
    str
        The name of the registered split.
    """
    monkeypatch.setattr("alp_data.datasets.mammalps._ROOT", str(SAMPLE_VIDEO.parent))
    csv_path = tmp_path / "local.csv"
    _write_split(csv_path, [SAMPLE_VIDEO.name] * 3)
    monkeypatch.setitem(MammAlps.info.split_paths, LOCAL_SPLIT, str(csv_path))
    return LOCAL_SPLIT


# -- Local tests (no network) -------------------------------------------------


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_default_clip_columns(local_split: str, backend: str) -> None:
    """Test if, without `frames_per_second`, the clip columns are loaded as stored."""
    ds = MammAlps(split=local_split, backend=backend)
    assert set(CSV_COLUMNS + CLIP_COLUMNS) <= set(ds.columns)

    row = ds._data[0]
    assert row["start_frame"] == 0
    assert row["end_frame"] == 60
    assert row["frame_stride"] == 1
    assert row["native_fps"] == 30.0
    assert row["sampled_fps"] == 30.0


@pytest.mark.parametrize("backend", ["pandas", "polars"])
@pytest.mark.parametrize(
    "frames_per_second, stride, fps, n_frames",
    [(10, 3, 10.0, 20), (7, 4, 7.5, 15), (60, 1, 30.0, 60)],
)
def test_frames_per_second_sets_stride(
    local_split: str,
    backend: str,
    frames_per_second: float,
    stride: int,
    fps: float,
    n_frames: int,
) -> None:
    """Test if `frames_per_second` sets each row's stride and effective fps."""
    ds = MammAlps(split=local_split, frames_per_second=frames_per_second, backend=backend)
    row = ds._data[0]
    assert row["frame_stride"] == stride
    assert row["sampled_fps"] == fps
    assert row["native_fps"] == 30.0
    assert ds[0]["video"].shape[0] == n_frames


@pytest.mark.parametrize("frames_per_second, warns", [(10, False), (7, True), (60, True)])
def test_frames_per_second_rounding_warns(
    local_split: str,
    caplog: pytest.LogCaptureFixture,
    frames_per_second: float,
    warns: bool,
) -> None:
    """Test if a warning is logged only when `frames_per_second` does not divide `native_fps`."""
    with caplog.at_level(logging.WARNING, logger="alp_data"):
        MammAlps(split=local_split, frames_per_second=frames_per_second)
    warnings = [r for r in caplog.records if "does not divide" in r.getMessage()]
    assert len(warnings) == int(warns)


def test_frames_per_second_rounding_warns_once_per_rate(
    local_split: str, caplog: pytest.LogCaptureFixture
) -> None:
    """Test if native rates that differ only by float noise give a single warning."""
    csv_path = MammAlps.info.split_paths[local_split]
    df = pd.read_csv(csv_path)
    df["native_fps"] = [29.999999999999996, 30.0, 30.000000000000004]
    df.to_csv(csv_path, index=False)
    with caplog.at_level(logging.WARNING, logger="alp_data"):
        MammAlps(split=local_split, frames_per_second=7)
    warnings = [r.getMessage() for r in caplog.records if "does not divide" in r.getMessage()]
    assert warnings == [
        "frames_per_second=7 does not divide native_fps=30; sampling at 7.5 fps (stride 4)"
    ]


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_invalid_table_raises(local_split: str, backend: str) -> None:
    """Test if loading a split whose table fails `validate_video_table` raises."""
    csv_path = MammAlps.info.split_paths[local_split]
    df = pd.read_csv(csv_path)
    df.loc[1, "start_frame"] = 60
    df.to_csv(csv_path, index=False)
    with pytest.raises(ValueError, match="row 1: need 0 <= start_frame < end_frame"):
        MammAlps(split=local_split, backend=backend)


@pytest.mark.parametrize("frames_per_second", [0, -1.0, True, "10"])
def test_invalid_frames_per_second(local_split: str, frames_per_second: object) -> None:
    with pytest.raises(ValueError, match="frames_per_second"):
        MammAlps(split=local_split, frames_per_second=frames_per_second)


def test_load_from_config_frames_per_second(local_split: str) -> None:
    cfg = DatasetConfig(dataset_name="mammalps", split=local_split, frames_per_second=10)
    ds, _ = MammAlps.from_config(cfg)
    assert ds._data[0]["frame_stride"] == 3


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_getitem(local_split: str, backend: str) -> None:
    ds = MammAlps(split=local_split, backend=backend)
    item = ds[0]
    assert isinstance(item["video"], np.ndarray)
    assert item["video"].shape == (60, 3, 48, 64)
    assert item["video"].dtype == np.uint8
    assert item["species"] == "red_deer"


def test_length_and_iteration(local_split: str) -> None:
    ds = MammAlps(split=local_split)
    assert len(ds) == 3
    items = list(ds)
    assert len(items) == 3
    assert all(item["video"].shape == (60, 3, 48, 64) for item in items)


def test_index_error_handling(local_split: str) -> None:
    ds = MammAlps(split=local_split)
    with pytest.raises(IndexError):
        ds[len(ds)]


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_edited_clip_columns_are_respected(local_split: str, backend: str) -> None:
    """Test if edited clip columns select the decoded frames, as transforms do."""
    ds = MammAlps(split=local_split, backend=backend)
    full = ds[0]["video"]

    ds._data = ds._data.add_column("start_frame", [10, 0, 50])
    ds._data = ds._data.add_column("end_frame", [20, 60, 60])
    ds._data = ds._data.add_column("frame_stride", [1, 3, 5])

    np.testing.assert_array_equal(ds[0]["video"], full[10:20])
    np.testing.assert_array_equal(ds[1]["video"], full[0:60:3])
    np.testing.assert_array_equal(ds[2]["video"], full[50:60:5])


def test_output_take_and_give(local_split: str) -> None:
    ds = MammAlps(split=local_split, output_take_and_give={"video": "frames", "species": "label"})
    item = ds[0]
    assert set(item) == {"frames", "label"}
    assert item["frames"].shape == (60, 3, 48, 64)
    assert item["label"] == "red_deer"


def test_data_root_handling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test if video paths are resolved relative to a local mirror passed as `data_root`."""
    relative = "mammalps/v0.1.0/benchmark_1/clips/clip_c0.mp4"
    mirror = tmp_path / "mirror"
    (mirror / relative).parent.mkdir(parents=True)
    shutil.copy(SAMPLE_VIDEO, mirror / relative)

    csv_path = tmp_path / "remote.csv"
    _write_split(csv_path, [relative])
    monkeypatch.setitem(MammAlps.info.split_paths, LOCAL_SPLIT, str(csv_path))

    ds = MammAlps(split=LOCAL_SPLIT, data_root=str(mirror))
    assert ds[0]["video"].shape == (60, 3, 48, 64)


def test_invalid_split() -> None:
    with pytest.raises(LookupError, match="Invalid split"):
        MammAlps(split="nonexistent")


def test_load_from_config(local_split: str) -> None:
    cfg = DatasetConfig(dataset_name="mammalps", split=local_split, backend="pandas")
    ds, meta = MammAlps.from_config(cfg)
    assert isinstance(ds, MammAlps)
    assert meta == {}
    assert len(ds) == 3


def test_from_config_with_transformations(local_split: str) -> None:
    """Test if a `MammAlpsConfig` with transformations loads and labels samples."""
    cfg = MammAlpsConfig(
        split=local_split,
        frames_per_second=10,
        transformations=[
            {
                "type": "label_from_feature",
                "feature": "species",
                "output_feature": "label",
            }
        ],
    )
    ds, metadata = MammAlps.from_config(cfg)

    assert isinstance(ds, MammAlps)
    assert metadata
    assert "label" in ds.columns

    sample = ds[0]
    assert sample["species"] == "red_deer"
    assert sample["label"] == 0
    assert sample["video"].shape[0] == 20


def test_load_from_config_streaming_unsupported(local_split: str) -> None:
    cfg = DatasetConfig(dataset_name="mammalps", split=local_split, streaming=True)
    with pytest.raises(ValueError, match="does not support streaming"):
        MammAlps.from_config(cfg)


def test_str_representation(local_split: str) -> None:
    text = str(MammAlps(split=local_split))
    assert "mammalps (v0.1.0)" in text
    assert "Rows: 3" in text
    assert "Sources: https://zenodo.org/records/15040900, " in text


# -- GCS tests ----------------------------------------------------------------


@pytest.fixture(scope="module")
def ds_val() -> MammAlps:
    return MammAlps(split="benchmark-1-val", backend="polars")


def test_info_property() -> None:
    assert MammAlps.info.name == "mammalps"
    assert MammAlps.info.version == "0.1.0"
    assert set(EXPECTED_LEN) <= set(MammAlps.info.split_paths)


@pytest.mark.parametrize("split", list(MammAlps.info.split_paths))
def test_available_splits_exist(split: str) -> None:
    """Test if every split's table exists at its path."""
    assert exists(MammAlps.info.split_paths[split])


@pytest.mark.parametrize("split", list(EXPECTED_LEN))
def test_length(split: str) -> None:
    assert len(MammAlps(split=split)) == EXPECTED_LEN[split]


def test_columns_property(ds_val: MammAlps) -> None:
    assert set(CSV_COLUMNS + CLIP_COLUMNS) <= set(ds_val.columns)


def test_check_video(ds_val: MammAlps) -> None:
    """Test if sampled clips decode to `num_frames` frames of 256x256 RGB."""
    rng = random.Random(42)
    for idx in rng.sample(range(len(ds_val)), 3):
        item = ds_val[idx]
        assert item["video"].shape == (item["num_frames"], 3, 256, 256)
        assert item["video"].dtype == np.uint8


def test_load_from_config_gcs() -> None:
    cfg = DatasetConfig(dataset_name="mammalps", split="benchmark-1-val")
    ds, _ = MammAlps.from_config(cfg)
    assert len(ds) == EXPECTED_LEN["benchmark-1-val"]


def test_reference_item_stability() -> None:
    """Check that a canonical item (index 0 of the train split) is bitwise-stable.

    We hash the raw uint8 frame buffer. This catches changes to the split's order,
    the clip columns' defaults, the decoder's frame selection, or the files on GCS.
    Decoded bytes can depend on the FFmpeg build; if this fails for a legitimate
    reason, regenerate `EXPECTED_FIRST_ITEM_VIDEO_SHA256` (see top of file).
    """
    ds = MammAlps(split="benchmark-1-train", backend="pandas")
    item = ds[0]

    # Defensive checks, so a hash failure is easier to interpret
    assert "video" in item, "[0] missing 'video' key"
    video = item["video"]
    assert isinstance(video, np.ndarray), "[0] video is not a np.ndarray"
    assert video.dtype == np.uint8, f"[0] video dtype is {video.dtype}, expected uint8"
    assert video.shape == (item["num_frames"], 3, 256, 256)

    h = hashlib.sha256(np.ascontiguousarray(video).tobytes()).hexdigest()
    assert h == EXPECTED_FIRST_ITEM_VIDEO_SHA256, f"[0] video sha256 mismatch: {h}"


def test_reference_item_metadata_stability() -> None:
    """Check that the metadata of a canonical item (index 0 of the train split) is stable.

    We hash the row of the split table as sorted-key JSON. Unlike the video hash, this
    doesn't depend on the FFmpeg build, so it catches changes to the split's order, its
    columns or their values, and the clip columns' defaults. If this fails for a
    legitimate reason, regenerate `EXPECTED_FIRST_ITEM_METADATA_SHA256` (see top of file).
    """
    ds = MammAlps(split="benchmark-1-train", backend="pandas")
    row = ds._data[0]

    h = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
    assert h == EXPECTED_FIRST_ITEM_METADATA_SHA256, f"[0] metadata sha256 mismatch: {h}\n{row}"
