"""Test suite for the Raincoast drone video dataset."""

import hashlib
import json
import math
import random
import shutil
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alp_data import DatasetConfig
from alp_data.datasets import RaincoastDrone
from alp_data.datasets.raincoast_drone import RaincoastDroneConfig
from alp_data.io import exists

# Local sample: 2 s, 30 fps, 64x48 clip, see tests/test_read_video.py
SAMPLE_VIDEO = Path("tests/samples/video.mp4").resolve()
LOCAL_SPLIT = "local-test"
CSV_COLUMNS = [
    "obs_id",
    "video_path",
    "mov_video_path",
    "srt_path",
    "flight",
    "date",
    "drone_correction",
    "split",
    "selection_table",
    "num_frames",
    "native_fps",
    "duration",
    "width",
    "height",
]
CLIP_COLUMNS = ["start_frame", "end_frame", "frame_stride", "sampled_fps"]
SELECTION_COLUMNS = [
    "start_time",
    "end_time",
    "type",
    "subject",
    "behavior",
    "other_individual",
    "separation_seen",
    "reunion_seen",
    "nursing_successful",
    "sharer_or_recipient",
    "orientation",
    "behavioral_category",
    "comment",
]
# As written by `raincoast_drone_by_video.py`: tab-separated, missing values as `NA`
SELECTION_TABLE = (
    "\t".join(SELECTION_COLUMNS)
    + "\n"
    + "0.5\t0.5\tpoint\tNA\tsynch_timestamp\tNA\tNA\tNA\tNA\tNA\tNA\t0Synch\tNA\n"
    + "0.0\t1.5\tstate\t42\tnursing\t17\tNA\tNA\tsuccess\tNA\tNA\tindiv_social\tstart | stop\n"
)
EMPTY_SELECTION_TABLE = "\t".join(SELECTION_COLUMNS) + "\n"

# --- Dataset snapshot (GCS) ---
# To regenerate:
#   from alp_data.datasets import RaincoastDrone
#   for s in RaincoastDrone.info.split_paths: print(s, len(RaincoastDrone(split=s)))
EXPECTED_LEN = {
    "all": 568,
    "train": 374,
    "val": 91,
    "test": 103,
}

# To regenerate:
#   import hashlib
#   from alp_data.datasets import RaincoastDrone
#   video = RaincoastDrone(split="train", backend="pandas")[0]["video"]
#   print(hashlib.sha256(np.ascontiguousarray(video).tobytes()).hexdigest())
EXPECTED_FIRST_ITEM_VIDEO_SHA256 = (
    "7a776fea06695938e45cb4a654f03c81cae2866df16322f00a5143e8a3c92d10"
)

# To regenerate:
#   import hashlib, json
#   from alp_data.datasets import RaincoastDrone
#   rows = [_normalize_row(r) for r in RaincoastDrone(split="train", backend="pandas")._data]
#   print(hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest())
EXPECTED_TRAIN_METADATA_SHA256 = (
    "45ac56dad66042fd1ad462fd7999674cb110340faa38867167682a889c191363"
)
# Floats are rounded before hashing, because CSV float parsing can differ in the last
# bit across pandas versions and builds
METADATA_FLOAT_DECIMALS = 9


def _normalize_row(row: dict) -> dict:
    """Round a row's floats to `METADATA_FLOAT_DECIMALS` and map NaN to `None`.

    Parameters
    ----------
    row : dict
        A row of the split table.

    Returns
    -------
    dict
        The row with normalized float values.
    """
    return {
        k: (None if math.isnan(v) else round(v, METADATA_FLOAT_DECIMALS))
        if isinstance(v, float)
        else v
        for k, v in row.items()
    }


def _write_split(
    path: Path, video_paths: list[str], selection_tables: list[str] | None = None
) -> None:
    if selection_tables is None:
        selection_tables = [SELECTION_TABLE] * len(video_paths)
    rows = [
        {
            "obs_id": "DJI_0001_F01_08242025_120000.MOV",
            "video_path": video_path,
            "mov_video_path": video_path,
            "srt_path": "",
            "flight": "F01",
            "date": "2025-08-24",
            "drone_correction": 3.0,
            "split": "train",
            "selection_table": selection_table,
            "num_frames": 60,
            "native_fps": 30.0,
            "duration": 2.0,
            "width": 64,
            "height": 48,
            "start_frame": 0,
            "end_frame": 60,
            "frame_stride": 1,
            "sampled_fps": 30.0,
        }
        for video_path, selection_table in zip(video_paths, selection_tables, strict=True)
    ]
    pd.DataFrame(rows, columns=CSV_COLUMNS + CLIP_COLUMNS).to_csv(path, index=False)


@pytest.fixture
def local_split(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Register a 3-row split whose clips all point at the local sample video.

    The default `data_root` is pointed at the sample's directory, so the split's
    relative `video_path`s resolve locally. The last row has an empty selection table.

    Returns
    -------
    str
        The name of the registered split.
    """
    monkeypatch.setattr("alp_data.datasets.raincoast_drone._ROOT", str(SAMPLE_VIDEO.parent))
    csv_path = tmp_path / "local.csv"
    _write_split(
        csv_path,
        [SAMPLE_VIDEO.name] * 3,
        [SELECTION_TABLE, SELECTION_TABLE, EMPTY_SELECTION_TABLE],
    )
    monkeypatch.setitem(RaincoastDrone.info.split_paths, LOCAL_SPLIT, str(csv_path))
    return LOCAL_SPLIT


# -- Local tests (no network) -------------------------------------------------


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_default_clip_columns(local_split: str, backend: str) -> None:
    """Test if, without `frames_per_second`, the clip columns are loaded as stored."""
    ds = RaincoastDrone(split=local_split, backend=backend)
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
    ds = RaincoastDrone(split=local_split, frames_per_second=frames_per_second, backend=backend)
    row = ds._data[0]
    assert row["frame_stride"] == stride
    assert row["sampled_fps"] == fps
    assert row["native_fps"] == 30.0
    assert ds[0]["video"].shape[0] == n_frames


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_invalid_table_raises(local_split: str, backend: str) -> None:
    """Test if loading a split whose table fails `validate_video_table` raises."""
    csv_path = RaincoastDrone.info.split_paths[local_split]
    df = pd.read_csv(csv_path)
    df.loc[1, "start_frame"] = 60
    df.to_csv(csv_path, index=False)
    with pytest.raises(ValueError, match="row 1: need 0 <= start_frame < end_frame"):
        RaincoastDrone(split=local_split, backend=backend)


@pytest.mark.parametrize("frames_per_second", [0, -1.0, True, "10"])
def test_invalid_frames_per_second(local_split: str, frames_per_second: object) -> None:
    with pytest.raises(ValueError, match="frames_per_second"):
        RaincoastDrone(split=local_split, frames_per_second=frames_per_second)


def test_load_from_config_frames_per_second(local_split: str) -> None:
    cfg = DatasetConfig(dataset_name="raincoast_drone", split=local_split, frames_per_second=10)
    ds, _ = RaincoastDrone.from_config(cfg)
    assert ds._data[0]["frame_stride"] == 3


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_getitem(local_split: str, backend: str) -> None:
    ds = RaincoastDrone(split=local_split, backend=backend)
    item = ds[0]
    assert isinstance(item["video"], np.ndarray)
    assert item["video"].shape == (60, 3, 48, 64)
    assert item["video"].dtype == np.uint8
    assert item["flight"] == "F01"
    assert isinstance(item["selection_table"], pd.DataFrame)


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_selection_table_parsing(local_split: str, backend: str) -> None:
    """Test if `selection_table` is parsed into a frame with `NA` as missing values."""
    table = RaincoastDrone(split=local_split, backend=backend)[0]["selection_table"]
    assert list(table.columns) == SELECTION_COLUMNS
    assert len(table) == 2

    point, state = table.iloc[0], table.iloc[1]
    assert point["type"] == "point"
    assert point["start_time"] == point["end_time"] == 0.5
    assert pd.isna(point["subject"])
    assert pd.isna(point["comment"])
    assert point["behavioral_category"] == "0Synch"

    assert state["type"] == "state"
    assert (state["start_time"], state["end_time"]) == (0.0, 1.5)
    assert state["behavior"] == "nursing"
    assert state["comment"] == "start | stop"


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_empty_selection_table(local_split: str, backend: str) -> None:
    """Test if a header-only selection table parses to an empty frame with all columns."""
    table = RaincoastDrone(split=local_split, backend=backend)[2]["selection_table"]
    assert table.empty
    assert list(table.columns) == SELECTION_COLUMNS


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_missing_srt_path_is_null(local_split: str, backend: str) -> None:
    """Test if an empty `srt_path` is read as a missing value."""
    row = RaincoastDrone(split=local_split, backend=backend)._data[0]
    assert row["srt_path"] is None or pd.isna(row["srt_path"])


def test_length_and_iteration(local_split: str) -> None:
    ds = RaincoastDrone(split=local_split)
    assert len(ds) == 3
    items = list(ds)
    assert len(items) == 3
    assert all(item["video"].shape == (60, 3, 48, 64) for item in items)


def test_index_error_handling(local_split: str) -> None:
    ds = RaincoastDrone(split=local_split)
    with pytest.raises(IndexError):
        ds[len(ds)]


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_edited_clip_columns_are_respected(local_split: str, backend: str) -> None:
    """Test if edited clip columns select the decoded frames, as transforms do."""
    ds = RaincoastDrone(split=local_split, backend=backend)
    full = ds[0]["video"]

    ds._data = ds._data.add_column("start_frame", [10, 0, 50])
    ds._data = ds._data.add_column("end_frame", [20, 60, 60])
    ds._data = ds._data.add_column("frame_stride", [1, 3, 5])

    np.testing.assert_array_equal(ds[0]["video"], full[10:20])
    np.testing.assert_array_equal(ds[1]["video"], full[0:60:3])
    np.testing.assert_array_equal(ds[2]["video"], full[50:60:5])


def test_output_take_and_give(local_split: str) -> None:
    ds = RaincoastDrone(
        split=local_split,
        output_take_and_give={"video": "frames", "selection_table": "annotations"},
    )
    item = ds[0]
    assert set(item) == {"frames", "annotations"}
    assert item["frames"].shape == (60, 3, 48, 64)
    assert isinstance(item["annotations"], pd.DataFrame)


def test_data_root_handling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test if video paths are resolved relative to a local mirror passed as `data_root`."""
    relative = "2025/raw/NRKW/2025-08-24/Encounter_01/Drone_video/F01/clip.LRF"
    mirror = tmp_path / "mirror"
    (mirror / relative).parent.mkdir(parents=True)
    shutil.copy(SAMPLE_VIDEO, mirror / relative)

    csv_path = tmp_path / "remote.csv"
    _write_split(csv_path, [relative])
    monkeypatch.setitem(RaincoastDrone.info.split_paths, LOCAL_SPLIT, str(csv_path))

    ds = RaincoastDrone(split=LOCAL_SPLIT, data_root=str(mirror))
    assert ds[0]["video"].shape == (60, 3, 48, 64)


def test_invalid_split() -> None:
    with pytest.raises(LookupError, match="Invalid split"):
        RaincoastDrone(split="nonexistent")


def test_load_from_config(local_split: str) -> None:
    cfg = DatasetConfig(dataset_name="raincoast_drone", split=local_split, backend="pandas")
    ds, meta = RaincoastDrone.from_config(cfg)
    assert isinstance(ds, RaincoastDrone)
    assert meta == {}
    assert len(ds) == 3


def test_from_config_with_transformations(local_split: str) -> None:
    """Test if a `RaincoastDroneConfig` with transformations loads and labels samples."""
    cfg = RaincoastDroneConfig(
        split=local_split,
        frames_per_second=10,
        transformations=[
            {
                "type": "label_from_feature",
                "feature": "flight",
                "output_feature": "label",
            }
        ],
    )
    ds, metadata = RaincoastDrone.from_config(cfg)

    assert isinstance(ds, RaincoastDrone)
    assert metadata
    assert "label" in ds.columns

    sample = ds[0]
    assert sample["flight"] == "F01"
    assert sample["label"] == 0
    assert sample["video"].shape[0] == 20


def test_load_from_config_streaming_unsupported(local_split: str) -> None:
    cfg = DatasetConfig(dataset_name="raincoast_drone", split=local_split, streaming=True)
    with pytest.raises(ValueError, match="does not support streaming"):
        RaincoastDrone.from_config(cfg)


def test_str_representation(local_split: str) -> None:
    text = str(RaincoastDrone(split=local_split))
    assert "raincoast_drone (v0.1.0)" in text
    assert "Rows: 3" in text
    assert "Sources: esp-raincoast" in text


# -- GCS tests ----------------------------------------------------------------

# Videos run up to ~24k frames, so GCS tests decode at most this many frames per clip
MAX_DECODED_FRAMES = 30


@pytest.fixture(scope="module")
def ds_val() -> RaincoastDrone:
    return RaincoastDrone(split="val", backend="polars")


def test_info_property() -> None:
    assert RaincoastDrone.info.name == "raincoast_drone"
    assert RaincoastDrone.info.version == "0.1.0"
    assert set(EXPECTED_LEN) <= set(RaincoastDrone.info.split_paths)


@pytest.mark.parametrize("split", list(RaincoastDrone.info.split_paths))
def test_available_splits_exist(split: str) -> None:
    """Test if every split's table exists at its path."""
    assert exists(RaincoastDrone.info.split_paths[split])


@pytest.mark.parametrize("split", list(EXPECTED_LEN))
def test_length(split: str) -> None:
    assert len(RaincoastDrone(split=split)) == EXPECTED_LEN[split]


def test_columns_property(ds_val: RaincoastDrone) -> None:
    assert set(CSV_COLUMNS + CLIP_COLUMNS) <= set(ds_val.columns)


def test_check_video(ds_val: RaincoastDrone) -> None:
    """Test if sampled clips decode to frames of the size given by `width` and `height`.

    Each clip's `end_frame` is capped at `MAX_DECODED_FRAMES` to keep decoding cheap.
    """
    rng = random.Random(42)
    indices = rng.sample(range(len(ds_val)), 3)
    end_frames = [min(int(n), MAX_DECODED_FRAMES) for n in ds_val._data.unwrap["num_frames"]]
    ds_val._data = ds_val._data.add_column("end_frame", end_frames)
    for idx in indices:
        item = ds_val[idx]
        n_frames = min(item["num_frames"], MAX_DECODED_FRAMES)
        assert item["video"].shape == (n_frames, 3, item["height"], item["width"])
        assert item["video"].dtype == np.uint8
        assert list(item["selection_table"].columns) == SELECTION_COLUMNS


def test_selection_tables_are_valid() -> None:
    """Test if every selection table parses and its times lie within its video."""
    ds = RaincoastDrone(split="all", backend="pandas")
    for row in ds._data:
        table = pd.read_csv(StringIO(row["selection_table"]), sep="\t")
        assert list(table.columns) == SELECTION_COLUMNS, row["video_path"]
        assert set(table["type"]) <= {"state", "point"}, row["video_path"]
        assert (table["start_time"] >= 0).all(), row["video_path"]
        assert (table["start_time"] <= table["end_time"]).all(), row["video_path"]
        assert (table["end_time"] <= round(row["duration"], 3)).all(), row["video_path"]
        points = table[table["type"] == "point"]
        assert (points["start_time"] == points["end_time"]).all(), row["video_path"]


def test_splits_are_disjoint() -> None:
    """Test if the train, val and test splits partition `all` by observation."""
    obs = {s: set(RaincoastDrone(split=s)._data.unwrap["obs_id"]) for s in ("train", "val", "test")}
    assert not obs["train"] & obs["val"]
    assert not obs["train"] & obs["test"]
    assert not obs["val"] & obs["test"]
    assert obs["train"] | obs["val"] | obs["test"] == set(
        RaincoastDrone(split="all")._data.unwrap["obs_id"]
    )


def test_load_from_config_gcs() -> None:
    cfg = DatasetConfig(dataset_name="raincoast_drone", split="val")
    ds, _ = RaincoastDrone.from_config(cfg)
    assert len(ds) == EXPECTED_LEN["val"]


def test_reference_item_stability() -> None:
    """Check that a canonical item (index 0 of the train split) is bitwise-stable.

    We hash the raw uint8 frame buffer. This catches changes to the split's order,
    the clip columns' defaults, the decoder's frame selection, or the files on GCS.
    Decoded bytes can depend on the FFmpeg build. If this fails for a legitimate
    reason, regenerate `EXPECTED_FIRST_ITEM_VIDEO_SHA256` (see top of file).
    """
    ds = RaincoastDrone(split="train", backend="pandas")
    item = ds[0]

    # Defensive checks, so a hash failure is easier to interpret
    assert "video" in item, "[0] missing 'video' key"
    video = item["video"]
    assert isinstance(video, np.ndarray), "[0] video is not a np.ndarray"
    assert video.dtype == np.uint8, f"[0] video dtype is {video.dtype}, expected uint8"
    assert video.shape == (item["num_frames"], 3, item["height"], item["width"])

    h = hashlib.sha256(np.ascontiguousarray(video).tobytes()).hexdigest()
    assert h == EXPECTED_FIRST_ITEM_VIDEO_SHA256, f"[0] video sha256 mismatch: {h}"


def test_metadata_table_stability() -> None:
    """Check that the metadata table of the train split is stable.

    We hash every row of the split table, in order, as sorted-key JSON. It catches changes
    to the split's rows or their order, its columns or their values (including the
    selection tables), and the clip columns' defaults. Floats are rounded first (see
    `_normalize_row`), so last-bit parsing differences between pandas versions and
    builds don't change the hash. If this fails for a legitimate
    reason, regenerate `EXPECTED_TRAIN_METADATA_SHA256` (see top of file).
    """
    ds = RaincoastDrone(split="train", backend="pandas")
    rows = [_normalize_row(row) for row in ds._data]
    assert len(rows) == EXPECTED_LEN["train"]

    h = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    assert h == EXPECTED_TRAIN_METADATA_SHA256, f"train metadata sha256 mismatch: {h}"
