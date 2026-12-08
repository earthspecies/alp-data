"""Tests for the OpenWhistle datasets.

Until the data is in the public bucket, run with
`ALP_DATA_HOME=gs://esp-data-ingestion`. To recompute the `EXPECTED` values
below after an intentional data change, run this file as a script from the
repo root and paste what it prints::

    ALP_DATA_HOME=gs://esp-data-ingestion PYTHONPATH=. \
        uv run python tests/unittests/datasets_tests/test_openwhistle.py
"""

import random

import numpy as np
import pytest

from alp_data import Dataset, DatasetConfig
from alp_data.datasets import (
    OpenWhistleClassification,
    OpenWhistleDetection,
    OpenWhistlePretraining,
)
from alp_data.utils import create_hash

DETECTION_WHISTLE_TYPES = [
    "NSW_1",
    "SW_Dana",
    "SW_Luna",
    "SW_Nana",
    "SW_Neo",
    "SW_Nikita",
    "SW_Yosefa",
]
BALANCED_WHISTLE_TYPES = ["NSW_1", "SW_Luna", "SW_Nana", "SW_Neo", "SW_Nikita", "SW_Yosefa"]
UNBALANCED_WHISTLE_TYPES = sorted(BALANCED_WHISTLE_TYPES + ["NSW_2", "NSW_3", "SW_Dana", "SW_Shy"])

# (class, registered name, split used for the snapshot, expected columns, all splits)
CASES = {
    "classification": (
        OpenWhistleClassification,
        "openwhistle_classification",
        "balanced_train",
        ["audio_path", "whistle_type"],
        [f"{v}_{s}" for v in ("balanced", "unbalanced") for s in ("train", "validation", "test")],
    ),
    "detection": (
        OpenWhistleDetection,
        "openwhistle_detection",
        "train",
        ["audio_path", "binary_label", "whistle_type"],
        ["train", "validation", "test"],
    ),
    "pretraining": (
        OpenWhistlePretraining,
        "openwhistle_pretraining",
        "validation",
        ["audio_path"],
        ["train", "validation"],
    ),
}

NATIVE_SAMPLE_RATE = {"classification": 44100, "detection": 96000, "pretraining": 96000}

# Snapshot of the split named in CASES: (length, first item audio sha256, annotations sha256)
EXPECTED = {
    "classification": (
        2100,
        "bae47798c3a624016e52d88613b638331b6d1a40f5fad4e7af632d604f61a384",
        "1375aee0564650acdc107d228d94204d9bc6469952185d138096006c2c567a5b",
    ),
    "detection": (
        3920,
        "efb6eb7fd426e8f56dab6e23e05e3044163df717eaf01dca05a96ee8a98d254a",
        "349999f58f5e60967690a878b5c108cbe37ce7c24aa27bd867d2920ce8b027c8",
    ),
    "pretraining": (
        3370,
        "0a9f9b3750ba93d77a0dec6f311d27edef051814706fc565451c761ad8879c1d",
        "4699877d02810c6f7f7ce46177335884e0e0c0ce1689e3a06cbcf9f595845eaf",
    ),
}

EXPECTED_SPLIT_LENGTHS = {
    "classification": {
        "balanced_train": 2100,
        "balanced_validation": 450,
        "balanced_test": 450,
        "unbalanced_train": 5848,
        "unbalanced_validation": 1253,
        "unbalanced_test": 1253,
    },
    "detection": {"train": 3920, "validation": 840, "test": 840},
}


def create_dataset_hashes(ds: Dataset) -> tuple[int, str, str]:
    """Compute the snapshot of a dataset split.

    Parameters
    ----------
    ds : Dataset
        A loaded, non-streaming dataset.

    Returns
    -------
    tuple[int, str, str]
        The length, the first item's audio hash and the annotations hash.
    """
    first_audio_hash = create_hash(next(iter(ds))["audio"].tobytes())
    df = ds._data.unwrap.sort_index(axis=0).sort_index(axis=1)
    annotations_hash = create_hash(df.to_csv(index=True).encode("utf-8"))
    return len(ds), first_audio_hash, annotations_hash


@pytest.fixture(scope="module", params=list(CASES))
def snapshot_ds(request: pytest.FixtureRequest) -> tuple[str, Dataset]:
    """Load the snapshot split of each subset once, with the pandas backend.

    Returns
    -------
    tuple[str, Dataset]
        The subset name and the loaded dataset.
    """
    subset = request.param
    cls, _, split, _, _ = CASES[subset]
    return subset, cls(split=split, streaming=False, backend="pandas")


@pytest.mark.parametrize("subset", CASES)
def test_dataset_integrity(subset: str) -> None:
    """Test the dataset snapshot."""
    if None in EXPECTED[subset]:
        pytest.skip("Hash values not yet computed. Run this file as a script first.")
    cls, _, split, _, _ = CASES[subset]
    ds = cls(split=split, streaming=False, backend="pandas")
    assert create_dataset_hashes(ds) == EXPECTED[subset]


def test_columns_and_splits(snapshot_ds: tuple[str, Dataset]) -> None:
    """Test the columns and available_splits properties."""
    subset, ds = snapshot_ds
    _, _, _, columns, splits = CASES[subset]
    assert ds.columns == columns
    assert ds.available_splits == splits


def test_schema(snapshot_ds: tuple[str, Dataset]) -> None:
    """Test that every column is a string column with no missing values."""
    _, ds = snapshot_ds
    df = ds._data.unwrap
    for col in ds.columns:
        assert df[col].dtype == object, f"{col} should be str"
        assert df[col].notna().all(), f"{col} has missing values"
        assert (df[col] != "").all(), f"{col} has empty values"


def test_str(snapshot_ds: tuple[str, Dataset]) -> None:
    """Test the string representation."""
    subset, ds = snapshot_ds
    _, name, split, _, _ = CASES[subset]
    text = str(ds)
    for expected in (name, ds.info.version, split, ds.info.license, "Available splits"):
        assert expected in text


@pytest.mark.parametrize(
    ("subset", "split"),
    [(subset, split) for subset, lengths in EXPECTED_SPLIT_LENGTHS.items() for split in lengths],
)
def test_split_lengths(subset: str, split: str) -> None:
    """Test the length of every labelled split."""
    ds = CASES[subset][0](split=split, streaming=False, backend="pandas")
    assert len(ds) == EXPECTED_SPLIT_LENGTHS[subset][split]


@pytest.mark.parametrize("subset", CASES)
def test_len_streaming_raises(subset: str) -> None:
    """Test that len() raises NotImplementedError in streaming mode."""
    cls, _, split, _, _ = CASES[subset]
    ds = cls(split=split, streaming=True, backend="polars")
    with pytest.raises(NotImplementedError):
        len(ds)


@pytest.mark.parametrize("subset", CASES)
def test_construction_from_config(subset: str) -> None:
    """Test the from_config class method."""
    cls, name, split, _, _ = CASES[subset]
    config = DatasetConfig.model_validate(
        {"dataset_name": name, "split": split, "streaming": True, "backend": "pandas"}
    )
    ds, metadata = cls.from_config(config)
    assert isinstance(ds, cls)
    assert metadata == {}


def test_transforms_in_from_config() -> None:
    """Test construction with transforms in from_config."""
    config = DatasetConfig.model_validate(
        {
            "dataset_name": "openwhistle_classification",
            "split": "balanced_validation",
            "streaming": False,
            "backend": "pandas",
            "transformations": [
                {
                    "type": "label_from_feature",
                    "feature": "whistle_type",
                    "output_feature": "target",
                }
            ],
        }
    )
    ds, metadata = OpenWhistleClassification.from_config(config)
    assert "label_from_feature" in metadata
    assert "target" in ds.columns


def test_output_take_and_give() -> None:
    """Test that output_take_and_give selects and renames the output keys."""
    ds = OpenWhistleClassification(
        split="balanced_validation",
        output_take_and_give={"audio": "x", "whistle_type": "y"},
        streaming=False,
        backend="pandas",
    )
    item = ds[0]
    assert set(item) == {"x", "y"}
    assert item["y"] in BALANCED_WHISTLE_TYPES


@pytest.mark.parametrize("subset", CASES)
def test_split_lookup_error(subset: str) -> None:
    """Test that an invalid split raises a LookupError."""
    with pytest.raises(LookupError):
        CASES[subset][0](split="invalid_split", streaming=False, backend="pandas")


@pytest.mark.parametrize("subset", CASES)
def test_streaming_iter(subset: str) -> None:
    """Test iteration in streaming mode, at native and resampled rates."""
    cls, _, split, columns, _ = CASES[subset]
    for sample_rate, expected in ((None, NATIVE_SAMPLE_RATE[subset]), (16000, 16000)):
        ds = cls(split=split, sample_rate=sample_rate, streaming=True, backend="polars")
        sample = next(iter(ds))
        assert sample["sample_rate"] == expected
        assert sample["audio"].ndim == 1
        assert sample["audio"].dtype == np.float32
        for col in columns:
            assert col in sample


@pytest.mark.parametrize("subset", ["classification", "detection"])
def test_backends_agree(subset: str) -> None:
    """Test that the pandas and polars backends return the same first item."""
    cls, _, split, columns, _ = CASES[subset]
    items = [
        cls(split=split, streaming=False, backend=backend)[0] for backend in ("pandas", "polars")
    ]
    for col in columns:
        assert items[0][col] == items[1][col]
    assert np.array_equal(items[0]["audio"], items[1]["audio"])


def test_get_available_labels_classification() -> None:
    """Test get_available_labels for both classification versions."""
    balanced = OpenWhistleClassification(split="balanced_train", streaming=False, backend="pandas")
    unbalanced = OpenWhistleClassification(
        split="unbalanced_train", streaming=False, backend="pandas"
    )
    assert balanced.annotation_columns == ["whistle_type"]
    assert balanced.get_available_labels() == BALANCED_WHISTLE_TYPES
    assert balanced.get_available_labels("whistle_type") == BALANCED_WHISTLE_TYPES
    assert unbalanced.get_available_labels() == UNBALANCED_WHISTLE_TYPES
    with pytest.raises(ValueError):
        balanced.get_available_labels("audio_path")


def test_get_available_labels_detection() -> None:
    """Test get_available_labels for both detection label columns."""
    ds = OpenWhistleDetection(split="validation", streaming=False, backend="pandas")
    assert ds.annotation_columns == ["whistle_type", "binary_label"]
    assert ds.get_available_labels() == sorted([*DETECTION_WHISTLE_TYPES, "noise"])
    assert ds.get_available_labels("binary_label") == ["noise", "whistle"]


def test_pretraining_has_no_labels() -> None:
    """Test that the unlabelled subset exposes no label API."""
    assert not hasattr(OpenWhistlePretraining, "annotation_columns")
    assert not hasattr(OpenWhistlePretraining, "get_available_labels")


def test_detection_labels_consistent() -> None:
    """Test that binary_label agrees with whistle_type and classes are balanced."""
    ds = OpenWhistleDetection(split="validation", streaming=False, backend="pandas")
    df = ds._data.unwrap
    assert set(df["binary_label"]) == {"whistle", "noise"}
    assert ((df["binary_label"] == "noise") == (df["whistle_type"] == "noise")).all()
    counts = df["whistle_type"].value_counts()
    assert counts["noise"] == len(df) // 2
    per_type = len(df) // 2 // len(DETECTION_WHISTLE_TYPES)
    assert all(counts[t] == per_type for t in DETECTION_WHISTLE_TYPES)


def test_classification_splits_disjoint() -> None:
    """Test that no clip is shared between splits of the same version."""
    for version in ("balanced", "unbalanced"):
        paths = [
            set(
                OpenWhistleClassification(
                    split=f"{version}_{split}", streaming=False, backend="pandas"
                )._data.unwrap["audio_path"]
            )
            for split in ("train", "validation", "test")
        ]
        assert not (paths[0] & paths[1] or paths[0] & paths[2] or paths[1] & paths[2])


@pytest.mark.parametrize("subset", ["classification", "detection"])
def test_random_samples(subset: str) -> None:
    """Test random samples from the dataset via __getitem__."""
    cls, _, split, _, _ = CASES[subset]
    ds = cls(split=split, streaming=False, backend="pandas")
    rng = random.Random(40)
    for idx in [rng.randrange(len(ds)) for _ in range(3)]:
        audio = ds[idx]["audio"]
        assert len(audio) >= 10, f"[{idx}] audio too short (length={len(audio)})"
        assert not np.any(np.isnan(audio)), f"[{idx}] audio contains NaN values"
        assert not np.all(audio == 0), f"[{idx}] audio is all zeros"


if __name__ == "__main__":
    # For manual hash computation
    for subset_name, (dataset_cls, _, snapshot_split, _, _) in CASES.items():
        dataset = dataset_cls(split=snapshot_split, streaming=False, backend="pandas")
        print(f'    "{subset_name}": {create_dataset_hashes(dataset)},')
