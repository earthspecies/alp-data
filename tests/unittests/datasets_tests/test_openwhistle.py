"""Tests for the OpenWhistle datasets.

Until the data is in the public bucket, run with
`ALP_DATA_HOME=gs://esp-data-ingestion`. To recompute the `EXPECTED` values
below, run this file as a script from the repo root with `PYTHONPATH=.` and
paste what it prints.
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

DETECTION_CLASSES = ["SW_Neo", "SW_Luna", "SW_Nikita", "SW_Nana", "SW_Yosefa", "SW_Dana", "NSW_1"]

# (class, registered name, split used for the snapshot, expected columns, all splits)
CASES = {
    "classification": (
        OpenWhistleClassification,
        "openwhistle_classification",
        "balanced_train",
        ["local_path", "label"],
        [f"{v}_{s}" for v in ("balanced", "unbalanced") for s in ("train", "validation", "test")],
    ),
    "detection": (
        OpenWhistleDetection,
        "openwhistle_detection",
        "train",
        ["local_path", "binary_label", *DETECTION_CLASSES],
        ["train", "validation", "test"],
    ),
    "pretraining": (
        OpenWhistlePretraining,
        "openwhistle_pretraining",
        "validation",
        ["local_path"],
        ["train", "validation"],
    ),
}

NATIVE_SAMPLE_RATE = {"classification": 44100, "detection": 96000, "pretraining": 96000}

# Snapshot of the split named in CASES: (length, first item audio sha256, annotations sha256)
EXPECTED = {
    "classification": (
        2100,
        "bae47798c3a624016e52d88613b638331b6d1a40f5fad4e7af632d604f61a384",
        "9eeae0e38d493ed3a29f40dd30f4a8ccf3ea40ba332d447fb7175c43ff336d52",
    ),
    "detection": (
        3920,
        "efb6eb7fd426e8f56dab6e23e05e3044163df717eaf01dca05a96ee8a98d254a",
        "b45d9799cfe10e5dc1ce2e6fba9cfc828e0033de7b0fae022afa018c225d92ac",
    ),
    "pretraining": (
        3370,
        "0a9f9b3750ba93d77a0dec6f311d27edef051814706fc565451c761ad8879c1d",
        "e3e2b04d2faccdf375862cd59781e8423ed6352c8966424e020495215adc6c06",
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


@pytest.mark.parametrize("subset", CASES)
def test_dataset_integrity(subset: str) -> None:
    """Test the dataset snapshot."""
    if None in EXPECTED[subset]:
        pytest.skip("Hash values not yet computed. Run this file as a script first.")
    cls, _, split, _, _ = CASES[subset]
    ds = cls(split=split, streaming=False, backend="pandas")
    assert create_dataset_hashes(ds) == EXPECTED[subset]


@pytest.mark.parametrize("subset", CASES)
def test_columns_and_splits(subset: str) -> None:
    """Test the columns and available_splits properties."""
    cls, _, split, columns, splits = CASES[subset]
    ds = cls(split=split, streaming=False, backend="pandas")
    assert ds.columns == columns
    assert ds.available_splits == splits


@pytest.mark.parametrize(
    ("subset", "split"),
    [(subset, split) for subset, lengths in EXPECTED_SPLIT_LENGTHS.items() for split in lengths],
)
def test_split_lengths(subset: str, split: str) -> None:
    """Test the length of every labelled split."""
    ds = CASES[subset][0](split=split, streaming=False, backend="pandas")
    assert len(ds) == EXPECTED_SPLIT_LENGTHS[subset][split]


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
                {"type": "label_from_feature", "feature": "label", "output_feature": "target"}
            ],
        }
    )
    ds, metadata = OpenWhistleClassification.from_config(config)
    assert "label_from_feature" in metadata
    assert "target" in ds.columns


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
        for col in columns:
            assert col in sample


def test_detection_labels_consistent() -> None:
    """Test that binary_label agrees with the per-class columns."""
    ds = OpenWhistleDetection(split="validation", streaming=False, backend="pandas")
    df = ds._data.unwrap
    has_whistle = df[DETECTION_CLASSES].sum(axis=1) > 0
    assert set(df["binary_label"]) == {"whistle", "noise"}
    assert ((df["binary_label"] == "whistle") == has_whistle).all()


def test_classification_splits_disjoint() -> None:
    """Test that no clip is shared between splits of the same version."""
    for version in ("balanced", "unbalanced"):
        paths = [
            set(
                OpenWhistleClassification(
                    split=f"{version}_{split}", streaming=False, backend="pandas"
                )._data.unwrap["local_path"]
            )
            for split in ("train", "validation", "test")
        ]
        assert not (paths[0] & paths[1] or paths[0] & paths[2] or paths[1] & paths[2])


@pytest.mark.parametrize("subset", ["classification", "detection"])
def test_random_samples(subset: str) -> None:
    """Test random samples from the dataset."""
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
