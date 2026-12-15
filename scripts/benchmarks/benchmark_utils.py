"""Common utilities and functions for benchmarks.

This module provides shared functions and classes used across various benchmark scripts.
"""

import inspect
import json
import logging
import os
import time
import warnings
from pathlib import Path
from types import TracebackType

import matplotlib.pyplot as plt
import pandas
import torch
import yaml

from alp_data import Dataset, dataset_class_from_name, dataset_from_config
from alp_data.io.paths import PureGSPath, anypath


def set_logging_config() -> None:
    """Set up logging configuration for benchmark scripts."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


class Timer:
    def __init__(self, name: str = None, store: dict = None) -> None:
        self.name = name
        self.store = store
        self.start = None

    def __enter__(self) -> "Timer":
        self.start = (time.perf_counter(), time.process_time())
        return self

    def __exit__(self, exc_type: type, exc_value: Exception, traceback: TracebackType) -> None:
        duration = (time.perf_counter() - self.start[0], time.process_time() - self.start[1])
        if self.store is not None and self.name:
            self.store[self.name] = duration

    def elapsed(self) -> float:
        """Get the elapsed time since the timer was started.
        Returns
        -------
        float
            The elapsed time in seconds.
        Raises
        -------
        ValueError
            If the timer has not been started.
        """
        if self.start is None:
            raise ValueError("Timer has not been started. Use 'with Timer(...) as t:' to start it.")
        return (time.perf_counter() - self.start[0], time.process_time() - self.start[1])

    def reset(self) -> None:
        """Reset the timer to the current time."""
        self.start = (time.perf_counter(), time.process_time())


# Arguments that set the output rate of a dataset: audio sample rate or video frame rate
RATE_ARGS = ("sample_rate", "frames_per_second")


def _rate_columns(dataset_cls: type[Dataset], configured: dict) -> dict[str, object]:
    """Describe the sample rate and frame rate a dataset was built with.

    Parameters
    ----------
    dataset_cls : type[Dataset]
        The dataset class, used to check which of `RATE_ARGS` it accepts.
    configured : dict
        Values set for the dataset, e.g. the `dataset` block of a config. Missing or
        None values mean the dataset's native rate.

    Returns
    -------
    dict[str, object]
        One entry per name in `RATE_ARGS`: the configured value, "default" if the
        dataset accepts the argument but it is not set, or "n/a" if the dataset
        does not accept it.
    """
    accepted = inspect.signature(dataset_cls.__init__).parameters
    columns = {}
    for arg in RATE_ARGS:
        if arg not in accepted:
            columns[arg] = "n/a"
        elif configured.get(arg) is None:
            columns[arg] = "default"
        else:
            columns[arg] = configured[arg]
    return columns


def build_raw_dataset(config_path: Path, data_location: str, dataset_name: str) -> Dataset:
    """Build raw datasets without DataLoaders for direct iteration.

    Datasets are built without resampling by default: `sample_rate=None` and
    `frames_per_second=None` are passed to whichever of the two the dataset accepts.
    With a config, `data_root` falls back to the dataset's own root if the config
    leaves it out, and `transformations` is stored as a JSON string.

    Parameters
    ----------
    config_path : Path
        The run configuration containing dataset and model specifications.
    data_location : str
        The data location key in the config file (e.g., 'nfs' or 'bucket').
    dataset_name : str
        The name of the dataset to build if no config path is provided.

    Returns
    -------
    Dataset
        The raw dataset.

    Raises
    -------
    ValueError
        If both config_path and dataset_name are provided.

    """
    logger = logging.getLogger("dataset_builder")

    if config_path is not None and dataset_name is not None:
        raise ValueError("Cannot provide both config_path and dataset_name.")

    if config_path is not None:
        logger.info(f"Building dataset config from {config_path}")
        with config_path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)

        logger.info(
            f"Building dataset '{raw[data_location]['dataset']['dataset_name']}' from config'"
        )
        dataset, _ = dataset_from_config(config_path, key=data_location)
        raw = raw[data_location]["dataset"]
        raw["split_name"] = raw["split"]
        raw["split_config"] = "from_config"
        # delete raw["split"]
        del raw["split"]
        # sample_rate / frames_per_second might not be in the config if no resampling is desired
        raw.update(_rate_columns(type(dataset), raw))
        # data_root may be left to the dataset's default
        if raw.get("data_root") is None:
            raw["data_root"] = str(dataset.data_root)
        # Store transformations as one JSON string so the results CSV can be filtered on it
        if "transformations" in raw:
            raw["transformations"] = json.dumps(raw["transformations"], sort_keys=True)
    else:
        logger.info(f"Building dataset '{dataset_name}' with default parameters")
        dataset_cls = dataset_class_from_name(dataset_name)
        accepted = inspect.signature(dataset_cls.__init__).parameters
        dataset = dataset_cls(
            **{arg: None for arg in RATE_ARGS if arg in accepted}
        )  # no resampling by default
        # Get corresponding raw information with following format:
        # dataset_name:
        # split:
        # sample_rate:
        # frames_per_second:
        # data_root:
        raw = {}
        raw["dataset_name"] = dataset_name
        raw["split_config"] = "default"
        raw["split_name"] = dataset.split
        # rate columns in benchmark results should be default if there is no resampling
        raw.update(_rate_columns(dataset_cls, {}))
        raw["data_root"] = dataset.data_root

    return dataset, raw


def _collate_audio(batch: list[dict]) -> dict:
    """
    Custom collate function to handle variable-length audio sequences.

    Parameters
    ----------
    batch : list[dict]
        List of samples in the batch.

    Returns
    -------
    dict
        A dictionary containing the collated batch.
    """
    # Assuming each sample has a 'audio' key and a 'label' keys
    # 'audio' needs to be padded or truncated to maximum length
    max_length = 10 * 16000  # Example: 10 seconds at 16kHz
    audios = [sample["audio"][:max_length] for sample in batch if "audio" in sample]
    audios = torch.stack(
        [
            torch.nn.functional.pad(
                torch.from_numpy(sample["audio"]),
                (0, max_length - sample["audio"].shape[0]),
            )
            for sample in batch
        ]
    )

    return audios


def _collate_video(batch: list[dict]) -> torch.Tensor:
    """Zero-pad each sample's `video` to the longest clip in the batch and stack them.

    Parameters
    ----------
    batch : list[dict]
        Samples with a `video` array of shape `(num_frames, channels, height, width)`.

    Returns
    -------
    torch.Tensor
        Tensor of shape `(batch_size, max_num_frames, channels, height, width)`, with
        the dtype of the clips.

    Raises
    ------
    ValueError
        If the clips do not all have the same `(channels, height, width)`.
    """
    clips = [torch.as_tensor(sample["video"]) for sample in batch]
    frame_shapes = {tuple(clip.shape[1:]) for clip in clips}
    if len(frame_shapes) > 1:
        raise ValueError(f"Cannot batch clips with different frame shapes: {frame_shapes}")
    max_frames = max(clip.shape[0] for clip in clips)
    out = torch.zeros((len(clips), max_frames, *frame_shapes.pop()), dtype=clips[0].dtype)
    for i, clip in enumerate(clips):
        out[i, : clip.shape[0]] = clip
    return out


def collate_fn(batch: list[dict]) -> torch.Tensor:
    """
    Collate a batch of audio or video samples into one tensor.

    Samples with an `audio` key are padded or truncated to 10 s at 16 kHz. Samples
    with a `video` key are zero-padded on the frame axis to the longest clip in the
    batch.

    In a DataLoader worker, the batch is moved to shared memory before it is
    returned, as PyTorch's default collate does. Otherwise the worker's queue
    sender thread does that copy, and a worker told to exit mid-copy (when the
    loop stops before the end of the dataset) aborts with
    "terminate called without an active exception".

    Parameters
    ----------
    batch : list[dict]
        List of samples in the batch.

    Returns
    -------
    torch.Tensor
        The stacked batch, with the batch size as its first dimension.

    Raises
    ------
    ValueError
        If the samples have neither an `audio` nor a `video` key, or if video clips
        in the batch have different frame shapes.
    """  # noqa: DOC502 - the frame shape ValueError is raised by _collate_video
    if "audio" in batch[0]:
        collated = _collate_audio(batch)
    elif "video" in batch[0]:
        collated = _collate_video(batch)
    else:
        raise ValueError(f"Samples have no 'audio' or 'video' key; keys: {sorted(batch[0])}")
    if torch.utils.data.get_worker_info() is not None:
        collated.share_memory_()
    return collated


def build_dataloader(
    ds: Dataset, num_workers: int = 0, batch_size: int = 256, prefetch_factor: int = None
) -> torch.utils.data.DataLoader:
    """
    Build DataLoader for the given dataset.

    Parameters
    ----------
    ds : Dataset
        The dataset to build the DataLoader for.
    num_workers : int, optional
        Number of worker threads for data loading, by default 0.
    batch_size : int, optional
        Batch size for the DataLoader, by default 256.

    Returns
    -------
    tuple[torch.utils.data.DataLoader]
        A tuple containing the DataLoader.
    """

    # Create DataLoader
    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        prefetch_factor=prefetch_factor,
        persistent_workers=False,
    )

    return loader


def save_results(
    results: pandas.DataFrame,
    output_path: Path,
) -> None:
    """Add benchmark results to a CSV file.

    Parameters
    ----------
    results : list[dict]
        List of benchmark results.
    output_path : Path
        Path to save the CSV file.
    """
    logger = logging.getLogger("results_saver")
    try:
        existing = pandas.read_csv(output_path)
        results = pandas.concat([existing, results], ignore_index=True)
    except (FileNotFoundError, Exception) as e:
        logger.info(f"Could not read existing CSV (maybe it doesn't exist): {e}")

    results.to_csv(output_path, index=False)
    logger.info(f"Saved {len(results) - len(existing)} new benchmark results to {output_path}")
    logger.info(f"Total records in file: {len(results)}")


def get_bucket_location(gcs_path: str) -> str:
    """Get the location (zone and region) of a GCS bucket.

    Parameters
    ----------
    gcs_path : str
        The GCS path (e.g., "gs://my-bucket/path/to/file").

    Returns
    -------
    str
        The location of the bucket (e.g., "US", "EUROPE-WEST1").

    Raises
    -------
    ValueError
        If the provided path is not a valid GCS path.
    """
    from google.cloud import storage

    p = anypath(str(gcs_path))
    if not isinstance(p, PureGSPath):
        raise ValueError("GCS path must start with 'gs://'")

    # Extract bucket name using PureGSPath.bucket
    bucket_name = p.bucket

    # Initialize GCS client and get bucket metadata
    client = storage.Client()
    bucket = client.bucket(bucket_name)
    bucket.reload()  # Ensure we have the latest metadata

    return bucket.location


def get_GCP_instance_location() -> tuple[str, str]:
    """
    Get the zone and region of the current GCP VM instance.

    Returns
    -------
    (region, zone): tuple of str
        Example: ("europe-west1", "europe-west1-b")
    """
    logger = logging.getLogger("machine_location")
    metadata_url = "http://metadata.google.internal/computeMetadata/v1/instance/"
    headers = {"Metadata-Flavor": "Google"}

    try:
        import requests

        zone_path = requests.get(metadata_url + "zone", headers=headers, timeout=2).text.strip()
        zone = zone_path.split("/")[-1]  # → europe-west1-b
        region = "-".join(zone.split("-")[:-1])  # → europe-west1

        logger.info(f"Machine region: {region}, zone: {zone}")
        return region, zone

    except Exception as e:
        logger.warning(f"Could not determine machine location: {e}")
        return "unknown", "unknown"


def save_and_log(path: str) -> None:
    logger = logging.getLogger("plots_saver")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path)
    plt.close()
    logger.info(f"Saved plot: {path}")


def filter_cloud_warnings() -> None:
    """Filter out specific cloud-related warnings to reduce log clutter."""
    warnings.filterwarnings(
        "ignore",
        message=r".*end user credentials from Google Cloud SDK without a quota project.*",
        category=UserWarning,
        module=r"google\.auth\._default",
    )
