"""OpenWhistle bottlenose dolphin datasets, Mustun, Semenzin et al. 2026"""

from typing import Any, Iterator

import librosa
import numpy as np

from alp_data import Dataset, DatasetConfig, DatasetInfo, register_dataset
from alp_data.backends import BackendType
from alp_data.io import DATA_HOME, AnyPathT, anypath, audio_stereo_to_mono, read_audio

_ROOT = f"{DATA_HOME}/openwhistle/v0.1.0"
_SOURCES = [
    "https://arxiv.org/abs/2609.34839",
    "https://huggingface.co/collections/dolphinteam/neurips26-openwhistle",
]
_SPLITS = ("train", "validation", "test")


class _OpenWhistleBase(Dataset):
    """Shared loading logic for the OpenWhistle subsets.

    Each subset is a set of split CSVs with an `audio_path` column holding the
    audio path relative to `data_root`, plus the subset's label columns. Audio
    is 16-bit mono WAV: 44.1 kHz for classification, 96 kHz for detection and
    pretraining. There is no pre-resampled audio; a `sample_rate` other than
    the native rate is resampled on the fly with `librosa` (`kaiser_best`).
    """

    def __init__(
        self,
        split: str = "train",
        output_take_and_give: dict[str, str] | None = None,
        sample_rate: int | None = None,
        data_root: str | AnyPathT | None = None,
        backend: BackendType = "polars",
        streaming: bool = False,
    ) -> None:
        """Initialize an OpenWhistle dataset.

        Parameters
        ----------
        split : str
            The split to load. One of `info.split_paths` keys.
        output_take_and_give : dict[str, str]
            A dictionary mapping the original column names to the new column names.
            It acts as a filter as well.
        sample_rate : int
            The sample rate to which audio files should be resampled. If None,
            audio is returned at its native rate.
        data_root : str | AnyPathT, optional
            The root directory for the dataset. This is optionally appended to the
            path item of a sample in the dataset.
            If None, the default is the parent directory of the split path.
        backend : BackendType, optional
            The backend to use ("pandas" or "polars"), by default "polars"
        streaming : bool, optional
            Whether to use streaming mode, by default False
        """
        super().__init__(output_take_and_give, backend=backend, streaming=streaming)
        self.split = split
        self.sample_rate = sample_rate
        self._data = None
        self._load()  # Load the dataset (fills self._data)

        if data_root is None:
            self.data_root = anypath(self.info.split_paths[self.split]).parent
        else:
            self.data_root = data_root

    @property
    def columns(self) -> list[str]:
        """Return the columns of the dataset."""
        return list(self._data.columns)

    @property
    def available_splits(self) -> list[str]:
        """Return the available splits of the dataset."""
        return list(self.info.split_paths.keys())

    def _load(self) -> None:
        """Load the dataset.

        Raises
        ------
        LookupError
            If the split is not valid.
        """
        if self.split not in self.info.split_paths:
            raise LookupError(
                f"Invalid split: {self.split}. Expected one of {list(self.info.split_paths.keys())}"
            )

        self._data = self._backend_class.from_csv(
            self.info.split_paths[self.split],
            streaming=self._streaming,
            keep_default_na=False,
            na_values=[""],
        )

    @classmethod
    def from_config(
        cls, dataset_config: DatasetConfig
    ) -> tuple["_OpenWhistleBase", dict[str, Any]]:
        """Create a Dataset instance from a configuration dictionary.

        Parameters
        ----------
        dataset_config : DatasetConfig
            Configuration dictionary containing dataset parameters

        Returns
        -------
        tuple[Dataset, dict[str, Any]]
            A tuple containing the dataset instance and metadata.
            If the dataset_config contains transformations, they will be applied
            and the metadata will be returned as dict, otherwise empty dict.
        """
        cfg = dataset_config.model_dump(exclude={"dataset_name", "transformations"})

        ds = cls(
            split=cfg["split"],
            output_take_and_give=cfg["output_take_and_give"],
            data_root=cfg["data_root"],
            sample_rate=cfg["sample_rate"],
            backend=cfg["backend"],
            streaming=cfg["streaming"],
        )

        if dataset_config.transformations:
            transform_metadata = ds.apply_transformations(dataset_config.transformations)
            return ds, transform_metadata

        return ds, {}

    def __len__(self) -> int:
        """Return the number of samples in the dataset.

        Returns
        -------
        int
            Number of samples in the current split.

        Raises
        ------
        NotImplementedError
            If the dataset is in streaming mode.
        """
        if self._streaming:
            raise NotImplementedError(
                "Length is not available in streaming mode. Iterate over the dataset instead."
            )
        return len(self._data)

    def _process(self, row: dict[str, Any]) -> dict[str, Any]:
        """Turn one row into an output item.

        Reads the audio at `audio_path`, converts it to mono `float32`, resamples
        it to `self.sample_rate` when that differs from the native rate, and
        applies `output_take_and_give`.

        Parameters
        ----------
        row : dict[str, Any]
            One row of the split.

        Returns
        -------
        dict[str, Any]
            The row plus `audio` (1-D `np.float32`) and `sample_rate` (`int`).
        """
        audio, sample_rate = read_audio(anypath(self.data_root) / row["audio_path"])
        audio = audio_stereo_to_mono(audio.astype(np.float32), mono_method="average")

        if self.sample_rate is not None and sample_rate != self.sample_rate:
            audio = librosa.resample(
                y=audio,
                orig_sr=sample_rate,
                target_sr=self.sample_rate,
                scale=True,
                res_type="kaiser_best",
            )
            sample_rate = self.sample_rate

        row["audio"] = audio
        row["sample_rate"] = sample_rate

        if self.output_take_and_give:
            return {new: row[old] for old, new in self.output_take_and_give.items()}
        return row

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Get a specific sample from the dataset.

        Parameters
        ----------
        idx : int
            Index of the sample to get.

        Returns
        -------
        dict[str, Any]
            A dictionary containing the data.
        """
        return self._process(self._data[idx])

    def __iter__(self) -> Iterator[dict[str, Any]]:
        """Iterate over samples in the dataset.

        Yields
        ------
        dict[str, Any]
            Each sample in the dataset.
        """
        for row in self._data:
            yield self._process(row)

    def __str__(self) -> str:
        """Return a string representation of the dataset.

        Returns
        -------
        str
            A string representation of the dataset including its name, version,
            sources, license and splits.
        """
        return (
            f"{self.info.name} (v{self.info.version}), split='{self.split}'\n"
            f"Description: {self.info.description}\n"
            f"Sources: {', '.join(self.info.sources)}\n"
            f"License: {self.info.license}\n"
            f"Available splits: {', '.join(self.info.split_paths.keys())}"
        )


class _OpenWhistleLabelled(_OpenWhistleBase):
    """OpenWhistle subsets with row-level labels.

    Subclasses set `annotation_columns` to their label columns.
    """

    annotation_columns: list[str] = []

    def get_available_labels(self, anno_column: str | None = None) -> list[str]:
        """Return the sorted unique labels of a label column across the split.

        Parameters
        ----------
        anno_column : str, optional
            Which of `annotation_columns` to collect labels from. Defaults to
            the first entry of `annotation_columns`.

        Returns
        -------
        list[str]
            Sorted unique values of `anno_column`. Values separated by `;`
            count as separate labels.

        Raises
        ------
        ValueError
            If `anno_column` is not one of `annotation_columns`.
        """
        if anno_column is None:
            anno_column = self.annotation_columns[0]
        if anno_column not in self.annotation_columns:
            raise ValueError(
                f"Unknown label column '{anno_column}'. Expected one of {self.annotation_columns}"
            )
        labels: set[str] = set()
        for row in self._data:
            labels.update(str(row[anno_column]).split(";"))
        return sorted(labels)


@register_dataset
class OpenWhistleClassification(_OpenWhistleLabelled):
    """OpenWhistle: short bottlenose dolphin whistle clips labelled with one of ten whistle types.

    Description
    -----------
    Clips of single bottlenose dolphin (Tursiops truncatus) whistles cut from
    hydrophone recordings of a group of named individuals, from the OpenWhistle
    benchmark (Mustun, Semenzin et al. 2026). Each clip is one whistle, 0.04 to
    2.21 s long, stored as 16-bit mono WAV at 44.1 kHz, exactly as released on
    Hugging Face (no re-encoding). Two versions are provided, each with its own
    train, validation and test splits:

    - `balanced`: 3,000 clips, six whistle types with 500 clips each.
    - `unbalanced`: 8,354 clips, all ten whistle types at their natural
      frequencies (from 2,054 `SW_Luna` down to 19 `NSW_2` clips in train).

    Available Metadata Fields
    -------------------------
    **Audio File Paths:**
        - `audio_path`: Original audio relative to `data_root` (44.1 kHz WAV)

    **Labels:**
        - `whistle_type`: The whistle type of the clip (see Labels)

    Labels
    ------
    `whistle_type` holds one of ten classes. `SW_<name>` (`SW_Dana`, `SW_Luna`,
    `SW_Nana`, `SW_Neo`, `SW_Nikita`, `SW_Shy`, `SW_Yosefa`) is the signature
    whistle of a named individual; `NSW_1`, `NSW_2` and `NSW_3` are
    non-signature whistle types. Labels are the source's class names, unchanged.
    The `balanced` version only has `NSW_1`, `SW_Luna`, `SW_Nana`, `SW_Neo`,
    `SW_Nikita` and `SW_Yosefa`. There are no `Unknown` labels.
    `annotation_columns` is `["whistle_type"]`; `get_available_labels()` lists
    the classes present in the loaded split.

    Available Splits
    ----------------
    Splits are the official source splits, `<version>_<split>`:

    - `balanced_train` (2,100), `balanced_validation` (450), `balanced_test` (450)
    - `unbalanced_train` (5,848), `unbalanced_validation` (1,253),
      `unbalanced_test` (1,253)

    Remarks
    -------
    The two versions are meant to be used separately. `balanced` is a subset of
    `unbalanced`, and the two were split independently: 303 of the 450
    `balanced_test` clips are in `unbalanced_train`. Do not train on a split of
    one version and evaluate on a split of the other. Within a version, no clip
    appears in more than one split.

    There is no pre-resampled audio. The default `sample_rate` is `None`
    (native 44.1 kHz); any other rate is resampled on the fly.

    References
    ----------
    - Mustun, Semenzin et al. 2026. OpenWhistle: A Large-Scale Longitudinal
      Dataset and Benchmark of Bottlenose Dolphin Vocalizations.
      [arXiv](https://arxiv.org/abs/2609.34839)
    - [Hugging Face collection](https://huggingface.co/collections/dolphinteam/neurips26-openwhistle)

    Examples
    --------
    >>> from alp_data.datasets import OpenWhistleClassification
    >>> dataset = OpenWhistleClassification(split="balanced_train")
    >>> dataset.get_available_labels()
    ['NSW_1', 'SW_Luna', 'SW_Nana', 'SW_Neo', 'SW_Nikita', 'SW_Yosefa']
    >>> item = dataset[0]  # keys: audio_path, whistle_type, audio, sample_rate
    >>> dataset = OpenWhistleClassification(split="unbalanced_train", sample_rate=16000)
    """

    info = DatasetInfo(
        name="openwhistle_classification",
        owner="chiara",
        split_paths={
            f"{version}_{split}": f"{_ROOT}/classification/{version}_{split}.csv"
            for version in ("balanced", "unbalanced")
            for split in _SPLITS
        },
        version="0.1.0",
        description=(
            "8,354 bottlenose dolphin whistle clips (0.04 to 2.21 s, 44.1 kHz) labelled "
            "with one of ten whistle types, in a balanced (3,000 clips, six types) and an "
            "unbalanced version, each with train/validation/test splits. "
            "From the OpenWhistle benchmark (Mustun, Semenzin et al. 2026)."
        ),
        sources=_SOURCES,
        license="CC-BY-4.0",
    )
    annotation_columns = ["whistle_type"]

    def __init__(
        self,
        split: str = "balanced_train",
        output_take_and_give: dict[str, str] | None = None,
        sample_rate: int | None = None,
        data_root: str | AnyPathT | None = None,
        backend: BackendType = "polars",
        streaming: bool = False,
    ) -> None:
        """Initialize the OpenWhistleClassification dataset.

        Parameters
        ----------
        split : str
            The split to load, `<version>_<split>` with version `balanced` or
            `unbalanced` and split `train`, `validation` or `test`.
        output_take_and_give : dict[str, str]
            A dictionary mapping the original column names to the new column names.
            It acts as a filter as well.
        sample_rate : int
            The sample rate to which audio files should be resampled. If None,
            audio is returned at its native rate (44.1 kHz).
        data_root : str | AnyPathT, optional
            The root directory for the dataset. If None, the default is the
            parent directory of the split path.
        backend : BackendType, optional
            The backend to use ("pandas" or "polars"), by default "polars"
        streaming : bool, optional
            Whether to use streaming mode, by default False
        """
        super().__init__(
            split=split,
            output_take_and_give=output_take_and_give,
            sample_rate=sample_rate,
            data_root=data_root,
            backend=backend,
            streaming=streaming,
        )


@register_dataset
class OpenWhistleDetection(_OpenWhistleLabelled):
    """OpenWhistle: 0.5 s windows of dolphin recordings labelled whistle/noise and by whistle type.

    Description
    -----------
    5,600 fixed-length 0.5 s windows cut from bottlenose dolphin (Tursiops
    truncatus) hydrophone recordings, from the OpenWhistle benchmark (Mustun,
    Semenzin et al. 2026), for training whistle detectors. Half the windows
    (2,800) are background with no whistle; the other half hold 400 windows for
    each of seven whistle types. Audio is 16-bit mono WAV at 96 kHz, exactly as
    released on Hugging Face (no re-encoding).

    Despite its name, this is a window-level classification dataset, not a
    detection dataset with selection tables: each row is one window with
    whole-window labels, and there are no event times.

    Available Metadata Fields
    -------------------------
    **Audio File Paths:**
        - `audio_path`: Original audio relative to `data_root` (96 kHz WAV, 0.5 s)

    **Labels:**
        - `binary_label`: `whistle` or `noise`
        - `whistle_type`: The whistle type in the window, or `noise` (see Labels)

    Labels
    ------
    `binary_label` is `whistle` for windows holding a whistle and `noise` for
    background windows. `whistle_type` is one of `SW_Dana`, `SW_Luna`,
    `SW_Nana`, `SW_Neo`, `SW_Nikita`, `SW_Yosefa` (signature whistles of named
    individuals) or `NSW_1` (a non-signature whistle type), and `noise` for
    background windows, so `binary_label == "noise"` exactly when
    `whistle_type == "noise"`. The source releases the type as a multi-hot
    vector over the seven types; no window has more than one type set, so it
    is stored as a single column here. There are no `Unknown` labels.
    `annotation_columns` is `["whistle_type", "binary_label"]`.

    Available Splits
    ----------------
    The official source splits, each with the same class balance:

    - `train` (3,920), `validation` (840), `test` (840)

    Remarks
    -------
    There is no pre-resampled audio. The default `sample_rate` is `None`
    (native 96 kHz); any other rate is resampled on the fly.

    References
    ----------
    - Mustun, Semenzin et al. 2026. OpenWhistle: A Large-Scale Longitudinal
      Dataset and Benchmark of Bottlenose Dolphin Vocalizations.
      [arXiv](https://arxiv.org/abs/2609.34839)
    - [Hugging Face collection](https://huggingface.co/collections/dolphinteam/neurips26-openwhistle)

    Examples
    --------
    >>> from alp_data.datasets import OpenWhistleDetection
    >>> dataset = OpenWhistleDetection(split="train")
    >>> dataset.get_available_labels("binary_label")
    ['noise', 'whistle']
    >>> dataset = OpenWhistleDetection(split="validation", sample_rate=16000, streaming=True)
    """

    info = DatasetInfo(
        name="openwhistle_detection",
        owner="chiara",
        split_paths={split: f"{_ROOT}/detection/{split}.csv" for split in _SPLITS},
        version="0.1.0",
        description=(
            "5,600 fixed 0.5 s windows (96 kHz) of bottlenose dolphin recordings, half "
            "background and half whistles (400 per whistle type, seven types), labelled "
            "whistle/noise and by whistle type, with train/validation/test splits. "
            "From the OpenWhistle benchmark (Mustun, Semenzin et al. 2026)."
        ),
        sources=_SOURCES,
        license="CC-BY-4.0",
    )
    annotation_columns = ["whistle_type", "binary_label"]


@register_dataset
class OpenWhistlePretraining(_OpenWhistleBase):
    """OpenWhistle: 114 hours of unlabelled bottlenose dolphin hydrophone audio for pretraining.

    Description
    -----------
    31,780 unlabelled segments (5.2 to 136 s each, 114 hours in total) of
    bottlenose dolphin (Tursiops truncatus) hydrophone recordings made from
    2019 to 2024, from the OpenWhistle benchmark (Mustun, Semenzin et al.
    2026), for self-supervised pretraining. Audio is 16-bit mono WAV at
    96 kHz, exactly as released on Hugging Face (no re-encoding).

    Available Metadata Fields
    -------------------------
    **Audio File Paths:**
        - `audio_path`: Original audio relative to `data_root` (96 kHz WAV)

    There are no labels and no other metadata.

    Available Splits
    ----------------
    The official source splits:

    - `train`: 28,410 segments (102 h)
    - `validation`: 3,370 segments (12 h)

    Remarks
    -------
    There is no pre-resampled audio and no windowed reads; each segment is
    read whole. The default `sample_rate` is `None` (native 96 kHz); any other
    rate is resampled on the fly, which is slow for the longest segments.

    References
    ----------
    - Mustun, Semenzin et al. 2026. OpenWhistle: A Large-Scale Longitudinal
      Dataset and Benchmark of Bottlenose Dolphin Vocalizations.
      [arXiv](https://arxiv.org/abs/2609.34839)
    - [Hugging Face collection](https://huggingface.co/collections/dolphinteam/neurips26-openwhistle)

    Examples
    --------
    >>> from alp_data.datasets import OpenWhistlePretraining
    >>> dataset = OpenWhistlePretraining(split="train", sample_rate=16000, streaming=True)
    """

    info = DatasetInfo(
        name="openwhistle_pretraining",
        owner="chiara",
        split_paths={
            split: f"{_ROOT}/pretraining/{split}.csv" for split in ("train", "validation")
        },
        version="0.1.0",
        description=(
            "31,780 unlabelled segments (5.2 to 136 s, 96 kHz, 114 h) of bottlenose dolphin "
            "hydrophone recordings from 2019 to 2024, with train/validation splits, for "
            "self-supervised pretraining. From the OpenWhistle benchmark "
            "(Mustun, Semenzin et al. 2026)."
        ),
        sources=_SOURCES,
        license="CC-BY-4.0",
    )
