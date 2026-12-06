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

    Each subset is a set of CSV manifests with a `local_path` column holding the
    audio path relative to the manifest, plus the subset's label columns. Audio
    is 16-bit mono WAV: 44.1 kHz for classification, 96 kHz for detection and
    pretraining.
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
            The split to load. One of info.split_paths keys.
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
        audio, sample_rate = read_audio(anypath(self.data_root) / row["local_path"])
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


@register_dataset
class OpenWhistleClassification(_OpenWhistleBase):
    """OpenWhistle whistle classification clips.

    Description
    -----------
    Short clips (0.04 to 2.21 s, 44.1 kHz) of bottlenose dolphin (Tursiops
    truncatus) whistles, each labelled with one of ten whistle classes:
    `SW_Dana`, `SW_Luna`, `SW_Nana`, `SW_Neo`, `SW_Nikita`, `SW_Shy`,
    `SW_Yosefa`, `NSW_1`, `NSW_2` and `NSW_3`.

    Two versions are provided, each with train, validation and test splits:

    - `balanced`: 3,000 clips, six classes (`NSW_1`, `SW_Luna`, `SW_Nana`,
      `SW_Neo`, `SW_Nikita`, `SW_Yosefa`) with 500 clips each.
    - `unbalanced`: 8,354 clips, all ten classes at their natural frequencies
      (from 2,054 `SW_Luna` down to 19 `NSW_2` clips in train).

    Warning
    -------
    The two versions are meant to be used separately. `balanced` is a subset of
    `unbalanced`, and the two were split independently: 303 of the 450
    `balanced_test` clips are in `unbalanced_train`. Do not train on a split of
    one version and evaluate on a split of the other.

    Columns
    -------
    `local_path` (audio path relative to the manifest) and `label` (class name).

    References
    ----------
    Mustun, Semenzin et al. 2026. OpenWhistle: A Large-Scale Longitudinal
    Dataset and Benchmark of Bottlenose Dolphin Vocalizations.
    [arXiv](https://arxiv.org/abs/2609.34839)

    Examples
    --------
    >>> from alp_data.datasets import OpenWhistleClassification
    >>> dataset = OpenWhistleClassification(split="balanced_train", sample_rate=None)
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
        description="OpenWhistle bottlenose dolphin whistle classification clips",
        sources=_SOURCES,
        license="CC-BY-4.0",
    )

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
            audio is returned at its native rate.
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
class OpenWhistleDetection(_OpenWhistleBase):
    """OpenWhistle whistle detection windows.

    Description
    -----------
    5,600 fixed-length 0.5 s windows (96 kHz) of bottlenose dolphin (Tursiops
    truncatus) recordings, labelled with the whistle types present. Half are
    background windows with no whistle; the other half hold 400 windows for each
    of seven whistle types. Splits are train (3,920), validation (840) and test
    (840).

    Columns
    -------
    - `local_path`: audio path relative to the manifest.
    - `binary_label`: `whistle` or `noise`.
    - `SW_Neo`, `SW_Luna`, `SW_Nikita`, `SW_Nana`, `SW_Yosefa`, `SW_Dana`,
      `NSW_1`: 1 if that whistle type is present in the window, else 0. All
      seven are 0 for `noise` windows.

    References
    ----------
    Mustun, Semenzin et al. 2026. OpenWhistle: A Large-Scale Longitudinal
    Dataset and Benchmark of Bottlenose Dolphin Vocalizations.
    [arXiv](https://arxiv.org/abs/2609.34839)

    Examples
    --------
    >>> from alp_data.datasets import OpenWhistleDetection
    >>> dataset = OpenWhistleDetection(split="train", sample_rate=None)
    """

    info = DatasetInfo(
        name="openwhistle_detection",
        owner="chiara",
        split_paths={split: f"{_ROOT}/detection/{split}.csv" for split in _SPLITS},
        version="0.1.0",
        description="OpenWhistle bottlenose dolphin whistle detection windows",
        sources=_SOURCES,
        license="CC-BY-4.0",
    )


@register_dataset
class OpenWhistlePretraining(_OpenWhistleBase):
    """OpenWhistle unlabelled pretraining audio.

    Description
    -----------
    31,780 unlabelled segments (5.2 to 136 s, 96 kHz mono, 114 hours) of
    bottlenose dolphin (Tursiops truncatus) hydrophone recordings from 2019 to
    2024, for self-supervised pretraining. Splits are train (28,410 segments,
    102 h) and validation (3,370 segments, 12 h).

    Columns
    -------
    `local_path` (audio path relative to the manifest). There are no labels.

    References
    ----------
    Mustun, Semenzin et al. 2026. OpenWhistle: A Large-Scale Longitudinal
    Dataset and Benchmark of Bottlenose Dolphin Vocalizations.
    [arXiv](https://arxiv.org/abs/2609.34839)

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
        description="OpenWhistle unlabelled bottlenose dolphin audio for pretraining",
        sources=_SOURCES,
        license="CC-BY-4.0",
    )
