"""iNaturalist dataset"""

from typing import Any, Dict, Iterator

import librosa
import numpy as np
import polars as pl

from alp_data import Dataset, DatasetConfig, DatasetInfo, register_dataset
from alp_data.backends import BackendType
from alp_data.io import AnyPathT, anypath, audio_stereo_to_mono, read_audio
from alp_data.io.paths import env_setting


@register_dataset
class INaturalist(Dataset):
    """iNaturalist audio dataset.

    Description
    -----------
    iNaturalist is a citizen science platform and biodiversity database
    containing observations of organisms. This dataset includes audio
    recordings from iNaturalist with associated metadata about species,
    locations, and other observation details. Recordings are linked to taxonomic information
    following ESP's taxonomy app (GBIF backbone),
    including species scientific and common names, family, genus, order.
    There is additional metadata including location, date, and recordist information.
    The current version 0.1.0 includes iNaturalist data up to July 2025.

    Available Metadata Fields
    -------------------------
    **Taxonomic Information:**
        - ``canonical_name``: Canonical species name (primary identifier)
        - ``species_scientific``: Scientific species name
        - ``species_common``: Common name for the species
        - ``genus``, ``family``, ``order``, ``class``, ``phylum``: Taxonomic hierarchy
        - ``gbifID``: GBIF (Global Biodiversity Information Facility) identifier

    **Audio File Paths:**
        - ``gcs_path``: Absolute GCS URI of the original recording
        - ``originals_path``: Relative path to original audio (variable sample rate)
        - ``32khz_path``: Relative path to pre-resampled 32kHz audio
        - ``16khz_path``: Relative path to pre-resampled 16kHz audio

    The pre-resampled/original audio for the 20260616 dump is split across two GCS
    buckets (``esp-ml-datasets`` and ``esp-data-ingestion``). The path columns store
    absolute, existence-verified ``gs://`` URIs (resolved once offline by
    ``scripts/resolve_inaturalist_buckets.py``), so the loader reads them directly with
    no read-time bucket guessing. Rows whose audio was missing from both buckets are
    dropped during that resolution step.

    **Recording Metadata:**
        - ``eventDate``, ``eventTime``: When the recording was made
        - ``lifeStage``, ``sex``, ``behavior``: Biological context

    **Location:**
        - ``latitudeDecimal``, ``longitudeDecimal``: GPS coordinates
        - ``country``, ``locality``: Geographic location names
        - ``verbatimElevation``: Elevation information

    **Rights & Attribution:**
        - ``recordist``: Person who made the recording
        - ``rightsHolder``: Copyright holder
        - ``license``, ``license_url``: Observation license (CC BY-NC 4.0, CC BY 4.0, or CC0 1.0)
        - ``media_license``, ``media_license_url``: Media-specific license
            (CC BY-NC 4.0, CC BY 4.0, or CC0 1.0)
        - ``url``: Original iNaturalist sound URL

    **Captions (from AnimalSpeak):**
        - ``caption``, ``caption2``, ``caption3``: Descriptive text captions for the audio:
            only for the subset drawn from AnimalSpeak.

    **Additional Fields:**
        - ``fieldNotes``: Observer's notes about the recording
        - ``source``, ``data_source``: Origin of the data
        - ``identifier``: iNaturalist observation identifier

    Available Splits
    ----------------
    - ``train``: Training set (random split)
    - ``val``: Validation set (random split)
    - ``all``: Complete dataset (train + val)
    - ``train_unseen``: Training set excluding unseen taxa evaluated in BEANS-Zero benchmark
    - ``val_unseen``: Validation set excluding unseen taxa evaluated in BEANS-Zero benchmark
    - ``all_unseen``: Complete dataset excluding BEANS-Zero unseen taxa
    - ``unseen_holdout``: Held-out unseen taxa (the taxa excluded from the ``_unseen`` splits)

    The ``_unseen`` splits are designed for training models that will be evaluated
    on BEANS-Zero's unseen taxa benchmark, ensuring no test taxa leak into the training data.

    Note that all splits exclude examples overlapping with the following benchmark datasets:
    - BEANS-Zero captioning test set (See the beans_zero dataset)


    References
    ----------
    iNaturalist: https://www.inaturalist.org/

    Examples
    --------
    >>> from alp_data.datasets import INaturalist
    >>> dataset = INaturalist(
    ...     split="train",
    ...     output_take_and_give={"canonical_name": "species"}
    ... )
    >>> print(dataset.info.name)
    inaturalist
    >>> print(dataset.available_sample_rates)
    [32000, 16000]

    Load with pre-resampled 32kHz audio (no on-the-fly resampling needed)
    >>> dataset_32k = INaturalist(split="train", sample_rate=32000)

    Load with pre-resampled 16kHz audio (no on-the-fly resampling needed)
    >>> dataset_16k = INaturalist(split="train", sample_rate=16000)
    """

    info = DatasetInfo(
        name="inaturalist",
        owner="gagan; david",
        split_paths={
            "train": "gs://esp-data-ingestion/inaturalist/v0.1.0/raw/train_20260616.csv",
            "train_unseen": "gs://esp-data-ingestion/inaturalist/v0.1.0/raw/train_unseen_20260616.csv",
            # Pseudolabel v2 (tiny boxes + BirdCODE, tiny call type; scratch_nlm_dev/pseudolabel_v2): one row per recording,
            # absolute 32khz_path, selection_table with Begin/End/Low/High, Species, Call Type, Band Source, Confidence.
            "train_unseen_tinypl_pilot": "gs://esp-data-ingestion/inaturalist/v0.1.0/raw/train_unseen_tinypl_pilot.csv",
            "train_unseen_tinypl_cap100_v1": "gs://esp-data-ingestion/inaturalist/v0.1.0/raw/train_unseen_tinypl_cap100_v1.csv",
            # every 70th recording of cap100_v1, for checks through the training data path
            "train_unseen_tinypl_cap100_v1_sample": "gs://esp-data-ingestion/inaturalist/v0.1.0/raw/train_unseen_tinypl_cap100_v1_sample.csv",
            # cap100_v1 restricted to recordings BirdCODE ran on
            "train_unseen_tinypl_cap100_bc_v1": "gs://esp-data-ingestion/inaturalist/v0.1.0/raw/train_unseen_tinypl_cap100_bc_v1.csv",
            "train_unseen_tinypl_cap100_bc_v1_sample": "gs://esp-data-ingestion/inaturalist/v0.1.0/raw/train_unseen_tinypl_cap100_bc_v1_sample.csv",
            "val": "gs://esp-data-ingestion/inaturalist/v0.1.0/raw/val_20260616.csv",
            "val_unseen": "gs://esp-data-ingestion/inaturalist/v0.1.0/raw/val_unseen_20260616.csv",
            "all": "gs://esp-data-ingestion/inaturalist/v0.1.0/raw/all_20260616.csv",
            "all_unseen": "gs://esp-data-ingestion/inaturalist/v0.1.0/raw/all_unseen_20260616.csv",
            "unseen_holdout": "gs://esp-data-ingestion/inaturalist/v0.1.0/raw/unseen_holdout_20260616.csv",
            # Windowed multi-species strong split: full-span focal (human
            # canonical_name) + BirdCODE background events (>=0.60; iNat has no
            # Associated Taxa, so all recordings use the threshold branch),
            # selection_table with Species/Species_Common/Species_Taxonomic.
            # Mirror of the Xeno-Canto train_strong_unseen_bchybrid split.
            "train_strong_unseen_bchybrid": "gs://esp-data-ingestion/inaturalist/v0.1.0/raw/train_strong_unseen_bchybrid.csv",
        },
        version="0.1.0",
        description="iNaturalist audio dataset with taxonomic metadata. "
        "Available at original (variable) sample rates and 32kHz (pre-resampled). "
        "Pre-resampled audio uses librosa's kaiser_best resampling method. "
        "The Jun 2026 (20260616) dump splits audio across two GCS buckets "
        "(esp-ml-datasets and esp-data-ingestion); the path columns store absolute, "
        "existence-verified gs:// URIs resolved offline, and rows with no audio in "
        "either bucket are dropped.",
        sources=["iNaturalist"],
        license="CC BY-NC 4.0, CC BY 4.0, CC0 1.0",
    )

    # Mapping of sample rates to their corresponding path columns
    _sample_rate_paths = {
        32000: "32khz_path",  # Pre-resampled to 32kHz
        16000: "16khz_path",  # Pre-resampled to 16kHz
    }

    _mixup_group = "mixed_taxa"

    # Column name for original variable-rate audio files
    _originals_path_column = "originals_path"

    def __init__(
        self,
        split: str = "train",
        output_take_and_give: dict[str, str] = None,
        sample_rate: int | None = None,
        data_root: str | AnyPathT | None = None,
        backend: BackendType = "polars",
        streaming: bool = False,
    ) -> None:
        """Initialize the iNaturalist dataset.

        Parameters
        ----------
        split : str, default="train"
            The split to load. One of info.split_paths keys.
        output_take_and_give : dict[str, str], optional
            A dictionary mapping the original column names to the new column names.
        sample_rate : int, optional
            The sample rate to which audio files should be resampled. If the requested
            sample rate is available as pre-resampled audio (see `available_sample_rates`),
            the pre-resampled version will be loaded directly. Otherwise, audio will be
            resampled on-the-fly from the original files (at variable sample rates) using
            librosa's kaiser_best method. If None, audio is returned at its original
            (variable) sample rate.
        data_root : str | AnyPathT, optional
            The root directory for the dataset. This is prepended to the local_path
            column value to construct the full path to audio files. If None, defaults
            to the GCS bucket path for this dataset.
        backend : BackendType, optional
            The backend to use ("pandas" or "polars"), by default "polars"
        streaming : bool, optional
            Whether to use streaming mode, by default False
        """
        super().__init__(output_take_and_give, backend=backend, streaming=streaming)
        self.split = split
        self._data = None
        self._load()
        self.sample_rate = sample_rate

        if data_root is None:
            self.data_root = anypath("gs://esp-ml-datasets/inaturalist/v0.1.0/raw/")
        else:
            self.data_root = anypath(data_root)

    @property
    def columns(self) -> list[str]:
        """Return the columns of the dataset."""
        return list(self._data.columns)

    @property
    def available_splits(self) -> list[str]:
        """Return the available splits of the dataset."""
        return list(self.info.split_paths.keys())

    @property
    def available_sample_rates(self) -> list[int]:
        """Return the available pre-resampled sample rates.

        Returns
        -------
        list[int]
            List of sample rates (in Hz) for which pre-resampled audio is available.
            Audio at these sample rates can be loaded directly without on-the-fly resampling.
            This checks which path columns actually exist in the loaded data.
        """
        available = []
        for sr, path_column in self._sample_rate_paths.items():
            # Check if the path column exists in the loaded data
            if path_column in self._data.columns:
                available.append(sr)
        return available

    def _load(self) -> None:
        """Load the dataset.

        Raises
        ------
        LookupError
            If the split is not valid.
        """
        if self.split not in self.info.split_paths:
            raise LookupError(
                f"Invalid split: {self.split}."
                "Expected one of {list(self.info.split_paths.keys())}"
            )

        location = self.info.split_paths[self.split]
        # Read CSV directly from GCS path to avoid memory issues. Some older
        # rows carry the literal sentinel "Not found" in sound_id; keep the
        # join key textual so Polars does not infer int64 and fail mid-file.
        self._data = self._backend_class.from_csv(
            location,
            streaming=self._streaming,
            schema_overrides={"sound_id": pl.Utf8},
            dtype={"sound_id": "string"},
            null_values=["", "Not found"],
            na_values=["", "Not found"],
            keep_default_na=False,
        )

    @classmethod
    def from_config(cls, dataset_config: DatasetConfig) -> tuple["INaturalist", dict[str, Any]]:
        """Create a Dataset instance from a configuration dictionary.

        Parameters
        ----------
        dataset_config : DatasetConfig
            Configuration dictionary containing dataset parameters.

        Returns
        -------
        tuple[Dataset, dict[str, Any]]
            A tuple containing the dataset instance and metadata.
            If the dataset_config contains transformations, they will be applied
            and the metadata will be returned as dict, otherwise an empty dict.
            With `ALP_DATA_XC_INAT_VERSION` set (for example `0.2.0`), a
            `INaturalistVersioned` of that version is returned instead.
        """
        cfg = dataset_config.model_dump(exclude={"dataset_name", "transformations"})

        version = env_setting("XC_INAT_VERSION")
        if version:
            # Opt-in to the v1.11.1 class (version registry, data under `DATA_HOME`). The
            # config's own `version` key is not used: existing configs carry values this
            # class has always ignored. Imported here: that module imports this package.
            from alp_data.datasets.inaturalist_versioned import INaturalistVersioned

            return INaturalistVersioned.from_config(
                dataset_config.model_copy(update={"version": version})
            )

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
        RuntimeError
            If no split has been loaded yet.
        """
        if self._data is None:
            raise RuntimeError("No split has been loaded yet. Call _load() first.")
        if self._streaming:
            raise NotImplementedError(
                "Length is not available in streaming mode. Iterate over the dataset instead."
            )
        return len(self._data)

    def _resolve_audio_path(self, value: str) -> AnyPathT:
        """Resolve a path-column value to a concrete audio path.

        The 20260616 dump stores ``32khz_path`` / ``16khz_path`` / ``gcs_path`` as
        absolute ``gs://`` URIs (already existence-resolved to the correct bucket by
        ``scripts/resolve_inaturalist_buckets.py``), so those are used as-is. A
        relative value (e.g. when ``data_root`` is overridden, or for older dumps) is
        joined onto ``data_root``.
        """
        if str(value).startswith("gs://"):
            return anypath(value)
        return anypath(self.data_root) / value

    def _process(self, row: dict[str, Any]) -> dict[str, Any]:
        """Process a single row of the dataset.

        Parameters
        ----------
        row : dict[str, Any]
            A dictionary representing a single row of the dataset.

        Returns
        -------
        dict[str, Any]
            The processed row.
        """

        # Determine which path column to use based on requested sample rate. The
        # pre-resampled path columns hold absolute, existence-verified ``gs://`` URIs
        # for the 20260616 dump (see ``_resolve_audio_path``); if a pre-resampled
        # version is available it is used directly, otherwise we resample on the fly
        # from the original recording.
        use_presampled = False
        if self.sample_rate is not None and self.sample_rate in self._sample_rate_paths:
            path_column = self._sample_rate_paths[self.sample_rate]
            value = row.get(path_column)
            if value is not None and value != "":
                audio_path = self._resolve_audio_path(value)
                use_presampled = True

        if use_presampled:
            audio, sample_rate = read_audio(audio_path)
            audio = audio.astype(np.float32)
            audio = audio_stereo_to_mono(audio, mono_method="average")
            # Audio is already at the correct sample rate, no resampling needed
        else:
            # Use the original variable-rate recording and resample on the fly. The
            # absolute ``gcs_path`` is preferred; otherwise fall back to the relative
            # ``originals_path`` joined onto ``data_root``.
            gcs_path = row.get("gcs_path")
            if gcs_path is not None and str(gcs_path).startswith("gs://"):
                audio_path = anypath(gcs_path)
            else:
                audio_path = anypath(self.data_root) / row[self._originals_path_column]

            audio, sample_rate = read_audio(audio_path)
            audio = audio.astype(np.float32)
            audio = audio_stereo_to_mono(audio, mono_method="average")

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
        row["mixup_group"] = self._mixup_group
        row["dataset_name"] = self.info.name

        if self.output_take_and_give:
            item = {}
            for key, value in self.output_take_and_give.items():
                item[value] = row[key]
        else:
            item = row

        return item

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Get a specific sample from the dataset.

        Parameters
        ----------
        idx : int
            Index of the sample to get.

        Returns
        -------
        dict[str, Any]
            A dictionary containing the processed data.
        """
        row = self._data[idx]
        return self._process(row)

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        """Iterate over samples in the dataset.

        Yields
        -------
        Dict[str, Any]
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
            and basic statistics if data is loaded.
        """
        base_info = f"{self.info.name} (v{self.info.version})"

        return (
            f"{base_info}\n"
            f"Description: {self.info.description}\n"
            f"Sources: {', '.join(self.info.sources)}\n"
            f"License: {self.info.license}\n"
            f"Available splits: {', '.join(self.info.split_paths.keys())}"
        )
