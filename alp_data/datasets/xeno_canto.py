"""Xeno-canto dataset"""

from typing import Any, Dict, Iterator

import librosa
import numpy as np
import polars as pl

from alp_data import Dataset, DatasetConfig, DatasetInfo, register_dataset
from alp_data.backends import BackendType
from alp_data.backends.polars_backend import PolarsBackend
from alp_data.io import AnyPathT, anypath, audio_stereo_to_mono, read_audio
from alp_data.io.paths import env_setting


@register_dataset
class XenoCanto(Dataset):
    """Xeno-canto audio dataset.

    Description
    -----------
    Xeno-canto is a website dedicated to sharing wildlife sounds from around
    the world. This dataset includes audio recordings from Xeno-canto with
    associated metadata about species, locations, and other observation details.

    The dataset contains audio recordings with rich taxonomic information,
    including species scientific and common names, family, genus, order,
    and other metadata such as location, date, and recordist information.

    Available Metadata Fields
    -------------------------
    **Taxonomic Information:**
        - ``canonical_name``: Canonical species name (primary identifier).
            Linked to the GBIF backbone taxonomy.
        - ``species_common``: Common/vernacular species name
        - ``species``: Species scientific name
        - ``scientificName``: Scientific species name with author (legacy field)
        - ``scientific_name_unified``: Scientific name (before GBIF standardization)
        - ``genus``, ``family``, ``order``, ``class``, ``phylum``, ``kingdom``: Taxonomic hierarchy
        - ``gbifID``, ``taxonKey``, ``speciesKey``: GBIF identifiers
        - ``xc_clade``: Xeno-canto clade classification (e.g., "aves")
        - ``Associated Taxa``: Background species in the recording

    **Audio File Paths:**
        - ``relative_path``: Path to original audio relative to data_root (variable sample rate)
        - ``gcs_path``: Full GCS path to original audio. Audio spans two buckets
          (``esp-ml-datasets`` for older recordings, ``esp-data-ingestion`` for
          recordings added in the 20260613+ dumps); this column encodes each
          row's bucket and is used to resolve absolute audio paths at load time.
        - ``32khz_path``: Path to pre-resampled 32kHz audio (if available)
        - ``16khz_path``: Path to pre-resampled 16kHz audio (if available)

    **Recording Metadata:**
        - ``eventDate``, ``eventTime``: When the recording was made
        - ``year``, ``month``, ``day``: Date components
        - ``behavior``: Behavior being recorded (e.g., "calling song")
        - ``sex``: Sex of the recorded animal(s)
        - ``lifeStage``: Life stage (e.g., "adult")
        - ``quality``: Xeno-canto recording quality rating, one of ``A`` (highest)
          to ``E`` (lowest). May be null ("no score") for a small fraction of rows.
        - ``recordedBy``: Name of the recordist

    **Location:**
        - ``latitudeDecimal``, ``longitudeDecimal``: GPS coordinates
            (also ``decimalLatitude``, ``decimalLongitude``)
        - ``coordinateUncertaintyInMeters``: Coordinate precision
        - ``locality``, ``location``: Geographic location information
        - ``country_code``, ``countryCode``: ISO country code
        - ``continent``: Continent name
        - ``verbatimElevation``: Elevation as recorded

    **Rights & Attribution:**
        - ``rightsHolder``: Copyright holder
        - ``recordedBy``: Name of the recordist
        - ``license``, ``license_text``, ``license_url``: License information (e.g., CC BY-SA 4.0)
        - ``media_license``, ``media_license_url``: Media-specific license
        - ``media_url``: Direct audio file URL

    **Additional Fields:**
        - ``fieldNotes``, ``description``: Observer's notes about the recording
        - ``caption``, ``caption2``: Recording captions
        - ``xc_id``: Xeno-canto recording ID
        - ``dataset``, ``source_version``, ``source_dataset``: Data source information
        - ``occurrenceID``: GBIF occurrence identifier

    Available Splits
    ----------------
    - ``train``: Training set (90% of data, random split)
    - ``validation``: Validation set (10% of data, random split)
    - ``all``: Complete dataset (train + validation)
    - ``train_unseen``: Training set excluding unseen taxa evaluated in BEANS-Zero benchmark
    - ``validation_unseen``: Validation set excluding unseen taxa evaluated in BEANS-Zero benchmark
    - ``all_unseen``: Complete dataset excluding BEANS-Zero unseen taxa
    - ``unseen_holdout``: Held-out unseen-taxa evaluation set from the 20260622 dump
    - ``train_strong``: Training set with selection tables derived from
      EfficientNet model predictions. Each row includes a ``selection_table``
      TSV and ``audio_duration`` column for use with the ``window_annotations``
      transform. Background species are annotated per-window where confirmed
      by the model; the focal species spans the full clip.
    - ``train_strong_unseen_thr02_bgdet``: Unseen-safe pseudo-strong training
      set built with a 0.2 classifier threshold and keeping only clips where at
      least one background species was confirmed in at least one window.
    - ``train_strong_unseen_top100_bgdet``: Unseen-safe pseudo-strong training
      set built from top-100 classifier logits, allowing multiple metadata-listed
      background species to be confirmed in the same window when they have strong
      support, and keeping only clips where at least one background species was
      confirmed in at least one window.
    - ``train_single_clean_unseen_logitneg15_focal95``: Unseen-safe high-quality
      single-label subset with no background-species metadata, focal top-1 in at
      least 95% of windows, and strongest non-focal logit < -1.5 across windows.

    The ``_unseen`` splits are designed for training models that will be evaluated
    on BEANS-Zero's unseen taxa benchmark, ensuring no test taxa leak into the training data.

    Note that all splits exclude examples overlapping with the following benchmark datasets:
    - cbi (See the beans dataset)
    - BEANS-Zero call-type, lifestage, and captioning test sets (See the beans_zero dataset)
    - xeno-canto Jeantet et al. 2023 dataset (See the XenoCantoAnnotatedJeantet23 dataset)

    References
    ----------
    Xeno-canto: https://www.xeno-canto.org/

    Examples
    --------
    >>> from alp_data.datasets import XenoCanto
    >>> dataset = XenoCanto(
    ...     split="train",
    ...     output_take_and_give={"canonical_name": "species"}
    ... )
    >>> print(dataset.info.name)
    xeno-canto
    >>> print(dataset.available_sample_rates)
    [32000, 16000]

    # Load with pre-resampled 32kHz audio (when available)
    >>> dataset_32k = XenoCanto(split="train", sample_rate=32000)

    # Load with pre-resampled 16kHz audio (when available)
    >>> dataset_16k = XenoCanto(split="train", sample_rate=16000)
    """

    info = DatasetInfo(
        name="xeno-canto",
        owner="david; gagan",
        split_paths={
            "train": "gs://esp-data-ingestion/xeno-canto/v0.1.0/raw/train_20260622.csv",
            "validation": "gs://esp-data-ingestion/xeno-canto/v0.1.0/raw/val_20260622.csv",
            "all": "gs://esp-data-ingestion/xeno-canto/v0.1.0/raw/all_20260622.csv",
            "train_unseen": "gs://esp-data-ingestion/xeno-canto/v0.1.0/raw/train_unseen_20260622.csv",
            # Pseudolabel v2 (tiny boxes + BirdCODE, tiny call type; scratch_nlm_dev/pseudolabel_v2): one row per recording,
            # absolute 32khz_path, selection_table with Begin/End/Low/High, Species, Call Type, Band Source, Confidence.
            "train_unseen_tinypl_pilot": "gs://esp-data-ingestion/xeno-canto/v0.1.0/raw/train_unseen_tinypl_pilot.csv",
            "train_unseen_tinypl_cap100_v1": "gs://esp-data-ingestion/xeno-canto/v0.1.0/raw/train_unseen_tinypl_cap100_v1.csv",
            # every 70th recording of cap100_v1, for checks through the training data path
            "train_unseen_tinypl_cap100_v1_sample": "gs://esp-data-ingestion/xeno-canto/v0.1.0/raw/train_unseen_tinypl_cap100_v1_sample.csv",
            # cap100_v1 restricted to recordings BirdCODE ran on
            "train_unseen_tinypl_cap100_bc_v1": "gs://esp-data-ingestion/xeno-canto/v0.1.0/raw/train_unseen_tinypl_cap100_bc_v1.csv",
            "train_unseen_tinypl_cap100_bc_v1_sample": "gs://esp-data-ingestion/xeno-canto/v0.1.0/raw/train_unseen_tinypl_cap100_bc_v1_sample.csv",
            "validation_unseen": "gs://esp-data-ingestion/xeno-canto/v0.1.0/raw/val_unseen_20260622.csv",
            "all_unseen": "gs://esp-data-ingestion/xeno-canto/v0.1.0/raw/all_unseen_20260622.csv",
            "unseen_holdout": "gs://esp-data-ingestion/xeno-canto/v0.1.0/raw/unseen_holdout_20260622.csv",
            "train_strong": "gs://esp-data-ingestion/xeno-canto/v0.1.0/raw/train_strong_labels.csv",
            "train_strong_unseen_thr02_bgdet": "gs://esp-data-ingestion/xeno-canto/v0.1.0/raw/train_strong_unseen_thr02_bgdet.csv",
            "train_strong_unseen_top100_bgdet": "gs://esp-data-ingestion/xeno-canto/v0.1.0/raw/train_strong_unseen_top100_bgdet.csv",
            # Same as train_strong_unseen_top100_bgdet but joined back to the XC
            # metadata (by xc_id) to recover latitudeDecimal/longitudeDecimal/
            # locality/country_code/eventDate/eventTime/fieldNotes (95.4% matched,
            # 190 countries) so ContextBuilder can produce real location context.
            "train_strong_unseen_top100_bgdet_geo": "gs://esp-data-ingestion/xeno-canto/v0.1.0/raw/train_strong_unseen_top100_bgdet_geo.csv",
            # Corpus-wide (~508k recs) strong split from BirdCODE APN detections:
            # per recording, a full-span focal event (human canonical_name) plus
            # background events (with BirdCODE times) kept by a CEB-validated
            # hybrid — AT-covered recs keep BirdCODE>=0.40 species that also
            # appear in the recordist's Associated Taxa (~80% precise); non-AT
            # recs keep BirdCODE>=0.70 (~82% precise). selection_table carries
            # Species/Species_Common/Species_Taxonomic for windowed multilabel.
            "train_strong_unseen_bchybrid": "gs://esp-data-ingestion/xeno-canto/v0.1.0/raw/train_strong_unseen_bchybrid.csv",
            # Drop-in NatureLM-corroborated upgrade of train_strong_unseen_bchybrid:
            # identical A/B/E tiers, plus two NEW tiers on the recordings the (partial)
            # NatureLM multilabel run covers (189,689 of 718,392) — C: BirdCODE>=0.50
            # corroborated by NatureLM (both AT regimes), D: Associated-Taxa species
            # NatureLM fired that BirdCODE missed. Uncovered recs = identical bchybrid
            # (non-regressive). selection_table gains a trailing Source column; extra
            # cols (covered_by_nlm/n_nlm_added/label_corroborated) support tier gating.
            # Built by scripts/data_preprocessing_scripts/xeno_canto_strong/build_nlm_hybrid.py.
            "train_strong_unseen_nlmhybrid": "gs://esp-data-ingestion/xeno-canto/v0.1.0/raw/train_strong_unseen_nlmhybrid.csv",
            # Window-level NatureLM-open ∪ BirdCODE, AT-gated, gap-merged (0.15 s) strong
            # pseudolabels with per-window quality cols (both_frac / nonfocal_both) and
            # ContextBuilder geo columns. Each row is one inferred 10 s window
            # (window_start_sec/window_end_sec drive lazy audio crop). Built by
            # scripts/data_preprocessing_scripts/xeno_canto_strong/build_nlmbc_geo.py.
            "train_strong_unseen_nlmbc_geo": "gs://esp-data-ingestion/xeno-canto/v0.1.0/raw/train_strong_unseen_nlmbc_geo.csv",
            # v2: expanded pool (m9fsv open-det, 204k recs -> 320,630 windows), same schema/recipe
            "train_strong_unseen_nlmbc_geo_v2": "gs://esp-data-ingestion/xeno-canto/v0.1.0/raw/train_strong_unseen_nlmbc_geo_v2.csv",
            "train_single_clean_unseen_logitneg15_focal95": "gs://esp-data-ingestion/xeno-canto/v0.1.0/raw/train_single_clean_unseen_logitneg15_focal95.csv",
            # NLM 2 call-type pseudolabels on BirdCODE events (species-diverse 10% samples,
            # train_unseen recordings only). One event per row: canonical_name (the BirdCODE
            # label the question names), behavior (the answer), event_role (focal or background), and
            # window_start_sec/window_end_sec (the labelling crop, lazy audio crop).
            # `_raw`: every event of any species, labelled on raw audio. `_denoised`: focal
            # events, labelled on the denoised track but loaded here from the raw recording.
            # Built by NatureLM-audio-v1.5 scripts/build_xc_calltype_pseudolabel_splits.py.
            "train_unseen_calltype_pseudo_nlm2_s10_raw": "gs://esp-data-ingestion/xeno-canto/v0.1.0/raw/train_unseen_calltype_pseudo_nlm2_s10_raw.csv",
            "train_unseen_calltype_pseudo_nlm2_s10_denoised": "gs://esp-data-ingestion/xeno-canto/v0.1.0/raw/train_unseen_calltype_pseudo_nlm2_s10_denoised.csv",
            # Focal events of the two splits above, each once, for species classification on
            # short event crops: canonical_name / species_common are the recording's own, and
            # window_start_sec/window_end_sec the event window (lazy audio crop). Built by
            # NatureLM-audio-v1.5 scripts/build_xc_focal_event_species_split.py.
            "train_unseen_focal_event_species_s10": "gs://esp-data-ingestion/xeno-canto/v0.1.0/raw/train_unseen_focal_event_species_s10.csv",
        },
        version="0.1.0",
        description="Xeno-canto audio dataset with taxonomic metadata. "
        "Available at original (variable) sample rates and 32kHz (pre-resampled). "
        "Pre-resampled audio uses librosa's kaiser_best resampling method. "
        "All splits use the 20260622 dump; audio spans the esp-ml-datasets "
        "and esp-data-ingestion buckets, resolved per row from gcs_path. "
        "Train/val split is 90%/10% with random seed 42.",
        sources=["Xeno-canto"],
        license="CC BY-NC-SA 4.0, CC BY-NC 4.0, CC BY-SA, CC0",
    )

    # Mapping of sample rates to their corresponding path columns
    _sample_rate_paths = {
        32000: "32khz_path",  # Pre-resampled to 32kHz
        16000: "16khz_path",  # Pre-resampled to 16kHz
    }

    _mixup_group = "bird"

    # Column name for original variable-rate audio files
    _originals_path_column = "relative_path"

    def __init__(
        self,
        split: str = "train",
        output_take_and_give: dict[str, str] = None,
        sample_rate: int | None = None,
        data_root: str | AnyPathT | None = None,
        backend: BackendType = "polars",
        streaming: bool = False,
    ) -> None:
        """Initialize the Xeno-canto dataset.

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
            The root directory for the dataset. This is prepended to the path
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
            self.data_root = anypath("gs://esp-ml-datasets/xeno-canto/v0.1.0/raw/")
            self._data_root_32k = anypath("gs://esp-ml-datasets/xeno-canto/v0.1.0/raw/audio_32k/")
            self._data_root_16k = anypath("gs://esp-ml-datasets/xeno-canto/v0.1.0/raw/audio_16k/")
            # Resolve audio to absolute, per-row bucket URIs from ``gcs_path``.
            # Without a ``data_root`` override the audio can live in either
            # ``esp-ml-datasets`` (older recordings) or ``esp-data-ingestion``
            # (recordings added in the 20260613+ dumps), so a single hardcoded
            # root cannot locate every file.
            self._resolve_remote_audio_paths()
        else:
            self.data_root = anypath(data_root)
            self._data_root_32k = anypath(data_root)
            self._data_root_16k = anypath(data_root)

    def _resolve_remote_audio_paths(self) -> None:
        """Rewrite pre-resampled path columns to absolute, per-row GCS URIs.

        The 20260622 Xeno-canto dump stores newly added recordings in the
        ``esp-data-ingestion`` bucket while older recordings remain in
        ``esp-ml-datasets``. Each row's correct bucket and dataset root are
        encoded in the absolute ``gcs_path`` column
        (``gs://<bucket>/xeno-canto/<version>/raw/audio/<...>``), whereas
        ``32khz_path`` / ``16khz_path`` are bucket-agnostic relative paths.

        Manifest ``select_columns`` transforms drop ``gcs_path`` before
        :meth:`_process` runs, so the resampled columns are rewritten here, at
        load time, into absolute URIs that survive downstream transforms. Rows
        without a ``gcs_path``, empty resampled paths, and already-absolute
        values are left untouched.
        """
        if not isinstance(self._data, PolarsBackend):
            # Vectorized rewrite is implemented for the polars backend only;
            # other backends fall back to the relative-path join in _process.
            return
        if "gcs_path" not in self._data.columns:
            return

        df = self._data._df
        # Per-row dataset raw root, e.g. ``gs://<bucket>/xeno-canto/v0.1.0/raw/``
        raw_root = pl.col("gcs_path").str.split("/raw/").list.first() + pl.lit("/raw/")

        exprs = []
        for column, subdir in (("32khz_path", "audio_32k/"), ("16khz_path", "audio_16k/")):
            if column not in self._data.columns:
                continue
            value = pl.col(column).cast(pl.Utf8)
            exprs.append(
                pl.when(
                    pl.col("gcs_path").cast(pl.Utf8).str.starts_with("gs://")
                    & value.is_not_null()
                    & (value != "")
                    & ~value.str.starts_with("gs://")
                )
                .then(raw_root + pl.lit(subdir) + value)
                .otherwise(pl.col(column))
                .alias(column)
            )

        if exprs:
            self._data = PolarsBackend(df.with_columns(exprs), streaming=self._streaming)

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
        # Read CSV directly from GCS path to avoid memory issues
        self._data = self._backend_class.from_csv(location, streaming=self._streaming)

    @classmethod
    def from_config(cls, dataset_config: DatasetConfig) -> tuple["XenoCanto", dict[str, Any]]:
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
            `XenoCantoVersioned` of that version is returned instead.
        """
        cfg = dataset_config.model_dump(exclude={"dataset_name", "transformations"})

        version = env_setting("XC_INAT_VERSION")
        if version:
            # Opt-in to the v1.11.1 class (version registry, data under `DATA_HOME`). The
            # config's own `version` key is not used: existing configs carry values this
            # class has always ignored. Imported here: that module imports this package.
            from alp_data.datasets.xeno_canto_versioned import XenoCantoVersioned

            return XenoCantoVersioned.from_config(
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

    def _process(self, row: dict[str, Any]) -> dict[str, Any]:
        """Process a single row of the dataset.

        When the row contains ``window_start_sec`` / ``window_end_sec``
        (set by the ``window_annotations`` transform), only the
        corresponding audio segment is loaded from disk/GCS instead of
        the full recording.

        Parameters
        ----------
        row : dict[str, Any]
            A dictionary representing a single row of the dataset.

        Returns
        -------
        dict[str, Any]
            The processed row.
        """
        # Determine which path column to use based on requested sample rate
        # If a pre-resampled version is available, use it; otherwise resample on-the-fly
        # TODO (gagan): this logic is a bit convoluted - can we simplify it?
        use_presampled = False
        if self.sample_rate is not None and self.sample_rate in self._sample_rate_paths:
            path_column = self._sample_rate_paths[self.sample_rate]
            if path_column in row and row[path_column] is not None and row[path_column] != "":
                presampled_path = row[path_column]
                if str(presampled_path).startswith("gs://"):
                    # Resolved to an absolute, per-row bucket URI at load time.
                    audio_path = anypath(presampled_path)
                elif self.sample_rate == 16000:
                    audio_path = self._data_root_16k / presampled_path
                else:
                    audio_path = self._data_root_32k / presampled_path
                use_presampled = True

        if not use_presampled:
            gcs_path = row.get("gcs_path")
            if gcs_path is not None and str(gcs_path).startswith("gs://"):
                # gcs_path is the absolute original recording in its own bucket.
                audio_path = anypath(gcs_path)
            else:
                rel_path = row[self._originals_path_column]
                if not rel_path:  # null/empty originals path -> unloadable record; retry picks another
                    raise ValueError(
                        f"xeno_canto row {row.get('id', '?')!r} has null/empty "
                        f"{self._originals_path_column!r}; cannot resolve audio path"
                    )
                if not str(rel_path).startswith("audio/"):
                    audio_path = anypath(self.data_root) / "audio" / rel_path
                else:
                    audio_path = anypath(self.data_root) / rel_path

        window_start = row.get("window_start_sec")
        window_end = row.get("window_end_sec")

        if window_start is not None and window_end is not None:
            audio, sample_rate = read_audio(
                audio_path, start_time=float(window_start), end_time=float(window_end)
            )
        else:
            audio, sample_rate = read_audio(audio_path)

        audio = audio.astype(np.float32)
        audio = audio_stereo_to_mono(audio, mono_method="average")

        if not use_presampled and self.sample_rate is not None and sample_rate != self.sample_rate:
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
