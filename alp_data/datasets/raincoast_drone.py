from io import StringIO
from typing import Any

import pandas as pd
from pydantic import Field

from alp_data import Dataset, DatasetConfig, DatasetInfo, VideoDatasetMixin, register_dataset
from alp_data.backends import BackendType
from alp_data.dataset import register_config
from alp_data.io import AnyPathT, anypath, read_video_at_frames
from alp_data.transforms import validate_video_table

# Paths in the split tables are relative to the bucket root
_ROOT = "gs://esp-raincoast/"
_ANNO_ROOT = "gs://esp-data-ingestion/raincoast/v0.2.0"


@register_config
class RaincoastDroneConfig(DatasetConfig):
    """Configuration for the Raincoast drone video dataset.

    Parameters
    ----------
    dataset_name : str
        The name of the dataset. Must be "raincoast_drone".
    split : str
        The split to load. One of `RaincoastDrone.info.split_paths` keys, by default
        "train".
    output_take_and_give : dict[str, str] | None
        A dictionary mapping the original column names to the new column names.
        It acts as a filter as well.
    data_root : str | AnyPathT | None
        The root directory for the dataset. Paths in the split table are
        relative to it. If None, uses the bucket root.
    frames_per_second : float | None
        Frame rate to sample videos at. If None, videos are read at their native
        frame rate. Must be > 0.
    backend : BackendType
        The backend to use ("pandas" or "polars"), by default "polars".
    streaming : bool
        Whether to use streaming mode, by default False. Not supported.
    """

    dataset_name: str = "raincoast_drone"
    split: str = "train"
    output_take_and_give: dict[str, str] | None = None
    data_root: str | AnyPathT | None = None
    frames_per_second: float | None = Field(default=None, gt=0)
    backend: BackendType = "polars"
    streaming: bool = False


@register_dataset
class RaincoastDrone(VideoDatasetMixin, Dataset):
    """Raincoast drone videos of northern resident killer whales.

    Description
    -----------
    Drone footage of northern resident killer whales (NRKW) off British Columbia from the
    2025 field season, annotated with group and individual behaviors. Each row maps to
    one video with behavior annotations in the `selection_table` column. The selection table
    is formatted as one row per behavior state or point event, timed in seconds from the start
    of the video.

    Available Metadata Fields
    -------------------------

    **Video File Paths** (relative to `gs://esp-raincoast/`):
        - ``video_path``: The video that is decoded. This is the low-resolution `.LRF` proxy
          (1280x680) of the original `.MOV`, or the `.MOV` itself for the 7 clips that have
          no `.LRF`.
        - ``mov_video_path``: The original-resolution `.MOV`: up to 5120x2700.

    **Recording Metadata:**
        - ``obs_id``: Named after the first clip from the drone flight. An observation can
          span several clips.
        - ``flight``, ``date``: Drone flight and recording date.
        - ``drone_correction``: Seconds between the annotator's clock and the drone's clock.
        - ``num_frames``, ``native_fps``, ``duration``, ``width``, ``height``: Stream
          metadata of ``video_path``.
        - ``srt_path``: DJI telemetry subtitles (`.SRT`), empty where there are none.

    **Selection Table**
    The clip's annotations are stored in the ``selection_table`` column as tab-separated
    text, and returned as a `pd.DataFrame` in `_process`. It has the columns:
        - ``start_time``, ``end_time``: Seconds from the start of the video.
        - ``type``: ``state`` (a span) or ``point`` (an instant, ``start_time == end_time``).
        - ``subject``: Whale ID number, ``unknown_ID``, or ``group``.
        - ``behavior``: Behavior label.
        - ``other_individual``: Second whale's ID, if the behavior involves two whales.
        - ``separation_seen``, ``reunion_seen``: ``yes`` / ``no``, used with
          ``mc_separation``, ``group_split`` and ``calf_alone``.
        - ``nursing_successful``: ``success``, ``tentative`` or ``none``, for ``nursing``.
        - ``sharer_or_recipient``: ``sharer`` or ``recipient``, for ``prey_sharing``.
        - ``orientation``: ``side`` or ``belly_up``, for ``rolling``.
        - ``behavioral_category``: ``Group``, ``indiv``, ``indiv_social``,
          ``indiv_mouvement``, ``indiv_prey``, or ``0Synch`` for ``synch_timestamp``
          points used to sync clocks.
        - ``comment``: Annotator notes. If the start and stop rows of a state carry
          different notes, they are joined as ``"<start> | <stop>"``.

        Fields that don't apply to a row are missing (``NaN``).

    **Frame Sampling:**
        - ``start_frame``, ``end_frame``: Frame range to decode, by default the whole clip.
        - ``frame_stride``, ``sampled_fps``: Decoding stride and resulting frame rate, by
          default 1 and ``native_fps``. Overwritten when ``frames_per_second`` is set.

    **Split:**
        - ``split``: One of "train", "val" or "test". Whole recording days are kept in a
          single split.

    Available Splits
    ----------------
    - ``train``: Training set
    - ``val``: Validation set
    - ``test``: Test set
    - ``all``: Complete dataset (train + val + test)

    """

    info = DatasetInfo(
        name="raincoast_drone",
        owner="kai",
        split_paths={
            "all": f"{_ANNO_ROOT}/metadata/all.csv",
            "train": f"{_ANNO_ROOT}/metadata/train.csv",
            "val": f"{_ANNO_ROOT}/metadata/val.csv",
            "test": f"{_ANNO_ROOT}/metadata/test.csv",
        },
        version="0.2.0",
        description=(
            "Drone camera recordings of killer whales off the coast of British Columbia. "
            "Raincoast Conservation Foundation data collected by Valeria Vergara and team. "
        ),
        sources=["esp-raincoast"],
        license="CC BY-NC 4.0",
    )

    def __init__(
        self,
        split: str = "train",
        output_take_and_give: dict[str, str] | None = None,
        data_root: str | AnyPathT | None = None,
        frames_per_second: float | None = None,
        backend: BackendType = "polars",
    ) -> None:
        """Initialize the Raincoast drone video dataset.

        Parameters
        ----------
        split : str, optional
            The split to load, one of `info.split_paths` keys. By default "train".
        output_take_and_give : dict[str, str] | None, optional
            A dictionary mapping the original column names to the new column names.
            It acts as a filter as well.
        data_root : str | AnyPathT | None, optional
            Dataset root.
        frames_per_second : float | None, optional
            Frame rate to sample videos at. Each video's `frame_stride` is set to
            `max(1, round(native_fps / frames_per_second))` and its `sampled_fps`
            column to the resulting rate `native_fps / frame_stride`. If None, videos
            are read at their native frame rate.
        backend : BackendType, optional
            The backend to use ("pandas" or "polars"), by default "polars".

        Raises
        ------
        LookupError
            If `split` is not a key of `info.split_paths`.
        ValueError
            If `frames_per_second` is not a positive number, or if the loaded table
            fails `validate_video_table`.
        """  # noqa: DOC502 - ValueError is raised by _validate_frames_per_second
        self._validate_frames_per_second(frames_per_second)
        if split not in self.info.split_paths:
            raise LookupError(f"Invalid split: {split}. Expected one of {self.available_splits}")
        super().__init__(output_take_and_give, backend=backend)
        self.split = split
        self.data_root = anypath(_ROOT if data_root is None else data_root)
        self.fps = frames_per_second
        self._data = None
        self._load()

    def _load(self) -> None:
        """Read the split's table into the backend.

        If `frames_per_second` was set, `frame_stride` and `sampled_fps` are overwritten to
        sample each clip at that rate.

        Raises
        ------
        ValueError
            If the loaded table fails `validate_video_table`.
        """  # noqa: DOC502 - raised by `validate_video_table`, not directly
        location = self.info.split_paths[self.split]
        # Read empty strings as nulls but keep literal values such as "None"
        data = self._backend_class.from_csv(
            location, keep_default_na=False, na_values=[""], null_values=[]
        )
        validate_video_table(data)
        self._data = self._apply_frame_rate(data)

    @classmethod
    def from_config(
        cls, dataset_config: RaincoastDroneConfig
    ) -> tuple["RaincoastDrone", dict[str, Any]]:
        """Create a Dataset instance from a configuration.

        Parameters
        ----------
        dataset_config : RaincoastDroneConfig
            Configuration for the dataset. Its `split` must be one of
            `info.split_paths` keys.

        Returns
        -------
        tuple[RaincoastDrone, dict[str, Any]]
            A tuple containing the dataset instance and metadata.
            If the dataset_config contains transformations, they will be applied
            and the metadata will be returned as dict, otherwise an empty dict.

        Raises
        ------
        ValueError
            If `dataset_config.streaming` is True; streaming is not supported.
        """
        if dataset_config.streaming:
            raise ValueError("RaincoastDrone does not support streaming.")
        ds = cls(
            split=dataset_config.split,
            output_take_and_give=dataset_config.output_take_and_give,
            data_root=dataset_config.data_root,
            frames_per_second=getattr(dataset_config, "frames_per_second", None),
            backend=dataset_config.backend,
        )

        if dataset_config.transformations:
            transform_metadata = ds.apply_transformations(dataset_config.transformations)
            return ds, transform_metadata

        return ds, {}

    def _process(self, row: dict[str, Any]) -> dict[str, Any]:
        """Decode a row's clip and apply `output_take_and_give`.

        Parameters
        ----------
        row : dict[str, Any]
            A row of the split table, including the clip columns.

        Returns
        -------
        dict[str, Any]
            The row with the decoded clip under `video`, a `uint8` `np.ndarray` of
            shape `(num_frames, 3, height, width)`. If the row's `selection_table`
            is requested, it is parsed into a `pd.DataFrame`.
        """
        row["video"] = read_video_at_frames(
            self.data_root / row["video_path"],
            start_frame=int(row["start_frame"]),
            end_frame=int(row["end_frame"]),
            stride=int(row["frame_stride"]),
        )

        if "selection_table" in row:
            row["selection_table"] = pd.read_csv(StringIO(row["selection_table"]), sep="\t")

        if self.output_take_and_give:
            return {new: row[old] for old, new in self.output_take_and_give.items()}
        return row
