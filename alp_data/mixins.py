import logging
from typing import Any, Iterator

from alp_data.backends import DataBackend
from alp_data.dataset import DatasetInfo
from alp_data.transforms import validate_video_table

logger = logging.getLogger("alp_data")


class VideoDatasetMixin:
    """Shared behavior for video datasets that subclass from `Dataset`.

    Implements `columns`, `available_splits`, `__len__`, `__getitem__`, `__iter__`
    and `__str__`, and provides helpers for validating the table and handling the
    frame rate. Loading the backend (`_load`) and decoding a row (`_process`) must be
    defined in the video dataset class itself.

    The host class must:

    - set `split`, `frames_per_second` and `_data` (the loaded backend) before use;
    - define `info` with `split_paths`, mapping each split name to the path to its table;
    - do `self._data = _prepare_video_table(data)` in `_load` to validate the backend and
      prepare columns for video sampling;
    - implement `_process(row)`, which turns a backend row into a sample.

    Attributes
    ----------
    split : str
        The loaded split.
    frames_per_second : float | None
        Target frame rate, or None to read videos at their native rate.
    """

    info: DatasetInfo
    split: str
    frames_per_second: float | None
    _data: DataBackend | None

    @staticmethod
    def _validate_frames_per_second(frames_per_second: float | None) -> None:
        """Check that a requested frame rate is None or a positive number.

        Parameters
        ----------
        frames_per_second : float | None
            The requested frame rate.

        Raises
        ------
        ValueError
            If `frames_per_second` is not None and not a positive number.
        """
        if frames_per_second is not None and (
            isinstance(frames_per_second, bool)
            or not isinstance(frames_per_second, (int, float))
            or frames_per_second <= 0
        ):
            raise ValueError(f"frames_per_second must be a number > 0, got {frames_per_second!r}")

    def _prepare_video_table(self, data: DataBackend) -> DataBackend:
        """Validate the split table, then set each clip's `frame_stride` and `sampled_fps`
        so that the clip gets sampled at `self.frames_per_second`.

        The table is first checked with `validate_video_table`, so every `native_fps` is
        non-null and > 0. Each clip's `frame_stride` then gets set to
        `max(1, round(native_fps / self.frames_per_second))` and its `sampled_fps` to the
        resulting rate `native_fps / frame_stride`. A warning is logged for each native
        frame rate where `sampled_fps` is off from `self.frames_per_second` by more than 1%.

        Parameters
        ----------
        data : DataBackend
            The split table.

        Returns
        -------
        DataBackend
            The table with `frame_stride` and `sampled_fps` overwritten.

        Raises
        ------
        ValueError
            If `data` fails `validate_video_table`.
        """  # noqa: DOC502 - raised by `validate_video_table`, not directly
        validate_video_table(data)
        if self.frames_per_second is None:
            return data
        native_fps = [float(f) for f in data.unwrap["native_fps"]]
        strides = [max(1, round(f / self.frames_per_second)) for f in native_fps]
        sampled_fps = [f / s for f, s in zip(native_fps, strides, strict=True)]
        # Rounding merges fps values that differ only by float noise in the table
        off_target = {
            (round(f, 6), s, round(e, 6))
            for f, s, e in zip(native_fps, strides, sampled_fps, strict=True)
            if abs(e - self.frames_per_second) > 1e-2 * self.frames_per_second
        }
        for f, s, e in sorted(off_target):
            logger.warning(
                "frames_per_second=%s does not divide native_fps=%.6g; sampling at %.4g fps "
                "(stride %d)",
                self.frames_per_second,
                f,
                e,
                s,
            )
        data = data.add_column("frame_stride", strides)
        return data.add_column("sampled_fps", sampled_fps)

    @property
    def columns(self) -> list[str]:
        """Return the columns of the dataset.

        Returns
        -------
        list[str]
            The columns of the table corresponding to the current split.
        """
        return list(self._data.columns)

    @property
    def available_splits(self) -> list[str]:
        """Return the available splits of the dataset.

        Returns
        -------
        list[str]
            The keys of `info.split_paths`.
        """
        return list(self.info.split_paths.keys())

    def __len__(self) -> int:
        """Return the number of samples in the dataset.

        Returns
        -------
        int
            Number of samples in the current split.
        """
        return len(self._data)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Get a specific sample from the dataset.

        Parameters
        ----------
        idx : int
            Index of the sample to get.

        Returns
        -------
        dict[str, Any]
            The sample as returned by the host video dataset class's `_process`.

        Raises
        ------
        IndexError
            If `idx` is out of range.
        """
        if not -len(self) <= idx < len(self):
            raise IndexError(f"Index {idx} out of range for dataset of size {len(self)}")
        return self._process(self._data[idx])

    def __iter__(self) -> Iterator[dict[str, Any]]:
        """Iterate over samples in the dataset.

        Yields
        ------
        dict[str, Any]
            Each sample in the dataset, as returned by the host class's `_process`.
        """
        for row in self._data:
            yield self._process(row)

    def __str__(self) -> str:
        """Return a string representation of the dataset.

        Returns
        -------
        str
            A string representation of the dataset including its name, version,
            split, size and sources.
        """
        sources = self.info.sources
        if isinstance(sources, str):
            sources = [sources]
        return (
            f"{self.info.name} (v{self.info.version}), split='{self.split}'\n"
            f"  Rows: {len(self)}\n"
            f"  Description: {self.info.description}\n"
            f"  Sources: {', '.join(sources)}\n"
            f"  License: {self.info.license}\n"
            f"  Available splits: {', '.join(self.available_splits)}"
        )
