"""Build the Raincoast drone video v0.2.0 split tables from the raw 2025 drone behaviour export.

This script organizes all behavior annotations for a video into a single selection table
so that, in the new split tables, each video just gets one row, and all behaviors are summarized
in that row's selection table, which can be unrolled downstream if desired.

The script renames some columns and drops the R row index, the annotator's Windows paths
(`media_file_name`), and the raw event timestamps, which are replaced by times relative to
each clip. It also assigns train/test/val splits to each row from a preexisting splits.csv.

Format of original 2025 drone behavior export
---------------------------------------------
One row per annotation *event* (a `START`, `STOP` or `POINT`), stamped in wall-clock time
(`time_corrected`). An *observation* (`observation_id`, a BORIS session named after its first
clip) can span several video files (`media_file_name`), because the drone splits continuous footage
into shorter clips.

Transformations
---------------
- Handle missing values ('NA' and the one instance of "None" under `nursing_successful`).
- Rewrite file paths to match relative paths from the bucket root. `video_path` is the clip's
  LRF proxy, or its MOV where there is no LRF.
- Probe the video at `video_path` for `num_frames`, `native_fps`, `duration`, `width` and `height`.
- Calculate times for behaviors in selection table as `time_corrected - drone_correction`.
  A clip starts at the time in its MOV filename (`_<MMDDYYYY>_<HHMMSS>.MOV`).
- Pair `START`s and `STOP`s into states per (`observation_id`, `subject`, `behavior`).
  A `POINT` is a span with `start == end`. Annotation columns are taken from the `START` row,
  falling back to the `STOP` row. If START and STOP rows have different comments, they are joined
  as `"<start> | <stop>"`.

Usage:
    uv run python scripts/data_preprocessing_scripts/raincoast_drone_by_video.py
    # check the output without uploading
    uv run python scripts/data_preprocessing_scripts/raincoast_drone_by_video.py --out-dir <dir>
"""

import argparse
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from alp_data.io import anypath, filesystem_from_path
from alp_data.io.video_utils import get_video_info

RAW_CSV = "gs://esp-raincoast/2025/annotation/Drone_video/drone_behaviour_20260424.csv"
SPLITS_CSV = "gs://esp-data-ingestion/raincoast/splits.csv"
OUT_DIR = "gs://esp-data-ingestion/raincoast/v0.2.0/metadata"
#: Paths in the output tables are relative to this.
DATA_ROOT = "gs://esp-raincoast"
VIDEO_PREFIX = "2025/raw/NRKW"
SPLITS = ("train", "val", "test")

#: Written by R as the literal `NA`; anything else is a real value.
NA_VALUES = ["NA"]
#: Labels that a default `read_csv` would otherwise turn into a missing value.
RENAMED_LABELS = {"nursing_successful": {"None": "none"}}
#: Annotation columns carried from the events onto each span.
PAYLOAD_COLUMNS = [
    "other_individual",
    "separation_seen",
    "reunion_seen",
    "nursing_successful",
    "sharer_or_recipient",
    "orientation",
    "behavioral_category",
    "comment",
]
SELECTION_COLUMNS = [
    "start_time",
    "end_time",
    "type",
    "subject",
    "behavior",
    *PAYLOAD_COLUMNS,
]
#: Raw columns constant within a video, kept as video-level columns.
VIDEO_LEVEL_COLUMNS = ["observation_id", "media_file_name", "flight", "date", "drone_correction"]
OUTPUT_COLUMNS = [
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
    "start_frame",
    "end_frame",
    "frame_stride",
    "sampled_fps",
]

#: Everything below this in the annotator's Windows path mirrors `VIDEO_PREFIX`.
_LOCAL_ROOT = re.compile(r"0_Raw/2025/NRKW/(.+)$")
#: `<stem>_<MMDDYYYY>_<HHMMSS>.<ext>`
_CLIP_NAME = re.compile(r"(?P<stem>.+)_(?P<date>\d{8})_(?P<time>\d{6})\.(?P<ext>\w+)$")


def read_events(path: str) -> pd.DataFrame:
    """Read the raw export and clean its missing values and labels.

    Parameters
    ----------
    path : str
        Path or URI of the raw export.

    Returns
    -------
    pd.DataFrame
        The events, indexed by `raw_row` (the R row index, also kept as a column).

    Raises
    ------
    ValueError
        If `raw_row` is not unique.
    """
    with filesystem_from_path(path).open(str(anypath(path)), "r") as f:
        events = pd.read_csv(f, keep_default_na=False, na_values=NA_VALUES)
    events = events.rename(columns={"Unnamed: 0": "raw_row"})
    if not events["raw_row"].is_unique:
        raise ValueError("raw_row must be unique")
    events["comment"] = events["comment"].str.replace("\r\n", "\n").str.replace("\r", "\n")
    for column, labels in RENAMED_LABELS.items():
        events[column] = events[column].replace(labels)
    return events.set_index("raw_row", drop=False)


def clip_key(name: str) -> str | None:
    """Key a clip filename by `<stem>_<MMDDYYYY>`, ignoring its time and extension.

    Parameters
    ----------
    name : str
        Clip filename or path.

    Returns
    -------
    str | None
        The key, or None if the name has no `_<MMDDYYYY>_<HHMMSS>.<ext>` suffix.
    """
    match = _CLIP_NAME.search(str(name).rsplit("/", 1)[-1])
    return f"{match['stem']}_{match['date']}" if match else None


def srt_key(path: str) -> str | None:
    """Key a clip path by its folder and `<stem>`, ignoring its date, time and extension.

    A clip's `.SRT` sits next to its MOV and shares its stem (e.g. `DJI_0408_F01`), but
    its date and time suffix differ from the MOV's, so `clip_key` can't pair them.

    Parameters
    ----------
    path : str
        Clip path or URI.

    Returns
    -------
    str | None
        `<folder>/<stem>`, or None if the name has no `_<MMDDYYYY>_<HHMMSS>.<ext>` suffix.
    """
    folder, _, name = str(path).rpartition("/")
    match = _CLIP_NAME.search(name)
    return f"{folder.removeprefix(f'{DATA_ROOT}/')}/{match['stem']}" if match else None


def clip_start_time(name: str) -> pd.Timestamp:
    """Read a clip's start time on the drone clock from its filename.

    Parameters
    ----------
    name : str
        Clip filename or path, ending in `_<MMDDYYYY>_<HHMMSS>.<ext>`.

    Returns
    -------
    pd.Timestamp
        The encoded start time, or `pd.NaT` if the name does not carry one.
    """
    match = _CLIP_NAME.search(str(name).rsplit("/", 1)[-1])
    if not match:
        return pd.NaT
    return pd.to_datetime(match["date"] + match["time"], format="%m%d%Y%H%M%S")


def index_bucket(prefix: str = f"{DATA_ROOT}/{VIDEO_PREFIX}") -> dict[str, dict[str, str]]:
    """Index the bucket's clip files by extension and `clip_key`.

    Parameters
    ----------
    prefix : str, optional
        Bucket prefix to search, by default the 2025 NRKW raw folder.

    Returns
    -------
    dict[str, dict[str, str]]
        Maps `"MOV"` and `"LRF"` to `{clip_key: path relative to DATA_ROOT}`, and
        `"SRT"` to `{srt_key: path relative to DATA_ROOT}`.

    Raises
    ------
    ValueError
        If two files of one extension share a key.
    """
    listing = subprocess.run(
        ["gsutil", "ls", f"{prefix}/**"], check=True, capture_output=True, text=True
    ).stdout.splitlines()
    index: dict[str, dict[str, str]] = {"MOV": {}, "LRF": {}, "SRT": {}}
    for uri in listing:
        ext = uri.rsplit(".", 1)[-1]
        key = srt_key(uri) if ext == "SRT" else clip_key(uri)
        if ext not in index or key is None:
            continue
        if key in index[ext]:
            raise ValueError(f"Two .{ext} files share the key {key}")
        index[ext][key] = uri.removeprefix(f"{DATA_ROOT}/")
    return index


def resolve_mov(media_file_name: str, movs: dict[str, str]) -> str | None:
    """Find the bucket MOV of a clip named by the annotator.

    The Windows path below `0_Raw/2025/NRKW/` is tried first. Rows logged from a
    differently organised drive, or naming the LRF proxy, fall back to `clip_key`.

    Parameters
    ----------
    media_file_name : str
        Path as recorded by the annotator.
    movs : dict[str, str]
        The `"MOV"` entry of `index_bucket`.

    Returns
    -------
    str | None
        The MOV path relative to `DATA_ROOT`, or None if nothing matched.
    """
    direct = _LOCAL_ROOT.search(media_file_name)
    if direct and (path := f"{VIDEO_PREFIX}/{direct.group(1)}") in movs.values():
        return path
    return movs.get(clip_key(media_file_name))


def video_table(events: pd.DataFrame, index: dict[str, dict[str, str]]) -> pd.DataFrame:
    """Build one row per annotated clip with its bucket paths.

    Parameters
    ----------
    events : pd.DataFrame
        Events from `read_events`.
    index : dict[str, dict[str, str]]
        Bucket index from `index_bucket`.

    Returns
    -------
    pd.DataFrame
        One row per `media_file_name` with `VIDEO_LEVEL_COLUMNS`, `mov_video_path`,
        `video_path`, `srt_path` and `clip_start`.

    Raises
    ------
    ValueError
        If a video-level column varies within a video, if a clip has no MOV in the
        bucket, or if two annotated names resolve to the same MOV.
    """
    # One event's `media_file_name` is the literal "Not found". It names no clip, so it
    # gets no row here, but the event is still placed: spans are placed by
    # `observation_id` and time, not by the clip the annotator recorded.
    named = events["media_file_name"].map(clip_key).notna()
    videos = events.loc[named, VIDEO_LEVEL_COLUMNS].drop_duplicates()
    if videos["media_file_name"].duplicated().any():
        raise ValueError("Video-level columns vary within a video")
    videos = videos.reset_index(drop=True)

    videos["mov_video_path"] = [resolve_mov(m, index["MOV"]) for m in videos["media_file_name"]]
    unresolved = videos.loc[videos["mov_video_path"].isna(), "media_file_name"].tolist()
    if unresolved:
        raise ValueError(f"No MOV in the bucket for {unresolved}")
    if videos["mov_video_path"].duplicated().any():
        raise ValueError("Two annotated names resolve to the same MOV")

    keys = videos["mov_video_path"].map(clip_key)
    videos["video_path"] = keys.map(index["LRF"]).fillna(videos["mov_video_path"])
    videos["srt_path"] = videos["mov_video_path"].map(srt_key).map(index["SRT"])
    videos["clip_start"] = videos["mov_video_path"].map(clip_start_time)
    return videos


def probe(paths: list[str], workers: int = 16) -> pd.DataFrame:
    """Read each video's stream metadata from its container header.

    Parameters
    ----------
    paths : list[str]
        Video paths relative to `DATA_ROOT`.
    workers : int, optional
        Number of concurrent probes, by default 16.

    Returns
    -------
    pd.DataFrame
        Indexed by path, with `num_frames`, `native_fps`, `duration`, `width` and
        `height`.
    """  # noqa: DOC502 - probe failures propagate from `get_video_info`

    def one(path: str) -> dict[str, float | int]:
        info = get_video_info(f"{DATA_ROOT}/{path}")
        return {
            "num_frames": info["num_frames"],
            "native_fps": info["average_fps"],
            "duration": info["duration"],
            "width": info["width"],
            "height": info["height"],
        }

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(one, paths))
    return pd.DataFrame(rows, index=paths)


def event_times(events: pd.DataFrame) -> pd.Series:
    """Put event timestamps on the drone clock.

    Parameters
    ----------
    events : pd.DataFrame
        Events with `time_corrected` and `drone_correction`.

    Returns
    -------
    pd.Series
        `time_corrected - drone_correction`, `pd.NaT` where either is missing.
    """
    return pd.to_datetime(events["time_corrected"]) - pd.to_timedelta(
        events["drone_correction"], unit="s"
    )


def merge_comments(start: pd.Series, stop: pd.Series) -> pd.Series:
    """Combine the comments left on a `START` and its `STOP`.

    Parameters
    ----------
    start, stop : pd.Series
        Comments from the paired rows, aligned by position.

    Returns
    -------
    pd.Series
        Whichever end carries text, or `"<start> | <stop>"` when both do and differ.
    """
    both = start.notna() & stop.notna() & start.ne(stop)
    return start.fillna(stop).mask(both, start.str.cat(stop, sep=" | "))


def behaviour_spans(events: pd.DataFrame) -> pd.DataFrame:
    """Turn events into spans: paired `START`/`STOP` states and `POINT`s.

    Events are paired within each (`observation_id`, `subject`, `behavior`), last in,
    first out. `subject` is part of the key because two animals can show one behaviour at
    once, interleaving their `START`s and `STOP`s. Unpaired events are left out.

    Parameters
    ----------
    events : pd.DataFrame
        Events from `read_events`, indexed by `raw_row`.

    Returns
    -------
    pd.DataFrame
        One row per span with `obs_id`, `subject`, `behavior`, `type`, `start`, `end`
        (drone clock), `raw_start_row`, `raw_stop_row` and `PAYLOAD_COLUMNS`.
    """
    timed = events.assign(t=event_times(events)).dropna(subset=["t"])

    pairs = []
    states = timed[timed["behavior_type"].isin(["START", "STOP"])]
    for _, rows in states.groupby(["observation_id", "subject", "behavior"], dropna=False):
        open_starts: list[int] = []
        for row in rows.itertuples():
            if row.behavior_type == "START":
                open_starts.append(row.Index)
            elif open_starts:
                pairs.append((open_starts.pop(), row.Index, "state"))
    points = timed.index[timed["behavior_type"].eq("POINT")]
    pairs += [(i, i, "point") for i in points]

    spans = pd.DataFrame(pairs, columns=["raw_start_row", "raw_stop_row", "type"])
    first = timed.loc[spans["raw_start_row"]].reset_index(drop=True)
    second = timed.loc[spans["raw_stop_row"]].reset_index(drop=True)
    spans["obs_id"] = first["observation_id"]
    spans["subject"] = first["subject"]
    spans["behavior"] = first["behavior"]
    spans["start"] = first["t"]
    spans["end"] = second["t"]
    spans[PAYLOAD_COLUMNS] = first[PAYLOAD_COLUMNS].fillna(second[PAYLOAD_COLUMNS])
    spans["comment"] = merge_comments(first["comment"], second["comment"])
    return spans


def place_in_clips(spans: pd.DataFrame, videos: pd.DataFrame, decimals: int = 3) -> pd.DataFrame:
    """Locate every span in each clip of its observation that it overlaps.

    Parameters
    ----------
    spans : pd.DataFrame
        Spans from `behaviour_spans`.
    videos : pd.DataFrame
        Clips with `observation_id`, `media_file_name`, `clip_start` and `duration`.
    decimals : int, optional
        Places to round offsets to, by default 3.

    Returns
    -------
    pd.DataFrame
        The span columns plus `media_file_name`, `start_time` and `end_time`, one row per
        (span, overlapping clip), sorted by clip and time. Offsets lie in
        `[0, duration]`.
    """
    bounds = videos[["observation_id", "media_file_name", "clip_start", "duration"]].rename(
        columns={"observation_id": "obs_id"}
    )
    bounds["clip_end"] = bounds["clip_start"] + pd.to_timedelta(bounds["duration"], unit="s")
    pairs = spans.merge(bounds, on="obs_id")

    overlaps = pairs["start"].lt(pairs["clip_end"]) & pairs["end"].gt(pairs["clip_start"])
    instant = (
        pairs["start"].eq(pairs["end"])
        & pairs["clip_start"].le(pairs["start"])
        & pairs["start"].lt(pairs["clip_end"])
    )
    hits = pairs[overlaps | instant].copy()

    duration = hits["duration"].round(decimals)
    for col, src in (("start_time", "start"), ("end_time", "end")):
        offset = (hits[src] - hits["clip_start"]).dt.total_seconds().round(decimals)
        hits[col] = offset.clip(lower=0).clip(upper=duration)
    return hits.sort_values(
        ["media_file_name", "start_time", "end_time", "raw_start_row"],
        ignore_index=True,
        kind="stable",
    )


def selection_tables(placed: pd.DataFrame, videos: pd.DataFrame) -> pd.Series:
    """Write each clip's spans as tab-separated text.

    Parameters
    ----------
    placed : pd.DataFrame
        Output of `place_in_clips`.
    videos : pd.DataFrame
        Clips with `media_file_name`.

    Returns
    -------
    pd.Series
        One selection table per row of `videos`, header-only for clips with no spans.

    Raises
    ------
    ValueError
        If a value contains a tab, which would corrupt the embedded table.
    """
    text = placed[SELECTION_COLUMNS]
    for column in text.select_dtypes(include="object"):
        if text[column].astype("string").str.contains("\t", na=False).any():
            raise ValueError(f"{column} contains a tab, which would break the table")
    tables = {
        name: sub[SELECTION_COLUMNS].to_csv(sep="\t", index=False, na_rep="NA")
        for name, sub in placed.groupby("media_file_name", sort=False)
    }
    header = "\t".join(SELECTION_COLUMNS) + "\n"
    return videos["media_file_name"].map(tables).fillna(header)


def build(raw_csv: str, splits_csv: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build the output table from the raw export and the splits.

    Parameters
    ----------
    raw_csv : str
        Path or URI of the raw export.
    splits_csv : str
        Path or URI of the `obs_id,split` table.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
        The output table (`OUTPUT_COLUMNS`, one row per clip), the placed spans, and the
        events that were not placed.

    Raises
    ------
    ValueError
        If an observation has no split or a split name is unknown.
    """
    events = read_events(raw_csv)
    videos = video_table(events, index_bucket())
    meta = probe(videos["video_path"].tolist())
    videos = videos.join(meta, on="video_path")

    spans = behaviour_spans(events)
    placed = place_in_clips(spans, videos)
    used = set(placed["raw_start_row"]) | set(placed["raw_stop_row"])
    unplaced = events[~events["raw_row"].isin(used)]

    with filesystem_from_path(splits_csv).open(str(anypath(splits_csv)), "r") as f:
        splits = pd.read_csv(f).set_index("obs_id")["split"]
    videos["split"] = videos["observation_id"].map(splits)
    missing = videos.loc[videos["split"].isna(), "observation_id"].unique().tolist()
    if missing:
        raise ValueError(f"Observations without a split: {missing}")
    unknown = set(videos["split"]) - set(SPLITS)
    if unknown:
        raise ValueError(f"Unknown split names: {sorted(unknown)}")

    videos["selection_table"] = selection_tables(placed, videos)
    videos = videos.rename(columns={"observation_id": "obs_id"})
    videos["num_frames"] = videos["num_frames"].astype(int)
    videos["start_frame"] = 0
    videos["end_frame"] = videos["num_frames"]
    videos["frame_stride"] = 1
    videos["sampled_fps"] = videos["native_fps"]
    out = videos.sort_values(["clip_start", "mov_video_path"], ignore_index=True)
    return out[OUTPUT_COLUMNS], placed, unplaced


def report(out: pd.DataFrame, placed: pd.DataFrame, unplaced: pd.DataFrame) -> None:
    """Print a summary of the output and every event that was not placed.

    Parameters
    ----------
    out : pd.DataFrame
        The output table.
    placed : pd.DataFrame
        The placed spans.
    unplaced : pd.DataFrame
        Events that ended up in no selection table.
    """
    n_lrf = out["video_path"].str.endswith(".LRF").sum()
    print(f"{len(out)} videos ({n_lrf} LRF, {len(out) - n_lrf} MOV fallback)")
    print(f"{out['srt_path'].isna().sum()} videos without an SRT")
    print(
        f"{len(placed)} selection table rows: {placed['type'].eq('state').sum()} state, "
        f"{placed['type'].eq('point').sum()} point"
    )
    empty = out["selection_table"].str.count("\n").eq(1).sum()
    print(f"{empty} videos with an empty selection table")
    print(f"{len(unplaced)} events not placed in any clip:")
    if len(unplaced):
        cols = ["raw_row", "observation_id", "subject", "behavior", "behavior_type"]
        print(unplaced[cols + ["time_corrected"]].to_string(index=False))
    print(out["split"].value_counts().to_string())


def write(df: pd.DataFrame, dst: str, tmp_dir: str) -> None:
    """Write a table locally or, via `gsutil`, to GCS.

    Parameters
    ----------
    df : pd.DataFrame
        Table to write.
    dst : str
        Destination path or `gs://` URI.
    tmp_dir : str
        Scratch directory for the local copy.
    """
    local = Path(tmp_dir) / Path(dst).name
    df.to_csv(local, index=False)
    if dst.startswith("gs://"):
        subprocess.run(["gsutil", "cp", str(local), dst], check=True)
    else:
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(local, dst)
    print(f"wrote {dst} ({len(df)} rows)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw-csv", default=RAW_CSV)
    parser.add_argument("--splits-csv", default=SPLITS_CSV)
    parser.add_argument("--out-dir", default=OUT_DIR, help="Local dir or gs:// prefix.")
    args = parser.parse_args()

    out, placed, unplaced = build(args.raw_csv, args.splits_csv)
    report(out, placed, unplaced)
    with tempfile.TemporaryDirectory() as tmp_dir:
        for name in SPLITS:
            write(out[out["split"] == name], f"{args.out_dir}/{name}.csv", tmp_dir)
        write(out, f"{args.out_dir}/all.csv", tmp_dir)


if __name__ == "__main__":
    main()
