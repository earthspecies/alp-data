"""Format OpenWhistle (Mustun, Semenzin et al. 2026) from Hugging Face for alp-data.

The three source repos store audio bytes inside parquet files. This script
writes every clip out as an audio file, byte-for-byte as stored (no decoding or
re-encoding), and one CSV per split holding the relative audio path
(``audio_path``) and the labels, following ``docs/dataset-conventions.md``.
Everything else (F0 tracks, spectrogram images, timing metadata, the
``*-review-sample`` configs) is left out.

Output layout under ``--out``::

    classification/<config>_{train,validation,test}.csv   (every non-review config)
    classification/audio/<whistle_name>.wav   (shared by the configs)
    detection/{train,validation,test}.csv
    detection/audio/<name>.wav
    pretraining/{train,validation}.csv
    pretraining/audio/pretraining_<split>_<index>.wav

Usage (``pandas`` is already a dependency of alp-data; ``datasets`` is not)::

    uv run --with datasets python format_openwhistle.py --subset detection \
        --out ~/openwhistle/v0.1.0
    gsutil -m rsync -r ~/openwhistle/v0.1.0 gs://esp-data-ingestion/openwhistle/v0.1.0

Source: https://huggingface.co/collections/dolphinteam/neurips26-openwhistle
"""

import argparse
import hashlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd
from datasets import Audio, get_dataset_config_names, load_dataset

REPOS = {
    "classification": "dolphinteam/OpenWhistle-Classification-Finetuning",
    "detection": "dolphinteam/OpenWhistle-Detection-Finetuning",
    "pretraining": "dolphinteam/OpenWhistle-Pretraining",
}
# Order of the multi-label vector, from the Detection dataset card.
DETECTION_CLASSES = ("SW_Neo", "SW_Luna", "SW_Nikita", "SW_Nana", "SW_Yosefa", "SW_Dana", "NSW_1")
MAGIC_TO_EXT = {b"RIFF": ".wav", b"fLaC": ".flac", b"OggS": ".ogg"}


def iter_rows(
    repo: str, config: str | None, split: str, columns: list[str]
) -> Iterator[dict[str, Any]]:
    """
    Stream rows of one split with audio left as raw bytes.

    Parameters
    ----------
    repo : str
        Hugging Face dataset repo id.
    config : str | None
        Config (subset) name, or None for the default config.
    split : str
        Split name.
    columns : list[str]
        Columns to keep. Must include ``audio``.

    Yields
    ------
    dict[str, Any]
        One row. Class-label columns are converted from integers to their names.
    """
    ds = load_dataset(repo, config, split=split, streaming=True)
    features = ds.features
    ds = ds.select_columns(columns).cast_column("audio", Audio(decode=False))
    for row in ds:
        for col, value in row.items():
            names = getattr(features[col], "names", None) if features else None
            if names is not None and isinstance(value, int):
                row[col] = names[value]
        yield row


def write_audio(audio: dict[str, Any], audio_dir: Path, stem: str) -> str:
    """
    Write one clip's stored bytes to disk and return its path relative to the CSV.

    Parameters
    ----------
    audio : dict[str, Any]
        The undecoded ``audio`` cell, with a ``bytes`` entry.
    audio_dir : Path
        Directory the file is written to.
    stem : str
        File name without extension.

    Returns
    -------
    str
        ``audio/<stem><ext>``.

    Raises
    ------
    ValueError
        If the row has no embedded bytes, the container format is not
        recognised, or a file of the same name already exists with different
        content.
    """
    data = audio.get("bytes")
    if not data:
        raise ValueError(f"{stem}: no embedded audio bytes (path={audio.get('path')})")
    ext = MAGIC_TO_EXT.get(data[:4])
    if ext is None:
        raise ValueError(f"{stem}: unrecognised audio container, first bytes {data[:4]!r}")

    out_fp = audio_dir / f"{stem}{ext}"
    if out_fp.exists():
        if hashlib.sha256(out_fp.read_bytes()).digest() != hashlib.sha256(data).digest():
            raise ValueError(f"{out_fp.name}: same file name, different audio content")
    else:
        out_fp.write_bytes(data)
    return f"{audio_dir.name}/{out_fp.name}"


def write_csv(rows: list[dict[str, Any]], out_fp: Path) -> None:
    """
    Write one split manifest and print a one-line summary.

    Parameters
    ----------
    rows : list[dict[str, Any]]
        Manifest rows.
    out_fp : Path
        Destination CSV.

    Raises
    ------
    ValueError
        If two rows of the split point at the same audio file.
    """
    df = pd.DataFrame(rows)
    if df["audio_path"].duplicated().any():
        dupes = df.loc[df["audio_path"].duplicated(), "audio_path"].head(5).tolist()
        raise ValueError(f"{out_fp.name}: duplicate audio paths within a split, e.g. {dupes}")
    df.to_csv(out_fp, index=False)
    print(f"  wrote {out_fp.name}: {len(df)} rows")


def format_detection(out_dir: Path) -> None:
    """
    Format the Detection repo.

    Parameters
    ----------
    out_dir : Path
        Output directory for this subset.

    Each window is labelled with `binary_label` (`whistle` or `noise`) and
    `whistle_type`: the single whistle type present, or `noise` for background
    windows. The source stores the type as a multi-hot vector, but no window
    holds more than one type, so it is written as one column.

    Raises
    ------
    ValueError
        If a label vector does not have one entry per class in `DETECTION_CLASSES`,
        or if a window has more than one whistle type set.
    """
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation", "test"):
        rows = []
        for row in iter_rows(
            REPOS["detection"], None, split, ["audio", "name", "binary_label", "label"]
        ):
            if len(row["label"]) != len(DETECTION_CLASSES):
                raise ValueError(f"{row['name']}: label vector has {len(row['label'])} entries")
            present = [c for c, v in zip(DETECTION_CLASSES, row["label"], strict=True) if v]
            if len(present) > 1:
                raise ValueError(f"{row['name']}: more than one whistle type set: {present}")
            rows.append(
                {
                    "audio_path": write_audio(row["audio"], audio_dir, Path(row["name"]).stem),
                    "binary_label": row["binary_label"],
                    "whistle_type": present[0] if present else "noise",
                }
            )
        write_csv(rows, out_dir / f"{split}.csv")


def format_classification(out_dir: Path) -> None:
    """
    Format the Classification repo and check that splits do not share sessions.

    Configs are read from the repo rather than hard-coded, skipping the
    ``*-review-sample`` ones.

    The session name (``name`` on Hugging Face) is read for the check only and
    is not written to the CSVs.

    Parameters
    ----------
    out_dir : Path
        Output directory for this subset.
    """
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    session_split: dict[str, set[str]] = {}
    configs = [
        c
        for c in get_dataset_config_names(REPOS["classification"])
        if not c.endswith("review-sample")
    ]
    print(f"  configs: {configs}")
    for config in configs:
        for split in ("train", "validation", "test"):
            rows = []
            for row in iter_rows(
                REPOS["classification"], config, split, ["audio", "whistle_name", "name", "label"]
            ):
                session_split.setdefault(row["name"], set()).add(split)
                rows.append(
                    {
                        "audio_path": write_audio(row["audio"], audio_dir, row["whistle_name"]),
                        "whistle_type": row["label"],
                    }
                )
            write_csv(rows, out_dir / f"{config}_{split}.csv")

    leaky = {s: sorted(v) for s, v in session_split.items() if len(v) > 1}
    if leaky:
        print(f"  WARNING: {len(leaky)} sessions are in different splits across configs,")
        print(f"  so mixing configs between train and test leaks. e.g. {list(leaky.items())[:5]}")
    else:
        print(f"  session check: {len(session_split)} sessions, each in one split across configs")


def format_pretraining(out_dir: Path) -> None:
    """
    Format the Pretraining repo. Clips have no id, so files are named by split and index.

    Parameters
    ----------
    out_dir : Path
        Output directory for this subset.
    """
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation"):
        rows = []
        for i, row in enumerate(iter_rows(REPOS["pretraining"], "default", split, ["audio"])):
            stem = f"pretraining_{split}_{i:06d}"
            rows.append({"audio_path": write_audio(row["audio"], audio_dir, stem)})
            if (i + 1) % 2000 == 0:
                print(f"  {split}: {i + 1} clips")
        write_csv(rows, out_dir / f"{split}.csv")


FORMATTERS = {
    "detection": format_detection,
    "classification": format_classification,
    "pretraining": format_pretraining,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--subset", choices=sorted(FORMATTERS), required=True)
    parser.add_argument("--out", type=Path, required=True, help="Local openwhistle/v0.1.0 folder")
    args = parser.parse_args()

    subset_dir = args.out.expanduser() / args.subset
    print(f"Formatting {REPOS[args.subset]} -> {subset_dir}")
    FORMATTERS[args.subset](subset_dir)
