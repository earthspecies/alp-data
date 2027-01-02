"""Plot a video frame-rate / clip-duration sweep from `video_sweep.py`.

Usage:
    uv run python scripts/benchmarks/plot_video_sweep.py <results.csv> <out-dir>
"""

import json
import logging
from pathlib import Path

import click
import matplotlib.pyplot as plt
import pandas as pd
from benchmark_utils import save_and_log, set_logging_config

set_logging_config()
logger = logging.getLogger("plot_video_sweep")

# Ordinal blue ramp, light (small value) to dark (large value), with distinct markers
# so the series do not rely on color alone. More than four values reuse shades.
RAMP = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
MARKERS = ["o", "s", "^", "D"]
TEXT = "#3d3d3d"
GRID = "#e5e5e5"
LABEL_SIZE = 15
TICK_SIZE = 13


def _clip_duration(transformations: str) -> float:
    """Read the split_clip `clip_duration` from a results row's `transformations`.

    Parameters
    ----------
    transformations : str
        The row's `transformations`, a JSON list of transformation configs.

    Returns
    -------
    float
        The `clip_duration` of the split_clip transformation.

    Raises
    ------
    ValueError
        If there is no split_clip transformation.
    """
    for transform in json.loads(transformations):
        if transform.get("type") == "split_clip":
            return float(transform["clip_duration"])
    raise ValueError(f"No split_clip transformation in {transformations}")


def load_sweep(results_csv: Path) -> pd.DataFrame:
    """Load sweep results, averaged over repeated runs of a combination.

    Parameters
    ----------
    results_csv : Path
        The `results.csv` written by `video_sweep.py`.

    Returns
    -------
    pd.DataFrame
        One row per `(frames_per_second, clip_duration)` with `clips_per_s`,
        `frames_per_s` (clips/s x fps x clip duration, the frames delivered to the
        model) and `first_batch_s`, plus the `dataset_name`, `num_workers` and
        `batch_size` of the runs.
    """
    df = pd.read_csv(results_csv)
    df["frames_per_second"] = df["frames_per_second"].astype(float)
    df["clip_duration"] = df["transformations"].map(_clip_duration)
    df["clips_per_s"] = df["nominal_speed"]
    df["frames_per_s"] = df["clips_per_s"] * df["frames_per_second"] * df["clip_duration"]
    df["first_batch_s"] = df["first_download_time"]
    keys = ["dataset_name", "num_workers", "batch_size", "frames_per_second", "clip_duration"]
    return (
        df.groupby(keys, as_index=False)[["clips_per_s", "frames_per_s", "first_batch_s"]]
        .mean()
        .sort_values(["frames_per_second", "clip_duration"])
    )


def _panel(ax: plt.Axes, df: pd.DataFrame, x: str, series: str, y: str, unit: str) -> None:
    """Draw one line per value of `series`, spread over the ramp from light to dark."""
    groups = list(df.groupby(series))
    last = max(len(groups) - 1, 1)
    for i, (value, group) in enumerate(groups):
        ax.plot(
            group[x],
            group[y],
            color=RAMP[round(i * (len(RAMP) - 1) / last)],
            marker=MARKERS[i % len(MARKERS)],
            markersize=7,
            linewidth=2,
            label=f"{value:g} {unit}",
        )
    ax.set_xticks(sorted(df[x].unique()))
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT, labelsize=TICK_SIZE)


def plot_video_sweep(results_csv: Path, out_dir: Path) -> None:
    """Plot loading speed against clip duration, one line per frame rate.

    Saves `video_sweep.png` in `out_dir`, with clips/s and frames/s (clips/s x fps x
    clip duration) against clip duration. Also writes the averaged numbers to
    `video_sweep_summary.csv`.

    Parameters
    ----------
    results_csv : Path
        The `results.csv` written by `video_sweep.py`.
    out_dir : Path
        Folder for the plot and summary table.
    """
    df = load_sweep(results_csv)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "video_sweep_summary.csv", index=False)
    logger.info(f"\n{df.to_string(index=False)}")

    rows = [("clips_per_s", "Clips per second"), ("frames_per_s", "Frames per second")]
    fig, axs = plt.subplots(2, 1, figsize=(8, 9), sharex=True)
    for ax, (y, ylabel) in zip(axs, rows, strict=True):
        _panel(ax, df, "clip_duration", "frames_per_second", y, "fps")
        ax.set_ylabel(ylabel, color=TEXT, fontsize=LABEL_SIZE)
    axs[-1].set_xlabel("Clip duration (s)", color=TEXT, fontsize=LABEL_SIZE)
    legend = axs[0].legend(
        title="Frame rate",
        frameon=False,
        labelcolor=TEXT,
        fontsize=TICK_SIZE,
        title_fontsize=TICK_SIZE,
    )
    legend.get_title().set_color(TEXT)

    first = df.iloc[0]
    fig.suptitle(
        f"{first['dataset_name']} loading speed: {int(first['num_workers'])} workers, "
        f"batch size {int(first['batch_size'])}",
        color=TEXT,
        fontsize=LABEL_SIZE,
    )
    fig.tight_layout()
    save_and_log(str(out_dir / "video_sweep.png"))


@click.command()
@click.argument("results_csv", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.argument("out_dir", type=click.Path(file_okay=False, path_type=Path))
def main(results_csv: Path, out_dir: Path) -> None:
    plot_video_sweep(results_csv, out_dir)


if __name__ == "__main__":
    main()
