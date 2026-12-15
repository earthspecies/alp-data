"""Sweep a video dataset config over frame rates and clip durations.

Reads a config with a top-level `sweep` block (see `mammalps_split_clip_config.yaml`),
writes one config per combination of `sweep.frames_per_second` and
`sweep.clip_duration`, and runs `benchmark_latency.py --save cloud` on each, which
appends every run to the latency results CSV in the results bucket. The rows from this
sweep are then copied to `<out-dir>/results.csv` and plotted with `plot_video_sweep.py`.
"""

import copy
import itertools
import logging
import subprocess
import sys
import time
from pathlib import Path

import click
import pandas
import yaml
from benchmark_utils import set_logging_config
from plot_video_sweep import plot_video_sweep

set_logging_config()
logger = logging.getLogger("video_sweep")

BENCHMARK_SCRIPT = Path(__file__).parent / "benchmark_latency.py"
RESULTS_CSV = "gs://esp-ci-cd-tests/esp-data-tests/benchmark_dataset/benchmark_latency.csv"


def sweep_configs(config: dict, data_location: str) -> list[tuple[float, float, dict]]:
    """Build one dataset config per combination of the sweep values.

    Parameters
    ----------
    config : dict
        The loaded config, with a `data_location` block holding a `dataset` with a
        `split_clip` transformation, and a top-level `sweep` block with
        `frames_per_second` and `clip_duration` lists.
    data_location : str
        The config key to sweep, e.g. 'bucket'.

    Returns
    -------
    list[tuple[float, float, dict]]
        `(frames_per_second, clip_duration, config)` for each combination, where
        `config` has only the `data_location` block.

    Raises
    ------
    KeyError
        If the config has no `sweep` block, or no `data_location` block.
    ValueError
        If the dataset has no `split_clip` transformation with a `clip_duration`.
    """
    if "sweep" not in config:
        raise KeyError("Config has no top-level 'sweep' block")
    if data_location not in config:
        raise KeyError(f"Config has no '{data_location}' block")
    base = config[data_location]
    split_clips = [
        t for t in base["dataset"].get("transformations", []) if t.get("type") == "split_clip"
    ]
    if len(split_clips) != 1 or "clip_duration" not in split_clips[0]:
        raise ValueError(
            "The dataset needs exactly one split_clip transformation with clip_duration"
        )

    combos = []
    sweep = config["sweep"]
    for fps, duration in itertools.product(sweep["frames_per_second"], sweep["clip_duration"]):
        block = copy.deepcopy(base)
        block["dataset"]["frames_per_second"] = fps
        for transform in block["dataset"]["transformations"]:
            if transform.get("type") == "split_clip":
                transform["clip_duration"] = duration
        combos.append((fps, duration, {data_location: block}))
    return combos


@click.command()
@click.option(
    "--config-path",
    "-c",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=Path(__file__).parent / "mammalps_split_clip_config.yaml",
    show_default=True,
    help="Config with a top-level 'sweep' block",
)
@click.option("--data-location", default="bucket", show_default=True, help="Config key to sweep")
@click.option(
    "--out-dir",
    type=click.Path(file_okay=False, path_type=Path),
    required=True,
    help="Folder for the generated configs, this sweep's results.csv and plots",
)
@click.option("--num-workers", type=int, default=4, show_default=True)
@click.option("--batch-size", type=int, default=16, show_default=True)
@click.option("--prefetch-factor", type=int, default=2, show_default=True)
@click.option(
    "--max-iterations",
    type=int,
    default=320,
    show_default=True,
    help="Samples to load per combination",
)
@click.option(
    "--sleep",
    type=float,
    default=0.0,
    show_default=True,
    help="Seconds to sleep per batch; 0 measures loading throughput alone",
)
def main(
    config_path: Path,
    data_location: str,
    out_dir: Path,
    num_workers: int,
    batch_size: int,
    prefetch_factor: int,
    max_iterations: int,
    sleep: float,
) -> None:
    with config_path.open("r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    combos = sweep_configs(config, data_location)

    config_dir = out_dir / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    started = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    failed = []
    for i, (fps, duration, combo_config) in enumerate(combos, 1):
        combo_path = config_dir / f"fps{fps}_dur{duration}.yaml"
        with combo_path.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(combo_config, fh, sort_keys=False)
        logger.info(f"[{i}/{len(combos)}] frames_per_second={fps}, clip_duration={duration}")
        cmd = [
            sys.executable,
            str(BENCHMARK_SCRIPT),
            "--config-path",
            str(combo_path),
            "--data-location",
            data_location,
            "--num-workers",
            str(num_workers),
            "--batch-size",
            str(batch_size),
            "--prefetch-factor",
            str(prefetch_factor),
            "--max-iterations",
            str(max_iterations),
            "--sleep",
            str(sleep),
            "--log-interval",
            "10",
            "--save",
            "cloud",
        ]
        if subprocess.run(cmd, check=False).returncode != 0:
            logger.error(f"Benchmark failed for frames_per_second={fps}, clip_duration={duration}")
            failed.append((fps, duration))

    # Pick this sweep's rows back out of the shared results CSV.
    results = pandas.read_csv(RESULTS_CSV)
    if "transformations" not in results.columns:  # no config run has been saved yet
        results = results.iloc[0:0]
    else:
        results = results[
            (results["date_time"] >= started)
            & (results["num_workers"] == num_workers)
            & (results["batch_size"] == batch_size)
            & results["transformations"].fillna("").str.contains("split_clip")
        ]
    if results.empty:
        logger.error(f"No results from this sweep found in {RESULTS_CSV}")
    else:
        results_csv = out_dir / "results.csv"
        results.to_csv(results_csv, index=False)
        plot_video_sweep(results_csv, out_dir)
    if failed:
        raise click.ClickException(f"{len(failed)} combination(s) failed: {failed}")


if __name__ == "__main__":
    main()
