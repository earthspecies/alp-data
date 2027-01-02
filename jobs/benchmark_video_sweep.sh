#!/usr/bin/env bash
# Sweep a video dataset config over frame rates and clip durations, then plot.
# See scripts/benchmarks/video_sweep.py. The values come from the config's `sweep`
# block (default: scripts/benchmarks/mammalps_split_clip_config.yaml).
#   mkdir -p ~/outputs/video_sweep
#   sbatch jobs/benchmark_video_sweep.sh
#   sbatch jobs/benchmark_video_sweep.sh --num-workers 8 --batch-size 32
# Extra arguments are passed through to the Python script.
#SBATCH --partition=cpu
#SBATCH --job-name=video_sweep_benchmark
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/home/%u/outputs/video_sweep/%j.log
#SBATCH --mail-type=FAIL

set -euo pipefail

cd ~/alp-data

OUT_DIR="$HOME/outputs/video_sweep/$SLURM_JOB_ID"
mkdir -p "$OUT_DIR"

echo "=== Starting job $SLURM_JOB_ID on $(hostname) at $(date) ==="

uv sync --group benchmark --group torch
uv run python -W ignore::FutureWarning scripts/benchmarks/video_sweep.py \
    --out-dir "$OUT_DIR" "$@"

echo "=== Finished job at $(date): results and plots in $OUT_DIR ==="
