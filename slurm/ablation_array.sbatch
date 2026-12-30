#!/bin/bash
# Ablation study: one array task per entry of ABLATIONS in
# scripts/06_ablations/run_ablation.py (36 entries; list them with --list).
# Submit from the repository root with the SPECTRA_* variables set:
#   sbatch --export=ALL slurm/ablation_array.sbatch
# Add --account / --partition on the sbatch command line if your cluster needs them.
#SBATCH --job-name=spectra-ablation
#SBATCH --array=0-35
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%x-%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
: "${SPECTRA_WORK_DIR:?set SPECTRA_WORK_DIR before submitting (see spectra/paths.py)}"

python scripts/06_ablations/run_ablation.py
