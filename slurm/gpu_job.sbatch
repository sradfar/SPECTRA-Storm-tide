#!/bin/bash
# Single-GPU job. Submit from the repository root with the SPECTRA_* variables
# (spectra/paths.py) set in your shell; --export=ALL passes them to the job.
#   sbatch --export=ALL,SCRIPT=scripts/02_train/train_ncep.py slurm/gpu_job.sbatch
#   sbatch --array=0-13 --export=ALL,SCRIPT=scripts/02_train/train_gcm.py slurm/gpu_job.sbatch   # 7 GCMs x 2 splits
# Add --account / --partition on the sbatch command line if your cluster needs them.
#SBATCH --job-name=spectra
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
: "${SPECTRA_WORK_DIR:?set SPECTRA_WORK_DIR before submitting (see spectra/paths.py)}"

python "${SCRIPT:-scripts/02_train/train_ncep.py}"
