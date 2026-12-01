#!/usr/bin/env bash
#SBATCH --job-name=cir-scene-index
#SBATCH --partition=rtx6000-mig
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:12:00
#SBATCH --output=scene-%j.log
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
python_bin="${CIR_PYTHON:-/apps/compilers/anaconda3-2025-12-2/bin/python}"
"$python_bin" -u -m cir.scene_archive_detect --device cuda --disable-cudnn --batch-size 4 "$@"
