#!/usr/bin/env bash
#SBATCH --job-name=cir-previews
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --output=previews-%j.log
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
"${CIR_PYTHON:-/apps/compilers/anaconda3-2025-12-2/bin/python}" -m cir.scene_previews build "$@"
