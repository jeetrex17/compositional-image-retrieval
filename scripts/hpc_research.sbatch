#!/usr/bin/env bash
#SBATCH --job-name=cir-coco
#SBATCH --partition=rtx6000-mig
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=data/local/slurm-%j.out

set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?Submit from the project directory}"
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
python_bin="${CIR_PYTHON:-.venv/bin/python}"
"$python_bin" -c 'import torch; assert torch.cuda.is_available(), "CUDA allocation required"'
mkdir -p data/local/research
run_dir=$(mktemp -d "data/local/research/slurm-${SLURM_JOB_ID:?}-XXXXXXXX")
"$python_bin" -m cir.gallery_trial --device cuda --output "$run_dir/gallery"
"$python_bin" -m cir.spatial_trial --device cuda --output-root "$run_dir"
