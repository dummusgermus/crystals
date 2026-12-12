#!/bin/bash
#SBATCH --job-name=jara-strain-ps
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
#SBATCH --time=24:00:00
#SBATCH --partition=log_gpu_24gb,log_gpu_48gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
set -euo pipefail
cd /work/log1/erik.mueller/code
export HOME=/work/log1/erik.mueller/.grace TF_CPP_MIN_LOG_LEVEL=2
/work/log1/erik.mueller/grace-venv/bin/python -I displacement/strain/pristine_stability.py --part ${SLURM_ARRAY_TASK_ID} --nparts ${NPARTS} "$@"
