#!/bin/bash
#SBATCH --job-name=jara-warm
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
#SBATCH --time=12:00:00
#SBATCH --partition=log_gpu_24gb,log_gpu_48gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
# Hybrid test: GRACE warm start from the model prediction (failure/warm_relax.py). sbatch --array=0-7%8 ...
set -euo pipefail
cd /work/log1/erik.mueller/code
export HOME=/work/log1/erik.mueller/.grace TF_CPP_MIN_LOG_LEVEL=2
W=displacement/failure/warm
/work/log1/erik.mueller/grace-venv/bin/python -I displacement/failure/warm_relax.py $W/inputs.pkl $W/warm_part${SLURM_ARRAY_TASK_ID}.pkl \
  --part ${SLURM_ARRAY_TASK_ID} --nparts 8
