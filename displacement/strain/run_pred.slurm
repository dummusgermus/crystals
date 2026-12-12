#!/bin/bash
#SBATCH --job-name=jara-strain-pred
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
#SBATCH --time=04:00:00
#SBATCH --partition=log_gpu_24gb,log_gpu_48gb,log_gpu_80gb,log_gpu_96gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
# predict + score strain test graphs of split k = SLURM_ARRAY_TASK_ID with the checkpoints in CKROOT/ck_sp{k}
# usage: sbatch --array=0-2 --export=ALL,CKROOT=displacement/strain/zs,NAME=zeroshot displacement/strain/run_pred.slurm
set -euo pipefail
cd /work/log1/erik.mueller/code
k=${SLURM_ARRAY_TASK_ID}
mkdir -p ${CKROOT}/preds
.venv/bin/python -u displacement/predict_disp.py displacement/strain/data/strain_test_sp${k}.pt ${CKROOT}/preds/${NAME}_sp${k}.pt --ckpt-dir ${CKROOT}/ck_sp${k}
.venv/bin/python -u displacement/strain/eval_strain.py displacement/strain/data/strain_test_sp${k}.pt ${CKROOT}/preds/${NAME}_sp${k}.pt --name ${NAME}_sp${k}
