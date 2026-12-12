#!/bin/bash
#SBATCH --job-name=jara-rattle
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
#SBATCH --time=24:00:00
#SBATCH --partition=log_gpu_24gb,log_gpu_48gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
# Relabel check (relabel/planar_rattle.py). Array 0-11: 0-3 team (4 parts), 4-11 generated (8 parts).
set -euo pipefail
cd /work/log1/erik.mueller/code
export HOME=/work/log1/erik.mueller/.grace TF_CPP_MIN_LOG_LEVEL=2
i=${SLURM_ARRAY_TASK_ID}
if [ $i -lt 4 ]; then W=team; P=$i; N=4; else W=gen; P=$((i-4)); N=8; fi
/work/log1/erik.mueller/grace-venv/bin/python -I displacement/relabel/planar_rattle.py $W displacement/relabel/${W}_part${P}.pkl --part $P --nparts $N
