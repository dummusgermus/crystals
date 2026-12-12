#!/bin/bash
#SBATCH --job-name=jara-rattle-x
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
#SBATCH --time=12:00:00
#SBATCH --partition=log_gpu_24gb,log_gpu_48gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
# Extra restarts (rattle seeds 2,3) for the changed planar cells (relabel/extra_ids.json). Array 0: team, 1-3: gen (3 parts).
set -euo pipefail
cd /work/log1/erik.mueller/code
export HOME=/work/log1/erik.mueller/.grace TF_CPP_MIN_LOG_LEVEL=2
i=${SLURM_ARRAY_TASK_ID}
if [ $i -eq 0 ]; then W=team; P=0; N=1; else W=gen; P=$((i-1)); N=3; fi
/work/log1/erik.mueller/grace-venv/bin/python -I displacement/relabel/planar_rattle.py $W displacement/relabel/extra_${W}_part${P}.pkl --part $P --nparts $N --ids displacement/relabel/extra_ids.json --seeds 2,3
