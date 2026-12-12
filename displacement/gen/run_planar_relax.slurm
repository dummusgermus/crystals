#!/bin/bash
#SBATCH --job-name=jara-planrel
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
#SBATCH --time=12:00:00
#SBATCH --partition=log_gpu_24gb,log_gpu_48gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
# Planar-fault cells of the gen_v1 compounds (gen/planar_cells.py), GRACE relaxation with the planar-data protocol.
#   sbatch --array=0-7 displacement/gen/run_planar_relax.slurm      (NPARTS = array size)
set -euo pipefail
cd /work/log1/erik.mueller/code
export HOME=/work/log1/erik.mueller/.grace TF_CPP_MIN_LOG_LEVEL=2
D=displacement/gen_data/planar_v1
/work/log1/erik.mueller/grace-venv/bin/python -I displacement/mixed/grace_relax.py cells $D/cells.pkl \
  $D/relaxed_part${SLURM_ARRAY_TASK_ID}.pkl --part ${SLURM_ARRAY_TASK_ID} --nparts ${NPARTS:-8}
