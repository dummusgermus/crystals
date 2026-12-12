#!/bin/bash
#SBATCH -J build_gen_v1
#SBATCH -A log
#SBATCH -p log_gpu_24gb
#SBATCH --gres=shard:1
#SBATCH --cpus-per-task=108
#SBATCH --mem=200G
#SBATCH --time=06:00:00
#SBATCH -D /work/log1/erik.mueller/code
#SBATCH -o logs/build_gen_v1_%j.log
# CPU-heavy graph build of the generated point-defect cells (the interactive host is overloaded)
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
DISP_SIM_ROOT=displacement/gen_data/gen_v1 .venv/bin/python displacement/build_superset.py point \
  --workers 104 --out displacement/data/superset_point_gen_v1.pt
