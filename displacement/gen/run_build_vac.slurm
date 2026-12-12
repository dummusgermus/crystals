#!/bin/bash
#SBATCH -J build_vac
#SBATCH -A log
#SBATCH -p log_gpu_24gb
#SBATCH --cpus-per-task=72
#SBATCH --mem=200G
#SBATCH --time=06:00:00
#SBATCH -D /work/log1/erik.mueller/code
#SBATCH -o logs/build_vac_%j.log
# Vacancy point-defect graphs: team cells (SIMULATIONS) and generated cells (gen_v1), build_superset.py --vac-only
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python displacement/build_superset.py point --vac-only --workers 70 --out displacement/data/superset_point_vac.pt
DISP_SIM_ROOT=displacement/gen_data/gen_v1 .venv/bin/python displacement/build_superset.py point --vac-only --workers 70 \
  --out displacement/data/superset_point_gen_v1_vac.pt
