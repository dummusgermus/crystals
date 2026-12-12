#!/bin/bash
# Relabel pipeline after the extra restarts: analyse -> per-atom energies -> corrected supersets -> retrain (3 splits)
# -> score new compounds -> compare (F13).   bash displacement/relabel/chain_rl.sh <extra-restart job id>
# log: displacement/progress_rl.log
set -u
J=$1; LOG=displacement/progress_rl.log; CODE=/work/log1/erik.mueller/code
MPL=/var/tmp/claude-2864/-work-log1-erik-mueller-code/33abe557-bd5a-401e-b4d0-c6af7d6bb3b3/scratchpad/mpl
echo "start $(date +%F_%H:%M), waiting for extra restarts $J" >> $LOG
while squeue -j $J -h | grep -q .; do sleep 120; done
sacct -j $J -X -o JobID,State,Elapsed | tail -4 >> $LOG
MPLCONFIGDIR=$MPL OMP_NUM_THREADS=4 .venv/bin/python displacement/relabel/analyze_planar.py > displacement/relabel/analyze.log 2>&1 || { echo "analyze failed" >> $LOG; exit 1; }
grep -E "Changed labels|Robustness" displacement/relabel/REPORT.md >> $LOG
sbatch --wait --job-name=jara-rl-e --partition=log_gpu_24gb,log_gpu_48gb --gres=gpu:1 --cpus-per-task=8 --mem=32G --time=04:00:00 \
  -o logs/rl_energies_%j.log --wrap "cd $CODE; export HOME=/work/log1/erik.mueller/.grace TF_CPP_MIN_LOG_LEVEL=2; /work/log1/erik.mueller/grace-venv/bin/python -I displacement/relabel/best_energies.py" \
  || { echo "energies failed" >> $LOG; exit 1; }
OMP_NUM_THREADS=8 .venv/bin/python displacement/relabel/build_relabeled.py >> $LOG 2>&1 || { echo "build failed" >> $LOG; exit 1; }
T=$(sbatch --parsable --job-name=jara-rl --partition=log_gpu_48gb,log_gpu_80gb,log_gpu_96gb --time=24:00:00 --mem=96G --array=1-3%3 \
  --export=ALL,TASKS=displacement/tasks_rl.txt,DISP_DATA_DIR=$CODE/displacement/data_rl run_atom_encoding_sweep.slurm)
echo "retrain array $T submitted ($(date +%H:%M))" >> $LOG
while squeue -j $T -h | grep -q .; do
  echo "retrain $(ls displacement/runs_rl/results/*.json 2>/dev/null | wc -l)/3 | $(squeue -j $T -h -o '%T' | sort | uniq -c | tr '\n' ' ') ($(date +%H:%M))" >> $LOG; sleep 600
done
sacct -j $T -X -o JobID,State,Elapsed | tail -3 >> $LOG
sbatch --wait --job-name=evalrl --partition=log_gpu_24gb,log_gpu_48gb --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=04:00:00 \
  -o logs/evalrl_%j.log --wrap "export PYTHONUNBUFFERED=1 NO_TRAINFIT=1; bash displacement/failure/eval_large.sh runs_rl:dfrecipe_genv1_vac_pl_rl_s0"
MPLCONFIGDIR=$MPL OMP_NUM_THREADS=8 .venv/bin/python displacement/relabel/compare_rl.py >> $LOG 2>&1
echo "relabel retrain done ($(date +%H:%M))" >> $LOG
