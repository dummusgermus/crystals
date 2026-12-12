#!/bin/bash
# Large relaxations, round 2 (after compare_large.py of round 1): choose, train 9 runs, score, compare.
#   bash displacement/failure/chain_round2.sh   (from the code dir; log: displacement/progress_large2.log)
set -e
LOG=displacement/progress_large2.log
python3 displacement/failure/round2.py | tee -a $LOG
J=$(sbatch --parsable --job-name=jara-large2 --partition=log_gpu_48gb,log_gpu_80gb,log_gpu_96gb --time=24:00:00 --mem=96G \
    --array=1-9%9 --export=ALL,TASKS=displacement/tasks_large2.txt run_atom_encoding_sweep.slurm)
echo "round 2 array $J submitted ($(date +%H:%M))" >> $LOG
while squeue -j $J -h | grep -q .; do
  n=$(squeue -j $J -h -o "%T" | sort | uniq -c | tr '\n' ' ')
  echo "round 2: $n ($(date +%H:%M))" >> $LOG; sleep 600
done
sacct -j $J -X -o JobID,State,Elapsed | tail -9 | tee -a $LOG
ARGS=$(python3 -c "import json; v=json.load(open('displacement/failure/round2_variants.json'))['variants']; print(' '.join(f'{a}:{b}' for a,b in v.values()))")
sbatch --wait --job-name=evallarge2 --partition=log_gpu_24gb,log_gpu_48gb --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=06:00:00 \
  -o logs/evallarge2_%j.log --wrap "export PYTHONUNBUFFERED=1; bash displacement/failure/eval_large.sh $ARGS"
echo "round 2 scored ($(date +%H:%M))" >> $LOG
MPLCONFIGDIR=/var/tmp/claude-2864/-work-log1-erik-mueller-code/33abe557-bd5a-401e-b4d0-c6af7d6bb3b3/scratchpad/mpl OMP_NUM_THREADS=8 \
  .venv/bin/python displacement/failure/compare_large.py displacement/failure/round2_variants.json compare_large2 | tail -40 | tee -a $LOG
echo "round 2 done ($(date +%H:%M))" >> $LOG
