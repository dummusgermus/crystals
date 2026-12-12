#!/bin/bash
# Chemistry follow-up (keep one chemistry group): wait for the array, score new compounds, compare -> failure/feat2.{md,json}
#   bash displacement/failure/chain_feat2.sh <array job id>   (log: displacement/progress_feat2.log)
J=$1; LOG=displacement/progress_feat2.log
while squeue -j $J -h | grep -q .; do
  echo "chemistry follow-up $(ls displacement/runs_feat/results/*keep*.json 2>/dev/null | wc -l)/12 | $(squeue -j $J -h -o '%T' | sort | uniq -c | tr '\n' ' ') ($(date +%H:%M))" >> $LOG; sleep 600
done
sacct -j $J -X -o JobID,State,Elapsed | tail -12 >> $LOG
ARGS=$(python3 -c "import json; v=json.load(open('displacement/failure/feat2_variants.json'))['variants']; print(' '.join(f'{a}:{b}' for k,(a,b) in v.items() if k.startswith('keep')))")
sbatch --wait --job-name=evalfeat2 --partition=log_gpu_24gb,log_gpu_48gb --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=08:00:00 \
  -o logs/evalfeat2b_%j.log --wrap "export PYTHONUNBUFFERED=1 NO_TRAINFIT=1; bash displacement/failure/eval_large.sh $ARGS"
echo "scored ($(date +%H:%M)): $(ls displacement/failure/evallarge | grep -c _abl-keep)/36 files" >> $LOG
MPLCONFIGDIR=/var/tmp/claude-2864/-work-log1-erik-mueller-code/33abe557-bd5a-401e-b4d0-c6af7d6bb3b3/scratchpad/mpl OMP_NUM_THREADS=8 \
  .venv/bin/python displacement/failure/compare_large.py displacement/failure/feat2_variants.json feat2 >> $LOG 2>&1
echo "chemistry follow-up done ($(date +%H:%M))" >> $LOG
