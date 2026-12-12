#!/bin/bash
# Feature study: wait for the training array, score the new compounds, compare, plot (F11).
#   bash displacement/failure/chain_feat.sh <array job id>   (log: displacement/progress_feat.log)
J=$1; LOG=displacement/progress_feat.log
while squeue -j $J -h | grep -q .; do
  n=$(ls displacement/runs_feat/results/*.json 2>/dev/null | wc -l)
  st=$(squeue -j $J -h -o "%T" | sort | uniq -c | tr '\n' ' ')
  nerr=$(grep -l -E "Traceback|out of memory" logs/*-${J}_*.err 2>/dev/null | wc -l)
  echo "feature study $n/36 | errors $nerr | $st ($(date +%H:%M))" >> $LOG; sleep 600
done
sacct -j $J -X -o JobID,State,Elapsed | tail -36 >> $LOG
ARGS=$(python3 -c "import json; v=json.load(open('displacement/failure/feat_variants.json'))['variants']; print(' '.join(f'{a}:{b}' for a,b in v.values()))")
sbatch --wait --job-name=evalfeat --partition=log_gpu_24gb,log_gpu_48gb --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=08:00:00 \
  -o logs/evalfeat_%j.log --wrap "export PYTHONUNBUFFERED=1 NO_TRAINFIT=1; bash displacement/failure/eval_large.sh $ARGS"
echo "scored ($(date +%H:%M))" >> $LOG
MPL=/var/tmp/claude-2864/-work-log1-erik-mueller-code/33abe557-bd5a-401e-b4d0-c6af7d6bb3b3/scratchpad/mpl
MPLCONFIGDIR=$MPL OMP_NUM_THREADS=8 .venv/bin/python displacement/failure/compare_large.py displacement/failure/feat_variants.json feat > /dev/null
MPLCONFIGDIR=$MPL .venv/bin/python displacement/failure/feat_importance.py >> $LOG 2>&1
echo "feature study done ($(date +%H:%M))" >> $LOG
