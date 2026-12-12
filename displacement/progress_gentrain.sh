#!/bin/bash
# progress: retrain with generated point data (5586914, runs_gen, 6 runs, 20% gen compounds held out) + baseline scoring on the gen test set (5586920)
J=5586914; S=5586920
while true; do
  n=$(ls displacement/runs_gen/results/*.json 2>/dev/null | wc -l)
  st=$(squeue -j $J,$S -h -o "%T" 2>/dev/null | sort | uniq -c | tr '\n' ' ')
  nerr=$(grep -l -E "Traceback|out of memory" logs/*-${J}_*.err logs/scorebase_${S}.log 2>/dev/null | wc -l)
  ep=$(grep -h -oE "ep +[0-9]+" logs/jara-gentrain-${J}_*.out 2>/dev/null | tail -1)
  echo "gen retrain $n/6 ($ep) | baseline scored on gen test: $(ls displacement/gen_data/gentest/*.pt 2>/dev/null | wc -l)/7 | logs with errors: $nerr | slurm: ${st:-none} ($(date +%H:%M))" >> displacement/progress_gentrain.log
  [ -z "$st" ] && { echo finished; break; }
  sleep 300
done
