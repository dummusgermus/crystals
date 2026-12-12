#!/bin/bash
# progress: production retrain with team + all generated point data (5588026, runs_final_gen, 4 members)
J=5588026
while true; do
  n=$(ls displacement/runs_final_gen/results/*.json 2>/dev/null | wc -l)
  st=$(squeue -j $J -h -o "%T" 2>/dev/null | sort | uniq -c | tr '\n' ' ')
  nerr=$(grep -l -E "Traceback|out of memory" logs/*-${J}_*.err 2>/dev/null | wc -l)
  echo "final gen $n/4 | logs with errors: $nerr | slurm: ${st:-none} ($(date +%H:%M))" >> displacement/progress_finalgen.log
  [ -z "$st" ] && { echo finished; break; }
  sleep 300
done
