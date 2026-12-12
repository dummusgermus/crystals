#!/bin/bash
# progress: production retrain with everything (antisites, vacancies, gen planar) (5599744, runs_final_full, 4 members)
J=5599744
while true; do
  n=$(ls displacement/runs_final_full/results/*.json 2>/dev/null | wc -l)
  st=$(squeue -j $J -h -o "%T" 2>/dev/null | sort | uniq -c | tr '\n' ' ')
  nerr=$(grep -l -E "Traceback|out of memory" logs/*-${J}_*.err 2>/dev/null | wc -l)
  echo "final full $n/4 | logs with errors: $nerr | slurm: ${st:-none} ($(date +%H:%M))" >> displacement/progress_finalfull.log
  [ -z "$st" ] && { echo finished; break; }
  sleep 300
done
