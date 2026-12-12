#!/bin/bash
# progress: large-relaxation loss variants (5600031, runs_large, 9 runs)
J=5600031
while true; do
  n=$(ls displacement/runs_large/results/*.json 2>/dev/null | wc -l)
  st=$(squeue -j $J -h -o "%T" 2>/dev/null | sort | uniq -c | tr '\n' ' ')
  nerr=$(grep -l -E "Traceback|out of memory" logs/*-${J}_*.err 2>/dev/null | wc -l)
  echo "large-relaxation variants $n/9 | logs with errors: $nerr | slurm: ${st:-none} ($(date +%H:%M))" >> displacement/progress_large.log
  [ -z "$st" ] && { echo finished; break; }
  sleep 300
done
