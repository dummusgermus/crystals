#!/bin/bash
# progress of the strain-scan stages -> displacement/strain/progress.log
cd /work/log1/erik.mueller/code
{ date; echo "single points: $(ls displacement/strain/sp/*.pkl 2>/dev/null | wc -l)/200 systems"
  echo "relaxed: $(ls displacement/strain/relaxed/*.pkl 2>/dev/null | wc -l) system files, $(cat logs/jara-strain-rx-$(cat displacement/strain/.rx_job)_*.out 2>/dev/null | grep -c ' strains, steps') defects done /1880"
  squeue -u $USER -h -o "%i %j %T %M" | grep strain; } > displacement/strain/progress.log
