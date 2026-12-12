#!/bin/bash
# Predictions of every base / +vac / +vac+planar checkpoint on the evaluation files (compare_full.py), GPU.
O=displacement/gen_data/evalfull
for set in team_vac:superset_point_vac.pt gen_antisite:superset_point_gen_v1_test.pt gen_vac:superset_point_gen_v1_vac_test.pt gen_planar:superset_planar_gen_v1_test.pt; do
  n=${set%%:*}; f=displacement/data/${set#*:}; [ -f $f ] || { echo "skip $f (missing)"; continue; }
  bash displacement/gen/score_models.sh displacement/runs_gen "dfrecipe_genv1_s" $n $f $O
  bash displacement/gen/score_models.sh displacement/runs_full "dfrecipe_genv1_vac_s" $n $f $O
  bash displacement/gen/score_models.sh displacement/runs_full "dfrecipe_genv1_vac_pl_s" $n $f $O
done
