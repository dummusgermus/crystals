#!/bin/bash
# Predictions for the large-relaxation experiment (compare_large.py), GPU. Skips existing outputs.
#   base = runs_full ..._vac_pl, variants = runs_large ..._vac_pl_{wm1,mse,msewm1}; seed 0, 3 splits
O=displacement/failure/evallarge; TF=displacement/failure/trainfit
#   bash eval_large.sh [<runs dir>:<pattern> ...]   (default: round 1 below)
VARS=("$@"); [ ${#VARS[@]} -gt 0 ] || VARS=("runs_full:dfrecipe_genv1_vac_pl_s0" "runs_large:vac_pl_wm1_s0" "runs_large:vac_pl_mse_s0" "runs_large:vac_pl_msewm1_s0")
for v in "${VARS[@]}"; do
  R=displacement/${v%%:*}; P=${v#*:}
  for set in gen_antisite:superset_point_gen_v1_test.pt gen_vac:superset_point_gen_v1_vac_test.pt gen_planar:superset_planar_gen_v1_test.pt; do
    bash displacement/gen/score_models.sh $R "$P" ${set%%:*} displacement/data/${set#*:} $O
  done
  # fit on the model's own training compounds (split 0 only); NO_TRAINFIT=1 skips it
  [ "${NO_TRAINFIT:-0}" = 1 ] && continue
  for s in planar:superset_planar.pt mixed:superset_mixed.pt point:superset_point.pt genplanar:superset_planar_gen_v1_train.pt genpoint:superset_point_gen_v1_train.pt; do
    bash displacement/gen/score_models.sh $R "${P}_sp0" ${s%%:*} displacement/data/${s#*:} $TF
  done
done
