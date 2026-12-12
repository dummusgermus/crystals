#!/bin/bash
# Score single checkpoints (train_disp --save-preds files) on a superset file.
#   bash displacement/gen/score_models.sh <runs dir> <glob tag> <out prefix> [input superset] [out dir]
# -> <out dir>/<out prefix>_<run key>.pt (predict_disp format), one per checkpoint
# defaults: input = data/superset_point_gen_v1_test.pt (held-out generated compounds), out dir = gen_data/gentest
RUNS=$1; PAT=$2; PRE=$3
INP=${4:-displacement/data/superset_point_gen_v1_test.pt}
OUT=${5:-displacement/gen_data/gentest}; mkdir -p $OUT/ck
for f in $RUNS/preds/*${PAT}*.pt; do
  [ -e "$f" ] || continue
  k=$(basename $f .pt); d=$OUT/ck/${PRE}_$k; mkdir -p $d; ln -sf $(realpath $f) $d/m.pt
  [ -f $OUT/${PRE}_$k.pt ] || .venv/bin/python displacement/predict_disp.py $INP $OUT/${PRE}_$k.pt --ckpt-dir $d
done
