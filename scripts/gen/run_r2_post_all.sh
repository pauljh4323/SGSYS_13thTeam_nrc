#!/usr/bin/env bash
# exp/r2-post: sequential P1/P2 inference (40-file chunks) + scoring on every gate set and the level probe.
set -u
for v in p1 p2; do
  for s in validation val_remix gen_unseen_test gen_unseen2_test gen_unseen3_test gen_multi_test gen_low; do
    bash scripts/gen/run_r2_post_chunks.sh $v $s | tail -1 || exit 1
    [ -f outputs/r2post_$v/eval_${s}_pred.csv ] || bash scripts/gen/run_r2_post_eval.sh $v $s
  done
  for g in -30 -20 -10; do
    bash scripts/gen/run_r2_post_chunks.sh $v validation $g | tail -1 || exit 1
    bash scripts/gen/run_r2_post_eval.sh $v validation $g
  done
  bash scripts/gen/run_r2_post_eval.sh $v validation 0
done
echo ALLDONE
