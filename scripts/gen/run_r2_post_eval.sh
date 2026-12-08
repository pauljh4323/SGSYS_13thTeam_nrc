#!/usr/bin/env bash
# exp/r2-post: score P1/P2 outputs with eval.py --pred-dir. Usage: run_r2_post_eval.sh <p1|p2> <split> [gain_db]
C=D:/miniconda3/Scripts/conda.exe
v=$1; s=$2; g=${3:-}
d=outputs/r2post_$v/$s; ga=(); lg=$s
if [ -n "$g" ]; then ga=(--input-gain-db "$g"); lg=${s}_gain${g}dB; [ "$g" != 0 ] && d=outputs/r2post_$v/${s}_gain${g}dB; fi
$C run --no-capture-output -n nrc python scripts/eval.py --config configs/post/r2post_$v.yaml --split $s --jobs 1 --resume \
  --pred-dir $d "${ga[@]}" --notes "exp/r2-post $v (selected best.pt, G_unseen3_dev)" > logs/r2_post/eval_${v}_$lg.log 2>&1 \
  && grep -m1 -A2 "\[overall\]" logs/r2_post/eval_${v}_$lg.log | tail -1 | sed "s/^/$v $lg: /" || { echo "FAILED $v $lg"; tail -5 logs/r2_post/eval_${v}_$lg.log; }
