#!/usr/bin/env bash
# exp/r2-post P0: score the four team-10 post-filter variants on gen_unseen3_dev and validation (eval.py --pred-dir).
C=D:/miniconda3/Scripts/conda.exe
for s in gen_unseen3_dev validation; do for v in v2 v2aug v3 all; do
  $C run --no-capture-output -n nrc python scripts/eval.py --config configs/post/r2post_p0_$v.yaml --split $s --jobs 1 --resume \
    --pred-dir outputs/r2post_p0_$v/$s --notes "exp/r2-post P0 diagnostic (team 10 post-filter $v on z11a)" > logs/r2_post/p0_eval_${v}_$s.log 2>&1 \
    && grep -m1 -A3 "\[overall\]" logs/r2_post/p0_eval_${v}_$s.log | tail -1 | sed "s/^/$v $s: /" || echo "FAILED $v $s"
done; done
