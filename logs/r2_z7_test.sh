#!/bin/bash
cd "D:/2_CLASS/2st grade 2nd semester/SGSYS_Signals and Systems/PROJECT/OPR_HR"
for m in gru_v8p2z7 gru_v8p2z7w; do
  C=configs/dl/$m.yaml
  for s in validation val_remix gen_unseen_test gen_multi_test gen_low; do
    for try in 1 2 3; do
      echo "=== $m $s try $try $(date +%T)"
      conda run -n nrc python scripts/eval.py --config $C --split $s --jobs 1 --resume --notes "exp/r2-ext z7 batch test" > logs/r2_z7_eval_${m}_${s}.log 2>&1 && break
      tail -3 logs/r2_z7_eval_${m}_${s}.log
    done
    tail -2 logs/r2_z7_eval_${m}_${s}.log
  done
  for g in -30 -20 -10 0; do
    echo "=== $m probe $g $(date +%T)"; conda run -n nrc python scripts/eval.py --config $C --split validation --jobs 1 --resume --input-gain-db $g 2>&1 | tail -2
  done
done
echo ALLDONE $(date +%T)
