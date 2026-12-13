#!/usr/bin/env bash
# exp/r2-k4loco gate driver: per job, inference in 20-file chunks (r2_k4_infer.py, resumable), then eval.py --pred-dir.
# Jobs in rule order: G_unseen3_test, validation (+ control p2ens_pk on both), probe -30/-20/-10 dB (0 dB = validation).
# One process at a time. Usage: bash scripts/gen/run_r2_k4.sh
PY="D:/miniconda3/Scripts/conda.exe run --no-capture-output -n nrc python"
mkdir -p logs/r2_k4loco
JOBS="gen_unseen3_test: validation: validation:-30 validation:-20 validation:-10 validation:0"
for j in $JOBS; do
  s=${j%%:*}; g=${j#*:}; ga=(); ea=(); sub=$s; lg=$s; cands="ch96 ch64"
  [ -z "$g" ] && cands="ch96 ch64 p2ens_pk"
  [ -n "$g" ] && { ea=(--input-gain-db "$g"); lg=${s}_gain${g}dB; [ "$g" != 0 ] && { ga=(--gain "$g"); sub=${s}_gain${g}dB; }; }
  if [ "$g" != 0 ]; then
    while :; do
      out=$($PY scripts/gen/r2_k4_infer.py --split "$s" "${ga[@]}" --cands $cands --limit 20 2>&1 | tail -1)
      echo "$(date +%H:%M) $out" | tee -a logs/r2_k4loco/infer.log
      case "$out" in *"files this run"*) ;; *) echo "FAILED infer $sub"; exit 1;; esac
      case "$out" in *", 0 left"*) break;; esac
    done
  fi
  for c in $cands; do
    [ -n "$g" ] && [ "$c" = p2ens_pk ] && continue
    csv=outputs/r2k4_$c/eval_${s}_pred$( [ -n "$g" ] && echo "_gain${g}dB").csv
    [ -f "$csv" ] && continue
    $PY scripts/eval.py --config configs/post/r2k4_$c.yaml --split $s --jobs 2 --pred-dir outputs/r2k4_$c/$sub \
      "${ea[@]}" --notes "exp/r2-k4loco $c (rule a7b29bf)" > logs/r2_k4loco/eval_${c}_$lg.log 2>&1 \
      && grep -m1 -A2 "\[overall\]" logs/r2_k4loco/eval_${c}_$lg.log | tail -1 | sed "s/^/$(date +%H:%M) $c $lg: /" | tee -a logs/r2_k4loco/eval.log \
      || { echo "FAILED eval $c $lg"; tail -5 logs/r2_k4loco/eval_${c}_$lg.log; exit 1; }
  done
done
echo ALLDONE | tee -a logs/r2_k4loco/infer.log
