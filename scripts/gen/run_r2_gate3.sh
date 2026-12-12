#!/usr/bin/env bash
# exp/r2-gate3 driver: per split, P2-ens / P3a / P3b inference in 40-file chunks (z11a once), then eval.py --pred-dir
# --resume for each candidate. One process at a time; resumable; returns after BUDGET seconds (foreground chunks).
# Usage: bash scripts/gen/run_r2_gate3.sh [budget_s=480]
PY="D:/miniconda3/Scripts/conda.exe run --no-capture-output -n nrc python"
B=${1:-480}; T0=$SECONDS; mkdir -p logs/r2_gate3
JOBS="gen_unseen3_test: gen_unseen_test: gen_unseen2_test: gen_multi_test: validation: val_remix: gen_low: gen_unseen3_dev:
      validation:-30 validation:-20 validation:-10 validation:0"
for j in $JOBS; do
  s=${j%%:*}; g=${j#*:}; ga=(); ea=(); sub=$s; lg=$s
  [ -n "$g" ] && { ea=(--input-gain-db "$g"); lg=${s}_gain${g}dB; [ "$g" != 0 ] && { ga=(--gain "$g"); sub=${s}_gain${g}dB; }; }
  while :; do
    left=$($PY - "$s" "$sub" <<'PYEOF'
import sys, pandas as pd, pathlib
sys.path.insert(0, "scripts/gen"); from ext_infer import split_files
_, df = split_files(sys.argv[1]); n = [pathlib.Path(p).name for p in df.noisy_path]
print(sum(not all(pathlib.Path(f"outputs/r2g3_{c}/{sys.argv[2]}/{x}").is_file() for c in ("p2ens", "p3a", "p3b")) for x in n))
PYEOF
)
    [ "$left" = 0 ] && break
    (( SECONDS - T0 > B )) && { echo "BUDGET: stop before $sub ($left left)"; exit 3; }
    free=$(powershell -NoProfile -c "[math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB,2)")
    awk "BEGIN{exit !($free < 1.5)}" && { echo "STOP: free RAM $free GB < 1.5"; exit 2; }
    out=$($PY scripts/gen/r2_gate3_infer.py --split "$s" "${ga[@]}" --limit 40 2>&1 | tail -1)
    echo "[free $free GB] $out" | tee -a logs/r2_gate3/infer.log
    case "$out" in *"files this run"*) ;; *) echo "FAILED"; exit 1;; esac
  done
  for c in p2ens p3a p3b; do
    csv=outputs/r2g3_$c/eval_${s}_pred$( [ -n "$g" ] && echo "_gain${g}dB").csv
    [ -f "$csv" ] && continue
    (( SECONDS - T0 > B )) && { echo "BUDGET: stop before eval $c $lg"; exit 3; }
    $PY scripts/eval.py --config configs/post/r2g3_$c.yaml --split $s --jobs 1 --resume --pred-dir outputs/r2g3_$c/$sub \
      "${ea[@]}" --notes "exp/r2-gate3 $c (rule bbb34d6/fb938ce)" > logs/r2_gate3/eval_${c}_$lg.log 2>&1 \
      && grep -m1 -A2 "\[overall\]" logs/r2_gate3/eval_${c}_$lg.log | tail -1 | sed "s/^/$c $lg: /" | tee -a logs/r2_gate3/eval.log \
      || { echo "FAILED $c $lg"; tail -5 logs/r2_gate3/eval_${c}_$lg.log; exit 1; }
  done
done
echo ALLDONE
