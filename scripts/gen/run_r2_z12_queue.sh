#!/usr/bin/env bash
# exp/r2-final z12 eval queue: one eval.py at a time (--jobs 1 --resume), skips sets already scored
# (outputs/<cfg>/eval_<split>[...].csv present), stops (exit 3) when free memory < 1.5 GB before a step.
# Re-run the same command to resume. Usage: bash scripts/gen/run_r2_z12_queue.sh [cfg ...]
set -u
cd "$(dirname "$0")/../.."
PY="conda run --no-capture-output -n nrc python"
CFGS=("${@:-gru_v8p2z12a gru_v8p2z12b gru_v8p2z12b_swa}")
TEST="validation val_remix gen_unseen_test gen_unseen2_test gen_unseen3_test gen_multi_test gen_low"
free_mb() { powershell -NoProfile -c "[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1024)" | tr -d '\r'; }
check_mem() { local f; f=$(free_mb); echo "[$(date +%T)] free ${f} MB"; if [ "$f" -lt 1536 ]; then echo "STOP: free memory ${f} MB < 1536"; exit 3; fi; }
run() {  # cfg split csv-name extra-args...
  local cfg=$1 split=$2 csv=$3; shift 3
  if [ -f "outputs/$cfg/$csv" ]; then echo "skip $cfg $split ($csv)"; return; fi
  check_mem
  echo "[$(date +%T)] eval $cfg $split $*"
  $PY scripts/eval.py --config "configs/dl/$cfg.yaml" --split "$split" --jobs 1 --resume "$@" \
      --notes "exp/r2-final z12 eval" > "logs/r2_z12/eval_${cfg}_${csv%.csv}.log" 2>&1 || { echo "FAIL $cfg $split (exit $?)"; exit 1; }
  tail -n 3 "logs/r2_z12/eval_${cfg}_${csv%.csv}.log"
}
for cfg in ${CFGS[@]}; do
  for s in $TEST; do run "$cfg" "$s" "eval_$s.csv"; done
  for g in -30 -20 -10 0; do run "$cfg" validation "eval_validation_gain${g}dB.csv" --input-gain-db "$g"; done
  if [ "$cfg" = gru_v8p2z12b_swa ]; then  # SWA selection score on dev (no selection made from it)
    for s in gen_unseen_dev gen_unseen2_dev gen_unseen3_dev gen_multi_dev; do run "$cfg" "$s" "eval_$s.csv"; done
  fi
done
echo "[$(date +%T)] queue done"
