#!/usr/bin/env bash
# exp/r2-ext CJY review eval queue: one heavy process at a time, eval.py --jobs 1 --resume, detached.
# A finished (config, split[, gain]) leaves logs/r2_cjy/<cfg>_<split>.done and is skipped on a rerun; an interrupted
# one resumes from eval.py's partial CSV. Order: TTA dev (K pick) -> gate evals for the chosen K -> paired gate
# -> CPU timing -> v3_test / stress for z9b and z10a -> report. Usage: bash scripts/gen/run_r2_cjy_queue.sh
set -u
cd "$(dirname "$0")/../.."
C="D:/miniconda3/Scripts/conda.exe"
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
mkdir -p logs/r2_cjy
NOTE="exp/r2-ext CJY review"

ev() {  # ev <config stem> <split> [gain dB]
  local m=$1 s=$2 g=${3:-}
  local tag=${m}_${s}${g:+_gain$g}
  local done_f=logs/r2_cjy/$tag.done log=logs/r2_cjy/$tag.log
  [ -f "$done_f" ] && { echo "skip $tag"; return 0; }
  echo "=== $(date +%T) $tag"
  $C run --no-capture-output -n nrc python scripts/eval.py --config "configs/dl/$m.yaml" --split "$s" --jobs 1 --resume \
    ${g:+--input-gain-db $g} --notes "$NOTE" > "$log" 2>&1
  if [ $? -eq 0 ]; then touch "$done_f"; grep -m1 -A3 "\[overall\]" "$log" | tail -1; else echo "FAILED $tag (see $log)"; fi
}

for k in 2 4; do for s in gen_unseen2_dev gen_unseen_dev gen_multi_dev; do ev gru_v8p2z10a_tta$k $s; done; done
$C run --no-capture-output -n nrc python scripts/gen/r2_tta_paired.py dev > logs/r2_tta_dev.txt 2>&1
K=$(grep -o "CHOSEN K = [0-9]" logs/r2_tta_dev.txt | grep -o "[0-9]$")
[ -n "$K" ] || { echo "K pick failed (logs/r2_tta_dev.txt)"; exit 1; }
echo "chosen K=$K"
M=gru_v8p2z10a_tta$K
for s in validation val_remix gen_unseen_test gen_unseen2_test gen_multi_test gen_low; do ev $M $s; done
for g in -30 -20 -10 0; do ev $M validation $g; done
$C run --no-capture-output -n nrc python scripts/gen/r2_tta_paired.py test $M > logs/r2_tta_paired.txt 2>&1
tail -2 logs/r2_tta_paired.txt
$C run --no-capture-output -n nrc python scripts/gen/r2_tta_cpu.py configs/dl/gru_v8p2z10a.yaml "configs/dl/$M.yaml" \
  >> logs/r2_tta_cpu.log 2>&1
tail -2 logs/r2_tta_cpu.log
for m in gru_v8p2z9b gru_v8p2z10a; do for s in v3_test stress; do ev $m $s; done; done
$C run --no-capture-output -n nrc python scripts/gen/r2_v3_report.py gru_v8p2z9b gru_v8p2z10a > logs/r2_v3_report.txt 2>&1
echo QUEUE_DONE
