#!/usr/bin/env bash
# exp/r2-ext 0.66 kHz line-cap eval queue: one heavy process at a time, eval.py --jobs 1 --resume, detached.
# A finished (config, split[, gain]) leaves logs/r2_line/<cfg>_<split>.done and is skipped on a rerun; an interrupted
# one resumes from eval.py's partial CSV. Order: z10a dev baselines -> variant dev evals -> pick -> gate evals -> paired gate. Usage: bash scripts/gen/run_r2_line_queue.sh
set -u
cd "$(dirname "$0")/../.."
C="D:/miniconda3/Scripts/conda.exe"
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
mkdir -p logs/r2_line
NOTE="exp/r2-ext line cap"

ev() {  # ev <config stem> <split> [gain dB]
  local m=$1 s=$2 g=${3:-}
  local tag=${m}_${s}${g:+_gain$g}
  local done_f=logs/r2_line/$tag.done log=logs/r2_line/$tag.log
  [ -f "$done_f" ] && { echo "skip $tag"; return 0; }
  echo "=== $(date +%T) $tag"
  $C run --no-capture-output -n nrc python scripts/eval.py --config "configs/dl/$m.yaml" --split "$s" --jobs 1 --resume \
    ${g:+--input-gain-db $g} --notes "$NOTE" > "$log" 2>&1
  if [ $? -eq 0 ]; then touch "$done_f"; grep -m1 -A3 "\[overall\]" "$log" | tail -1; else echo "FAILED $tag (see $log)"; fi
}

DEV="gen_unseen2_dev gen_unseen_dev gen_multi_dev"
for s in $DEV; do ev gru_v8p2z10a $s; done
for v in lc_always lc_low02 lc_low05; do for s in $DEV; do ev gru_v8p2z10a_$v $s; done; done
$C run --no-capture-output -n nrc python scripts/gen/r2_line_paired.py dev > logs/r2_line_dev.txt 2>&1
V=$(grep -o "CHOSEN = lc_[a-z0-9]*" logs/r2_line_dev.txt | sed 's/CHOSEN = //')
[ -n "$V" ] || { echo "variant pick failed (logs/r2_line_dev.txt)"; exit 1; }
echo "chosen $V"
M=gru_v8p2z10a_$V
for s in validation val_remix gen_unseen_test gen_unseen2_test gen_multi_test gen_low; do ev $M $s; done
for g in -30 -20 -10 0; do ev $M validation $g; done
$C run --no-capture-output -n nrc python scripts/gen/r2_line_paired.py test $M > logs/r2_line_paired.txt 2>&1
tail -2 logs/r2_line_paired.txt
echo QUEUE_DONE
