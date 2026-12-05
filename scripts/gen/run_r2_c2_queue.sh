#!/bin/bash
# exp/r2-c2 resumable queue: enhance (16-bit cache) + eval.py --from-outputs per (model, split), one heavy process at a time.
# Before each job: stop if free memory < 1.5 GB or another python process is running. Done jobs are skipped
# (enhance: all WAVs present; eval: eval.py --resume keeps finished rows). Usage: run_r2_c2_queue.sh cfg:split ...
cd "$(dirname "$0")/../.."
check() {
  free=$(powershell -NoProfile -Command "[math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB,2)")
  np=$(powershell -NoProfile -Command "(Get-Process python -ErrorAction SilentlyContinue | Measure-Object).Count")
  echo "[$(date '+%F %T')] $1 free ${free} GB, python procs $np"
  if awk "BEGIN{exit !($free < 1.5)}"; then echo "STOP: free memory below 1.5 GB"; exit 3; fi
  if [ "$np" != "0" ]; then echo "STOP: python process running"; exit 4; fi
}
for job in "$@"; do
  m=${job%%:*}; s=${job##*:}
  man=$( [ "$s" = c2_train ] && echo data/gen/c2_train/samples.csv || echo data/gen/$s/samples.csv )
  n=$(($(wc -l < "$man") - 1))
  have=$(ls outputs/$m/$s/noisy 2>/dev/null | wc -l)
  if [ "$have" -lt "$n" ]; then
    check "enhance $m $s ($have/$n)"
    conda run -n nrc python scripts/enhance.py --config configs/dl/$m.yaml --split $s || { echo "FAIL enhance $m $s"; exit 5; }
  fi
  csv=outputs/$m/eval_${s}_outputs.csv
  done_rows=$( [ -f "$csv" ] && echo $(($(wc -l < "$csv") - 1)) || echo 0 )
  if [ "$done_rows" -lt "$n" ]; then
    check "eval $m $s ($done_rows/$n)"
    conda run -n nrc python scripts/eval.py --config configs/dl/$m.yaml --split $s --from-outputs --jobs 1 --resume \
      --notes "exp/r2-c2 (cached 16-bit)" | grep -E "^ +[a-z0-9_]+ +[0-9]+ +[0-9]+ " || { echo "FAIL eval $m $s"; exit 6; }
  fi
done
echo QUEUE DONE
