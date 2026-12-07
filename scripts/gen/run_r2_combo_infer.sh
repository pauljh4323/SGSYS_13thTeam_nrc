#!/usr/bin/env bash
# exp/r2-combo: sequential, resumable external-model inference queue (one process at a time, 4 torch threads).
# Each job = "model:env:split[:tag[:input_dir]]". ext_infer.py skips files already written and exits 3 below 1.5 GB free
# (checked every 20 files); this script also checks before each job. Re-run the same command to resume.
# Usage: bash scripts/gen/run_r2_combo_infer.sh model:env:split[:tag[:input_dir]] ...
set -u
cd "$(dirname "$0")/../.."
free_mb() { powershell -NoProfile -c "[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1024)" | tr -d '\r'; }
for job in "$@"; do
  IFS=: read -r model env split tag indir <<< "$job"
  tag=${tag:-$split}
  f=$(free_mb); echo "[$(date +%T)] free ${f} MB; $model $split -> $tag ${indir:+(input $indir)}"
  if [ "$f" -lt 1536 ]; then echo "STOP: free memory ${f} MB < 1536"; exit 3; fi
  args=(--model "$model" --split "$split" --tag "$tag" --threads 4)
  [ -n "${indir:-}" ] && args+=(--input-dir "$indir")
  "D:/miniconda3/envs/$env/python.exe" scripts/gen/ext_infer.py "${args[@]}" > "logs/r2_combo/infer_${model}_${tag}.log" 2>&1
  rc=$?; tail -n 1 "logs/r2_combo/infer_${model}_${tag}.log" | cut -c1-300
  [ $rc -ne 0 ] && { echo "FAIL/STOP $model $tag (exit $rc)"; exit $rc; }
done
echo "[$(date +%T)] queue done"
