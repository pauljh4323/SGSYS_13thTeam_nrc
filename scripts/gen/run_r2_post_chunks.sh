#!/usr/bin/env bash
# exp/r2-post P1/P2 inference in 40-file foreground chunks (one process at a time; stop below 1.5 GB free RAM).
# Usage: bash scripts/gen/run_r2_post_chunks.sh <p1|p2> <split> [gain_db] [max_chunks]
PY="D:/miniconda3/Scripts/conda.exe run --no-capture-output -n nrc python"
v=$1; s=$2; g=${3:-}; n=${4:-999}
ga=(); [ -n "$g" ] && ga=(--gain "$g")
for ((c=0; c<n; c++)); do
  free=$(powershell -NoProfile -c "[math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB,2)")
  if awk "BEGIN{exit !($free < 1.5)}"; then echo "STOP: free RAM $free GB < 1.5"; exit 2; fi
  out=$($PY scripts/gen/r2_post_infer.py --ckpt outputs/ckpt/post_$v/best.pt --name r2post_$v --split "$s" "${ga[@]}" --limit 40 2>&1 | tail -1)
  echo "[free $free GB] $out"
  case "$out" in *" 0 left "*) exit 0;; *"files this run"*) ;; *) echo "FAILED"; exit 1;; esac
done
