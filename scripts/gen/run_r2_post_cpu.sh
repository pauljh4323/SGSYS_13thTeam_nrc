#!/usr/bin/env bash
# exp/r2-post P2 feasibility: one foreground chunk of a stage on gen_unseen_test / gen_multi_test (memory check first).
# Usage: run_r2_post_cpu.sh <mpsenet_dns|zipenhancer|post> <split> <n>
C=D:/miniconda3/Scripts/conda.exe
m=$1; s=$2; n=$3
free=$(powershell -NoProfile -c "[math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB,2)")
if awk "BEGIN{exit !($free < 1.5)}"; then echo "STOP: free RAM $free GB < 1.5"; exit 2; fi
case $m in
  mpsenet_dns) $C run --no-capture-output -n ext_mpsenet python scripts/gen/ext_infer.py --model $m --split $s --tag cpu_$s --threads 4 --max-files $n 2>&1 | tail -1;;
  zipenhancer) $C run --no-capture-output -n ext_zip python scripts/gen/ext_infer.py --model $m --split $s --tag cpu_$s --threads 4 --max-files $n 2>&1 | tail -1;;
  post) $C run --no-capture-output -n nrc python scripts/gen/r2_post_infer.py --ckpt outputs/ckpt/post_p2/best.pt --name r2post_p2_cpu --split $s --limit $n 2>&1 | tail -1;;
esac
echo "[free $free GB]"
