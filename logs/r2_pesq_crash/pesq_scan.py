"""Driver: N passes over z9b validation + gen_low outputs, one fresh process per pesq call.
usage: python pesq_scan.py REPO OUT_CSV PASSES"""
import csv
import ctypes
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(sys.argv[1])
OUT = Path(sys.argv[2])
PASSES = int(sys.argv[3])
sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src")]
from _common import output_path  # noqa: E402
from nrc.io import load_manifest, resolve_data_root, split_root  # noqa: E402

WORKER = str(Path(__file__).with_name("pesq_one.py"))


class MEMSTAT(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def free_mb():
    m = MEMSTAT()
    m.dwLength = ctypes.sizeof(m)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys // 2**20, m.ullAvailPageFile // 2**20


data_root = resolve_data_root(None)
items = []
for split in ("validation", "gen_low"):
    root = split_root(data_root, split)
    for _, r in load_manifest(data_root, split).iterrows():
        items.append((split, r["segment_id"], str(root / r["clean_path"]),
                      str(output_path("gru_v8p2z9b", split, r["noisy_path"]))))
print(f"{len(items)} files x {PASSES} passes", flush=True)

with OUT.open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["pass", "split", "segment_id", "exit_code", "stdout", "stderr", "free_phys_mb", "free_commit_mb"])
    t0 = time.time()
    for p in range(PASSES):
        crashes = 0
        for split, seg, c, e in items:
            pr = subprocess.run([sys.executable, "-I", WORKER, c, e], capture_output=True, text=True)
            rc = pr.returncode & 0xFFFFFFFF
            out = pr.stdout.strip()
            bad = rc != 0 or not out or out.startswith("EXC")
            phys, commit = free_mb() if bad else ("", "")
            if bad:
                crashes += 1
                print(f"pass {p} {seg}: rc=0x{rc:08X} out={out!r} err={pr.stderr.strip()[-200:]!r} "
                      f"free={phys} MB commit={commit} MB", flush=True)
            w.writerow([p, split, seg, f"0x{rc:08X}", out, pr.stderr.strip()[-300:], phys, commit])
        f.flush()
        print(f"pass {p} done: {crashes} bad, {time.time() - t0:.0f}s, free {free_mb()} MB", flush=True)
