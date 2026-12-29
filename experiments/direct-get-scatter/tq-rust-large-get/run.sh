#!/usr/bin/env bash
# Isolated replay. Run inside a working copy. See report.md for CPU placement.
set -euo pipefail
cd "$(dirname "$0")"
: "${TQ_REPO:?Set TQ_REPO to a local checkout with 223057c}"
unset GLIBC_TUNABLES FIX_CORE MAIN_CPU
snapshot=$(mktemp -d)
git -C "$TQ_REPO" archive 223057c5696bf1517658159df3cbf689c4560f5e transfer_queue | tar -C "$snapshot" -xf -
echo "$snapshot" > .src
source env.sh
bash baseline/build.sh
bash numpy310/build.sh
bash final_check.sh
taskset -c 38-39 python3 verify_guard.py
if [[ "${1:-}" = check ]]; then exit 0; fi
if [[ "${1:-}" = all ]]; then
    taskset -c 36 python3 micro.py --modes torch,rust,dry,128,256,512,1024,touch,page --rounds 7
    taskset -c 47 python3 micro.py --modes torch,rust,512,1024,1023,2048,4095,4096 --rounds 7 --seed 30 --skew 16 --out micro2.csv
    bash explore.sh
    bash compare.sh
    bash guard.sh
    bash sched.sh
fi
bash matrix.sh
bash isolated.sh
bash results.sh
python3 timeline_stats.py > timeline_summary.txt
python3 summarize.py
