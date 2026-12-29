#!/usr/bin/env bash
# x86_64 Linux only, AVX2 required. Install the cp310 prototype and export PYTHONPATH to its directory.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
gcc -shared -O2 -fPIC pc.c -o pc.so
gcc -shared -fPIC -O3 -fno-builtin-memcpy -mavx2 -fno-tree-loop-distribute-patterns density.c -o density.so
taskset -c "${CPU:-54}" python3 -u kernel.py default > default.log 2>&1
GLIBC_TUNABLES=glibc.cpu.x86_rep_movsb_threshold=1048576 taskset -c "${CPU:-54}" python3 -u kernel.py high > high.log 2>&1
taskset -c "${CPU:-54}" python3 density.py > density.log
cat default.log high.log density.log
gcc -shared -fPIC -O3 -fno-builtin-memcpy page.c -o page.so
taskset -c "${CPU:-54}" python3 page.py > page.log
cat page.log
