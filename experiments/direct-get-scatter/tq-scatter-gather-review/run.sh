#!/usr/bin/env bash
# Run from a working copy. A full replay overwrites the benchmark CSVs.
set -euo pipefail
cd "$(dirname "$0")"
: "${TQ_REPO:?Point TQ_REPO at a local checkout containing 223057c}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 RAY_USAGE_STATS_ENABLED=0 RAY_ENABLE_AUTO_CONNECT=0
snap=$(mktemp -d)
git -C "$TQ_REPO" archive 223057c5696bf1517658159df3cbf689c4560f5e transfer_queue | tar -C "$snap" -xf -
echo "Testing the TQ snapshot in $snap"
export PYTHONPATH="$snap:$PWD/numpy310"
bash numpy310/build.sh
python3 numpy310/verify.py
python3 verify_cpu.py
taskset -c "${CPUS:-20-36}" python3 boundaries.py
if [[ "${1:-}" == smoke ]]; then
  taskset -c "${CPUS:-20-36}" python3 -u replay.py --cases inline,rinline --kinds base,jit,rust --numpy --warm 1 --rounds 2 --out smoke.csv
  exit
fi
taskset -c "${CPUS:-20-36}" python3 -u replay.py --cases inline,small,d1k,d16k,d256k,rinline,rtoken,r16k,rwide,r256k,rcross,stride --kinds base,jit,rust --numpy --warm 2 --rounds 9 --seed 101 --out forward.csv >forward.log 2>&1
taskset -c "${CPUS:-20-36}" python3 -u replay.py --cases stride,rcross,r256k,rwide,r16k,rtoken,rinline,d256k,d16k,d1k,small,inline --kinds rust,jit,base --numpy --warm 2 --rounds 9 --seed 717 --out reverse.csv >reverse.log 2>&1
taskset -c "${CPUS:-20-36}" python3 -u replay.py --cases d1k,r16k,r256k,d256k --kinds base,jit,rust --numpy --workers 1 --warm 2 --rounds 7 --seed 553 --out one.csv >one.log 2>&1
tail -5 one.log
for pair in 1-2 1-1 8-1 8-2; do
  taskset -c "${CPUS:-20-36}" python3 -u replay.py --cases r16k,r256k,d256k --kinds base,rust --workers ${pair%-*} --intra ${pair#*-} --warm 2 --rounds 7 --seed 553 --out thr-$pair.csv >thr-$pair.log 2>&1
  tail -3 thr-$pair.log
done
taskset -c "${PAIR:-45-46}" python3 gather.py
taskset -c "${PAIR:-45-46}" python3 gather.py repeat_put.csv
python3 summarize.py
