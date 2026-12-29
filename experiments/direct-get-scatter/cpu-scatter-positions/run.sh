#!/bin/bash
# Run in a working copy of the lab. TQ_REPO is a local checkout containing the commit.
set -eu -o pipefail
: "${TQ_REPO:?Point TQ_REPO to a local TransferQueue checkout}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 RAY_USAGE_STATS_ENABLED=0 RAY_ENABLE_AUTO_CONNECT=0
export PYTHONPATH=$(mktemp -d)
git -C "$TQ_REPO" archive 223057c5696bf1517658159df3cbf689c4560f5e transfer_queue | tar -C "$PYTHONPATH" -xf -
echo "Isolated TQ snapshot: $PYTHONPATH"
cpu_run() {
    taskset -c "${CPUS:-20-36}" python3 -u "$@"
}
cpu_run boundaries.py
cpu_run replay.py --out sweep.csv
cpu_run replay.py --cases d256k,d32k,d16k,d1k,small,inline,dcross,stride,rwide --kinds np,torch64,torch8,base --seed 953 --warm 3 --rounds 13 --out reverse.csv
cpu_run replay.py --cases rinline,rtoken,rseq --kinds np,torch8,mv,base --seed 1009 --warm 2 --rounds 9 --out jagged.csv
cpu_run replay.py --cases d4k --kinds np,torch8,base --seed 981 --warm 2 --rounds 7 --out many.csv
cpu_run replay.py --cases rinline,rtoken,r16k,r256k,rwide,rcross --kinds base,put,mv --seed 171 --warm 2 --rounds 9 --out put.csv
cpu_run replay.py --cases d256k,d32k,d1k,inline,rwide,r16k --kinds base,np,void --seed 1173 --warm 2 --rounds 7 --out void.csv
cpu_run width.py --cases u8,u16,u32,u64,u128,u256,u512,u1024 --warm 2 --rounds 7 --seed 241 --kinds base,np,torch64 --out width1.csv
cpu_run width.py --cases u1024,u512,u256,u128,u64,u32,u16,u8 --warm 2 --rounds 7 --seed 812 --kinds torch64,np,base --out width2.csv
cpu_run replay.py --cases big16,big --kinds base,np,torch64 --seed 1186 --warm 1 --rounds 5 --out gib.csv
taskset -c "${PROFILE_CPUS:-80,81}" python3 -u breakdown.py
python3 summarize.py
