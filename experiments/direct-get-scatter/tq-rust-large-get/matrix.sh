set -euo pipefail
source env.sh
export PYTHONPATH="$PWD/baseline:$PYTHONPATH"
export FIX_CORE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
case_set="d256k,r256k,r1m,r64k,r16k,rwide,r128k,rcross,r2su,r4su,r8su,rinline,d1k,rtoken,stride"
rev_set="stride,rtoken,d1k,rinline,r8su,r4su,r2su,rcross,r128k,rwide,r16k,r64k,r1m,r256k,d256k"
run() {
    name=$1 workers=$2 intra=$3 mask=$4 cases=$5 seed=$6 kinds=$7 rounds=$8
    taskset -c "$mask" python3 -u replay.py --cases "$cases" --kinds "$kinds" --workers "$workers" --intra "$intra" --warm 2 --rounds "$rounds" --seed "$seed" --out "$name.csv" > "$name.log" 2>&1
    echo "$name"; grep 'base=' "$name.log"
}
run main_11 1 1 36 d256k,r256k,r1m,r16k 333 base,rust,block 11
run main_82 8 2 20-35 "$case_set" 234 base,rust,block 11
run rev_82 8 2 20-35 "$rev_set" 822 block,rust,base 11
run rev_11 1 1 40 r16k,r1m,r256k,d256k 354 block,rust,base 11
run main_81 8 1 20-27 d256k,r256k,r1m,r16k,r2su 554 base,rust,block 9
run main_12 1 2 36-37 d256k,r256k,r1m,r16k 329 base,rust,block 9
