set -euo pipefail
source env.sh
export PYTHONPATH="$PWD/baseline:$PYTHONPATH"
export FIX_CORE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
run() {
    name=$1 workers=$2 intra=$3 mask=$4 cases=$5 seed=$6 kinds=$7 rounds=$8
    taskset -c "$mask" python3 -u compare.py --cases "$cases" --kinds "$kinds" --workers "$workers" --intra "$intra" --warm 2 --rounds "$rounds" --seed "$seed" --out "$name.csv" > "$name.log" 2>&1
    echo "$name"; grep 'base=' "$name.log"
}
run guard_82 8 2 20-35 d256k,r256k,r2su,r4su,r8su,r1m,mix,mix16,thin,edge2,mid2,r16k,rcross,d1k,rtoken,rinline,stride 315 base,block,guard 9
unset FIX_CORE
run float_82 8 2 20-36 rtoken,d1k,r16k,mix,r4su,r2su,r8su,r256k,d256k,r1m 326 guard,block,rust,base 9
export FIX_CORE=1
run guard_12 1 2 36-37 r256k,d256k,r16k 914 base,guard 9
run guard_11 1 1 36 d256k,r256k,r16k 109 base,guard 9
