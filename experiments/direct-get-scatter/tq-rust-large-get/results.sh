set -euo pipefail
source env.sh
export PYTHONPATH="$PWD/baseline:$PYTHONPATH"
export FIX_CORE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
run() {
    name=$1 workers=$2 intra=$3 mask=$4 cases=$5 seed=$6 kinds=$7 rounds=$8
    taskset -c "$mask" python3 -u compare.py --cases "$cases" --kinds "$kinds" --workers "$workers" --intra "$intra" --warm 2 --rounds "$rounds" --seed "$seed" --out "$name.csv" > "$name.log" 2>&1
    echo "$name"; grep 'base=' "$name.log"
}
export MAIN_CPU=36
run results 8 2 20-36 r256k,d256k,r1m,r8su,r4su,r2su,mix,thin,rcross,r16k,d1k,rtoken 1044 base,rust,block,guard 11
