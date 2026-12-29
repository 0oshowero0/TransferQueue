set -euo pipefail
source env.sh
export PYTHONPATH="$PWD/baseline:$PYTHONPATH"
export FIX_CORE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
run() {
    name=$1 workers=$2 intra=$3 mask=$4 cases=$5 seed=$6 kinds=$7 rounds=$8
    taskset -c "$mask" python3 -u compare.py --cases "$cases" --kinds "$kinds" --workers "$workers" --intra "$intra" --warm 2 --rounds "$rounds" --seed "$seed" --out "$name.csv" > "$name.log" 2>&1
    echo "$name"; grep 'base=' "$name.log"
}
run choose 8 2 20-35 mix,mixmid,mix16,thin,mid2,edge2,wide2,r32k,r2su,r4su,r8su,r256k 666 base,hybrid,maximum,block 9
