set -euo pipefail
source env.sh
export PYTHONPATH="$PWD/baseline:$PYTHONPATH"
export FIX_CORE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
for s in separate shared swapped; do
    if [[ "$s" == shared ]]; then unset MAIN_CPU; else export MAIN_CPU=36; fi
    seed=1107
    kinds=base,control,guard,block
    if [[ "$s" == swapped ]]; then seed=633; kinds=guard,block,control,base; fi
    taskset -c 20-36 python3 -u sched_probe.py --cases d256k,r256k,r2su --kinds $kinds --workers 8 --intra 2 --warm 3 --rounds 31 --seed "$seed" --out timeline_$s.csv > timeline_$s.log 2>&1
    grep 'base=' timeline_$s.log
done
