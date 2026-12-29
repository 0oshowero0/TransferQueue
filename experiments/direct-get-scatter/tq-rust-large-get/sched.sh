set -euo pipefail
source env.sh
export PYTHONPATH="$PWD/baseline:$PYTHONPATH"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
for s in pin free; do
    if [ "$s" == pin ]; then export FIX_CORE=1; else unset FIX_CORE; fi
    taskset -c 20-35 python3 -u sched_probe.py --cases d256k,r256k,r2su --kinds base,control,guard,block --workers 8 --intra 2 --warm 3 --rounds 31 --seed 1107 --out timeline_$s.csv > timeline_$s.log 2>&1
    grep 'base=' timeline_$s.log
done
