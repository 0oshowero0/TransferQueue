set -e
for ver in 50:1 50-51:1 50-51:2; do
    mask=${ver%:*}
    intra=${ver#*:}
    for MODE in fresh touch; do
        export MODE
        out="v-$mask-$intra-$MODE.csv"
        taskset -c $mask python3 -u audit.py --cases r256k,d256k --kinds base,rust --workers 1 --intra $intra --warm 2 --rounds 7 --seed 553 --out "$out" 2>"$out.log"
    done
done
