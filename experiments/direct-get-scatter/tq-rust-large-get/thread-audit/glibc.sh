set -e
for param in high low; do
    if [[ "$param" == high ]]; then
        export GLIBC_TUNABLES=glibc.cpu.x86_rep_movsb_threshold=16777216
    else
        unset GLIBC_TUNABLES
    fi
    out="v-$param-1-fresh.csv"
    /lib64/ld-linux-x86-64.so.2 --list-tunables | grep -E 'rep_movs|non_temp'
    MODE=fresh taskset -c 50-51 python3 -u audit.py --cases d256k,r256k --kinds base,rust --workers 1 --intra 1 --warm 2 --rounds 11 --seed 720 --out "$out" 2>"$out.log"
done
