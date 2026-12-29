set -euo pipefail
source env.sh
for setting in 8-2 1-1 8-1; do
   cores=20-35
   if [[ "$setting" == "1-1" ]]; then cores=36; fi
   taskset -c "$cores" python3 -u replay.py --cases d256k,r256k,r1m,r16k --kinds base,rust,b128,b256,b512,b1024 --workers "${setting%-*}" --intra "${setting#*-}" --warm 2 --rounds 7 --out "pilot-$setting.csv" > "pilot-$setting.log" 2>&1
   tail -4 "pilot-$setting.log"
done
