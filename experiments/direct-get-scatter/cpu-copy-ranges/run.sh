#!/usr/bin/env bash
# Run in a fresh copy, CSV paths are relative to the current directory.
set -euo pipefail
: "${TQ_REPO:?Set TQ_REPO to an existing TransferQueue checkout containing 223057c}"
snap=$(mktemp -d)
git -C "$TQ_REPO" archive 223057c5696bf1517658159df3cbf689c4560f5e transfer_queue | tar -C "$snap" -xf -
export PYTHONPATH="$snap${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 RAY_USAGE_STATS_ENABLED=0 RAY_ENABLE_AUTO_CONNECT=0
cpu_run() { taskset -c "${CPUS:-20-36}" python3 -u "$@"; }
probe() { taskset -c "${PAIR:-43-44}" python3 -u "$@"; }
forward=rinline,rtoken,r16k,r256k,rwide,rcross,d1k,d256k
backward=d256k,d1k,rcross,rwide,r256k,r16k,rtoken,rinline
echo "TQ lab snapshot in $snap"
case "${1:-basic}" in
  basic)
    probe torch_cpu.py
    probe torch_graphs.py
    probe numpy_structured.py
    probe numpy_threads.py
    probe dtype_probe.py
    export NUMBA_CACHE_DIR="$snap/jit"
    for trial in 1 2 3; do probe cold.py; done
    cpu_run replay.py --cases "$forward" --kinds base,put,records,jit,slices --warm 2 --rounds 9 --seed 363 --out runs.csv
    ;;
  ucx)
    # Only the lab-tested Linux x86-64 UCX version, no MPI preload in this process.
    ucx_info -v | grep -F 'Library version: 1.20.0'
    probe boundaries.py
    probe range_checks.py
    cpu_run replay.py --cases "$backward" --kinds ucx,jit,records,base --warm 2 --rounds 9 --seed 971 --out reverse.csv
    probe gather.py
    probe threads.py
    ;;
  mpi)
    export TEST_MPI=1 UCX_TLS=self MPIR_CVAR_CH4_NETMOD=ucx
    probe boundaries.py
    probe range_checks.py
    cpu_run replay.py --cases "$forward" --kinds base,jit,mpi --warm 2 --rounds 9 --seed 271 --out mpi.csv
    cpu_run replay.py --cases r256k,r16k,rinline --kinds mpi,jit,base --workers 1 --warm 2 --rounds 7 --seed 192 --out mpi1.csv
    probe gather.py
    probe threads.py
    ;;
  *) echo "Modes: basic, ucx, mpi"; exit 1;;
esac
