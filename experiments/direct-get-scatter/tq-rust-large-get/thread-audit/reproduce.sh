#!/usr/bin/env bash
set -eu -o pipefail
cd "$(dirname "$0")"
: "${TQ_REPO:?Set TQ_REPO to a TransferQueue checkout containing 223057c}"
RUST_LAB="${RUST_LAB:-$PWD/../../tq-scatter-gather-review}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 RAY_USAGE_STATS_ENABLED=0 RAY_ENABLE_AUTO_CONNECT=0
snap=$(mktemp -d)
git -C "$TQ_REPO" archive 223057c5696bf1517658159df3cbf689c4560f5e transfer_queue | tar -C "$snap" -xf -
export PYTHONPATH="$snap:$RUST_LAB/numpy310:$RUST_LAB"
bash "$RUST_LAB/numpy310/build.sh"
bash run.sh
bash glibc.sh
python3 show.py
