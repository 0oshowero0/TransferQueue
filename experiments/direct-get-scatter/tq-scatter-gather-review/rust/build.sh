#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYO3_BUILD_EXTENSION_MODULE=1 cargo build --release --locked "$@"
ln -sfn target/release/libtq_ranges.so tq_ranges.so
