#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
PYO3_BUILD_EXTENSION_MODULE=1 cargo build --release --locked "$@"
ln -sfn target/release/libcopy_probe.so copy_probe.abi3.so
