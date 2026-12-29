#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYO3_BUILD_EXTENSION_MODULE=1 cargo build --release --locked "$@"
ln -sfn target/release/libcopy_block.so copy_block.abi3.so
