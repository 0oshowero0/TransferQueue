set -euo pipefail
source env.sh
(cd final && cargo fmt && bash build.sh --offline && cargo clippy --release --offline --locked -- -D warnings)
taskset -c 37-38 python3 final/verify.py
taskset -c 37-38 python3 final/verify_cpu.py
taskset -c 37-38 python3 boundaries.py
