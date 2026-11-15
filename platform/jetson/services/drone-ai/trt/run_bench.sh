#!/bin/bash
# Run every backend in its own process (memory is only comparable that way), JSON results in results/.
# Needs the Jetson with vlm-server stopped. Usage: ./run_bench.sh [reps]
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/pylib" HF_HUB_OFFLINE=1
PY=/home/nano/vlm/env/bin/python3
mkdir -p results
REPS=${1:-3}
for mode in ctx int8 bf16 trt; do
  echo "=== $mode  (available before: $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) MB)"
  $PY bench.py $mode --plans plans --reps $REPS --json results/$mode.json 2>&1 | grep -v -i "warn\|new version\|malicious\|^- \|^\.\|stream"
  sleep 3
done
echo BENCH_DONE
