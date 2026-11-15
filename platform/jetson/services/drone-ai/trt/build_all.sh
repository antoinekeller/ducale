#!/bin/bash
# one process per engine so the builder gives its memory back in between; a guard kills the build if RAM runs out
# (an exhausted Jetson hangs and reboots instead of killing the process)
WS=${WS:-768}
for n in "$@"; do
  python3 build_engines.py onnx plans $n --workspace-mb $WS >> build.log 2>&1 &
  pid=$!
  while kill -0 $pid 2>/dev/null; do
    a=$(awk "/MemAvailable/{print int(\$2/1024)}" /proc/meminfo)
    if [ "$a" -lt 350 ]; then kill -9 $pid; echo "GUARD: killed $n at $a MB available" >> build.log; fi
    sleep 0.5
  done
done
echo ALL_DONE >> build.log
