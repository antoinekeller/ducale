#!/bin/bash
# 1 Hz: time, MemAvailable MB, SwapFree MB, GPU load (0-1000), GPU MHz, hottest zone mC ; fsynced so a crash leaves the trace
while true; do
  a=$(awk "/MemAvailable/{print int(\$2/1024)}" /proc/meminfo); s=$(awk "/SwapFree/{print int(\$2/1024)}" /proc/meminfo)
  l=$(cat /sys/devices/platform/17000000.gpu/load 2>/dev/null); f=$(( $(cat /sys/devices/platform/17000000.gpu/devfreq/17000000.gpu/cur_freq 2>/dev/null || echo 0) / 1000000 ))
  t=$(cat /sys/class/thermal/thermal_zone*/temp 2>/dev/null | sort -n | tail -1)
  echo "$(date +%T) avail=$a swapfree=$s gpuload=$l gpumhz=$f temp=$t" >> memlog.txt; sync memlog.txt
  sleep 1
done
