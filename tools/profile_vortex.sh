#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../build"
if grep -q "isolcpus=1" /proc/cmdline; then
  taskset -c 1 perf stat -r 5 -e task-clock,cycles,instructions,branches,branch-misses,cache-references,cache-misses -- ./vortex_step3_smoke
  taskset -c 0 ./vortex_step5_smoke
else
  perf stat -r 5 -e task-clock,cycles,instructions,branches,branch-misses,cache-references,cache-misses -- ./vortex_step3_smoke
  ./vortex_step5_smoke
fi
