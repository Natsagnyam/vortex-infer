#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
CORE="${1:-1}"
EVENTS="task-clock,cycles,instructions,cache-references,cache-misses,branches,branch-misses"

echo "=== Pinning to Core ${CORE} (LANES=262144, STEPS=512, ITERS=25) ==="
taskset -c "${CORE}" ./bench_act_percentiles

echo ""
echo "=== perf stat (Core ${CORE}) ==="
if command -v perf >/dev/null 2>&1; then
    perf stat -e "${EVENTS}" -- taskset -c "${CORE}" ./bench_act_percentiles
else
    echo "perf not found; install linux-tools-common / linux-tools-$(uname -r)"
fi
