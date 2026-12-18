# vortex-infer Architecture & Telemetry

## Core Design Principles
- **Zero Heap Allocation in Hot Paths:** `StaticArena` serves 64-byte aligned buffers from static storage (`no malloc` during execution).
- **Cache-Line Isolation & Lock-Free IPC:** `SpscRingBuffer` isolates producer and consumer state across cache lines (`alignas(64)`).
- **Zero-Copy Weights:** `MappedWeightFile` and `TensorView2D<T>` wrap `mmap` regions directly.
- **SIMD & Loop Blocking:** `gemm_tiled_f32<32>` and `gemm_avx2_fma_f32<32>` (2x `__m256` FMA unrolling) cut `128x128x128` GEMM time from `~6.2 ms` (`naive`) to `~0.13–0.16 ms` (`avx2`) on `ASROCK-H81M`.
- **Core Isolation:** With `isolcpus=1 nohz_full=1 rcu_nocbs=1 irqaffinity=0`, pinning to core `1` holds instruction count variance to `+-0.05%` across 5 runs.

## Verified Run (ASROCK-H81M, Core 1 Isolated)
- `vortex_step5_smoke`: `batches=10000`, `arena_used=3072 B`, `checksum=2560000.00`
- `vortex_step3_smoke` (`perf stat -r 5`): `16,395,064` cycles, `19,846,216` instructions (`+- 0.17%`), `avx2` best `0.129 ms`
- CUDA status on `ASROCK-H81M`: `nvcc`/`nvidia-smi`/`ncu` not installed; CMake skips CUDA targets cleanly via `check_language(CUDA)`.
