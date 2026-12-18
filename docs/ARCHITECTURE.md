# vortex-infer Architecture & Verification Status

## Honest Verification Split

- **Verified on `ASROCK-H81M` (Ubuntu 24.04, Intel Core i3-4160, GCC 13, C++20, CPU-only):**
  - Step 1: `StaticArena` (64-byte aligned) and cache-isolated `SpscRingBuffer` (`vortex_step1_smoke`, 100k items).
  - Step 2: `mmap`-backed weight loader (`vortex_step2_smoke`, `diff=0.000e+00`).
  - Step 3: `128x128x128` GEMM baseline (naive, tiled, AVX2+FMA) and INT8 roundtrip checks (`vortex_step3_smoke`).
  - Step 5 (CPU path): Pre-allocated arena/ring pipeline and core pinning (`vortex_step5_smoke`, 10,000 batches, 3072 B arena, checksum `2560000.00`).
  - Telemetry: Isolated-core `perf stat` baseline on Core 1 (`isolcpus=1 nohz_full=1 rcu_nocbs=1 irqaffinity=0`).
- **Pending GPU-node verification (`nvcc` / `ncu` not installed on `ASROCK-H81M`):**
  - `src/fused_gemm.cu` (compile, correctness, and zero-per-call-allocation audit).
  - `src/gemm_tiled_sm30.cu` (refactor/verify off per-call `cudaMalloc` onto a startup-reserved `DeviceArena` + pinned host slabs).
  - `src/flash_attn.cu` (implementation, compile, and numerical check).
  - `ncu` kernel metrics and arithmetic-intensity roofline plots.

## Memory & Concurrency Rules (Natska-Rule++)

- No heap allocation (`malloc` / `new`) inside hot inference or ring-buffer loops.
- Separate producer/consumer control state with cache-line isolation and bitwise power-of-two ring masking.
- Keep CUDA device slabs reserved outside timed/dispatch loops; do not paste unmeasured GPU numbers into release docs.
