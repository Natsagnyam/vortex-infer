# Vortex-Infer: Zero-Allocation, Hardware-Validated Compute Dossier

**Author:** Natsagnyam Namkhai (Natska) — Ulaanbaatar, Mongolia  
**Background:** MSc Electrical Power Engineering (UMIST); 24 years UK systems/firmware engineering (Alstom Power Conversion / Converteam Rugby, SLE Ltd, NEC UK, Vent-Axia); Mongolian State Laureate  
**Repository:** `https://github.com/Natsagnyam/vortex-infer` (benchmark commit: `a500536`)  
**Target Role:** Software Engineer — ML Optimisation (London, UK)

---

## 1. Engineering Constraints (`Natska-Rule++`)
All CPU and Vulkan compute kernels adhere to strict deterministic runtime invariants:
- **Zero dynamic heap allocation** inside timed loops (static compile-time buffers only).
- **Caller-owned state:** No hidden `static` state inside activation/filter functions (`lag_tc1_c(in, &prev_out, &out)`).
- **Cache-line isolation:** 64-byte alignment (`__attribute__((aligned(64)))`) and 124-byte padding on shared control indices to eliminate false sharing across cores.
- **Bitwise ring buffers:** Power-of-two masking (`& ((1u << N) - 1u)`) instead of modulo (`%`).
- **Thread pinning:** Isolated CPU execution via `taskset -c 1` on kernel-isolated Core 1 (`isolcpus`).

---

## 2. Testbed Hardware
- **Host:** `ASROCK-H81M` running Ubuntu 24.04.4 LTS
- **CPU:** Intel Core i3-4160 (Haswell, AVX2), Core 1 pinned via `taskset -c 1`
- **GPU:** NVIDIA GeForce GTX 950 (Maxwell `GM206`, Mesa **NVK** Vulkan compute driver)

---

## 3. Verified Benchmark Results (`LANES=262,144`, `STEPS=512`, `ITERS=25` CPU / `5` GPU)

| Kernel / Path | Execution | Avg Latency | p50 | p99 | vs. `LAG_C` | Engineering Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **VK_NVK_ReLU_V2** | GPU (`GM206` NVK) | **11.5384 ms** | — | — | **9.50× faster** | Stateless `int32 max(0, x)` (`VkQueryPool` timestamp) |
| **VK_NVK_LAG** | GPU (`GM206` NVK) | **12.5315 ms** | — | — | **8.75× faster** | Stateful `>> 1` temporal filter; **0.92×** (~8% behind) GPU ReLU |
| **ReLU_V2** | CPU Core 1 (C) | 43.3950 ms | 42.6025 ms | 46.3680 ms | 2.53× faster | Scalar `int32 max(0, x)`, no state read-modify-write |
| **LAG_AVX2** | CPU Core 1 (AVX2) | 46.8126 ms | 46.6072 ms | 48.1230 ms | 2.34× faster | 8-lane `_mm256_srai_epi32`, 64B aligned |
| **LAG_C** | CPU Core 1 (C) | 109.6159 ms | 108.4240 ms | 116.6627 ms | 1.00× (ref) | Scalar caller-owned state, zero heap |
| **GELU** (`erff()`) | CPU Core 1 (C) | 2078.97–2204.21 ms | 2073.91–2205.54 ms | 2110.48–2218.36 ms | ~0.05× | Exact libm `erff()` baseline (`VK_NVK_LAG` is **~166–176×** faster) |

### Hardware Performance Counters (`perf stat`, Core 1)
- **IPC:** `1.846` (`387.69B` instructions / `210.05B` cycles)
- **Cache-miss rate:** `15.42%` (`235.49M` misses / `1.53B` references)
- **Branch-miss rate:** `0.00048%` (`217,150` misses / `45.26B` branches)
- **Scalar C ratios:** `LAG / ReLU = 3.07×` | `GELU / LAG = 16.78×`

---

## 4. Key Trade-Offs & Technical Framing
1. **Honest baseline comparison:** `lag_v1_shift` (`TimeConst = 1`, `BIAS = 16`) is a **stateful, causal integer filter**, not a drop-in stateless replacement for GELU in Transformer LLMs.
2. **CPU vs. GPU bottleneck:** On Core 1 alone, scalar `ReLU_V2` edges `LAG_AVX2` (`43.40 ms` vs. `46.81 ms`) because `LAG` executes a read-modify-write on its state array every step. On the GTX 950 via Vulkan NVK, keeping the accumulator in registers amortizes the state update so `VK_NVK_LAG` (`12.53 ms`) lands within **8%** of `VK_NVK_ReLU_V2` (`11.54 ms`).
3. **Numerical parity:** Verified bit-exact (`mismatches = 0`) across naive scalar C, L1-tiled C, AVX2, and Vulkan NVK.

---

## 5. Reproducible Artifacts (`tools/vk_vecadd/`)
- `bench_act_percentiles.c` / `bench_act_percentiles_avx2.c` — C/AVX2 p50/p99 microbenchmarks
- `bench_relu_v2_compare.c` — `LAG_C` vs `LAG_AVX2` vs `int32 ReLU_V2`
- `vk_relu_v2.comp` / `vk_compare_lag_vs_relu.c` — Paired `VkQueryPool` GPU timestamp harness
- `run_perf_act.sh` / `summarize_perf.py` — `isolcpus` Core 1 `perf stat` runner and ratio parser
- `jpeg/` — Verification screenshots and proof plots
