# Vulkan Compute & Tiled GEMM Benchmarks (`tools/vk_vecadd`)

Standalone C/Vulkan benchmarks in `vortex-infer` for validating open-source **NVK** GPU compute on **NVIDIA GeForce GTX 950 (GM206, Maxwell `sm_52`)** atop the `nouveau` kernel driver, without swapping out the proprietary driver or disturbing isolated CPU scheduling (`isolcpus`) on `ASROCK-H81M`.

## Reproducible Proof (Core 1 + NVK)

```bash
cd ~/vortex-infer/tools/vk_vecadd
glslangValidator -V vecadd.comp -o vecadd.spv && spirv-val vecadd.spv
glslangValidator -V gemm_tiled.comp -o gemm_tiled.spv && spirv-val gemm_tiled.spv
gcc -O2 -Wall -Wextra vk_vecadd.c -o vk_vecadd -lvulkan -lm
gcc -O2 -Wall -Wextra vk_gemm.c -o vk_gemm -lvulkan -lm
taskset -c 1 ./vk_gemm 512 512 512 --no-verify
```

## Bingo! Register-resident compute kernel in user space
LAG_AVX2_UNF round-trips the 262,144-lane state between memory and YMM registers on all 512 steps (52.18 ms avg), whereas LAG_AVX2_FUS keeps the state register-resident across the entire 512-step recurrence with a single load and store per 8-lane chunk (19.91 ms avg, 2.62× faster, zero parity mismatches).


### Side-by-Side Verdict (GPU vs. CPU Battleground)

| Kernel / Metric | Battleground | Measured Value | vs. `LAG_AVX2_FUS` (`19.91 ms`) | What It Actually Measures |
| :--- | :---: | :---: | :---: | :--- |
| **VK_NVK_ReLU_V2** (GPU ts) | **GPU** (GTX 950 / NVK) | **11.52–11.52 ms/iter** | **1.73× faster** | Device-side `VkQueryPool` GPU time (`ITERS=5`) |
| **VK_NVK_LAG** (GPU ts) | **GPU** (GTX 950 / NVK) | **12.52–12.55 ms/iter** | **1.59× faster** | Device-side `VkQueryPool` GPU time (`ITERS=5`) |
| **LAG_AVX2_FUS** (Core 1) | **CPU** (i3-4160 / YMM) | **19.91 ms** (p99: 19.96 ms) | **1.00× baseline** | Register-resident AVX2 loop (`ITERS=25`, `mismatches=0`) |
| **Full binary wall-clock** (`time -v`) | **CPU + GPU** (end-to-end process) | **180 ms** (`0:00.18`) | **~9× slower** (one-shot process) | Init + Vulkan/Mesa setup + both suites + teardown |

### Latest Core 1 Comparison Table (`play_fused_avx2_lag`)

| Kernel | Avg Latency | min | p50 | p99 | max | vs. `LAG_AVX2_FUS` | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **LAG_AVX2_FUS** | **19.9102 ms** | 19.8899 ms | 19.9026 ms | 19.9566 ms | 20.0063 ms | **1.00× (fastest)** | 1× load/store, state in YMM (`mismatches=0`, `lane[0]=48`) |
| **ReLU_V2** | 33.5995 ms | 33.2472 ms | 33.3887 ms | 34.5325 ms | 35.1038 ms | 1.69× slower | Scalar `int32 max(0,x)`, 512 separate stores |
| **ReLU_STD** | 39.9302 ms | 39.5565 ms | 39.7114 ms | 41.1811 ms | 41.2659 ms | 2.01× slower | Original FP32 `max(0,x)`, 512 separate stores |
| **LAG_AVX2_UNF** | 52.1793 ms | 51.4927 ms | 51.6898 ms | 54.6765 ms | 55.8540 ms | 2.62× slower | 512× load/store `g_prev` (memory-bound) |

LAG_AVX2_UNF_vs_LAG_AVX2_FUS:
![LAG_AVX2_UNF_vs_LAG_AVX2_FUS](jpeg/LAG_AVX2_UNF_vs_LAG_AVX2_FUS.jpeg)

fused_kernel_register:
![fused_kernel_register](jpeg/fused_kernel_register.jpeg)


## Workspace Layout

- `tools/vk_vecadd/vk_vecadd.c` / `vecadd.comp` — Vector addition sanity benchmark (`N = 1024`) with GPU timestamp queries.
- `tools/vk_vecadd/vk_gemm.c` / `gemm_tiled.comp` — Tiled FP32 GEMM (`16x16` tiles, push constants `{M, N, K}`, `--no-verify`, `VK_QUERY_TYPE_TIMESTAMP`).

## Build & Test Instructions

### 1. Compile Shaders and Verify SPIR-V

```bash
cd ~/vortex-infer/tools/vk_vecadd
glslangValidator -V vecadd.comp -o vecadd.spv
spirv-val vecadd.spv
glslangValidator -V gemm_tiled.comp -o gemm_tiled.spv
spirv-val gemm_tiled.spv
```

### 2. Build Host Binaries

```bash
gcc -O2 -Wall -Wextra vk_vecadd.c -o vk_vecadd -lvulkan -lm
gcc -O2 -Wall -Wextra vk_gemm.c -o vk_gemm -lvulkan -lm
```

### 3. Run Benchmarks & Verification

```bash
./vk_vecadd
./vk_gemm 128 128 128
./vk_gemm 256 256 256
./vk_gemm 512 512 512 --no-verify
```

## Test Results Comparison (`512x512x512` FP32 on `ASROCK-H81M`)

| Method | Hardware / Backend | Latency | Throughput | Speedup vs. Naive | Verification |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Naive** (triple loop) | Core 1 CPU (scalar) | `_TBD ms_` | `_TBD GFLOP/s_` | `1.0x` | Reference |
| **CPU Tiled** (cache-blocked) | Core 1 CPU (scalar) | `_TBD ms_` | `_TBD GFLOP/s_` | `_TBD_` | `max_diff ≈ 0` |
| **AVX2 + FMA** (`vortex_step3_smoke`) | Core 1 CPU (SIMD) | **`10.368 ms`** | **`~25.9 GFLOP/s`** | `_TBD_` | Verified baseline |
| **Vulkan NVK** (`16x16` tiled) | GTX 950 (GM206, pure GPU) | **`11.828 ms`** | **`22.70 GFLOP/s`** | `_TBD_` | `max_diff=skipped` (`weights_f32.bin`) |
| **Vulkan NVK** (`16x16` tiled) | GTX 950 (GM206, wall submit+wait) | **`11.895 ms`** | **`~22.57 GFLOP/s`** | `_TBD_` | `~67 us` dispatch overhead |

### Additional NVK Scaling Sweeps

| Workload | Backend | `avg_submit_wait` | `avg_gpu_ts` | Throughput | Verification |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `vecadd` (`N=1024`) | NVK GM206 | — | `17.108 us` | — | `max_diff=0.000e+00` |
| `128x128x128` FP32 | NVK GM206 | `0.235 ms` | `0.228 ms` | `18.41 GFLOP/s` | `max_diff=0.000e+00` |
| `256x256x256` FP32 | NVK GM206 | `1.587 ms` | `1.526 ms` | `21.98 GFLOP/s` | `max_diff=0.000e+00` |
| `512x512x512` FP32 | NVK GM206 | `11.895 ms` | `11.828 ms` | `22.70 GFLOP/s` | `max_diff=skipped` |

## Theory of Computer Math Methods

### 4.1 Matrix Multiplication (GEMM) Complexity

$$
C_{i,j} = \sum_{k=0}^{K-1} A_{i,k} B_{k,j}
$$

$$
\mathrm{FLOPs} = 2 M N K \quad (2 \times 512^3 = 268{,}435{,}456 \text{ FLOPs at } 512^3)
$$

$$
\mathrm{GFLOP/s} = \frac{2 M N K}{t_{\mathrm{gpu}} \cdot 10^9}
$$

### 4.2 Arithmetic Intensity & Tiled Blocking

$$
AI_{\mathrm{naive}} = \frac{2}{2 \cdot 4} = 0.25 \text{ FLOP/byte}
$$

$$
AI_{\mathrm{tiled}} = \frac{2 T^3}{2 T^2 \cdot 4} = \frac{T}{4} \text{ FLOP/byte} \quad (4.0 \text{ FLOP/byte at } T = 16)
$$

### 4.3 Numerical Stability & Verification Error

$$
E_{\max} = \max_{i,j} \left| C_{\mathrm{gpu}}(i,j) - C_{\mathrm{ref}}(i,j) \right|
$$

IEEE 754 FP32 machine epsilon is `ε ≈ 1.19 × 10⁻⁷`; exact `0.000e+00` was observed on `128^3` and `256^3`.

### 4.4 Hardware Timing & Amortization (`avg_submit_wait` vs. `avg_gpu_ts`)

- **`avg_submit_wait` (CPU wall-clock time):** Measured with `clock_gettime(CLOCK_MONOTONIC)` around the `vkQueueSubmit()` + `vkQueueWaitIdle()` loop. Captures submission, Mesa NVK driver overhead, PCIe wake-up, GPU execution, and sync.
- **`avg_gpu_ts` (pure GPU hardware timestamp):** Measured via `VK_QUERY_TYPE_TIMESTAMP` (`TOP_OF_PIPE` to `BOTTOM_OF_PIPE`), isolating shader execution on the GTX 950:

$$
\Delta t_{\mathrm{gpu}} = (t_{\mathrm{end}} - t_{\mathrm{start}}) \cdot \mathrm{timestampPeriod}
$$

- **Overhead gap (`avg_submit_wait - avg_gpu_ts`):** `~7 us` at `128^3`, `~61 us` at `256^3`, and `~67 us` (`~0.6%`) at `512^3`.

## Useful Info & Captures

### L1, L2, L3 Caches of My PC

![myPC_L1_L2_L3_caches](jpeg/myPC_L1_L2_L3_caches.jpg)

### CPU Tiled or AVX2

![Tiled_or_AVX2](jpeg/Tiled_or_AVX2.jpg)

### Test 512x512x512

![test_512](jpeg/test_512.png)

## Intuition & Analogy (Author Notes)

At the hardware level, inference is numbers, multiplication, addition, and subtraction. As a loose analogy (not literal neuroscience):

- **`weights_f32.bin` as a frozen prior:** Unlike a living brain—which keeps adapting after birth—an inference checkpoint holds fixed parameters learned during training.
- **Neurons, weights, and bias:** Each output unit combines inputs via learned weights, adds a bias (a per-unit/channel threshold shift, not one universal value across all inputs), and typically applies a non-linear activation before feeding the next layer.
- **Directional flow & layer count:** Signals propagate forward through weight matrices/vectors. A single `vk_gemm` run is **one** GEMM stage, not automatically two hidden layers plus a decision.
- **Tiling and FMA:** Cache tiling (such as `16x16` shared-memory tiles or SIMD strip-mining) and FMA instructions accelerate the same sums; they do not alter the mathematical objective.
- **The minister / gut-feeling metaphor:** A fast forward pass resembles an automatic prior or "gut feeling" triggered before deliberation—except a static model has no ethics or accountability.
## Integer Shift-Lag Comparison (`simple_lag_filter.c`, `BIAS = 16`, `input[0] == 0`)

| `TimeConst` | Shift Rule | Start (`step 0`) | Peak (`lag_out`) | Dip (`out + BIAS` @ step 6) | Role / Fit |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **`1`** | `diff >> 1` (50%) | `0` (`+16`) | `104` | `-3` | **Default** — fastest tracking, preserves negative excursions |
| **`2`** | `diff >> 2` (25%) | `0` (`+16`) | `65` | `30` | **Balanced** — smoother response for noisy/quantized lanes |
| **`3`** | `diff >> 3` (12.5%) | `0` (`+16`) | `39` | `34` | **Heavy lag** — slow hold/drift lanes; too sluggish as default |

Version1 with gcc / Natska-Rule++:
static inline void lag(int32_t in, int32_t * restrict previous_out, int32_t * restrict new_out) {
    // here  no static copy_out allowed. Because it is required to be done per call / per circuit.
    int32_t prev = *previous_out;
    int32_t out  = prev + ((in - prev) >> 1);
    *new_out      = out;
    *previous_out = out;
}

Version2 by references: 
static inline void lag(int32_t in, int32_t &previous_out, int32_t &new_out) {
    // here  no static copy_out allowed. Because it is required to be done per call / per circuit.
    int32_t prev = previous_out;
    int32_t out  = prev + ((in - prev) >> 1);
    new_out      = out;
    previous_out = out;
}

Version3 by AVX2 helper (same math, 8 lanes at once):
static inline void lag_avx2_tc1_vec(int32_t in_scalar, int32_t *state_vec) {
    __m256i v_in    = _mm256_set1_epi32(in_scalar);
    __m256i v_state = _mm256_load_si256((const __m256i *)state_vec);
    __m256i v_diff  = _mm256_sub_epi32(v_in, v_state);
    __m256i v_step  = _mm256_srai_epi32(v_diff, 1);
    __m256i v_out   = _mm256_add_epi32(v_state, v_step);
    _mm256_store_si256((__m256i *)state_vec, v_out);
}
// data parallelism, one call to lag_avx2_tc1_vec() advances 8 independent lag() filters at once (lanes i through i+7 in a single 256-bit YMM register)
Lag filter Test results:
![Lag_filter_Test](jpeg/lag_filter_tested.png)

vk_lag_512_tc1_Test:
![vk_lag_512_tc1_Test](jpeg/vk_lag_512_tc1.png)

## 4-Backend `lag_tc1` Comparison (`LANES=262144`, `STEPS=8`, `TimeConst=1`, `BIAS=16`)

| Backend | Hardware / Driver | Avg Latency | Parity vs. Naive | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **AVX2** | Core 1 CPU (`isolcpus`) | **`2.5401 ms/iter`** | `0` errors | Fastest on this stateful pass |
| **Tiled** | Core 1 CPU (`isolcpus`) | `2.5500 ms/iter` | `0` errors | Cache-blocked `64`-lane check |
| **Naive** | Core 1 CPU (`isolcpus`) | `2.6915 ms/iter` | Reference | Scalar baseline |
| **Vulkan NVK** (`avg_gpu_ts`) | GTX 950 (`GM206`) | `3.1842 ms/iter` | Exact match | Pure GPU timestamp (`1.000 ns` period) |
| **Vulkan NVK** (`avg_submit_wait`) | GTX 950 (`GM206`) | `6.5360 ms/iter` | Exact match | Includes 8x submit+wait overhead/iter |
## 512x512x512 `lag_tc1` Comparison (`TimeConst=1`, `BIAS=16` on `ASROCK-H81M`)

| Backend | Hardware / Driver | Avg Latency | Speedup vs. Naive | Verification |
| :--- | :--- | :---: | :---: | :--- |
| **AVX2** | Core 1 CPU (`isolcpus`) | **`5.7197 ms/iter`** | `2.40x` | `avx2_err=0`, `lag_out=38` |
| **Tiled** | Core 1 CPU (`isolcpus`) | `7.4123 ms/iter` | `1.85x` | `tiled_err=0` |
| **Vulkan NVK** (wall) | GTX 950 (`GM206`, `avg_submit_wait`) | `12.1169 ms/iter` | `1.13x` | Exact match (`lag_out=38`) |
| **Vulkan NVK** (GPU) | GTX 950 (`GM206`, `avg_gpu_ts`) | `12.0390 ms/iter` | `1.14x` | Exact match (`lag_out=38`) |
| **Naive** | Core 1 CPU (`isolcpus`) | `13.7229 ms/iter` | `1.00x` | Reference |
![lag_bench_test_OK](jpeg/lag_bench_test_OK.png)


## Standalone Activation Microbenchmark (`512x512x512` on `ASROCK-H81M`, Core 1 `isolcpus`)

| Activation | Avg Latency | Speedup vs. GELU | Speedup vs. ReLU | Check Value |
| :--- | :---: | :---: | :---: | :--- |
| **LAG** (`lag_avx2_tc1_vec`) | **`5.9541 ms/iter`** | **`589.3x`** | **`27.9x`** | `lane0+BIAS = 54` |
| **ReLU** (`run_relu`) | `166.1003 ms/iter` | `21.1x` | `1.0x` | `out[0] = -0.000`, `acc = 128.000` |
| **GELU** (`run_gelu_fast`) | `3508.6598 ms/iter` | `1.0x` | `0.047x` | `out[0] = -0.000`, `acc = 128.000` |

> **Note:** Measured via `tools/vk_vecadd/act_512_bench_fixed.c` (`LANES = 262144`, `STEPS = 512`, `ITERS = 5`). Separate from the raw `512x512x512` FP32 GEMM table above.
## Acronyms

- **AI** — Arithmetic Intensity (floating-point operations per byte transferred)
- **AVX2** — Advanced Vector Extensions 2 (256-bit SIMD CPU instruction set)
- **BSP** — Board Support Package
- **CLI** — Command-Line Interface
- **CPU** — Central Processing Unit
- **DKMS** — Dynamic Kernel Module Support
- **FMA** — Fused Multiply-Add
- **FLOP / FLOPs** — Floating-Point Operation(s)
- **FP32** — IEEE 754 32-bit Single-Precision Floating-Point
- **GEMM** — General Matrix Multiplication
- **GFLOP/s** — Giga Floating-Point Operations per Second (`10⁹` FLOP/s)
- **GPU** — Graphics Processing Unit
- **IEEE** — Institute of Electrical and Electronics Engineers
- **NVK** — Open-source Mesa Vulkan driver for NVIDIA GPUs
- **SIMD** — Single Instruction, Multiple Data
- **SPIR-V** — Standard Portable Intermediate Representation (Vulkan shader bytecode)

## MIT License

Copyright (c) 2026 Natsagnyam Namkhai

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Verification & Visual Evidence (`jpeg/`)

| Stage / Artifact | File | Notes |
| :--- | :--- | :--- |
| Tiled vs. AVX2 comparison | ![Tiled_or_AVX2](jpeg/Tiled_or_AVX2.jpg) | Early backend trade-off check on `ASROCK-H81M` |
| Host cache hierarchy | ![myPC_L1_L2_L3_caches](jpeg/myPC_L1_L2_L3_caches.jpg) | Core i3-4160 L1/L2/L3 layout reference |
| 512 baseline check | ![test_512](jpeg/test_512.png) | Initial `512` workload verification |
| Lag filter test | ![lag_filter_tested](jpeg/lag_filter_tested.png) | `lag_v1_shift` (`TimeConst = 1`, `BIAS = 16`) functional check |
| AVX2 parity | ![avx2_lag_ok](jpeg/avx2_lag_ok.png) | `_mm256_srai_epi32` 8-lane vector verification |
| Benchmark pass | ![lag_bench_test_OK](jpeg/lag_bench_test_OK.png) | CPU benchmark run confirmation |
| LAG vs. GELU & ReLU | ![LAG_wins_GELU_ReLU](jpeg/LAG_wins_GELU_ReLU.png) | Standalone activation throughput comparison |
| Vulkan NVK `512x512x512` | ![vk_lag_512_tc1](jpeg/vk_lag_512_tc1.png) | GTX 950 (`GM206`) caller-owned state run (`mismatches=0`) |
| 3-stage generator | ![3-StageComparisonGenerator](jpeg/3-StageComparisonGenerator.png) | `lag_3stage_compare` build and CLI trace |
| 3-stage PPM proof | ![3-stage-lag-ppm-Proved](jpeg/3-stage-lag-ppm-Proved.png) | Maximized 3-panel `1920x1080` split-screen proof |

## AVX2 & Vulkan NVK Benchmark Results (`LANES=262,144`, `STEPS=512`, `ITERS=25`)

Tested on `ASROCK-H81M` (Intel Core i3-4160, Core 1 pinned via `taskset -c 1` / `isolcpus`) and NVIDIA GeForce GTX 950 (Maxwell `GM206`, Mesa NVK Vulkan compute).

### Latest Core 1 Comparison Table (`play_fused_avx2_lag`)

| Kernel | Avg Latency | min | p50 | p99 | max | vs. `LAG_AVX2_FUS` | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **LAG_AVX2_FUS** | **19.9102 ms** | 19.8899 ms | 19.9026 ms | 19.9566 ms | 20.0063 ms | **1.00× (fastest)** | 1× load/store, state in YMM (`mismatches=0`, `lane[0]=48`) |
| **ReLU_V2** | 33.5995 ms | 33.2472 ms | 33.3887 ms | 34.5325 ms | 35.1038 ms | 1.69× slower | Scalar `int32 max(0,x)`, 512 separate stores |
| **ReLU_STD** | 39.9302 ms | 39.5565 ms | 39.7114 ms | 41.1811 ms | 41.2659 ms | 2.01× slower | Original FP32 `max(0,x)`, 512 separate stores |
| **LAG_AVX2_UNF** | 52.1793 ms | 51.4927 ms | 51.6898 ms | 54.6765 ms | 55.8540 ms | 2.62× slower | 512× load/store `g_prev` (memory-bound) |

### Multi-Run Core 1 Stability (`taskset -c 1 ./play_fused_avx2_lag`)

| Run | `LAG_AVX2_UNF` (`avg` / `p99`) | `LAG_AVX2_FUS` (`avg` / `p99`) | `ReLU_V2` (`avg` / `p99`) | `LAG_AVX2_FUS` vs `ReLU_V2` | `LAG_AVX2_FUS` vs `UNF` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1** | 36.1999 / 50.4409 ms | **19.9533 / 19.9687 ms** | 32.9742 / 36.4190 ms | **1.65× faster** | **1.81× faster** |
| **2** | 36.9366 / 38.2817 ms | **19.9515 / 19.9646 ms** | 30.6237 / 30.7566 ms | **1.53× faster** | **1.85× faster** |
| **3** | 42.4550 / 44.2575 ms | **19.9529 / 19.9718 ms** | 29.5993 / 30.4355 ms | **1.48× faster** | **2.13× faster** |

### Cross-Backend Reference Points

| Backend / Kernel | Measured Time | Notes |
| :--- | :---: | :--- |
| **VK_NVK_ReLU_V2** | 11.54 ms | Vulkan NVK `VkQueryPool` timestamp (GTX 950) |
| **VK_NVK_LAG** | 12.53 ms | Vulkan NVK `VkQueryPool` timestamp (`0.92×` vs `ReLU_V2`, `mismatches=0`) |
| **LAG_AVX2_FUS** | 19.91 ms | Register-resident AVX2 loop fusion (Core 1) |
| **LAG_AVX2** | 46.81 ms | Prior AVX2 baseline |
| **LAG_C** | 109.62 ms | Scalar C baseline |
| **GELU (`erff()`)** | 2078.97 ms | Scalar `erff()` reference baseline |

### `LAG_AVX2_UNF` vs. `LAG_AVX2_FUS`

`LAG_AVX2_UNF` round-trips the 262,144-lane state between memory and YMM registers on all 512 steps (52.18 ms avg, ~1.07 GiB traffic), whereas `LAG_AVX2_FUS` keeps the state register-resident across the entire 512-step recurrence with a single load and store per 8-lane chunk (19.91 ms avg, 2.62× faster, ~2.09 MiB traffic, zero parity mismatches).

### Working Principle & Engineering Philosophy (`Natska-Rule++`)

- **Hardware honesty & empirical proof:** Benchmark with pinned cores (`taskset -c 1`, `isolcpus`), percentiles (`min`, `p50`, `p99`, `max`), hardware timestamps, and bit-exact parity checks—and explicitly disclose loop-fusion asymmetries (e.g., `LAG_AVX2_FUS` fuses 512 temporal steps in registers while `ReLU_STD`/`ReLU_V2` perform 512 separate output stores).
- **Zero dynamic allocation:** Static, aligned buffers (`__attribute__((aligned(64)))`) with no heap churn in hot paths.
- **Cache-line & MESI discipline:** Separate control structures with 124-byte isolation padding where shared state exists, keeping hot recurrences resident in registers whenever causality allows.
- **Branchless / shift-friendly math:** Power-of-two bitwise masking (`& MASK`) instead of modulo, and deterministic integer shifts (`>> 1`) where appropriate.

## AVX2 & Vulkan NVK Benchmark Results (`LANES=262,144`, `STEPS=512`, `ITERS=25`)

Tested on `ASROCK-H81M` (Intel Core i3-4160, Core 1 pinned via `taskset -c 1` / `isolcpus`) and NVIDIA GeForce GTX 950 (Maxwell `GM206`, Mesa NVK Vulkan compute).

### Architecture Comparison Diagram

![Diagram comparing LAG_AVX2_UNF memory-bound loop against LAG_AVX2_FUS register-resident loop](jpeg/LAG_AVX2_UNF_vs_LAG_AVX2_FUS.jpeg)


### Latest Core 1 Comparison Table (`play_fused_avx2_lag`)

| Kernel | Avg Latency | min | p50 | p99 | max | vs. `LAG_AVX2_FUS` | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **LAG_AVX2_FUS** | **19.9102 ms** | 19.8899 ms | 19.9026 ms | 19.9566 ms | 20.0063 ms | **1.00× (fastest)** | 1× load/store, state in YMM (`mismatches=0`, `lane[0]=48`) |
| **ReLU_V2** | 33.5995 ms | 33.2472 ms | 33.3887 ms | 34.5325 ms | 35.1038 ms | 1.69× slower | Scalar `int32 max(0,x)`, 512 separate stores |
| **ReLU_STD** | 39.9302 ms | 39.5565 ms | 39.7114 ms | 41.1811 ms | 41.2659 ms | 2.01× slower | Original FP32 `max(0,x)`, 512 separate stores |
| **LAG_AVX2_UNF** | 52.1793 ms | 51.4927 ms | 51.6898 ms | 54.6765 ms | 55.8540 ms | 2.62× slower | 512× load/store `g_prev` (memory-bound) |

### Multi-Run Core 1 Stability (`taskset -c 1 ./play_fused_avx2_lag`)

| Run | `LAG_AVX2_UNF` (`avg` / `p99`) | `LAG_AVX2_FUS` (`avg` / `p99`) | `ReLU_V2` (`avg` / `p99`) | `LAG_AVX2_FUS` vs `ReLU_V2` | `LAG_AVX2_FUS` vs `UNF` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1** | 36.1999 / 50.4409 ms | **19.9533 / 19.9687 ms** | 32.9742 / 36.4190 ms | **1.65× faster** | **1.81× faster** |
| **2** | 36.9366 / 38.2817 ms | **19.9515 / 19.9646 ms** | 30.6237 / 30.7566 ms | **1.53× faster** | **1.85× faster** |
| **3** | 42.4550 / 44.2575 ms | **19.9529 / 19.9718 ms** | 29.5993 / 30.4355 ms | **1.48× faster** | **2.13× faster** |

### Cross-Backend Reference Points

| Backend / Kernel | Measured Time | Notes |
| :--- | :---: | :--- |
| **VK_NVK_ReLU_V2** | 11.54 ms | Vulkan NVK `VkQueryPool` timestamp (GTX 950) |
| **VK_NVK_LAG** | 12.53 ms | Vulkan NVK `VkQueryPool` timestamp (`0.92×` vs `ReLU_V2`, `mismatches=0`) |
| **LAG_AVX2_FUS** | 19.91 ms | Register-resident AVX2 loop fusion (Core 1) |
| **LAG_AVX2** | 46.81 ms | Prior AVX2 baseline |
| **LAG_C** | 109.62 ms | Scalar C baseline |
| **GELU (`erff()`)** | 2078.97 ms | Scalar `erff()` reference baseline |

### Raw CLI Captures

# Run 1
Fused AVX2 LAG Benchmark (LANES=262144, STEPS=512, ITERS=25)
Kernel         |      avg       |    min   |    p50   |    p99   |    max   | Notes
---------------+----------------+----------+----------+----------+----------+------------------------------
LAG_AVX2_UNF   | avg= 36.1999 ms | min= 34.3482 | p50= 34.5810 | p99= 50.4409 | max= 51.5453 | 512x load/store g_prev
LAG_AVX2_FUS   | avg= 19.9533 ms | min= 19.9385 | p50= 19.9513 | p99= 19.9687 | max= 19.9866 | 1x load/store, state in YMM
ReLU_V2        | avg= 32.9742 ms | min= 30.6524 | p50= 32.9482 | p99= 36.4190 | max= 36.7773 | scalar int32 max(0,x)
Parity check (unfused vs fused): mismatches=0  lane[0]=48

# Run 2
Fused AVX2 LAG Benchmark (LANES=262144, STEPS=512, ITERS=25)
Kernel         |      avg       |    min   |    p50   |    p99   |    max   | Notes
---------------+----------------+----------+----------+----------+----------+------------------------------
LAG_AVX2_UNF   | avg= 36.9366 ms | min= 36.4389 | p50= 36.6905 | p99= 38.2817 | max= 39.0366 | 512x load/store g_prev
LAG_AVX2_FUS   | avg= 19.9515 ms | min= 19.9347 | p50= 19.9509 | p99= 19.9646 | max= 19.9731 | 1x load/store, state in YMM
ReLU_V2        | avg= 30.6237 ms | min= 30.4637 | p50= 30.5994 | p99= 30.7566 | max= 31.3356 | scalar int32 max(0,x)
Parity check (unfused vs fused): mismatches=0  lane[0]=48

# Run 3
Fused AVX2 LAG Benchmark (LANES=262144, STEPS=512, ITERS=25)
Kernel         |      avg       |    min   |    p50   |    p99   |    max   | Notes
---------------+----------------+----------+----------+----------+----------+------------------------------
LAG_AVX2_UNF   | avg= 42.4550 ms | min= 42.1106 | p50= 42.2384 | p99= 44.2575 | max= 44.5091 | 512x load/store g_prev
LAG_AVX2_FUS   | avg= 19.9529 ms | min= 19.9364 | p50= 19.9481 | p99= 19.9718 | max= 19.9785 | 1x load/store, state in YMM
ReLU_V2        | avg= 29.5993 ms | min= 29.2954 | p50= 29.5323 | p99= 30.4355 | max= 30.5259 | scalar int32 max(0,x)
Parity check (unfused vs fused): mismatches=0  lane[0]=48

# Baseline with ReLU_STD
Fused AVX2 LAG Benchmark (LANES=262144, STEPS=512, ITERS=25)
Kernel         |      avg       |    min   |    p50   |    p99   |    max   | Notes
---------------+----------------+----------+----------+----------+----------+------------------------------
LAG_AVX2_UNF   | avg= 52.1793 ms | min= 51.4927 | p50= 51.6898 | p99= 54.6765 | max= 55.8540 | 512x load/store g_prev
LAG_AVX2_FUS   | avg= 19.9102 ms | min= 19.8899 | p50= 19.9026 | p99= 19.9566 | max= 20.0063 | 1x load/store, state in YMM
ReLU_STD       | avg= 39.9302 ms | min= 39.5565 | p50= 39.7114 | p99= 41.1811 | max= 41.2659 | original FP32 max(0,x)
ReLU_V2        | avg= 33.5995 ms | min= 33.2472 | p50= 33.3887 | p99= 34.5325 | max= 35.1038 | scalar int32 max(0,x)
Parity check (unfused vs fused): mismatches=0  lane[0]=48
Theory: LAG_AVX2_UNF vs. LAG_AVX2_FUS
LAG_AVX2_UNF round-trips the 262,144-lane state between memory and YMM registers on all 512 steps (52.18 ms avg, ~1.07 GiB traffic), whereas LAG_AVX2_FUS keeps the state register-resident across the entire 512-step recurrence with a single load and store per 8-lane chunk (19.91 ms avg, 2.62× faster, ~2.09 MiB traffic, zero parity mismatches).

Working Principle & Engineering Philosophy (Natska-Rule++)
Hardware honesty & empirical proof: Benchmark with pinned cores (taskset -c 1, isolcpus), percentiles (min, p50, p99, max), hardware timestamps, and bit-exact parity checks—and explicitly disclose loop-fusion asymmetries (e.g., LAG_AVX2_FUS fuses 512 temporal steps in registers while ReLU_STD/ReLU_V2 perform 512 separate output stores).

Zero dynamic allocation: Static, aligned buffers (__attribute__((aligned(64)))) with no heap churn in hot paths.

Cache-line & MESI discipline: Separate control structures with 124-byte isolation padding where shared state exists, keeping hot recurrences resident in registers whenever causality allows.

Branchless / shift-friendly math: Power-of-two bitwise masking (& MASK) instead of modulo, and deterministic integer shifts (>> 1) where appropriate.

### Side-by-Side Verdict (GPU vs. CPU Battleground)

| Kernel / Metric | Battleground | Measured Value | vs. `LAG_AVX2_FUS` (`19.91 ms`) | What It Actually Measures |
| :--- | :---: | :---: | :---: | :--- |
| **VK_NVK_ReLU_V2** (GPU ts) | **GPU** (GTX 950 / NVK) | **11.52–11.52 ms/iter** | **1.73× faster** | Device-side `VkQueryPool` GPU time (`ITERS=5`) |
| **VK_NVK_LAG** (GPU ts) | **GPU** (GTX 950 / NVK) | **12.52–12.55 ms/iter** | **1.59× faster** | Device-side `VkQueryPool` GPU time (`ITERS=5`) |
| **LAG_AVX2_FUS** (Core 1) | **CPU** (i3-4160 / YMM) | **19.91 ms** (p99: 19.96 ms) | **1.00× baseline** | Register-resident AVX2 loop (`ITERS=25`, `mismatches=0`) |
| **Full binary wall-clock** (`time -v`) | **CPU + GPU** (end-to-end process) | **180 ms** (`0:00.18`) | **~9× slower** (one-shot process) | Init + Vulkan/Mesa setup + both suites + teardown |

### Vulkan NVK GPU Timestamp Advantage

![Vulkan NVK kernels beating CPU AVX2 fused LAG on GTX 950](jpeg/Vulkan_NVK_kernels_beat.png)

### Side-by-Side Verdict (GPU vs. CPU Battleground)

| Kernel / Metric | Battleground | Measured Value | vs. `LAG_AVX2_FUS` (`19.91 ms`) | What It Actually Measures |
| :--- | :---: | :---: | :---: | :--- |
| **VK_NVK_ReLU_V2** (GPU ts) | **GPU** (GTX 950 / NVK) | **11.52–11.52 ms/iter** | **1.73× faster** | Device-side `VkQueryPool` GPU time (`ITERS=5`) |
| **VK_NVK_LAG** (GPU ts) | **GPU** (GTX 950 / NVK) | **12.52–12.55 ms/iter** | **1.59× faster** | Device-side `VkQueryPool` GPU time (`ITERS=5`) |
| **LAG_AVX2_FUS** (Core 1) | **CPU** (i3-4160 / YMM) | **19.91 ms** (p99: 19.96 ms) | **1.00× baseline** | Register-resident AVX2 loop (`ITERS=25`, `mismatches=0`) |
| **Full binary wall-clock** (`time -v`) | **CPU + GPU** (end-to-end process) | **180 ms** (`0:00.18`) | **~9× slower** (one-shot process) | Init + Vulkan/Mesa setup + both suites + teardown |
