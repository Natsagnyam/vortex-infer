# Vulkan Compute & Tiled GEMM Benchmarks (`tools/vk_vecadd`)

Standalone C/Vulkan benchmarks in `vortex-infer` for validating open-source **NVK** GPU compute on **NVIDIA GeForce GTX 950 (GM206, Maxwell `sm_52`)** atop the `nouveau` kernel driver, without swapping out the proprietary driver or disturbing isolated CPU scheduling (`isolcpus`) on `ASROCK-H81M`.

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
![Lag_filter_Test](/jpeg/lag_filter_tested.png)

vk_lag_512_tc1_Test:
![vk_lag_512_tc1_Test](/jpeg/vk_lag_512_tc1.png)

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
![lag_bench_test_OK](/jpeg/lag_bench_test_OK.png)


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
