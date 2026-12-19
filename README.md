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

- `C[i,j] = ∑(k=0..K-1) A[i,k] · B[k,j]`
- `FLOPs = 2 · M · N · K` (`2 × 512³ = 268,435,456` FLOPs at `512³`)
- `GFLOP/s = (2 · M · N · K) / (t_gpu · 10⁹)`

### 4.2 Arithmetic Intensity & Tiled Blocking

- `AI_naive = 2 / (2 · 4) = 0.25 FLOP/byte`
- `AI_tiled = (2 · T³) / (2 · T² · 4) = T / 4 FLOP/byte` (`4.0 FLOP/byte` at `T = 16`)

### 4.3 Numerical Stability & Verification Error

- `E_max = max |C_gpu(i,j) - C_ref(i,j)|`
- IEEE 754 FP32 machine epsilon `ε ≈ 1.19 × 10⁻⁷`; exact `0.000e+00` observed on `128³` and `256³`.

### 4.4 Hardware Timing & Amortization

- `Δt_gpu = (t_end - t_start) · timestampPeriod`
- At `512³`, `11.895 ms` wall vs. `11.828 ms` GPU timestamp leaves `~67 us` overhead.


### Useful info. L1 L2 L3 chaches of my PC

![myPC_L1_L2_L3_caches](/jpeg/myPC_L1_L2_L3_caches.jpg)

##  Useful info. CPU Tiled_or_AVX2

![Tiled_or_AVX2](/jpeg/Tiled_or_AVX2.jpg)

##  Useful info. Test 512 512 512

![test_512](/jpeg/test_512.png)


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

## Copyright (c) 2026 Natsagnyam Namkhai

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
EOF