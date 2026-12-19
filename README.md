# Vulkan Compute & Tiled GEMM Benchmarks (`tools/vk_vecadd`)

Standalone C/Vulkan benchmarks in `vortex-infer` for validating open-source **NVK** GPU compute on **NVIDIA GeForce GTX 950 (GM206, Maxwell `sm_52`)** atop the `nouveau` kernel driver.

## Workspace Layout

- `tools/vk_vecadd/vk_vecadd.c` / `vecadd.comp` — Vector addition sanity benchmark (`N = 1024`) with GPU timestamp queries.
- `tools/vk_vecadd/vk_gemm.c` / `gemm_tiled.comp` — Tiled FP32 GEMM (`16x16` tiles, push constants `{M, N, K}`, `--no-verify`, `VK_QUERY_TYPE_TIMESTAMP`).

## Build & Test Instructions

### 1. Compile Shaders and Verify SPIR-V

bash
cd ~/vortex-infer/tools/vk_vecadd
glslangValidator -V vecadd.comp -o vecadd.spv
spirv-val vecadd.spv
glslangValidator -V gemm_tiled.comp -o gemm_tiled.spv
spirv-val gemm_tiled.spv


### 2. Build Host Binaries

bash
gcc -O2 -Wall -Wextra vk_vecadd.c -o vk_vecadd -lvulkan -lm
gcc -O2 -Wall -Wextra vk_gemm.c -o vk_gemm -lvulkan -lm


### 3. Run Benchmarks & Verification

bash
./vk_vecadd
./vk_gemm 128 128 128
./vk_gemm 256 256 256
./vk_gemm 512 512 512 --no-verify


## Verified Baselines (`ASROCK-H81M`)

| Workload | Backend | `avg_submit_wait` | `avg_gpu_ts` | Throughput | Verification |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `vecadd` (`N=1024`) | NVK GM206 | — | `17.108 us` | — | `max_diff=0.000e+00` |
| `128x128x128` FP32 | NVK GM206 | `0.235 ms` | `0.228 ms` | `18.41 GFLOP/s` | `max_diff=0.000e+00` |
| `256x256x256` FP32 | NVK GM206 | `1.587 ms` | `1.526 ms` | `21.98 GFLOP/s` | `max_diff=0.000e+00` |
| `512x512x512` FP32 | NVK GM206 | `11.895 ms` | `11.828 ms` | `22.70 GFLOP/s` | `max_diff=skipped` |
| `512x512x512` FP32 | Core 1 AVX2+FMA | `10.368 ms` | — | `~25.9 GFLOP/s` | CPU reference baseline |

## Theory of Computer Math Methods

### 4.1 Matrix Multiplication (GEMM) Complexity

$$
C_{i,j} = \sum_{k=0}^{K-1} A_{i,k} B_{k,j}
$$

$$
\text{FLOPs} = 2 M N K
$$

$$
\text{GFLOP/s} = \frac{2 M N K}{t_{\text{gpu}} \cdot 10^9}
$$

### 4.2 Arithmetic Intensity & Tiled Blocking

$$
AI_{\text{naive}} = \frac{2}{2 \cdot 4} = 0.25 \text{ FLOP/byte}
$$

$$
AI_{\text{tiled}} = \frac{2 T^3}{2 T^2 \cdot 4} = \frac{T}{4} \text{ FLOP/byte}
$$

### 4.3 Numerical Stability & Verification Error

$$
E_{\max} = \max_{i,j} | C_{\text{gpu}}(i,j) - C_{\text{ref}}(i,j) |
$$

### 4.4 Hardware Timing & Amortization

$$
\Delta t_{\text{gpu}} = (t_{\text{end}} - t_{\text{start}}) \cdot \text{timestampPeriod}
$$


### Useful info. L1 L2 L3 chaches of my PC

![myPC_L1_L2_L3_caches](/jpeg/myPC_L1_L2_L3_caches.jpg)

## 6. Useful info. CPU Tiled_or_AVX2

![Tiled_or_AVX2](/jpeg/Tiled_or_AVX2.jpg)

## 6. Useful info. Test 512 512 512

![test_512](/jpeg/test_512.png)

