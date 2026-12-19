# Vulkan Compute & Tiled GEMM Benchmarks (`tools/vk_vecadd`)

Standalone C/Vulkan benchmarks in `vortex-infer` for validating open-source **NVK** GPU compute on **NVIDIA GeForce GTX 950 (GM206, Maxwell `sm_52`)** atop the `nouveau` kernel driver, without swapping out the proprietary driver or disturbing isolated CPU scheduling (`isolcpus`) on `ASROCK-H81M`.

## Workspace Layout

- `vk_vecadd.c` / `vecadd.comp` / `vecadd.spv` — Vector addition sanity benchmark (`N = 1024`) with GPU timestamp queries.
- `vk_gemm.c` / `gemm_tiled.comp` / `gemm_tiled.spv` — Tiled FP32 General Matrix Multiplication (`16×16` workgroup tiles, push constants `{M, N, K}`, `--no-verify` flag, and `VK_QUERY_TYPE_TIMESTAMP` profiling).

## Prerequisites

- `vulkan-tools` (`vulkaninfo`), `glslang-tools` (`glslangValidator`), `spirv-tools` (`spirv-val`)
- `gcc`, `libvulkan-dev`, `libm`

## Build & Test Instructions

### 1. Compile Shaders and Verify SPIR-V

```bash
cd ~/vortex-infer/tools/vk_vecadd
glslangValidator -V vecadd.comp -o vecadd.spv
spirv-val vecadd.spv
glslangValidator -V gemm_tiled.comp -o gemm_tiled.spv
spirv-val gemm_tiled.spv
2. Build Host BinariesBashgcc -O2 -Wall -Wextra vk_vecadd.c -o vk_vecadd -lvulkan -lm
gcc -O2 -Wall -Wextra vk_gemm.c -o vk_gemm -lvulkan -lm
3. Run Benchmarks & VerificationBash# Vector add sanity check
./vk_vecadd
```
## Exact CPU-verified GEMM sweeps (fast enough for unvectorized reference check)
./vk_gemm 128 128 128
./vk_gemm 256 256 256

# 512^3 sweep using ../../weights_f32.bin (skip slow CPU reference loop)
./vk_gemm 512 512 512 --no-verify
Verified Baselines (ASROCK-H81M)WorkloadBackendavg_submit_waitavg_gpu_tsThroughputVerificationvecadd (N=1024)NVK GM206—17.108 µs—max_diff=0.000e+00128×128×128 FP32NVK GM2060.235 ms0.228 ms18.41 GFLOP/smax_diff=0.000e+00256×256×256 FP32NVK GM2061.587 ms1.526 ms21.98 GFLOP/smax_diff=0.000e+00512×512×512 FP32NVK GM20611.895 ms11.828 ms22.70 GFLOP/smax_diff=skipped (weights_f32.bin)512×512×512 FP32Core 1 AVX2+FMA10.368 ms—≈ 25.9 GFLOP/sCPU reference baselineTheory of Computer Math Methods4.1 Matrix Multiplication (GEMM) ComplexityGeneral Matrix Multiplication computes C = A · B where A is M × K, B is K × N, and C is M × N:Code snippetC_{i,j} = \sum_{k=0}^{K-1} A_{i,k}\, B_{k,j}
Each output element requires K multiplications and K additions (2K FLOPs), giving:Code snippet\mathrm{FLOPs} = 2 \cdot M \cdot N \cdot K
For M = N = K = 512, this equals 2 × 512³ = 268,435,456 FLOPs (≈ 268.44 MFLOPs). Measured throughput is:Code snippet\mathrm{GFLOP/s} = \frac{2 \cdot M \cdot N \cdot K}{t_{\mathrm{gpu}} \cdot 10^9}

4.2 Arithmetic Intensity & Tiled Shared-Memory BlockingA naive kernel reading A[i,k] and B[k,j] from global memory per multiply-add has arithmetic intensity (AI) for FP32 (4 bytes/float):Code snippet\mathrm{AI}_{\mathrm{naive}} = \frac{2\,\mathrm{FLOPs}}{2 \times 4\,\mathrm{bytes}} = 0.25\ \mathrm{FLOP/byte}

gemm_tiled.comp partitions A and B into T × T (T = 16) shared-memory tiles so T² = 256 threads amortize global loads across a barrier:Code snippet\mathrm{AI}_{\mathrm{tiled}} = \frac{2\,T^3}{2\,T^2 \cdot 4\,\mathrm{bytes}} = \frac{T}{4}\ \mathrm{FLOP/byte}

At T = 16, theoretical arithmetic intensity rises to 4.0 FLOP/byte (16× tile reuse), though unpadded 16×16 shared tiles without register micro-blocking (2×2 / 4×4) still trail the isolated Core 1 AVX2+FMA baseline at 512³.4.3 Numerical Stability & Verification ErrorBecause IEEE 754 FP32 addition is non-associative (24-bit mantissa, machine epsilon ε ≈ 1.19 × 10⁻⁷), correctness is checked via the infinity norm:Code snippetE_{\max} = \max_{i,j} \left| C_{\mathrm{gpu}}(i,j) - C_{\mathrm{ref}}(i,j) \right|

Exact 0.000e+00 on 128³ and 256³ confirms consistent accumulation across the tested dimensions before using --no-verify on 512³.4.4 Hardware Timing & AmortizationHost-side wall timing (avg_submit_wait) includes queue submission and synchronization, while avg_gpu_ts isolates device execution via VK_QUERY_TYPE_TIMESTAMP:Code snippet\Delta t_{\mathrm{gpu}} = (t_{\mathrm{end}} - t_{\mathrm{start}}) \cdot \mathrm{timestampPeriod}

At 512³, 11.895 ms vs 11.828 ms shows dispatch overhead (≈ 67 µs) is negligible relative to kernel runtime.

### Useful info. L1 L2 L3 chaches of my PC

![myPC_L1_L2_L3_caches](/jpeg/myPC_L1_L2_L3_caches.jpg)

## 6. Useful info. CPU Tiled_or_AVX2

![Tiled_or_AVX2](/jpeg/Tiled_or_AVX2.jpg)

## 6. Useful info. Test 512 512 512

![test_512](/jpeg/test_512.png.jpg)

