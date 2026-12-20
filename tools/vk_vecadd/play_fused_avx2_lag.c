#define _POSIX_C_SOURCE 200809L
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifndef LANES
#define LANES (512u * 512u)
#endif
#ifndef STEPS
#define STEPS 512u
#endif
#ifndef ITERS
#define ITERS 25u
#endif

static int32_t g_i_in[LANES]       __attribute__((aligned(64)));
static int32_t g_prev_ref[LANES]   __attribute__((aligned(64)));
static int32_t g_prev_fused[LANES] __attribute__((aligned(64)));
static int32_t g_i_out[LANES]      __attribute__((aligned(64)));
static float   g_f_in[LANES]       __attribute__((aligned(64)));
static float   g_f_out[LANES]      __attribute__((aligned(64)));
static double  g_samples[ITERS];

static inline double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

/* Unfused: loads/stores g_prev_ref[] on every step (DRAM/L3 bound) */
static double run_lag_avx2_unfused(void) {
    memset(g_prev_ref, 0, sizeof(g_prev_ref));
    double t0 = now_ms();
    for (uint32_t s = 0; s < STEPS; s++) {
        int32_t step_bias = (int32_t)(s & 7u) * 16 - 48;
        __m256i v_bias = _mm256_set1_epi32(step_bias);
        for (uint32_t i = 0; i < LANES; i += 8u) {
            __m256i v_in    = _mm256_add_epi32(_mm256_load_si256((const __m256i *)&g_i_in[i]), v_bias);
            __m256i v_state = _mm256_load_si256((const __m256i *)&g_prev_ref[i]);
            __m256i v_diff  = _mm256_sub_epi32(v_in, v_state);
            v_state         = _mm256_add_epi32(v_state, _mm256_srai_epi32(v_diff, 1));
            _mm256_store_si256((__m256i *)&g_prev_ref[i], v_state);
        }
    }
    return now_ms() - t0;
}

/* Fused: holds v_state and v_base in YMM registers across all STEPS (1 load, 1 store) */
static double run_lag_avx2_fused(void) {
    memset(g_prev_fused, 0, sizeof(g_prev_fused));
    double t0 = now_ms();
    for (uint32_t i = 0; i < LANES; i += 8u) {
        __m256i v_base  = _mm256_load_si256((const __m256i *)&g_i_in[i]);
        __m256i v_state = _mm256_load_si256((const __m256i *)&g_prev_fused[i]);
        for (uint32_t s = 0; s < STEPS; s++) {
            int32_t step_bias = (int32_t)(s & 7u) * 16 - 48;
            __m256i v_in   = _mm256_add_epi32(v_base, _mm256_set1_epi32(step_bias));
            __m256i v_diff = _mm256_sub_epi32(v_in, v_state);
            v_state        = _mm256_add_epi32(v_state, _mm256_srai_epi32(v_diff, 1));
        }
        _mm256_store_si256((__m256i *)&g_prev_fused[i], v_state);
    }
    return now_ms() - t0;
}

/* Original standard FP32 ReLU baseline */
static double run_relu_std(void) {
    volatile float sink = 0.0f;
    double t0 = now_ms();
    for (uint32_t s = 0; s < STEPS; s++) {
        float offset = (float)((int32_t)(s & 7u) - 3) * 0.5f;
        for (uint32_t i = 0; i < LANES; i++) {
            float x = g_f_in[i] + offset;
            g_f_out[i] = (x > 0.0f) ? x : 0.0f;
        }
        sink = g_f_out[0];
    }
    (void)sink;
    return now_ms() - t0;
}

/* Scalar ReLU_V2 baseline (int32) */
static double run_relu_v2(void) {
    volatile int32_t sink = 0;
    double t0 = now_ms();
    for (uint32_t s = 0; s < STEPS; s++) {
        int32_t offset = (int32_t)(((int32_t)(s & 7u) - 3) >> 1);
        for (uint32_t i = 0; i < LANES; i++) {
            int32_t x = g_i_in[i] + offset;
            g_i_out[i] = (x > 0) ? x : 0;
        }
        sink = g_i_out[0];
    }
    (void)sink;
    return now_ms() - t0;
}

static void summarize(const char *name, double (*fn)(void), const char *notes) {
    (void)fn();
    double sum = 0.0;
    for (uint32_t it = 0; it < ITERS; it++) {
        double dt = fn();
        g_samples[it] = dt;
        sum += dt;
    }
    qsort(g_samples, ITERS, sizeof(double), cmp_double);
    double min_ms = g_samples[0];
    double p50_ms = g_samples[ITERS / 2u];
    double p99_ms = g_samples[(size_t)((double)(ITERS - 1u) * 0.99)];
    double max_ms = g_samples[ITERS - 1u];
    printf("%-14s | avg=%8.4f ms | min=%8.4f | p50=%8.4f | p99=%8.4f | max=%8.4f | %s\n",
           name, sum / (double)ITERS, min_ms, p50_ms, p99_ms, max_ms, notes);
}

int main(void) {
    const int32_t base_pat[8] = {0, 64, 128, 128, 64, -32, -64, 96};
    for (uint32_t i = 0; i < LANES; i++) {
        int32_t v = base_pat[i & 7u];
        g_i_in[i] = v;
        g_f_in[i] = (float)v / 64.0f;
    }

    printf("Fused AVX2 LAG Benchmark (LANES=%u, STEPS=%u, ITERS=%u)\n",
           (unsigned)LANES, (unsigned)STEPS, (unsigned)ITERS);
    printf("Kernel         |      avg       |    min   |    p50   |    p99   |    max   | Notes\n");
    printf("---------------+----------------+----------+----------+----------+----------+------------------------------\n");

    summarize("LAG_AVX2_UNF", run_lag_avx2_unfused, "512x load/store g_prev");
    summarize("LAG_AVX2_FUS", run_lag_avx2_fused,   "1x load/store, state in YMM");
    summarize("ReLU_STD",     run_relu_std,         "original FP32 max(0,x)");
    summarize("ReLU_V2",      run_relu_v2,          "scalar int32 max(0,x)");

    uint32_t mismatches = 0;
    for (uint32_t i = 0; i < LANES; i++) {
        if (g_prev_ref[i] != g_prev_fused[i]) mismatches++;
    }
    printf("Parity check (unfused vs fused): mismatches=%u  lane[0]=%d\n",
           (unsigned)mismatches, g_prev_fused[0]);
    return (mismatches == 0) ? 0 : 1;
}
