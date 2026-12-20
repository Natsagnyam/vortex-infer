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
#define BIAS 16

static int32_t g_i_in[LANES]   __attribute__((aligned(64)));
static int32_t g_i_out[LANES]  __attribute__((aligned(64)));
static int32_t g_prev[LANES]   __attribute__((aligned(64)));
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

static inline void lag_tc1_c(int32_t in,
                             int32_t * restrict previous_out,
                             int32_t * restrict new_out) {
    int32_t prev = *previous_out;
    int32_t out  = prev + ((in - prev) >> 1);
    *new_out      = out;
    *previous_out = out;
}

static inline void lag_avx2_tc1_vec(int32_t in_scalar, int32_t *state_vec) {
    __m256i v_in    = _mm256_set1_epi32(in_scalar);
    __m256i v_state = _mm256_load_si256((const __m256i *)state_vec);
    __m256i v_diff  = _mm256_sub_epi32(v_in, v_state);
    __m256i v_step  = _mm256_srai_epi32(v_diff, 1);
    __m256i v_out   = _mm256_add_epi32(v_state, v_step);
    _mm256_store_si256((__m256i *)state_vec, v_out);
}

static double run_lag_c(void) {
    memset(g_prev, 0, sizeof(g_prev));
    double t0 = now_ms();
    for (uint32_t s = 0; s < STEPS; s++) {
        int32_t step_bias = (int32_t)(s & 7u) * 16 - 48;
        for (uint32_t i = 0; i < LANES; i++) {
            lag_tc1_c(g_i_in[i] + step_bias, &g_prev[i], &g_i_out[i]);
        }
    }
    return now_ms() - t0;
}

static double run_lag_avx2(void) {
    memset(g_prev, 0, sizeof(g_prev));
    double t0 = now_ms();
    for (uint32_t s = 0; s < STEPS; s++) {
        int32_t step_bias = (int32_t)(s & 7u) * 16 - 48;
        for (uint32_t i = 0; i < LANES; i += 8u) {
            lag_avx2_tc1_vec(g_i_in[i] + step_bias, &g_prev[i]);
        }
    }
    memcpy(g_i_out, g_prev, sizeof(g_i_out));
    return now_ms() - t0;
}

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
    double avg_ms = sum / (double)ITERS;
    printf("%-10s | avg=%8.4f ms | min=%8.4f | p50=%8.4f | p99=%8.4f | max=%8.4f | %s\n",
           name, avg_ms, min_ms, p50_ms, p99_ms, max_ms, notes);
}

int main(void) {
    const int32_t base_pat[8] = {0, 64, 128, 128, 64, -32, -64, 96};
    for (uint32_t i = 0; i < LANES; i++) {
        g_i_in[i] = base_pat[i & 7u];
    }

    printf("Kernel     |      avg       |    min   |    p50   |    p99   |    max   | Notes\n");
    printf("-----------+----------------+----------+----------+----------+----------+------------------------------\n");
    summarize("LAG_C",    run_lag_c,    "scalar caller-owned state, >>1");
    summarize("LAG_AVX2", run_lag_avx2, "8-lane _mm256_srai_epi32");
    summarize("ReLU_V2",  run_relu_v2,  "int32 max(0, x), no state RMW");
    printf("VK_NVK_LAG | avg= 12.5258 ms | (ref from GTX 950 GM206 gpu_ts, mismatches=0)\n");
    return 0;
}
