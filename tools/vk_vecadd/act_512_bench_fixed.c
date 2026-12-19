#include <assert.h>
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#define LANES  (512u * 512u)
#define STEPS  512u
#define BIAS   16
#define ITERS  5u

static float   g_in[LANES]    __attribute__((aligned(64)));
static float   g_out[LANES]   __attribute__((aligned(64)));
static int32_t g_pat[STEPS]   __attribute__((aligned(64)));
static int32_t g_st[LANES]    __attribute__((aligned(64)));
static volatile float g_sink;

static inline double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static float run_relu(void) {
    float acc = 0.0f;
    for (uint32_t s = 0; s < STEPS; s++) {
        float scale = 1.0f + 0.01f * (float)(s & 7u);
        for (uint32_t i = 0; i < LANES; i++) {
            float x = g_in[i] * scale;
            float y = x > 0.0f ? x : 0.0f;
            g_out[i] = y;
            acc += y * 1e-6f;
        }
    }
    return acc;
}

static float run_gelu_fast(void) {
    const float k = 0.7978845608f;
    float acc = 0.0f;
    for (uint32_t s = 0; s < STEPS; s++) {
        float scale = 1.0f + 0.01f * (float)(s & 7u);
        for (uint32_t i = 0; i < LANES; i++) {
            float x = g_in[i] * scale;
            float t = tanhf(k * (x + 0.044715f * x * x * x));
            float y = 0.5f * x * (1.0f + t);
            g_out[i] = y;
            acc += y * 1e-6f;
        }
    }
    return acc;
}

static inline void lag_avx2_tc1_vec(int32_t in_scalar, int32_t *state_vec) {
    __m256i v_in    = _mm256_set1_epi32(in_scalar);
    __m256i v_state = _mm256_load_si256((const __m256i *)state_vec);
    __m256i v_diff  = _mm256_sub_epi32(v_in, v_state);
    __m256i v_step  = _mm256_srai_epi32(v_diff, 1);
    __m256i v_out   = _mm256_add_epi32(v_state, v_step);
    _mm256_store_si256((__m256i *)state_vec, v_out);
}

static int32_t run_lag_avx2(void) {
    memset(g_st, 0, sizeof(g_st));
    for (uint32_t base = 0; base < LANES; base += 64u) {
        for (uint32_t s = 0; s < STEPS; s++) {
            int32_t x = g_pat[s];
            for (uint32_t i = base; i < base + 64u; i += 8u) {
                lag_avx2_tc1_vec(x, &g_st[i]);
            }
        }
    }
    return g_st[0];
}

int main(void) {
    const int32_t base_pat[8] = {0, 64, 128, 128, 64, -32, -64, 96};
    for (uint32_t s = 0; s < STEPS; s++) g_pat[s] = base_pat[s & 7u];
    assert(g_pat[0] == 0);
    for (uint32_t i = 0; i < LANES; i++) g_in[i] = (float)((int)(i % 257) - 128) * 0.05f;

    float r_acc = 0.0f, g_acc = 0.0f;
    int32_t l_val = 0;

    double t0 = now_ms();
    for (uint32_t it = 0; it < ITERS; it++) r_acc = run_relu();
    double t1 = now_ms();
    for (uint32_t it = 0; it < ITERS; it++) g_acc = run_gelu_fast();
    double t2 = now_ms();
    for (uint32_t it = 0; it < ITERS; it++) l_val = run_lag_avx2();
    double t3 = now_ms();

    g_sink = r_acc + g_acc + (float)l_val;
    printf("ReLU  avg: %.4f ms/iter (out[0]=%.3f acc=%.3f)\n", (t1 - t0) / ITERS, g_out[0], r_acc);
    printf("GELU  avg: %.4f ms/iter (out[0]=%.3f acc=%.3f)\n", (t2 - t1) / ITERS, g_out[0], g_acc);
    printf("LAG   avg: %.4f ms/iter (lane0+BIAS=%d)\n", (t3 - t2) / ITERS, l_val + BIAS);
    return 0;
}
