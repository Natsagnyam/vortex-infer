#include <assert.h>
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define BIAS       16
#define LANES      262144u
#define TILE_LANES 64u
#define STEPS      8u
#define ITERS      200u

static int32_t g_in[LANES * STEPS]        __attribute__((aligned(64)));
static int32_t g_state_naive[LANES]       __attribute__((aligned(64)));
static int32_t g_state_tiled[LANES]       __attribute__((aligned(64)));
static int32_t g_state_avx2[LANES]        __attribute__((aligned(64)));
static int32_t g_out_naive[LANES * STEPS] __attribute__((aligned(64)));
static int32_t g_out_tiled[LANES * STEPS] __attribute__((aligned(64)));
static int32_t g_out_avx2[LANES * STEPS]  __attribute__((aligned(64)));

static inline double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static inline void lag_avx2_tc1_vec(const int32_t *in_vec,
                                    int32_t *state_vec,
                                    int32_t *out_vec) {
    __m256i v_in    = _mm256_loadu_si256((const __m256i *)in_vec);
    __m256i v_state = _mm256_load_si256((const __m256i *)state_vec);
    __m256i v_diff  = _mm256_sub_epi32(v_in, v_state);
    __m256i v_step  = _mm256_srai_epi32(v_diff, 1);
    __m256i v_out   = _mm256_add_epi32(v_state, v_step);
    _mm256_store_si256((__m256i *)state_vec, v_out);
    _mm256_storeu_si256((__m256i *)out_vec, v_out);
}

static void run_naive(void) {
    memset(g_state_naive, 0, sizeof(g_state_naive));
    for (uint32_t s = 0; s < STEPS; s++) {
        const int32_t *in_s  = &g_in[s * LANES];
        int32_t *out_s       = &g_out_naive[s * LANES];
        for (uint32_t i = 0; i < LANES; i++) {
            int32_t diff = in_s[i] - g_state_naive[i];
            int32_t y    = g_state_naive[i] + (diff >> 1);
            g_state_naive[i] = y;
            out_s[i] = y;
        }
    }
}

static void run_tiled(void) {
    memset(g_state_tiled, 0, sizeof(g_state_tiled));
    for (uint32_t s = 0; s < STEPS; s++) {
        const int32_t *in_s = &g_in[s * LANES];
        int32_t *out_s      = &g_out_tiled[s * LANES];
        for (uint32_t base = 0; base < LANES; base += TILE_LANES) {
            uint32_t end = base + TILE_LANES;
            if (end > LANES) end = LANES;
            for (uint32_t i = base; i < end; i++) {
                int32_t diff = in_s[i] - g_state_tiled[i];
                int32_t y    = g_state_tiled[i] + (diff >> 1);
                g_state_tiled[i] = y;
                out_s[i] = y;
            }
        }
    }
}

static void run_avx2(void) {
    memset(g_state_avx2, 0, sizeof(g_state_avx2));
    for (uint32_t s = 0; s < STEPS; s++) {
        const int32_t *in_s = &g_in[s * LANES];
        int32_t *out_s      = &g_out_avx2[s * LANES];
        for (uint32_t i = 0; i < LANES; i += 8u) {
            lag_avx2_tc1_vec(&in_s[i], &g_state_avx2[i], &out_s[i]);
        }
    }
}

static uint32_t count_mismatches(const int32_t *a, const int32_t *b) {
    uint32_t err = 0;
    for (uint32_t i = 0; i < LANES * STEPS; i++) {
        if (a[i] != b[i]) err++;
    }
    return err;
}

int main(void) {
    const int32_t pattern[STEPS] = {0, 64, 128, 128, 64, -32, -64, 96};
    assert(pattern[0] == 0);

    for (uint32_t s = 0; s < STEPS; s++) {
        for (uint32_t i = 0; i < LANES; i++) {
            g_in[s * LANES + i] = pattern[s];
        }
    }

    run_naive();
    run_tiled();
    run_avx2();

    printf("Parity vs Naive: tiled_err=%u  avx2_err=%u\n",
           count_mismatches(g_out_naive, g_out_tiled),
           count_mismatches(g_out_naive, g_out_avx2));

    double t0 = now_ms();
    for (uint32_t it = 0; it < ITERS; it++) run_naive();
    double t1 = now_ms();
    for (uint32_t it = 0; it < ITERS; it++) run_tiled();
    double t2 = now_ms();
    for (uint32_t it = 0; it < ITERS; it++) run_avx2();
    double t3 = now_ms();

    printf("Naive avg: %.4f ms/iter\n", (t1 - t0) / ITERS);
    printf("Tiled avg: %.4f ms/iter\n", (t2 - t1) / ITERS);
    printf("AVX2  avg: %.4f ms/iter\n", (t3 - t2) / ITERS);

    printf("=== TimeConst = 1 (BIAS = %d) lane 0 check ===\n", BIAS);
    for (uint32_t s = 0; s < STEPS; s++) {
        int32_t y = g_out_avx2[s * LANES];
        printf("  step %u: in=%5d  lag_out=%5d  out+BIAS=%5d\n",
               s, pattern[s], y, y + BIAS);
    }
    return 0;
}
