#include <assert.h>
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#define BIAS       16
#define M          512u
#define N          512u
#define STEPS      512u
#define LANES      (M * N)   /* 262144 */
#define TILE_LANES 64u
#define ITERS      5u

static int32_t g_pattern[STEPS]     __attribute__((aligned(64)));
static int32_t g_state_naive[LANES] __attribute__((aligned(64)));
static int32_t g_state_tiled[LANES] __attribute__((aligned(64)));
static int32_t g_state_avx2[LANES]  __attribute__((aligned(64)));

static inline double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static inline void lag_avx2_tc1_vec(int32_t in_scalar,
                                    int32_t *state_vec) {
    __m256i v_in    = _mm256_set1_epi32(in_scalar);
    __m256i v_state = _mm256_load_si256((const __m256i *)state_vec);
    __m256i v_diff  = _mm256_sub_epi32(v_in, v_state);
    __m256i v_step  = _mm256_srai_epi32(v_diff, 1);
    __m256i v_out   = _mm256_add_epi32(v_state, v_step);
    _mm256_store_si256((__m256i *)state_vec, v_out);
}

static void run_naive(void) {
    memset(g_state_naive, 0, sizeof(g_state_naive));
    for (uint32_t s = 0; s < STEPS; s++) {
        int32_t x = g_pattern[s];
        for (uint32_t i = 0; i < LANES; i++) {
            int32_t st = g_state_naive[i];
            g_state_naive[i] = st + ((x - st) >> 1);
        }
    }
}

static void run_tiled(void) {
    memset(g_state_tiled, 0, sizeof(g_state_tiled));
    for (uint32_t base = 0; base < LANES; base += TILE_LANES) {
        uint32_t end = base + TILE_LANES;
        if (end > LANES) end = LANES;
        for (uint32_t s = 0; s < STEPS; s++) {
            int32_t x = g_pattern[s];
            for (uint32_t i = base; i < end; i++) {
                int32_t st = g_state_tiled[i];
                g_state_tiled[i] = st + ((x - st) >> 1);
            }
        }
    }
}

static void run_avx2(void) {
    memset(g_state_avx2, 0, sizeof(g_state_avx2));
    for (uint32_t base = 0; base < LANES; base += TILE_LANES) {
        for (uint32_t s = 0; s < STEPS; s++) {
            int32_t x = g_pattern[s];
            for (uint32_t i = base; i < base + TILE_LANES; i += 8u) {
                lag_avx2_tc1_vec(x, &g_state_avx2[i]);
            }
        }
    }
}

static uint32_t count_diff(const int32_t *a, const int32_t *b) {
    uint32_t err = 0;
    for (uint32_t i = 0; i < LANES; i++) {
        if (a[i] != b[i]) err++;
    }
    return err;
}

int main(void) {
    const int32_t base_pat[8] = {0, 64, 128, 128, 64, -32, -64, 96};
    for (uint32_t s = 0; s < STEPS; s++) {
        g_pattern[s] = base_pat[s & 7u];
    }
    assert(g_pattern[0] == 0);

    run_naive();
    run_tiled();
    run_avx2();

    printf("Parity vs Naive: tiled_err=%u  avx2_err=%u\n",
           count_diff(g_state_naive, g_state_tiled),
           count_diff(g_state_naive, g_state_avx2));

    double t0 = now_ms();
    for (uint32_t it = 0; it < ITERS; it++) run_naive();
    double t1 = now_ms();
    for (uint32_t it = 0; it < ITERS; it++) run_tiled();
    double t2 = now_ms();
    for (uint32_t it = 0; it < ITERS; it++) run_avx2();
    double t3 = now_ms();

    printf("512x512x512 lag_tc1 (BIAS=%d, ITERS=%u):\n", BIAS, ITERS);
    printf("  Naive avg: %.4f ms/iter\n", (t1 - t0) / ITERS);
    printf("  Tiled avg: %.4f ms/iter\n", (t2 - t1) / ITERS);
    printf("  AVX2  avg: %.4f ms/iter\n", (t3 - t2) / ITERS);
    printf("  lane 0 final lag_out=%d  out+BIAS=%d\n",
           g_state_avx2[0], g_state_avx2[0] + BIAS);
    return 0;
}
