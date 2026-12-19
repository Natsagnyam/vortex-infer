#include <assert.h>
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define BIAS 16
#define LANES 8u
#define STEPS 8u

static int32_t g_state[LANES] __attribute__((aligned(32)));

static inline void lag_avx2_tc1(const int32_t *in_vec,
                                  int32_t *state_vec,
                                  int32_t *out_vec) {
    __m256i v_in    = _mm256_loadu_si256((const __m256i *)in_vec);
    __m256i v_state = _mm256_load_si256((const __m256i *)state_vec);

    /* diff = in - state; TimeConst = 1 => arithmetic shift right by 1 */
    __m256i v_diff  = _mm256_sub_epi32(v_in, v_state);
    __m256i v_step  = _mm256_srai_epi32(v_diff, 1);
    __m256i v_out   = _mm256_add_epi32(v_state, v_step);

    _mm256_store_si256((__m256i *)state_vec, v_out);
    _mm256_storeu_si256((__m256i *)out_vec, v_out);
}

int main(void) {
    /* Default sweep: TimeConst = 1 (BIAS = 16), anchored with in[0] == 0 */
    const int32_t inputs[STEPS] = {0, 64, 128, 128, 64, -32, -64, 96};
    assert(inputs[0] == 0);

    memset(g_state, 0, sizeof(g_state));

    printf("=== TimeConst = 1 (BIAS = %d) [AVX2 default] ===\n", BIAS);
    for (uint32_t s = 0; s < STEPS; s++) {
        int32_t lane_in[LANES]  __attribute__((aligned(32))) = {0};
        int32_t lane_out[LANES] __attribute__((aligned(32))) = {0};

        /* Broadcast scalar sample across 8 AVX2 lanes for step-by-step parity check */
        for (uint32_t l = 0; l < LANES; l++) {
            lane_in[l] = inputs[s];
        }

        lag_avx2_tc1(lane_in, g_state, lane_out);
        int32_t lag_out = lane_out[0];
        printf("  step %u: in=%5d  lag_out=%5d  out+BIAS=%5d\n",
               s, inputs[s], lag_out, lag_out + BIAS);
    }

    return 0;
}
