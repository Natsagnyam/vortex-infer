#include <assert.h>
#include <stdint.h>
#include <stdio.h>

#define BIAS 16

static inline void lag_v1_shift(int32_t in, uint32_t TimeConst,
                                int32_t *state, int32_t *out) {
    int32_t diff = in - *state;
    diff = (diff >> TimeConst);
    *out = *state + diff;
    *state = *out;
}

int main(void) {
    const int32_t inputs[] = {0, 64, 128, 128, 64, -32, -64, 96};
    const size_t n = sizeof(inputs) / sizeof(inputs[0]);
    const uint32_t time_consts[] = {1u, 2u, 3u};

    assert(inputs[0] == 0);

    for (size_t t = 0; t < sizeof(time_consts) / sizeof(time_consts[0]); t++) {
        uint32_t tc = time_consts[t];
        int32_t state = 0;
        int32_t out = 0;

        printf("=== TimeConst = %u (BIAS = %d) ===\n", tc, BIAS);
        for (size_t i = 0; i < n; i++) {
            int32_t in = inputs[i];
            lag_v1_shift(in, tc, &state, &out);
            printf("  step %zu: in=%5d  lag_out=%5d  out+BIAS=%5d\n",
                   i, in, out, out + BIAS);
        }
    }

    return 0;
}
