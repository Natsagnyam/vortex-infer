#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <time.h>

#ifndef LANES
#define LANES (512u * 512u)
#endif
#ifndef STEPS
#define STEPS 512u
#endif

static int32_t g_i_in[LANES]  __attribute__((aligned(64)));
static int32_t g_i_out[LANES] __attribute__((aligned(64)));
static int32_t g_offsets[STEPS];

static inline double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static double run_relu_v2(void) {
    volatile int32_t sink = 0;
    double t0 = now_ms();
    for (uint32_t s = 0; s < STEPS; s++) {
        // int32_t offset = (int32_t)((int32_t)(s & 7u) - 3) >> 1;  // default
        int32_t offset = (int32_t)(((int32_t)(s & 7u) >> 1) + 30);
        g_offsets[s] = offset;
        for (uint32_t i = 0; i < LANES; i++) {
            int32_t x = g_i_in[i] + offset;
            g_i_out[i] = (x > 0) ? x : 0;
        }
        sink = g_i_out[0];
    }
    (void)sink;
    return now_ms() - t0;
}

static void print_i32_slice(const char *label, const int32_t *arr, uint32_t n) {
    printf("%s[%u]:", label, (unsigned)n);
    for (uint32_t i = 0; i < n; i++) {
        printf(" %d", arr[i]);
    }
    printf("\n");
}

int main(void) {
    const int32_t base_pat[8] = {0, 64, 128, 128, 64, -32, -64, 96};
    for (uint32_t i = 0; i < LANES; i++) {
        g_i_in[i] = base_pat[i & 7u];
    }

    double dt_ms = run_relu_v2();
    printf("run_relu_v2 elapsed: %.4f ms (LANES=%u, STEPS=%u)\n",
           dt_ms, (unsigned)LANES, (unsigned)STEPS);

    /* Offset cycle repeats every 8 steps: 0, 0, 1, 1, 2, 2, 3, 3 */
    print_i32_slice("offset (first 16)", g_offsets, 16u);
    print_i32_slice("g_i_in (first 16)", g_i_in, 16u);
    print_i32_slice("g_i_out after final step (first 16)", g_i_out, 16u);

    /* Also dump all 512 offsets if requested via CLI arg */
    printf("offset[0..511]:");
    for (uint32_t s = 0; s < STEPS; s++) {
        if ((s & 31u) == 0u) printf("\n  [%3u]:", (unsigned)s);
        printf(" %d", g_offsets[s]);
    }
    printf("\n");

    return 0;
}
