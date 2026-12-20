#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define W 512u
#define H 512u
#define N (W * H)
#define BIAS 16

int main(void) {
    int32_t *out = (int32_t *)calloc(N, sizeof(int32_t));
    if (!out) return 1;

    const int32_t pat[8] = {0, 64, 128, 128, 64, -32, -64, 96};
    for (uint32_t i = 0; i < N; i++) {
        int32_t prev = (int32_t)(i & 31u) - 16;
        for (uint32_t s = 0; s < 512u; s++) {
            int32_t cur = prev + ((pat[s & 7u] - prev) >> 1);
            prev = cur;
        }
        out[i] = prev;
    }

    FILE *f = fopen("lag_512_viz.ppm", "wb");
    if (!f) { perror("lag_512_viz.ppm"); free(out); return 1; }
    fprintf(f, "P6\n%u %u\n255\n", W, H);
    for (uint32_t i = 0; i < N; i++) {
        int32_t v = out[i] + BIAS;
        uint8_t r = 20, g = 24, b = 36;
        if (v >= 0) {
            int32_t mag = v * 2;
            r = (uint8_t)(mag > 255 ? 255 : mag);
            g = (uint8_t)(v > 127 ? 127 : v);
            b = 20;
        } else {
            int32_t mag = (-v) * 2;
            b = (uint8_t)(mag > 255 ? 255 : mag);
            g = (uint8_t)((-v) > 127 ? 127 : -v);
            r = 20;
        }
        fputc(r, f); fputc(g, f); fputc(b, f);
    }
    fclose(f);
    free(out);
    printf("Wrote lag_512_viz.ppm (%ux%u)\n", W, H);
    return 0;
}
