#include <stdint.h>
#include <stdio.h>

#define W 1920u
#define H 1080u
#define PANEL_W (W / 3u)
#define MAX_RGB 255
#define STEPS 24u

/* Natska-Rule++: zero static state, caller owns previous_out & new_out */
static inline void lag_tc1(int32_t in, int32_t * restrict previous_out, int32_t * restrict new_out) {
    int32_t prev = *previous_out;
    int32_t out  = prev + ((in - prev) >> 1);
    *new_out      = out;
    *previous_out = out;
}

/* Static compile-time RGB frame buffer (zero malloc) */
static uint8_t frame[H][W][3];

int main(void) {
    /* Caller-owned circuit states for 1-stage, 2-stage, and 3-stage series */
    int32_t s1_p1 = 0, s1_o1 = 0;

    int32_t s2_p1 = 0, s2_o1 = 0;
    int32_t s2_p2 = 0, s2_o2 = 0;

    int32_t s3_p1 = 0, s3_o1 = 0;
    int32_t s3_p2 = 0, s3_o2 = 0;
    int32_t s3_p3 = 0, s3_o3 = 0;

    int32_t hist1[STEPS], hist2[STEPS], hist3[STEPS];

    printf("=== 3-Stage Series lag() Proof (T=1, >>1, Black=0 -> White=255) ===\n");
    printf(" step | in_RGB | 1-stage | 2-stage | 3-stage\n");
    for (uint32_t s = 0; s < STEPS; s++) {
        /* Step input: black (0) at s=0, white (255) for s>=1 */
        int32_t in_val = (s == 0u) ? 0 : MAX_RGB;

        /* 1-stage: lag(in) */
        lag_tc1(in_val, &s1_p1, &s1_o1);

        /* 2-stage: lag(lag(in)) */
        lag_tc1(in_val, &s2_p1, &s2_o1);
        lag_tc1(s2_o1,  &s2_p2, &s2_o2);

        /* 3-stage: lag(lag(lag(in))) */
        lag_tc1(in_val, &s3_p1, &s3_o1);
        lag_tc1(s3_o1,  &s3_p2, &s3_o2);
        lag_tc1(s3_o2,  &s3_p3, &s3_o3);

        hist1[s] = s1_o1;
        hist2[s] = s2_o2;
        hist3[s] = s3_o3;

        if (s < 16u) {
            printf(" %4u | %6d | %7d | %7d | %7d\n",
                   s, in_val, hist1[s], hist2[s], hist3[s]);
        }
    }

    /* Render 3 equal vertical panels: each row y maps to step s = (y * STEPS) / H */
    for (uint32_t y = 0; y < H; y++) {
        uint32_t s = (y * STEPS) / H;
        uint8_t c1 = (uint8_t)hist1[s];
        uint8_t c2 = (uint8_t)hist2[s];
        uint8_t c3 = (uint8_t)hist3[s];

        for (uint32_t x = 0; x < W; x++) {
            uint8_t r, g, b;
            /* Thin cyan divider lines between the 3 equal panels */
            if (x == PANEL_W || x == 2u * PANEL_W || x == PANEL_W - 1u || x == 2u * PANEL_W - 1u) {
                r = 0; g = 220; b = 255;
            } else if (x < PANEL_W) {
                r = g = b = c1; /* Left:   1-stage lag() */
            } else if (x < 2u * PANEL_W) {
                r = g = b = c2; /* Middle: 2-stage lag()*lag() */
            } else {
                r = g = b = c3; /* Right:  3-stage lag()*lag()*lag() */
            }
            frame[y][x][0] = r;
            frame[y][x][1] = g;
            frame[y][x][2] = b;
        }
    }

    FILE *f = fopen("lag_3stage_compare.ppm", "wb");
    if (!f) { perror("lag_3stage_compare.ppm"); return 1; }
    fprintf(f, "P6\n%u %u\n255\n", W, H);
    fwrite(frame, 1, sizeof(frame), f);
    fclose(f);

    printf("Wrote lag_3stage_compare.ppm (%ux%u, 3 equal %ux%u panels)\n",
           W, H, PANEL_W, H);
    return 0;
}
