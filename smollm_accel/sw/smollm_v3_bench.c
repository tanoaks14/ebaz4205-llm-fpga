/*
 * smollm_v3_bench.c — EBAZ4205 V3 Dual-HP Mini-NPU Silicon Benchmark
 * Compares on identical SmolLM2-135M matrices inside 0x0A00_0000 reserved DDR3:
 *   1) Single-Port (HP0 only, V2 baseline)
 *   2) Dual-Port   (HP0 + HP1 simultaneous, GP0 Y readback)
 *   3) Dual-Port + Writeback DMA (HP0 + HP1 + zero-MMIO DDR3 writeback!)
 *   4) Fused 3-op SmolLM2 FFN: gate_proj [SAVE_GATE] -> up_proj [DO_SWIGLU] -> down_proj [WB_EN]
 *      (ZERO CPU reads/writes of the 1536-dim intermediate FFN activations!)
 *
 * Build: gcc -O3 -mfpu=neon -mfloat-abi=hard -std=c99 smollm_v3_bench.c -o smollm_v3_bench
 * Run:   sudo ./smollm_v3_bench [100|123]
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <time.h>

#define NPU_BASE       0x43C00000UL
#define NPU_SIZE       0x00010000UL
#define DMA_PHYS       0x0A000000UL
#define DMA_SIZE       (8 * 1024 * 1024)

#define REG_CTRL       (0x00 / 4)
#define REG_STATUS     (0x04 / 4)
#define REG_W_BASE     (0x08 / 4)
#define REG_ROWS       (0x0C / 4)
#define REG_GROUPS     (0x10 / 4)
#define REG_SHIFT      (0x14 / 4)
#define REG_CYCLES     (0x18 / 4)
#define REG_VERSION    (0x1C / 4)
#define REG_BEATS      (0x20 / 4)
#define REG_Y_BASE     (0x24 / 4)
#define REG_SW_SHIFT   (0x28 / 4)
#define REG_E0_CYC     (0x2C / 4)
#define REG_E1_CYC     (0x30 / 4)
#define REG_WB_CYC     (0x34 / 4)
#define X_BRAM         (0x4000 / 4)
#define Y_BRAM         (0x8000 / 4)

#define CTRL_START     (1u << 0)
#define CTRL_DUAL      (1u << 2)
#define CTRL_WB        (1u << 3)
#define CTRL_SAVE_GATE (1u << 4)
#define CTRL_DO_SWIGLU (1u << 5)

#define SMOLLM_MB      84.1

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec * 1e-3;
}

static inline int32_t sx4(uint8_t nib) {
    int32_t v = nib & 0x0F;
    return (v & 8) ? (v - 16) : v;
}

static void fill_q4g64(uint64_t *w, int8_t *x, int M, int G, uint32_t seed) {
    uint32_t s = seed;
    if (x) {
        for (int i = 0; i < G * 64; i++) { s = s * 1664525u + 1013904223u; x[i] = (int8_t)(s >> 24); }
    }
    uint64_t *p = w;
    for (int m = 0; m < M; m++) {
        for (int g = 0; g < G; g++) {
            s = s * 1664525u + 1013904223u;
            int32_t sc = (int32_t)((s >> 20) & 0x7FF) - 1024;
            if (sc == 0) sc = 13;
            *p++ = (uint64_t)(uint32_t)sc;
            for (int b = 0; b < 4; b++) {
                s = s * 1664525u + 1013904223u; uint64_t lo = s;
                s = s * 1664525u + 1013904223u; uint64_t hi = s;
                *p++ = (lo & 0xFFFFFFFFULL) | (hi << 32);
            }
        }
    }
}

static void cpu_ref(const uint64_t *w, const int8_t *x, int32_t *y, int M, int G, int shift) {
    for (int m = 0; m < M; m++) {
        int64_t rs = 0;
        const uint64_t *rp = w + (size_t)m * (size_t)G * 5;
        for (int g = 0; g < G; g++) {
            int32_t sc = (int32_t)(rp[0] & 0xFFFFFFFFu), gd = 0;
            for (int b = 0; b < 4; b++) {
                uint64_t wb = rp[1 + b];
                for (int i = 0; i < 16; i++)
                    gd += sx4((uint8_t)(wb >> (i * 4))) * (int32_t)x[g * 64 + b * 16 + i];
            }
            rs += (int64_t)gd * sc;
            rp += 5;
        }
        y[m] = (int32_t)(rs >> shift);
    }
}

static double g_mhz = 100.0;

static void bench_layer(volatile uint32_t *reg, uint64_t *dma_v, const char *name, int M, int G, int iters) {
    int K = G * 64, shift = 8;
    size_t wb = (size_t)M * G * 40;
    uint32_t w_phys = DMA_PHYS;
    uint32_t y_phys = DMA_PHYS + 0x00400000u; /* +4 MB */
    int32_t *y_dma = (int32_t *)((uint8_t *)dma_v + 0x00400000u);

    int8_t  *x = aligned_alloc(64, K);
    int32_t *y_ref = calloc(M, 4);
    int32_t *y_got = calloc(M, 4);

    fill_q4g64(dma_v, x, M, G, 0xA5A50001u ^ (uint32_t)(M * 13 + G));
    __sync_synchronize();
    cpu_ref(dma_v, x, y_ref, M, G, shift);

    const uint32_t *xw = (const uint32_t *)x;
    for (int i = 0; i < K / 4; i++) reg[X_BRAM + i] = xw[i];
    reg[REG_W_BASE] = w_phys;
    reg[REG_Y_BASE] = y_phys;
    reg[REG_ROWS]   = M;
    reg[REG_GROUPS] = G;
    reg[REG_SHIFT]  = shift;
    __sync_synchronize();

    printf("\n[%s] M=%d K=%d (%.2f KB)\n", name, M, K, wb / 1024.0);

    /* 1) Single-port HP0 */
    uint32_t cyc = 0, beats = 0;
    double t0 = now_us();
    for (int it = 0; it < iters; it++) {
        reg[REG_CTRL] = CTRL_START;
        while ((reg[REG_STATUS] & 2u) == 0u) {}
        cyc = reg[REG_CYCLES]; beats = reg[REG_BEATS];
        for (int m = 0; m < M; m++) y_got[m] = (int32_t)reg[Y_BRAM + m];
    }
    double us_1p = (now_us() - t0) / iters;
    double k1 = cyc / g_mhz;
    int e1 = memcmp(y_ref, y_got, M * 4) != 0;
    printf("  1-Port HP0      : e2e=%7.1f us (%6.1f MB/s) | kern=%6.1f us (%6.1f MB/s, %4.1f%%) | %s\n",
           us_1p, wb / us_1p, k1, wb / k1, 100.0 * beats / cyc, e1 ? "FAIL" : "BIT-EXACT");

    /* 2) Dual-port HP0+HP1 (GP0 Y readback) */
    t0 = now_us();
    for (int it = 0; it < iters; it++) {
        reg[REG_CTRL] = CTRL_START | CTRL_DUAL;
        while ((reg[REG_STATUS] & 2u) == 0u) {}
        cyc = reg[REG_CYCLES]; beats = reg[REG_BEATS];
        for (int m = 0; m < M; m++) y_got[m] = (int32_t)reg[Y_BRAM + m];
    }
    double us_2p = (now_us() - t0) / iters;
    double k2 = cyc / g_mhz;
    int e2 = memcmp(y_ref, y_got, M * 4) != 0;
    printf("  2-Port HP0+HP1  : e2e=%7.1f us (%6.1f MB/s) | kern=%6.1f us (%6.1f MB/s, %5.2f tok/s) | %s\n",
           us_2p, wb / us_2p, k2, wb / k2, (wb / k2) / SMOLLM_MB, e2 ? "FAIL" : "BIT-EXACT");

    /* 3) Dual-port HP0+HP1 + Writeback DMA (zero GP0 Y readback!) */
    memset(y_dma, 0, M * 4);
    __sync_synchronize();
    uint32_t wbc = 0;
    t0 = now_us();
    for (int it = 0; it < iters; it++) {
        reg[REG_CTRL] = CTRL_START | CTRL_DUAL | CTRL_WB;
        while ((reg[REG_STATUS] & 2u) == 0u) {}
        cyc = reg[REG_CYCLES]; wbc = reg[REG_WB_CYC]; beats = reg[REG_BEATS];
        memcpy(y_got, y_dma, M * 4);
    }
    double us_wb = (now_us() - t0) / iters;
    double kw = cyc / g_mhz;
    int e3 = memcmp(y_ref, y_got, M * 4) != 0;
    printf("  2P + WB DMA     : e2e=%7.1f us (%6.1f MB/s, %5.2f tok/s) | kern=%6.1f us (wb=%u cyc) | %s\n",
           us_wb, wb / us_wb, (wb / us_wb) / SMOLLM_MB, kw, wbc, e3 ? "FAIL" : "BIT-EXACT");

    free(x); free(y_ref); free(y_got);
}

static inline int32_t hsigmoid_q15_ref(int32_t g) {
    int32_t t = 16384 + (g * 16);
    if (t < 0) return 0;
    if (t > 32767) return 32767;
    return t;
}

static inline int8_t clamp_s8_ref(int64_t v) {
    if (v > 127) return 127;
    if (v < -128) return -128;
    return (int8_t)v;
}

static void bench_fused_ffn(volatile uint32_t *reg, uint64_t *dma_v) {
    /* Full SmolLM2-135M FFN: gate(1536x576) -> up(1536x576)+SwiGLU -> down(576x1536)+WB DMA! */
    uint32_t gate_p = DMA_PHYS;
    uint32_t up_p   = DMA_PHYS + 0x00100000u; /* +1 MB */
    uint32_t down_p = DMA_PHYS + 0x00200000u; /* +2 MB */
    uint32_t y_p    = DMA_PHYS + 0x00400000u;
    uint64_t *up_v  = (uint64_t *)((uint8_t *)dma_v + 0x00100000u);
    uint64_t *dn_v  = (uint64_t *)((uint8_t *)dma_v + 0x00200000u);
    int32_t  *y_dma = (int32_t  *)((uint8_t *)dma_v + 0x00400000u);

    int8_t x[576], h_ref[1536];
    int32_t g_ref[1536], u_ref[1536], d_ref[576], d_got[576];
    fill_q4g64(dma_v, x, 1536, 9, 0x1111);
    fill_q4g64(up_v,  NULL, 1536, 9, 0x2222);
    fill_q4g64(dn_v,  NULL, 576, 24, 0x3333);
    memset(y_dma, 0, sizeof(d_got));
    __sync_synchronize();

    /* Exact CPU golden reference for gate -> SwiGLU -> down */
    cpu_ref(dma_v, x, g_ref, 1536, 9, 8);
    cpu_ref(up_v,  x, u_ref, 1536, 9, 8);
    for (int i = 0; i < 1536; i++) {
        int32_t sig  = hsigmoid_q15_ref(g_ref[i]);
        int32_t silu = (int32_t)(((int64_t)g_ref[i] * sig) >> 15);
        int64_t prod = (int64_t)silu * (int64_t)u_ref[i];
        h_ref[i] = clamp_s8_ref(prod >> 12);
    }
    cpu_ref(dn_v, h_ref, d_ref, 576, 24, 8);

    const double total_bytes = (540.0 + 540.0 + 540.0) * 1024.0; /* 1.62 MB! */
    const uint32_t *xw = (const uint32_t *)x;
    for (int i = 0; i < 576 / 4; i++) reg[X_BRAM + i] = xw[i];
    reg[REG_SHIFT]    = 8;
    reg[REG_SW_SHIFT] = 12;
    reg[REG_Y_BASE]   = y_p;
    __sync_synchronize();

    /* Note: up+SwiGLU overwrites X_BRAM[0..1535], so reload X_BRAM[0..575] per iter */
    int iters = 10;
    double t0 = now_us();
    uint32_t cg = 0, cu = 0, cd = 0;
    for (int it = 0; it < iters; it++) {
        for (int i = 0; i < 576 / 4; i++) reg[X_BRAM + i] = xw[i];
        /* 1. gate_proj -> saved inside on-chip GATE_BRAM */
        reg[REG_W_BASE] = gate_p; reg[REG_ROWS] = 1536; reg[REG_GROUPS] = 9;
        reg[REG_CTRL] = CTRL_START | CTRL_DUAL | CTRL_SAVE_GATE;
        while ((reg[REG_STATUS] & 2u) == 0u) {}
        cg = reg[REG_CYCLES];

        /* 2. up_proj -> fused SwiGLU + INT8 requant straight into X_BRAM */
        reg[REG_W_BASE] = up_p; reg[REG_ROWS] = 1536; reg[REG_GROUPS] = 9;
        reg[REG_CTRL] = CTRL_START | CTRL_DUAL | CTRL_DO_SWIGLU;
        while ((reg[REG_STATUS] & 2u) == 0u) {}
        cu = reg[REG_CYCLES];

        /* 3. down_proj -> Writeback DMA straight to DDR3 (only 576 ints!) */
        reg[REG_W_BASE] = down_p; reg[REG_ROWS] = 576; reg[REG_GROUPS] = 24;
        reg[REG_CTRL] = CTRL_START | CTRL_DUAL | CTRL_WB;
        while ((reg[REG_STATUS] & 2u) == 0u) {}
        cd = reg[REG_CYCLES];
    }
    double us_tot = (now_us() - t0) / iters;
    memcpy(d_got, y_dma, sizeof(d_got));
    int ferr = 0;
    for (int i = 0; i < 576; i++) if (d_got[i] != d_ref[i]) ferr++;
    double mbps = total_bytes / us_tot;
    printf("\n[FUSED SmolLM2-135M FFN (gate->up+SwiGLU->down+WB)] 1.62 MB / 3 matrices\n");
    printf("  Total e2e : %7.1f us  (%.1f MB/s, %.2f tok/s proj!) [ZERO CPU intermediate copy!]  match=%s\n",
           us_tot, mbps, mbps / SMOLLM_MB, ferr ? "FAIL" : "BIT-EXACT");
    if (ferr) printf("  FUSED MISMATCHES: %d/576 (first got=%d ref=%d)\n", ferr, d_got[0], d_ref[0]);
    printf("  PL cycles : gate=%u  up+swiglu=%u  down+wb=%u  (sum=%.1f us @%.1fMHz)\n",
           cg, cu, cd, (cg + cu + cd) / g_mhz, g_mhz);
}

int main(int argc, char **argv) {
    int req_mhz = (argc > 1) ? atoi(argv[1]) : 100;
    int fd = open("/dev/mem", O_RDWR | O_SYNC);
    if (fd < 0) { perror("open /dev/mem"); return 1; }

    volatile uint32_t *slcr = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0xF8000000UL);
    if (slcr == MAP_FAILED) { perror("mmap slcr"); return 1; }

    if (req_mhz == 123) {
        /* IOPLL = 1600 MHz -> div0=13, div1=1 -> 123.08 MHz (strictly inside 125 MHz closure!) */
        slcr[0x008 / 4] = 0xDF0Du; /* unlock */
        slcr[0x170 / 4] = (slcr[0x170 / 4] & ~0x03F03F30u) | 0x00100D00u;
        slcr[0x004 / 4] = 0x767Bu; /* lock */
        usleep(100);
    }
    uint32_t c = slcr[0x170 / 4];
    uint32_t d0 = (c >> 8) & 0x3F, d1 = (c >> 20) & 0x3F;
    if (d0 && d1) g_mhz = 1600.0 / (double)(d0 * d1);
    printf("SLCR FPGA0_CLK=0x%08x (div0=%u div1=%u -> %.1f MHz)\n", c, d0, d1, g_mhz);

    volatile uint32_t *reg = mmap(NULL, NPU_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, fd, NPU_BASE);
    if (reg == MAP_FAILED) { perror("mmap npu"); return 1; }
    uint32_t ver = reg[REG_VERSION];
    printf("NPU V3 VERSION = 0x%08x (expect 0x51340300)\n", ver);
    if (ver != 0x51340300u) { fprintf(stderr, "ERROR: V3 bitstream not loaded!\n"); return 1; }

    uint64_t *dma_v = mmap(NULL, DMA_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, fd, DMA_PHYS);
    if (dma_v == MAP_FAILED) { perror("mmap dma"); return 1; }

    bench_layer(reg, dma_v, "SmolLM2 Q/O proj",     576,  9, 20);
    bench_layer(reg, dma_v, "SmolLM2 KV proj",      192,  9, 40);
    bench_layer(reg, dma_v, "SmolLM2 Gate/Up FFN", 1536,  9, 10);
    bench_layer(reg, dma_v, "SmolLM2 Down FFN",     576, 24, 10);
    bench_fused_ffn(reg, dma_v);
    return 0;
}
