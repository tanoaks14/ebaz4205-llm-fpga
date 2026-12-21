/*
 * smollm_bench.c — EBAZ4205 Q4G64 GEMV Benchmark & Hardware Verifier
 *
 * Benchmarks head-to-head on real Zynq-7010 silicon:
 *   1) ARMv7 Cortex-A9 scalar reference
 *   2) ARMv7 NEON vectorized Q4G64 GEMV
 *   3) Custom Verilog FPGA accelerator (axi_q4_gemv_top @ 0x43C0_0000 via S_AXI_HP0)
 *
 * Proves bit-exact match (0 mismatch) and reports:
 *   - latency (us), effective DDR3 bandwidth (MB/s), GMAC/s
 *   - projected SmolLM2-135M (84.1 MB Q4G64) tokens/second
 *
 * Build on EBAZ4205:
 *   gcc -O3 -mfpu=neon -mfloat-abi=hard -std=c99 smollm_bench.c -o smollm_bench -lm
 * Run:
 *   sudo ./smollm_bench [phys_dma_base_hex]
 *   (default phys_dma_base = 0x0A000000 — requires reserved memory / mem=160M)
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

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#define ACCEL_PHYS_BASE  0x43C00000UL
#define ACCEL_MAP_SIZE   0x00010000UL

#define REG_CTRL         (0x0000 / 4)
#define REG_STATUS       (0x0004 / 4)
#define REG_W_BASE       (0x0008 / 4)
#define REG_NUM_ROWS     (0x000C / 4)
#define REG_GROUPS       (0x0010 / 4)
#define REG_SHIFT        (0x0014 / 4)
#define REG_CYCLES       (0x0018 / 4)
#define REG_VERSION      (0x001C / 4)
#define REG_BEATS        (0x0020 / 4)
#define X_BRAM_OFF       (0x4000 / 4)
#define Y_BRAM_OFF       (0x8000 / 4)

#define SMOLLM_135M_Q4G64_MB  84.1   /* 134.5M params * 40 / 64 bytes */

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec * 1e-3;
}

static inline int32_t sx4(uint8_t nib) {
    int32_t v = nib & 0x0F;
    return (v & 8) ? (v - 16) : v;
}

/* Scalar C reference (exact match to RTL axi_q4_gemv_top.v) */
static void gemv_q4g64_scalar(const uint64_t *w, const int8_t *x, int32_t *y,
                              int M, int G, int shift) {
    for (int m = 0; m < M; m++) {
        int64_t row_sum = 0;
        const uint64_t *rp = w + (size_t)m * (size_t)G * 5;
        for (int g = 0; g < G; g++) {
            int32_t scale = (int32_t)(rp[0] & 0xFFFFFFFFu);
            int32_t gdot = 0;
            const int8_t *xg = x + g * 64;
            for (int b = 0; b < 4; b++) {
                uint64_t wb = rp[1 + b];
                const int8_t *xb = xg + b * 16;
                for (int i = 0; i < 16; i++) {
                    gdot += sx4((uint8_t)(wb >> (i * 4))) * (int32_t)xb[i];
                }
            }
            row_sum += (int64_t)gdot * (int64_t)scale;
            rp += 5;
        }
        y[m] = (int32_t)(row_sum >> shift);
    }
}

/* ARMv7 NEON vectorized Q4G64 GEMV */
static void gemv_q4g64_neon(const uint64_t *w, const int8_t *x, int32_t *y,
                            int M, int G, int shift) {
#if defined(__ARM_NEON)
    const int8x16_t mask_lo = vdupq_n_s8(0x0F);
    const int8x16_t shift_s = vdupq_n_s8(4);
    for (int m = 0; m < M; m++) {
        int64_t row_sum = 0;
        const uint64_t *rp = w + (size_t)m * (size_t)G * 5;
        for (int g = 0; g < G; g++) {
            int32_t scale = (int32_t)(rp[0] & 0xFFFFFFFFu);
            int32x4_t acc = vdupq_n_s32(0);
            const int8_t *xg = x + g * 64;
            for (int b = 0; b < 4; b++) {
                uint64_t wb = rp[1 + b];
                uint8_t raw[8];
                memcpy(raw, &wb, 8);
                /* Unpack 16 signed 4-bit nibbles (low, high interleaved) */
                int8_t wbuf[16];
                for (int k = 0; k < 8; k++) {
                    int8_t lo = (int8_t)(raw[k] << 4) >> 4;
                    int8_t hi = (int8_t)(raw[k] & 0xF0) >> 4;
                    wbuf[2 * k]     = lo;
                    wbuf[2 * k + 1] = hi;
                }
                int8x16_t wv = vld1q_s8(wbuf);
                int8x16_t xv = vld1q_s8(xg + b * 16);
                int16x8_t p0 = vmull_s8(vget_low_s8(wv),  vget_low_s8(xv));
                int16x8_t p1 = vmull_s8(vget_high_s8(wv), vget_high_s8(xv));
                acc = vpadalq_s16(acc, p0);
                acc = vpadalq_s16(acc, p1);
            }
            (void)mask_lo; (void)shift_s;
            int32x2_t s2 = vadd_s32(vget_low_s32(acc), vget_high_s32(acc));
            int32_t gdot = vget_lane_s32(vpadd_s32(s2, s2), 0);
            row_sum += (int64_t)gdot * (int64_t)scale;
            rp += 5;
        }
        y[m] = (int32_t)(row_sum >> shift);
    }
#else
    gemv_q4g64_scalar(w, x, y, M, G, shift);
#endif
}

/* FPGA accelerator invocation */
static uint32_t gemv_q4g64_fpga(volatile uint32_t *reg, uint32_t phys_w_base,
                                const int8_t *x, int32_t *y,
                                int M, int G, int shift, uint32_t *out_beats) {
    int K = G * 64;
    const uint32_t *xw = (const uint32_t *)x;
    for (int i = 0; i < K / 4; i++) {
        reg[X_BRAM_OFF + i] = xw[i];
    }
    reg[REG_W_BASE]   = phys_w_base;
    reg[REG_NUM_ROWS] = (uint32_t)M;
    reg[REG_GROUPS]   = (uint32_t)G;
    reg[REG_SHIFT]    = (uint32_t)shift;
    __sync_synchronize();
    reg[REG_CTRL]     = 1u; /* START */

    while ((reg[REG_STATUS] & 2u) == 0u) {
        /* tight poll */
    }
    uint32_t st = reg[REG_STATUS];
    if (st & 4u) {
        fprintf(stderr, "ERROR: FPGA AXI read error (STATUS=0x%08x)\n", st);
    }
    uint32_t cycles = reg[REG_CYCLES];
    if (out_beats) *out_beats = reg[REG_BEATS];
    for (int m = 0; m < M; m++) {
        y[m] = (int32_t)reg[Y_BRAM_OFF + m];
    }
    return cycles;
}

static void fill_random_q4g64(uint64_t *w, int8_t *x, int M, int G, uint32_t seed) {
    uint32_t s = seed;
    for (int i = 0; i < G * 64; i++) {
        s = s * 1664525u + 1013904223u;
        x[i] = (int8_t)(s >> 24);
    }
    uint64_t *p = w;
    for (int m = 0; m < M; m++) {
        for (int g = 0; g < G; g++) {
            s = s * 1664525u + 1013904223u;
            int32_t sc = (int32_t)((s >> 20) & 0x7FF) - 1024;
            if (sc == 0) sc = 13;
            *p++ = (uint64_t)(uint32_t)sc;
            for (int b = 0; b < 4; b++) {
                s = s * 1664525u + 1013904223u;
                uint64_t lo = s;
                s = s * 1664525u + 1013904223u;
                uint64_t hi = s;
                *p++ = (lo & 0xFFFFFFFFULL) | (hi << 32);
            }
        }
    }
}

static double g_pl_mhz = 100.0;

static void run_case(volatile uint32_t *reg, uint64_t *w_virt, uint32_t w_phys,
                     const char *name, int M, int G, int iters) {
    int K = G * 64;
    int shift = 8;
    size_t w_bytes = (size_t)M * (size_t)G * 40;
    double macs = (double)M * (double)K;

    int8_t  *x      = aligned_alloc(64, (size_t)K);
    int32_t *y_ref  = calloc((size_t)M, sizeof(int32_t));
    int32_t *y_neon = calloc((size_t)M, sizeof(int32_t));
    int32_t *y_fpga = calloc((size_t)M, sizeof(int32_t));

    fill_random_q4g64(w_virt, x, M, G, 0xC0FFEE01u ^ (uint32_t)(M * 31 + G));
    /* Ensure DDR3 sees CPU-written weights before PL HP0 non-coherent read */
    __sync_synchronize();

    /* Warmup + scalar */
    double t0 = now_us();
    for (int i = 0; i < iters; i++) gemv_q4g64_scalar(w_virt, x, y_ref, M, G, shift);
    double us_scalar = (now_us() - t0) / iters;

    /* NEON */
    t0 = now_us();
    for (int i = 0; i < iters; i++) gemv_q4g64_neon(w_virt, x, y_neon, M, G, shift);
    double us_neon = (now_us() - t0) / iters;

    int neon_err = memcmp(y_ref, y_neon, (size_t)M * sizeof(int32_t)) != 0;

    printf("\n[%s] M=%d K=%d (G=%d)  weights=%.2f KB\n", name, M, K, G, w_bytes / 1024.0);
    printf("  Scalar CPU : %8.1f us  (%6.1f MB/s, %5.2f tok/s proj)\n",
           us_scalar, (w_bytes / us_scalar), (w_bytes / us_scalar) / SMOLLM_135M_Q4G64_MB);
    printf("  NEON CPU   : %8.1f us  (%6.1f MB/s, %5.2f tok/s proj)  match=%s\n",
           us_neon, (w_bytes / us_neon), (w_bytes / us_neon) / SMOLLM_135M_Q4G64_MB,
           neon_err ? "FAIL" : "BIT-EXACT");

    if (reg && w_phys) {
        uint32_t cycles = 0, beats = 0;
        /* Warmup */
        gemv_q4g64_fpga(reg, w_phys, x, y_fpga, M, G, shift, &beats);
        t0 = now_us();
        for (int i = 0; i < iters; i++) {
            cycles = gemv_q4g64_fpga(reg, w_phys, x, y_fpga, M, G, shift, &beats);
        }
        double us_fpga = (now_us() - t0) / iters;
        int fpga_err = 0;
        for (int m = 0; m < M; m++) {
            if (y_fpga[m] != y_ref[m]) {
                if (fpga_err < 3) {
                    fprintf(stderr, "  MISMATCH m=%d: fpga=%d ref=%d\n", m, y_fpga[m], y_ref[m]);
                }
                fpga_err++;
            }
        }
        double pl_us = cycles / g_pl_mhz;
        printf("  FPGA PL    : %8.1f us  (%6.1f MB/s, %5.2f tok/s proj)  match=%s\n",
               us_fpga, (w_bytes / us_fpga), (w_bytes / us_fpga) / SMOLLM_135M_Q4G64_MB,
               fpga_err ? "FAIL" : "BIT-EXACT");
        printf("  PL kernel  : %u cycles (%.1f us @%.0fMHz, %.1f MB/s, %.1f%% beat util, %.2fx vs scalar, %.2fx vs NEON)\n",
               cycles, pl_us, g_pl_mhz, (w_bytes / pl_us), (100.0 * beats) / cycles,
               us_scalar / us_fpga, us_neon / us_fpga);
        (void)macs;
    }

    free(x); free(y_ref); free(y_neon); free(y_fpga);
}

int main(int argc, char **argv) {
    uint32_t dma_phys = (argc > 1) ? (uint32_t)strtoul(argv[1], NULL, 0) : 0x0A000000u;
    size_t   dma_size = 4 * 1024 * 1024; /* 4 MB test window */
    int use_fpga = (argc > 1 && strcmp(argv[1], "cpu") == 0) ? 0 : 1;

    volatile uint32_t *reg = NULL;
    uint64_t *w_virt = NULL;
    int fd = -1;

    if (use_fpga) {
        fd = open("/dev/mem", O_RDWR | O_SYNC);
        if (fd < 0) {
            perror("open /dev/mem (run with sudo, or pass 'cpu' arg)");
            return 1;
        }
        reg = mmap(NULL, ACCEL_MAP_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, fd, ACCEL_PHYS_BASE);
        if (reg == MAP_FAILED) {
            perror("mmap accel");
            return 1;
        }
        uint32_t ver = reg[REG_VERSION];
        printf("FPGA accelerator VERSION = 0x%08x (expect 0x51340200 or 0x51340100)\n", ver);
        if (ver != 0x51340200u && ver != 0x51340100u) {
            fprintf(stderr, "ERROR: unexpected accelerator version — load smollm_q4 bitstream first!\n");
            return 1;
        }
        /* Read actual FCLK_CLK0 divisor from SLCR (IOPLL=1600 MHz assumed on EBAZ4205) */
        volatile uint32_t *slcr = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0xF8000000UL);
        if (slcr != MAP_FAILED) {
            uint32_t c = slcr[0x170 / 4];
            uint32_t d0 = (c >> 8) & 0x3F;
            uint32_t d1 = (c >> 20) & 0x3F;
            if (d0 && d1) g_pl_mhz = 1600.0 / (double)(d0 * d1);
            printf("SLCR FPGA0_CLK=0x%08x (div0=%u div1=%u -> ~%.1f MHz)\n", c, d0, d1, g_pl_mhz);
            munmap((void *)slcr, 4096);
        }
        /* O_SYNC guarantees uncached coherent writes to DDR3 before PL HP0 read */
        w_virt = mmap(NULL, dma_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, dma_phys);
        if (w_virt == MAP_FAILED) {
            perror("mmap dma_phys");
            return 1;
        }
        printf("Mapped DMA window at phys 0x%08x (%zu MB)\n", dma_phys, dma_size >> 20);
    } else {
        dma_phys = 0;
        w_virt = aligned_alloc(64, dma_size);
        printf("CPU-only benchmark mode\n");
    }

    /* Real SmolLM2-135M layer dimensions! */
    run_case(reg, w_virt, dma_phys, "SmolLM2 Q/O proj",     576,  9, 20); /* 576x576 */
    run_case(reg, w_virt, dma_phys, "SmolLM2 KV proj",      192,  9, 40); /* 192x576 */
    run_case(reg, w_virt, dma_phys, "SmolLM2 Gate/Up FFN", 1536,  9, 10); /* 1536x576 */
    run_case(reg, w_virt, dma_phys, "SmolLM2 Down FFN",     576, 24, 10); /* 576x1536 */

    if (fd >= 0) close(fd);
    else free(w_virt);
    return 0;
}
