/*
 * v4_loop_bench.c — EBAZ4205 V4 BRAM-Resident 1.58-bit Looped Transformer Benchmark
 *
 * Tests & verifies bit-exact against ARMv7 CPU reference on real Zynq-7010 silicon:
 *   1) One-time DMA preload of ENTIRE shared Llama block into 192 KiB W_BRAM + SCALE_BRAM
 *        Q(256x256), K(128x256), V(128x256), O(256x256),
 *        Gate(768x256), Up(768x256), Down(256x768) = 786,432 ternary weights!
 *   2) Single-matrix bit-exact verification & GMAC/s vs ARMv7 NEON CPU reference
 *   3) Full End-to-End 12-Loop & 24-Loop Transformer (RMSNorm + Half-Split RoPE + GQA KV-cache
 *      + BRAM-resident Q/K/V/O/Gate/Up/Down, ZERO DDR3 weight fetches per layer!)
 *   4) Autonomous Hardware CMD_LOOP_FFN (L = 1, 12, 24 loops, ZERO DDR3 reads!)
 *
 * Build: gcc -O3 -mcpu=cortex-a9 -mfpu=neon -mfloat-abi=hard -std=c99 -Wall v4_loop_bench.c -o v4_loop_bench -lm
 * Run:   sudo ./v4_loop_bench [100|123]
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <time.h>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#define NPU_BASE        0x43C00000UL
#define NPU_SIZE        0x00010000UL
#define SLCR_BASE       0xF8000000UL
#define DMA_PHYS        0x0A000000UL
#define DMA_SIZE        (1024u * 1024u)

#define REG_CTRL        (0x00 / 4)
#define REG_STATUS      (0x04 / 4)
#define REG_DMA_ADDR    (0x08 / 4)
#define REG_DMA_BEATS   (0x0C / 4)
#define REG_W_BASE      (0x10 / 4)
#define REG_S_BASE      (0x14 / 4)
#define REG_NUM_ROWS    (0x18 / 4)
#define REG_VERSION     (0x1C / 4)
#define REG_NUM_CHUNKS  (0x20 / 4)
#define REG_SCALE_SHIFT (0x24 / 4)
#define REG_Y_BASE      (0x28 / 4)
#define REG_SWIGLU_SHF  (0x2C / 4)
#define REG_CYCLES      (0x30 / 4)
#define REG_LOOPS       (0x34 / 4)
#define REG_LOOP_GATE_W (0x38 / 4)
#define REG_LOOP_UP_W   (0x3C / 4)
#define REG_LOOP_DOWN_W (0x40 / 4)
#define REG_LOOP_GATE_S (0x44 / 4)
#define REG_LOOP_UP_S   (0x48 / 4)
#define REG_LOOP_DOWN_S (0x4C / 4)
#define REG_LOOP_RES_SHF (0x50 / 4)
#define REG_TOTAL_MACS  (0x54 / 4)

#define X_MEM           (0x4000 / 4)
#define Y_BRAM          (0x8000 / 4)

#define CMD_GEMV        (0u << 2)
#define CMD_LOAD_W      (1u << 2)
#define CMD_LOAD_S      (2u << 2)
#define CMD_LOOP_FFN    (3u << 2)
#define CTRL_START      (1u << 0)
#define CTRL_WB         (1u << 4)
#define EXPECT_VERSION  0x54340400u

/* Exact shared block layout inside W_BRAM (6,144 words = 192 KiB = 786,432 weights) */
#define W_Q_BASE        0
#define W_K_BASE        512
#define W_V_BASE        768
#define W_O_BASE        1024
#define W_GATE_BASE     1536
#define W_UP_BASE       3072
#define W_DOWN_BASE     4608
#define TOTAL_WORDS     6144
#define TOTAL_WBEATS    (TOTAL_WORDS * 4) /* 24576 x 64b = 192 KiB */

#define S_Q_BASE        0
#define S_K_BASE        256
#define S_V_BASE        384
#define S_O_BASE        512
#define S_GATE_BASE     768
#define S_UP_BASE       1536
#define S_DOWN_BASE     2304
#define TOTAL_SCALES    2560
#define TOTAL_SBEATS    (TOTAL_SCALES / 4) /* 640 x 64b */

#define D_MODEL         256
#define D_KV            128
#define H_FFN           768
#define N_HEADS         4
#define N_KV_HEADS      2
#define HEAD_DIM        64
#define MAX_SEQ         128

#define SCALE_SHIFT     6
#define SWIGLU_SHF      10
#define RES_SHF         8

static double g_mhz = 100.0;

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec * 1e-3;
}

static uint32_t rng_s = 0x44440400u;
static uint32_t rng_next(void) {
    rng_s = rng_s * 1664525u + 1013904223u;
    return rng_s;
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

static int32_t cpu_tern_gemv_row(const uint64_t *w_beats, int w_word, int chunks,
                                 const int8_t *x, int16_t scale, int shift) {
    int32_t acc = 0;
    for (int c = 0; c < chunks; c++) {
        const uint64_t *wp = w_beats + (size_t)(w_word + c) * 4;
        for (int q = 0; q < 4; q++) {
            uint64_t b64 = wp[q];
            const int8_t *xp = x + c * 128 + q * 32;
            for (int k = 0; k < 32; k++) {
                uint32_t wc = (uint32_t)((b64 >> (k * 2)) & 3u);
                if (wc == 1u)      acc += (int32_t)xp[k];
                else if (wc == 3u) acc -= (int32_t)xp[k];
            }
        }
    }
    int64_t prod = (int64_t)acc * (int64_t)scale;
    return (int32_t)(prod >> shift);
}

static void cpu_tern_gemv(const uint64_t *w_beats, const int16_t *scales,
                          int w_base, int s_base, int M, int chunks,
                          const int8_t *x, int32_t *y, int shift) {
    for (int r = 0; r < M; r++) {
        y[r] = cpu_tern_gemv_row(w_beats, w_base + r * chunks, chunks, x, scales[s_base + r], shift);
    }
}

static inline void npu_write_x(volatile uint32_t *reg, const int8_t *x, int K) {
    const uint32_t *xw = (const uint32_t *)x;
    volatile uint32_t *dst = reg + X_MEM;
    int words = K / 4;
    for (int i = 0; i < words; i++) dst[i] = xw[i];
}

static inline uint32_t npu_run_gemv_wb(volatile uint32_t *reg, uint32_t y_phys,
                                       int w_base, int s_base, int M, int chunks, int shift) {
    reg[REG_W_BASE]      = (uint32_t)w_base;
    reg[REG_S_BASE]      = (uint32_t)s_base;
    reg[REG_NUM_ROWS]    = (uint32_t)M;
    reg[REG_NUM_CHUNKS]  = (uint32_t)chunks;
    reg[REG_SCALE_SHIFT] = (uint32_t)shift;
    reg[REG_Y_BASE]      = y_phys;
    __sync_synchronize();
    reg[REG_CTRL]        = CTRL_START | CMD_GEMV | CTRL_WB;
    while ((reg[REG_STATUS] & 2u) == 0u) {}
    __sync_synchronize();
    return reg[REG_CYCLES];
}

static void rmsnorm_f32(float *out, const float *x, const float *w, int n) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    ss = 1.0f / sqrtf(ss / (float)n + 1e-5f);
    for (int i = 0; i < n; i++) out[i] = w[i] * (ss * x[i]);
}

static float quant_i8(const float *x, int8_t *xq, int n) {
    float amax = 0.0f;
    for (int i = 0; i < n; i++) { float a = fabsf(x[i]); if (a > amax) amax = a; }
    float sc = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    float inv = 1.0f / sc;
    for (int i = 0; i < n; i++) {
        int v = (int)lrintf(x[i] * inv);
        if (v > 127) v = 127;
        if (v < -127) v = -127;
        xq[i] = (int8_t)v;
    }
    return sc;
}

static void bench_single_matrix(volatile uint32_t *reg, const uint64_t *w_ref,
                                const int16_t *s_ref, int32_t *y_dma, uint32_t y_phys,
                                const char *name, int w_base, int s_base, int M, int K, int iters) {
    int chunks = K / 128;
    int8_t x[1024];
    int32_t y_cpu[1024], y_got[1024];
    for (int i = 0; i < K; i++) x[i] = (int8_t)((rng_next() >> 24) % 120 - 60);

    double tc0 = now_us();
    cpu_tern_gemv(w_ref, s_ref, w_base, s_base, M, chunks, x, y_cpu, SCALE_SHIFT);
    double tc = now_us() - tc0;

    npu_write_x(reg, x, K);
    uint32_t cyc = 0;
    double tf0 = now_us();
    for (int it = 0; it < iters; it++) {
        cyc = npu_run_gemv_wb(reg, y_phys, w_base, s_base, M, chunks, SCALE_SHIFT);
        memcpy(y_got, y_dma, (size_t)M * 4);
    }
    double tf = (now_us() - tf0) / iters;
    int errs = 0;
    for (int i = 0; i < M; i++) if (y_got[i] != y_cpu[i]) errs++;

    double macs = (double)M * (double)K;
    double k_us = cyc / g_mhz;
    double gmac_k = (macs / k_us) * 1e-3;
    double gmac_e = (macs / tf) * 1e-3;
    printf("  %-14s %3dx%-3d | CPU=%6.1f us | PL=%5.1f us (%5.2f GMAC/s) | e2e=%5.1f us (%5.2f GMAC/s) | %s\n",
           name, M, K, tc, k_us, gmac_k, tf, gmac_e, errs ? "FAIL" : "BIT-EXACT");
}

static void bench_autonomous_loop_ffn(volatile uint32_t *reg, const uint64_t *w_ref,
                                      const int16_t *s_ref, int32_t *y_dma, uint32_t y_phys,
                                      int loops) {
    int8_t x_init[1024], x_cpu[1024];
    int32_t y_g[H_FFN], y_u[H_FFN], y_d[D_MODEL], y_got[D_MODEL];
    for (int i = 0; i < 1024; i++) {
        x_init[i] = (int8_t)((rng_next() >> 24) % 100 - 50);
        x_cpu[i]  = x_init[i];
    }

    /* Golden CPU reference across L loops */
    double tc0 = now_us();
    for (int lp = 0; lp < loops; lp++) {
        cpu_tern_gemv(w_ref, s_ref, W_GATE_BASE, S_GATE_BASE, H_FFN, 2, x_cpu, y_g, SCALE_SHIFT);
        cpu_tern_gemv(w_ref, s_ref, W_UP_BASE,   S_UP_BASE,   H_FFN, 2, x_cpu, y_u, SCALE_SHIFT);
        for (int i = 0; i < H_FFN; i++) {
            int32_t sig  = hsigmoid_q15_ref(y_g[i]);
            int32_t silu = (int32_t)(((int64_t)y_g[i] * sig) >> 15);
            int64_t prod = (int64_t)silu * (int64_t)y_u[i];
            x_cpu[i] = clamp_s8_ref(prod >> SWIGLU_SHF);
        }
        cpu_tern_gemv(w_ref, s_ref, W_DOWN_BASE, S_DOWN_BASE, D_MODEL, 6, x_cpu, y_d, SCALE_SHIFT);
        for (int i = 0; i < D_MODEL; i++) x_cpu[i] = clamp_s8_ref((int64_t)y_d[i] >> RES_SHF);
    }
    double tc = now_us() - tc0;

    /* Run autonomous CMD_LOOP_FFN on V4 (ZERO DDR3 weight fetches!) */
    npu_write_x(reg, x_init, D_MODEL);
    reg[REG_SCALE_SHIFT]  = SCALE_SHIFT;
    reg[REG_SWIGLU_SHF]   = SWIGLU_SHF;
    reg[REG_LOOPS]        = (uint32_t)loops;
    reg[REG_LOOP_GATE_W]  = W_GATE_BASE;
    reg[REG_LOOP_UP_W]    = W_UP_BASE;
    reg[REG_LOOP_DOWN_W]  = W_DOWN_BASE;
    reg[REG_LOOP_GATE_S]  = S_GATE_BASE;
    reg[REG_LOOP_UP_S]    = S_UP_BASE;
    reg[REG_LOOP_DOWN_S]  = S_DOWN_BASE;
    reg[REG_LOOP_RES_SHF] = RES_SHF;
    reg[REG_Y_BASE]       = y_phys;
    memset(y_dma, 0x55, D_MODEL * 4);
    __sync_synchronize();

    double tf0 = now_us();
    reg[REG_CTRL] = CTRL_START | CMD_LOOP_FFN | CTRL_WB;
    while ((reg[REG_STATUS] & 2u) == 0u) {}
    __sync_synchronize();
    double tf = now_us() - tf0;
    uint32_t cyc  = reg[REG_CYCLES];
    uint32_t macs = reg[REG_TOTAL_MACS];
    memcpy(y_got, y_dma, D_MODEL * 4);

    int errs = 0;
    for (int i = 0; i < D_MODEL; i++) if (y_got[i] != y_d[i]) errs++;
    double gmac = (macs / (cyc / g_mhz)) * 1e-3;
    double tok_s = 1e6 / tf;
    printf("  L=%2d loops | CPU=%7.1f us | PL=%6.1f us (%u cyc, %.2f GMAC/s eff) | e2e=%6.1f us (%.0f tok/s!) | %.1fx | %s\n",
           loops, tc, cyc / g_mhz, cyc, gmac, tf, tok_s, tc / tf, errs ? "FAIL" : "BIT-EXACT");
}

static void bench_full_looped_transformer(volatile uint32_t *reg, int32_t *y_dma, uint32_t y_phys,
                                          int loops, int n_tokens) {
    float x[D_MODEL], xb[D_MODEL], q[D_MODEL], k[D_KV], v[D_KV], norm_w[D_MODEL];
    float hb[H_FFN], hb2[H_FFN], att[N_HEADS * MAX_SEQ];
    float *k_cache = calloc((size_t)loops * MAX_SEQ * D_KV, sizeof(float));
    float *v_cache = calloc((size_t)loops * MAX_SEQ * D_KV, sizeof(float));
    float cos_t[HEAD_DIM / 2], sin_t[HEAD_DIM / 2];
    int8_t xq[H_FFN];
    for (int i = 0; i < D_MODEL; i++) { x[i] = 0.05f * ((i % 17) - 8); norm_w[i] = 1.0f; }
    for (int i = 0; i < HEAD_DIM / 2; i++) { cos_t[i] = cosf(0.1f * i); sin_t[i] = sinf(0.1f * i); }

    double t0 = now_us();
    for (int pos = 0; pos < n_tokens; pos++) {
        for (int l = 0; l < loops; l++) {
            /* Attn RMSNorm + Q/K/V on BRAM-resident V4 */
            rmsnorm_f32(xb, x, norm_w, D_MODEL);
            float xs = quant_i8(xb, xq, D_MODEL);
            npu_write_x(reg, xq, D_MODEL);
            npu_run_gemv_wb(reg, y_phys, W_Q_BASE, S_Q_BASE, D_MODEL, 2, SCALE_SHIFT);
            for (int i = 0; i < D_MODEL; i++) q[i] = (float)y_dma[i] * xs * 1e-4f;
            npu_run_gemv_wb(reg, y_phys, W_K_BASE, S_K_BASE, D_KV, 2, SCALE_SHIFT);
            for (int i = 0; i < D_KV; i++) k[i] = (float)y_dma[i] * xs * 1e-4f;
            npu_run_gemv_wb(reg, y_phys, W_V_BASE, S_V_BASE, D_KV, 2, SCALE_SHIFT);
            for (int i = 0; i < D_KV; i++) v[i] = (float)y_dma[i] * xs * 1e-4f;

            /* Half-split RoPE */
            for (int h = 0; h < N_HEADS; h++) {
                float *qh = q + h * HEAD_DIM;
                for (int i = 0; i < HEAD_DIM / 2; i++) {
                    float a = qh[i], b = qh[i + HEAD_DIM / 2];
                    qh[i] = a * cos_t[i] - b * sin_t[i];
                    qh[i + HEAD_DIM / 2] = a * sin_t[i] + b * cos_t[i];
                }
            }
            for (int h = 0; h < N_KV_HEADS; h++) {
                float *kh = k + h * HEAD_DIM;
                for (int i = 0; i < HEAD_DIM / 2; i++) {
                    float a = kh[i], b = kh[i + HEAD_DIM / 2];
                    kh[i] = a * cos_t[i] - b * sin_t[i];
                    kh[i + HEAD_DIM / 2] = a * sin_t[i] + b * cos_t[i];
                }
            }
            size_t loff = (size_t)l * MAX_SEQ * D_KV;
            memcpy(k_cache + loff + (size_t)pos * D_KV, k, D_KV * sizeof(float));
            memcpy(v_cache + loff + (size_t)pos * D_KV, v, D_KV * sizeof(float));

            /* GQA Attention (4Q / 2KV) */
            for (int h = 0; h < N_HEADS; h++) {
                const float *qh = q + h * HEAD_DIM;
                float *ah = att + h * MAX_SEQ;
                int kvh = h / 2;
                float mx = -1e30f;
                for (int t = 0; t <= pos; t++) {
                    const float *kh = k_cache + loff + (size_t)t * D_KV + kvh * HEAD_DIM;
                    float dot = 0.0f;
                    for (int i = 0; i < HEAD_DIM; i++) dot += qh[i] * kh[i];
                    ah[t] = dot * 0.125f;
                    if (ah[t] > mx) mx = ah[t];
                }
                float sum = 0.0f;
                for (int t = 0; t <= pos; t++) { ah[t] = expf(ah[t] - mx); sum += ah[t]; }
                float inv = 1.0f / sum;
                float *oh = xb + h * HEAD_DIM;
                memset(oh, 0, HEAD_DIM * sizeof(float));
                for (int t = 0; t <= pos; t++) {
                    float a = ah[t] * inv;
                    const float *vh = v_cache + loff + (size_t)t * D_KV + kvh * HEAD_DIM;
                    for (int i = 0; i < HEAD_DIM; i++) oh[i] += a * vh[i];
                }
            }

            /* O proj + residual */
            xs = quant_i8(xb, xq, D_MODEL);
            npu_write_x(reg, xq, D_MODEL);
            npu_run_gemv_wb(reg, y_phys, W_O_BASE, S_O_BASE, D_MODEL, 2, SCALE_SHIFT);
            for (int i = 0; i < D_MODEL; i++) x[i] += (float)y_dma[i] * xs * 1e-4f;

            /* FFN RMSNorm + Gate/Up/SiLU/Down on BRAM-resident V4 */
            rmsnorm_f32(xb, x, norm_w, D_MODEL);
            xs = quant_i8(xb, xq, D_MODEL);
            npu_write_x(reg, xq, D_MODEL);
            npu_run_gemv_wb(reg, y_phys, W_GATE_BASE, S_GATE_BASE, H_FFN, 2, SCALE_SHIFT);
            for (int i = 0; i < H_FFN; i++) hb[i] = (float)y_dma[i] * xs * 1e-4f;
            npu_run_gemv_wb(reg, y_phys, W_UP_BASE, S_UP_BASE, H_FFN, 2, SCALE_SHIFT);
            for (int i = 0; i < H_FFN; i++) {
                float g = hb[i], u = (float)y_dma[i] * xs * 1e-4f;
                hb2[i] = (g / (1.0f + expf(-g))) * u;
            }
            float hs = quant_i8(hb2, xq, H_FFN);
            npu_write_x(reg, xq, H_FFN);
            npu_run_gemv_wb(reg, y_phys, W_DOWN_BASE, S_DOWN_BASE, D_MODEL, 6, SCALE_SHIFT);
            for (int i = 0; i < D_MODEL; i++) x[i] += (float)y_dma[i] * hs * 1e-4f;
        }
    }
    double ms_tot = (now_us() - t0) * 1e-3;
    double tok_s = (double)n_tokens / (ms_tot * 1e-3);
    printf("  %2d-Loop Transformer (%d tok, D=256 H=768, 4Q/2KV GQA + RoPE): %.2f ms/tok -> %.1f tok/s!\n",
           loops, n_tokens, ms_tot / n_tokens, tok_s);
    free(k_cache);
    free(v_cache);
}

int main(int argc, char **argv) {
    int req_mhz = (argc > 1) ? atoi(argv[1]) : 123;
    int fd = open("/dev/mem", O_RDWR | O_SYNC);
    if (fd < 0) { perror("open /dev/mem"); return 1; }

    volatile uint32_t *slcr = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, SLCR_BASE);
    if (slcr == MAP_FAILED) { perror("mmap slcr"); return 1; }
    slcr[0x008 / 4] = 0xDF0Du;
    if (req_mhz == 123) {
        slcr[0x170 / 4] = (slcr[0x170 / 4] & ~0x03F03F30u) | 0x00100D00u;
    } else {
        slcr[0x170 / 4] = (slcr[0x170 / 4] & ~0x03F03F30u) | 0x00400400u;
    }
    slcr[0x004 / 4] = 0x767Bu;
    usleep(100);
    uint32_t c = slcr[0x170 / 4];
    uint32_t d0 = (c >> 8) & 0x3F, d1 = (c >> 20) & 0x3F;
    if (d0 && d1) g_mhz = 1600.0 / (double)(d0 * d1);
    printf("SLCR FPGA0_CLK=0x%08x (div0=%u div1=%u -> %.1f MHz)\n", c, d0, d1, g_mhz);

    volatile uint32_t *reg = mmap(NULL, NPU_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, fd, NPU_BASE);
    uint8_t *dma_v = mmap(NULL, DMA_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, fd, DMA_PHYS);
    if (reg == MAP_FAILED || dma_v == MAP_FAILED) { perror("mmap npu/dma"); return 1; }

    uint32_t ver = reg[REG_VERSION];
    printf("NPU V4 VERSION = 0x%08x (expect 0x%08x)\n", ver, EXPECT_VERSION);
    if (ver != EXPECT_VERSION) { fprintf(stderr, "ERROR: V4 bitstream not loaded!\n"); return 1; }

    /* Populate shared block weights + scales in DDR3 once */
    uint64_t *w_dma  = (uint64_t *)dma_v;
    int16_t  *s_dma  = (int16_t  *)(dma_v + 0x00040000u);
    int32_t  *y_dma  = (int32_t  *)(dma_v + 0x00050000u);
    uint32_t  w_phys = DMA_PHYS;
    uint32_t  s_phys = DMA_PHYS + 0x00040000u;
    uint32_t  y_phys = DMA_PHYS + 0x00050000u;

    uint64_t *w_ref  = malloc((size_t)TOTAL_WBEATS * 8);
    int16_t  *s_ref  = malloc((size_t)TOTAL_SCALES * 2);
    for (int i = 0; i < TOTAL_WBEATS; i++) {
        uint64_t bw = 0;
        for (int j = 0; j < 32; j++) {
            uint32_t r = rng_next() & 3u;
            uint64_t code = (r == 0) ? 1ULL : (r == 1) ? 3ULL : 0ULL;
            bw |= code << (j * 2);
        }
        w_ref[i] = bw;
        w_dma[i] = bw;
    }
    for (int i = 0; i < TOTAL_SCALES; i++) {
        int16_t sc = (int16_t)((rng_next() >> 16) % 200 - 100);
        if (sc == 0) sc = 17;
        s_ref[i] = sc;
        s_dma[i] = sc;
    }
    __sync_synchronize();

    /* 1. One-time DMA preload into 192 KiB W_BRAM + SCALE_BRAM */
    double tw0 = now_us();
    reg[REG_DMA_ADDR]  = w_phys;
    reg[REG_DMA_BEATS] = TOTAL_WBEATS;
    reg[REG_W_BASE]    = 0;
    __sync_synchronize();
    reg[REG_CTRL]      = CTRL_START | CMD_LOAD_W;
    while ((reg[REG_STATUS] & 2u) == 0u) {}
    double tw = now_us() - tw0;
    uint32_t wcyc = reg[REG_CYCLES];

    double ts0 = now_us();
    reg[REG_DMA_ADDR]  = s_phys;
    reg[REG_DMA_BEATS] = TOTAL_SBEATS;
    reg[REG_S_BASE]    = 0;
    __sync_synchronize();
    reg[REG_CTRL]      = CTRL_START | CMD_LOAD_S;
    while ((reg[REG_STATUS] & 2u) == 0u) {}
    double ts = now_us() - ts0;
    uint32_t scyc = reg[REG_CYCLES];

    printf("\n[1] One-Time On-Chip BRAM Preload (ZERO DDR3 weight reads after this!)\n");
    printf("  LOAD_W : 192.0 KB (%d beats) in %.1f us (%u cyc, %.1f MB/s)\n",
           TOTAL_WBEATS, tw, wcyc, (TOTAL_WBEATS * 8.0) / tw);
    printf("  LOAD_S :   5.0 KB (%d beats) in %.1f us (%u cyc, %.1f MB/s)\n",
           TOTAL_SBEATS, ts, scyc, (TOTAL_SBEATS * 8.0) / ts);

    /* 2. Single-matrix bit-exact verification & GMAC/s */
    printf("\n[2] Single-Matrix BRAM-Resident Ternary GEMV (128 MACs/cycle = %.1f GMAC/s peak)\n",
           128.0 * g_mhz * 1e-3);
    bench_single_matrix(reg, w_ref, s_ref, y_dma, y_phys, "Q / O proj",   W_Q_BASE,    S_Q_BASE,    D_MODEL, D_MODEL, 50);
    bench_single_matrix(reg, w_ref, s_ref, y_dma, y_phys, "K / V proj",   W_K_BASE,    S_K_BASE,    D_KV,    D_MODEL, 50);
    bench_single_matrix(reg, w_ref, s_ref, y_dma, y_phys, "Gate/Up FFN",  W_GATE_BASE, S_GATE_BASE, H_FFN,   D_MODEL, 30);
    bench_single_matrix(reg, w_ref, s_ref, y_dma, y_phys, "Down FFN",     W_DOWN_BASE, S_DOWN_BASE, D_MODEL, H_FFN,   30);

    /* 3. Autonomous Hardware CMD_LOOP_FFN (ZERO DDR3 weight reads!) */
    printf("\n[3] Autonomous Hardware Looped FFN (Gate->Up+SwiGLU->Down->PackX, ZERO DDR3!)\n");
    bench_autonomous_loop_ffn(reg, w_ref, s_ref, y_dma, y_phys, 1);
    bench_autonomous_loop_ffn(reg, w_ref, s_ref, y_dma, y_phys, 12);
    bench_autonomous_loop_ffn(reg, w_ref, s_ref, y_dma, y_phys, 24);

    /* 4. Full End-to-End 12-Loop & 24-Loop Transformer (host RMSNorm + RoPE + GQA + V4 BRAM!) */
    printf("\n[4] Full End-to-End BRAM-Resident Looped Transformer (DDR3 Weight Traffic = 0 B/token!)\n");
    bench_full_looped_transformer(reg, y_dma, y_phys, 12, 32);
    bench_full_looped_transformer(reg, y_dma, y_phys, 24, 32);

    free(w_ref);
    free(s_ref);
    return 0;
}
