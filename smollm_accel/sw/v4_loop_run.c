/*
 * v4_loop_run.c — EBAZ4205 V4 BRAM-Resident 1.58-bit Looped Transformer Inference Engine
 *
 * Host x86_64 build:
 *   gcc -O3 -DHOST_CPU_ONLY -std=c99 -Wall -Wextra v4_loop_run.c -o /tmp/v4_loop_run_host -lm
 *
 * EBAZ4205 ARMv7 + V4 FPGA build:
 *   gcc -O3 -mcpu=cortex-a9 -mfpu=neon -mfloat-abi=hard -ffast-math -std=c99 -Wall v4_loop_run.c -o v4_loop_run -lm
 *
 * Features:
 *   - Loads T4B1 model (~495 KB) + STOK tokenizer (~16 KB)
 *   - One-time DMA preload of 192 KiB W_BRAM + 5 KiB SCALE_BRAM -> ZERO DDR3 weight reads/loop!
 *   - Double-buffered WB DMA (wb0/wb1) with CPU/FPGA overlap across Q->K->V and Gate->Up!
 *   - Full ARM NEON kernels: fast_exp4_neon + fast_rcp4_neon SwiGLU, fused dequant+add,
 *     fused up*silu+int8 quant, NEON RMSNorm, NEON RoPE, NEON GQA, NEON INT8 lm_head!
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <ctype.h>
#include <math.h>
#include <time.h>
#include <pthread.h>

#ifndef HOST_CPU_ONLY
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#endif

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#define NPU_BASE        0x43C00000UL
#define NPU_SIZE        0x00010000UL
#define SLCR_BASE       0xF8000000UL
#define DMA_PHYS        0x0A000000UL
#define DMA_SIZE        (1024u * 1024u)

#define DMA_W_OFF       0x00000000u
#define DMA_S_OFF       0x00040000u
#define DMA_WB0_OFF     0x00050000u
#define DMA_WB1_OFF     0x00060000u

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
#define REG_CYCLES      (0x30 / 4)
#define X_MEM           (0x4000 / 4)

#define CMD_GEMV        (0u << 2)
#define CMD_LOAD_W      (1u << 2)
#define CMD_LOAD_S      (2u << 2)
#define CTRL_START      (1u << 0)
#define CTRL_WB         (1u << 4)
#define EXPECT_VERSION  0x54340400u

/* Exact V4 W_BRAM / SCALE_BRAM layout */
#define W_Q_BASE        0
#define W_K_BASE        512
#define W_V_BASE        768
#define W_O_BASE        1024
#define W_GATE_BASE     1536
#define W_UP_BASE       3072
#define W_DOWN_BASE     4608

#define S_Q_BASE        0
#define S_K_BASE        256
#define S_V_BASE        384
#define S_O_BASE        512
#define S_GATE_BASE     768
#define S_UP_BASE       1536
#define S_DOWN_BASE     2304

#define MAX_SEQ         256
#define SLIDE_SINK      4
#define SLIDE_SHIFT     64
#define MERGE_EMPTY     0xFFFFFFFFFFFFFFFFULL

/* ------------------------------------------------------------------------- */
/* Timing & PRNG                                                             */
/* ------------------------------------------------------------------------- */
static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint64_t rng_state = 0x9E3779B97F4A7C15ULL;
static uint32_t rng_u32(void) {
    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    return (uint32_t)((rng_state * 2685821657736338717ULL) >> 32);
}
static float rng_f32(void) {
    return (float)(rng_u32() >> 8) / 16777216.0f;
}

/* ------------------------------------------------------------------------- */
/* T4B1 Model Header (64 bytes)                                              */
/* ------------------------------------------------------------------------- */
typedef struct {
    char     magic[4];
    uint32_t version;
    uint32_t dim;
    uint32_t d_kv;
    uint32_t hidden;
    uint32_t n_loops;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t vocab_size;
    float    rope_theta;
    float    rms_eps;
    uint32_t scale_shift;
    uint32_t scale_q_bits;
    uint32_t w_bytes;
    uint32_t s_bytes;
    uint16_t flags;
    uint16_t lora_rank;
} T4BHeader;

/* ------------------------------------------------------------------------- */
/* STOK BPE Tokenizer                                                        */
/* ------------------------------------------------------------------------- */
typedef struct {
    uint64_t key;
    uint32_t rank;
    uint32_t merged_id;
} MergeEntry;

typedef struct {
    uint32_t    vocab_size;
    uint32_t    num_merges;
    uint32_t    ht_mask;
    uint32_t    byte_to_id[256];
    uint8_t   **tok_str;
    uint16_t   *tok_len;
    MergeEntry *ht;
} Tokenizer;

static inline uint32_t hash_u64(uint64_t k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return (uint32_t)k;
}

static bool load_tokenizer(Tokenizer *t, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return false; }

    char magic[4];
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "STOK", 4) != 0) {
        fprintf(stderr, "Invalid tokenizer magic in %s\n", path);
        fclose(f); return false;
    }
    if (fread(&t->vocab_size, 4, 1, f) != 1 || fread(&t->num_merges, 4, 1, f) != 1) {
        fclose(f); return false;
    }
    if (fread(t->byte_to_id, 4, 256, f) != 256) {
        fclose(f); return false;
    }

    t->tok_str = calloc(t->vocab_size, sizeof(uint8_t *));
    t->tok_len = calloc(t->vocab_size, sizeof(uint16_t));
    if (!t->tok_str || !t->tok_len) { fclose(f); return false; }

    for (uint32_t i = 0; i < t->vocab_size; i++) {
        uint16_t len = 0;
        if (fread(&len, 2, 1, f) != 1) { fclose(f); return false; }
        t->tok_len[i] = len;
        t->tok_str[i] = malloc(len + 1);
        if (!t->tok_str[i]) { fclose(f); return false; }
        if (len > 0 && fread(t->tok_str[i], 1, len, f) != len) { fclose(f); return false; }
        t->tok_str[i][len] = '\0';
    }

    uint32_t ht_size = 64u;
    while (ht_size < t->num_merges * 2u + 16u) ht_size <<= 1;
    t->ht_mask = ht_size - 1u;
    t->ht = malloc(ht_size * sizeof(MergeEntry));
    if (!t->ht) { fclose(f); return false; }
    for (uint32_t i = 0; i < ht_size; i++) t->ht[i].key = MERGE_EMPTY;

    for (uint32_t r = 0; r < t->num_merges; r++) {
        uint32_t pair[3];
        if (fread(pair, 4, 3, f) != 3) { fclose(f); return false; }
        uint64_t key = ((uint64_t)pair[0] << 32) | (uint64_t)pair[1];
        uint32_t idx = hash_u64(key) & t->ht_mask;
        while (t->ht[idx].key != MERGE_EMPTY && t->ht[idx].key != key) {
            idx = (idx + 1u) & t->ht_mask;
        }
        if (t->ht[idx].key == MERGE_EMPTY) {
            t->ht[idx].key = key;
            t->ht[idx].rank = r;
            t->ht[idx].merged_id = pair[2];
        }
    }
    fclose(f);
    return true;
}

static void free_tokenizer(Tokenizer *t) {
    if (t->tok_str) {
        for (uint32_t i = 0; i < t->vocab_size; i++) free(t->tok_str[i]);
        free(t->tok_str);
    }
    free(t->tok_len);
    free(t->ht);
}

static bool lookup_merge(const Tokenizer *t, uint32_t l, uint32_t r, uint32_t *rank_out, uint32_t *merged_out) {
    uint64_t key = ((uint64_t)l << 32) | (uint64_t)r;
    uint32_t idx = hash_u64(key) & t->ht_mask;
    while (t->ht[idx].key != MERGE_EMPTY) {
        if (t->ht[idx].key == key) {
            *rank_out = t->ht[idx].rank;
            *merged_out = t->ht[idx].merged_id;
            return true;
        }
        idx = (idx + 1u) & t->ht_mask;
    }
    return false;
}

static inline bool is_ascii_letter(unsigned char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }
static inline bool is_ascii_digit(unsigned char c)  { return (c >= '0' && c <= '9'); }
static inline bool is_ws(unsigned char c)           { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f'; }

static int encode_chunk(const Tokenizer *t, const unsigned char *s, int len, int *out, int max_out) {
    if (len <= 0) return 0;
    int buf[256];
    int n = 0;
    if (len > 256) {
        for (int i = 0; i < len && i < max_out; i++) out[i] = (int)t->byte_to_id[s[i]];
        return (len < max_out) ? len : max_out;
    }
    for (int i = 0; i < len; i++) buf[n++] = (int)t->byte_to_id[s[i]];

    while (n >= 2) {
        uint32_t best_rank = 0xFFFFFFFFu, best_merged = 0;
        int best_pos = -1;
        for (int i = 0; i < n - 1; i++) {
            uint32_t rk, mg;
            if (lookup_merge(t, (uint32_t)buf[i], (uint32_t)buf[i + 1], &rk, &mg)) {
                if (rk < best_rank) { best_rank = rk; best_merged = mg; best_pos = i; }
            }
        }
        if (best_pos < 0) break;
        buf[best_pos] = (int)best_merged;
        for (int i = best_pos + 1; i < n - 1; i++) buf[i] = buf[i + 1];
        n--;
    }
    int k = (n < max_out) ? n : max_out;
    for (int i = 0; i < k; i++) out[i] = buf[i];
    return k;
}

static int encode_text(const Tokenizer *t, const char *text, int *out, int max_out) {
    const unsigned char *s = (const unsigned char *)text;
    int len = (int)strlen(text);
    int i = 0, n_out = 0;
    while (i < len && n_out < max_out) {
        unsigned char c = s[i];
        if (c == '\'' && i + 1 < len) {
            unsigned char n1 = (unsigned char)tolower(s[i + 1]);
            unsigned char n2 = (i + 2 < len) ? (unsigned char)tolower(s[i + 2]) : 0;
            if (n1 == 's' || n1 == 't' || n1 == 'm' || n1 == 'd') {
                n_out += encode_chunk(t, s + i, 2, out + n_out, max_out - n_out);
                i += 2; continue;
            }
            if ((n1 == 'r' && n2 == 'e') || (n1 == 'v' && n2 == 'e') || (n1 == 'l' && n2 == 'l')) {
                n_out += encode_chunk(t, s + i, 3, out + n_out, max_out - n_out);
                i += 3; continue;
            }
        }
        if (c == ' ' && i + 1 < len && is_ascii_letter(s[i + 1])) {
            int j = i + 2;
            while (j < len && is_ascii_letter(s[j])) j++;
            n_out += encode_chunk(t, s + i, j - i, out + n_out, max_out - n_out);
            i = j; continue;
        }
        if (is_ascii_letter(c)) {
            int j = i + 1;
            while (j < len && is_ascii_letter(s[j])) j++;
            n_out += encode_chunk(t, s + i, j - i, out + n_out, max_out - n_out);
            i = j; continue;
        }
        if (c == ' ' && i + 1 < len && is_ascii_digit(s[i + 1])) {
            n_out += encode_chunk(t, s + i, 2, out + n_out, max_out - n_out);
            i += 2; continue;
        }
        if (is_ascii_digit(c)) {
            n_out += encode_chunk(t, s + i, 1, out + n_out, max_out - n_out);
            i += 1; continue;
        }
        if (c == ' ' && i + 1 < len && !is_ws(s[i + 1]) && !is_ascii_letter(s[i + 1]) && !is_ascii_digit(s[i + 1])) {
            int j = i + 2;
            while (j < len && !is_ws(s[j]) && !is_ascii_letter(s[j]) && !is_ascii_digit(s[j])) j++;
            n_out += encode_chunk(t, s + i, j - i, out + n_out, max_out - n_out);
            i = j; continue;
        }
        if (!is_ws(c)) {
            int j = i + 1;
            while (j < len && !is_ws(s[j]) && !is_ascii_letter(s[j]) && !is_ascii_digit(s[j])) j++;
            n_out += encode_chunk(t, s + i, j - i, out + n_out, max_out - n_out);
            i = j; continue;
        }
        int j = i + 1;
        while (j < len && is_ws(s[j])) j++;
        if (j < len && s[j - 1] == ' ' && j - i > 1) {
            n_out += encode_chunk(t, s + i, j - 1 - i, out + n_out, max_out - n_out);
            i = j - 1;
        } else {
            n_out += encode_chunk(t, s + i, j - i, out + n_out, max_out - n_out);
            i = j;
        }
    }
    return n_out;
}

/* ------------------------------------------------------------------------- */
/* ARM NEON Kernels (with exact scalar fallbacks for host x86_64)            */
/* ------------------------------------------------------------------------- */
#if defined(__ARM_NEON)
static inline float32x4_t fast_exp4_neon(float32x4_t x) {
    x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(88.0f)), vdupq_n_f32(-88.0f));
    float32x4_t fx = vmulq_f32(x, vdupq_n_f32(1.4426950408889634f));
    float32x4_t t  = vaddq_f32(fx, vdupq_n_f32(0.5f));
    int32x4_t   n  = vcvtq_s32_f32(t);
    float32x4_t nf = vcvtq_f32_s32(n);
    n  = vaddq_s32(n, vreinterpretq_s32_u32(vcgtq_f32(nf, t)));
    nf = vcvtq_f32_s32(n);
    float32x4_t f = vsubq_f32(fx, nf);
    float32x4_t p = vdupq_n_f32(0.00133335581f);
    p = vmlaq_f32(vdupq_n_f32(0.00961812911f), p, f);
    p = vmlaq_f32(vdupq_n_f32(0.05550410866f), p, f);
    p = vmlaq_f32(vdupq_n_f32(0.24022650696f), p, f);
    p = vmlaq_f32(vdupq_n_f32(0.69314718056f), p, f);
    p = vmlaq_f32(vdupq_n_f32(1.0f),           p, f);
    int32x4_t pow2n = vshlq_n_s32(vaddq_s32(n, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(pow2n));
}

static inline float32x4_t fast_rcp4_neon(float32x4_t x) {
    float32x4_t r = vrecpeq_f32(x);
    r = vmulq_f32(r, vrecpsq_f32(x, r));
    r = vmulq_f32(r, vrecpsq_f32(x, r));
    return r;
}

static inline float hmax_f32_neon(float32x4_t v) {
    float32x2_t m = vpmax_f32(vget_low_f32(v), vget_high_f32(v));
    m = vpmax_f32(m, m);
    return vget_lane_f32(m, 0);
}
#endif

static inline void vadd_f32_inplace(float *dst, const float *src, int n) {
#if defined(__ARM_NEON)
    int i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
    for (; i < n; i++) dst[i] += src[i];
#else
    for (int i = 0; i < n; i++) dst[i] += src[i];
#endif
}

static void rmsnorm_neon(float *out, const float *x, const float *w, int n, float eps) {
#if defined(__ARM_NEON)
    float32x4_t acc = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t v = vld1q_f32(x + i);
        acc = vmlaq_f32(acc, v, v);
    }
    float32x2_t s2 = vadd_f32(vget_low_f32(acc), vget_high_f32(acc));
    float ss = vget_lane_f32(vpadd_f32(s2, s2), 0);
    for (; i < n; i++) ss += x[i] * x[i];
    float32x4_t vss = vdupq_n_f32(1.0f / sqrtf(ss / (float)n + eps));
    i = 0;
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(out + i, vmulq_f32(vld1q_f32(w + i), vmulq_f32(vld1q_f32(x + i), vss)));
    }
    for (; i < n; i++) out[i] = w[i] * ((1.0f / sqrtf(ss / (float)n + eps)) * x[i]);
#else
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    ss = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; i++) out[i] = w[i] * (ss * x[i]);
#endif
}

static float quantize_act_i8(const float *x, int8_t *xq, int n) {
#if defined(__ARM_NEON)
    float32x4_t vmx = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 4 <= n; i += 4) vmx = vmaxq_f32(vmx, vabsq_f32(vld1q_f32(x + i)));
    float amax = hmax_f32_neon(vmx);
    for (; i < n; i++) { float a = fabsf(x[i]); if (a > amax) amax = a; }
    float scale = (amax > 1e-5f) ? (amax / 127.0f) : (1e-5f / 127.0f);
    float inv = 1.0f / scale;
    float32x4_t vinv  = vdupq_n_f32(inv);
    float32x4_t vhalf = vdupq_n_f32(0.5f);
    int32x4_t   vlo   = vdupq_n_s32(-127);
    int32x4_t   vhi   = vdupq_n_s32(127);
    const uint32x4_t smask = vdupq_n_u32(0x80000000u);
    i = 0;
    for (; i + 8 <= n; i += 8) {
        float32x4_t a0 = vmulq_f32(vld1q_f32(x + i),     vinv);
        float32x4_t a1 = vmulq_f32(vld1q_f32(x + i + 4), vinv);
        float32x4_t r0 = vaddq_f32(a0, vreinterpretq_f32_u32(vorrq_u32(vandq_u32(vreinterpretq_u32_f32(a0), smask), vreinterpretq_u32_f32(vhalf))));
        float32x4_t r1 = vaddq_f32(a1, vreinterpretq_f32_u32(vorrq_u32(vandq_u32(vreinterpretq_u32_f32(a1), smask), vreinterpretq_u32_f32(vhalf))));
        int32x4_t q0 = vmaxq_s32(vminq_s32(vcvtq_s32_f32(r0), vhi), vlo);
        int32x4_t q1 = vmaxq_s32(vminq_s32(vcvtq_s32_f32(r1), vhi), vlo);
        vst1_s8(xq + i, vqmovn_s16(vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1))));
    }
    for (; i < n; i++) {
        int v = (int)lrintf(x[i] * inv);
        xq[i] = (int8_t)((v > 127) ? 127 : (v < -127) ? -127 : v);
    }
    return scale;
#else
    float amax = 0.0f;
    for (int i = 0; i < n; i++) { float a = fabsf(x[i]); if (a > amax) amax = a; }
    float scale = (amax > 1e-5f) ? (amax / 127.0f) : (1e-5f / 127.0f);
    float inv = 1.0f / scale;
    for (int i = 0; i < n; i++) {
        int v = (int)lrintf(x[i] * inv);
        xq[i] = (int8_t)((v > 127) ? 127 : (v < -127) ? -127 : v);
    }
    return scale;
#endif
}

static inline void dequant_i32_to_f32(const int32_t *src, float *dst, int n, float deq) {
#if defined(__ARM_NEON)
    float32x4_t vd = vdupq_n_f32(deq);
    int i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(dst + i, vmulq_f32(vcvtq_f32_s32(vld1q_s32(src + i)), vd));
    for (; i < n; i++) dst[i] = (float)src[i] * deq;
#else
    for (int i = 0; i < n; i++) dst[i] = (float)src[i] * deq;
#endif
}

#ifndef HOST_CPU_ONLY
static inline void dequant_add_i32_to_f32(const int32_t *src, float *acc, int n, float deq) {
#if defined(__ARM_NEON)
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(acc + i, vmlaq_n_f32(vld1q_f32(acc + i), vcvtq_f32_s32(vld1q_s32(src + i)), deq));
    }
    for (; i < n; i++) acc[i] += (float)src[i] * deq;
#else
    for (int i = 0; i < n; i++) acc[i] += (float)src[i] * deq;
#endif
}

static inline void dequant_silu_i32_to_f32(const int32_t *gate_i32, float *dst, int n, float deq) {
#if defined(__ARM_NEON)
    float32x4_t vd  = vdupq_n_f32(deq);
    float32x4_t one = vdupq_n_f32(1.0f);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t g = vmulq_f32(vcvtq_f32_s32(vld1q_s32(gate_i32 + i)), vd);
        float32x4_t e = fast_exp4_neon(vnegq_f32(g));
        vst1q_f32(dst + i, vmulq_f32(g, fast_rcp4_neon(vaddq_f32(one, e))));
    }
    for (; i < n; i++) { float g = (float)gate_i32[i] * deq; dst[i] = g / (1.0f + expf(-g)); }
#else
    for (int i = 0; i < n; i++) { float g = (float)gate_i32[i] * deq; dst[i] = g / (1.0f + expf(-g)); }
#endif
}

static inline float fused_up_mul_quant(const int32_t *up_i32, const float *silu_gate,
                                       float *hb, int8_t *xq, int n, float deq) {
#if defined(__ARM_NEON)
    float32x4_t vd  = vdupq_n_f32(deq);
    float32x4_t vmx = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t h = vmulq_f32(vld1q_f32(silu_gate + i), vmulq_f32(vcvtq_f32_s32(vld1q_s32(up_i32 + i)), vd));
        vst1q_f32(hb + i, h);
        vmx = vmaxq_f32(vmx, vabsq_f32(h));
    }
    float amax = hmax_f32_neon(vmx);
    for (; i < n; i++) { float h = silu_gate[i] * ((float)up_i32[i] * deq); hb[i] = h; float a = fabsf(h); if (a > amax) amax = a; }
    float scale = (amax > 1e-5f) ? (amax / 127.0f) : (1e-5f / 127.0f);
    float inv = 1.0f / scale;
    float32x4_t vinv  = vdupq_n_f32(inv);
    float32x4_t vhalf = vdupq_n_f32(0.5f);
    int32x4_t   vlo   = vdupq_n_s32(-127);
    int32x4_t   vhi   = vdupq_n_s32(127);
    const uint32x4_t smask = vdupq_n_u32(0x80000000u);
    i = 0;
    for (; i + 8 <= n; i += 8) {
        float32x4_t a0 = vmulq_f32(vld1q_f32(hb + i),     vinv);
        float32x4_t a1 = vmulq_f32(vld1q_f32(hb + i + 4), vinv);
        float32x4_t r0 = vaddq_f32(a0, vreinterpretq_f32_u32(vorrq_u32(vandq_u32(vreinterpretq_u32_f32(a0), smask), vreinterpretq_u32_f32(vhalf))));
        float32x4_t r1 = vaddq_f32(a1, vreinterpretq_f32_u32(vorrq_u32(vandq_u32(vreinterpretq_u32_f32(a1), smask), vreinterpretq_u32_f32(vhalf))));
        int32x4_t q0 = vmaxq_s32(vminq_s32(vcvtq_s32_f32(r0), vhi), vlo);
        int32x4_t q1 = vmaxq_s32(vminq_s32(vcvtq_s32_f32(r1), vhi), vlo);
        vst1_s8(xq + i, vqmovn_s16(vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1))));
    }
    for (; i < n; i++) {
        int v = (int)lrintf(hb[i] * inv);
        xq[i] = (int8_t)((v > 127) ? 127 : (v < -127) ? -127 : v);
    }
    return scale;
#else
    for (int i = 0; i < n; i++) hb[i] = silu_gate[i] * ((float)up_i32[i] * deq);
    return quantize_act_i8(hb, xq, n);
#endif
}
#endif

static inline float dot_f32(const float *a, const float *b, int n) {
#if defined(__ARM_NEON)
    float32x4_t acc = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 4 <= n; i += 4) acc = vmlaq_f32(acc, vld1q_f32(a + i), vld1q_f32(b + i));
    float32x2_t s = vadd_f32(vget_low_f32(acc), vget_high_f32(acc));
    float res = vget_lane_f32(vpadd_f32(s, s), 0);
    for (; i < n; i++) res += a[i] * b[i];
    return res;
#else
    float res = 0.0f;
    for (int i = 0; i < n; i++) res += a[i] * b[i];
    return res;
#endif
}

static inline void saxpy_f32(float *dst, const float *src, float a, int n) {
#if defined(__ARM_NEON)
    int i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(dst + i, vmlaq_n_f32(vld1q_f32(dst + i), vld1q_f32(src + i), a));
    for (; i < n; i++) dst[i] += a * src[i];
#else
    for (int i = 0; i < n; i++) dst[i] += a * src[i];
#endif
}

static inline void vcopy_scale_f32(float *dst, const float *src, float a, int n) {
#if defined(__ARM_NEON)
    int i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(dst + i, vmulq_n_f32(vld1q_f32(src + i), a));
    for (; i < n; i++) dst[i] = a * src[i];
#else
    for (int i = 0; i < n; i++) dst[i] = a * src[i];
#endif
}

static inline void vavg2_f32(float *dst, const float *a, const float *b, int n) {
#if defined(__ARM_NEON)
    float32x4_t half = vdupq_n_f32(0.5f);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(dst + i, vmulq_f32(vaddq_f32(vld1q_f32(a + i), vld1q_f32(b + i)), half));
    }
    for (; i < n; i++) dst[i] = 0.5f * (a[i] + b[i]);
#else
    for (int i = 0; i < n; i++) dst[i] = 0.5f * (a[i] + b[i]);
#endif
}

static inline void dequant_i8_to_f32(const int8_t *src, float *dst, int n, float sc) {
#if defined(__ARM_NEON)
    float32x4_t vs = vdupq_n_f32(sc);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        int16x8_t s16 = vmovl_s8(vld1_s8(src + i));
        vst1q_f32(dst + i,     vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16))),  vs));
        vst1q_f32(dst + i + 4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s16))), vs));
    }
    for (; i < n; i++) dst[i] = (float)src[i] * sc;
#else
    for (int i = 0; i < n; i++) dst[i] = (float)src[i] * sc;
#endif
}

static inline void mg_gate_fuse_neon(float *dst, const float *skip, const float *gate, const float *up, int n) {
#if defined(__ARM_NEON)
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(dst + i, vmlaq_f32(vld1q_f32(skip + i), vld1q_f32(gate + i), vld1q_f32(up + i)));
    }
    for (; i < n; i++) dst[i] = skip[i] + gate[i] * up[i];
#else
    for (int i = 0; i < n; i++) dst[i] = skip[i] + gate[i] * up[i];
#endif
}

#ifndef HOST_CPU_ONLY
static inline void dequant_add_silu_i32_to_f32(const int32_t *gate_i32, const float *lora_g,
                                               float *dst, int n, float deq) {
#if defined(__ARM_NEON)
    float32x4_t vd  = vdupq_n_f32(deq);
    float32x4_t one = vdupq_n_f32(1.0f);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t g = vmlaq_f32(vld1q_f32(lora_g + i), vcvtq_f32_s32(vld1q_s32(gate_i32 + i)), vd);
        float32x4_t e = fast_exp4_neon(vnegq_f32(g));
        vst1q_f32(dst + i, vmulq_f32(g, fast_rcp4_neon(vaddq_f32(one, e))));
    }
    for (; i < n; i++) {
        float g = (float)gate_i32[i] * deq + lora_g[i];
        dst[i] = g / (1.0f + expf(-g));
    }
#else
    for (int i = 0; i < n; i++) {
        float g = (float)gate_i32[i] * deq + lora_g[i];
        dst[i] = g / (1.0f + expf(-g));
    }
#endif
}

static inline void dequant_lora_film_add_neon(const int32_t *wb_i32, const float *lora_out,
                                              const float *film_s, const float *film_b,
                                              float *x_acc, int n, float deq) {
#if defined(__ARM_NEON)
    float32x4_t vd = vdupq_n_f32(deq);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t v  = vmlaq_f32(vld1q_f32(lora_out + i), vcvtq_f32_s32(vld1q_s32(wb_i32 + i)), vd);
        float32x4_t fx = vmlaq_f32(vld1q_f32(film_b + i), v, vld1q_f32(film_s + i));
        vst1q_f32(x_acc + i, vaddq_f32(vld1q_f32(x_acc + i), fx));
    }
    for (; i < n; i++) {
        float v = (float)wb_i32[i] * deq + lora_out[i];
        x_acc[i] += v * film_s[i] + film_b[i];
    }
#else
    for (int i = 0; i < n; i++) {
        float v = (float)wb_i32[i] * deq + lora_out[i];
        x_acc[i] += v * film_s[i] + film_b[i];
    }
#endif
}
#endif

/* 4-row unrolled NEON INT8 GEMV: loads xq once per 4 rows, prefetches ahead */
static void gemv_i8_range(const int8_t *W, const float *scales, const int8_t *xq,
                          int D, int r_start, int r_end, float x_sc,
                          bool greedy_fast, float *logits, int *best_id_out, float *best_val_out) {
    int best_id = r_start;
    float best_val = -1e30f;
    int r = r_start;
    for (; r + 4 <= r_end; r += 4) {
        const int8_t *w0 = W + (size_t)(r + 0) * D;
        const int8_t *w1 = W + (size_t)(r + 1) * D;
        const int8_t *w2 = W + (size_t)(r + 2) * D;
        const int8_t *w3 = W + (size_t)(r + 3) * D;
#if defined(__ARM_NEON)
        int32x4_t a0 = vdupq_n_s32(0);
        int32x4_t a1 = vdupq_n_s32(0);
        int32x4_t a2 = vdupq_n_s32(0);
        int32x4_t a3 = vdupq_n_s32(0);
        int i = 0;
        for (; i + 16 <= D; i += 16) {
            __builtin_prefetch(w0 + i + 64, 0, 1);
            __builtin_prefetch(w1 + i + 64, 0, 1);
            __builtin_prefetch(w2 + i + 64, 0, 1);
            __builtin_prefetch(w3 + i + 64, 0, 1);
            int8x16_t vx = vld1q_s8(xq + i);
            int8x8_t xl = vget_low_s8(vx);
            int8x8_t xh = vget_high_s8(vx);
            int8x16_t v0 = vld1q_s8(w0 + i);
            int8x16_t v1 = vld1q_s8(w1 + i);
            int8x16_t v2 = vld1q_s8(w2 + i);
            int8x16_t v3 = vld1q_s8(w3 + i);
            a0 = vpadalq_s16(a0, vmull_s8(vget_low_s8(v0), xl));
            a0 = vpadalq_s16(a0, vmull_s8(vget_high_s8(v0), xh));
            a1 = vpadalq_s16(a1, vmull_s8(vget_low_s8(v1), xl));
            a1 = vpadalq_s16(a1, vmull_s8(vget_high_s8(v1), xh));
            a2 = vpadalq_s16(a2, vmull_s8(vget_low_s8(v2), xl));
            a2 = vpadalq_s16(a2, vmull_s8(vget_high_s8(v2), xh));
            a3 = vpadalq_s16(a3, vmull_s8(vget_low_s8(v3), xl));
            a3 = vpadalq_s16(a3, vmull_s8(vget_high_s8(v3), xh));
        }
        int32x2_t p0 = vadd_s32(vget_low_s32(a0), vget_high_s32(a0));
        int32x2_t p1 = vadd_s32(vget_low_s32(a1), vget_high_s32(a1));
        int32x2_t p2 = vadd_s32(vget_low_s32(a2), vget_high_s32(a2));
        int32x2_t p3 = vadd_s32(vget_low_s32(a3), vget_high_s32(a3));
        int32_t d0 = vget_lane_s32(vpadd_s32(p0, p0), 0);
        int32_t d1 = vget_lane_s32(vpadd_s32(p1, p1), 0);
        int32_t d2 = vget_lane_s32(vpadd_s32(p2, p2), 0);
        int32_t d3 = vget_lane_s32(vpadd_s32(p3, p3), 0);
        for (; i < D; i++) {
            int32_t xv = (int32_t)xq[i];
            d0 += (int32_t)w0[i] * xv;
            d1 += (int32_t)w1[i] * xv;
            d2 += (int32_t)w2[i] * xv;
            d3 += (int32_t)w3[i] * xv;
        }
#else
        int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        for (int i = 0; i < D; i++) {
            int32_t xv = (int32_t)xq[i];
            d0 += (int32_t)w0[i] * xv;
            d1 += (int32_t)w1[i] * xv;
            d2 += (int32_t)w2[i] * xv;
            d3 += (int32_t)w3[i] * xv;
        }
#endif
        float y0 = (float)d0 * (scales[r + 0] * x_sc);
        float y1 = (float)d1 * (scales[r + 1] * x_sc);
        float y2 = (float)d2 * (scales[r + 2] * x_sc);
        float y3 = (float)d3 * (scales[r + 3] * x_sc);
        if (greedy_fast) {
            if (y0 > best_val) { best_val = y0; best_id = r + 0; }
            if (y1 > best_val) { best_val = y1; best_id = r + 1; }
            if (y2 > best_val) { best_val = y2; best_id = r + 2; }
            if (y3 > best_val) { best_val = y3; best_id = r + 3; }
        } else {
            logits[r + 0] = y0;
            logits[r + 1] = y1;
            logits[r + 2] = y2;
            logits[r + 3] = y3;
        }
    }
    for (; r < r_end; r++) {
        const int8_t *wr = W + (size_t)r * D;
        int32_t acc = 0;
        for (int i = 0; i < D; i++) acc += (int32_t)wr[i] * (int32_t)xq[i];
        float yr = (float)acc * (scales[r] * x_sc);
        if (greedy_fast) {
            if (yr > best_val) { best_val = yr; best_id = r; }
        } else {
            logits[r] = yr;
        }
    }
    if (greedy_fast && best_id_out && best_val_out) {
        *best_id_out = best_id;
        *best_val_out = best_val;
    }
}

static inline int32_t dot_i8(const int8_t *a, const int8_t *b, int n) {
#if defined(__ARM_NEON)
    int32x4_t acc = vdupq_n_s32(0);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        int8x16_t va = vld1q_s8(a + i);
        int8x16_t vb = vld1q_s8(b + i);
        acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(va),  vget_low_s8(vb)));
        acc = vpadalq_s16(acc, vmull_s8(vget_high_s8(va), vget_high_s8(vb)));
    }
    int32x2_t s = vadd_s32(vget_low_s32(acc), vget_high_s32(acc));
    int32_t res = vget_lane_s32(vpadd_s32(s, s), 0);
    for (; i < n; i++) res += (int32_t)a[i] * (int32_t)b[i];
    return res;
#else
    int32_t res = 0;
    for (int i = 0; i < n; i++) res += (int32_t)a[i] * (int32_t)b[i];
    return res;
#endif
}

static inline void apply_rope_heads(float *vec, int n_heads, int hd, const float *ct, const float *st) {
    int half = hd / 2;
    for (int h = 0; h < n_heads; h++) {
        float *vh = vec + h * hd;
#if defined(__ARM_NEON)
        int i = 0;
        for (; i + 4 <= half; i += 4) {
            float32x4_t x0 = vld1q_f32(vh + i);
            float32x4_t x1 = vld1q_f32(vh + i + half);
            float32x4_t c  = vld1q_f32(ct + i);
            float32x4_t s  = vld1q_f32(st + i);
            vst1q_f32(vh + i,        vmlsq_f32(vmulq_f32(x0, c), x1, s));
            vst1q_f32(vh + i + half, vmlaq_f32(vmulq_f32(x0, s), x1, c));
        }
        for (; i < half; i++) {
            float x0 = vh[i], x1 = vh[i + half];
            vh[i]        = x0 * ct[i] - x1 * st[i];
            vh[i + half] = x0 * st[i] + x1 * ct[i];
        }
#else
        for (int i = 0; i < half; i++) {
            float x0 = vh[i], x1 = vh[i + half];
            vh[i]        = x0 * ct[i] - x1 * st[i];
            vh[i + half] = x0 * st[i] + x1 * ct[i];
        }
#endif
    }
}

static inline void matvec_f32(const float *W, const float *x, float *y, int out_f, int in_f) {
    for (int r = 0; r < out_f; r++) y[r] = dot_f32(W + (size_t)r * in_f, x, in_f);
}

/* Transpose B [L, out_f, R] -> BT [L, R, out_f] for pure NEON saxpy passes */
static float *transpose_lora_b(const float *B, size_t L, size_t out_f, size_t R) {
    float *BT = malloc(L * R * out_f * sizeof(float));
    if (!BT) return NULL;
    for (size_t l = 0; l < L; l++) {
        const float *src = B + l * out_f * R;
        float *dst = BT + l * R * out_f;
        for (size_t o = 0; o < out_f; o++) {
            for (size_t k = 0; k < R; k++) dst[k * out_f + o] = src[o * R + k];
        }
    }
    return BT;
}

static bool quantize_matrix_rows_i8(const float *W, int out_f, int in_f, int8_t **out_q, float **out_sc) {
    int8_t *q = malloc((size_t)out_f * (size_t)in_f);
    float *sc = malloc((size_t)out_f * sizeof(float));
    if (!q || !sc) { free(q); free(sc); return false; }
    for (int r = 0; r < out_f; r++) {
        sc[r] = quantize_act_i8(W + (size_t)r * in_f, q + (size_t)r * in_f, in_f);
    }
    *out_q = q;
    *out_sc = sc;
    return true;
}

static inline void lora_compute_t(const float *x, const float *A, const float *BT,
                                  float *tmp, float *y, int in_f, int out_f, int rank, bool accumulate) {
    for (int k = 0; k < rank; k++) tmp[k] = dot_f32(A + (size_t)k * in_f, x, in_f);
    if (rank <= 0) {
        if (!accumulate) memset(y, 0, (size_t)out_f * sizeof(float));
        return;
    }
    if (accumulate) {
        saxpy_f32(y, BT, tmp[0], out_f);
    } else {
        vcopy_scale_f32(y, BT, tmp[0], out_f);
    }
    for (int k = 1; k < rank; k++) saxpy_f32(y, BT + (size_t)k * out_f, tmp[k], out_f);
}

static void softmax_f32(float *x, int n) {
#if defined(__ARM_NEON)
    float32x4_t vmx = vdupq_n_f32(x[0]);
    int i = 0;
    for (; i + 4 <= n; i += 4) vmx = vmaxq_f32(vmx, vld1q_f32(x + i));
    float mx = hmax_f32_neon(vmx);
    for (; i < n; i++) if (x[i] > mx) mx = x[i];
    vmx = vdupq_n_f32(mx);
    float32x4_t vsum = vdupq_n_f32(0.0f);
    i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t e = fast_exp4_neon(vsubq_f32(vld1q_f32(x + i), vmx));
        vst1q_f32(x + i, e);
        vsum = vaddq_f32(vsum, e);
    }
    float32x2_t s2 = vadd_f32(vget_low_f32(vsum), vget_high_f32(vsum));
    float sum = vget_lane_f32(vpadd_f32(s2, s2), 0);
    for (; i < n; i++) { float e = expf(x[i] - mx); x[i] = e; sum += e; }
    float inv = 1.0f / sum;
    float32x4_t vinv = vdupq_n_f32(inv);
    i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), vinv));
    for (; i < n; i++) x[i] *= inv;
#else
    float mx = x[0];
    for (int i = 1; i < n; i++) if (x[i] > mx) mx = x[i];
    float sum = 0.0f;
    for (int i = 0; i < n; i++) { x[i] = expf(x[i] - mx); sum += x[i]; }
    float inv = 1.0f / sum;
    for (int i = 0; i < n; i++) x[i] *= inv;
#endif
}

/* Paired-head dot_i8: loads shared key vector kt ONCE for two query heads (q0, q1) */
static inline void dot_i8_pair(const int8_t *q0, const int8_t *q1, const int8_t *kt,
                               int hd, int32_t *out0, int32_t *out1) {
#if defined(__ARM_NEON)
    int32x4_t a0 = vdupq_n_s32(0);
    int32x4_t a1 = vdupq_n_s32(0);
    int i = 0;
    for (; i + 16 <= hd; i += 16) {
        int8x16_t vk = vld1q_s8(kt + i);
        int8x8_t kl = vget_low_s8(vk), kh = vget_high_s8(vk);
        int8x16_t v0 = vld1q_s8(q0 + i);
        int8x16_t v1 = vld1q_s8(q1 + i);
        a0 = vpadalq_s16(a0, vmull_s8(vget_low_s8(v0), kl));
        a0 = vpadalq_s16(a0, vmull_s8(vget_high_s8(v0), kh));
        a1 = vpadalq_s16(a1, vmull_s8(vget_low_s8(v1), kl));
        a1 = vpadalq_s16(a1, vmull_s8(vget_high_s8(v1), kh));
    }
    int32x2_t p0 = vadd_s32(vget_low_s32(a0), vget_high_s32(a0));
    int32x2_t p1 = vadd_s32(vget_low_s32(a1), vget_high_s32(a1));
    int32_t r0 = vget_lane_s32(vpadd_s32(p0, p0), 0);
    int32_t r1 = vget_lane_s32(vpadd_s32(p1, p1), 0);
    for (; i < hd; i++) {
        int32_t kv = (int32_t)kt[i];
        r0 += (int32_t)q0[i] * kv;
        r1 += (int32_t)q1[i] * kv;
    }
    *out0 = r0;
    *out1 = r1;
#else
    int32_t r0 = 0, r1 = 0;
    for (int i = 0; i < hd; i++) {
        int32_t kv = (int32_t)kt[i];
        r0 += (int32_t)q0[i] * kv;
        r1 += (int32_t)q1[i] * kv;
    }
    *out0 = r0;
    *out1 = r1;
#endif
}

/* Paired-head INT8 value accumulate: loads & widens vt ONCE for two output heads (oh0, oh1) */
static inline void saxpy_i8_to_f32_pair(float *oh0, float *oh1, const int8_t *vt,
                                        float w0, float w1, int hd) {
#if defined(__ARM_NEON)
    int i = 0;
    for (; i + 8 <= hd; i += 8) {
        int16x8_t s16 = vmovl_s8(vld1_s8(vt + i));
        float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16)));
        float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s16)));
        vst1q_f32(oh0 + i,     vmlaq_n_f32(vld1q_f32(oh0 + i),     f0, w0));
        vst1q_f32(oh0 + i + 4, vmlaq_n_f32(vld1q_f32(oh0 + i + 4), f1, w0));
        vst1q_f32(oh1 + i,     vmlaq_n_f32(vld1q_f32(oh1 + i),     f0, w1));
        vst1q_f32(oh1 + i + 4, vmlaq_n_f32(vld1q_f32(oh1 + i + 4), f1, w1));
    }
    for (; i < hd; i++) {
        float vf = (float)vt[i];
        oh0[i] += w0 * vf;
        oh1[i] += w1 * vf;
    }
#else
    for (int i = 0; i < hd; i++) {
        float vf = (float)vt[i];
        oh0[i] += w0 * vf;
        oh1[i] += w1 * vf;
    }
#endif
}

static inline void saxpy_i8_to_f32(float *oh, const int8_t *vt, float w, int hd) {
#if defined(__ARM_NEON)
    int i = 0;
    for (; i + 8 <= hd; i += 8) {
        int16x8_t s16 = vmovl_s8(vld1_s8(vt + i));
        float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16)));
        float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s16)));
        vst1q_f32(oh + i,     vmlaq_n_f32(vld1q_f32(oh + i),     f0, w));
        vst1q_f32(oh + i + 4, vmlaq_n_f32(vld1q_f32(oh + i + 4), f1, w));
    }
    for (; i < hd; i++) oh[i] += w * (float)vt[i];
#else
    for (int i = 0; i < hd; i++) oh[i] += w * (float)vt[i];
#endif
}

/* Paired-head FP32 dot & saxpy (for --fp32-kv fallback) */
static inline void dot_f32_pair(const float *q0, const float *q1, const float *kt,
                                int hd, float *out0, float *out1) {
#if defined(__ARM_NEON)
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 4 <= hd; i += 4) {
        float32x4_t vk = vld1q_f32(kt + i);
        a0 = vmlaq_f32(a0, vld1q_f32(q0 + i), vk);
        a1 = vmlaq_f32(a1, vld1q_f32(q1 + i), vk);
    }
    float32x2_t p0 = vadd_f32(vget_low_f32(a0), vget_high_f32(a0));
    float32x2_t p1 = vadd_f32(vget_low_f32(a1), vget_high_f32(a1));
    float r0 = vget_lane_f32(vpadd_f32(p0, p0), 0);
    float r1 = vget_lane_f32(vpadd_f32(p1, p1), 0);
    for (; i < hd; i++) { r0 += q0[i] * kt[i]; r1 += q1[i] * kt[i]; }
    *out0 = r0;
    *out1 = r1;
#else
    float r0 = 0.0f, r1 = 0.0f;
    for (int i = 0; i < hd; i++) { r0 += q0[i] * kt[i]; r1 += q1[i] * kt[i]; }
    *out0 = r0;
    *out1 = r1;
#endif
}

static inline void saxpy_f32_pair(float *oh0, float *oh1, const float *vt,
                                  float w0, float w1, int hd) {
#if defined(__ARM_NEON)
    int i = 0;
    for (; i + 4 <= hd; i += 4) {
        float32x4_t vv = vld1q_f32(vt + i);
        vst1q_f32(oh0 + i, vmlaq_n_f32(vld1q_f32(oh0 + i), vv, w0));
        vst1q_f32(oh1 + i, vmlaq_n_f32(vld1q_f32(oh1 + i), vv, w1));
    }
    for (; i < hd; i++) { oh0[i] += w0 * vt[i]; oh1[i] += w1 * vt[i]; }
#else
    for (int i = 0; i < hd; i++) { oh0[i] += w0 * vt[i]; oh1[i] += w1 * vt[i]; }
#endif
}

/* ------------------------------------------------------------------------- */
/* Model & V4 Hardware Control                                               */
/* ------------------------------------------------------------------------- */
typedef struct {
    T4BHeader cfg;
    uint64_t *w_cpu;
    int16_t  *s_cpu;
    float    *attn_norms;
    float    *ffn_norms;
    float    *loop_embs;
    float    *final_norm;
    int8_t   *embed_i8;
    float    *embed_scale;

    /* T4B2 optional Multigrid V-Cycle + FiLM + Rank-r LoRA */
    bool      has_mg_lora;
    bool      use_int8_mg;
    bool      use_int8_kv;
    bool      do_profile;
    int       lora_rank;
    float    *film_attn_s, *film_attn_b;
    float    *film_ffn_s,  *film_ffn_b;
    float    *lora_q_A, *lora_q_B;
    float    *lora_o_A, *lora_o_B;
    float    *lora_g_A, *lora_g_B;
    float    *lora_d_A, *lora_d_B;
    float    *mg_down, *mg_up, *mg_gate;
    int8_t   *mg_down_i8, *mg_up_i8;
    float    *mg_down_sc, *mg_up_sc;

    /* Persistent 2-thread worker pool for parallel lm_head (dual Cortex-A9) */
    int             n_threads;
    bool            pool_active;
    pthread_t       worker_tid;
    pthread_mutex_t pool_mu;
    pthread_cond_t  pool_cv;
    pthread_cond_t  pool_done_cv;
    uint64_t        job_id;
    uint64_t        done_id;
    bool            pool_stop;
    const int8_t   *job_W;
    const float    *job_sc;
    const int8_t   *job_xq;
    int             job_D;
    int             job_r0;
    int             job_r1;
    float           job_xsc;
    bool            job_greedy;
    float          *job_logits;
    int             job_best_id;
    float           job_best_val;

    bool               use_fpga;
    int                mem_fd;
    volatile uint32_t *npu_reg;
    volatile uint32_t *slcr_reg;
    uint8_t           *dma_virt;
    int32_t           *wb_virt[2];
    uint32_t           wb_phys[2];
    double             fpga_mhz;
    double             preload_us;

    double             t_gemv_fpga;
    double             t_gemv_cpu;
    double             t_lm_head;
    double             t_gqa;
    double             t_mg_lora;
    uint64_t           gemv_calls;
} Model;

static void *lm_head_worker(void *arg) {
    Model *m = (Model *)arg;
    uint64_t seen = 0;
    for (;;) {
        pthread_mutex_lock(&m->pool_mu);
        while (!m->pool_stop && m->job_id == seen) {
            pthread_cond_wait(&m->pool_cv, &m->pool_mu);
        }
        if (m->pool_stop) {
            pthread_mutex_unlock(&m->pool_mu);
            break;
        }
        uint64_t my_job = m->job_id;
        const int8_t *W = m->job_W;
        const float *sc = m->job_sc;
        const int8_t *xq = m->job_xq;
        int D = m->job_D, r0 = m->job_r0, r1 = m->job_r1;
        float xsc = m->job_xsc;
        bool greedy = m->job_greedy;
        float *logits = m->job_logits;
        pthread_mutex_unlock(&m->pool_mu);

        int bid = r0;
        float bval = -1e30f;
        gemv_i8_range(W, sc, xq, D, r0, r1, xsc, greedy, logits, &bid, &bval);

        pthread_mutex_lock(&m->pool_mu);
        m->job_best_id = bid;
        m->job_best_val = bval;
        m->done_id = my_job;
        seen = my_job;
        pthread_cond_signal(&m->pool_done_cv);
        pthread_mutex_unlock(&m->pool_mu);
    }
    return NULL;
}

static int run_lm_head_parallel(Model *m, const int8_t *W, const float *sc, const int8_t *xq,
                                int V, int D, float x_sc, bool greedy_fast, float *logits) {
    if (!m->pool_active || V < 256) {
        int bid = 0;
        float bval = -1e30f;
        gemv_i8_range(W, sc, xq, D, 0, V, x_sc, greedy_fast, logits, &bid, &bval);
        return bid;
    }
    int mid = (V / 2) & ~3;
    pthread_mutex_lock(&m->pool_mu);
    m->job_W      = W;
    m->job_sc     = sc;
    m->job_xq     = xq;
    m->job_D      = D;
    m->job_r0     = mid;
    m->job_r1     = V;
    m->job_xsc    = x_sc;
    m->job_greedy = greedy_fast;
    m->job_logits = logits;
    uint64_t my_job = ++m->job_id;
    pthread_cond_signal(&m->pool_cv);
    pthread_mutex_unlock(&m->pool_mu);

    int b0 = 0;
    float v0 = -1e30f;
    gemv_i8_range(W, sc, xq, D, 0, mid, x_sc, greedy_fast, logits, &b0, &v0);

    pthread_mutex_lock(&m->pool_mu);
    while (m->done_id < my_job) {
        pthread_cond_wait(&m->pool_done_cv, &m->pool_mu);
    }
    int b1 = m->job_best_id;
    float v1 = m->job_best_val;
    pthread_mutex_unlock(&m->pool_mu);

    if (greedy_fast) return (v1 > v0) ? b1 : b0;
    return 0;
}

static void cpu_tern_gemv(const uint64_t *w_beats, const int16_t *scales,
                          int w_base, int s_base, int M, int chunks,
                          const int8_t *x, int32_t *y, int shift) {
    for (int r = 0; r < M; r++) {
        int32_t acc = 0;
        for (int c = 0; c < chunks; c++) {
            const uint64_t *wp = w_beats + (size_t)(w_base + r * chunks + c) * 4;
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
        int64_t prod = (int64_t)acc * (int64_t)scales[s_base + r];
        y[r] = (int32_t)(prod >> shift);
    }
}

#ifndef HOST_CPU_ONLY
static inline void v4_load_x(Model *m, const int8_t *x, int K) {
    double t0 = m->do_profile ? now_sec() : 0.0;
    const uint32_t *xw = (const uint32_t *)x;
    volatile uint32_t *dst = m->npu_reg + X_MEM;
    int words = K / 4;
    for (int i = 0; i < words; i++) dst[i] = xw[i];
    if (m->do_profile) m->t_gemv_fpga += (now_sec() - t0);
}

static inline void v4_launch(Model *m, int w_base, int s_base, int M, int chunks, int buf_idx) {
    double t0 = m->do_profile ? now_sec() : 0.0;
    m->npu_reg[REG_W_BASE]      = (uint32_t)w_base;
    m->npu_reg[REG_S_BASE]      = (uint32_t)s_base;
    m->npu_reg[REG_NUM_ROWS]    = (uint32_t)M;
    m->npu_reg[REG_NUM_CHUNKS]  = (uint32_t)chunks;
    m->npu_reg[REG_SCALE_SHIFT] = m->cfg.scale_shift;
    m->npu_reg[REG_Y_BASE]      = m->wb_phys[buf_idx & 1];
    __sync_synchronize();
    m->npu_reg[REG_CTRL]        = CTRL_START | CMD_GEMV | CTRL_WB;
    if (m->do_profile) m->t_gemv_fpga += (now_sec() - t0);
    m->gemv_calls++;
}

static inline void v4_wait(Model *m) {
    double t0 = m->do_profile ? now_sec() : 0.0;
    while ((m->npu_reg[REG_STATUS] & 2u) == 0u) {}
    __sync_synchronize();
    if (m->do_profile) m->t_gemv_fpga += (now_sec() - t0);
}
#endif

static bool load_model(Model *m, const char *path, bool force_cpu, bool need_fpga,
                       int req_mhz, int n_threads, bool use_int8_mg, bool use_int8_kv, bool do_profile) {
    memset(m, 0, sizeof(*m));
    m->mem_fd = -1;
    m->fpga_mhz = 100.0;
    m->n_threads = (n_threads >= 2) ? 2 : 1;
    m->use_int8_mg = use_int8_mg;
    m->use_int8_kv = use_int8_kv;
    m->do_profile  = do_profile;

    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return false; }

    if (fread(&m->cfg, sizeof(T4BHeader), 1, f) != 1) {
        fprintf(stderr, "Failed to read T4B1 header\n");
        fclose(f); return false;
    }
    bool is_v1 = (memcmp(m->cfg.magic, "T4B1", 4) == 0 && m->cfg.version == 1);
    bool is_v2 = (memcmp(m->cfg.magic, "T4B2", 4) == 0 && m->cfg.version == 2);
    if (!is_v1 && !is_v2) {
        fprintf(stderr, "Invalid T4B model (got %.4s v%u)\n", m->cfg.magic, m->cfg.version);
        fclose(f); return false;
    }

    size_t D = m->cfg.dim, H = m->cfg.hidden, L = m->cfg.n_loops, V = m->cfg.vocab_size;
    m->w_cpu       = malloc(m->cfg.w_bytes);
    m->s_cpu       = malloc(m->cfg.s_bytes);
    m->attn_norms  = malloc(L * D * sizeof(float));
    m->ffn_norms   = malloc(L * D * sizeof(float));
    m->loop_embs   = malloc(L * D * sizeof(float));
    m->final_norm  = malloc(D * sizeof(float));
    m->embed_i8    = malloc(V * D);
    m->embed_scale = malloc(V * sizeof(float));
    if (!m->w_cpu || !m->s_cpu || !m->embed_i8 || !m->embed_scale) { fclose(f); return false; }

    if (fread(m->w_cpu, 1, m->cfg.w_bytes, f) != m->cfg.w_bytes ||
        fread(m->s_cpu, 1, m->cfg.s_bytes, f) != m->cfg.s_bytes ||
        fread(m->attn_norms, sizeof(float), L * D, f) != L * D ||
        fread(m->ffn_norms,  sizeof(float), L * D, f) != L * D ||
        fread(m->loop_embs,  sizeof(float), L * D, f) != L * D ||
        fread(m->final_norm, sizeof(float), D,     f) != D ||
        fread(m->embed_i8,   1,             V * D, f) != V * D ||
        fread(m->embed_scale,sizeof(float), V,     f) != V) {
        fprintf(stderr, "Short read on T4B model file\n");
        fclose(f); return false;
    }

    if (is_v2 && (m->cfg.flags & 1u)) {
        size_t R = (size_t)m->cfg.lora_rank;
        m->has_mg_lora = true;
        m->lora_rank   = (int)R;
        m->film_attn_s = malloc(L * D * sizeof(float));
        m->film_attn_b = malloc(L * D * sizeof(float));
        m->film_ffn_s  = malloc(L * D * sizeof(float));
        m->film_ffn_b  = malloc(L * D * sizeof(float));
        m->lora_q_A    = malloc(L * R * D * sizeof(float));
        m->lora_q_B    = malloc(L * D * R * sizeof(float));
        m->lora_o_A    = malloc(L * R * D * sizeof(float));
        m->lora_o_B    = malloc(L * D * R * sizeof(float));
        m->lora_g_A    = malloc(L * R * D * sizeof(float));
        m->lora_g_B    = malloc(L * H * R * sizeof(float));
        m->lora_d_A    = malloc(L * R * H * sizeof(float));
        m->lora_d_B    = malloc(L * D * R * sizeof(float));
        m->mg_down     = malloc(D * D * sizeof(float));
        m->mg_up       = malloc(D * D * sizeof(float));
        m->mg_gate     = malloc(D * sizeof(float));
        if (!m->film_attn_s || !m->lora_q_A || !m->lora_d_B || !m->mg_gate) { fclose(f); return false; }
        if (fread(m->film_attn_s, sizeof(float), L * D,     f) != L * D ||
            fread(m->film_attn_b, sizeof(float), L * D,     f) != L * D ||
            fread(m->film_ffn_s,  sizeof(float), L * D,     f) != L * D ||
            fread(m->film_ffn_b,  sizeof(float), L * D,     f) != L * D ||
            fread(m->lora_q_A,    sizeof(float), L * R * D, f) != L * R * D ||
            fread(m->lora_q_B,    sizeof(float), L * D * R, f) != L * D * R ||
            fread(m->lora_o_A,    sizeof(float), L * R * D, f) != L * R * D ||
            fread(m->lora_o_B,    sizeof(float), L * D * R, f) != L * D * R ||
            fread(m->lora_g_A,    sizeof(float), L * R * D, f) != L * R * D ||
            fread(m->lora_g_B,    sizeof(float), L * H * R, f) != L * H * R ||
            fread(m->lora_d_A,    sizeof(float), L * R * H, f) != L * R * H ||
            fread(m->lora_d_B,    sizeof(float), L * D * R, f) != L * D * R ||
            fread(m->mg_down,     sizeof(float), D * D,     f) != D * D ||
            fread(m->mg_up,       sizeof(float), D * D,     f) != D * D ||
            fread(m->mg_gate,     sizeof(float), D,         f) != D) {
            fprintf(stderr, "Short read on T4B2 extension arrays\n");
            fclose(f); return false;
        }
        /* Transpose LoRA B matrices [L, out_f, R] -> [L, R, out_f] for pure NEON saxpy */
        float *bq = transpose_lora_b(m->lora_q_B, L, D, R);
        float *bo = transpose_lora_b(m->lora_o_B, L, D, R);
        float *bg = transpose_lora_b(m->lora_g_B, L, H, R);
        float *bd = transpose_lora_b(m->lora_d_B, L, D, R);
        if (!bq || !bo || !bg || !bd) {
            free(bq); free(bo); free(bg); free(bd);
            fclose(f); return false;
        }
        free(m->lora_q_B); m->lora_q_B = bq;
        free(m->lora_o_B); m->lora_o_B = bo;
        free(m->lora_g_B); m->lora_g_B = bg;
        free(m->lora_d_B); m->lora_d_B = bd;

        /* Per-row INT8 quantization of mg_down & mg_up (4x less DDR3/L2 traffic!) */
        if (m->use_int8_mg) {
            if (!quantize_matrix_rows_i8(m->mg_down, (int)D, (int)D, &m->mg_down_i8, &m->mg_down_sc) ||
                !quantize_matrix_rows_i8(m->mg_up,   (int)D, (int)D, &m->mg_up_i8,   &m->mg_up_sc)) {
                fclose(f); return false;
            }
        }
    }
    fclose(f);

    if (m->n_threads >= 2) {
        pthread_mutex_init(&m->pool_mu, NULL);
        pthread_cond_init(&m->pool_cv, NULL);
        pthread_cond_init(&m->pool_done_cv, NULL);
        if (pthread_create(&m->worker_tid, NULL, lm_head_worker, m) == 0) {
            m->pool_active = true;
        }
    }

#ifndef HOST_CPU_ONLY
    if (!force_cpu || need_fpga) {
        m->mem_fd = open("/dev/mem", O_RDWR | O_SYNC);
        if (m->mem_fd < 0) { perror("open /dev/mem"); return false; }
        m->slcr_reg = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, m->mem_fd, SLCR_BASE);
        m->npu_reg  = mmap(NULL, NPU_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, m->mem_fd, NPU_BASE);
        m->dma_virt = mmap(NULL, DMA_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, m->mem_fd, DMA_PHYS);
        if (m->slcr_reg == MAP_FAILED || m->npu_reg == MAP_FAILED || m->dma_virt == MAP_FAILED) {
            perror("mmap hardware"); return false;
        }
        m->slcr_reg[0x008 / 4] = 0xDF0Du;
        if (req_mhz == 123) {
            m->slcr_reg[0x170 / 4] = (m->slcr_reg[0x170 / 4] & ~0x03F03F30u) | 0x00100D00u;
        } else {
            m->slcr_reg[0x170 / 4] = (m->slcr_reg[0x170 / 4] & ~0x03F03F30u) | 0x00400400u;
        }
        m->slcr_reg[0x004 / 4] = 0x767Bu;
        usleep(100);
        uint32_t c = m->slcr_reg[0x170 / 4];
        uint32_t d0 = (c >> 8) & 0x3F, d1 = (c >> 20) & 0x3F;
        if (d0 && d1) m->fpga_mhz = 1600.0 / (double)(d0 * d1);

        uint32_t ver = m->npu_reg[REG_VERSION];
        if (ver != EXPECT_VERSION) {
            fprintf(stderr, "ERROR: expected NPU V4 VERSION 0x%08x, got 0x%08x\n", EXPECT_VERSION, ver);
            return false;
        }

        m->wb_virt[0] = (int32_t *)(m->dma_virt + DMA_WB0_OFF);
        m->wb_virt[1] = (int32_t *)(m->dma_virt + DMA_WB1_OFF);
        m->wb_phys[0] = DMA_PHYS + DMA_WB0_OFF;
        m->wb_phys[1] = DMA_PHYS + DMA_WB1_OFF;
        m->use_fpga   = !force_cpu;

        /* Copy weights & scales to DMA window via 64-bit stores, then one-time preload into BRAM! */
        uint64_t *wd = (uint64_t *)(m->dma_virt + DMA_W_OFF);
        uint64_t *sd = (uint64_t *)(m->dma_virt + DMA_S_OFF);
        size_t nw = m->cfg.w_bytes / 8;
        size_t ns = m->cfg.s_bytes / 8;
        for (size_t i = 0; i < nw; i++) wd[i] = m->w_cpu[i];
        const uint64_t *ssrc = (const uint64_t *)m->s_cpu;
        for (size_t i = 0; i < ns; i++) sd[i] = ssrc[i];
        __sync_synchronize();

        double tp0 = now_sec();
        m->npu_reg[REG_DMA_ADDR]  = DMA_PHYS + DMA_W_OFF;
        m->npu_reg[REG_DMA_BEATS] = (uint32_t)nw;
        m->npu_reg[REG_W_BASE]    = 0;
        __sync_synchronize();
        m->npu_reg[REG_CTRL]      = CTRL_START | CMD_LOAD_W;
        while ((m->npu_reg[REG_STATUS] & 2u) == 0u) {}

        m->npu_reg[REG_DMA_ADDR]  = DMA_PHYS + DMA_S_OFF;
        m->npu_reg[REG_DMA_BEATS] = (uint32_t)ns;
        m->npu_reg[REG_S_BASE]    = 0;
        __sync_synchronize();
        m->npu_reg[REG_CTRL]      = CTRL_START | CMD_LOAD_S;
        while ((m->npu_reg[REG_STATUS] & 2u) == 0u) {}
        m->preload_us = (now_sec() - tp0) * 1e6;
    }
#else
    (void)force_cpu; (void)need_fpga; (void)req_mhz;
#endif
    return true;
}

static void free_model(Model *m) {
    if (m->pool_active) {
        pthread_mutex_lock(&m->pool_mu);
        m->pool_stop = true;
        pthread_cond_signal(&m->pool_cv);
        pthread_mutex_unlock(&m->pool_mu);
        pthread_join(m->worker_tid, NULL);
        pthread_cond_destroy(&m->pool_done_cv);
        pthread_cond_destroy(&m->pool_cv);
        pthread_mutex_destroy(&m->pool_mu);
        m->pool_active = false;
    }
    free(m->w_cpu); free(m->s_cpu);
    free(m->attn_norms); free(m->ffn_norms); free(m->loop_embs); free(m->final_norm);
    free(m->embed_i8); free(m->embed_scale);
    free(m->film_attn_s); free(m->film_attn_b);
    free(m->film_ffn_s);  free(m->film_ffn_b);
    free(m->lora_q_A); free(m->lora_q_B);
    free(m->lora_o_A); free(m->lora_o_B);
    free(m->lora_g_A); free(m->lora_g_B);
    free(m->lora_d_A); free(m->lora_d_B);
    free(m->mg_down);  free(m->mg_up); free(m->mg_gate);
    free(m->mg_down_i8); free(m->mg_up_i8);
    free(m->mg_down_sc); free(m->mg_up_sc);
#ifndef HOST_CPU_ONLY
    if (m->mem_fd >= 0) {
        if (m->dma_virt) munmap(m->dma_virt, DMA_SIZE);
        if (m->npu_reg)  munmap((void *)m->npu_reg, NPU_SIZE);
        if (m->slcr_reg) munmap((void *)m->slcr_reg, 4096);
        close(m->mem_fd);
    }
#endif
}

/* ------------------------------------------------------------------------- */
/* Run State & Forward Pass (BRAM-Resident, Double-Buffered Overlap)         */
/* ------------------------------------------------------------------------- */
typedef struct {
    float  *x, *xb, *xb2, *q, *hb, *hb2, *att, *logits;
    float  *k_tmp, *v_tmp;
    /* Contiguous [L][nKV][MAX_SEQ][hd] KV cache (INT8 default = 384 KiB L2-resident!) */
    int8_t *k_cache_i8, *v_cache_i8;
    float  *k_scale, *v_scale;
    float  *k_cache, *v_cache;
    bool    use_int8_kv;
    float  *cos_tab, *sin_tab;
    float  *x_prev_l3, *x_fine_skip, *x_up_cached, *lora_tmp;
    int8_t *xq;
    int8_t *q0_i8, *q1_i8;
} RunState;

static bool init_state(RunState *s, const T4BHeader *c, bool use_int8_kv) {
    memset(s, 0, sizeof(*s));
    size_t D = c->dim, H = c->hidden, DKV = c->d_kv, L = c->n_loops;
    size_t nKV = c->n_kv_heads;
    size_t hd = D / c->n_heads, half = hd / 2;
    s->use_int8_kv = use_int8_kv;
    s->x           = calloc(D, sizeof(float));
    s->xb          = calloc(D, sizeof(float));
    s->xb2         = calloc(D, sizeof(float));
    s->q           = calloc(D, sizeof(float));
    s->k_tmp       = calloc(DKV, sizeof(float));
    s->v_tmp       = calloc(DKV, sizeof(float));
    s->hb          = calloc(H, sizeof(float));
    s->hb2         = calloc(H, sizeof(float));
    s->att         = calloc(c->n_heads * MAX_SEQ, sizeof(float));
    s->logits      = calloc(c->vocab_size, sizeof(float));
    if (use_int8_kv) {
        s->k_cache_i8 = calloc(L * nKV * MAX_SEQ * hd, 1);
        s->v_cache_i8 = calloc(L * nKV * MAX_SEQ * hd, 1);
        s->k_scale    = calloc(L * nKV * MAX_SEQ, sizeof(float));
        s->v_scale    = calloc(L * nKV * MAX_SEQ, sizeof(float));
        if (!s->k_cache_i8 || !s->v_cache_i8 || !s->k_scale || !s->v_scale) return false;
    } else {
        s->k_cache = calloc(L * nKV * MAX_SEQ * hd, sizeof(float));
        s->v_cache = calloc(L * nKV * MAX_SEQ * hd, sizeof(float));
        if (!s->k_cache || !s->v_cache) return false;
    }
    s->cos_tab     = malloc(MAX_SEQ * half * sizeof(float));
    s->sin_tab     = malloc(MAX_SEQ * half * sizeof(float));
    s->x_prev_l3   = calloc(D, sizeof(float));
    s->x_fine_skip = calloc(D, sizeof(float));
    s->x_up_cached = calloc(D, sizeof(float));
    s->lora_tmp    = calloc(32, sizeof(float));
    s->xq          = calloc((H > D) ? H : D, sizeof(int8_t));
    s->q0_i8       = calloc(hd, sizeof(int8_t));
    s->q1_i8       = calloc(hd, sizeof(int8_t));
    if (!s->k_tmp || !s->v_tmp || !s->logits || !s->x_prev_l3 || !s->x_up_cached || !s->q0_i8 || !s->q1_i8) return false;
    for (size_t pos = 0; pos < MAX_SEQ; pos++) {
        for (size_t i = 0; i < half; i++) {
            float inv_f = 1.0f / powf(c->rope_theta, (float)(2 * i) / (float)hd);
            float ang = (float)pos * inv_f;
            s->cos_tab[pos * half + i] = cosf(ang);
            s->sin_tab[pos * half + i] = sinf(ang);
        }
    }
    return true;
}

static void reset_state(RunState *s, const T4BHeader *c) {
    size_t D = c->dim, nKV = c->n_kv_heads, L = c->n_loops;
    size_t hd = D / c->n_heads;
    if (s->use_int8_kv) {
        memset(s->k_cache_i8, 0, L * nKV * MAX_SEQ * hd);
        memset(s->v_cache_i8, 0, L * nKV * MAX_SEQ * hd);
        memset(s->k_scale,    0, L * nKV * MAX_SEQ * sizeof(float));
        memset(s->v_scale,    0, L * nKV * MAX_SEQ * sizeof(float));
    } else {
        memset(s->k_cache, 0, L * nKV * MAX_SEQ * hd * sizeof(float));
        memset(s->v_cache, 0, L * nKV * MAX_SEQ * hd * sizeof(float));
    }
    memset(s->x_prev_l3,   0, D * sizeof(float));
    memset(s->x_fine_skip, 0, D * sizeof(float));
    memset(s->x_up_cached, 0, D * sizeof(float));
}

static void free_state(RunState *s) {
    free(s->x); free(s->xb); free(s->xb2); free(s->q);
    free(s->k_tmp); free(s->v_tmp);
    free(s->hb); free(s->hb2); free(s->att); free(s->logits);
    free(s->k_cache_i8); free(s->v_cache_i8);
    free(s->k_scale); free(s->v_scale);
    free(s->k_cache); free(s->v_cache);
    free(s->cos_tab); free(s->sin_tab);
    free(s->x_prev_l3); free(s->x_fine_skip); free(s->x_up_cached); free(s->lora_tmp);
    free(s->xq); free(s->q0_i8); free(s->q1_i8);
}

static int forward_token(Model *m, RunState *s, int token, int pos, bool need_logits, bool greedy_fast) {
    const int D = (int)m->cfg.dim;
    const int DKV = (int)m->cfg.d_kv;
    const int H = (int)m->cfg.hidden;
    const int L = (int)m->cfg.n_loops;
    const int nH = (int)m->cfg.n_heads;
    const int nKV = (int)m->cfg.n_kv_heads;
    const int hd = D / nH;
    const int half = hd / 2;
    const int kv_mul = nH / nKV;
    const int d_chunks = D / 128;
    const int h_chunks = H / 128;
    const float inv_sqrt_hd = 1.0f / sqrtf((float)hd);
    const float shift_scale = ldexpf(1.0f, (int)m->cfg.scale_shift - (int)m->cfg.scale_q_bits);
    const bool prof = m->do_profile;
    const bool i8kv = s->use_int8_kv;

    /* Dequantize INT8 token embedding (NEON) */
    dequant_i8_to_f32(m->embed_i8 + (size_t)token * D, s->x, D, m->embed_scale[token]);

    static int32_t y_cpu_buf[768];
    const bool mg = m->has_mg_lora;
    const int R = m->lora_rank;

    for (int l = 0; l < L; l++) {
        int cur_pos = pos;
        if (mg) {
            if (l == 3) {
                double tmg0 = prof ? now_sec() : 0.0;
                if ((pos & 1) == 0) {
                    memcpy(s->x_fine_skip, s->x, (size_t)D * sizeof(float));
                    if (pos == 0) vcopy_scale_f32(s->xb, s->x, 0.5f, D);
                    else          vavg2_f32(s->xb, s->x_prev_l3, s->x, D);
                    if (m->use_int8_mg) {
                        float ms = quantize_act_i8(s->xb, s->xq, D);
                        gemv_i8_range(m->mg_down_i8, m->mg_down_sc, s->xq, D, 0, D, ms, false, s->x, NULL, NULL);
                    } else {
                        matvec_f32(m->mg_down, s->xb, s->x, D, D);
                    }
                    if (prof) m->t_mg_lora += (now_sec() - tmg0);
                } else {
                    memcpy(s->x_prev_l3, s->x, (size_t)D * sizeof(float));
                    mg_gate_fuse_neon(s->x, s->x, m->mg_gate, s->x_up_cached, D);
                    if (prof) m->t_mg_lora += (now_sec() - tmg0);
                    l = 8;
                    continue;
                }
            } else if (l == 9 && (pos & 1) == 0) {
                double tmg0 = prof ? now_sec() : 0.0;
                if (m->use_int8_mg) {
                    float ms = quantize_act_i8(s->x, s->xq, D);
                    gemv_i8_range(m->mg_up_i8, m->mg_up_sc, s->xq, D, 0, D, ms, false, s->x_up_cached, NULL, NULL);
                } else {
                    matvec_f32(m->mg_up, s->x, s->x_up_cached, D, D);
                }
                mg_gate_fuse_neon(s->x, s->x_fine_skip, m->mg_gate, s->x_up_cached, D);
                if (prof) m->t_mg_lora += (now_sec() - tmg0);
            }
            if (l >= 3 && l <= 8) cur_pos = pos >> 1;
        }

        const float *cur_ct = s->cos_tab + cur_pos * half;
        const float *cur_st = s->sin_tab + cur_pos * half;

        /* Loop step embedding + Attention RMSNorm */
        vadd_f32_inplace(s->x, m->loop_embs + (size_t)l * D, D);
        rmsnorm_neon(s->xb, s->x, m->attn_norms + (size_t)l * D, D, m->cfg.rms_eps);
        float x_sc = quantize_act_i8(s->xb, s->xq, D);
        float deq  = x_sc * shift_scale;

#ifndef HOST_CPU_ONLY
        if (m->use_fpga) {
            v4_load_x(m, s->xq, D);
            v4_launch(m, W_Q_BASE, S_Q_BASE, D, d_chunks, 0);
            if (mg) {
                double t0 = prof ? now_sec() : 0.0;
                lora_compute_t(s->xb, m->lora_q_A + (size_t)l * R * D,
                               m->lora_q_B + (size_t)l * R * D,
                               s->lora_tmp, s->xb2, D, D, R, false);
                if (prof) m->t_mg_lora += (now_sec() - t0);
            }
            v4_wait(m);
            v4_launch(m, W_K_BASE, S_K_BASE, DKV, d_chunks, 1);
            dequant_i32_to_f32(m->wb_virt[0], s->q, D, deq);
            if (mg) vadd_f32_inplace(s->q, s->xb2, D);
            apply_rope_heads(s->q, nH, hd, cur_ct, cur_st);
            v4_wait(m);
            v4_launch(m, W_V_BASE, S_V_BASE, DKV, d_chunks, 0);
            dequant_i32_to_f32(m->wb_virt[1], s->k_tmp, DKV, deq);
            apply_rope_heads(s->k_tmp, nKV, hd, cur_ct, cur_st);
            v4_wait(m);
            dequant_i32_to_f32(m->wb_virt[0], s->v_tmp, DKV, deq);
        } else
#endif
        {
            double tc0 = prof ? now_sec() : 0.0;
            cpu_tern_gemv(m->w_cpu, m->s_cpu, W_Q_BASE, S_Q_BASE, D, d_chunks, s->xq, y_cpu_buf, (int)m->cfg.scale_shift);
            dequant_i32_to_f32(y_cpu_buf, s->q, D, deq);
            if (mg) {
                lora_compute_t(s->xb, m->lora_q_A + (size_t)l * R * D,
                               m->lora_q_B + (size_t)l * R * D,
                               s->lora_tmp, s->q, D, D, R, true);
            }
            cpu_tern_gemv(m->w_cpu, m->s_cpu, W_K_BASE, S_K_BASE, DKV, d_chunks, s->xq, y_cpu_buf, (int)m->cfg.scale_shift);
            dequant_i32_to_f32(y_cpu_buf, s->k_tmp, DKV, deq);
            cpu_tern_gemv(m->w_cpu, m->s_cpu, W_V_BASE, S_V_BASE, DKV, d_chunks, s->xq, y_cpu_buf, (int)m->cfg.scale_shift);
            dequant_i32_to_f32(y_cpu_buf, s->v_tmp, DKV, deq);
            if (prof) m->t_gemv_cpu += (now_sec() - tc0);
            m->gemv_calls += 3;
            apply_rope_heads(s->q, nH, hd, cur_ct, cur_st);
            apply_rope_heads(s->k_tmp, nKV, hd, cur_ct, cur_st);
        }

        /* Store K, V in contiguous [L][nKV][MAX_SEQ][hd] layout + paired-head NEON GQA */
        double tg0 = prof ? now_sec() : 0.0;
        size_t seq_len_cur = (size_t)(cur_pos + 1);
        for (int kvh = 0; kvh < nKV; kvh++) {
            size_t head_base = ((size_t)l * (size_t)nKV + (size_t)kvh) * MAX_SEQ;
            if (i8kv) {
                int8_t *k_dst = s->k_cache_i8 + (head_base + (size_t)cur_pos) * hd;
                int8_t *v_dst = s->v_cache_i8 + (head_base + (size_t)cur_pos) * hd;
                s->k_scale[head_base + (size_t)cur_pos] = quantize_act_i8(s->k_tmp + kvh * hd, k_dst, hd);
                s->v_scale[head_base + (size_t)cur_pos] = quantize_act_i8(s->v_tmp + kvh * hd, v_dst, hd);

                const int8_t *k_base = s->k_cache_i8 + head_base * hd;
                const int8_t *v_base = s->v_cache_i8 + head_base * hd;
                const float  *ks_base = s->k_scale + head_base;
                const float  *vs_base = s->v_scale + head_base;

                if (kv_mul == 2) {
                    int h0 = kvh * 2, h1 = h0 + 1;
                    float q0_sc = quantize_act_i8(s->q + h0 * hd, s->q0_i8, hd) * inv_sqrt_hd;
                    float q1_sc = quantize_act_i8(s->q + h1 * hd, s->q1_i8, hd) * inv_sqrt_hd;
                    float *att0 = s->att + h0 * MAX_SEQ;
                    float *att1 = s->att + h1 * MAX_SEQ;
                    for (size_t t = 0; t < seq_len_cur; t++) {
                        int32_t d0, d1;
                        dot_i8_pair(s->q0_i8, s->q1_i8, k_base + t * hd, hd, &d0, &d1);
                        float ks = ks_base[t];
                        att0[t] = (float)d0 * (q0_sc * ks);
                        att1[t] = (float)d1 * (q1_sc * ks);
                    }
                    softmax_f32(att0, (int)seq_len_cur);
                    softmax_f32(att1, (int)seq_len_cur);
                    float *oh0 = s->xb + h0 * hd;
                    float *oh1 = s->xb + h1 * hd;
                    memset(oh0, 0, (size_t)hd * sizeof(float));
                    memset(oh1, 0, (size_t)hd * sizeof(float));
                    for (size_t t = 0; t < seq_len_cur; t++) {
                        float vs = vs_base[t];
                        saxpy_i8_to_f32_pair(oh0, oh1, v_base + t * hd, att0[t] * vs, att1[t] * vs, hd);
                    }
                } else {
                    for (int g = 0; g < kv_mul; g++) {
                        int h = kvh * kv_mul + g;
                        float q_sc = quantize_act_i8(s->q + h * hd, s->q0_i8, hd) * inv_sqrt_hd;
                        float *att = s->att + h * MAX_SEQ;
                        for (size_t t = 0; t < seq_len_cur; t++) {
                            att[t] = (float)dot_i8(s->q0_i8, k_base + t * hd, hd) * (q_sc * ks_base[t]);
                        }
                        softmax_f32(att, (int)seq_len_cur);
                        float *oh = s->xb + h * hd;
                        memset(oh, 0, (size_t)hd * sizeof(float));
                        for (size_t t = 0; t < seq_len_cur; t++) {
                            saxpy_i8_to_f32(oh, v_base + t * hd, att[t] * vs_base[t], hd);
                        }
                    }
                }
            } else {
                float *k_dst = s->k_cache + (head_base + (size_t)cur_pos) * hd;
                float *v_dst = s->v_cache + (head_base + (size_t)cur_pos) * hd;
                memcpy(k_dst, s->k_tmp + kvh * hd, (size_t)hd * sizeof(float));
                memcpy(v_dst, s->v_tmp + kvh * hd, (size_t)hd * sizeof(float));

                const float *k_base = s->k_cache + head_base * hd;
                const float *v_base = s->v_cache + head_base * hd;
                if (kv_mul == 2) {
                    int h0 = kvh * 2, h1 = h0 + 1;
                    const float *qh0 = s->q + h0 * hd;
                    const float *qh1 = s->q + h1 * hd;
                    float *att0 = s->att + h0 * MAX_SEQ;
                    float *att1 = s->att + h1 * MAX_SEQ;
                    for (size_t t = 0; t < seq_len_cur; t++) {
                        float d0, d1;
                        dot_f32_pair(qh0, qh1, k_base + t * hd, hd, &d0, &d1);
                        att0[t] = d0 * inv_sqrt_hd;
                        att1[t] = d1 * inv_sqrt_hd;
                    }
                    softmax_f32(att0, (int)seq_len_cur);
                    softmax_f32(att1, (int)seq_len_cur);
                    float *oh0 = s->xb + h0 * hd;
                    float *oh1 = s->xb + h1 * hd;
                    memset(oh0, 0, (size_t)hd * sizeof(float));
                    memset(oh1, 0, (size_t)hd * sizeof(float));
                    for (size_t t = 0; t < seq_len_cur; t++) {
                        saxpy_f32_pair(oh0, oh1, v_base + t * hd, att0[t], att1[t], hd);
                    }
                } else {
                    for (int g = 0; g < kv_mul; g++) {
                        int h = kvh * kv_mul + g;
                        const float *qh = s->q + h * hd;
                        float *att = s->att + h * MAX_SEQ;
                        for (size_t t = 0; t < seq_len_cur; t++) {
                            att[t] = dot_f32(qh, k_base + t * hd, hd) * inv_sqrt_hd;
                        }
                        softmax_f32(att, (int)seq_len_cur);
                        float *oh = s->xb + h * hd;
                        memset(oh, 0, (size_t)hd * sizeof(float));
                        for (size_t t = 0; t < seq_len_cur; t++) {
                            saxpy_f32(oh, v_base + t * hd, att[t], hd);
                        }
                    }
                }
            }
        }
        if (prof) m->t_gqa += (now_sec() - tg0);

        /* O proj + optional LoRA_O + FiLM + fused residual add (NEON) */
        x_sc = quantize_act_i8(s->xb, s->xq, D);
        deq  = x_sc * shift_scale;
#ifndef HOST_CPU_ONLY
        if (m->use_fpga) {
            v4_load_x(m, s->xq, D);
            v4_launch(m, W_O_BASE, S_O_BASE, D, d_chunks, 0);
            if (mg) {
                double t0 = prof ? now_sec() : 0.0;
                lora_compute_t(s->xb, m->lora_o_A + (size_t)l * R * D,
                               m->lora_o_B + (size_t)l * R * D,
                               s->lora_tmp, s->xb2, D, D, R, false);
                if (prof) m->t_mg_lora += (now_sec() - t0);
            }
            v4_wait(m);
            if (mg) {
                dequant_lora_film_add_neon(m->wb_virt[0], s->xb2,
                                           m->film_attn_s + (size_t)l * D,
                                           m->film_attn_b + (size_t)l * D,
                                           s->x, D, deq);
            } else {
                dequant_add_i32_to_f32(m->wb_virt[0], s->x, D, deq);
            }
        } else
#endif
        {
            double tc0 = prof ? now_sec() : 0.0;
            cpu_tern_gemv(m->w_cpu, m->s_cpu, W_O_BASE, S_O_BASE, D, d_chunks, s->xq, y_cpu_buf, (int)m->cfg.scale_shift);
            if (prof) m->t_gemv_cpu += (now_sec() - tc0);
            m->gemv_calls++;
            if (mg) {
                dequant_i32_to_f32(y_cpu_buf, s->xb2, D, deq);
                lora_compute_t(s->xb, m->lora_o_A + (size_t)l * R * D,
                               m->lora_o_B + (size_t)l * R * D,
                               s->lora_tmp, s->xb2, D, D, R, true);
                const float *fs = m->film_attn_s + (size_t)l * D;
                const float *fb = m->film_attn_b + (size_t)l * D;
                for (int i = 0; i < D; i++) s->x[i] += s->xb2[i] * fs[i] + fb[i];
            } else {
                for (int i = 0; i < D; i++) s->x[i] += (float)y_cpu_buf[i] * deq;
            }
        }

        /* FFN RMSNorm + Gate/Up (overlapped LoRA_G + fast NEON SwiGLU!) + Down (+ LoRA_D + FiLM NEON) */
        rmsnorm_neon(s->xb, s->x, m->ffn_norms + (size_t)l * D, D, m->cfg.rms_eps);
        x_sc = quantize_act_i8(s->xb, s->xq, D);
        deq  = x_sc * shift_scale;
#ifndef HOST_CPU_ONLY
        if (m->use_fpga) {
            v4_load_x(m, s->xq, D);
            v4_launch(m, W_GATE_BASE, S_GATE_BASE, H, d_chunks, 0);
            if (mg) {
                double t0 = prof ? now_sec() : 0.0;
                lora_compute_t(s->xb, m->lora_g_A + (size_t)l * R * D,
                               m->lora_g_B + (size_t)l * R * H,
                               s->lora_tmp, s->hb2, D, H, R, false);
                if (prof) m->t_mg_lora += (now_sec() - t0);
            }
            v4_wait(m);
            v4_launch(m, W_UP_BASE, S_UP_BASE, H, d_chunks, 1);
            if (mg) {
                dequant_add_silu_i32_to_f32(m->wb_virt[0], s->hb2, s->hb, H, deq);
            } else {
                dequant_silu_i32_to_f32(m->wb_virt[0], s->hb, H, deq);
            }
            v4_wait(m);
            float h_sc = fused_up_mul_quant(m->wb_virt[1], s->hb, s->hb2, s->xq, H, deq);
            v4_load_x(m, s->xq, H);
            v4_launch(m, W_DOWN_BASE, S_DOWN_BASE, D, h_chunks, 0);
            if (mg) {
                double t0 = prof ? now_sec() : 0.0;
                lora_compute_t(s->hb2, m->lora_d_A + (size_t)l * R * H,
                               m->lora_d_B + (size_t)l * R * D,
                               s->lora_tmp, s->xb2, H, D, R, false);
                if (prof) m->t_mg_lora += (now_sec() - t0);
            }
            v4_wait(m);
            if (mg) {
                dequant_lora_film_add_neon(m->wb_virt[0], s->xb2,
                                           m->film_ffn_s + (size_t)l * D,
                                           m->film_ffn_b + (size_t)l * D,
                                           s->x, D, h_sc * shift_scale);
            } else {
                dequant_add_i32_to_f32(m->wb_virt[0], s->x, D, h_sc * shift_scale);
            }
        } else
#endif
        {
            double tc0 = prof ? now_sec() : 0.0;
            cpu_tern_gemv(m->w_cpu, m->s_cpu, W_GATE_BASE, S_GATE_BASE, H, d_chunks, s->xq, y_cpu_buf, (int)m->cfg.scale_shift);
            dequant_i32_to_f32(y_cpu_buf, s->hb, H, deq);
            if (mg) {
                lora_compute_t(s->xb, m->lora_g_A + (size_t)l * R * D,
                               m->lora_g_B + (size_t)l * R * H,
                               s->lora_tmp, s->hb, D, H, R, true);
            }
            cpu_tern_gemv(m->w_cpu, m->s_cpu, W_UP_BASE, S_UP_BASE, H, d_chunks, s->xq, y_cpu_buf, (int)m->cfg.scale_shift);
            for (int i = 0; i < H; i++) {
                float g = s->hb[i], u = (float)y_cpu_buf[i] * deq;
                s->hb[i] = (g / (1.0f + expf(-g))) * u;
            }
            float h_sc = quantize_act_i8(s->hb, s->xq, H);
            cpu_tern_gemv(m->w_cpu, m->s_cpu, W_DOWN_BASE, S_DOWN_BASE, D, h_chunks, s->xq, y_cpu_buf, (int)m->cfg.scale_shift);
            if (prof) m->t_gemv_cpu += (now_sec() - tc0);
            m->gemv_calls += 3;
            float hd_deq = h_sc * shift_scale;
            if (mg) {
                dequant_i32_to_f32(y_cpu_buf, s->xb2, D, hd_deq);
                lora_compute_t(s->hb, m->lora_d_A + (size_t)l * R * H,
                               m->lora_d_B + (size_t)l * R * D,
                               s->lora_tmp, s->xb2, H, D, R, true);
                const float *fs = m->film_ffn_s + (size_t)l * D;
                const float *fb = m->film_ffn_b + (size_t)l * D;
                for (int i = 0; i < D; i++) s->x[i] += s->xb2[i] * fs[i] + fb[i];
            } else {
                for (int i = 0; i < D; i++) s->x[i] += (float)y_cpu_buf[i] * hd_deq;
            }
        }
    }

    if (!need_logits) return 0;

    /* Final RMSNorm + Dual-Core 4-Row Unrolled NEON INT8 lm_head */
    rmsnorm_neon(s->xb, s->x, m->final_norm, D, m->cfg.rms_eps);
    float x_sc = quantize_act_i8(s->xb, s->xq, D);
    const int V = (int)m->cfg.vocab_size;
    double tl0 = prof ? now_sec() : 0.0;
    int best_id = run_lm_head_parallel(m, m->embed_i8, m->embed_scale, s->xq, V, D, x_sc, greedy_fast, s->logits);
    if (prof) m->t_lm_head += (now_sec() - tl0);
    return best_id;
}

#ifndef HOST_CPU_ONLY
static bool verify_all_7_matrices(Model *m) {
    printf("=== V4 BIT-EXACT VERIFY (ALL 7 BRAM-RESIDENT MATRICES @ %.1f MHz) ===\n", m->fpga_mhz);
    struct { const char *name; int wb, sb, M, K; } mats[] = {
        { "q_proj",    W_Q_BASE,    S_Q_BASE,    (int)m->cfg.dim,    (int)m->cfg.dim },
        { "k_proj",    W_K_BASE,    S_K_BASE,    (int)m->cfg.d_kv,   (int)m->cfg.dim },
        { "v_proj",    W_V_BASE,    S_V_BASE,    (int)m->cfg.d_kv,   (int)m->cfg.dim },
        { "o_proj",    W_O_BASE,    S_O_BASE,    (int)m->cfg.dim,    (int)m->cfg.dim },
        { "gate_proj", W_GATE_BASE, S_GATE_BASE, (int)m->cfg.hidden, (int)m->cfg.dim },
        { "up_proj",   W_UP_BASE,   S_UP_BASE,   (int)m->cfg.hidden, (int)m->cfg.dim },
        { "down_proj", W_DOWN_BASE, S_DOWN_BASE, (int)m->cfg.dim,    (int)m->cfg.hidden },
    };
    int8_t x[768];
    int32_t y_cpu[768];
    for (int i = 0; i < 768; i++) x[i] = (int8_t)((i * 37) % 241 - 120);

    int total_errs = 0;
    for (int k = 0; k < 7; k++) {
        int chunks = mats[k].K / 128;
        v4_load_x(m, x, mats[k].K);
        v4_launch(m, mats[k].wb, mats[k].sb, mats[k].M, chunks, 0);
        v4_wait(m);
        cpu_tern_gemv(m->w_cpu, m->s_cpu, mats[k].wb, mats[k].sb, mats[k].M, chunks, x, y_cpu, (int)m->cfg.scale_shift);
        int errs = 0;
        for (int i = 0; i < mats[k].M; i++) if (m->wb_virt[0][i] != y_cpu[i]) errs++;
        printf("  %-10s (%3dx%3d): %s (%d/%d mismatches)\n",
               mats[k].name, mats[k].M, mats[k].K, errs ? "FAIL" : "BIT-EXACT", errs, mats[k].M);
        total_errs += errs;
    }
    printf("VERIFY RESULT: %s\n", total_errs == 0 ? "PASS (ALL 7 MATRICES BIT-EXACT)" : "FAIL");
    return total_errs == 0;
}
#endif

typedef struct { float prob; int id; } ProbIndex;
static int cmp_prob_desc(const void *a, const void *b) {
    float pa = ((const ProbIndex *)a)->prob;
    float pb = ((const ProbIndex *)b)->prob;
    return (pa < pb) ? 1 : (pa > pb) ? -1 : 0;
}

static int sample_topp(float *logits, int n, float temp, float topp) {
    float mx = logits[0];
    for (int i = 1; i < n; i++) if (logits[i] > mx) mx = logits[i];
    ProbIndex *pi = malloc((size_t)n * sizeof(ProbIndex));
    if (!pi) return 0;
    int cnt = 0;
    float thresh = mx - 12.0f * temp;
    float inv_t  = 1.0f / temp;
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        if (logits[i] >= thresh) {
            float p = expf((logits[i] - mx) * inv_t);
            pi[cnt].prob = p;
            pi[cnt].id   = i;
            sum += p;
            cnt++;
        }
    }
    if (cnt == 0) { free(pi); return 0; }
    qsort(pi, (size_t)cnt, sizeof(ProbIndex), cmp_prob_desc);
    float target = topp * sum, cum = 0.0f;
    int last = cnt - 1;
    for (int i = 0; i < cnt; i++) {
        cum += pi[i].prob;
        if (cum > target) { last = i; break; }
    }
    float r = rng_f32() * cum, cdf = 0.0f;
    int choice = pi[last].id;
    for (int i = 0; i <= last; i++) {
        cdf += pi[i].prob;
        if (r < cdf) { choice = pi[i].id; break; }
    }
    free(pi);
    return choice;
}

/* ------------------------------------------------------------------------- */
/* Self-Contained On-Board 7-Dimension Intelligence Benchmark (BNC1)         */
/* ------------------------------------------------------------------------- */
typedef struct {
    uint64_t *keys;
    uint32_t  mask;
    uint32_t  used;
} U64Set;

static bool u64set_init(U64Set *s, uint32_t cap_pow2) {
    s->keys = calloc(cap_pow2, sizeof(uint64_t));
    if (!s->keys) return false;
    s->mask = cap_pow2 - 1u;
    s->used = 0;
    return true;
}

static void u64set_free(U64Set *s) { free(s->keys); s->keys = NULL; }

static bool u64set_insert(U64Set *s, uint64_t k) {
    if (k == 0) k = 0x9E3779B97F4A7C15ULL;
    uint32_t idx = hash_u64(k) & s->mask;
    while (s->keys[idx] != 0) {
        if (s->keys[idx] == k) return false; /* already present */
        idx = (idx + 1u) & s->mask;
    }
    s->keys[idx] = k;
    s->used++;
    return true;
}

static uint64_t fnv_mix(uint64_t h, const char *s) {
    while (*s) { h ^= (uint64_t)(unsigned char)*s++; h *= 1099511628211ULL; }
    h ^= 0xFFULL; h *= 1099511628211ULL;
    return h;
}

static bool lex_contains(char **lex, uint32_t n, const char *word) {
    int lo = 0, hi = (int)n - 1;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        int c = strcmp(lex[mid], word);
        if (c == 0) return true;
        if (c < 0) lo = mid + 1;
        else hi = mid - 1;
    }
    return false;
}

static int split_words_lower(const char *s, char words[][40], int max_words) {
    int nw = 0;
    const unsigned char *p = (const unsigned char *)s;
    while (*p && nw < max_words) {
        while (*p && !((*p >= 'A' && *p <= 'Z') || (*p >= 'a' && *p <= 'z') || *p == '\'')) p++;
        if (!*p) break;
        int k = 0;
        while (*p && ((*p >= 'A' && *p <= 'Z') || (*p >= 'a' && *p <= 'z') || *p == '\'')) {
            if (k < 39) words[nw][k++] = (char)tolower(*p);
            p++;
        }
        words[nw][k] = '\0';
        nw++;
    }
    return nw;
}

static bool read_u16_exact(FILE *f, uint16_t *out) { return fread(out, 2, 1, f) == 1; }
static bool read_u32_exact(FILE *f, uint32_t *out) { return fread(out, 4, 1, f) == 1; }

static double log_softmax_pick(const float *logits, int V, int tgt) {
    float mx = logits[0];
    for (int i = 1; i < V; i++) if (logits[i] > mx) mx = logits[i];
    double sum = 0.0;
    for (int i = 0; i < V; i++) sum += exp((double)(logits[i] - mx));
    return (double)(logits[tgt] - mx) - log(sum);
}

static double score_seq_ids(Model *m, RunState *s, const uint16_t *ids, int len,
                            int start_idx, int cand_bytes, bool length_norm, uint64_t *tok_cnt) {
    if (len < 2 || start_idx >= len) return -10.0;
    if (start_idx < 1) start_idx = 1;
    reset_state(s, &m->cfg);
    int V = (int)m->cfg.vocab_size;
    double total = 0.0;
    for (int pos = 0; pos < len - 1; pos++) {
        bool need = (pos >= start_idx - 1);
        forward_token(m, s, (int)ids[pos], pos, need, false);
        (*tok_cnt)++;
        if (need) total += log_softmax_pick(s->logits, V, (int)ids[pos + 1]);
    }
    return length_norm ? (total / (double)(cand_bytes > 0 ? cand_bytes : 1)) : total;
}

static int gen_from_ids(Model *m, RunState *s, const Tokenizer *tok,
                        const uint16_t *p_ids, int n_p, int max_new,
                        float temp, float topp, uint64_t seed,
                        char *out_buf, size_t out_cap, bool *stopped_eos, uint64_t *tok_cnt) {
    reset_state(s, &m->cfg);
    rng_state = seed;
    if (n_p + max_new > MAX_SEQ) max_new = MAX_SEQ - n_p;
    bool greedy = (temp <= 0.0f);
    int next_tok = 0;
    for (int i = 0; i < n_p; i++) {
        bool last = (i == n_p - 1);
        int pred = forward_token(m, s, (int)p_ids[i], i, last, greedy);
        (*tok_cnt)++;
        if (last) next_tok = greedy ? pred : sample_topp(s->logits, (int)m->cfg.vocab_size, temp, topp);
    }
    int n_gen = 0, pos = n_p;
    size_t ol = 0;
    out_buf[0] = '\0';
    *stopped_eos = false;
    while (n_gen < max_new && pos < MAX_SEQ) {
        if (next_tok == 0) { *stopped_eos = true; break; }
        if (ol + tok->tok_len[next_tok] + 1 < out_cap) {
            memcpy(out_buf + ol, tok->tok_str[next_tok], tok->tok_len[next_tok]);
            ol += tok->tok_len[next_tok];
            out_buf[ol] = '\0';
        }
        n_gen++;
        if (n_gen >= max_new || pos + 1 >= MAX_SEQ) break;
        int pred = forward_token(m, s, next_tok, pos, true, greedy);
        (*tok_cnt)++;
        next_tok = greedy ? pred : sample_topp(s->logits, (int)m->cfg.vocab_size, temp, topp);
        pos++;
    }
    return n_gen;
}

static bool has_clean_end(const char *s) {
    size_t n = strlen(s);
    while (n > 0 && is_ws((unsigned char)s[n - 1])) n--;
    if (n == 0) return false;
    char c = s[n - 1];
    if (c == '.' || c == '!' || c == '?') return true;
    if (c == '"' && n >= 2 && (s[n - 2] == '.' || s[n - 2] == '!' || s[n - 2] == '?')) return true;
    return false;
}

static double clamped_acc(double acc, double chance) {
    double v = (acc - chance) / (100.0 - chance);
    if (v < 0.0) v = 0.0;
    if (v > 1.0) v = 1.0;
    return v * 100.0;
}

static bool run_onboard_bench(Model *m, RunState *s, const Tokenizer *tok, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return false; }

    char magic[4];
    uint32_t ver, n_d1, n_d2, n_d3, n_d4, n_gen, n_show, n_pass, n_lex;
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "BNC1", 4) != 0 ||
        !read_u32_exact(f, &ver) || !read_u32_exact(f, &n_d1) || !read_u32_exact(f, &n_d2) ||
        !read_u32_exact(f, &n_d3) || !read_u32_exact(f, &n_d4) || !read_u32_exact(f, &n_gen) ||
        !read_u32_exact(f, &n_show) || !read_u32_exact(f, &n_pass) || !read_u32_exact(f, &n_lex)) {
        fprintf(stderr, "Invalid BNC1 header in %s\n", path);
        fclose(f); return false;
    }

    printf("\n=== ON-BOARD 7-DIMENSION INTELLIGENCE BENCHMARK (BNC1 v%u) ===\n", ver);
    printf("Suite: D1=%u D2=%u D3=%u(4w) D4=%u GEN=%u SHOW=%u D7=%u LEX=%u\n",
           n_d1, n_d2, n_d3, n_d4, n_gen, n_show, n_pass, n_lex);
    fflush(stdout);

    double t_all0 = now_sec();
    uint64_t total_toks = 0;

    typedef struct { uint16_t len, start, cbytes; uint16_t ids[MAX_SEQ]; } BSeq;
    BSeq seq_buf;
    int d_ok[4] = {0, 0, 0, 0};
    uint32_t d_n[4] = {n_d1, n_d2, n_d3, n_d4};
    int d_nopt[4] = {2, 2, 4, 2};
    bool d_norm[4] = {true, true, false, true};

    double t_disc0 = now_sec();
    for (int g = 0; g < 4; g++) {
        for (uint32_t i = 0; i < d_n[g]; i++) {
            double best_sc = -1e30;
            int best_o = -1;
            for (int o = 0; o < d_nopt[g]; o++) {
                if (!read_u16_exact(f, &seq_buf.len) || !read_u16_exact(f, &seq_buf.start) ||
                    !read_u16_exact(f, &seq_buf.cbytes) || seq_buf.len > MAX_SEQ ||
                    fread(seq_buf.ids, 2, seq_buf.len, f) != seq_buf.len) {
                    fprintf(stderr, "Short read in D%d item %u\n", g + 1, i);
                    fclose(f); return false;
                }
                double sc = score_seq_ids(m, s, seq_buf.ids, seq_buf.len, seq_buf.start, seq_buf.cbytes, d_norm[g], &total_toks);
                if (o == 0 || sc > best_sc) { best_sc = sc; best_o = o; }
            }
            if (best_o == 0) d_ok[g]++;
        }
    }
    double t_disc = now_sec() - t_disc0;
    double d1_acc = 100.0 * d_ok[0] / (n_d1 ? n_d1 : 1);
    double d2_acc = 100.0 * d_ok[1] / (n_d2 ? n_d2 : 1);
    double d3_acc = 100.0 * d_ok[2] / (n_d3 ? n_d3 : 1);
    double d4_acc = 100.0 * d_ok[3] / (n_d4 ? n_d4 : 1);
    printf("  [D1-D4] D1=%.1f%% D2=%.1f%% D3=%.1f%% D4=%.1f%%  (%.2fs)\n", d1_acc, d2_acc, d3_acc, d4_acc, t_disc);
    fflush(stdout);

    /* Load GEN prompts */
    char **gen_txt = calloc(n_gen, sizeof(char *));
    uint16_t **gen_ids = calloc(n_gen, sizeof(uint16_t *));
    uint16_t *gen_n = calloc(n_gen, sizeof(uint16_t));
    for (uint32_t i = 0; i < n_gen; i++) {
        uint16_t slen = 0, ilen = 0;
        if (!read_u16_exact(f, &slen)) { fclose(f); return false; }
        gen_txt[i] = malloc(slen + 1);
        if (slen > 0 && fread(gen_txt[i], 1, slen, f) != slen) { fclose(f); return false; }
        gen_txt[i][slen] = '\0';
        if (!read_u16_exact(f, &ilen)) { fclose(f); return false; }
        gen_n[i] = ilen;
        gen_ids[i] = malloc(ilen * 2);
        if (ilen > 0 && fread(gen_ids[i], 2, ilen, f) != ilen) { fclose(f); return false; }
    }

    /* Load SHOWCASE prompts */
    char **show_txt = calloc(n_show, sizeof(char *));
    uint16_t **show_ids = calloc(n_show, sizeof(uint16_t *));
    uint16_t *show_n = calloc(n_show, sizeof(uint16_t));
    for (uint32_t i = 0; i < n_show; i++) {
        uint16_t slen = 0, ilen = 0;
        if (!read_u16_exact(f, &slen)) { fclose(f); return false; }
        show_txt[i] = malloc(slen + 1);
        if (slen > 0 && fread(show_txt[i], 1, slen, f) != slen) { fclose(f); return false; }
        show_txt[i][slen] = '\0';
        if (!read_u16_exact(f, &ilen)) { fclose(f); return false; }
        show_n[i] = ilen;
        show_ids[i] = malloc(ilen * 2);
        if (ilen > 0 && fread(show_ids[i], 2, ilen, f) != ilen) { fclose(f); return false; }
    }

    /* Read D7 passages */
    typedef struct { uint16_t len, cov_bytes, t1, b_early, b_late; uint16_t ids[MAX_SEQ]; } BPass;
    BPass *passes = calloc(n_pass, sizeof(BPass));
    for (uint32_t i = 0; i < n_pass; i++) {
        if (!read_u16_exact(f, &passes[i].len) || !read_u16_exact(f, &passes[i].cov_bytes) ||
            !read_u16_exact(f, &passes[i].t1) || !read_u16_exact(f, &passes[i].b_early) ||
            !read_u16_exact(f, &passes[i].b_late) || passes[i].len > MAX_SEQ ||
            fread(passes[i].ids, 2, passes[i].len, f) != passes[i].len) {
            fprintf(stderr, "Short read in D7 passage %u\n", i);
            fclose(f); return false;
        }
    }

    /* Load sorted reference English lexicon */
    char **lex = calloc(n_lex, sizeof(char *));
    for (uint32_t i = 0; i < n_lex; i++) {
        uint8_t wl = 0;
        if (fread(&wl, 1, 1, f) != 1) { fclose(f); return false; }
        lex[i] = malloc(wl + 1);
        if (wl > 0 && fread(lex[i], 1, wl, f) != wl) { fclose(f); return false; }
        lex[i][wl] = '\0';
    }
    fclose(f);

    /* D5 & D6 Sampled Generation (20 prompts x 100 tok, temp=0.7, top_p=0.9) */
    double t_gen0 = now_sec();
    char gen_buf[4096];
    static char warr[512][40];
    U64Set bi_set, tri_set;
    u64set_init(&bi_set, 8192);
    u64set_init(&tri_set, 8192);
    uint64_t total_words = 0, real_words = 0, total_bi = 0, total_tri = 0, total_4g = 0, rep_4g = 0;
    int clean_end = 0, eos_cnt = 0;

    for (uint32_t i = 0; i < n_gen; i++) {
        bool stopped = false;
        gen_from_ids(m, s, tok, gen_ids[i], gen_n[i], 100, 0.7f, 0.9f, 42ULL + i, gen_buf, sizeof(gen_buf), &stopped, &total_toks);
        if (stopped) eos_cnt++;
        if (has_clean_end(gen_buf)) clean_end++;
        int nw = split_words_lower(gen_buf, warr, 512);
        for (int w = 0; w < nw; w++) {
            char cw[40];
            size_t len = strlen(warr[w]);
            size_t a = 0, b = len;
            while (a < b && warr[w][a] == '\'') a++;
            while (b > a && warr[w][b - 1] == '\'') b--;
            if (b <= a) continue;
            memcpy(cw, warr[w] + a, b - a);
            cw[b - a] = '\0';
            total_words++;
            bool ok = lex_contains(lex, n_lex, cw);
            if (!ok) {
                char *ap = strchr(cw, '\'');
                if (ap && (size_t)(ap - cw) > 0 && strlen(cw) > 2) {
                    *ap = '\0';
                    ok = lex_contains(lex, n_lex, cw);
                }
            }
            if (ok) real_words++;
        }
        for (int w = 0; w + 1 < nw; w++) {
            uint64_t h = fnv_mix(fnv_mix(1469598103934665603ULL, warr[w]), warr[w + 1]);
            total_bi++; u64set_insert(&bi_set, h);
        }
        for (int w = 0; w + 2 < nw; w++) {
            uint64_t h = fnv_mix(fnv_mix(fnv_mix(1469598103934665603ULL, warr[w]), warr[w + 1]), warr[w + 2]);
            total_tri++; u64set_insert(&tri_set, h);
        }
        U64Set s4; u64set_init(&s4, 1024);
        for (int w = 0; w + 3 < nw; w++) {
            uint64_t h = fnv_mix(fnv_mix(fnv_mix(fnv_mix(1469598103934665603ULL, warr[w]), warr[w + 1]), warr[w + 2]), warr[w + 3]);
            total_4g++;
            if (!u64set_insert(&s4, h)) rep_4g++;
        }
        u64set_free(&s4);
    }
    double real_word_pct = 100.0 * (double)real_words / (double)(total_words ? total_words : 1);
    double clean_end_pct = 100.0 * (double)clean_end / (double)(n_gen ? n_gen : 1);
    double eos_stop_pct  = 100.0 * (double)eos_cnt / (double)(n_gen ? n_gen : 1);
    double dist2_pct     = 100.0 * (double)bi_set.used / (double)(total_bi ? total_bi : 1);
    double dist3_pct     = 100.0 * (double)tri_set.used / (double)(total_tri ? total_tri : 1);
    double rep4_pct      = 100.0 * (double)rep_4g / (double)(total_4g ? total_4g : 1);
    u64set_free(&bi_set); u64set_free(&tri_set);

    /* D6 Greedy Non-Collapse (first 10 prompts x 80 tok, temp=0) */
    uint32_t n_greedy = (n_gen < 10) ? n_gen : 10;
    int non_col = 0;
    for (uint32_t i = 0; i < n_greedy; i++) {
        bool stopped = false;
        gen_from_ids(m, s, tok, gen_ids[i], gen_n[i], 80, 0.0f, 0.9f, 0ULL, gen_buf, sizeof(gen_buf), &stopped, &total_toks);
        int nw = split_words_lower(gen_buf, warr, 512);
        uint64_t t4 = 0, r4 = 0;
        U64Set s4; u64set_init(&s4, 1024);
        for (int w = 0; w + 3 < nw; w++) {
            uint64_t h = fnv_mix(fnv_mix(fnv_mix(fnv_mix(1469598103934665603ULL, warr[w]), warr[w + 1]), warr[w + 2]), warr[w + 3]);
            t4++;
            if (!u64set_insert(&s4, h)) r4++;
        }
        u64set_free(&s4);
        if (100.0 * (double)r4 / (double)(t4 ? t4 : 1) < 20.0) non_col++;
    }
    double noncol_pct = 100.0 * (double)non_col / (double)(n_greedy ? n_greedy : 1);
    double t_gen = now_sec() - t_gen0;
    printf("  [D5-D6] RealWords=%.1f%% Dist2=%.1f%% NonCol=%.1f%% EOS=%.1f%%  (%.2fs)\n",
           real_word_pct, dist2_pct, noncol_pct, eos_stop_pct, t_gen);
    fflush(stdout);

    /* D7 Held-Out Compression (40 passages x 512 bytes) */
    double t_d7_0 = now_sec();
    double sum_bpb = 0.0, sum_early = 0.0, sum_late = 0.0;
    const double ln2 = log(2.0);
    int V = (int)m->cfg.vocab_size;
    for (uint32_t i = 0; i < n_pass; i++) {
        BPass *bp = &passes[i];
        int T = (int)bp->len - 1;
        reset_state(s, &m->cfg);
        double nll_all = 0.0, nll_early = 0.0, nll_late = 0.0;
        for (int pos = 0; pos < T; pos++) {
            forward_token(m, s, (int)bp->ids[pos], pos, true, false);
            total_toks++;
            double nll = -log_softmax_pick(s->logits, V, (int)bp->ids[pos + 1]);
            nll_all += nll;
            if (pos < (int)bp->t1) nll_early += nll;
            if (pos >= T - (int)bp->t1) nll_late += nll;
        }
        sum_bpb   += nll_all / ((double)bp->cov_bytes * ln2);
        sum_early += nll_early / ((double)bp->b_early * ln2);
        sum_late  += nll_late / ((double)bp->b_late * ln2);
    }
    double bpb = sum_bpb / (n_pass ? n_pass : 1);
    double bpb_early = sum_early / (n_pass ? n_pass : 1);
    double bpb_late  = sum_late / (n_pass ? n_pass : 1);
    double t_d7 = now_sec() - t_d7_0;

    /* Exact Composite Score matching eval_intelligence_bench.py */
    double disc = 0.25 * (clamped_acc(d1_acc, 50.0) + clamped_acc(d2_acc, 50.0) +
                          clamped_acc(d3_acc, 25.0) + clamped_acc(d4_acc, 50.0));
    double d2_term = dist2_pct * 1.4; if (d2_term > 100.0) d2_term = 100.0;
    double gen_s = 0.40 * real_word_pct + 0.30 * d2_term + 0.30 * noncol_pct;
    double comp_s = (4.0 - bpb) / (4.0 - 0.8) * 100.0;
    if (comp_s < 0.0) comp_s = 0.0;
    if (comp_s > 100.0) comp_s = 100.0;
    double composite = 0.45 * disc + 0.30 * gen_s + 0.25 * comp_s;

    double t_all = now_sec() - t_all0;
    printf("\n================================================================\n");
    printf("   ON-BOARD 7-DIMENSION INTELLIGENCE & SPEED SCORECARD\n");
    printf("================================================================\n");
    printf("D1 Commonsense (chance 50%%)     : %5.1f%% (%d/%u)\n", d1_acc, d_ok[0], n_d1);
    printf("D2 Grammar BLiMP (chance 50%%)   : %5.1f%% (%d/%u)\n", d2_acc, d_ok[1], n_d2);
    printf("D3 In-Context Memory (ch. 25%%)  : %5.1f%% (%d/%u)\n", d3_acc, d_ok[2], n_d3);
    printf("D4 Logic/Count/Neg (ch. 50%%)    : %5.1f%% (%d/%u)\n", d4_acc, d_ok[3], n_d4);
    printf("D5 Real English Words           : %5.1f%%\n", real_word_pct);
    printf("D5 Clean Sentence Ending        : %5.1f%%\n", clean_end_pct);
    printf("D5 Natural EOS Stop             : %5.1f%%\n", eos_stop_pct);
    printf("D6 Distinct-2 / Distinct-3      : %5.1f%% / %5.1f%%\n", dist2_pct, dist3_pct);
    printf("D6 4-gram Rep (lower=better)    : %5.1f%%\n", rep4_pct);
    printf("D6 Greedy Non-Collapse          : %5.1f%%\n", noncol_pct);
    printf("D7 Overall BPB (lower=better)   : %5.3f  (early=%.2f -> late=%.2f, gain=%+.3f) [%.2fs]\n",
           bpb, bpb_early, bpb_late, bpb_early - bpb_late, t_d7);
    printf("----------------------------------------------------------------\n");
    printf("Subscores (Disc / Gen / Comp)   : %.1f / %.1f / %.1f\n", disc, gen_s, comp_s);
    printf("COMPOSITE INTELLIGENCE (0-100)  : %.1f\n", composite);
    printf("Aggregate Speed                 : %llu tok in %.2f s (%.1f tok/s incl. full logits!)\n",
           (unsigned long long)total_toks, t_all, t_all > 0 ? (double)total_toks / t_all : 0.0);
    printf("================================================================\n");

    printf("\n=== ON-BOARD STORY SHOWCASE (temp=0.7, top_p=0.9) ===\n");
    for (uint32_t i = 0; i < n_show; i++) {
        bool stopped = false;
        gen_from_ids(m, s, tok, show_ids[i], show_n[i], 100, 0.7f, 0.9f, 7ULL, gen_buf, sizeof(gen_buf), &stopped, &total_toks);
        printf("\n>>> %s%s\n", show_txt[i], gen_buf);
    }

    for (uint32_t i = 0; i < n_gen; i++) { free(gen_txt[i]); free(gen_ids[i]); }
    free(gen_txt); free(gen_ids); free(gen_n);
    for (uint32_t i = 0; i < n_show; i++) { free(show_txt[i]); free(show_ids[i]); }
    free(show_txt); free(show_ids); free(show_n);
    free(passes);
    for (uint32_t i = 0; i < n_lex; i++) free(lex[i]);
    free(lex);
    return true;
}

static inline void apply_neg_rope_head(float *vh, int hd, const float *ct, const float *st) {
    int half = hd / 2;
#if defined(__ARM_NEON)
    int i = 0;
    for (; i + 4 <= half; i += 4) {
        float32x4_t x0 = vld1q_f32(vh + i);
        float32x4_t x1 = vld1q_f32(vh + i + half);
        float32x4_t c  = vld1q_f32(ct + i);
        float32x4_t s  = vld1q_f32(st + i);
        vst1q_f32(vh + i,        vmlaq_f32(vmulq_f32(x0, c), x1, s));
        vst1q_f32(vh + i + half, vmlsq_f32(vmulq_f32(x1, c), x0, s));
    }
    for (; i < half; i++) {
        float x0 = vh[i], x1 = vh[i + half];
        vh[i]        =  x0 * ct[i] + x1 * st[i];
        vh[i + half] = -x0 * st[i] + x1 * ct[i];
    }
#else
    for (int i = 0; i < half; i++) {
        float x0 = vh[i], x1 = vh[i + half];
        vh[i]        =  x0 * ct[i] + x1 * st[i];
        vh[i + half] = -x0 * st[i] + x1 * ct[i];
    }
#endif
}

/* StreamingLLM / Attention-Sink KV Cache Compaction (exact inverse RoPE shift) */
static void compact_kv_cache(const Model *m, RunState *s) {
    const int L = (int)m->cfg.n_loops;
    const int nKV = (int)m->cfg.n_kv_heads;
    const int hd = (int)(m->cfg.dim / m->cfg.n_heads);
    const int half = hd / 2;
    const bool mg = m->has_mg_lora;
    float kf[128];

    for (int l = 0; l < L; l++) {
        bool is_coarse = mg && (l >= 3 && l <= 8);
        int sink  = is_coarse ? (SLIDE_SINK / 2)  : SLIDE_SINK;
        int shift = is_coarse ? (SLIDE_SHIFT / 2) : SLIDE_SHIFT;
        int cap   = is_coarse ? (MAX_SEQ / 2)     : MAX_SEQ;
        int keep  = cap - sink - shift;
        const float *ct = s->cos_tab + shift * half;
        const float *st = s->sin_tab + shift * half;

        for (int kvh = 0; kvh < nKV; kvh++) {
            size_t head_base = ((size_t)l * (size_t)nKV + (size_t)kvh) * MAX_SEQ;
            if (s->use_int8_kv) {
                int8_t *vb = s->v_cache_i8 + head_base * (size_t)hd;
                float  *vs = s->v_scale    + head_base;
                memmove(vb + (size_t)sink * hd, vb + (size_t)(sink + shift) * hd, (size_t)keep * hd);
                memmove(vs + sink,              vs + (sink + shift),              (size_t)keep * sizeof(float));

                int8_t *kb = s->k_cache_i8 + head_base * (size_t)hd;
                float  *ks = s->k_scale    + head_base;
                for (int k = 0; k < keep; k++) {
                    int src = sink + shift + k;
                    int dst = sink + k;
                    dequant_i8_to_f32(kb + (size_t)src * hd, kf, hd, ks[src]);
                    apply_neg_rope_head(kf, hd, ct, st);
                    ks[dst] = quantize_act_i8(kf, kb + (size_t)dst * hd, hd);
                }
            } else {
                float *vb = s->v_cache + head_base * (size_t)hd;
                memmove(vb + (size_t)sink * hd, vb + (size_t)(sink + shift) * hd,
                        (size_t)keep * hd * sizeof(float));
                float *kb = s->k_cache + head_base * (size_t)hd;
                for (int k = 0; k < keep; k++) {
                    int src = sink + shift + k;
                    int dst = sink + k;
                    memcpy(kb + (size_t)dst * hd, kb + (size_t)src * hd, (size_t)hd * sizeof(float));
                    apply_neg_rope_head(kb + (size_t)dst * hd, hd, ct, st);
                }
            }
        }
    }
}

static int pick_next_token(RunState *s, int V, int greedy_pred, float temp, float topp, bool no_eos) {
    if (temp <= 0.0f) {
        if (!no_eos) return greedy_pred;
        int best = 1;
        float bv = s->logits[1];
        for (int v = 2; v < V; v++) if (s->logits[v] > bv) { bv = s->logits[v]; best = v; }
        return best;
    }
    if (no_eos) s->logits[0] = -1e30f;
    return sample_topp(s->logits, V, temp, topp);
}

int main(int argc, char **argv) {
    const char *model_path = "loop_tinystories_v4.t4b";
    const char *tok_path   = "loop_tinystories.tok";
    const char *prompt     = "Once upon a time, ";
    const char *bench_path = NULL;
    int   max_new   = 120;
    float temp      = 0.7f;
    float topp      = 0.9f;
    bool  force_cpu  = false;
    bool  do_verify  = false;
    bool  do_repl    = false;
    bool  use_i8_mg  = true;
    bool  use_i8_kv  = true;
    bool  do_profile = false;
    bool  no_eos     = false;
    int   n_threads  = 2;
    int   req_mhz    = 123;
#ifdef HOST_CPU_ONLY
    force_cpu = true;
#endif

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) model_path = argv[++i];
        else if (strcmp(argv[i], "-t") == 0 && i + 1 < argc) tok_path = argv[++i];
        else if (strcmp(argv[i], "-p") == 0 && i + 1 < argc) prompt = argv[++i];
        else if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) max_new = atoi(argv[++i]);
        else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) temp = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--topp") == 0 && i + 1 < argc) topp = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) rng_state = strtoull(argv[++i], NULL, 0);
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) n_threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--fp32-mg") == 0) use_i8_mg = false;
        else if (strcmp(argv[i], "--fp32-kv") == 0) use_i8_kv = false;
        else if (strcmp(argv[i], "--profile") == 0) do_profile = true;
        else if (strcmp(argv[i], "--no-eos") == 0) no_eos = true;
        else if (strcmp(argv[i], "--repl") == 0) do_repl = true;
        else if (strcmp(argv[i], "--bench") == 0 && i + 1 < argc) bench_path = argv[++i];
        else if (strcmp(argv[i], "--cpu") == 0) force_cpu = true;
        else if (strcmp(argv[i], "--verify") == 0) do_verify = true;
        else if (strcmp(argv[i], "--mhz") == 0 && i + 1 < argc) req_mhz = atoi(argv[++i]);
        else { fprintf(stderr, "Unknown arg: %s\n", argv[i]); return 1; }
    }

    Model model;
    if (!load_model(&model, model_path, force_cpu, do_verify, req_mhz, n_threads, use_i8_mg, use_i8_kv, do_profile)) return 1;
    Tokenizer tok;
    if (!load_tokenizer(&tok, tok_path)) { free_model(&model); return 1; }
    RunState state;
    if (!init_state(&state, &model.cfg, use_i8_kv)) { free_tokenizer(&tok); free_model(&model); return 1; }

    printf("Loaded BitNet b1.58 Looped LM (%s%s D=%u DKV=%u H=%u L=%u H=%u/%u V=%u shift=%u q=%u thr=%d mg=%s kv=%s)\n",
           model.has_mg_lora ? "T4B2 MG+FiLM+LoRA" : "T4B1 Base",
           model.has_mg_lora ? " r4" : "",
           model.cfg.dim, model.cfg.d_kv, model.cfg.hidden, model.cfg.n_loops,
           model.cfg.n_heads, model.cfg.n_kv_heads, model.cfg.vocab_size,
           model.cfg.scale_shift, model.cfg.scale_q_bits,
           model.pool_active ? 2 : 1,
           model.has_mg_lora ? (model.use_int8_mg ? "i8" : "f32") : "none",
           use_i8_kv ? "i8" : "f32");
#ifndef HOST_CPU_ONLY
    if (model.use_fpga || do_verify) {
        printf("Backend: EBAZ4205 V4 BRAM-Resident @ %.1f MHz (preload=%.1f us, 0 B DDR3 weights/loop!)\n",
               model.fpga_mhz, model.preload_us);
    } else
#endif
    {
        printf("Backend: CPU Ternary Reference\n");
    }

    if (do_verify) {
#ifndef HOST_CPU_ONLY
        bool ok = verify_all_7_matrices(&model);
        free_state(&state); free_tokenizer(&tok); free_model(&model);
        return ok ? 0 : 1;
#else
        fprintf(stderr, "--verify requires FPGA build\n");
        free_state(&state); free_tokenizer(&tok); free_model(&model);
        return 1;
#endif
    }

    if (bench_path) {
        bool ok = run_onboard_bench(&model, &state, &tok, bench_path);
        free_state(&state); free_tokenizer(&tok); free_model(&model);
        return ok ? 0 : 1;
    }

    bool greedy_fast = (temp <= 0.0f && !no_eos);
    const int V = (int)model.cfg.vocab_size;

    if (do_repl) {
        char line[2048];
        int prompt_ids[4096];
        printf("Interactive REPL ready (StreamingLLM sink=%d, window=%d; type 'quit' to exit).\n",
               SLIDE_SINK, MAX_SEQ - SLIDE_SINK);
        while (1) {
            printf("\n> ");
            fflush(stdout);
            if (!fgets(line, sizeof(line), stdin)) break;
            size_t len = strlen(line);
            while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
            if (len == 0) continue;
            if (strcmp(line, "quit") == 0 || strcmp(line, "exit") == 0) break;

            reset_state(&state, &model.cfg);
            int n_prompt = encode_text(&tok, line, prompt_ids, 4094);
            if (n_prompt <= 0) continue;
            int lim = max_new;

            printf("%s", line);
            fflush(stdout);

            int cache_pos = 0, slides = 0;
            double t_pf0 = now_sec();
            int next_tok = 0;
            for (int i = 0; i < n_prompt; i++) {
                if (cache_pos >= MAX_SEQ) {
                    compact_kv_cache(&model, &state);
                    cache_pos -= SLIDE_SHIFT;
                    slides++;
                }
                bool last = (i == n_prompt - 1);
                int pred = forward_token(&model, &state, prompt_ids[i], cache_pos, last, greedy_fast);
                cache_pos++;
                if (last) next_tok = pick_next_token(&state, V, pred, temp, topp, no_eos);
            }
            double t_pf = now_sec() - t_pf0;

            int n_gen = 0;
            double t_dec0 = now_sec();
            while (n_gen < lim) {
                if (next_tok == 0 && !no_eos) break;
                fwrite(tok.tok_str[next_tok], 1, tok.tok_len[next_tok], stdout);
                fflush(stdout);
                n_gen++;
                if (n_gen >= lim) break;
                if (cache_pos >= MAX_SEQ) {
                    compact_kv_cache(&model, &state);
                    cache_pos -= SLIDE_SHIFT;
                    slides++;
                }
                int pred = forward_token(&model, &state, next_tok, cache_pos, true, greedy_fast);
                cache_pos++;
                next_tok = pick_next_token(&state, V, pred, temp, topp, no_eos);
            }
            double t_dec = now_sec() - t_dec0;
            printf("\n[prefill %.1f tok/s | decode %d tok @ %.1f tok/s | slides=%d]\n",
                   t_pf > 0 ? n_prompt / t_pf : 0.0, n_gen, t_dec > 0 ? n_gen / t_dec : 0.0, slides);
        }
        free_state(&state); free_tokenizer(&tok); free_model(&model);
        return 0;
    }

    int prompt_ids[4096];
    int n_prompt = encode_text(&tok, prompt, prompt_ids, 4094);
    if (n_prompt <= 0) { fprintf(stderr, "Empty prompt\n"); return 1; }

    printf("Prompt (%d tok): %s", n_prompt, prompt);
    fflush(stdout);

    int cache_pos = 0, slides = 0;
    double t_pf0 = now_sec();
    int next_tok = 0;
    for (int i = 0; i < n_prompt; i++) {
        if (cache_pos >= MAX_SEQ) {
            compact_kv_cache(&model, &state);
            cache_pos -= SLIDE_SHIFT;
            slides++;
        }
        bool last = (i == n_prompt - 1);
        int pred = forward_token(&model, &state, prompt_ids[i], cache_pos, last, greedy_fast);
        cache_pos++;
        if (last) next_tok = pick_next_token(&state, V, pred, temp, topp, no_eos);
    }
    double t_pf = now_sec() - t_pf0;

    int n_gen = 0;
    double t_dec0 = now_sec();
    while (n_gen < max_new) {
        if (next_tok == 0 && !no_eos) break;
        fwrite(tok.tok_str[next_tok], 1, tok.tok_len[next_tok], stdout);
        fflush(stdout);
        n_gen++;
        if (n_gen >= max_new) break;
        if (cache_pos >= MAX_SEQ) {
            compact_kv_cache(&model, &state);
            cache_pos -= SLIDE_SHIFT;
            slides++;
        }
        int pred = forward_token(&model, &state, next_tok, cache_pos, true, greedy_fast);
        cache_pos++;
        next_tok = pick_next_token(&state, V, pred, temp, topp, no_eos);
    }
    double t_dec = now_sec() - t_dec0;
    printf("\n\n--- Telemetry ---\n");
    printf("Prefill : %3d tokens in %6.3f s (%.1f tok/s)\n", n_prompt, t_pf, t_pf > 0 ? n_prompt / t_pf : 0.0);
    printf("Decode  : %3d tokens in %6.3f s (%.1f tok/s)\n", n_gen, t_dec, t_dec > 0 ? n_gen / t_dec : 0.0);
    if (slides > 0) {
        printf("Slides  : %d compactions (StreamingLLM sink=%d, shift=%d, window=%d)\n",
               slides, SLIDE_SINK, SLIDE_SHIFT, MAX_SEQ - SLIDE_SINK);
    }
    if (model.do_profile) {
        double t_tot = t_pf + t_dec;
        double t_gemv = model.use_fpga ? model.t_gemv_fpga : model.t_gemv_cpu;
        double t_other = t_tot - t_gemv - model.t_lm_head - model.t_gqa - model.t_mg_lora;
        if (t_other < 0.0) t_other = 0.0;
        printf("GEMV    : %6.2f ms (%.1f%%) across %llu calls [%s]\n",
               t_gemv * 1e3, t_tot > 0 ? 100.0 * t_gemv / t_tot : 0.0,
               (unsigned long long)model.gemv_calls, model.use_fpga ? "V4 BRAM" : "CPU");
        printf("lm_head : %6.2f ms (%.1f%%) [%d thr, 4-row NEON INT8]\n",
               model.t_lm_head * 1e3, t_tot > 0 ? 100.0 * model.t_lm_head / t_tot : 0.0,
               model.pool_active ? 2 : 1);
        printf("GQA     : %6.2f ms (%.1f%%) | MG+LoRA: %6.2f ms (%.1f%%) | Other: %6.2f ms (%.1f%%)\n",
               model.t_gqa * 1e3, t_tot > 0 ? 100.0 * model.t_gqa / t_tot : 0.0,
               model.t_mg_lora * 1e3, t_tot > 0 ? 100.0 * model.t_mg_lora / t_tot : 0.0,
               t_other * 1e3, t_tot > 0 ? 100.0 * t_other / t_tot : 0.0);
    } else {
        printf("GEMV    : %llu calls [%s] (add --profile for per-op breakdown)\n",
               (unsigned long long)model.gemv_calls, model.use_fpga ? "V4 BRAM" : "CPU");
    }

    free_state(&state); free_tokenizer(&tok); free_model(&model);
    return 0;
}
