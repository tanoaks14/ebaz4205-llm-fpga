/*
 * smollm_run.c — SmolLM2-135M-Instruct Inference Engine for EBAZ4205 V3 Dual-HP NPU
 *
 * Host x86_64 build:
 *   gcc -O3 -DHOST_CPU_ONLY -std=c99 -Wall -Wextra smollm_run.c -o /tmp/smollm_run_host -lm
 *
 * EBAZ4205 ARMv7 + V3 FPGA build:
 *   gcc -O3 -mfpu=neon -mfloat-abi=hard -ffast-math -std=c99 -Wall smollm_run.c -o smollm_run -lm
 *
 * Runs exact LlamaForCausalLM (dim=576, hidden=1536, 30 layers, 9Q/3KV GQA,
 * half-split RoPE theta=100000, RMSNorm eps=1e-5, tied Q4G64 embed/lm_head).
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
#define DMA_ARENA_BYTES (96u * 1024u * 1024u)
#define WB0_OFFSET      (95u * 1024u * 1024u)
#define WB1_OFFSET      (WB0_OFFSET + 65536u)
#define WB_OFFSET       WB0_OFFSET
#define WB0_PHYS        (DMA_PHYS + WB0_OFFSET)
#define WB1_PHYS        (DMA_PHYS + WB1_OFFSET)

#define REG_CTRL        (0x00 / 4)
#define REG_STATUS      (0x04 / 4)
#define REG_W_BASE      (0x08 / 4)
#define REG_ROWS        (0x0C / 4)
#define REG_GROUPS      (0x10 / 4)
#define REG_SHIFT       (0x14 / 4)
#define REG_CYCLES      (0x18 / 4)
#define REG_VERSION     (0x1C / 4)
#define REG_BEATS       (0x20 / 4)
#define REG_Y_BASE      (0x24 / 4)
#define REG_WB_CYC      (0x34 / 4)
#define X_BRAM          (0x4000 / 4)

#define CTRL_START      (1u << 0)
#define CTRL_DUAL       (1u << 2)
#define CTRL_WB         (1u << 3)
#define EXPECT_VERSION  0x51340300u

#define MAX_SEQ         512
#define MERGE_HASH_SIZE 131072u
#define MERGE_EMPTY     0xFFFFFFFFFFFFFFFFULL

#define LM_HEAD_TILE    2048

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
/* Model File Header (SQ4B v2, 64 bytes)                                     */
/* ------------------------------------------------------------------------- */
typedef struct {
    char     magic[4];
    uint32_t version;
    uint32_t dim;
    uint32_t hidden_dim;
    uint32_t n_layers;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t vocab_size;
    float    rope_theta;
    float    rms_eps;
    uint32_t q4_bytes;
    uint32_t norm_bytes;
    uint32_t scale_shift;
    uint8_t  pad[12];
} SQ4BHeader;

/* ------------------------------------------------------------------------- */
/* BPE Tokenizer (STOK)                                                      */
/* ------------------------------------------------------------------------- */
typedef struct {
    uint64_t key;
    uint32_t rank;
    uint32_t merged_id;
} MergeEntry;

typedef struct {
    uint32_t    vocab_size;
    uint32_t    num_merges;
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
        fclose(f);
        return false;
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

    t->ht = malloc(MERGE_HASH_SIZE * sizeof(MergeEntry));
    if (!t->ht) { fclose(f); return false; }
    for (uint32_t i = 0; i < MERGE_HASH_SIZE; i++) t->ht[i].key = MERGE_EMPTY;

    for (uint32_t r = 0; r < t->num_merges; r++) {
        uint32_t pair[3];
        if (fread(pair, 4, 3, f) != 3) { fclose(f); return false; }
        uint64_t key = ((uint64_t)pair[0] << 32) | (uint64_t)pair[1];
        uint32_t idx = hash_u64(key) & (MERGE_HASH_SIZE - 1u);
        while (t->ht[idx].key != MERGE_EMPTY && t->ht[idx].key != key) {
            idx = (idx + 1u) & (MERGE_HASH_SIZE - 1u);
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
    uint32_t idx = hash_u64(key) & (MERGE_HASH_SIZE - 1u);
    while (t->ht[idx].key != MERGE_EMPTY) {
        if (t->ht[idx].key == key) {
            *rank_out = t->ht[idx].rank;
            *merged_out = t->ht[idx].merged_id;
            return true;
        }
        idx = (idx + 1u) & (MERGE_HASH_SIZE - 1u);
    }
    return false;
}

static inline bool is_ascii_letter(unsigned char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}
static inline bool is_ascii_digit(unsigned char c) {
    return (c >= '0' && c <= '9');
}
static inline bool is_ws(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}
static inline bool is_letter_byte(unsigned char c) {
    return is_ascii_letter(c) || c >= 0x80;
}

static int encode_chunk(const Tokenizer *t, const unsigned char *s, int len, int *out, int max_out) {
    if (len <= 0) return 0;
    int buf[512];
    int n = 0;
    if (len > 512) {
        /* Fallback for huge chunk */
        for (int i = 0; i < len && i < max_out; i++) out[i] = (int)t->byte_to_id[s[i]];
        return (len < max_out) ? len : max_out;
    }
    for (int i = 0; i < len; i++) buf[n++] = (int)t->byte_to_id[s[i]];

    while (n >= 2) {
        uint32_t best_rank = 0xFFFFFFFFu;
        uint32_t best_merged = 0;
        int best_pos = -1;
        for (int i = 0; i < n - 1; i++) {
            uint32_t rk, mg;
            if (lookup_merge(t, (uint32_t)buf[i], (uint32_t)buf[i + 1], &rk, &mg)) {
                if (rk < best_rank) {
                    best_rank = rk;
                    best_merged = mg;
                    best_pos = i;
                }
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

static int encode_plain(const Tokenizer *t, const char *text, int len, int *out, int max_out) {
    const unsigned char *s = (const unsigned char *)text;
    int i = 0, n_out = 0;
    while (i < len && n_out < max_out) {
        unsigned char c = s[i];

        /* Individual digit (SmolLM2 uses Digits(individual_digits=True)) */
        if (is_ascii_digit(c)) {
            n_out += encode_chunk(t, s + i, 1, out + n_out, max_out - n_out);
            i += 1;
            continue;
        }

        /* Common English contractions: 's 't 're 've 'm 'll 'd */
        if (c == '\'' && i + 1 < len) {
            unsigned char n1 = (unsigned char)tolower(s[i + 1]);
            unsigned char n2 = (i + 2 < len) ? (unsigned char)tolower(s[i + 2]) : 0;
            if (n1 == 's' || n1 == 't' || n1 == 'm' || n1 == 'd') {
                n_out += encode_chunk(t, s + i, 2, out + n_out, max_out - n_out);
                i += 2;
                continue;
            }
            if ((n1 == 'r' && n2 == 'e') || (n1 == 'v' && n2 == 'e') || (n1 == 'l' && n2 == 'l')) {
                n_out += encode_chunk(t, s + i, 3, out + n_out, max_out - n_out);
                i += 3;
                continue;
            }
        }

        /* Optional single space + letters */
        if (c == ' ' && i + 1 < len && is_letter_byte(s[i + 1])) {
            int j = i + 2;
            while (j < len && is_letter_byte(s[j])) j++;
            n_out += encode_chunk(t, s + i, j - i, out + n_out, max_out - n_out);
            i = j;
            continue;
        }
        if (is_letter_byte(c)) {
            int j = i + 1;
            while (j < len && is_letter_byte(s[j])) j++;
            n_out += encode_chunk(t, s + i, j - i, out + n_out, max_out - n_out);
            i = j;
            continue;
        }

        /* Optional single space + punctuation (non-ws, non-letter, non-digit) */
        if (c == ' ' && i + 1 < len && !is_ws(s[i + 1]) && !is_letter_byte(s[i + 1]) && !is_ascii_digit(s[i + 1])) {
            int j = i + 2;
            while (j < len && !is_ws(s[j]) && !is_letter_byte(s[j]) && !is_ascii_digit(s[j])) j++;
            n_out += encode_chunk(t, s + i, j - i, out + n_out, max_out - n_out);
            i = j;
            continue;
        }
        if (!is_ws(c)) {
            int j = i + 1;
            while (j < len && !is_ws(s[j]) && !is_letter_byte(s[j]) && !is_ascii_digit(s[j])) j++;
            n_out += encode_chunk(t, s + i, j - i, out + n_out, max_out - n_out);
            i = j;
            continue;
        }

        /* Whitespace runs (GPT-2 style: keep trailing newline/space boundary clean) */
        int j = i + 1;
        while (j < len && is_ws(s[j])) j++;
        if (j < len && s[j - 1] == ' ' && j - i > 1) {
            /* Leave last single space attached to the following word/punct */
            n_out += encode_chunk(t, s + i, j - 1 - i, out + n_out, max_out - n_out);
            i = j - 1;
        } else {
            n_out += encode_chunk(t, s + i, j - i, out + n_out, max_out - n_out);
            i = j;
        }
    }
    return n_out;
}

static int encode_text(const Tokenizer *t, const char *text, int *out, int max_out) {
    static const struct { const char *str; int id; } specials[] = {
        { "<|im_start|>",   1 },
        { "<|im_end|>",     2 },
        { "<|endoftext|>",  0 },
    };
    const int n_spec = 3;
    int len = (int)strlen(text);
    int pos = 0, seg_start = 0, n_out = 0;

    while (pos < len && n_out < max_out) {
        int hit = -1;
        for (int k = 0; k < n_spec; k++) {
            int sl = (int)strlen(specials[k].str);
            if (pos + sl <= len && memcmp(text + pos, specials[k].str, (size_t)sl) == 0) {
                hit = k;
                break;
            }
        }
        if (hit >= 0) {
            if (pos > seg_start) {
                n_out += encode_plain(t, text + seg_start, pos - seg_start, out + n_out, max_out - n_out);
            }
            if (n_out < max_out) out[n_out++] = specials[hit].id;
            pos += (int)strlen(specials[hit].str);
            seg_start = pos;
        } else {
            pos++;
        }
    }
    if (len > seg_start && n_out < max_out) {
        n_out += encode_plain(t, text + seg_start, len - seg_start, out + n_out, max_out - n_out);
    }
    return n_out;
}

/* ------------------------------------------------------------------------- */
/* Q4G64 Runtime & FPGA Handle                                               */
/* ------------------------------------------------------------------------- */
typedef struct {
    SQ4BHeader cfg;
    float     *norm_buf;
    float    **attn_norm;
    float    **ffn_norm;
    float     *final_norm;

    /* Q4G64 weight buffer (virtual + physical offset base) */
    uint8_t   *q4_virt;
    uint32_t   q4_phys_base;
    size_t     off_embed;
    size_t    *off_q, *off_k, *off_v, *off_o;
    size_t    *off_gate, *off_up, *off_down;

    /* Hardware mappings (NULL when CPU-only) */
    bool                use_fpga;
    int                 mem_fd;
    volatile uint32_t  *npu_reg;
    volatile uint32_t  *slcr_reg;
    int32_t            *y_wb_virt[2];
    uint32_t            y_wb_phys[2];
    double              fpga_mhz;

    /* X_BRAM cache to avoid redundant writes across Q/K/V, gate/up, lm_head tiles */
    int8_t  x_cache[4096];
    int     x_cache_len;

    /* Telemetry */
    double  t_gemv_fpga;
    double  t_gemv_cpu;
    uint64_t gemv_calls;
} Model;

static inline int32_t sx4(uint8_t nib) {
    int32_t v = nib & 0x0F;
    return (v & 8) ? (v - 16) : v;
}

static void dequant_embed_row(const Model *m, int token_id, float *out) {
    int G = (int)(m->cfg.dim / 64);
    const uint64_t *rp = (const uint64_t *)(m->q4_virt + m->off_embed) + (size_t)token_id * (size_t)G * 5;
    for (int g = 0; g < G; g++) {
        int32_t sc_q = (int32_t)(rp[0] & 0xFFFFFFFFu);
        float sc_fp = (float)sc_q * (1.0f / 1048576.0f);
        for (int b = 0; b < 4; b++) {
            uint64_t wb = rp[1 + b];
            for (int i = 0; i < 16; i++) {
                out[g * 64 + b * 16 + i] = (float)sx4((uint8_t)(wb >> (i * 4))) * sc_fp;
            }
        }
        rp += 5;
    }
}

#if defined(__ARM_NEON)
static inline float32x4_t fast_exp4_neon(float32x4_t x) {
    const float32x4_t lo = vdupq_n_f32(-88.0f);
    const float32x4_t hi = vdupq_n_f32(88.0f);
    x = vmaxq_f32(vminq_f32(x, hi), lo);

    const float32x4_t log2e = vdupq_n_f32(1.4426950408889634f);
    float32x4_t fx = vmulq_f32(x, log2e);

    /* Exact floor(fx + 0.5f) without ARMv8 vrndnq_f32 */
    float32x4_t t = vaddq_f32(fx, vdupq_n_f32(0.5f));
    int32x4_t   n = vcvtq_s32_f32(t);
    float32x4_t nf = vcvtq_f32_s32(n);
    uint32x4_t  gt = vcgtq_f32(nf, t);
    n  = vaddq_s32(n, vreinterpretq_s32_u32(gt));
    nf = vcvtq_f32_s32(n);

    float32x4_t f = vsubq_f32(fx, nf); /* f in [-0.5, 0.5] */

    /* Horner evaluation of 2^f (5th-order polynomial, < 1e-6 rel err) */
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

static void dequant_i32_to_f32(const int32_t *src, float *dst, int n, float deq) {
#if defined(__ARM_NEON)
    float32x4_t vd = vdupq_n_f32(deq);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        int32x4_t vi = vld1q_s32(src + i);
        vst1q_f32(dst + i, vmulq_f32(vcvtq_f32_s32(vi), vd));
    }
    for (; i < n; i++) dst[i] = (float)src[i] * deq;
#else
    for (int i = 0; i < n; i++) dst[i] = (float)src[i] * deq;
#endif
}

#ifndef HOST_CPU_ONLY
static void dequant_add_i32_to_f32(const int32_t *src, float *acc, int n, float deq) {
#if defined(__ARM_NEON)
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        int32x4_t vi = vld1q_s32(src + i);
        float32x4_t va = vld1q_f32(acc + i);
        vst1q_f32(acc + i, vmlaq_n_f32(va, vcvtq_f32_s32(vi), deq));
    }
    for (; i < n; i++) acc[i] += (float)src[i] * deq;
#else
    for (int i = 0; i < n; i++) acc[i] += (float)src[i] * deq;
#endif
}

static void dequant_silu_i32_to_f32(const int32_t *gate_i32, float *dst, int n, float deq) {
#if defined(__ARM_NEON)
    float32x4_t vd  = vdupq_n_f32(deq);
    float32x4_t one = vdupq_n_f32(1.0f);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t g = vmulq_f32(vcvtq_f32_s32(vld1q_s32(gate_i32 + i)), vd);
        float32x4_t e = fast_exp4_neon(vnegq_f32(g));
        vst1q_f32(dst + i, vmulq_f32(g, fast_rcp4_neon(vaddq_f32(one, e))));
    }
    for (; i < n; i++) {
        float g = (float)gate_i32[i] * deq;
        dst[i] = g / (1.0f + expf(-g));
    }
#else
    for (int i = 0; i < n; i++) {
        float g = (float)gate_i32[i] * deq;
        dst[i] = g / (1.0f + expf(-g));
    }
#endif
}
#endif

static float quantize_act_i8(const float *x, int8_t *xq, int n) {
#if defined(__ARM_NEON)
    float32x4_t vmx = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        vmx = vmaxq_f32(vmx, vabsq_f32(vld1q_f32(x + i)));
    }
    float amax = hmax_f32_neon(vmx);
    for (; i < n; i++) {
        float a = fabsf(x[i]);
        if (a > amax) amax = a;
    }
    float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    float inv = 1.0f / scale;
    float32x4_t vinv  = vdupq_n_f32(inv);
    float32x4_t vhalf = vdupq_n_f32(0.5f);
    int32x4_t   vlo   = vdupq_n_s32(-127);
    int32x4_t   vhi   = vdupq_n_s32(127);
    const uint32x4_t sign_mask = vdupq_n_u32(0x80000000u);
    i = 0;
    for (; i + 8 <= n; i += 8) {
        float32x4_t a0 = vmulq_f32(vld1q_f32(x + i),     vinv);
        float32x4_t a1 = vmulq_f32(vld1q_f32(x + i + 4), vinv);
        float32x4_t r0 = vaddq_f32(a0, vreinterpretq_f32_u32(vorrq_u32(vandq_u32(vreinterpretq_u32_f32(a0), sign_mask), vreinterpretq_u32_f32(vhalf))));
        float32x4_t r1 = vaddq_f32(a1, vreinterpretq_f32_u32(vorrq_u32(vandq_u32(vreinterpretq_u32_f32(a1), sign_mask), vreinterpretq_u32_f32(vhalf))));
        int32x4_t q0 = vmaxq_s32(vminq_s32(vcvtq_s32_f32(r0), vhi), vlo);
        int32x4_t q1 = vmaxq_s32(vminq_s32(vcvtq_s32_f32(r1), vhi), vlo);
        int16x8_t q16 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
        vst1_s8(xq + i, vqmovn_s16(q16));
    }
    for (; i < n; i++) {
        int v = (int)lrintf(x[i] * inv);
        if (v > 127) v = 127;
        if (v < -127) v = -127;
        xq[i] = (int8_t)v;
    }
    return scale;
#else
    float amax = 0.0f;
    for (int i = 0; i < n; i++) {
        float a = fabsf(x[i]);
        if (a > amax) amax = a;
    }
    float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    float inv = 1.0f / scale;
    for (int i = 0; i < n; i++) {
        int v = (int)lrintf(x[i] * inv);
        if (v > 127) v = 127;
        if (v < -127) v = -127;
        xq[i] = (int8_t)v;
    }
    return scale;
#endif
}

#ifndef HOST_CPU_ONLY
static float fused_up_mul_quant(const int32_t *up_i32, const float *silu_gate,
                                float *hb, int8_t *xq, int n, float deq) {
#if defined(__ARM_NEON)
    float32x4_t vd  = vdupq_n_f32(deq);
    float32x4_t vmx = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t u = vmulq_f32(vcvtq_f32_s32(vld1q_s32(up_i32 + i)), vd);
        float32x4_t h = vmulq_f32(vld1q_f32(silu_gate + i), u);
        vst1q_f32(hb + i, h);
        vmx = vmaxq_f32(vmx, vabsq_f32(h));
    }
    float amax = hmax_f32_neon(vmx);
    for (; i < n; i++) {
        float h = silu_gate[i] * ((float)up_i32[i] * deq);
        hb[i] = h;
        float a = fabsf(h);
        if (a > amax) amax = a;
    }
    float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    float inv = 1.0f / scale;
    float32x4_t vinv  = vdupq_n_f32(inv);
    float32x4_t vhalf = vdupq_n_f32(0.5f);
    int32x4_t   vlo   = vdupq_n_s32(-127);
    int32x4_t   vhi   = vdupq_n_s32(127);
    const uint32x4_t sign_mask = vdupq_n_u32(0x80000000u);
    i = 0;
    for (; i + 8 <= n; i += 8) {
        float32x4_t a0 = vmulq_f32(vld1q_f32(hb + i),     vinv);
        float32x4_t a1 = vmulq_f32(vld1q_f32(hb + i + 4), vinv);
        float32x4_t r0 = vaddq_f32(a0, vreinterpretq_f32_u32(vorrq_u32(vandq_u32(vreinterpretq_u32_f32(a0), sign_mask), vreinterpretq_u32_f32(vhalf))));
        float32x4_t r1 = vaddq_f32(a1, vreinterpretq_f32_u32(vorrq_u32(vandq_u32(vreinterpretq_u32_f32(a1), sign_mask), vreinterpretq_u32_f32(vhalf))));
        int32x4_t q0 = vmaxq_s32(vminq_s32(vcvtq_s32_f32(r0), vhi), vlo);
        int32x4_t q1 = vmaxq_s32(vminq_s32(vcvtq_s32_f32(r1), vhi), vlo);
        int16x8_t q16 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
        vst1_s8(xq + i, vqmovn_s16(q16));
    }
    for (; i < n; i++) {
        int v = (int)lrintf(hb[i] * inv);
        if (v > 127) v = 127;
        if (v < -127) v = -127;
        xq[i] = (int8_t)v;
    }
    return scale;
#else
    for (int i = 0; i < n; i++) hb[i] = silu_gate[i] * ((float)up_i32[i] * deq);
    return quantize_act_i8(hb, xq, n);
#endif
}
#endif

static void argmax_i32_scan(const int32_t *src, int n, int base, int32_t *best_val, int *best_id) {
    int32_t bv = *best_val;
    int     bi = *best_id;
#if defined(__ARM_NEON)
    int32x4_t vbv = vdupq_n_s32(bv);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        int32x4_t v = vld1q_s32(src + i);
        uint32x4_t cmp = vcgtq_s32(v, vbv);
        uint32x2_t any = vorr_u32(vget_low_u32(cmp), vget_high_u32(cmp));
        if ((vget_lane_u32(any, 0) | vget_lane_u32(any, 1)) != 0u) {
            for (int k = 0; k < 4; k++) {
                int32_t val = src[i + k];
                if (val > bv) { bv = val; bi = base + i + k; }
            }
            vbv = vdupq_n_s32(bv);
        }
    }
    for (; i < n; i++) {
        if (src[i] > bv) { bv = src[i]; bi = base + i; }
    }
#else
    for (int i = 0; i < n; i++) {
        if (src[i] > bv) { bv = src[i]; bi = base + i; }
    }
#endif
    *best_val = bv;
    *best_id  = bi;
}

static void gemv_cpu_i32(const uint64_t *w, const int8_t *x, int32_t *y, int M, int G, int shift) {
    for (int m = 0; m < M; m++) {
        int64_t rs = 0;
        const uint64_t *rp = w + (size_t)m * (size_t)G * 5;
        for (int g = 0; g < G; g++) {
            int32_t sc = (int32_t)(rp[0] & 0xFFFFFFFFu);
            int32_t gd = 0;
            for (int b = 0; b < 4; b++) {
                uint64_t wb = rp[1 + b];
                const int8_t *xb = x + g * 64 + b * 16;
                for (int i = 0; i < 16; i++) {
                    gd += sx4((uint8_t)(wb >> (i * 4))) * (int32_t)xb[i];
                }
            }
            rs += (int64_t)gd * (int64_t)sc;
            rp += 5;
        }
        y[m] = (int32_t)(rs >> shift);
    }
}

#ifndef HOST_CPU_ONLY
static void v3_load_x(Model *m, const int8_t *x, int K) {
    double t0 = now_sec();
    const uint32_t *xw = (const uint32_t *)x;
    volatile uint32_t *xb = m->npu_reg + X_BRAM;
    int words = K / 4;
    for (int i = 0; i < words; i++) xb[i] = xw[i];
    m->t_gemv_fpga += (now_sec() - t0);
}

static inline void v3_launch(Model *m, size_t w_off, int M, int K, int buf_idx) {
    double t0 = now_sec();
    m->npu_reg[REG_W_BASE] = m->q4_phys_base + (uint32_t)w_off;
    m->npu_reg[REG_Y_BASE] = m->y_wb_phys[buf_idx & 1];
    m->npu_reg[REG_ROWS]   = (uint32_t)M;
    m->npu_reg[REG_GROUPS] = (uint32_t)(K / 64);
    m->npu_reg[REG_SHIFT]  = m->cfg.scale_shift;
    __sync_synchronize();
    m->npu_reg[REG_CTRL]   = CTRL_START | CTRL_DUAL | CTRL_WB;
    m->t_gemv_fpga += (now_sec() - t0);
    m->gemv_calls++;
}

static inline void v3_wait(Model *m) {
    double t0 = now_sec();
    while ((m->npu_reg[REG_STATUS] & 2u) == 0u) {}
    __sync_synchronize();
    m->t_gemv_fpga += (now_sec() - t0);
}

static void gemv_v3_i32(Model *m, size_t w_off, const int8_t *x, int32_t *y_out, int M, int K, bool use_y_out) {
    if (m->x_cache_len != K || memcmp(m->x_cache, x, (size_t)K) != 0) {
        v3_load_x(m, x, K);
        memcpy(m->x_cache, x, (size_t)K);
        m->x_cache_len = K;
    }
    v3_launch(m, w_off, M, K, 0);
    v3_wait(m);
    if (use_y_out && y_out) {
        memcpy(y_out, m->y_wb_virt[0], (size_t)M * sizeof(int32_t));
    }
}
#endif

static void gemv_fp(Model *m, size_t w_off, const int8_t *x, float x_scale, float *y, int M, int K) {
    static int32_t y_tmp[4096];
    float deq = x_scale * ldexpf(1.0f, (int)m->cfg.scale_shift - 20);
#ifndef HOST_CPU_ONLY
    if (m->use_fpga) {
        gemv_v3_i32(m, w_off, x, NULL, M, K, false);
        dequant_i32_to_f32(m->y_wb_virt[0], y, M, deq);
        return;
    }
#endif
    double t0 = now_sec();
    gemv_cpu_i32((const uint64_t *)(m->q4_virt + w_off), x, y_tmp, M, K / 64, (int)m->cfg.scale_shift);
    dequant_i32_to_f32(y_tmp, y, M, deq);
    m->t_gemv_cpu += (now_sec() - t0);
    m->gemv_calls++;
}

static bool load_model(Model *m, const char *path, bool force_cpu, bool need_fpga, int req_mhz) {
    memset(m, 0, sizeof(*m));
    m->mem_fd = -1;
    m->x_cache_len = -1;
    m->fpga_mhz = 100.0;

    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return false; }

    if (fread(&m->cfg, sizeof(SQ4BHeader), 1, f) != 1) {
        fprintf(stderr, "Failed to read SQ4B header\n");
        fclose(f); return false;
    }
    if (memcmp(m->cfg.magic, "SQ4B", 4) != 0 || m->cfg.version != 2) {
        fprintf(stderr, "Unsupported model format (expected SQ4B v2, got %.4s v%u)\n",
                m->cfg.magic, m->cfg.version);
        fclose(f); return false;
    }
    if (m->cfg.q4_bytes > WB_OFFSET) {
        fprintf(stderr, "Model q4_bytes=%u exceeds reserved DMA arena (%u)\n", m->cfg.q4_bytes, WB_OFFSET);
        fclose(f); return false;
    }

    uint32_t L = m->cfg.n_layers;
    uint32_t D = m->cfg.dim;
    uint32_t H = m->cfg.hidden_dim;
    uint32_t V = m->cfg.vocab_size;
    uint32_t kv_dim = (D / m->cfg.n_heads) * m->cfg.n_kv_heads;

    m->norm_buf = malloc(m->cfg.norm_bytes);
    m->attn_norm = calloc(L, sizeof(float *));
    m->ffn_norm  = calloc(L, sizeof(float *));
    m->off_q     = calloc(L, sizeof(size_t));
    m->off_k     = calloc(L, sizeof(size_t));
    m->off_v     = calloc(L, sizeof(size_t));
    m->off_o     = calloc(L, sizeof(size_t));
    m->off_gate  = calloc(L, sizeof(size_t));
    m->off_up    = calloc(L, sizeof(size_t));
    m->off_down  = calloc(L, sizeof(size_t));
    if (!m->norm_buf || !m->attn_norm || !m->ffn_norm) { fclose(f); return false; }

    if (fread(m->norm_buf, 1, m->cfg.norm_bytes, f) != m->cfg.norm_bytes) {
        fprintf(stderr, "Short read on norm section\n");
        fclose(f); return false;
    }
    float *np = m->norm_buf;
    for (uint32_t l = 0; l < L; l++) {
        m->attn_norm[l] = np; np += D;
        m->ffn_norm[l]  = np; np += D;
    }
    m->final_norm = np;

    size_t off = 0;
    m->off_embed = off; off += (size_t)V * (D / 64) * 40;
    for (uint32_t l = 0; l < L; l++) {
        m->off_q[l]    = off; off += (size_t)D * (D / 64) * 40;
        m->off_k[l]    = off; off += (size_t)kv_dim * (D / 64) * 40;
        m->off_v[l]    = off; off += (size_t)kv_dim * (D / 64) * 40;
        m->off_o[l]    = off; off += (size_t)D * (D / 64) * 40;
        m->off_gate[l] = off; off += (size_t)H * (D / 64) * 40;
        m->off_up[l]   = off; off += (size_t)H * (D / 64) * 40;
        m->off_down[l] = off; off += (size_t)D * (H / 64) * 40;
    }
    if (off != m->cfg.q4_bytes) {
        fprintf(stderr, "Q4 layout mismatch: computed %zu vs header %u\n", off, m->cfg.q4_bytes);
        fclose(f); return false;
    }

#ifndef HOST_CPU_ONLY
    if (!force_cpu || need_fpga) {
        m->mem_fd = open("/dev/mem", O_RDWR | O_SYNC);
        if (m->mem_fd < 0) { perror("open /dev/mem"); fclose(f); return false; }

        m->slcr_reg = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, m->mem_fd, SLCR_BASE);
        m->npu_reg  = mmap(NULL, NPU_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, m->mem_fd, NPU_BASE);
        uint8_t *arena = mmap(NULL, DMA_ARENA_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, m->mem_fd, DMA_PHYS);
        if (m->slcr_reg == MAP_FAILED || m->npu_reg == MAP_FAILED || arena == MAP_FAILED) {
            perror("mmap hardware");
            fclose(f); return false;
        }

        /* Configure PL FCLK0 */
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
            fprintf(stderr, "ERROR: expected NPU V3 VERSION 0x%08x, got 0x%08x\n", EXPECT_VERSION, ver);
            fclose(f); return false;
        }

        m->q4_virt      = arena;
        m->q4_phys_base = DMA_PHYS;
        m->y_wb_virt[0] = (int32_t *)(arena + WB0_OFFSET);
        m->y_wb_virt[1] = (int32_t *)(arena + WB1_OFFSET);
        m->y_wb_phys[0] = WB0_PHYS;
        m->y_wb_phys[1] = WB1_PHYS;
        m->use_fpga     = !force_cpu;

        /* Stream weights through a 1 MiB cached scratch buffer using 64-bit aligned stores */
        const size_t chunk_sz = 1024u * 1024u;
        uint8_t *scratch = malloc(chunk_sz);
        if (!scratch) { fclose(f); return false; }
        size_t rem = m->cfg.q4_bytes, dst_off = 0;
        while (rem > 0) {
            size_t got = fread(scratch, 1, (rem < chunk_sz) ? rem : chunk_sz, f);
            if (got == 0) {
                fprintf(stderr, "Short read on Q4 weights at %zu/%u\n", dst_off, m->cfg.q4_bytes);
                free(scratch); fclose(f); return false;
            }
            uint64_t *dst64 = (uint64_t *)(m->q4_virt + dst_off);
            const uint64_t *src64 = (const uint64_t *)scratch;
            size_t n64 = got / 8;
            for (size_t i = 0; i < n64; i++) dst64[i] = src64[i];
            if (got & 7u) memcpy(m->q4_virt + dst_off + n64 * 8, scratch + n64 * 8, got & 7u);
            dst_off += got;
            rem -= got;
        }
        free(scratch);
        __sync_synchronize();
        fclose(f);
        return true;
    }
#else
    (void)need_fpga; (void)req_mhz; (void)force_cpu;
#endif

    m->q4_virt = malloc(m->cfg.q4_bytes);
    if (!m->q4_virt) { fprintf(stderr, "OOM allocating %u bytes\n", m->cfg.q4_bytes); fclose(f); return false; }
    if (fread(m->q4_virt, 1, m->cfg.q4_bytes, f) != m->cfg.q4_bytes) {
        fprintf(stderr, "Short read on Q4 weights\n");
        fclose(f); return false;
    }
    fclose(f);
    return true;
}

static void free_model(Model *m) {
    free(m->norm_buf);
    free(m->attn_norm);
    free(m->ffn_norm);
    free(m->off_q); free(m->off_k); free(m->off_v); free(m->off_o);
    free(m->off_gate); free(m->off_up); free(m->off_down);
#ifndef HOST_CPU_ONLY
    if (m->mem_fd >= 0) {
        if (m->q4_virt)  munmap(m->q4_virt, DMA_ARENA_BYTES);
        if (m->npu_reg)  munmap((void *)m->npu_reg, NPU_SIZE);
        if (m->slcr_reg) munmap((void *)m->slcr_reg, 4096);
        close(m->mem_fd);
    } else
#endif
    {
        free(m->q4_virt);
    }
}

/* ------------------------------------------------------------------------- */
/* Transformer Run State & Math Kernels                                      */
/* ------------------------------------------------------------------------- */
typedef struct {
    float *x, *xb, *xb2;
    float *q, *k, *v, *att, *hb, *hb2;
    float *k_cache, *v_cache;
    float *cos_tab, *sin_tab;
    float *logits;
    int8_t *xq;
} RunState;

static bool init_state(RunState *s, const SQ4BHeader *c) {
    size_t D = c->dim, H = c->hidden_dim;
    size_t hd = D / c->n_heads;
    size_t kv_dim = hd * c->n_kv_heads;
    size_t half = hd / 2;

    s->x       = calloc(D, sizeof(float));
    s->xb      = calloc(D, sizeof(float));
    s->xb2     = calloc(D, sizeof(float));
    s->q       = calloc(D, sizeof(float));
    s->k       = calloc(kv_dim, sizeof(float));
    s->v       = calloc(kv_dim, sizeof(float));
    s->att     = calloc((size_t)c->n_heads * MAX_SEQ, sizeof(float));
    s->hb      = calloc(H, sizeof(float));
    s->hb2     = calloc(H, sizeof(float));
    s->k_cache = calloc((size_t)c->n_layers * MAX_SEQ * kv_dim, sizeof(float));
    s->v_cache = calloc((size_t)c->n_layers * MAX_SEQ * kv_dim, sizeof(float));
    s->cos_tab = malloc((size_t)MAX_SEQ * half * sizeof(float));
    s->sin_tab = malloc((size_t)MAX_SEQ * half * sizeof(float));
    s->logits  = calloc(c->vocab_size, sizeof(float));
    s->xq      = calloc((H > D) ? H : D, sizeof(int8_t));
    if (!s->k_cache || !s->v_cache || !s->cos_tab || !s->sin_tab || !s->logits) return false;

    for (size_t pos = 0; pos < MAX_SEQ; pos++) {
        for (size_t i = 0; i < half; i++) {
            float inv_freq = 1.0f / powf(c->rope_theta, (float)(2 * i) / (float)hd);
            float ang = (float)pos * inv_freq;
            s->cos_tab[pos * half + i] = cosf(ang);
            s->sin_tab[pos * half + i] = sinf(ang);
        }
    }
    return true;
}

static void free_state(RunState *s) {
    free(s->x); free(s->xb); free(s->xb2);
    free(s->q); free(s->k); free(s->v); free(s->att);
    free(s->hb); free(s->hb2);
    free(s->k_cache); free(s->v_cache);
    free(s->cos_tab); free(s->sin_tab);
    free(s->logits); free(s->xq);
}

static void rmsnorm(float *out, const float *x, const float *w, int n, float eps) {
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
    ss = 1.0f / sqrtf(ss / (float)n + eps);
    float32x4_t vss = vdupq_n_f32(ss);
    i = 0;
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(out + i, vmulq_f32(vld1q_f32(w + i), vmulq_f32(vld1q_f32(x + i), vss)));
    }
    for (; i < n; i++) out[i] = w[i] * (ss * x[i]);
#else
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    ss = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; i++) out[i] = w[i] * (ss * x[i]);
#endif
}

static void softmax(float *x, int n) {
    float mx = x[0];
    for (int i = 1; i < n; i++) if (x[i] > mx) mx = x[i];
    float sum = 0.0f;
    for (int i = 0; i < n; i++) { x[i] = expf(x[i] - mx); sum += x[i]; }
    float inv = 1.0f / sum;
    for (int i = 0; i < n; i++) x[i] *= inv;
}

static inline void saxpy_f32(float *dst, const float *src, float a, int n) {
#if defined(__ARM_NEON)
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(dst + i, vmlaq_n_f32(vld1q_f32(dst + i), vld1q_f32(src + i), a));
    }
    for (; i < n; i++) dst[i] += a * src[i];
#else
    for (int i = 0; i < n; i++) dst[i] += a * src[i];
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

static int forward_token(Model *m, RunState *s, int token, int pos, bool need_logits, bool greedy_fast) {
    const int D = (int)m->cfg.dim;
    const int H = (int)m->cfg.hidden_dim;
    const int L = (int)m->cfg.n_layers;
    const int nH = (int)m->cfg.n_heads;
    const int nKV = (int)m->cfg.n_kv_heads;
    const int hd = D / nH;
    const int half = hd / 2;
    const int kv_dim = nKV * hd;
    const int kv_mul = nH / nKV;
    const float inv_sqrt_hd = 1.0f / sqrtf((float)hd);
    const float shift_scale = ldexpf(1.0f, (int)m->cfg.scale_shift - 20);
    const float *ct = s->cos_tab + pos * half;
    const float *st = s->sin_tab + pos * half;

    dequant_embed_row(m, token, s->x);

    for (int l = 0; l < L; l++) {
        size_t loff = (size_t)l * MAX_SEQ * (size_t)kv_dim;
        float *kc_pos = s->k_cache + loff + (size_t)pos * kv_dim;
        float *vc_pos = s->v_cache + loff + (size_t)pos * kv_dim;

        /* 1. Attention RMSNorm + Q/K/V projections + Half-split RoPE + KV cache */
        rmsnorm(s->xb, s->x, m->attn_norm[l], D, m->cfg.rms_eps);
        float x_sc = quantize_act_i8(s->xb, s->xq, D);
        float deq = x_sc * shift_scale;
        (void)deq;

#ifndef HOST_CPU_ONLY
        if (m->use_fpga) {
            /* Double-buffered overlap: K overlaps dequant+RoPE(Q); V overlaps dequant+RoPE(K)! */
            v3_load_x(m, s->xq, D);
            v3_launch(m, m->off_q[l], D, D, 0);
            v3_wait(m);
            v3_launch(m, m->off_k[l], kv_dim, D, 1);
            dequant_i32_to_f32(m->y_wb_virt[0], s->q, D, deq);
            apply_rope_heads(s->q, nH, hd, ct, st);
            v3_wait(m);
            v3_launch(m, m->off_v[l], kv_dim, D, 0);
            dequant_i32_to_f32(m->y_wb_virt[1], kc_pos, kv_dim, deq);
            apply_rope_heads(kc_pos, nKV, hd, ct, st);
            v3_wait(m);
            dequant_i32_to_f32(m->y_wb_virt[0], vc_pos, kv_dim, deq);
        } else
#endif
        {
            gemv_fp(m, m->off_q[l], s->xq, x_sc, s->q, D, D);
            gemv_fp(m, m->off_k[l], s->xq, x_sc, kc_pos, kv_dim, D);
            gemv_fp(m, m->off_v[l], s->xq, x_sc, vc_pos, kv_dim, D);
            apply_rope_heads(s->q, nH, hd, ct, st);
            apply_rope_heads(kc_pos, nKV, hd, ct, st);
        }

        /* 2. GQA Attention (NEON dot + saxpy) */
        for (int h = 0; h < nH; h++) {
            const float *qh = s->q + h * hd;
            float *att = s->att + h * MAX_SEQ;
            int kvh = h / kv_mul;
            for (int t = 0; t <= pos; t++) {
                const float *kh = s->k_cache + loff + (size_t)t * kv_dim + kvh * hd;
                att[t] = dot_f32(qh, kh, hd) * inv_sqrt_hd;
            }
            softmax(att, pos + 1);
            float *oh = s->xb + h * hd;
            memset(oh, 0, (size_t)hd * sizeof(float));
            for (int t = 0; t <= pos; t++) {
                const float *vh = s->v_cache + loff + (size_t)t * kv_dim + kvh * hd;
                saxpy_f32(oh, vh, att[t], hd);
            }
        }

        /* 3. Output projection + fused dequant residual add */
        x_sc = quantize_act_i8(s->xb, s->xq, D);
        deq = x_sc * shift_scale;
#ifndef HOST_CPU_ONLY
        if (m->use_fpga) {
            v3_load_x(m, s->xq, D);
            v3_launch(m, m->off_o[l], D, D, 0);
            v3_wait(m);
            dequant_add_i32_to_f32(m->y_wb_virt[0], s->x, D, deq);
        } else
#endif
        {
            gemv_fp(m, m->off_o[l], s->xq, x_sc, s->xb2, D, D);
            for (int i = 0; i < D; i++) s->x[i] += s->xb2[i];
        }

        /* 4. FFN RMSNorm + Gate/Up + overlapped NEON SwiGLU + fused quant + Down + residual */
        rmsnorm(s->xb, s->x, m->ffn_norm[l], D, m->cfg.rms_eps);
        x_sc = quantize_act_i8(s->xb, s->xq, D);
        deq = x_sc * shift_scale;
#ifndef HOST_CPU_ONLY
        if (m->use_fpga) {
            v3_load_x(m, s->xq, D);
            v3_launch(m, m->off_gate[l], H, D, 0);
            v3_wait(m);
            v3_launch(m, m->off_up[l], H, D, 1);
            /* While FPGA computes up_proj (~340 us), CPU computes NEON silu(gate) on wb0! */
            dequant_silu_i32_to_f32(m->y_wb_virt[0], s->hb, H, deq);
            v3_wait(m);
            float h_sc = fused_up_mul_quant(m->y_wb_virt[1], s->hb, s->hb2, s->xq, H, deq);
            v3_load_x(m, s->xq, H);
            v3_launch(m, m->off_down[l], D, H, 0);
            v3_wait(m);
            dequant_add_i32_to_f32(m->y_wb_virt[0], s->x, D, h_sc * shift_scale);
        } else
#endif
        {
            gemv_fp(m, m->off_gate[l], s->xq, x_sc, s->hb, H, D);
            gemv_fp(m, m->off_up[l],   s->xq, x_sc, s->hb2, H, D);
            for (int i = 0; i < H; i++) {
                float g = s->hb[i];
                s->hb[i] = (g / (1.0f + expf(-g))) * s->hb2[i];
            }
            float h_sc = quantize_act_i8(s->hb, s->xq, H);
            gemv_fp(m, m->off_down[l], s->xq, h_sc, s->xb2, D, H);
            for (int i = 0; i < D; i++) s->x[i] += s->xb2[i];
        }
    }

    if (!need_logits) {
#ifndef HOST_CPU_ONLY
        if (m->use_fpga) m->x_cache_len = -1;
#endif
        return 0;
    }

    /* 5. Final RMSNorm + Double-Buffered Tiled LM Head (24 x 2048, X_BRAM loaded once!) */
    rmsnorm(s->xb, s->x, m->final_norm, D, m->cfg.rms_eps);
    float x_sc = quantize_act_i8(s->xb, s->xq, D);
    const int V = (int)m->cfg.vocab_size;
    const int n_tiles = (V + LM_HEAD_TILE - 1) / LM_HEAD_TILE;
    const size_t tile_bytes = (size_t)LM_HEAD_TILE * (size_t)(D / 64) * 40;
    float deq = x_sc * shift_scale;

    int best_id = 0;
    int32_t best_i32 = -2147483647 - 1;

#ifndef HOST_CPU_ONLY
    if (m->use_fpga) {
        v3_load_x(m, s->xq, D);
        int rows0 = (V < LM_HEAD_TILE) ? V : LM_HEAD_TILE;
        v3_launch(m, m->off_embed, rows0, D, 0);
        for (int t = 0; t < n_tiles; t++) {
            int base = t * LM_HEAD_TILE;
            int rows = (V - base < LM_HEAD_TILE) ? (V - base) : LM_HEAD_TILE;
            v3_wait(m);
            if (t + 1 < n_tiles) {
                int nb = (t + 1) * LM_HEAD_TILE;
                int nr = (V - nb < LM_HEAD_TILE) ? (V - nb) : LM_HEAD_TILE;
                v3_launch(m, m->off_embed + (size_t)(t + 1) * tile_bytes, nr, D, (t + 1) & 1);
            }
            const int32_t *src = m->y_wb_virt[t & 1];
            if (greedy_fast) {
                argmax_i32_scan(src, rows, base, &best_i32, &best_id);
            } else {
                dequant_i32_to_f32(src, s->logits + base, rows, deq);
            }
        }
        m->x_cache_len = -1; /* invalidate since v3_load_x bypassed cache */
        return best_id;
    }
#endif

    static int32_t tile_i32[LM_HEAD_TILE];
    for (int t = 0; t < n_tiles; t++) {
        int base = t * LM_HEAD_TILE;
        int rows = (V - base < LM_HEAD_TILE) ? (V - base) : LM_HEAD_TILE;
        size_t woff = m->off_embed + (size_t)t * tile_bytes;
        double tc0 = now_sec();
        gemv_cpu_i32((const uint64_t *)(m->q4_virt + woff), s->xq, tile_i32, rows, D / 64, (int)m->cfg.scale_shift);
        m->t_gemv_cpu += (now_sec() - tc0);
        m->gemv_calls++;
        if (greedy_fast) {
            argmax_i32_scan(tile_i32, rows, base, &best_i32, &best_id);
        } else {
            dequant_i32_to_f32(tile_i32, s->logits + base, rows, deq);
        }
    }
    return best_id;
}

#ifndef HOST_CPU_ONLY
static bool verify_fpga_vs_cpu(Model *m, RunState *s) {
    const int D = (int)m->cfg.dim;
    const int H = (int)m->cfg.hidden_dim;
    const int V = (int)m->cfg.vocab_size;
    const int kv_dim = (D / (int)m->cfg.n_heads) * (int)m->cfg.n_kv_heads;

    printf("=== BIT-EXACT VERIFY (FPGA V3 @ %.1f MHz vs CPU) ===\n", m->fpga_mhz);
    int32_t *y_fpga = malloc((size_t)LM_HEAD_TILE * 4);
    int32_t *y_cpu  = malloc((size_t)LM_HEAD_TILE * 4);
    if (!y_fpga || !y_cpu) { free(y_fpga); free(y_cpu); return false; }

    /* Verify token=1 (<|im_start|>) through Layer 0 projections + all 12 LM head tiles */
    dequant_embed_row(m, 1, s->x);
    rmsnorm(s->xb, s->x, m->attn_norm[0], D, m->cfg.rms_eps);
    quantize_act_i8(s->xb, s->xq, D);

    int total_errs = 0;
    struct { const char *name; size_t off; int M, K; } checks[] = {
        { "L0 q_proj",    m->off_q[0],    D,      D },
        { "L0 k_proj",    m->off_k[0],    kv_dim, D },
        { "L0 v_proj",    m->off_v[0],    kv_dim, D },
        { "L0 o_proj",    m->off_o[0],    D,      D },
        { "L0 gate_proj", m->off_gate[0], H,      D },
        { "L0 up_proj",   m->off_up[0],   H,      D },
    };
    for (int k = 0; k < 6; k++) {
        gemv_v3_i32(m, checks[k].off, s->xq, y_fpga, checks[k].M, checks[k].K, true);
        gemv_cpu_i32((const uint64_t *)(m->q4_virt + checks[k].off), s->xq, y_cpu,
                     checks[k].M, checks[k].K / 64, (int)m->cfg.scale_shift);
        int errs = 0;
        for (int i = 0; i < checks[k].M; i++) if (y_fpga[i] != y_cpu[i]) errs++;
        printf("  %-12s (%4dx%3d): %s (%d/%d mismatches)\n",
               checks[k].name, checks[k].M, checks[k].K, errs ? "FAIL" : "BIT-EXACT", errs, checks[k].M);
        total_errs += errs;
    }

    /* Check L0 down_proj (K=1536) */
    for (int i = 0; i < H; i++) s->xq[i] = (int8_t)((i * 37) % 251 - 125);
    gemv_v3_i32(m, m->off_down[0], s->xq, y_fpga, D, H, true);
    gemv_cpu_i32((const uint64_t *)(m->q4_virt + m->off_down[0]), s->xq, y_cpu,
                 D, H / 64, (int)m->cfg.scale_shift);
    int derr = 0;
    for (int i = 0; i < D; i++) if (y_fpga[i] != y_cpu[i]) derr++;
    printf("  %-12s (%4dx%4d): %s (%d/%d mismatches)\n",
           "L0 down_proj", D, H, derr ? "FAIL" : "BIT-EXACT", derr, D);
    total_errs += derr;

    /* Full 30-layer forward pass on FPGA, then compare all 49,152 raw lm_head logits! */
    m->use_fpga = true;
    forward_token(m, s, 1, 0, false, false);
    rmsnorm(s->xb, s->x, m->final_norm, D, m->cfg.rms_eps);
    quantize_act_i8(s->xb, s->xq, D);
    int lm_errs = 0, best_f_id = 0, best_c_id = 0;
    int32_t best_f = -2147483647 - 1, best_c = -2147483647 - 1;
    const size_t tile_bytes = (size_t)LM_HEAD_TILE * (size_t)(D / 64) * 40;
    for (int t = 0; t * LM_HEAD_TILE < V; t++) {
        int base = t * LM_HEAD_TILE;
        int rows = (V - base < LM_HEAD_TILE) ? (V - base) : LM_HEAD_TILE;
        size_t woff = m->off_embed + (size_t)t * tile_bytes;
        gemv_v3_i32(m, woff, s->xq, y_fpga, rows, D, true);
        gemv_cpu_i32((const uint64_t *)(m->q4_virt + woff), s->xq, y_cpu,
                     rows, D / 64, (int)m->cfg.scale_shift);
        for (int i = 0; i < rows; i++) {
            if (y_fpga[i] != y_cpu[i]) lm_errs++;
            if (y_fpga[i] > best_f) { best_f = y_fpga[i]; best_f_id = base + i; }
            if (y_cpu[i]  > best_c) { best_c = y_cpu[i];  best_c_id = base + i; }
        }
    }
    printf("  %-12s (%5dx%3d): %s (%d/%d mismatches, top1 fpga=%d cpu=%d)\n",
           "lm_head", V, D, lm_errs ? "FAIL" : "BIT-EXACT", lm_errs, V, best_f_id, best_c_id);
    total_errs += lm_errs;

    free(y_fpga); free(y_cpu);
    printf("VERIFY RESULT: %s\n", total_errs == 0 ? "PASS (ALL BIT-EXACT)" : "FAIL");
    return total_errs == 0;
}
#endif

/* ------------------------------------------------------------------------- */
/* Sampling (temperature + top-p nucleus)                                    */
/* ------------------------------------------------------------------------- */
typedef struct { float prob; int id; } ProbIndex;
static int cmp_prob_desc(const void *a, const void *b) {
    float pa = ((const ProbIndex *)a)->prob;
    float pb = ((const ProbIndex *)b)->prob;
    return (pa < pb) ? 1 : (pa > pb) ? -1 : 0;
}

static int sample_topp(float *logits, int n, float temp, float topp) {
    if (temp <= 0.0f) {
        int best = 0;
        for (int i = 1; i < n; i++) if (logits[i] > logits[best]) best = i;
        return best;
    }
    /* Fast max pass (NEON) */
    float mx;
#if defined(__ARM_NEON)
    float32x4_t vmx = vld1q_f32(logits);
    int i = 4;
    for (; i + 4 <= n; i += 4) vmx = vmaxq_f32(vmx, vld1q_f32(logits + i));
    mx = hmax_f32_neon(vmx);
    for (; i < n; i++) if (logits[i] > mx) mx = logits[i];
#else
    mx = logits[0];
    for (int i = 1; i < n; i++) if (logits[i] > mx) mx = logits[i];
#endif

    /* Pre-filter logits below mx - 12*temp (exp(-12) < 6.2e-6): skips >99.8% of expf()! */
    static ProbIndex cand_static[4096];
    ProbIndex *pi = cand_static;
    int cap = 4096;
    bool heap_used = false;
    int cnt = 0;
    float thresh = mx - 12.0f * temp;
    float inv_t  = 1.0f / temp;
    float sum = 0.0f;

    for (int j = 0; j < n; j++) {
        float lv = logits[j];
        if (lv >= thresh) {
            if (cnt >= cap) {
                int new_cap = cap * 2;
                ProbIndex *np = heap_used ? realloc(pi, (size_t)new_cap * sizeof(ProbIndex))
                                          : malloc((size_t)new_cap * sizeof(ProbIndex));
                if (!np) break;
                if (!heap_used) memcpy(np, pi, (size_t)cnt * sizeof(ProbIndex));
                pi = np;
                cap = new_cap;
                heap_used = true;
            }
            float p = expf((lv - mx) * inv_t);
            pi[cnt].prob = p;
            pi[cnt].id   = j;
            sum += p;
            cnt++;
        }
    }
    if (cnt == 0) return 0;
    qsort(pi, (size_t)cnt, sizeof(ProbIndex), cmp_prob_desc);

    float target = topp * sum;
    float cum = 0.0f;
    int last = cnt - 1;
    for (int j = 0; j < cnt; j++) {
        cum += pi[j].prob;
        if (cum > target) { last = j; break; }
    }
    float r = rng_f32() * cum;
    float cdf = 0.0f;
    int choice = pi[last].id;
    for (int j = 0; j <= last; j++) {
        cdf += pi[j].prob;
        if (r < cdf) { choice = pi[j].id; break; }
    }
    if (heap_used) free(pi);
    return choice;
}

/* ------------------------------------------------------------------------- */
/* CLI & Main                                                                */
/* ------------------------------------------------------------------------- */
static void print_usage(const char *prog) {
    fprintf(stderr,
        "Usage: %s [options]\n"
        "  -m <q4b>       Path to smollm2-135m.q4b\n"
        "  -t <tok>       Path to smollm2-135m.tok\n"
        "  -p <prompt>    Prompt text\n"
        "  -n <tokens>    Max new tokens (default 64)\n"
        "  --temp <f>     Temperature (default 0.0 greedy)\n"
        "  --topp <f>     Top-p nucleus (default 0.9)\n"
        "  --seed <u>     PRNG seed\n"
        "  --raw          Do not wrap prompt in ChatML tags\n"
        "  --cpu          Force CPU Q4G64 GEMV\n"
        "  --verify       Run 1-token bit-exact FPGA vs CPU check\n"
        "  --mhz <100|123> PL clock (default 123)\n", prog);
}

int main(int argc, char **argv) {
    const char *model_path = "smollm2-135m.q4b";
    const char *tok_path   = "smollm2-135m.tok";
    const char *prompt     = "Explain what an FPGA is in two short sentences.";
    int   max_new   = 64;
    float temp      = 0.0f;
    float topp      = 0.9f;
    bool  raw_mode  = false;
    bool  force_cpu = false;
    bool  do_verify = false;
    int   req_mhz   = 123;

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
        else if (strcmp(argv[i], "--raw") == 0) raw_mode = true;
        else if (strcmp(argv[i], "--cpu") == 0) force_cpu = true;
        else if (strcmp(argv[i], "--verify") == 0) do_verify = true;
        else if (strcmp(argv[i], "--mhz") == 0 && i + 1 < argc) req_mhz = atoi(argv[++i]);
        else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) { print_usage(argv[0]); return 0; }
        else { fprintf(stderr, "Unknown option: %s\n", argv[i]); print_usage(argv[0]); return 1; }
    }

    double t_load0 = now_sec();
    Model model;
    if (!load_model(&model, model_path, force_cpu, do_verify, req_mhz)) return 1;
    Tokenizer tok;
    if (!load_tokenizer(&tok, tok_path)) { free_model(&model); return 1; }
    RunState state;
    if (!init_state(&state, &model.cfg)) {
        fprintf(stderr, "OOM initializing run state\n");
        free_tokenizer(&tok); free_model(&model); return 1;
    }
    double t_load = now_sec() - t_load0;

    printf("Loaded SmolLM2-135M (dim=%u hidden=%u L=%u H=%u/%u V=%u shift=%u) in %.2f s\n",
           model.cfg.dim, model.cfg.hidden_dim, model.cfg.n_layers,
           model.cfg.n_heads, model.cfg.n_kv_heads, model.cfg.vocab_size,
           model.cfg.scale_shift, t_load);
#ifndef HOST_CPU_ONLY
    if (model.use_fpga || do_verify) {
        printf("Backend: EBAZ4205 V3 Dual-HP NPU @ %.1f MHz (q4=%.2f MiB @ 0x%08x)\n",
               model.fpga_mhz, model.cfg.q4_bytes / (1024.0 * 1024.0), model.q4_phys_base);
    } else
#endif
    {
        printf("Backend: CPU Q4G64 GEMV (q4=%.2f MiB)\n", model.cfg.q4_bytes / (1024.0 * 1024.0));
    }

    if (do_verify) {
#ifndef HOST_CPU_ONLY
        bool ok = verify_fpga_vs_cpu(&model, &state);
        free_state(&state); free_tokenizer(&tok); free_model(&model);
        return ok ? 0 : 1;
#else
        fprintf(stderr, "--verify requires FPGA build on EBAZ4205\n");
        free_state(&state); free_tokenizer(&tok); free_model(&model);
        return 1;
#endif
    }

    /* Format prompt (ChatML by default for SmolLM2-135M-Instruct) */
    char full_prompt[2048];
    if (raw_mode) {
        snprintf(full_prompt, sizeof(full_prompt), "%s", prompt);
    } else {
        snprintf(full_prompt, sizeof(full_prompt),
            "<|im_start|>system\n"
            "You are a helpful AI assistant named SmolLM, trained by Hugging Face.<|im_end|>\n"
            "<|im_start|>user\n%s<|im_end|>\n"
            "<|im_start|>assistant\n", prompt);
    }

    int prompt_ids[MAX_SEQ];
    int n_prompt = encode_text(&tok, full_prompt, prompt_ids, MAX_SEQ - 2);
    if (n_prompt <= 0) {
        fprintf(stderr, "Empty prompt tokens\n");
        free_state(&state); free_tokenizer(&tok); free_model(&model); return 1;
    }
    if (n_prompt + max_new > MAX_SEQ) max_new = MAX_SEQ - n_prompt;

    printf("Prompt (%d tokens): %s\n", n_prompt, prompt);
    printf("Response: ");
    fflush(stdout);

    bool greedy_fast = (temp <= 0.0f);
    double t_pf0 = now_sec();
    int next_tok = 0;
    for (int i = 0; i < n_prompt; i++) {
        bool last = (i == n_prompt - 1);
        int pred = forward_token(&model, &state, prompt_ids[i], i, last, greedy_fast);
        if (last) {
            next_tok = greedy_fast ? pred : sample_topp(state.logits, (int)model.cfg.vocab_size, temp, topp);
        }
    }
    double t_pf = now_sec() - t_pf0;

    int n_gen = 0;
    double t_dec0 = now_sec();
    int pos = n_prompt;
    while (n_gen < max_new && pos < MAX_SEQ) {
        if (next_tok == 0 || next_tok == 2) break; /* <|endoftext|> or <|im_end|> */
        fwrite(tok.tok_str[next_tok], 1, tok.tok_len[next_tok], stdout);
        fflush(stdout);
        n_gen++;
        if (n_gen >= max_new || pos + 1 >= MAX_SEQ) break;

        int pred = forward_token(&model, &state, next_tok, pos, true, greedy_fast);
        next_tok = greedy_fast ? pred : sample_topp(state.logits, (int)model.cfg.vocab_size, temp, topp);
        pos++;
    }
    double t_dec = now_sec() - t_dec0;
    double t_tot = t_pf + t_dec;
    double t_gemv = model.use_fpga ? model.t_gemv_fpga : model.t_gemv_cpu;
    double t_other = t_tot - t_gemv;
    if (t_other < 0.0) t_other = 0.0;

    printf("\n\n--- Telemetry ---\n");
    printf("Prefill : %3d tokens in %6.3f s (%.2f tok/s)\n", n_prompt, t_pf, t_pf > 0 ? n_prompt / t_pf : 0.0);
    printf("Decode  : %3d tokens in %6.3f s (%.2f tok/s)\n", n_gen, t_dec, t_dec > 0 ? n_gen / t_dec : 0.0);
    printf("GEMV    : %6.3f s (%.1f%%) across %llu calls [%s]\n",
           t_gemv, t_tot > 0 ? 100.0 * t_gemv / t_tot : 0.0,
           (unsigned long long)model.gemv_calls,
           model.use_fpga ? "FPGA V3" : "CPU");
    printf("CPU aux : %6.3f s (%.1f%%) [RMSNorm + RoPE + GQA + SwiGLU + quant]\n",
           t_other, t_tot > 0 ? 100.0 * t_other / t_tot : 0.0);

    free_state(&state);
    free_tokenizer(&tok);
    free_model(&model);
    return 0;
}
