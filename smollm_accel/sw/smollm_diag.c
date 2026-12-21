#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>

#define ACCEL_BASE 0x43C00000UL
#define REG_CTRL   0
#define REG_STATUS 1
#define REG_W_BASE 2
#define REG_ROWS   3
#define REG_GROUPS 4
#define REG_SHIFT  5
#define REG_CYCLES 6
#define REG_VER    7
#define REG_BEATS  8
#define X_BRAM     (0x4000 / 4)
#define Y_BRAM     (0x8000 / 4)

static uint32_t v2p(void *va) {
    int pfd = open("/proc/self/pagemap", O_RDONLY);
    uint64_t e = 0;
    pread(pfd, &e, 8, ((uintptr_t)va / 4096ULL) * 8ULL);
    close(pfd);
    return (uint32_t)(((e & ((1ULL << 55) - 1ULL)) << 12) | ((uintptr_t)va & 0xFFFULL));
}

static void run_test(volatile uint32_t *reg, uint64_t *w, uint32_t phys,
                     const char *label, int M, int G, int mode) {
    int K = G * 64;
    int8_t x[576];
    for (int i = 0; i < K; i++) x[i] = (mode == 2) ? (int8_t)(i & 7) : 1;

    /* Fill weights:
     * mode 0: scale=1, all weights=1 -> every row = 64*G
     * mode 1: scale=(m+1), all weights=1 -> row m = (m+1)*64*G
     * mode 2: scale=1, weights=(g+1) (only 1..7) -> checks group indexing! */
    uint64_t *p = w;
    int32_t exp[16] = {0};
    for (int m = 0; m < M; m++) {
        int64_t rs = 0;
        for (int g = 0; g < G; g++) {
            int32_t sc = (mode == 1) ? (m + 1) : 1;
            int32_t wv = (mode == 2) ? ((g % 7) + 1) : 1;
            *p++ = (uint64_t)(uint32_t)sc;
            uint64_t wb = 0;
            for (int i = 0; i < 16; i++) wb |= ((uint64_t)(wv & 0xF)) << (i * 4);
            for (int b = 0; b < 4; b++) *p++ = wb;
            int32_t gd = 0;
            for (int i = 0; i < 64; i++) gd += wv * x[g * 64 + i];
            rs += (int64_t)gd * sc;
        }
        exp[m] = (int32_t)rs;
    }
    __sync_synchronize();

    const uint32_t *xw = (const uint32_t *)x;
    for (int i = 0; i < K / 4; i++) reg[X_BRAM + i] = xw[i];
    reg[REG_W_BASE] = phys;
    reg[REG_ROWS]   = M;
    reg[REG_GROUPS] = G;
    reg[REG_SHIFT]  = 0;
    __sync_synchronize();
    reg[REG_CTRL]   = 1;
    while ((reg[REG_STATUS] & 2u) == 0u) {}
    printf("\n=== %s (M=%d G=%d phys=0x%08x cycles=%u beats=%u) ===\n",
           label, M, G, phys, reg[REG_CYCLES], reg[REG_BEATS]);
    for (int m = 0; m < M; m++) {
        int32_t got = (int32_t)reg[Y_BRAM + m];
        printf("  row %2d: got=%6d exp=%6d %s\n", m, got, exp[m], got == exp[m] ? "OK" : "<-- DIFF");
    }
}

int main(void) {
    int fd = open("/dev/mem", O_RDWR | O_SYNC);
    volatile uint32_t *reg = mmap(NULL, 0x10000, PROT_READ | PROT_WRITE, MAP_SHARED, fd, ACCEL_BASE);
    volatile uint8_t *page = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_LOCKED, -1, 0);
    page[0] = 1;
    uint32_t phys = v2p((void *)page);
    /* Evict L1/L2 */
    size_t es = 2 * 1024 * 1024;
    uint8_t *ev = malloc(es);
    memset(ev, 0xAA, es);
    free(ev);

    uint64_t *w = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, phys);
    printf("VER=0x%08x phys=0x%08x\n", reg[REG_VER], phys);
    run_test(reg, w, phys, "ALL_ONES",     11, 9, 0);
    run_test(reg, w, phys, "ROW_SCALE",    11, 9, 1);
    run_test(reg, w, phys, "GROUP_WEIGHT", 11, 9, 2);
    return 0;
}
