/*
 * smollm_fpga_test.c — Zero-risk live FPGA verification (single 4 KB locked page!)
 * No reboot or mem= needed: allocates 1 page, locks it, gets its exact phys addr
 * via /proc/self/pagemap, writes Q4G64 weights uncached via /dev/mem (O_SYNC),
 * runs axi_q4_gemv_top @ 0x43C0_0000, and verifies 100% bit-exact match vs CPU!
 *
 * Build: gcc -O3 smollm_fpga_test.c -o smollm_fpga_test
 * Run:   sudo ./smollm_fpga_test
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

static inline int32_t sx4(uint8_t nib) {
    int32_t v = nib & 0x0F;
    return (v & 8) ? (v - 16) : v;
}

static uint32_t virt_to_phys(void *va) {
    int pfd = open("/proc/self/pagemap", O_RDONLY);
    if (pfd < 0) { perror("open pagemap"); return 0; }
    uint64_t entry = 0;
    off_t off = ((uintptr_t)va / 4096ULL) * 8ULL;
    if (pread(pfd, &entry, 8, off) != 8) { perror("pread pagemap"); close(pfd); return 0; }
    close(pfd);
    if (!(entry & (1ULL << 63))) { fprintf(stderr, "page not present\n"); return 0; }
    uint64_t pfn = entry & ((1ULL << 55) - 1ULL);
    return (uint32_t)((pfn << 12) | ((uintptr_t)va & 0xFFFULL));
}

int main(void) {
    const int M = 11;     /* 11 * 9 * 40 = 3960 bytes (fits in 1 x 4096B page!) */
    const int G = 9;      /* 9 * 64 = 576 (exact SmolLM2-135M hidden dim!) */
    const int K = G * 64;
    const int SHIFT = 8;

    int fd = open("/dev/mem", O_RDWR | O_SYNC);
    if (fd < 0) { perror("open /dev/mem (run with sudo)"); return 1; }

    /* Verify SLCR FCLK0 / reset / level shifters before touching M_AXI_GP0 */
    volatile uint32_t *slcr = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0xF8000000UL);
    if (slcr == MAP_FAILED) { perror("mmap slcr"); return 1; }
    uint32_t fpga0_clk = slcr[0x170 / 4];
    uint32_t fpga0_thr = slcr[0x174 / 4];
    uint32_t fpga_rst  = slcr[0x240 / 4];
    uint32_t lvl_shftr = slcr[0x900 / 4];
    printf("SLCR: FPGA0_CLK=0x%08x FPGA0_THR=0x%08x FPGA_RST=0x%08x LVL_SHFTR=0x%08x\n",
           fpga0_clk, fpga0_thr, fpga_rst, lvl_shftr);
    fflush(stdout);
    if ((fpga_rst & 1u) != 0u || (lvl_shftr & 0xFu) != 0xFu) {
        fprintf(stderr, "ERROR: PL reset or level shifter not ready — refusing to read AXI GP0!\n");
        return 1;
    }

    volatile uint32_t *reg = mmap(NULL, ACCEL_MAP_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, fd, ACCEL_PHYS_BASE);
    if (reg == MAP_FAILED) { perror("mmap accel"); return 1; }

    printf("Reading FPGA VERSION at 0x%08lx...\n", ACCEL_PHYS_BASE + 0x1C);
    fflush(stdout);
    uint32_t ver = reg[REG_VERSION];
    printf("FPGA VERSION = 0x%08x (expect 0x51340100)\n", ver);
    if (ver != 0x51340100u) {
        fprintf(stderr, "ERROR: unexpected version — did fpgautil load smollm_q4.bit.bin?\n");
        return 1;
    }

    /* Allocate and lock one REAL private 4KB page (do NOT leave it on Linux's
     * shared zero page!). Then evict Zynq-7010's 32KB L1 + 512KB L2 caches so
     * no stale dirty zero cache lines can race our uncached /dev/mem writes. */
    volatile uint8_t *page = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_LOCKED, -1, 0);
    if (page == MAP_FAILED) { perror("mmap locked page"); return 1; }
    page[0] = 0x5A;
    uint32_t phys = virt_to_phys((void *)page);
    if (!phys) return 1;
    printf("Locked 4KB test page at phys=0x%08x\n", phys);

    /* Evict L1 (32KB) + L2 (512KB) by streaming through 2MB of scratch RAM */
    size_t ev_sz = 2 * 1024 * 1024;
    volatile uint8_t *ev = malloc(ev_sz);
    if (ev) {
        for (size_t i = 0; i < ev_sz; i += 32) ev[i] = (uint8_t)i;
        __sync_synchronize();
        free((void *)ev);
    }

    /* Map that same physical page UNCACHED via /dev/mem so PL HP0 sees weights immediately */
    uint64_t *w_nc = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, phys);
    if (w_nc == MAP_FAILED) { perror("mmap w_nc"); return 1; }
    memset(w_nc, 0, 4096);

    int8_t x[576];
    int32_t y_ref[11], y_fpga[11];
    uint32_t s = 0xCAFEBABEu;
    for (int i = 0; i < K; i++) { s = s * 1664525u + 1013904223u; x[i] = (int8_t)(s >> 24); }

    uint64_t *p = w_nc;
    for (int m = 0; m < M; m++) {
        int64_t row_sum = 0;
        for (int g = 0; g < G; g++) {
            s = s * 1664525u + 1013904223u;
            int32_t sc = (int32_t)((s >> 20) & 0x7FF) - 1024;
            if (sc == 0) sc = 17;
            *p++ = (uint64_t)(uint32_t)sc;
            int32_t gdot = 0;
            for (int b = 0; b < 4; b++) {
                s = s * 1664525u + 1013904223u;
                uint64_t lo = s;
                s = s * 1664525u + 1013904223u;
                uint64_t hi = s;
                uint64_t wb = (lo & 0xFFFFFFFFULL) | (hi << 32);
                *p++ = wb;
                for (int i = 0; i < 16; i++) {
                    gdot += sx4((uint8_t)(wb >> (i * 4))) * (int32_t)x[g * 64 + b * 16 + i];
                }
            }
            row_sum += (int64_t)gdot * (int64_t)sc;
        }
        y_ref[m] = (int32_t)(row_sum >> SHIFT);
    }
    __sync_synchronize();

    /* Load X vector into PL X_BRAM and start */
    const uint32_t *xw = (const uint32_t *)x;
    for (int i = 0; i < K / 4; i++) reg[X_BRAM_OFF + i] = xw[i];
    reg[REG_W_BASE]   = phys;
    reg[REG_NUM_ROWS] = (uint32_t)M;
    reg[REG_GROUPS]   = (uint32_t)G;
    reg[REG_SHIFT]    = (uint32_t)SHIFT;
    __sync_synchronize();
    reg[REG_CTRL] = 1u;

    int timeout = 10000000;
    while (((reg[REG_STATUS] & 2u) == 0u) && --timeout > 0) {}
    if (timeout == 0) {
        fprintf(stderr, "ERROR: FPGA timeout (STATUS=0x%08x)\n", reg[REG_STATUS]);
        return 1;
    }

    uint32_t st = reg[REG_STATUS];
    uint32_t cycles = reg[REG_CYCLES];
    uint32_t beats = reg[REG_BEATS];
    int errs = 0;
    for (int m = 0; m < M; m++) {
        y_fpga[m] = (int32_t)reg[Y_BRAM_OFF + m];
        if (y_fpga[m] != y_ref[m]) {
            printf("MISMATCH row %d: fpga=%d ref=%d\n", m, y_fpga[m], y_ref[m]);
            errs++;
        } else {
            printf("OK row %2d: %d\n", m, y_fpga[m]);
        }
    }
    double bytes = (double)M * G * 40.0;
    double us = cycles / 100.0;
    printf("\nSTATUS=0x%08x  cycles=%u (%.2f us @100MHz)  beats=%u  BW=%.1f MB/s (%.1f%% util)\n",
           st, cycles, us, beats, bytes / us, (100.0 * beats) / cycles);
    printf("SmolLM2-135M (84.1 MB) projected rate from PL kernel: %.2f tok/s\n", (bytes / us) / 84.1);
    printf("%s\n", errs ? "FAIL" : "PASS: REAL ZYNQ-7010 SILICON BIT-EXACT!");
    return errs ? 1 : 0;
}
