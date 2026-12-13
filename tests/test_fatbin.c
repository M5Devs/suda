/*
 * test_fatbin.c — Clean-room fatbin container / wrapper parser tests.
 *
 * Builds synthetic 0xBA55ED50 containers (single and double header), the
 * 0x466243B1 registration wrapper, raw PTX, and a zstd-marked entry, then
 * checks that suda_fatbin_parse extracts exactly the PTX payloads.
 *
 * LGPL-3.0-or-later.
 */

#include "suda/fatbin.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *k_ptx =
    ".version 9.0\n"
    ".target sm_75\n"
    ".address_size 64\n"
    ".visible .entry k()\n"
    "{\n"
    "    ret;\n"
    "}\n";

static void w16(unsigned char *p, uint16_t v) { p[0] = v & 0xff; p[1] = (v >> 8) & 0xff; }
static void w32(unsigned char *p, uint32_t v) { for (int i = 0; i < 4; i++) p[i] = (v >> (8 * i)) & 0xff; }
static void w64(unsigned char *p, uint64_t v) { for (int i = 0; i < 8; i++) p[i] = (v >> (8 * i)) & 0xff; }

/* Build a container with one PTX entry.  with_outer adds the leading
 * zero-sized header nvcc emits.  Returns total size. */
static size_t build_fatbin(unsigned char *out, const char *ptx, int with_outer,
                           int zstd_mark)
{
    size_t plen = strlen(ptx);
    size_t padded = (plen + 7) & ~(size_t)7;
    size_t ehs = 24;
    size_t entries = ehs + padded;
    size_t o = 0;

    if (with_outer) {
        w32(out + o, 0xBA55ED50u); w16(out + o + 4, 1); w16(out + o + 6, 16);
        w64(out + o + 8, 0);
        o += 16;
    }
    w32(out + o, 0xBA55ED50u); w16(out + o + 4, 1); w16(out + o + 6, 16);
    w64(out + o + 8, entries);
    o += 16;

    w16(out + o + 0, 1);        /* type = PTX */
    w16(out + o + 2, 0x0101);
    w32(out + o + 4, (uint32_t)ehs);
    w32(out + o + 8, (uint32_t)padded);   /* padded payload */
    w32(out + o + 12, 0);
    w32(out + o + 16, 0);       /* payload_size = 0 => uncompressed */
    o += ehs;

    memcpy(out + o, ptx, plen);
    if (zstd_mark) {
        out[o + 0] = 0x28; out[o + 1] = 0xB5; out[o + 2] = 0x2F; out[o + 3] = 0xFD;
    }
    memset(out + o + plen, 0, padded - plen);
    return o + padded;
}

static int fails;
static void check(int cond, const char *what)
{
    printf("  %-42s %s\n", what, cond ? "ok" : "FAIL");
    if (!cond) fails++;
}

int main(void)
{
    suda_fatbin_t fb;
    unsigned char buf[4096];

    /* 1) raw PTX */
    memset(&fb, 0, sizeof(fb));
    int rc = suda_fatbin_parse(k_ptx, strlen(k_ptx), &fb);
    size_t sz = 0;
    const char *got = suda_fatbin_get_ptx(&fb, &sz);
    check(rc == SUDA_SUCCESS && fb.num_entries == 1 && fb.is_fatbin == 0 &&
          got && strstr(got, ".version"), "raw PTX");
    suda_fatbin_destroy(&fb);

    /* 2) single-header container */
    size_t n = build_fatbin(buf, k_ptx, 0, 0);
    memset(&fb, 0, sizeof(fb));
    rc = suda_fatbin_parse(buf, n, &fb);
    got = suda_fatbin_get_ptx(&fb, &sz);
    check(rc == SUDA_SUCCESS && fb.num_entries == 1 && fb.is_fatbin == 1 &&
          got && strstr(got, ".visible .entry k()"), "single-header container");
    suda_fatbin_destroy(&fb);

    /* 3) double-header container (nvcc layout) */
    n = build_fatbin(buf, k_ptx, 1, 0);
    memset(&fb, 0, sizeof(fb));
    rc = suda_fatbin_parse(buf, n, &fb);
    got = suda_fatbin_get_ptx(&fb, &sz);
    check(rc == SUDA_SUCCESS && fb.num_entries == 1 && got &&
          strstr(got, ".target sm_75"), "double-header container");
    suda_fatbin_destroy(&fb);

    /* 4) registration wrapper -> container */
    n = build_fatbin(buf, k_ptx, 1, 0);
    {
        unsigned char wrap[24];
        memset(wrap, 0, sizeof(wrap));
        w32(wrap + 0, 0x466243B1u);
        w32(wrap + 4, 1);
        w64(wrap + 8, (uint64_t)(uintptr_t)buf);
        memset(&fb, 0, sizeof(fb));
        rc = suda_fatbin_parse(wrap, sizeof(wrap), &fb);
        got = suda_fatbin_get_ptx(&fb, &sz);
        check(rc == SUDA_SUCCESS && fb.num_entries == 1 && got &&
              strstr(got, ".version"), "registration wrapper");
        suda_fatbin_destroy(&fb);
    }

    /* 5) zstd-marked PTX is not extracted */
    n = build_fatbin(buf, k_ptx, 1, 1);
    memset(&fb, 0, sizeof(fb));
    rc = suda_fatbin_parse(buf, n, &fb);
    check(rc == SUDA_ERROR_INVALID_IMAGE, "zstd PTX skipped (INVALID_IMAGE)");
    suda_fatbin_destroy(&fb);

    /* 6) garbage */
    memset(buf, 0xAB, 64);
    memset(&fb, 0, sizeof(fb));
    rc = suda_fatbin_parse(buf, 64, &fb);
    check(rc == SUDA_ERROR_INVALID_IMAGE, "garbage rejected");

    if (fails) {
        fprintf(stderr, "\n%d fatbin check(s) FAILED\n", fails);
        return 1;
    }
    printf("Fatbin parser test PASSED\n");
    return 0;
}
