/*
 * test_fatbin.c — Clean-room fatbin container / wrapper parser tests.
 *
 * Builds synthetic 0xBA55ED50 containers (single and double header), the
 * 0x466243B1 registration wrapper, raw PTX, and *compressed* PTX entries
 * (zstd frame + raw LZ4 block), then checks that suda_fatbin_parse extracts
 * exactly the PTX payloads — decompressing the compressed ones in memory.
 *
 * Compression fixtures are produced at test time by dlopen'ing libzstd.so.1 /
 * liblz4.so.1 (the reference encoders), so the build has no hard dependency;
 * the corresponding decoders live in the library (zstd via dlopen, LZ4 via a
 * clean-room decoder).  Each test frees everything, so the run is leak-free
 * (also validated under -fsanitize=address).
 *
 * LGPL-3.0-or-later.
 */

#include "suda/fatbin.h"

#include <dlfcn.h>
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

/* Build a container with one entry.  with_outer adds the leading zero-sized
 * header nvcc emits.  If compressed, payload_size = plen and the entry's
 * uncompressed_size (offset 20) is set; otherwise payload_size = 0 and the
 * payload is NUL-padded.  Returns total size. */
static size_t build_fatbin(unsigned char *out, const unsigned char *payload,
                           size_t plen, uint32_t uncomp_size, int with_outer,
                           int compressed)
{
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
    w32(out + o + 8, (uint32_t)padded);         /* padded payload */
    w32(out + o + 12, 0);
    w32(out + o + 16, compressed ? (uint32_t)plen : 0);  /* payload_size */
    w32(out + o + 20, uncomp_size);              /* uncompressed_size */
    o += ehs;

    memcpy(out + o, payload, plen);
    memset(out + o + plen, 0, padded - plen);
    return o + padded;
}

/* ---- Reference encoders via dlopen (no hard build dependency) ---- */

typedef size_t (*zstd_compress_fn)(void *, size_t, const void *, size_t, int);
typedef int (*lz4_compress_fn)(const char *, char *, int, int);

static int zstd_encode(const unsigned char *src, size_t src_len,
                       unsigned char *dst, size_t dst_cap, size_t *out_len)
{
    void *h = dlopen("libzstd.so.1", RTLD_LAZY);
    if (!h) h = dlopen("libzstd.so", RTLD_LAZY);
    if (!h) return -1;
    zstd_compress_fn fn = (zstd_compress_fn)dlsym(h, "ZSTD_compress");
    if (!fn) { dlclose(h); return -1; }
    size_t n = fn(dst, dst_cap, src, src_len, 3);
    dlclose(h);
    if (n == 0 || n > dst_cap) return -1;
    *out_len = n;
    return 0;
}

static int lz4_encode(const unsigned char *src, size_t src_len,
                      unsigned char *dst, size_t dst_cap, size_t *out_len)
{
    void *h = dlopen("liblz4.so.1", RTLD_LAZY);
    if (!h) h = dlopen("liblz4.so", RTLD_LAZY);
    if (!h) return -1;
    lz4_compress_fn fn = (lz4_compress_fn)dlsym(h, "LZ4_compress_default");
    if (!fn) { dlclose(h); return -1; }
    int n = fn((const char *)src, (char *)dst, (int)src_len, (int)dst_cap);
    dlclose(h);
    if (n <= 0) return -1;
    *out_len = (size_t)n;
    return 0;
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
    unsigned char cbuf[4096];

    /* 1) raw PTX */
    memset(&fb, 0, sizeof(fb));
    int rc = suda_fatbin_parse(k_ptx, strlen(k_ptx), &fb);
    size_t sz = 0;
    const char *got = suda_fatbin_get_ptx(&fb, &sz);
    check(rc == SUDA_SUCCESS && fb.num_entries == 1 && fb.is_fatbin == 0 &&
          got && strstr(got, ".version"), "raw PTX");
    suda_fatbin_destroy(&fb);

    /* 2) single-header container (uncompressed) */
    size_t n = build_fatbin(buf, (const unsigned char *)k_ptx, strlen(k_ptx), 0, 0, 0);
    memset(&fb, 0, sizeof(fb));
    rc = suda_fatbin_parse(buf, n, &fb);
    got = suda_fatbin_get_ptx(&fb, &sz);
    check(rc == SUDA_SUCCESS && fb.num_entries == 1 && fb.is_fatbin == 1 &&
          got && strstr(got, ".visible .entry k()"), "single-header container");
    suda_fatbin_destroy(&fb);

    /* 3) double-header container (nvcc layout) */
    n = build_fatbin(buf, (const unsigned char *)k_ptx, strlen(k_ptx), 0, 1, 0);
    memset(&fb, 0, sizeof(fb));
    rc = suda_fatbin_parse(buf, n, &fb);
    got = suda_fatbin_get_ptx(&fb, &sz);
    check(rc == SUDA_SUCCESS && fb.num_entries == 1 && got &&
          strstr(got, ".target sm_75"), "double-header container");
    suda_fatbin_destroy(&fb);

    /* 4) registration wrapper -> container */
    n = build_fatbin(buf, (const unsigned char *)k_ptx, strlen(k_ptx), 0, 1, 0);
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

    /* 5) zstd-compressed PTX is transparently decompressed */
    {
        size_t clen = 0;
        int ok = zstd_encode((const unsigned char *)k_ptx, strlen(k_ptx),
                             cbuf, sizeof(cbuf), &clen) == 0;
        if (!ok) {
            check(1, "zstd decompress (libzstd unavailable: skipped)");
        } else {
            n = build_fatbin(buf, cbuf, clen, (uint32_t)strlen(k_ptx), 1, 1);
            memset(&fb, 0, sizeof(fb));
            rc = suda_fatbin_parse(buf, n, &fb);
            got = suda_fatbin_get_ptx(&fb, &sz);
            check(rc == SUDA_SUCCESS && fb.num_entries == 1 && got &&
                  strstr(got, ".visible .entry k()") && sz == strlen(k_ptx) + 1,
                  "zstd-compressed PTX decompressed");
            suda_fatbin_destroy(&fb);
        }
    }

    /* 6) raw LZ4-block-compressed PTX is transparently decompressed */
    {
        size_t clen = 0;
        int ok = lz4_encode((const unsigned char *)k_ptx, strlen(k_ptx),
                            cbuf, sizeof(cbuf), &clen) == 0;
        if (!ok) {
            check(1, "lz4 decompress (liblz4 unavailable: skipped)");
        } else {
            n = build_fatbin(buf, cbuf, clen, (uint32_t)strlen(k_ptx), 1, 1);
            memset(&fb, 0, sizeof(fb));
            rc = suda_fatbin_parse(buf, n, &fb);
            got = suda_fatbin_get_ptx(&fb, &sz);
            check(rc == SUDA_SUCCESS && fb.num_entries == 1 && got &&
                  strstr(got, ".visible .entry k()") && sz == strlen(k_ptx) + 1,
                  "lz4-block PTX decompressed");
            suda_fatbin_destroy(&fb);
        }
    }

    /* 7) garbage */
    memset(buf, 0xAB, 64);
    memset(&fb, 0, sizeof(fb));
    rc = suda_fatbin_parse(buf, 64, &fb);
    check(rc == SUDA_ERROR_INVALID_IMAGE, "garbage rejected");
    suda_fatbin_destroy(&fb);

    if (fails) {
        fprintf(stderr, "\n%d fatbin check(s) FAILED\n", fails);
        return 1;
    }
    printf("Fatbin parser test PASSED\n");
    return 0;
}
