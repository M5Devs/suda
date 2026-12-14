/*
 * suda_fatbin.c — Clean-room ELF / Fatbin parser & PTX extractor.
 *
 * Parses NVIDIA Fatbin containers (ELF files with embedded PTX/SASS sections)
 * and extracts embedded PTX text. Clean-room implemented from the public
 * ELF specification and observed Fatbin layout. No NVIDIA headers or source
 * code are referenced.
 *
 * LGPL-3.0-or-later.
 */

#include "suda/fatbin.h"
#include "suda/internal.h"

#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- Clean-room ELF type definitions (from public ELF spec) ---- */

#define SUDA_ELF_MAG0 0x7f
#define SUDA_ELF_MAG1 'E'
#define SUDA_ELF_MAG2 'L'
#define SUDA_ELF_MAG3 'F'

#define SUDA_ELF_CLASS_32 1
#define SUDA_ELF_CLASS_64 2

#define SUDA_ELF_DATA_LSB 1
#define SUDA_ELF_DATA_MSB 2

/* ---- 32-bit ELF ---- */

typedef struct {
    unsigned char e_ident[16];
    uint16_t e_type;
    uint16_t e_machine;
    uint32_t e_version;
    uint32_t e_entry;
    uint32_t e_phoff;
    uint32_t e_shoff;
    uint32_t e_flags;
    uint16_t e_ehsize;
    uint16_t e_phentsize;
    uint16_t e_phnum;
    uint16_t e_shentsize;
    uint16_t e_shnum;
    uint16_t e_shstrndx;
} suda_elf32_ehdr_t;

typedef struct {
    uint32_t sh_name;
    uint32_t sh_type;
    uint32_t sh_flags;
    uint32_t sh_addr;
    uint32_t sh_offset;
    uint32_t sh_size;
    uint32_t sh_link;
    uint32_t sh_info;
    uint32_t sh_addralign;
    uint32_t sh_entsize;
} suda_elf32_shdr_t;

/* ---- 64-bit ELF ---- */

typedef struct {
    unsigned char e_ident[16];
    uint16_t e_type;
    uint16_t e_machine;
    uint32_t e_version;
    uint64_t e_entry;
    uint64_t e_phoff;
    uint64_t e_shoff;
    uint32_t e_flags;
    uint16_t e_ehsize;
    uint16_t e_phentsize;
    uint16_t e_phnum;
    uint16_t e_shentsize;
    uint16_t e_shnum;
    uint16_t e_shstrndx;
} suda_elf64_ehdr_t;

typedef struct {
    uint32_t sh_name;
    uint32_t sh_type;
    uint64_t sh_flags;
    uint64_t sh_addr;
    uint64_t sh_offset;
    uint64_t sh_size;
    uint32_t sh_link;
    uint32_t sh_info;
    uint64_t sh_addralign;
    uint64_t sh_entsize;
} suda_elf64_shdr_t;

/* ---- Normalized section header ---- */

typedef struct suda_section {
    uint32_t  type;
    uint64_t  offset;
    uint64_t  size;
    uint32_t  link;
    uint32_t  info;
    uint64_t  addralign;
    uint64_t  entsize;
} suda_section_t;

/* ---- Little/big-endian read helpers ---- */

static uint32_t suda_rd32(const unsigned char *p, int is_lsb)
{
    if (is_lsb)
        return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
               ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
    else
        return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
               ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

static uint64_t suda_rd64(const unsigned char *p, int is_lsb)
{
    uint64_t v = 0;
    if (is_lsb) {
        for (int i = 0; i < 8; i++)
            v |= (uint64_t)p[i] << (8 * i);
    } else {
        for (int i = 0; i < 8; i++)
            v |= (uint64_t)p[i] << (8 * (7 - i));
    }
    return v;
}

/* ---- ELF detection ---- */

static int suda_fatbin_is_elf(const void *data, size_t size)
{
    if (size < 16)
        return 0;
    const unsigned char *p = (const unsigned char *)data;
    return p[0] == SUDA_ELF_MAG0 && p[1] == SUDA_ELF_MAG1 &&
           p[2] == SUDA_ELF_MAG2 && p[3] == SUDA_ELF_MAG3;
}

static int suda_fatbin_elf_class(const void *data)
{
    const unsigned char *p = (const unsigned char *)data;
    return p[4]; /* EI_CLASS */
}

static int suda_fatbin_elf_data(const void *data)
{
    const unsigned char *p = (const unsigned char *)data;
    return p[5]; /* EI_DATA */
}

/* Read a section header entry into a normalized structure. */
static int suda_fatbin_read_shdr(const void *data, size_t size, int is_64,
                                 int is_lsb, uint64_t shoff,
                                 uint16_t shentsize, uint16_t shnum,
                                 uint16_t idx, suda_section_t *sec)
{
    if (idx >= shnum)
        return 0;

    uint64_t entry_off = shoff + (uint64_t)idx * shentsize;
    if (entry_off + shentsize > size)
        return 0;

    const unsigned char *p = (const unsigned char *)data + entry_off;

    sec->type = suda_rd32(p, is_lsb);
    if (is_64) {
        sec->offset = suda_rd64(p + 8, is_lsb);
        sec->size = suda_rd64(p + 16, is_lsb);
        sec->link = suda_rd32(p + 24, is_lsb);
        sec->info = suda_rd32(p + 28, is_lsb);
        sec->addralign = suda_rd64(p + 32, is_lsb);
        sec->entsize = suda_rd64(p + 40, is_lsb);
    } else {
        sec->offset = suda_rd32(p + 8, is_lsb);
        sec->size = suda_rd32(p + 12, is_lsb);
        sec->link = suda_rd32(p + 16, is_lsb);
        sec->info = suda_rd32(p + 20, is_lsb);
        sec->addralign = suda_rd32(p + 24, is_lsb);
        sec->entsize = suda_rd32(p + 28, is_lsb);
    }
    return 1;
}

/* Check if a buffer contains PTX text (starts with ".version" or ".target"). */
static int suda_fatbin_is_ptx(const char *buf, size_t len)
{
    if (len < 8)
        return 0;
    /* PTX starts with ".version" directive. */
    return memcmp(buf, ".version", 8) == 0 ||
           memcmp(buf, ".target", 7) == 0;
}

/* Scan ELF sections for PTX content. */
static suda_result_t suda_fatbin_scan_sections(const void *data, size_t size,
                                               int is_64, int is_lsb,
                                               suda_fatbin_t *fatbin_out)
{
    if (is_64) {
        const suda_elf64_ehdr_t *ehdr = (const suda_elf64_ehdr_t *)data;
        uint16_t shnum = ehdr->e_shnum;
        uint16_t shentsize = ehdr->e_shentsize;
        uint64_t shoff = ehdr->e_shoff;

        size_t ptx_cap = 8;
        fatbin_out->ptx_entries = calloc(ptx_cap, sizeof(char *));
        fatbin_out->ptx_sizes = calloc(ptx_cap, sizeof(size_t));
        if (!fatbin_out->ptx_entries || !fatbin_out->ptx_sizes) {
            free(fatbin_out->ptx_entries);
            free(fatbin_out->ptx_sizes);
            return SUDA_ERROR_OUT_OF_MEMORY;
        }

        for (uint16_t i = 0; i < shnum; i++) {
            suda_section_t sec;
            if (!suda_fatbin_read_shdr(data, size, is_64, is_lsb, shoff,
                                       shentsize, shnum, i, &sec)) {
                continue;
            }
            if (sec.size == 0 || sec.offset + sec.size > size)
                continue;

            const char *sec_data = (const char *)data + sec.offset;
            size_t sec_size = (size_t)sec.size;

            if (suda_fatbin_is_ptx(sec_data, sec_size)) {
                if (fatbin_out->num_entries >= ptx_cap) {
                    ptx_cap *= 2;
                    fatbin_out->ptx_entries = realloc(fatbin_out->ptx_entries,
                                                      ptx_cap * sizeof(char *));
                    fatbin_out->ptx_sizes = realloc(fatbin_out->ptx_sizes,
                                                    ptx_cap * sizeof(size_t));
                    if (!fatbin_out->ptx_entries || !fatbin_out->ptx_sizes) {
                        return SUDA_ERROR_OUT_OF_MEMORY;
                    }
                }
                char *ptx_copy = malloc(sec_size + 1);
                if (!ptx_copy)
                    return SUDA_ERROR_OUT_OF_MEMORY;
                memcpy(ptx_copy, sec_data, sec_size);
                ptx_copy[sec_size] = '\0';
                fatbin_out->ptx_entries[fatbin_out->num_entries] = ptx_copy;
                fatbin_out->ptx_sizes[fatbin_out->num_entries] = sec_size + 1;
                fatbin_out->num_entries++;
            }
        }

        fatbin_out->is_fatbin = 1;

        if (fatbin_out->num_entries == 0) {
            suda_fatbin_destroy(fatbin_out);
            return SUDA_ERROR_INVALID_IMAGE;
        }

        return SUDA_SUCCESS;
    } else {
        const suda_elf32_ehdr_t *ehdr = (const suda_elf32_ehdr_t *)data;
        uint16_t shnum = ehdr->e_shnum;
        uint16_t shentsize = ehdr->e_shentsize;
        uint64_t shoff = ehdr->e_shoff;

        size_t ptx_cap = 8;
        fatbin_out->ptx_entries = calloc(ptx_cap, sizeof(char *));
        fatbin_out->ptx_sizes = calloc(ptx_cap, sizeof(size_t));
        if (!fatbin_out->ptx_entries || !fatbin_out->ptx_sizes) {
            free(fatbin_out->ptx_entries);
            free(fatbin_out->ptx_sizes);
            return SUDA_ERROR_OUT_OF_MEMORY;
        }

        for (uint16_t i = 0; i < shnum; i++) {
            suda_section_t sec;
            if (!suda_fatbin_read_shdr(data, size, is_64, is_lsb, shoff,
                                       shentsize, shnum, i, &sec)) {
                continue;
            }
            if (sec.size == 0 || sec.offset + sec.size > size)
                continue;

            const char *sec_data = (const char *)data + sec.offset;
            size_t sec_size = (size_t)sec.size;

            if (suda_fatbin_is_ptx(sec_data, sec_size)) {
                if (fatbin_out->num_entries >= ptx_cap) {
                    ptx_cap *= 2;
                    fatbin_out->ptx_entries = realloc(fatbin_out->ptx_entries,
                                                      ptx_cap * sizeof(char *));
                    fatbin_out->ptx_sizes = realloc(fatbin_out->ptx_sizes,
                                                    ptx_cap * sizeof(size_t));
                    if (!fatbin_out->ptx_entries || !fatbin_out->ptx_sizes) {
                        return SUDA_ERROR_OUT_OF_MEMORY;
                    }
                }
                char *ptx_copy = malloc(sec_size + 1);
                if (!ptx_copy)
                    return SUDA_ERROR_OUT_OF_MEMORY;
                memcpy(ptx_copy, sec_data, sec_size);
                ptx_copy[sec_size] = '\0';
                fatbin_out->ptx_entries[fatbin_out->num_entries] = ptx_copy;
                fatbin_out->ptx_sizes[fatbin_out->num_entries] = sec_size + 1;
                fatbin_out->num_entries++;
            }
        }

        fatbin_out->is_fatbin = 1;

        if (fatbin_out->num_entries == 0) {
            suda_fatbin_destroy(fatbin_out);
            return SUDA_ERROR_INVALID_IMAGE;
        }

        return SUDA_SUCCESS;
    }
}

/* ---- Fatbin container (0xBA55ED50) and registration wrapper ---- */

#define SUDA_FATBIN_MAGIC          0xBA55ED50u
#define SUDA_FATBIN_WRAPPER_MAGIC  0x466243B1u
#define SUDA_ZSTD_FRAME_MAGIC      0xFD2FB528u  /* bytes 28 b5 2f fd, LE */

/* Does this buffer start with PTX text (ignoring leading whitespace)? */
static int suda_fatbin_looks_like_ptx(const unsigned char *p, size_t n)
{
    size_t i = 0;
    while (i < n && (p[i] == '\n' || p[i] == '\r' || p[i] == '\t' ||
                     p[i] == ' '))
        i++;
    if (n - i < 8)
        return 0;
    return memcmp(p + i, ".version", 8) == 0 ||
           memcmp(p + i, ".target", 7) == 0;
}

/* Append one PTX blob (trailing NUL padding trimmed). */
static suda_result_t suda_fatbin_add_ptx(suda_fatbin_t *out,
                                         const unsigned char *p, size_t n)
{
    while (n > 0 && p[n - 1] == '\0')
        n--;
    if (n == 0)
        return SUDA_SUCCESS;
    size_t k = out->num_entries;
    char **ne = realloc(out->ptx_entries, (k + 1) * sizeof(char *));
    if (!ne)
        return SUDA_ERROR_OUT_OF_MEMORY;
    out->ptx_entries = ne;
    size_t *ns = realloc(out->ptx_sizes, (k + 1) * sizeof(size_t));
    if (!ns)
        return SUDA_ERROR_OUT_OF_MEMORY;
    out->ptx_sizes = ns;
    char *copy = malloc(n + 1);
    if (!copy)
        return SUDA_ERROR_OUT_OF_MEMORY;
    memcpy(copy, p, n);
    copy[n] = '\0';
    out->ptx_entries[k] = copy;
    out->ptx_sizes[k] = n + 1;
    out->num_entries = k + 1;
    return SUDA_SUCCESS;
}

/* ---- Clean-room LZ4 block decompression (public LZ4 block format) ----
 *
 * Decodes a raw LZ4 block (no frame header) into dst of exactly dst_len
 * bytes.  Returns the number of bytes produced, or -1 on malformed input.
 * Clean-room: implemented from the published LZ4 block format, no liblz4. */
static int suda_lz4_block_decompress(const unsigned char *src, size_t src_len,
                                     unsigned char *dst, size_t dst_len)
{
    size_t si = 0, di = 0;
    while (si < src_len) {
        unsigned token = src[si++];
        size_t lit = token >> 4;
        if (lit == 15) {
            unsigned b;
            do {
                if (si >= src_len) return -1;
                b = src[si++];
                lit += b;
            } while (b == 255);
        }
        if (si + lit > src_len || di + lit > dst_len) return -1;
        memcpy(dst + di, src + si, lit);
        si += lit; di += lit;
        if (si >= src_len) break;                 /* last literals */
        if (si + 2 > src_len) return -1;
        size_t off = (size_t)src[si] | ((size_t)src[si + 1] << 8);
        si += 2;
        if (off == 0 || off > di) return -1;
        size_t mlen = token & 0x0F;
        if (mlen == 15) {
            unsigned b;
            do {
                if (si >= src_len) return -1;
                b = src[si++];
                mlen += b;
            } while (b == 255);
        }
        mlen += 4;                                /* minmatch */
        if (di + mlen > dst_len) return -1;
        size_t from = di - off;
        for (size_t k = 0; k < mlen; k++)         /* byte-wise: overlap-safe */
            dst[di + k] = dst[from + k];
        di += mlen;
    }
    return (int)di;
}

/* ---- Zstd decompression via dlopen("libzstd.so.1") ----
 *
 * Zero hard build-time dependency: libzstd is resolved lazily at runtime,
 * mirroring the libvulkan.so.1 dlopen pattern.  Returns 0 on success and
 * writes the produced byte count to *out_len, or -1 on any failure. */
typedef size_t (*suda_zstd_decompress_fn)(void *, size_t, const void *, size_t);
typedef unsigned (*suda_zstd_is_error_fn)(size_t);
typedef unsigned long long (*suda_zstd_frame_size_fn)(const void *, size_t);

static int suda_zstd_decompress(const unsigned char *src, size_t src_len,
                                unsigned char *dst, size_t dst_cap,
                                size_t *out_len)
{
    static suda_zstd_decompress_fn  fn_dec = NULL;
    static suda_zstd_is_error_fn    fn_err = NULL;
    static int tried = 0;

    if (!tried) {
        tried = 1;
        void *h = dlopen("libzstd.so.1", RTLD_LAZY);
        if (!h)
            h = dlopen("libzstd.so", RTLD_LAZY);
        if (h) {
            fn_dec  = (suda_zstd_decompress_fn)dlsym(h, "ZSTD_decompress");
            fn_err  = (suda_zstd_is_error_fn)dlsym(h, "ZSTD_isError");
        }
    }
    if (!fn_dec || !fn_err)
        return -1;

    size_t n = fn_dec(dst, dst_cap, src, src_len);
    if (fn_err(n) || n > dst_cap)
        return -1;
    *out_len = n;
    return 0;
}

/* Query the decompressed size recorded in a zstd frame (0 if unknown). */
static size_t suda_zstd_frame_size(const unsigned char *src, size_t src_len)
{
    static suda_zstd_frame_size_fn fn_size = NULL;
    static int tried = 0;
    if (!tried) {
        tried = 1;
        void *h = dlopen("libzstd.so.1", RTLD_LAZY);
        if (!h)
            h = dlopen("libzstd.so", RTLD_LAZY);
        if (h)
            fn_size = (suda_zstd_frame_size_fn)dlsym(h, "ZSTD_getFrameContentSize");
    }
    if (!fn_size)
        return 0;
    unsigned long long v = fn_size(src, src_len);
    /* ZSTD_CONTENTSIZE_UNKNOWN = -1, ZSTD_CONTENTSIZE_ERROR = -2 (ULL). */
    if (v == (unsigned long long)-1 || v == (unsigned long long)-2)
        return 0;
    return (size_t)v;
}

/* Walk a 0xBA55ED50 container, extracting uncompressed PTX entries.
 *
 * Header (LE): magic u32, version u16, header_size u16, fatbin_size u64, where
 * fatbin_size is the size of the entries region that follows the header.  nvcc
 * emits a leading header with fatbin_size == 0, so zero-sized headers are
 * skipped.  Each entry: type u16, version u16, entry_header_size u32,
 * padded_payload u32, unknown u32, payload_size u32, ...; the payload starts at
 * entry + entry_header_size.  type 1 is PTX.  Uncompressed PTX reports
 * payload_size == 0 and is padded with NULs.  Compressed PTX is decompressed
 * in memory: zstd frames (magic 28 b5 2f fd) via a dlopen'd libzstd.so.1, and
 * raw LZ4 blocks via the clean-room decoder, using the entry's uncompressed
 * size (header offset 20).  No -Xfatbin -compress=false is required. */
static suda_result_t suda_fatbin_scan_container(const unsigned char *d,
                                                size_t size,
                                                suda_fatbin_t *out)
{
    size_t pos = 0;
    int saw_magic = 0;
    while (pos + 16 <= size) {
        if (suda_rd32(d + pos, 1) != SUDA_FATBIN_MAGIC)
            break;
        saw_magic = 1;
        uint16_t hsz = (uint16_t)(d[pos + 6] | ((uint16_t)d[pos + 7] << 8));
        uint64_t fsz = suda_rd64(d + pos + 8, 1);
        if (hsz < 16 || pos + hsz > size)
            break;
        size_t end = pos + hsz + (size_t)fsz;
        if (end > size)
            end = size;
        if (fsz != 0) {
            size_t ep = pos + hsz;
            while (ep + 24 <= end) {
                uint16_t type = (uint16_t)(d[ep] | ((uint16_t)d[ep + 1] << 8));
                uint32_t ehs = suda_rd32(d + ep + 4, 1);
                uint32_t pad = suda_rd32(d + ep + 8, 1);
                uint32_t psz = suda_rd32(d + ep + 16, 1);
                if (ehs < 24 || ep + ehs > size)
                    break;
                size_t avail = size - (ep + ehs);
                size_t plen = psz ? psz : pad;
                if (plen > avail)
                    plen = avail;
                if (type == 1 && plen >= 4) {
                    const unsigned char *pay = d + ep + ehs;
                    uint32_t magic = suda_rd32(pay, 1);
                    uint32_t usize = (ehs >= 24) ? suda_rd32(d + ep + 20, 1) : 0;
                    suda_result_t r = SUDA_SUCCESS;
                    if (magic == SUDA_ZSTD_FRAME_MAGIC) {
                        size_t outn = suda_zstd_frame_size(pay, plen);
                        if (outn == 0) outn = usize;
                        if (outn > 0) {
                            unsigned char *buf = malloc(outn + 1);
                            if (!buf)
                                return SUDA_ERROR_OUT_OF_MEMORY;
                            size_t got = 0;
                            if (suda_zstd_decompress(pay, plen, buf, outn, &got) == 0 &&
                                got > 0) {
                                buf[got] = '\0';
                                r = suda_fatbin_add_ptx(out, buf, got);
                            }
                            free(buf);
                        }
                    } else if (suda_fatbin_looks_like_ptx(pay, plen)) {
                        r = suda_fatbin_add_ptx(out, pay, plen);
                    } else if (usize > 0) {
                        /* LZ4 block (raw, no frame header) */
                        unsigned char *buf = malloc(usize + 1);
                        if (!buf)
                            return SUDA_ERROR_OUT_OF_MEMORY;
                        int got = suda_lz4_block_decompress(pay, plen, buf, usize);
                        if (got > 0) {
                            buf[got] = '\0';
                            r = suda_fatbin_add_ptx(out, buf, (size_t)got);
                        }
                        free(buf);
                    }
                    if (r != SUDA_SUCCESS)
                        return r;
                }
                size_t step = (size_t)ehs + (pad ? pad : psz);
                if (step == 0 || ep + step > size)
                    break;
                ep += step;
            }
        }
        pos = end;
        if (out->num_entries > 0)
            break;
    }
    if (!saw_magic)
        return SUDA_ERROR_INVALID_IMAGE;
    out->is_fatbin = 1;
    if (out->num_entries == 0)
        return SUDA_ERROR_INVALID_IMAGE;
    return SUDA_SUCCESS;
}

/* ---- suda_fatbin_parse ---- */

suda_result_t suda_fatbin_parse(const void *data, size_t size,
                                suda_fatbin_t *fatbin_out)
{
    if (!data || !fatbin_out || size < 4)
        return SUDA_ERROR_INVALID_VALUE;

    memset(fatbin_out, 0, sizeof(*fatbin_out));

    const unsigned char *d = (const unsigned char *)data;

    /* Registration wrapper: {u32 magic=0x466243B1, u32 version, void *data,
     * void *filename}.  Follow `data` to the fatbin container. */
    if (suda_rd32(d, 1) == SUDA_FATBIN_WRAPPER_MAGIC) {
        if (size < 16)
            return SUDA_ERROR_INVALID_IMAGE;
        uint64_t ptr = suda_rd64(d + 8, 1);
        if (!ptr)
            return SUDA_ERROR_INVALID_IMAGE;
        return suda_fatbin_scan_container(
            (const unsigned char *)(uintptr_t)ptr, (size_t)64 * 1024 * 1024,
            fatbin_out);
    }

    if (suda_rd32(d, 1) == SUDA_FATBIN_MAGIC)
        return suda_fatbin_scan_container(d, size, fatbin_out);

    /* ELF-wrapped fatbin. */
    if (suda_fatbin_is_elf(data, size)) {
        int is_64 = (suda_fatbin_elf_class(data) == SUDA_ELF_CLASS_64);
        int is_lsb = (suda_fatbin_elf_data(data) == SUDA_ELF_DATA_LSB);
        return suda_fatbin_scan_sections(data, size, is_64, is_lsb, fatbin_out);
    }

    /* Raw PTX text. */
    if (!suda_fatbin_looks_like_ptx(d, size))
        return SUDA_ERROR_INVALID_IMAGE;

    fatbin_out->is_fatbin = 0;
    suda_result_t r = suda_fatbin_add_ptx(fatbin_out, d, size);
    if (r != SUDA_SUCCESS)
        suda_fatbin_destroy(fatbin_out);
    return r;
}

void suda_fatbin_destroy(suda_fatbin_t *fatbin)
{
    if (!fatbin)
        return;
    for (size_t i = 0; i < fatbin->num_entries; i++) {
        free(fatbin->ptx_entries[i]);
    }
    free(fatbin->ptx_entries);
    free(fatbin->ptx_sizes);
    memset(fatbin, 0, sizeof(*fatbin));
}

const char *suda_fatbin_get_ptx(const suda_fatbin_t *fatbin, size_t *size_out)
{
    if (!fatbin || fatbin->num_entries == 0)
        return NULL;
    if (size_out)
        *size_out = fatbin->ptx_sizes[0];
    return fatbin->ptx_entries[0];
}
