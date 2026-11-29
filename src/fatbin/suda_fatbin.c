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

/* ---- suda_fatbin_parse ---- */

suda_result_t suda_fatbin_parse(const void *data, size_t size,
                                suda_fatbin_t *fatbin_out)
{
    if (!data || !fatbin_out || size == 0)
        return SUDA_ERROR_INVALID_VALUE;

    memset(fatbin_out, 0, sizeof(*fatbin_out));

    /* If it's not an ELF, treat it as raw PTX text. */
    if (!suda_fatbin_is_elf(data, size)) {
        if (!suda_fatbin_is_ptx((const char *)data, size))
            return SUDA_ERROR_INVALID_IMAGE;

        fatbin_out->is_fatbin = 0;
        fatbin_out->num_entries = 1;
        fatbin_out->ptx_entries = calloc(1, sizeof(char *));
        fatbin_out->ptx_sizes = calloc(1, sizeof(size_t));
        if (!fatbin_out->ptx_entries || !fatbin_out->ptx_sizes) {
            free(fatbin_out->ptx_entries);
            free(fatbin_out->ptx_sizes);
            return SUDA_ERROR_OUT_OF_MEMORY;
        }
        fatbin_out->ptx_entries[0] = malloc(size + 1);
        if (!fatbin_out->ptx_entries[0]) {
            free(fatbin_out->ptx_entries);
            free(fatbin_out->ptx_sizes);
            return SUDA_ERROR_OUT_OF_MEMORY;
        }
        memcpy(fatbin_out->ptx_entries[0], data, size);
        fatbin_out->ptx_entries[0][size] = '\0';
        fatbin_out->ptx_sizes[0] = size + 1;
        return SUDA_SUCCESS;
    }

    int is_64 = (suda_fatbin_elf_class(data) == SUDA_ELF_CLASS_64);
    int is_lsb = (suda_fatbin_elf_data(data) == SUDA_ELF_DATA_LSB);

    return suda_fatbin_scan_sections(data, size, is_64, is_lsb, fatbin_out);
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
