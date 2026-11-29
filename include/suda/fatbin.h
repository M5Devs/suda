#ifndef SUDA_FATBIN_H
#define SUDA_FATBIN_H

/*
 * suda/fatbin.h — ELF / Fatbin parser & PTX extractor.
 *
 * Clean-room implementation. Parses NVIDIA Fatbin containers (which are ELF
 * files with PTX and SASS sections) and extracts embedded PTX text. No
 * NVIDIA headers or source code are referenced.
 */

#include "suda/abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* A Fatbin image parsed into its component PTX blobs. */
typedef struct suda_fatbin {
    /* Array of PTX entries extracted from the fatbin. */
    char   **ptx_entries;
    size_t  *ptx_sizes;      /* size in bytes of each PTX entry (incl NUL) */
    size_t   num_entries;
    int     is_fatbin;       /* 1 if recognized as a Fatbin, 0 if raw PTX */
} suda_fatbin_t;

/* Parse a buffer containing either a Fatbin (ELF-wrapped) or raw PTX text.
 * On success, *fatbin_out is populated and must be freed with
 * suda_fatbin_destroy. */
suda_result_t suda_fatbin_parse(const void *data, size_t size,
                                suda_fatbin_t *fatbin_out);

/* Free all resources associated with a parsed fatbin. */
void suda_fatbin_destroy(suda_fatbin_t *fatbin);

/* Return the first PTX entry (or the raw PTX if not a fatbin). */
const char *suda_fatbin_get_ptx(const suda_fatbin_t *fatbin, size_t *size_out);

#ifdef __cplusplus
}
#endif

#endif /* SUDA_FATBIN_H */