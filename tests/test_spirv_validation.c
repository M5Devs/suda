/*
 * test_spirv_validation.c — SPIR-V validation test.
 *
 * Compiles a minimal PTX source to a SPIR-V binary via suda_ptx2spv_compile,
 * then validates the binary structure and (if available) runs spirv-val.
 * Fails loudly on any error.
 *
 * LGPL-3.0-or-later.
 */

#include "suda/ptx2spv.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>

static int failures = 0;

#define CHECK(cond, msg)                                              \
    do {                                                              \
        if (!(cond)) {                                                \
            fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__);   \
            failures++;                                               \
        }                                                             \
    } while (0)

int main(void)
{
    suda_result_t r;

    const char *ptx =
        ".version 7.0\n"
        ".target smpx\n"
        ".address_size 64\n"
        "\n"
        ".entry main(\n"
        "    .param .u64 ptr_out\n"
        ")\n"
        "{\n"
        "    ret;\n"
        "}\n";

    suda_spirv_binary_t bin;
    suda_spirv_binary_init(&bin);

    r = suda_ptx2spv_compile(ptx, &bin);
    CHECK(r == SUDA_SUCCESS, "suda_ptx2spv_compile must succeed");
    CHECK(bin.words != NULL, "SPIR-V words must be non-null");
    CHECK(bin.count >= 5, "SPIR-V must have at least the header");

    /* ---- Structural validation of the SPIR-V binary ---- */

    /* Magic number: 0x07230203 */
    CHECK(bin.words[0] == 0x07230203u, "SPIR-V magic number must be correct");

    /* Version: word 1 encodes major.minor.rev per SPIR-V spec:
     *   bits[31:16] = major, bits[15:8] = minor, bits[7:0] = rev */
    uint32_t version = bin.words[1];
    uint32_t major = (version >> 16) & 0xFFFFu;
    uint32_t minor = (version >> 8) & 0xFFu;
    uint32_t rev = version & 0xFFu;
    printf("SPIR-V version: %u.%u.%u\n", major, minor, rev);
    CHECK(major >= 1, "SPIR-V major version must be >= 1");

    /* Generator: word 2 */
    printf("SPIR-V generator: %u\n", bin.words[2]);

    /* Bound: word 3 must be >= number of ids used */
    uint32_t bound = bin.words[3];
    printf("SPIR-V bound: %u (word count=%zu)\n", bound, bin.count);
    CHECK(bound <= bin.count, "bound must not exceed word count");

    /* Schema: word 4 must be 0 */
    CHECK(bin.words[4] == 0, "SPIR-V schema must be 0");

    /* Verify every instruction's word count field is consistent. */
    size_t i = 5;
    while (i < bin.count) {
        uint32_t header = bin.words[i];
        uint16_t word_count = (uint16_t)(header >> 16);
        uint16_t opcode = (uint16_t)(header & 0xFFFFu);
        CHECK(word_count >= 1, "each instruction must have word_count >= 1");
        CHECK(i + word_count <= bin.count,
              "instruction must not overrun the binary");
        (void)opcode;
        i += word_count;
    }
    CHECK(i == bin.count, "instruction stream must end exactly at binary end");

    printf("SPIR-V binary structurally valid (%zu words, %zu bytes)\n",
           bin.count, bin.count * sizeof(uint32_t));

    /* ---- Run spirv-val if available ---- */
    {
        /* Write the binary to a temp file for spirv-val. */
        const char *tmp_path = "/tmp/suda_test_spirv.spv";
        FILE *f = fopen(tmp_path, "wb");
        if (f) {
            fwrite(bin.words, sizeof(uint32_t), bin.count, f);
            fclose(f);

            /* Try to run spirv-val with the correct target environment for SPIR-V 1.5. */
            char cmd[512];
            snprintf(cmd, sizeof(cmd),
                     "spirv-val --target-env spv1.5 %s 2>&1", tmp_path);
            int ret = system(cmd);
            if (ret == 0) {
                printf("spirv-val: PASS\n");
            } else if (ret == -1 || WEXITSTATUS(ret) == 127) {
                /* spirv-val not installed — structural validation is enough. */
                printf("spirv-val not installed; structural validation only.\n");
            } else {
                fprintf(stderr, "FAIL: spirv-val rejected the binary\n");
                failures++;
            }
        } else {
            fprintf(stderr, "WARNING: could not write temp SPIR-V file\n");
        }
    }

    suda_spirv_binary_destroy(&bin);

    /* ---- Invalid PTX must be rejected ---- */
    suda_spirv_binary_t bin2;
    suda_spirv_binary_init(&bin2);
    r = suda_ptx2spv_compile("not valid ptx at all", &bin2);
    CHECK(r != SUDA_SUCCESS, "invalid PTX must be rejected");
    CHECK(bin2.words == NULL || bin2.count == 0,
          "invalid PTX must produce no binary");
    suda_spirv_binary_destroy(&bin2);

    if (failures) {
        fprintf(stderr, "\n%d SPIR-V validation test(s) FAILED\n", failures);
        return 1;
    }
    printf("\nSPIR-V validation test PASSED\n");
    return 0;
}
