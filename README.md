# suda

**Clean-Room, Zero-Bloat CUDA-Compatible Runtime over Vulkan Compute in Pure C11**

suda is a from-scratch, LGPL-3.0-or-later re-implementation of the CUDA
Driver API (`libcuda`) and Runtime API (`libcudart`) that executes PTX
compute workloads through Vulkan Compute — on **AMD, Intel, and older or
dropped NVIDIA GPUs (Maxwell, Pascal, Volta)** — without the CUDA Toolkit.

## Motivation

The CUDA Toolkit is 15 GB+, forces proprietary headers (`cuda.h`,
`cuda_runtime.h`), ties you to NVIDIA GPUs, and dumps gigabytes of JIT
compiler cache onto your SSD, wearing it out. suda is the alternative:

* **Pure C11.** No C++, no LLVM, no Python runtime dependencies.
* **Clean-room.** Every ABI struct, constant, and entry point is implemented
  from public specifications and observed ABI behavior. No NVIDIA proprietary
  code is copied, included, or referenced.
* **Zero bloat.** Compiled binaries are megabytes, not gigabytes.
* **Anti-SSD-wear.** All shader/kernel caching is bounded in-memory (ring
  buffer) by default — nothing is dumped to disk.
* **Multi-vendor.** Runs CUDA/PTX compute via Vulkan on any Vulkan-capable
  GPU: AMD, Intel, and legacy NVIDIA.

## Building

suda has **zero hard build-time dependency on Vulkan**. `libvulkan.so.1` is
loaded at runtime via `dlopen`, so you only need a C compiler and `dl`.

```bash
# Using make (recommended)
make

# Using CMake
cmake -S . -B build && cmake --build build
```

Build flags: `-std=c11 -Wall -Wextra -Werror -O2`. Zero warnings are
treated as errors.

### Running the tests

```bash
make test
```

This builds and runs:

* `tests/test_vector_add` — end-to-end PTX → SPIR-V → Vulkan Vector Add.
* `tests/test_vulkan_smoke` — Vulkan device-enumeration smoke test.
* `tests/test_spirv_validation` — validates SPIR-V output with `spirv-val`.

## Project Structure

```
include/suda/     clean-room ABI declarations & internal headers
src/abi/          clean-room libcuda Driver API & libcudart Runtime API shims
src/fatbin/       ELF / Fatbin parser & PTX extractor
src/ptx2spv/      Pure C11 PTX parser + direct SPIR-V uint32 binary emitter
src/vk/           Vulkan Compute backend (device enum, VRAM, bounded cache)
tests/            Vector Add, SAXPY, reduction, multi-block 2D, loops, tiled
                  SGEMM + SPIR-V validation + Vulkan smoke test
```

## Engineering Rules (AGENTS.md)

All contributions must follow the strict rules in `AGENTS.md`:

1. **Pure C11 only** — no C++, no LLVM, no Python runtime deps.
2. **Clean-room rule** — never reference NVIDIA proprietary headers or code.
3. **Zero-bloat & anti-SSD-wear** — bounded in-memory kernel cache, never
   gigabytes of disk JIT cache.
4. **SPIR-V validation** — every SPIR-V binary emitted by `ptx2spv` must pass
   `spirv-val` in tests/CI.

## Roadmap

| Milestone | Goal |
|-----------|------|
| **0.1 (scaffolding)** | Clean-room ABI headers, driver/runtime API shims, Fatbin parser, PTX→SPIR-V emitter skeleton, Vulkan backend with device enumeration, Makefile/CMake, tests. |
| **0.2 (PTX front-end)** | Real PTX lexer/parser for a useful subset (loads, stores, arithmetic, addressing). |
| **0.3 (SPIR-V emitter)** | Direct SPIR-V binary emission from parsed PTX, validated with `spirv-val`. |
| **0.4 (Vulkan compute)** | Full Vulkan pipeline: shader modules, compute pipelines, descriptor sets, command buffers, kernel launch. |
| **0.5 (memory model)** | Device allocation, H2D/D2H/D2D copies, streams, events, synchronization. |
| **1.0 (beta)** | Vector Add end-to-end on AMD/Intel/legacy NVIDIA, bounded in-memory shader cache, CI with `spirv-val`. |

### Milestone 0.3 — implemented

The PTX→SPIR-V emitter now lowers real control flow and 2D indexing:

- **Multi-block 2D grids** — `%tid.x/.y/.z`, `%ctaid.x/.y`, `%nctaid.x/.y` map to
  `LocalInvocationId` / `WorkgroupId` / `NumWorkgroups` component extracts;
  integer index math (`mad.lo.s32`, `mul.lo.s32`, `add.s32`) and RPN byte-offset
  addressing (`[ptr + i*4]`).
- **64-bit addressing** — `cvta.to.global` carries buffer provenance; `mul.wide.s32`
  and `add.s64` build 64-bit offsets so `ld.global`/`st.global` use
  `OpAccessChain` on the right binding.
- **Real loops** — labels and `bra`/`@p bra` become structured
  `OpLoopMerge` + `OpPhi` with a dedicated continue block; loop-carried registers
  are renamed through phis, including nested loops.
- **Float immediates** — PTX hex floats (`0f3f800000`) decode to the exact
  `float` bit pattern.
- **2D tiled SGEMM** — a 16×16 shared-memory tiled kernel (`.shared` tiles,
  `bar.sync`, k-loop, `fma.f32`) computes `C = A*B` and matches a host reference.

Every emitted kernel (vector add, SAXPY, vector mul, reduction, multi-block,
loop, SGEMM, nvcc-style SAXPY) is validated with `spirv-val`.
`tests/test_nvcc_style.c` locks in the `nvcc --ptx` surface: `.visible .entry`,
register-array declarations (`.reg .b32 %r<6>;`), `ld.param.u64` into a pointer
register followed by `cvta.to.global`, an early-exit `@%p bra $L`, and
`fma.rn.f32`. A live `nvcc --ptx` round-trip (CUDA 13.0, `sm_75`) was verified
on a Colab Tesla T4: the nvcc-generated SAXPY PTX is fed straight to `suda` and
computes correct results. `nvcc` is not required by the build or CI.

## License

LGPL-3.0-or-later. See `LICENSE`.