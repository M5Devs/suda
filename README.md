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

This builds and runs 25 tests:

* `tests/test_vector_add` — end-to-end PTX → SPIR-V → Vulkan Vector Add.
* `tests/test_vulkan_smoke` — Vulkan device-enumeration smoke test.
* `tests/test_spirv_validation` — validates every emitted SPIR-V with `spirv-val`.
* `tests/test_saxpy`, `test_vector_mul`, `test_shared_reduction`,
  `test_multi_block`, `test_loop`, `test_sgemm_tiled` — compute correctness.
* `tests/test_nvcc_style` — hand-written nvcc-shaped PTX round-trip.
* `tests/test_control` — bitwise/predicate ops, full if-else, and a
  loop-carried pointer-stepping sum.
* `tests/test_histogram` — 256-bin histogram via `atom.global.add.u32`, exact.
* `tests/test_bandwidth` — 16/32 MiB H2D→kernel→D2H bandwidth + bounded
  shader-cache stress.
* `tests/test_math_intrinsics`, `test_softmax`, `test_dequant_q4`,
  `test_rmsnorm` — math/intrinsic kernels (incl. nvcc's `rcp`-based rsqrt).
* `tests/test_predication`, `test_trig` — general predication and `sin`/`cos`.
* `tests/test_transformer_step` — end-to-end transformer forward step.
* `tests/test_fatbin`, `test_preload` — fatbin parsing and `LD_PRELOAD` shim.
* `tests/test_multifunc_ptx` — multiple `.entry` kernels in one module.
* `tests/test_shared_nvcc` — nvcc-style `.shared .b8 name[N]` round-trip.
* `tests/test_local_vec` — nvcc-style `.local` private depot (`.local`/`ld.local`/
  `st.local`) round-trip plus `.v2`/`.v4` vectorised global/shared loads/stores.

## Quick Start / Usage

Run an **existing, unmodified CUDA binary** on top of Vulkan — no recompile and
no CUDA Toolkit at runtime. `make` builds the `LD_PRELOAD` shims; point the app
at suda's clean-room `libcudart.so`:

```bash
make
LD_PRELOAD=./libcudart.so ./your_cuda_app
```

The app's embedded PTX is parsed, lowered to SPIR-V, validated with `spirv-val`,
and dispatched to the Vulkan compute backend; results return through the normal
CUDA API.

**Building your own kernels.** Compile normally with `nvcc` — no special flags.
Multiple `__global__` kernels per translation unit are supported, and the fatbin
PTX may be **compressed** (zstd or LZ4) or uncompressed; suda decompresses it
transparently at load time:

```bash
nvcc --cudart shared \
     -gencode arch=compute_75,code=compute_75 \
     -o your_cuda_app main.cu kernel_a.cu kernel_b.cu
```

On a headless/remote host, add the vendor Vulkan ICD to the loader path:

```bash
LD_LIBRARY_PATH=/usr/lib64-nvidia:. LD_PRELOAD=./libcudart.so ./your_cuda_app
```

## Project Structure

```
include/suda/     clean-room ABI declarations & internal headers
src/abi/          clean-room libcuda Driver API & libcudart Runtime API shims
src/fatbin/       ELF / Fatbin parser & PTX extractor
src/ptx2spv/      Pure C11 PTX parser + direct SPIR-V uint32 binary emitter
src/vk/           Vulkan Compute backend (device enum, VRAM, bounded cache)
tests/            Vector Add, SAXPY, reduction, multi-block 2D, loops, tiled
                  SGEMM, control flow, histogram, bandwidth/cache + SPIR-V
                  validation + Vulkan smoke test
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

| Milestone | Goal | Status |
|-----------|------|--------|
| **0.1 (scaffolding)** | Clean-room ABI headers, driver/runtime API shims, Fatbin parser, PTX→SPIR-V emitter skeleton, Vulkan backend with device enumeration, Makefile/CMake, tests. | ✅ Done |
| **0.2 (PTX front-end)** | Real PTX lexer/parser for a useful subset (loads, stores, arithmetic, addressing). | ✅ Done |
| **0.3 (SPIR-V emitter)** | Direct SPIR-V binary emission from parsed PTX, validated with `spirv-val`. | ✅ Done |
| **0.4 (Vulkan compute)** | Full Vulkan pipeline: shader modules, compute pipelines, descriptor sets, command buffers, kernel launch. | ✅ Done |
| **0.5 (memory model)** | Device allocation, H2D/D2H/D2D copies, streams, events, synchronization. | ✅ Done |
| **0.6 (predication, trig, transformer)** | General predication (OpPhi dominance), `sin`/`cos`/`silu` trig intrinsics, and an end-to-end tiny Llama transformer forward pass; a live unmodified `nvcc` binary runs via `LD_PRELOAD` (512/512, max\|err\|=0 on a Tesla T4). | ✅ Done |
| **0.7 (multi-function modules)** | Multiple kernels per fatbin/module, transparent zstd/LZ4 PTX decompression, and per-entry SPIR-V lowering — the one-kernel-per-TU limitation is gone. An unmodified 8-kernel `nvcc` `transformer.cu` (single TU, no special flags) runs end-to-end (512/512, max\|err\|=8.94e-08 on a Tesla T4). | ✅ Done |
| **0.8 (local memory + vectorized ld/st)** | Per-thread private `.local` depot (`__local_depot`/`%SPL` + `add.s64` provenance; `ld.local`/`st.local` for u8/s8/u16/s16/u32/s32/f32/u64) and `.v2`/`.v4` vectorised loads/stores (f32/u32, global + shared). Every emitted binary passes `spirv-val`, and the full suite runs clean on llvmpipe under `VK_LAYER_KHRONOS_validation` with 0 VUID errors. | ✅ Done |
| **1.0 (beta)** | Vector Add end-to-end on AMD/Intel/legacy NVIDIA, bounded in-memory shader cache, CI with `spirv-val`. | ⏳ Planned |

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
- **Bitwise & predicate ops** — `and/or/xor/shl/shr.(u|s)32/64` and
  `and/or/xor/not.pred` lower to `OpBitwise*`, `OpShift*`, and `OpLogical*`.
- **Full structured if-else** — a `then` arm that ends with a forward `bra`
  past an `else` arm becomes `OpSelectionMerge` + `OpBranchConditional`, with
  `OpPhi` for registers merged across the arms. Early-exit if-guards get phis
  too, so body-written values stay dominance-correct.
- **Bottom-tested loops & pointer stepping** — a `@p bra header` back edge
  becomes the continue-block condition, and 64-bit pointer registers carry
  their provenance byte-offset through a parallel `OpPhi`, so nvcc's
  `add.s64 %rd,%rd,4` stepping survives iterations.
- **Atomics** — `atom.global.add.u32/s32` → `OpAtomicIAdd` (Device scope,
  Relaxed); `atom.shared.add` uses Workgroup scope. `red.*.add` accepted too.
- **Memory-bandwidth & cache stress** — `tests/test_bandwidth.c` measures
  H2D→kernel→D2H GB/s over 16/32 MiB and hammers the bounded shader cache,
  asserting it never exceeds `SUDA_SHADER_CACHE_MAX_BYTES` with exact
  accounting (zero leaks).

Every emitted kernel (vector add, SAXPY, vector mul, reduction, multi-block,
loop, SGEMM, nvcc-style SAXPY, control, psum, histogram, scale) is validated
with `spirv-val`.
`tests/test_nvcc_style.c` locks in the `nvcc --ptx` surface: `.visible .entry`,
register-array declarations (`.reg .b32 %r<6>;`), `ld.param.u64` into a pointer
register followed by `cvta.to.global`, an early-exit `@%p bra $L`, and
`fma.rn.f32`. Live `nvcc --ptx` round-trips (CUDA 13.0, `sm_75`) were verified
on a Colab Tesla T4: nvcc-generated SAXPY and a clean-room 64×64×48 SGEMM
(`or.pred`, forward `bra`, unrolled k-loop with pointer stepping) run straight
through `suda` and match the CPU reference (SGEMM max|err| = 0). `nvcc` is not
required by the build or CI.

## License

LGPL-3.0-or-later. See `LICENSE`.