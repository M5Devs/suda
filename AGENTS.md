# AGENTS.md — SUDA Engineering Rules

SUDA is a **Clean-Room, Zero-Bloat CUDA-compatible runtime over Vulkan Compute
in Pure C11**, licensed under **LGPL-3.0-or-later**.

These rules are strict and apply to **all future work** in this repository.
Do not deviate without updating this file.

---

## 1. Language — Pure C11 Only

- All source code must compile as **C11** (`-std=c11`).
- **No C++** (no `.cpp`, no classes, no templates, no exceptions, no RTTI).
- **No LLVM** dependency of any kind.
- **No Python runtime dependencies** (build, CI, and tooling must not require a
  Python interpreter at runtime).
- Compile with: `-std=c11 -Wall -Wextra -Werror -O2`.
- Zero warnings treated as errors.

---

## 2. Clean-Room Rule — NO NVIDIA Proprietary Code

- **NEVER** copy, include, or reference NVIDIA proprietary headers:
  - `cuda.h`, `cuda_runtime.h`, `device_launch_parameters.h`, etc.
  - Any header from the CUDA Toolkit, CUDA Driver, or CUDA Runtime SDKs.
- **NEVER** reference CUDA Toolkit code or EULA-restricted SDKs.
- All ABI structs, enums, and constants must be **clean-room implemented**
  from public specifications and observed ABI behavior.
- The `libcuda` Driver API and `libcudart` Runtime API are re-implemented as
  clean-room shims in `src/abi/`. They are **compatible** with the CUDA ABI but
  **do not contain** any NVIDIA source.

If you are unsure whether a symbol or constant is NVIDIA-proprietary, ask
before adding it. When in doubt, implement it from scratch using public docs.

---

## 3. Zero-Bloat & Anti-SSD-Wear Rule

- Compiled binaries must stay tiny (megabytes, not gigabytes).
- **All shader/kernel caching must be bounded in-memory** (ring buffer) by
  default.
- **NEVER** dump gigabytes of JIT cache to disk.
- If a cache eviction policy is needed, use LRU within the bounded in-memory
  ring buffer.
- Disk persistence of compiled kernels is strictly forbidden unless explicitly
  opted into by the user via a config flag.

---

## 4. Validation — SPIR-V

- Every SPIR-V binary emitted by `ptx2spv` **must** be validated using
  `spirv-val` in tests/CI.
- No SPIR-V binary may be shipped to the Vulkan backend without passing
  `spirv-val`.
- The `tests/` directory must include a SPIR-V validation test that runs
  `spirv-val` on emitter output.

---

## 5. Directory Layout (do not restructure without consensus)

```
include/suda/     clean-room ABI declarations & internal headers
src/abi/          clean-room libcuda Driver API & libcudart Runtime API shims
src/fatbin/       ELF / Fatbin parser & PTX extractor
src/ptx2spv/      Pure C11 PTX parser + direct SPIR-V uint32 binary emitter
src/vk/           Vulkan Compute backend (device enum, VRAM, bounded cache)
tests/            Minimal Vector Add test + SPIR-V validation test
```

---

## 6. Build System

- A `Makefile` is the primary build (optional `CMakeLists.txt`).
- `libvulkan.so.1` is loaded at runtime via `dlopen` — **zero hard build-time
  dependency** on Vulkan headers/libraries.
- Target binaries must remain small (single-digit MBs typical).

---

## 7. Testing

- `tests/` must contain a real Vector Add test that exercises the full
  PTX→SPIR-V→Vulkan pipeline end-to-end.
- `tests/` must contain a Vulkan device-enumeration smoke test.
- `tests/` must contain a SPIR-V validation test invoking `spirv-val`.
- Tests must **not** silently pass; they must fail loudly on any error.

---

## 8. Review Checklist (for every change)

- [ ] Compiles with `-std=c11 -Wall -Wextra -Werror -O2`
- [ ] No C++, LLVM, or Python runtime deps added
- [ ] No NVIDIA proprietary headers or code referenced
- [ ] All constants/ABI structs clean-room implemented
- [ ] Binaries stay small (MBs, not GBs)
- [ ] Kernel caching is bounded in-memory (ring buffer)
- [ ] SPIR-V output validated with `spirv-val` in tests/CI
- [ ] `libvulkan.so.1` loaded via `dlopen` (no hard link)
- [ ] New code has matching test coverage in `tests/`
