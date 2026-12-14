# SUDA — Clean-Room, Zero-Bloat CUDA-compatible runtime over Vulkan Compute
# Pure C11 build. Zero hard build-time dependency on Vulkan (dlopen'd at runtime).

CC      ?= cc
AR      ?= ar
DEFAULT_GOAL := all
CFLAGS  := -std=c11 -Wall -Wextra -Werror -O2 -fPIC -Iinclude -Isrc -Wno-cast-function-type -pthread -MMD -MP
LDFLAGS :=
LDLIBS  := -ldl -lm -pthread

PREFIX  ?= /usr/local
LIBDIR  := $(PREFIX)/lib
INCDIR  := $(PREFIX)/include/suda

# Source sets
ABI_SRCS     := src/abi/suda_driver.c src/abi/suda_runtime.c
FATBIN_SRCS  := src/fatbin/suda_fatbin.c
PTX2SPV_SRCS := src/ptx2spv/suda_ptx2spv.c
VK_SRCS      := src/vk/vk_backend.c src/vk/vk_loader.c src/vk/shader_cache.c
SRCS         := $(ABI_SRCS) $(FATBIN_SRCS) $(PTX2SPV_SRCS) $(VK_SRCS)

# LD_PRELOAD libcudart drop-in (exports cuda*/__cuda* ABI, links libsuda.a)
CUDART_SRCS   := src/abi/suda_cudart_shim.c
CUDART_OBJS   := $(CUDART_SRCS:.c=.o)
CUDART_TARGET := libcudart.so

OBJS := $(SRCS:.c=.o)

TEST_SRCS := tests/test_vector_add.c tests/test_vulkan_smoke.c tests/test_spirv_validation.c tests/test_saxpy.c tests/test_vector_mul.c tests/test_shared_reduction.c tests/test_multi_block.c tests/test_loop.c tests/test_sgemm_tiled.c tests/test_nvcc_style.c tests/test_control.c tests/test_histogram.c tests/test_bandwidth.c tests/test_fatbin.c tests/test_preload.c tests/test_math_intrinsics.c tests/test_softmax.c tests/test_dequant_q4.c tests/test_rmsnorm.c tests/test_predication.c tests/test_trig.c tests/test_transformer_step.c tests/test_multifunc_ptx.c tests/test_shared_nvcc.c tests/test_local_vec.c
TEST_OBJS := $(TEST_SRCS:.c=.o)
TEST_BINS := tests/test_vector_add tests/test_vulkan_smoke tests/test_spirv_validation tests/test_saxpy tests/test_vector_mul tests/test_shared_reduction tests/test_multi_block tests/test_loop tests/test_sgemm_tiled tests/test_nvcc_style tests/test_control tests/test_histogram tests/test_bandwidth tests/test_fatbin tests/test_preload tests/test_math_intrinsics tests/test_softmax tests/test_dequant_q4 tests/test_rmsnorm tests/test_predication tests/test_trig tests/test_transformer_step tests/test_multifunc_ptx tests/test_shared_nvcc tests/test_local_vec

LIB_TARGET := libsuda.a
SHARED_TARGET := libsuda.so

.PHONY: all clean install test run-tests help

all: $(LIB_TARGET) $(SHARED_TARGET) $(CUDART_TARGET)

# Static library
$(LIB_TARGET): $(OBJS)
	$(AR) rcs $@ $(OBJS)

# Shared library
$(SHARED_TARGET): $(OBJS)
	$(CC) -shared -o $@ $(OBJS) $(LDLIBS)

# libcudart.so — LD_PRELOAD drop-in exporting the CUDA runtime ABI
$(CUDART_TARGET): $(CUDART_OBJS) $(LIB_TARGET)
	$(CC) -shared -o $@ $(CUDART_OBJS) $(LIB_TARGET) $(LDLIBS)

# Compile C sources
%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

# ---- Tests ----

tests/test_vector_add: tests/test_vector_add.o $(LIB_TARGET)
	$(CC) $(CFLAGS) -o $@ tests/test_vector_add.o -L. -lsuda $(LDLIBS)

tests/test_vulkan_smoke: tests/test_vulkan_smoke.o $(LIB_TARGET)
	$(CC) $(CFLAGS) -o $@ tests/test_vulkan_smoke.o -L. -lsuda $(LDLIBS)

tests/test_spirv_validation: tests/test_spirv_validation.o $(LIB_TARGET)
	$(CC) $(CFLAGS) -o $@ tests/test_spirv_validation.o -L. -lsuda $(LDLIBS)

tests/test_saxpy: tests/test_saxpy.o $(LIB_TARGET)
	$(CC) $(CFLAGS) -o $@ tests/test_saxpy.o -L. -lsuda $(LDLIBS)

tests/test_vector_mul: tests/test_vector_mul.o $(LIB_TARGET)
	$(CC) $(CFLAGS) -o $@ tests/test_vector_mul.o -L. -lsuda $(LDLIBS)

tests/test_shared_reduction: tests/test_shared_reduction.o $(LIB_TARGET)
	$(CC) $(CFLAGS) -o $@ tests/test_shared_reduction.o -L. -lsuda $(LDLIBS)

tests/test_multi_block: tests/test_multi_block.o $(LIB_TARGET)
	$(CC) $(CFLAGS) -o $@ tests/test_multi_block.o -L. -lsuda $(LDLIBS)

tests/test_loop: tests/test_loop.o $(LIB_TARGET)
	$(CC) $(CFLAGS) -o $@ tests/test_loop.o -L. -lsuda $(LDLIBS)

tests/test_sgemm_tiled: tests/test_sgemm_tiled.o $(LIB_TARGET)
	$(CC) $(CFLAGS) -o $@ tests/test_sgemm_tiled.o -L. -lsuda $(LDLIBS)

tests/test_nvcc_style: tests/test_nvcc_style.o $(LIB_TARGET)
	$(CC) $(CFLAGS) -o $@ tests/test_nvcc_style.o -L. -lsuda $(LDLIBS)

tests/test_control: tests/test_control.o $(LIB_TARGET)
	$(CC) $(CFLAGS) -o $@ tests/test_control.o -L. -lsuda $(LDLIBS)

tests/test_histogram: tests/test_histogram.o $(LIB_TARGET)
	$(CC) $(CFLAGS) -o $@ tests/test_histogram.o -L. -lsuda $(LDLIBS)

tests/test_bandwidth: tests/test_bandwidth.o $(LIB_TARGET)
	$(CC) $(CFLAGS) -o $@ tests/test_bandwidth.o -L. -lsuda $(LDLIBS)

tests/test_fatbin: tests/test_fatbin.o $(LIB_TARGET)
	$(CC) $(CFLAGS) -o $@ tests/test_fatbin.o -L. -lsuda $(LDLIBS)

tests/test_preload: tests/test_preload.o $(CUDART_TARGET)
	$(CC) $(CFLAGS) -o $@ tests/test_preload.o -L. -lcudart $(LDLIBS)

tests/test_math_intrinsics: tests/test_math_intrinsics.o $(LIB_TARGET)
	$(CC) $(CFLAGS) -o $@ tests/test_math_intrinsics.o -L. -lsuda $(LDLIBS)

tests/test_softmax: tests/test_softmax.o $(LIB_TARGET)
	$(CC) $(CFLAGS) -o $@ tests/test_softmax.o -L. -lsuda $(LDLIBS)

tests/test_dequant_q4: tests/test_dequant_q4.o $(LIB_TARGET)
	$(CC) $(CFLAGS) -o $@ tests/test_dequant_q4.o -L. -lsuda $(LDLIBS)

tests/test_rmsnorm: tests/test_rmsnorm.o $(LIB_TARGET)
	$(CC) $(CFLAGS) -o $@ tests/test_rmsnorm.o -L. -lsuda $(LDLIBS)

tests/test_predication: tests/test_predication.o $(LIB_TARGET)
	$(CC) $(CFLAGS) -o $@ tests/test_predication.o -L. -lsuda $(LDLIBS)

tests/test_trig: tests/test_trig.o $(LIB_TARGET)
	$(CC) $(CFLAGS) -o $@ tests/test_trig.o -L. -lsuda $(LDLIBS)

tests/test_transformer_step: tests/test_transformer_step.o $(LIB_TARGET)
	$(CC) $(CFLAGS) -o $@ tests/test_transformer_step.o -L. -lsuda $(LDLIBS)

tests/test_multifunc_ptx: tests/test_multifunc_ptx.o $(LIB_TARGET)
	$(CC) $(CFLAGS) -o $@ tests/test_multifunc_ptx.o -L. -lsuda $(LDLIBS)
tests/test_shared_nvcc: tests/test_shared_nvcc.o $(LIB_TARGET)
	$(CC) $(CFLAGS) -o $@ tests/test_shared_nvcc.o -L. -lsuda $(LDLIBS)

tests/test_local_vec: tests/test_local_vec.o $(LIB_TARGET)
	$(CC) $(CFLAGS) -o $@ tests/test_local_vec.o -L. -lsuda $(LDLIBS)


test: $(TEST_BINS)
	@set -e; \
	for t in $(TEST_BINS); do \
		echo "=== Running $$t ==="; \
		LD_LIBRARY_PATH=.:$$LD_LIBRARY_PATH ./$$t; \
	done

run-tests: test

# ---- Install ----

install: $(LIB_TARGET) $(SHARED_TARGET) $(CUDART_TARGET)
	install -d $(DESTDIR)$(LIBDIR) $(DESTDIR)$(INCDIR)
	install -m 644 $(LIB_TARGET) $(DESTDIR)$(LIBDIR)/
	install -m 755 $(SHARED_TARGET) $(DESTDIR)$(LIBDIR)/
	install -d $(DESTDIR)$(INCDIR)/abi
	install -m 644 include/suda/*.h $(DESTDIR)$(INCDIR)/
	install -m 644 include/suda/abi.h $(DESTDIR)$(INCDIR)/
	@true

# ---- Clean ----

clean:
	rm -f $(OBJS) $(LIB_TARGET) $(SHARED_TARGET) $(CUDART_OBJS) $(CUDART_TARGET) $(TEST_OBJS) $(TEST_BINS)
	rm -f tests/*.o

# ---- Help ----

help:
	@echo "SUDA build targets:"
	@echo "  all            Build static and shared libraries"
	@echo "  test           Build and run all tests"
	@echo "  run-tests      Same as test"
	@echo "  clean          Remove all build artifacts"
	@echo "  install        Install headers and libraries to PREFIX"
	@echo ""
	@echo "Variables:"
	@echo "  CC             C compiler (default: cc)"
	@echo "  PREFIX         Install prefix (default: /usr/local)"
	@echo "  CFLAGS         Extra compiler flags"
	@echo ""
	@echo "Note: libvulkan.so.1 is loaded at runtime via dlopen. No Vulkan"
	@echo "headers or libraries are required at build time."

-include $(OBJS:.o=.d) $(CUDART_OBJS:.o=.d) $(TEST_OBJS:.o=.d)
