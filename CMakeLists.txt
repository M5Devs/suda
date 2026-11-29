cmake_minimum_required(VERSION 3.10)
project(suda C)

set(SUDA_VERSION_MAJOR 0)
set(SUDA_VERSION_MINOR 1)
set(SUDA_VERSION_PATCH 0)
set(SUDA_VERSION "${SUDA_VERSION_MAJOR}.${SUDA_VERSION_MINOR}.${SUDA_VERSION_PATCH}")

# Pure C11, strict warnings, no hard Vulkan dependency (dlopen at runtime).
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

add_compile_options(-Wall -Wextra -Werror -O2 -fPIC -Wno-cast-function-type)

include_directories(include)

# Library sources
set(SUDA_SRCS
    src/abi/suda_driver.c
    src/abi/suda_runtime.c
    src/fatbin/suda_fatbin.c
    src/ptx2spv/suda_ptx2spv.c
    src/vk/vk_backend.c
    src/vk/vk_loader.c
)

add_library(suda STATIC ${SUDA_SRCS})
add_library(suda_shared SHARED ${SUDA_SRCS})

target_link_libraries(suda dl m)
target_link_libraries(suda_shared dl m)

set_target_properties(suda_shared PROPERTIES
    VERSION ${SUDA_VERSION}
    SOVERSION ${SUDA_VERSION_MAJOR}
)

# Tests
enable_testing()

add_executable(test_vector_add tests/test_vector_add.c)
target_link_libraries(test_vector_add suda dl m)
add_test(NAME test_vector_add COMMAND test_vector_add)

add_executable(test_vulkan_smoke tests/test_vulkan_smoke.c)
target_link_libraries(test_vulkan_smoke suda dl m)
add_test(NAME test_vulkan_smoke COMMAND test_vulkan_smoke)

add_executable(test_spirv_validation tests/test_spirv_validation.c)
target_link_libraries(test_spirv_validation suda dl m)
add_test(NAME test_spirv_validation COMMAND test_spirv_validation)

# Install
install(TARGETS suda suda_shared
        ARCHIVE DESTINATION lib
        LIBRARY DESTINATION lib)
install(DIRECTORY include/suda DESTINATION include/suda)
