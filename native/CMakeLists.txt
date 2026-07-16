cmake_minimum_required(VERSION 3.16...3.29)
project(CspaNative LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Same distribution + pin the eclat_cpp harness validated on Polaris:
# eliemichel/WebGPU-distribution, wgpu-native v24 (Naga there parses
# `enable subgroups;` — unlike Deno 2.9's bundled Naga). Switch backend
# with -DWEBGPU_BACKEND=DAWN for the native-Dawn column.
include(FetchContent)
# wgpu backend: pinned prebuilt tag (identical to eclat_cpp / Polaris).
# Dawn backend: the dual-backend distribution tag (Dawn built from source,
# needs Python 3): cmake -B build-dawn -DWEBGPU_BACKEND=DAWN
if(WEBGPU_BACKEND STREQUAL "DAWN")
    set(WEBGPU_DIST_TAG "v0.3.0-gamma")
else()
    set(WEBGPU_DIST_TAG "wgpu-v24.0.0.2")
endif()
FetchContent_Declare(
    webgpu
    GIT_REPOSITORY https://github.com/eliemichel/WebGPU-distribution
    GIT_TAG        ${WEBGPU_DIST_TAG}
    GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(webgpu)

add_executable(cspa_native main.cpp)
target_link_libraries(cspa_native PRIVATE webgpu)
target_copy_webgpu_binaries(cspa_native)

# Kernels are the browser build's WGSL files, verbatim — copied next to the
# binary so runtime substitution (__PROJECT__, OP_MODE, sort prelude) works
# identically to the TS side.
set(KERNEL_DIRS
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/kernels
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/radix_sort
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/update
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/set_ops
)
add_custom_command(TARGET cspa_native POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:cspa_native>/wgsl"
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${CMAKE_CURRENT_SOURCE_DIR}/../src" "$<TARGET_FILE_DIR:cspa_native>/wgsl"
    COMMENT "Copying WGSL kernel tree next to the binary"
)
