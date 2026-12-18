cmake_minimum_required(VERSION 3.22)
project(vortex_infer VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(VORTEX_ENABLE_CUDA "Build CUDA kernels if nvcc is available" OFF)
option(VORTEX_CUDA_ARCH "Target CUDA SM architecture" "30")

add_compile_options(
    -O3
    -march=native
    -mavx2
    -mfma
    -Wall
    -Wextra
    -Werror
    -Wpedantic
)

add_library(vortex_core INTERFACE)
target_include_directories(vortex_core INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

if(VORTEX_ENABLE_CUDA)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_ARCHITECTURES ${VORTEX_CUDA_ARCH})
    target_compile_definitions(vortex_core INTERFACE VORTEX_HAS_CUDA=1)
endif()

add_executable(vortex_step1_smoke
    src/step1_smoke.cpp
)
target_link_libraries(vortex_step1_smoke PRIVATE vortex_core pthread)

add_executable(vortex_step2_smoke
    src/step2_smoke.cpp
)
target_link_libraries(vortex_step2_smoke PRIVATE vortex_core)

add_executable(vortex_step3_smoke
    src/step3_smoke.cpp
)
target_link_libraries(vortex_step3_smoke PRIVATE vortex_core)

include(CheckLanguage)
check_language(CUDA)

if(CMAKE_CUDA_COMPILER)
enable_language(CUDA)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

add_library(vortex_cuda_ops STATIC
src/fused_gemm.cu
)
target_include_directories(vortex_cuda_ops PUBLIC include)
set_target_properties(vortex_cuda_ops PROPERTIES
CUDA_ARCHITECTURES "52"
POSITION_INDEPENDENT_CODE ON
)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/step4_smoke.cpp")
add_executable(vortex_step4_smoke src/step4_smoke.cpp)
target_link_libraries(vortex_step4_smoke PRIVATE vortex_cuda_ops pthread)
endif()
else()
message(STATUS "vortex-infer: CUDA compiler not found; skipping CUDA targets")
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/step5_smoke.cpp")
add_executable(vortex_step5_smoke src/step5_smoke.cpp)
target_link_libraries(vortex_step5_smoke PRIVATE vortex_core pthread)
endif()
