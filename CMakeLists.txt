cmake_minimum_required(VERSION 3.18)
project(pingpong_attention LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 14)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

option(PINGPONG_BUILD_DEMO "Build demo executable" ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  # CUDA 10.1 toolchain in this environment does not support newer arch tags.
  set(CMAKE_CUDA_ARCHITECTURES 75)
endif()

add_library(pingpong_attention STATIC
  src/pingpong_attention.cu
)

target_include_directories(pingpong_attention PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)

if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12.0)
  message(WARNING "CUDA toolkit < 12.0 detected. Hopper-specific kernel path is compile-disabled; fallback path will be used.")
endif()

if(PINGPONG_BUILD_DEMO)
  add_executable(pingpong_demo
    src/demo.cu
  )
  target_link_libraries(pingpong_demo PRIVATE pingpong_attention)
endif()
