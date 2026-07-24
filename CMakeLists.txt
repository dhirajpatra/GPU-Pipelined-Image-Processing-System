cmake_minimum_required(VERSION 3.18)
project(gpu_image_pipeline LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Adjust to your GPU's compute capability (e.g. 61=Pascal, 75=Turing,
# 86=Ampere consumer, 89=Ada, 90=Hopper). 75;86;89 covers most recent cards;
# CMake will build fat binaries for all listed archs.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 61;75;86;89)
endif()

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -Wall")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 --use_fast_math")

include_directories(${CMAKE_SOURCE_DIR}/include)

add_executable(image_pipeline
    src/main.cpp
    src/bmp_image.cpp
    src/connected_components.cpp
    src/cuda_kernels.cu
    src/pipeline.cu
)

set_target_properties(image_pipeline PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)

target_link_libraries(image_pipeline PRIVATE cudart)
