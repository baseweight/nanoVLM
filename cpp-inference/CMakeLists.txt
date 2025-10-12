cmake_minimum_required(VERSION 3.19)
project(nanovlm-executorch-cpp)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE Release)

# Fix for gflags CMake compatibility
set(CMAKE_POLICY_VERSION_MINIMUM 3.5)

# Find ExecuTorch
set(EXECUTORCH_ROOT "$ENV{EXECUTORCH_ROOT}" CACHE PATH "Path to ExecuTorch root directory")
if(NOT EXECUTORCH_ROOT)
    set(EXECUTORCH_ROOT "/home/bowserj/executorch")
endif()

message(STATUS "ExecuTorch root: ${EXECUTORCH_ROOT}")

# Set ExecuTorch build options (will use existing build if available)
option(EXECUTORCH_BUILD_EXTENSION_MODULE "" ON)
option(EXECUTORCH_BUILD_EXTENSION_DATA_LOADER "" ON)
option(EXECUTORCH_BUILD_EXTENSION_FLAT_TENSOR "" ON)
option(EXECUTORCH_BUILD_EXTENSION_TENSOR "" ON)
option(EXECUTORCH_BUILD_KERNELS_OPTIMIZED "" ON)
option(EXECUTORCH_BUILD_KERNELS_CUSTOM "" ON)
option(EXECUTORCH_BUILD_XNNPACK "" ON)

# Include ExecuTorch build system (this sets up all include paths automatically)
add_subdirectory(${EXECUTORCH_ROOT} ${CMAKE_BINARY_DIR}/executorch)

# Add Rust preprocessor include
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../rust-preprocessor/include)

# Add nlohmann/json include
include_directories(${EXECUTORCH_ROOT}/third-party/json/single_include)

# Link directories for Rust library
link_directories(${CMAKE_CURRENT_SOURCE_DIR}/../rust-preprocessor/target/release)

# Executables
add_executable(nanovlm-executorch main.cpp)
add_executable(test-vision-only test_vision_only.cpp)

# Link libraries
target_link_libraries(nanovlm-executorch PRIVATE
    # ExecuTorch core and extensions
    executorch
    extension_module_static
    extension_tensor

    # Operators - use optimized + portable combined
    optimized_native_cpu_ops_lib

    # LLM custom ops (includes SDPA)
    custom_ops

    # Rust preprocessing library
    nanovlm_preprocessor
)

target_link_libraries(test-vision-only PRIVATE
    # ExecuTorch core and extensions
    executorch
    extension_module_static
    extension_tensor

    # Operators - use optimized + portable combined
    optimized_native_cpu_ops_lib

    # LLM custom ops (includes SDPA)
    custom_ops
)

message(STATUS "Configured nanoVLM ExecuTorch C++ inference")
