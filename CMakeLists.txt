cmake_minimum_required(VERSION 3.27)
project(_ext LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(BUILD_SHARED_LIBS "Build extensions as a shared library" ON)

# Find Python + nanobind
find_package(Python 3.8 COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE
  OUTPUT_VARIABLE nanobind_ROOT)
find_package(nanobind CONFIG REQUIRED)

# Find MLX via its own CMake config (mlx ships this for extension builds)
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m mlx --cmake-dir
  OUTPUT_STRIP_TRAILING_WHITESPACE
  OUTPUT_VARIABLE MLX_ROOT)
find_package(MLX CONFIG REQUIRED)

# C++ ops library
add_library(mlx_block_fp8_ops)
target_sources(mlx_block_fp8_ops PUBLIC ${CMAKE_CURRENT_LIST_DIR}/src/identity.cpp ${CMAKE_CURRENT_LIST_DIR}/src/block_fp8_qmv.cpp ${CMAKE_CURRENT_LIST_DIR}/src/block_fp8_qmm.cpp ${CMAKE_CURRENT_LIST_DIR}/src/block_fp8_gather.cpp)
target_include_directories(mlx_block_fp8_ops PUBLIC ${CMAKE_CURRENT_LIST_DIR}/src)
target_link_libraries(mlx_block_fp8_ops PUBLIC mlx)

# Metal library — use MLX's own helper, which knows about metal-cpp paths
if(MLX_BUILD_METAL)
  mlx_build_metallib(
    TARGET mlx_block_fp8_metallib
    TITLE mlx_block_fp8
    SOURCES ${CMAKE_CURRENT_LIST_DIR}/src/identity.metal ${CMAKE_CURRENT_LIST_DIR}/src/block_fp8_qmv.metal ${CMAKE_CURRENT_LIST_DIR}/src/block_fp8_qmm.metal ${CMAKE_CURRENT_LIST_DIR}/src/block_fp8_gather.metal
    INCLUDE_DIRS ${PROJECT_SOURCE_DIR} ${MLX_INCLUDE_DIRS}
    OUTPUT_DIRECTORY ${CMAKE_LIBRARY_OUTPUT_DIRECTORY})
  add_dependencies(mlx_block_fp8_ops mlx_block_fp8_metallib)
endif()

# nanobind module — NB_DOMAIN mlx for cross-module type sharing
nanobind_add_module(
  _ext
  NB_STATIC STABLE_ABI LTO NOMINSIZE
  NB_DOMAIN mlx
  ${CMAKE_CURRENT_LIST_DIR}/src/bindings.cpp)

target_link_libraries(_ext PRIVATE mlx_block_fp8_ops)

if(BUILD_SHARED_LIBS)
  target_link_options(_ext PRIVATE -Wl,-rpath,@loader_path)
endif()
