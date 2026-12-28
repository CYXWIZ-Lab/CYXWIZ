# Standalone check: memory of matrix products that are not waited for (see probe.cpp).
# Not part of the CyxWiz build:
#   cmake -S . -B build -DArrayFire_DIR=<ArrayFire>/cmake
#   cmake --build build --config Release
cmake_minimum_required(VERSION 3.20)
project(matmul_hidden_copies_probe CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(ArrayFire REQUIRED)
add_executable(matmul_hidden_copies_probe probe.cpp)
target_include_directories(matmul_hidden_copies_probe PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../../cyxwiz-backend/src/algorithms)
target_compile_definitions(matmul_hidden_copies_probe PRIVATE NOMINMAX)
target_link_libraries(matmul_hidden_copies_probe PRIVATE ArrayFire::af psapi)
