# Standalone probe of ArrayFire backend behaviour (see probe.cpp).
# Not part of the CyxWiz build:
#   cmake -S . -B build -DArrayFire_DIR=<ArrayFire>/cmake
#   cmake --build build --config Release
cmake_minimum_required(VERSION 3.20)
project(oneapi_signed_zero_probe CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(ArrayFire REQUIRED)
add_executable(oneapi_signed_zero_probe probe.cpp)
target_link_libraries(oneapi_signed_zero_probe PRIVATE ArrayFire::af)
