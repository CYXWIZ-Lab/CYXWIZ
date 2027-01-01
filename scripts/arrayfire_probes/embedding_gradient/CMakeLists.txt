# Standalone ArrayFire check. Run embedding_gradient_probe <cpu|cuda|opencl|oneapi> [device].
cmake_minimum_required(VERSION 3.20)
project(embedding_gradient_probe LANGUAGES CXX)
find_package(ArrayFire REQUIRED)
add_executable(embedding_gradient_probe probe.cpp)
target_compile_features(embedding_gradient_probe PRIVATE cxx_std_17)
target_link_libraries(embedding_gradient_probe PRIVATE ArrayFire::af)
