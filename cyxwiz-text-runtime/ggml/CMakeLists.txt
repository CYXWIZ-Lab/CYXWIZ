# Builds ggml for one processor level, or for graphics cards with Vulkan, as
# static libraries, with ggml's own build files. The module's CMakeLists.txt
# configures this project once for each of them (a nested build), because
# ggml's feature switches hold for a whole build. It is a project of its own
# around ggml rather than ggml itself: ggml's build expects files that the
# pinned archive leaves out when it is the top project.
cmake_minimum_required(VERSION 3.21)
project(cyxwiz_text_runtime_ggml LANGUAGES C CXX)

if(NOT CYXWIZ_GGML_SOURCE_DIR OR NOT CYXWIZ_GGML_COMMIT)
    message(FATAL_ERROR "This project is configured by the text runtime module's build, not by hand.")
endif()

# Static, nothing loaded at run time, nothing of the building computer.
set(BUILD_SHARED_LIBS OFF)
set(GGML_BACKEND_DL OFF)
set(GGML_NATIVE OFF)
set(GGML_CCACHE OFF)
set(GGML_ALL_WARNINGS OFF)
set(GGML_BUILD_TESTS OFF)
set(GGML_BUILD_EXAMPLES OFF)

# Only the processor part, or that for Vulkan.
set(GGML_CPU ON)
set(GGML_VULKAN ${CYXWIZ_GGML_VULKAN})
set(GGML_BLAS OFF)
set(GGML_METAL OFF)
set(GGML_ACCELERATE OFF)
# The fast matrix product; off by default when ggml is built by itself.
set(GGML_LLAMAFILE ON)
set(GGML_OPENMP ${CYXWIZ_GGML_OPENMP})

# With GGML_NATIVE off ggml switches several of these on by itself, so every
# one is set, on or off.
foreach(feature SSE42 AVX AVX2 AVX_VNNI BMI2 FMA F16C AVX512 AVX512_VBMI AVX512_VNNI AVX512_BF16
                AMX_TILE AMX_INT8 AMX_BF16)
    if(feature IN_LIST CYXWIZ_GGML_FEATURES)
        set(GGML_${feature} ON)
    else()
        set(GGML_${feature} OFF)
    endif()
endforeach()

# ggml asks git for a commit; inside another repository that would be the
# commit of the wrong project.
set(GIT_EXE "" CACHE STRING "Not used: the commit is the pin's" FORCE)
set(GGML_BUILD_COMMIT "${CYXWIZ_GGML_COMMIT}")

# The libraries end up inside a module that shows only its own interface.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_C_VISIBILITY_PRESET hidden)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)

if(CYXWIZ_GGML_ADDRESS_CHECK)
    if(MSVC)
        add_compile_options(/fsanitize=address /Z7)
    else()
        add_compile_options(-fsanitize=address -fno-omit-frame-pointer)
    endif()
endif()

# Without this a Debug build of ggml ends the whole program when it meets a
# number that is not finite; the module reports those itself.
add_compile_definitions(NDEBUG)

# One place for the libraries whatever the generator.
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib/$<CONFIG>")

add_subdirectory("${CYXWIZ_GGML_SOURCE_DIR}" ggml EXCLUDE_FROM_ALL)

# What the outer build asks for. A target of this folder: some generators do
# not find one of a folder below by its name.
add_custom_target(cyxwiz-ggml)
if(CYXWIZ_GGML_VULKAN)
    # Brings ggml-base with it. Nothing of the processor part is used beside it
    add_dependencies(cyxwiz-ggml ggml-vulkan)
else()
    add_dependencies(cyxwiz-ggml ggml-cpu)
endif()
