# The text runtime module: one library file for each processor level, loaded by
# name at run time. Builds by itself, and as a folder of a larger project.
# README.md says how to build and test it.
cmake_minimum_required(VERSION 3.21)
project(cyxwiz_text_runtime VERSION 1.0.0 LANGUAGES C CXX)

include(cmake/ggml_pin.cmake)
include(cmake/ggml_source.cmake)
include(ExternalProject)

# ---- What a builder may choose ----------------------------------------------

set(CYXWIZ_GGML_SOURCE_DIR "" CACHE PATH
    "A folder that holds the pinned ggml's source (its CMakeLists.txt, include, src). Empty: download the pinned archive")
set(CYXWIZ_GGML_ARCHIVE_URL "" CACHE STRING
    "Another address of the pinned archive, such as file:///... Empty: the pin's own. Its SHA-256 is checked either way")
option(CYXWIZ_TEXT_RUNTIME_OPENMP "Compute with OpenMP's threads instead of the library's own" OFF)
option(CYXWIZ_TEXT_RUNTIME_ADDRESS_CHECK "Build the module, its tests and ggml with the compiler's address checker" OFF)
option(CYXWIZ_TEXT_RUNTIME_BUILD_TESTS "Build the module's own tests" ${PROJECT_IS_TOP_LEVEL})
option(CYXWIZ_TEXT_RUNTIME_BUILD_BENCH "Build the module's benchmark" ${PROJECT_IS_TOP_LEVEL})
set(CYXWIZ_TEXT_RUNTIME_GGML_JOBS 2 CACHE STRING "Compile jobs at a time while ggml is built")

if(NOT CYXWIZ_TEXT_RUNTIME_GGML_JOBS MATCHES "^[1-9][0-9]*$")
    message(FATAL_ERROR "CYXWIZ_TEXT_RUNTIME_GGML_JOBS is '${CYXWIZ_TEXT_RUNTIME_GGML_JOBS}'; it must be a number above 0.")
endif()

get_property(multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(PROJECT_IS_TOP_LEVEL AND NOT multi_config AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# ---- Processor levels --------------------------------------------------------

# Each level: the features of ggml's own processor variant of that name, the
# name of its Level in src/level.h, and its rank. Among the files a computer
# can run, the highest rank is the best one.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64)$" AND CMAKE_SIZEOF_VOID_P EQUAL 8
        AND NOT CMAKE_CXX_COMPILER_ARCHITECTURE_ID MATCHES "ARM" AND NOT CMAKE_OSX_ARCHITECTURES MATCHES "arm64")
    set(levels x64 haswell skylakex)
    set(features_x64 "")
    set(features_haswell SSE42 AVX F16C FMA AVX2 BMI2)
    set(features_skylakex SSE42 AVX F16C FMA AVX2 BMI2 AVX512)
    set(level_x64 Base)
    set(level_haswell Haswell)
    set(level_skylakex SkylakeX)
    set(rank_x64 1)
    set(rank_haswell 2)
    set(rank_skylakex 3)
else()
    # Any other processor: one file with what ggml takes for granted. Not tested.
    set(levels base)
    set(features_base "")
    set(level_base Base)
    set(rank_base 1)
endif()

# ---- ggml, once for each level -----------------------------------------------

cyxwiz_find_ggml_source(ggml_source)
string(SUBSTRING "${CYXWIZ_GGML_PIN_COMMIT}" 0 12 ggml_commit)

find_package(Threads REQUIRED)
if(CYXWIZ_TEXT_RUNTIME_OPENMP)
    find_package(OpenMP REQUIRED COMPONENTS C CXX)
endif()

# The configuration the nested builds are made in, by name: a project that sets
# no build type has an empty one, and then a nested build would choose for
# itself, and put its libraries into a folder this one does not look in.
if(multi_config)
    set(ggml_config "$<CONFIG>")
elseif(CMAKE_BUILD_TYPE)
    set(ggml_config "${CMAKE_BUILD_TYPE}")
else()
    set(ggml_config Release)
endif()

# What the nested builds must share with this one, so that their libraries link
# into it. Compiler flags of the outer project are left out on purpose: a flag
# that raises the processor level would end up in every file.
set(ggml_cache_args
    "-DCYXWIZ_GGML_SOURCE_DIR:PATH=${ggml_source}"
    "-DCYXWIZ_GGML_COMMIT:STRING=${ggml_commit}"
    "-DCYXWIZ_GGML_OPENMP:BOOL=${CYXWIZ_TEXT_RUNTIME_OPENMP}"
    "-DCYXWIZ_GGML_ADDRESS_CHECK:BOOL=${CYXWIZ_TEXT_RUNTIME_ADDRESS_CHECK}")
if(NOT multi_config)
    list(APPEND ggml_cache_args "-DCMAKE_BUILD_TYPE:STRING=${ggml_config}")
endif()
foreach(variable CMAKE_C_COMPILER CMAKE_CXX_COMPILER CMAKE_MAKE_PROGRAM CMAKE_CONFIGURATION_TYPES
                 CMAKE_MSVC_RUNTIME_LIBRARY CMAKE_OSX_ARCHITECTURES CMAKE_OSX_DEPLOYMENT_TARGET CMAKE_OSX_SYSROOT)
    if(DEFINED ${variable} AND NOT "${${variable}}" STREQUAL "")
        list(APPEND ggml_cache_args "-D${variable}:STRING=${${variable}}")
    endif()
endforeach()

if(WIN32)
    set(ggml_library_prefix "")
else()
    set(ggml_library_prefix "${CMAKE_STATIC_LIBRARY_PREFIX}")
endif()

# One after the other, and the module's own code after the last. A nested build
# is one job of the outer one: a build with N jobs runs at most N - 1 others
# beside the number of jobs above.
set(previous "")
foreach(level IN LISTS levels)
    set(binary "${CMAKE_CURRENT_BINARY_DIR}/ggml-${level}")
    set(library_folder "${binary}/lib/${ggml_config}")
    set(libraries_${level}
        "${library_folder}/${ggml_library_prefix}ggml-cpu${CMAKE_STATIC_LIBRARY_SUFFIX}"
        "${library_folder}/${ggml_library_prefix}ggml-base${CMAKE_STATIC_LIBRARY_SUFFIX}")
    ExternalProject_Add(cyxwiz-text-runtime-ggml-${level}
        SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/ggml"
        BINARY_DIR "${binary}"
        PREFIX "${CMAKE_CURRENT_BINARY_DIR}/ggml-steps-${level}"
        DOWNLOAD_COMMAND ""
        UPDATE_COMMAND ""
        INSTALL_COMMAND ""
        CMAKE_CACHE_ARGS ${ggml_cache_args} "-DCYXWIZ_GGML_FEATURES:STRING=${features_${level}}"
        BUILD_COMMAND "${CMAKE_COMMAND}" --build <BINARY_DIR> --config ${ggml_config}
                      --parallel ${CYXWIZ_TEXT_RUNTIME_GGML_JOBS} --target cyxwiz-ggml
        # The pinned source does not change under a build; what is built is looked at each time, which costs a moment
        BUILD_ALWAYS ON
        BUILD_BYPRODUCTS ${libraries_${level}}
        DEPENDS ${previous}
        USES_TERMINAL_CONFIGURE ON
        USES_TERMINAL_BUILD ON
        EXCLUDE_FROM_ALL ON)
    set(previous cyxwiz-text-runtime-ggml-${level})
endforeach()

# ---- The module's own code -----------------------------------------------------

# How the module, its tests and its benchmark are compiled.
function(cyxwiz_text_runtime_compile_like_the_module target)
    set_target_properties(${target} PROPERTIES
        CXX_STANDARD 17
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive- /Zc:__cplusplus /utf-8 /EHsc)
        target_compile_definitions(${target} PRIVATE _CRT_SECURE_NO_WARNINGS)
        if(CYXWIZ_TEXT_RUNTIME_ADDRESS_CHECK)
            target_compile_options(${target} PRIVATE /fsanitize=address /Zi)
        endif()
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
        if(CYXWIZ_TEXT_RUNTIME_ADDRESS_CHECK)
            target_compile_options(${target} PRIVATE -fsanitize=address -fno-omit-frame-pointer)
        endif()
    endif()
endfunction()

function(cyxwiz_text_runtime_link_like_the_module target)
    if(MSVC)
        # The address checker does not go with incremental linking
        target_link_options(${target} PRIVATE /INCREMENTAL:NO)
    elseif(CYXWIZ_TEXT_RUNTIME_ADDRESS_CHECK)
        target_link_options(${target} PRIVATE -fsanitize=address)
    endif()
endfunction()

# Compiled once, without a level's processor flags: abi, info and the test of
# the processor must run on every processor, and the rest of it is not where
# the time goes. What tells the files apart is in level.cpp.
add_library(cyxwiz-text-runtime-code OBJECT EXCLUDE_FROM_ALL
    include/cyxwiz_text_runtime.h
    src/device.cpp src/device.h
    src/exports.cpp
    src/graph.cpp src/graph.h
    src/inputs.cpp src/inputs.h
    src/level.h
    src/log.cpp src/log.h
    src/memory.cpp src/memory.h
    src/plan.cpp src/plan.h
    src/processor.cpp src/processor.h
    src/program.cpp src/program.h
    src/runtime.cpp src/runtime.h
    src/words.cpp src/words.h)
cyxwiz_text_runtime_compile_like_the_module(cyxwiz-text-runtime-code)
set_target_properties(cyxwiz-text-runtime-code PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON)
target_include_directories(cyxwiz-text-runtime-code PRIVATE include src)
target_include_directories(cyxwiz-text-runtime-code SYSTEM PRIVATE "${ggml_source}/include")
target_compile_definitions(cyxwiz-text-runtime-code PRIVATE
    CYXWIZ_TEXT_RUNTIME_BUILD
    "CYXWIZ_TEXT_RUNTIME_LIBRARY=\"ggml ${CYXWIZ_GGML_PIN_VERSION} (${ggml_commit})\"")
if(CYXWIZ_TEXT_RUNTIME_OPENMP)
    target_compile_definitions(cyxwiz-text-runtime-code PRIVATE CYXWIZ_TEXT_RUNTIME_OPENMP)
endif()
add_dependencies(cyxwiz-text-runtime-code ${previous})

# The files lie where the programs of the build lie, on every system, so that a
# program finds them in its own folder.
set(module_folder "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")
if(NOT module_folder)
    set(module_folder "${CMAKE_CURRENT_BINARY_DIR}/bin")
endif()

add_custom_target(cyxwiz-text-runtime ALL)
set(module_targets "")
foreach(level IN LISTS levels)
    set(target cyxwiz-text-runtime-cpu-${level})
    add_library(${target} MODULE EXCLUDE_FROM_ALL src/level.cpp $<TARGET_OBJECTS:cyxwiz-text-runtime-code>)
    cyxwiz_text_runtime_compile_like_the_module(${target})
    cyxwiz_text_runtime_link_like_the_module(${target})
    set_target_properties(${target} PROPERTIES
        PREFIX ""
        SUFFIX "${CMAKE_SHARED_LIBRARY_SUFFIX}"
        LIBRARY_OUTPUT_DIRECTORY "${module_folder}"
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON)
    target_compile_definitions(${target} PRIVATE
        CYXWIZ_TEXT_RUNTIME_LEVEL=${level_${level}}
        "CYXWIZ_TEXT_RUNTIME_LEVEL_NAME=\"${level}\""
        CYXWIZ_TEXT_RUNTIME_LEVEL_RANK=${rank_${level}})
    target_link_libraries(${target} PRIVATE ${libraries_${level}} Threads::Threads)
    if(CYXWIZ_TEXT_RUNTIME_OPENMP)
        target_link_libraries(${target} PRIVATE OpenMP::OpenMP_C OpenMP::OpenMP_CXX)
    endif()
    if(UNIX)
        target_link_libraries(${target} PRIVATE m ${CMAKE_DL_LIBS})
    endif()
    # Only the C interface is shown, whatever the libraries inside say of themselves
    if(APPLE)
        target_link_options(${target} PRIVATE "LINKER:-exported_symbol,_cyxwiz_text_runtime_*")
    elseif(UNIX)
        target_link_options(${target} PRIVATE "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/src/exports.map")
        set_property(TARGET ${target} APPEND PROPERTY LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/exports.map")
    endif()
    add_dependencies(${target} ${previous})
    list(APPEND module_targets ${target})
endforeach()
add_dependencies(cyxwiz-text-runtime ${module_targets})
set_property(GLOBAL PROPERTY CYXWIZ_TEXT_RUNTIME_MODULES ${module_targets})

# ---- Tests and benchmark ----------------------------------------------------------

if(CYXWIZ_TEXT_RUNTIME_BUILD_BENCH AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/CMakeLists.txt")
    add_subdirectory(bench)
endif()
if(CYXWIZ_TEXT_RUNTIME_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/CMakeLists.txt")
    enable_testing()
    add_subdirectory(tests)
endif()
