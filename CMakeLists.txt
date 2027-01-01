cmake_minimum_required(VERSION 3.20)

# Standalone Windows CMake configurations also need the GLFW activation fix,
# and DuckDB's for the newer compilers of Visual Studio 2026.
# The toolchain runs the manifest install inside project().
if(CMAKE_HOST_WIN32 AND NOT "${CMAKE_CURRENT_SOURCE_DIR}/vcpkg-ports" IN_LIST VCPKG_OVERLAY_PORTS)
    foreach(port glfw3 duckdb)
        if(NOT "${CMAKE_CURRENT_SOURCE_DIR}/vcpkg-ports/${port}" IN_LIST VCPKG_OVERLAY_PORTS)
            list(APPEND VCPKG_OVERLAY_PORTS "${CMAKE_CURRENT_SOURCE_DIR}/vcpkg-ports/${port}")
        endif()
    endforeach()
endif()
# A library's build files go once it is installed: together they take tens of
# gigabytes. Its logs stay, and so do the downloads.
if(NOT DEFINED VCPKG_INSTALL_OPTIONS)
    set(VCPKG_INSTALL_OPTIONS --clean-buildtrees-after-build --clean-packages-after-build)
endif()
# vcpkg builds with the installed CMake when that is newer than its own (3.31),
# and boost-locale 1.89 does not configure with CMake 4.5: vcpkg then takes its own.
if(CMAKE_VERSION VERSION_GREATER_EQUAL 4.5 AND NOT DEFINED ENV{VCPKG_FORCE_SYSTEM_BINARIES})
    set(ENV{VCPKG_FORCE_DOWNLOADED_BINARIES} 1)
endif()
if(CMAKE_HOST_WIN32 AND NOT CYXWIZ_BUILD_INSTALLER_ONLY)
    include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/CyxWizArrayFireWindows.cmake")
    cyxwiz_check_arrayfire_before_libraries()
endif()

project(CyxWiz
    VERSION 0.1.0
    DESCRIPTION "CyxWiz visual machine-learning and data workflow platform"
    LANGUAGES CXX C
)

# C++ Standard
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Export compile commands for IDE support
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Add custom cmake modules path (for FindONNXRuntime, etc.)
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(CyxWizWindowsResources)
include(CyxWizTestScratchUserFolders)
include(CyxWizTestDeviceSwitch)
include(CyxWizHttplib)
include(CyxWizProviderTable)

# Build options
option(CYXWIZ_BUILD_ENGINE "Build CyxWiz Engine (Desktop Client)" ON)
option(CYXWIZ_BUILD_SERVER_NODE "Build CyxWiz Server Node" ON)
option(CYXWIZ_BUILD_INSTALLER_ONLY "Build only the standalone installer and backend manager" OFF)
set(CYXWIZ_INSTALLER_BOOTSTRAP_METADATA_DIR "" CACHE PATH
    "Release-signed trust, catalog, and manifest bundle staged below runtime/")
option(CYXWIZ_BUILD_TESTS "Build tests" ON)
# Before any add_subdirectory: add_test() in a directory processed before
# enable_testing() is dropped, which hid every contract test registered
# from cyxwiz-engine (cmake/CyxWizInstallerTargets.cmake) from ctest.
if(CYXWIZ_BUILD_TESTS)
    enable_testing()
endif()
option(CYXWIZ_ENABLE_SENTENCEPIECE "Enable optional SentencePiece tokenizer provider" OFF)
if(CYXWIZ_ENABLE_SENTENCEPIECE)
    message(STATUS
        "SentencePiece tokenizer provider requested. Configure vcpkg with "
        "--x-feature=sentencepiece or set SentencePiece_DIR to the official C++ package.")
endif()
option(CYXWIZ_ENABLE_CUDA "Enable CUDA support for ArrayFire" ON)
option(CYXWIZ_ENABLE_OPENCL "Enable OpenCL support for ArrayFire" ON)
option(CYXWIZ_ENABLE_ONNX "Enable ONNX Runtime support" ON)
option(CYXWIZ_ENABLE_GGUF "Enable GGUF/llama.cpp support for LLMs" ON)
option(CYXWIZ_ENABLE_PYTORCH "Enable LibTorch for the PyTorch parity oracle tests and the server node's optional TorchScript model import; never an engine compute dependency (docs/internals/architecture/compute-back-ends.md)" ON)
option(CYXWIZ_ENABLE_ASAN "Enable AddressSanitizer for memory error detection" OFF)
option(CYXWIZ_BUILD_ASSISTANT_PLUGIN "Build the experimental CyxWiz assistant plugin" OFF)
option(CYXWIZ_BUILD_MUJOCO_PLUGIN "Build the optional MuJoCo simulation plugin" OFF)
option(CYXWIZ_BUILD_TEXT_RUNTIME "Build the text runtime module files (a language model's scores from its plan, on a pinned library of their own; cyxwiz-text-runtime/README.md)" ON)

# Platform detection
if(WIN32)
    set(CYXWIZ_PLATFORM "Windows")
    add_compile_definitions(CYXWIZ_PLATFORM_WINDOWS)
elseif(APPLE)
    set(CYXWIZ_PLATFORM "macOS")
    add_compile_definitions(CYXWIZ_PLATFORM_MACOS)
elseif(UNIX)
    set(CYXWIZ_PLATFORM "Linux")
    add_compile_definitions(CYXWIZ_PLATFORM_LINUX)
    # Keep our static spdlog and fmt out of every dynamic symbol table.
    # ArrayFire's backends carry their own spdlog with default visibility; an
    # executable that exports ours (it does, because libcyxwiz-backend.so
    # defines the same symbols) makes ld.so bind ArrayFire's calls to our
    # copy, a different version, and the first device query aborts with
    # "free(): invalid pointer". Each library and plugin then keeps its own
    # spdlog and fmt (on Windows they share vcpkg's spdlog.dll); the Engine
    # hands its logger to the backend (cyxwiz::UseHostLogger) so the
    # backend's lines still reach the Engine's log.
    # Only archives whose state no library of ours shares across a library
    # boundary are listed, not ALL: protobuf, for one, is shared between the
    # Engine and the backend today, and splitting it would need its own check.
    add_link_options(
        "LINKER:--exclude-libs,libspdlog.a:libspdlogd.a:libfmt.a:libfmtd.a")
endif()

message(STATUS "Building CyxWiz for ${CYXWIZ_PLATFORM}")

# Build type specific flags
if(CMAKE_BUILD_TYPE MATCHES Debug)
    add_compile_definitions(CYXWIZ_DEBUG)
    add_compile_definitions(CYXWIZ_ENABLE_LOGGING)
    add_compile_definitions(CYXWIZ_ENABLE_PROFILING)
    message(STATUS "Debug build - Logging and profiling enabled")
elseif(CMAKE_BUILD_TYPE MATCHES Release)
    add_compile_definitions(CYXWIZ_RELEASE)
    add_compile_definitions(NDEBUG)
    message(STATUS "Release build - Optimizations enabled")
endif()

# Build speed (TOFIX242 step B). Committed here so every branch builds the same way.
# CYXWIZ_COMPILE_JOBS caps the compiler processes of one build, so the machine
# stays usable while it builds: logical processors - 4 on machines with more
# than 8, every processor on smaller ones (build servers).
cmake_host_system_information(RESULT _cyxwiz_cores QUERY NUMBER_OF_LOGICAL_CORES)
if(_cyxwiz_cores GREATER 8)
    math(EXPR _cyxwiz_compile_jobs "${_cyxwiz_cores} - 4")
else()
    set(_cyxwiz_compile_jobs ${_cyxwiz_cores})
endif()
set(CYXWIZ_COMPILE_JOBS ${_cyxwiz_compile_jobs} CACHE STRING
    "Compiler processes one build runs at once (default: logical processors - 4 above 8)")
set(CYXWIZ_LINK_JOBS 2 CACHE STRING "Ninja generators: links one build runs at once")
# Visual Studio: one pool of CYXWIZ_COMPILE_JOBS compiler processes for the
# whole solution (MSBuild's MultiToolTask), however many projects MSBuild builds
# at once (-m), instead of /MP in every project times the MSBuild nodes. The pool
# is per build, not shared by every build on the machine
# (EnforceProcessCountAcrossBuilds): a shared pool loses its places when a build
# is killed, and every later build on the machine then waits with no compiler.
if(CMAKE_GENERATOR MATCHES "^Visual Studio")
    list(APPEND CMAKE_VS_GLOBALS
        "UseMultiToolTask=true"
        "CL_MPCount=${CYXWIZ_COMPILE_JOBS}")
endif()
# Ninja: compiles and links in their own pools (a test links the whole Engine
# library; links are memory heavy).
if(CMAKE_GENERATOR MATCHES "Ninja")
    set_property(GLOBAL APPEND PROPERTY JOB_POOLS
        cyxwiz_compile=${CYXWIZ_COMPILE_JOBS} cyxwiz_link=${CYXWIZ_LINK_JOBS})
    set(CMAKE_JOB_POOL_COMPILE cyxwiz_compile)
    set(CMAKE_JOB_POOL_LINK cyxwiz_link)
endif()

# Compiler-specific flags
if(MSVC)
    add_compile_options(/W4 /WX- /MP${CYXWIZ_COMPILE_JOBS})
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
else()
    add_compile_options(-Wall -Wextra -Wpedantic)
    if(CMAKE_BUILD_TYPE MATCHES Debug)
        add_compile_options(-g -O0)
    else()
        add_compile_options(-O3)
    endif()
endif()

# AddressSanitizer support
# MSVC ASan requires all linked libraries to be built with ASan.
# Since vcpkg binaries aren't ASan-enabled, we can only use ASan for:
#   1. Standalone tests that don't link vcpkg (test_asan_memory)
#   2. Linux/macOS builds with Clang (better mixed-binary support)
#   3. Full rebuild with custom vcpkg ASan triplet
if(CYXWIZ_ENABLE_ASAN)
    message(STATUS "AddressSanitizer enabled")

    # Helper function to enable ASan on specific targets
    function(target_enable_asan target_name)
        if(MSVC)
            target_compile_options(${target_name} PRIVATE /fsanitize=address /Zi)
            target_link_options(${target_name} PRIVATE /DEBUG)
        else()
            target_compile_options(${target_name} PRIVATE -fsanitize=address -fno-omit-frame-pointer -g)
            target_link_options(${target_name} PRIVATE -fsanitize=address)
            if(NOT APPLE)
                target_compile_options(${target_name} PRIVATE -fsanitize=leak)
                target_link_options(${target_name} PRIVATE -fsanitize=leak)
            endif()
        endif()
    endfunction()

    # On non-MSVC (Clang/GCC), enable ASan globally - better mixed-binary support
    if(NOT MSVC)
        add_compile_options(-fsanitize=address -fno-omit-frame-pointer -g)
        add_link_options(-fsanitize=address)
        if(NOT APPLE)
            add_compile_options(-fsanitize=leak)
            add_link_options(-fsanitize=leak)
        endif()
        message(STATUS "  Global ASan enabled (Clang/GCC)")
    else()
        message(STATUS "  MSVC: ASan available for standalone tests only (test_asan_memory)")
        message(STATUS "  For full ASan, use Clang or rebuild vcpkg with ASan triplet")
    endif()
endif()

# Keep the standalone installer independent from the Engine dependency graph.
if(CYXWIZ_BUILD_INSTALLER_ONLY)
    set(CYXWIZ_BUILD_ENGINE OFF CACHE BOOL "Build CyxWiz Engine" FORCE)
    set(CYXWIZ_BUILD_SERVER_NODE OFF CACHE BOOL "Build CyxWiz Server Node" FORCE)

    find_package(nlohmann_json CONFIG REQUIRED)
    find_package(OpenSSL REQUIRED)
    find_package(imgui CONFIG REQUIRED)
    find_package(glfw3 CONFIG REQUIRED)
    find_package(glad CONFIG REQUIRED)

    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
    set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")

    add_subdirectory(redist/bootstrapper)
    include(CyxWizInstallerTargets)

    if(CYXWIZ_BUILD_TESTS)
        enable_testing()
        add_test(
            NAME backend_pack_manager_model_contract
            COMMAND test_backend_pack_manager_model
        )
        add_test(
            NAME installer_verification_summary_contract
            COMMAND test_installer_verification_summary
        )
    endif()
    cyxwiz_scratch_user_folders_for_tests()
    cyxwiz_test_device_switch_for_tests()

    message(STATUS "Configured standalone CyxWiz installer targets")
    return()
endif()

# Find vcpkg packages
find_package(fmt CONFIG REQUIRED)
find_package(spdlog CONFIG REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)
find_package(Protobuf CONFIG REQUIRED)
find_package(gRPC CONFIG REQUIRED)
find_package(unofficial-sqlite3 CONFIG REQUIRED)
find_package(OpenSSL REQUIRED)
if(CYXWIZ_BUILD_ENGINE)
    find_package(libvterm CONFIG REQUIRED)
endif()

# Python/pybind11 (optional)
option(CYXWIZ_ENABLE_PYTHON "Enable Python scripting support" ON)
# Release builds bundle Python 3.12 and must not silently drop scripting.
option(CYXWIZ_REQUIRE_PYTHON "Fail configuration unless Python 3.12 scripting is available" OFF)
if(CYXWIZ_REQUIRE_PYTHON AND NOT CYXWIZ_ENABLE_PYTHON)
    message(FATAL_ERROR "CYXWIZ_REQUIRE_PYTHON needs CYXWIZ_ENABLE_PYTHON=ON")
endif()
if(CYXWIZ_ENABLE_PYTHON)
    # Find Python 3.12 specifically (avoid 3.14+)
    find_package(Python3 3.12 EXACT COMPONENTS Interpreter Development QUIET)
    if(NOT Python3_FOUND AND NOT CYXWIZ_REQUIRE_PYTHON)
        # Fallback to Python 3.12-3.13 range
        find_package(Python3 3.12...3.13 COMPONENTS Interpreter Development QUIET)
    endif()

    if(Python3_FOUND)
        message(STATUS "Python ${Python3_VERSION} found at ${Python3_EXECUTABLE}")
        # The PYTHONHOME of this Python, for the tests that start their own
        # interpreter: the folder its standard library belongs to. On Windows
        # the interpreter's; elsewhere the library is in <home>/lib/python3.x
        # and the interpreter may be in another folder (vcpkg: tools/python3).
        if(WIN32)
            get_filename_component(CYXWIZ_TEST_PYTHON_HOME "${Python3_EXECUTABLE}" DIRECTORY)
        else()
            get_filename_component(CYXWIZ_TEST_PYTHON_HOME "${Python3_STDLIB}/../.." ABSOLUTE)
        endif()
        set(PYBIND11_PYTHON_VERSION ${Python3_VERSION})
        set(PYBIND11_FINDPYTHON ON)
    endif()

    if(APPLE AND TARGET Iconv::Iconv AND Iconv_INCLUDE_DIR MATCHES "/[^/]+\\.sdk/usr/include/?$")
        get_target_property(_cyxwiz_iconv_include_dirs Iconv::Iconv INTERFACE_INCLUDE_DIRECTORIES)
        if(_cyxwiz_iconv_include_dirs)
            list(REMOVE_ITEM _cyxwiz_iconv_include_dirs "${Iconv_INCLUDE_DIR}")
            set_property(TARGET Iconv::Iconv PROPERTY
                INTERFACE_INCLUDE_DIRECTORIES "${_cyxwiz_iconv_include_dirs}")
        endif()
        unset(_cyxwiz_iconv_include_dirs)
    endif()

    if(Python3_FOUND)
        unset(PYTHON_MODULE_EXTENSION CACHE)
        unset(PYTHON_MODULE_DEBUG_POSTFIX CACHE)
        unset(PYTHON_IS_DEBUG CACHE)
        find_package(pybind11 CONFIG QUIET)
    endif()

    if(Python3_FOUND AND pybind11_FOUND)
        message(STATUS "pybind11 found - Python scripting enabled")
        set(CYXWIZ_HAS_PYTHON ON CACHE BOOL "Python available" FORCE)
        # Linux with a static libpython (vcpkg's): Python's modules (csv, NumPy,
        # pycyxwiz) take its symbols from the program, which hides them unless
        # it is told to export them. A shared libpython gives them itself.
        if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND Python3_LIBRARIES MATCHES "libpython[^;]*\\.a")
            set_property(TARGET pybind11::embed APPEND PROPERTY INTERFACE_LINK_OPTIONS
                "LINKER:--export-dynamic-symbol=Py*" "LINKER:--export-dynamic-symbol=_Py*")
        endif()
    elseif(CYXWIZ_REQUIRE_PYTHON)
        message(FATAL_ERROR "Python 3.12 development files and pybind11 are required (CYXWIZ_REQUIRE_PYTHON=ON)")
    else()
        message(WARNING "Python 3.12-3.13 development files and pybind11 are required - Python scripting disabled")
        set(CYXWIZ_HAS_PYTHON OFF CACHE BOOL "Python available" FORCE)
    endif()
else()
    set(CYXWIZ_HAS_PYTHON OFF CACHE BOOL "Python available" FORCE)
endif()

# ONNX Runtime (optional)
# Cross-platform support:
#   Windows: vcpkg install onnxruntime-gpu (includes CUDA/TensorRT providers)
#   Linux:   vcpkg install onnxruntime or install from https://github.com/microsoft/onnxruntime/releases
#   macOS:   Vendored in third_party/onnxruntime (vcpkg has Abseil compatibility issues)
if(CYXWIZ_ENABLE_ONNX)
    # On macOS, use vendored ONNX Runtime to avoid package manager conflicts
    if(APPLE)
        message(STATUS "macOS detected - checking for vendored ONNX Runtime")

        # Look for vendored ONNX Runtime in third_party
        set(VENDORED_ONNXRUNTIME_DIR "${CMAKE_SOURCE_DIR}/third_party/onnxruntime")

        if(EXISTS "${VENDORED_ONNXRUNTIME_DIR}/lib/libonnxruntime.dylib")
            message(STATUS "ONNX Runtime found (vendored) - ONNX support enabled")
            message(STATUS "  Location: ${VENDORED_ONNXRUNTIME_DIR}")

            # Create imported target for vendored library
            add_library(onnxruntime::onnxruntime SHARED IMPORTED)
            set_target_properties(onnxruntime::onnxruntime PROPERTIES
                IMPORTED_LOCATION "${VENDORED_ONNXRUNTIME_DIR}/lib/libonnxruntime.dylib"
                INTERFACE_INCLUDE_DIRECTORIES "${VENDORED_ONNXRUNTIME_DIR}/include"
            )
            set(CYXWIZ_HAS_ONNX ON CACHE BOOL "ONNX Runtime available" FORCE)
        else()
            message(WARNING "ONNX Runtime not found in third_party/ - ONNX support disabled")
            message(STATUS "Download from: https://github.com/microsoft/onnxruntime/releases")
            message(STATUS "Extract to: ${VENDORED_ONNXRUNTIME_DIR}")
            set(CYXWIZ_HAS_ONNX OFF CACHE BOOL "ONNX Runtime available" FORCE)
        endif()
    else()
        # Non-macOS: Check for pre-built GPU version first, then vcpkg
        # First check for pre-built ONNX Runtime GPU in external/onnxruntime-gpu
        set(_PREBUILT_ORT_DIR "${CMAKE_SOURCE_DIR}/external/onnxruntime-gpu")
        if(EXISTS "${_PREBUILT_ORT_DIR}/lib/onnxruntime.lib" AND WIN32)
            message(STATUS "ONNX Runtime found (pre-built GPU) - ONNX support enabled")
            message(STATUS "  Location: ${_PREBUILT_ORT_DIR}")

            # Use custom FindONNXRuntime module which will find the pre-built version
            find_package(ONNXRuntime QUIET)
            if(ONNXRuntime_FOUND)
                set(CYXWIZ_HAS_ONNX ON CACHE BOOL "ONNX Runtime available" FORCE)
                if(ONNXRUNTIME_HAS_CUDA)
                    message(STATUS "  CUDA provider available")
                    set(CYXWIZ_HAS_ONNX_CUDA ON CACHE BOOL "ONNX Runtime CUDA available" FORCE)
                endif()
            endif()
        else()
            # Try vcpkg CONFIG mode
            find_package(onnxruntime CONFIG QUIET)
            if(onnxruntime_FOUND)
                message(STATUS "ONNX Runtime found (CONFIG) - ONNX support enabled")
                set(CYXWIZ_HAS_ONNX ON CACHE BOOL "ONNX Runtime available" FORCE)
                # vcpkg's Linux port (1.23) gives the target no include directory;
                # its headers are in include/onnxruntime.
                get_target_property(_ort_includes onnxruntime::onnxruntime INTERFACE_INCLUDE_DIRECTORIES)
                if(NOT _ort_includes)
                    find_path(CYXWIZ_ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h PATH_SUFFIXES onnxruntime)
                    if(CYXWIZ_ONNXRUNTIME_INCLUDE_DIR)
                        set_property(TARGET onnxruntime::onnxruntime APPEND PROPERTY
                            INTERFACE_INCLUDE_DIRECTORIES "${CYXWIZ_ONNXRUNTIME_INCLUDE_DIR}")
                    else()
                        message(WARNING "ONNX Runtime headers (onnxruntime_cxx_api.h) not found - ONNX support disabled")
                        set(CYXWIZ_HAS_ONNX OFF CACHE BOOL "ONNX Runtime available" FORCE)
                    endif()
                endif()
            else()
                # Fallback to custom FindONNXRuntime module
                find_package(ONNXRuntime QUIET)
                if(ONNXRuntime_FOUND)
                    message(STATUS "ONNX Runtime found (MODULE) - ONNX support enabled")
                    set(CYXWIZ_HAS_ONNX ON CACHE BOOL "ONNX Runtime available" FORCE)
                    if(ONNXRUNTIME_HAS_CUDA)
                        message(STATUS "  CUDA provider available")
                        set(CYXWIZ_HAS_ONNX_CUDA ON CACHE BOOL "ONNX Runtime CUDA available" FORCE)
                    endif()
                else()
                    message(WARNING "ONNX Runtime not found - ONNX support disabled")
                    message(STATUS "Install via:")
                    message(STATUS "  Windows: vcpkg install onnxruntime-gpu")
                    message(STATUS "  Linux:   vcpkg install onnxruntime")
                    set(CYXWIZ_HAS_ONNX OFF CACHE BOOL "ONNX Runtime available" FORCE)
                endif()
            endif()
        endif()
    endif()

    # ONNX protobuf definitions for export (separate from runtime)
    if(APPLE)
        # On macOS, try to find ONNX from Homebrew
        # Note: May cause protobuf version conflicts with vcpkg's gRPC protobuf
        find_package(ONNX CONFIG QUIET)
        if(ONNX_FOUND)
            message(STATUS "ONNX protobuf found (Homebrew) - ONNX export enabled on macOS")
            set(CYXWIZ_HAS_ONNX_EXPORT ON CACHE BOOL "ONNX export available" FORCE)
        else()
            message(STATUS "ONNX export disabled on macOS (ONNX package not found)")
            message(STATUS "Install via: brew install onnx")
            set(CYXWIZ_HAS_ONNX_EXPORT OFF CACHE BOOL "ONNX export available" FORCE)
        endif()
    else()
        # Non-macOS platforms: use vcpkg ONNX
        find_package(ONNX CONFIG QUIET)
        if(ONNX_FOUND)
            message(STATUS "ONNX protobuf found - ONNX export enabled")
            set(CYXWIZ_HAS_ONNX_EXPORT ON CACHE BOOL "ONNX export available" FORCE)
        else()
            set(CYXWIZ_HAS_ONNX_EXPORT OFF CACHE BOOL "ONNX export available" FORCE)
        endif()
    endif()
else()
    set(CYXWIZ_HAS_ONNX OFF CACHE BOOL "ONNX Runtime available" FORCE)
    set(CYXWIZ_HAS_ONNX_EXPORT OFF CACHE BOOL "ONNX export available" FORCE)
endif()

# llama.cpp for GGUF model support (LLMs)
# Cross-platform support:
#   Windows: vcpkg install llama-cpp[cuda] (CUDA backend)
#   Linux:   vcpkg install llama-cpp (CPU) or llama-cpp[cuda]
#   macOS:   vcpkg install llama-cpp[metal] (Metal backend)
if(CYXWIZ_ENABLE_GGUF)
    # First try vcpkg CONFIG mode
    find_package(llama CONFIG QUIET)
    if(llama_FOUND)
        message(STATUS "llama.cpp found (CONFIG) - GGUF support enabled")
        set(CYXWIZ_HAS_GGUF ON CACHE BOOL "llama.cpp available" FORCE)
    else()
        # Fallback to custom FindLlamaCpp module
        find_package(LlamaCpp QUIET)
        if(LlamaCpp_FOUND)
            message(STATUS "llama.cpp found (MODULE) - GGUF support enabled")
            set(CYXWIZ_HAS_GGUF ON CACHE BOOL "llama.cpp available" FORCE)
            if(LLAMACPP_HAS_CUDA)
                message(STATUS "  CUDA backend available")
            endif()
            if(LLAMACPP_HAS_METAL)
                message(STATUS "  Metal backend available")
            endif()
            if(LLAMACPP_HAS_VULKAN)
                message(STATUS "  Vulkan backend available")
            endif()
        else()
            message(WARNING "llama.cpp not found - GGUF support disabled")
            message(STATUS "Install via:")
            message(STATUS "  Windows: vcpkg install llama-cpp[cuda]")
            message(STATUS "  Linux:   vcpkg install llama-cpp")
            message(STATUS "  macOS:   vcpkg install llama-cpp[metal]")
            set(CYXWIZ_HAS_GGUF OFF CACHE BOOL "llama.cpp available" FORCE)
        endif()
    endif()
else()
    set(CYXWIZ_HAS_GGUF OFF CACHE BOOL "llama.cpp available" FORCE)
endif()

# LibTorch: PyTorch parity ORACLE for tests, plus the server node's optional
# TorchScript model import (cyxwiz-server-node/src/model_loader.cpp).
# Ruling 2026-09-24 (tofix114, docs/internals/architecture/compute-back-ends.md):
# LibTorch is not a backend compute framework of the engine. No engine
# compute target (cyxwiz-backend, cyxwiz-engine, pycyxwiz) may link
# ${TORCH_LIBRARIES}; GPU execution of CyxWiz graphs belongs to ArrayFire
# plus the native neural providers. Allowed linkers: test targets guarded by
# CYXWIZ_HAS_PYTORCH and the server node's external-model loader.
# Cross-platform support:
#   Windows: Download from pytorch.org, set TORCH_DIR environment variable
#   Linux:   Download from pytorch.org or conda install pytorch
#   macOS:   Download from pytorch.org
# Note: LibTorch provides TorchConfig.cmake, so CONFIG mode is preferred
if(CYXWIZ_ENABLE_PYTORCH)
    # First try CMake CONFIG mode (official LibTorch provides TorchConfig.cmake)
    find_package(Torch CONFIG QUIET HINTS
        $ENV{TORCH_DIR}
        ${TORCH_DIR}
    )
    if(Torch_FOUND)
        message(STATUS "LibTorch found (CONFIG) - PyTorch support enabled")
        set(CYXWIZ_HAS_PYTORCH ON CACHE BOOL "LibTorch available" FORCE)
        if(TORCH_CUDA_LIBRARIES)
            message(STATUS "  CUDA support available")
        endif()
    else()
        # Fallback to custom FindTorch module
        find_package(Torch QUIET)
        if(Torch_FOUND)
            message(STATUS "LibTorch found (MODULE) - PyTorch support enabled")
            set(CYXWIZ_HAS_PYTORCH ON CACHE BOOL "LibTorch available" FORCE)
            if(TORCH_HAS_CUDA)
                message(STATUS "  CUDA support available")
            endif()
        else()
            message(WARNING "LibTorch not found - PyTorch support disabled")
            message(STATUS "Download from: https://pytorch.org/get-started/locally/")
            message(STATUS "Set TORCH_DIR environment variable or CMAKE_PREFIX_PATH to LibTorch path")
            set(CYXWIZ_HAS_PYTORCH OFF CACHE BOOL "LibTorch available" FORCE)
        endif()
    endif()
else()
    set(CYXWIZ_HAS_PYTORCH OFF CACHE BOOL "LibTorch available" FORCE)
endif()

# ImGui is handled separately (not all features in vcpkg)
find_package(imgui CONFIG REQUIRED)
find_package(glfw3 CONFIG REQUIRED)
find_package(glad CONFIG REQUIRED)

# Output directories
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

# Include directories
include_directories(${CMAKE_SOURCE_DIR})

# Add subdirectories
add_subdirectory(cyxwiz-protocol)
add_subdirectory(cyxwiz-backend)

# CUDA test programs
if(CYXWIZ_ENABLE_CUDA)
    # Full backend test
    add_executable(test_cuda_backend tests/smoke/test_cuda_backend.cpp)
    target_link_libraries(test_cuda_backend PRIVATE cyxwiz-backend)
    target_include_directories(test_cuda_backend PRIVATE cyxwiz-backend/include)

    # Simple direct CUDA test
    find_package(CUDAToolkit QUIET)
    if(CUDAToolkit_FOUND)
        add_executable(test_cuda_simple tests/smoke/test_cuda_simple.cpp)
        target_link_libraries(test_cuda_simple PRIVATE CUDA::cudart)
    else()
        message(STATUS "CUDA Toolkit not found - skipping test_cuda_simple")
    endif()
endif()

# MNIST ONNX test program
# Cross-platform: Windows, Linux, macOS
if(CYXWIZ_HAS_ONNX)
    add_executable(test_mnist_onnx tests/smoke/test_mnist_onnx.cpp)
    target_link_libraries(test_mnist_onnx PRIVATE onnxruntime::onnxruntime)
    target_compile_definitions(test_mnist_onnx PRIVATE CYXWIZ_HAS_ONNX)

    if(WIN32)
        target_compile_definitions(test_mnist_onnx PRIVATE
            NOMINMAX
            WIN32_LEAN_AND_MEAN
        )
    endif()

    # Copy ONNX Runtime provider DLLs for CUDA support (Windows)
    if(WIN32)
        # Copy CUDA provider if available
        set(ONNX_CUDA_DLL "${CMAKE_BINARY_DIR}/vcpkg_installed/x64-windows/bin/onnxruntime_providers_cuda.dll")
        if(EXISTS "${ONNX_CUDA_DLL}")
            add_custom_command(TARGET test_mnist_onnx POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${ONNX_CUDA_DLL}"
                    "$<TARGET_FILE_DIR:test_mnist_onnx>"
                COMMENT "Copying ONNX Runtime CUDA provider DLL"
            )
        endif()

        # Copy TensorRT provider if available
        set(ONNX_TRT_DLL "${CMAKE_BINARY_DIR}/vcpkg_installed/x64-windows/bin/onnxruntime_providers_tensorrt.dll")
        if(EXISTS "${ONNX_TRT_DLL}")
            add_custom_command(TARGET test_mnist_onnx POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${ONNX_TRT_DLL}"
                    "$<TARGET_FILE_DIR:test_mnist_onnx>"
                COMMENT "Copying ONNX Runtime TensorRT provider DLL"
            )
        endif()
    endif()

    message(STATUS "MNIST ONNX test enabled")
endif()

# Applications
if(CYXWIZ_BUILD_ENGINE)
    add_subdirectory(redist/bootstrapper)
    # Before the Engine's folder: its test of the module depends on the module's target.
    if(CYXWIZ_BUILD_TEXT_RUNTIME)
        set(CYXWIZ_TEXT_RUNTIME_BUILD_TESTS ${CYXWIZ_BUILD_TESTS})
        add_subdirectory(cyxwiz-text-runtime)
    endif()
    add_subdirectory(cyxwiz-engine)
    target_link_libraries(cyxwiz-engine-objects PUBLIC
        cyxwiz-backend-pack-maintenance
        cyxwiz-backend-pack-service
        cyxwiz-runtime-bootstrap
    )
    include(CyxWizReleasePackaging)
    cyxwiz_add_release_packaging_targets()
endif()

if(CYXWIZ_BUILD_SERVER_NODE)
    add_subdirectory(cyxwiz-server-node)
endif()

# Example plugins (shared libraries)
if(CYXWIZ_BUILD_ENGINE)
    add_subdirectory(plugins/examples/mlflow_logger)
    add_subdirectory(plugins/examples/image_nodes)
    add_subdirectory(plugins/examples/activation_nodes)
    add_subdirectory(plugins/examples/data_formats)
    # A plugin that is only an environment for reinforcement learning, in the SDK as the one before it
    add_subdirectory(plugins/examples/motor_environment)
    # A plugin with a panel, also built from the installed SDK by scripts/sdk/check_plugin_sdk.sh
    add_subdirectory(plugins/examples/panel_example)
    # A plugin that brings a program and starts it, built from the SDK the same way
    add_subdirectory(plugins/examples/program_example)
    # The SDK's template plugin, built here so it always compiles.
    add_subdirectory(plugins/template)
    if(CYXWIZ_BUILD_MUJOCO_PLUGIN)
        add_subdirectory(plugins/simulation/mujoco)
    endif()
    if(CYXWIZ_BUILD_ASSISTANT_PLUGIN)
        add_subdirectory(plugins/assistant/cyxwiz_assistant)
    endif()
endif()

# Testing
if(CYXWIZ_BUILD_TESTS)
    enable_testing()
    find_package(Catch2 CONFIG REQUIRED)
    if(TARGET test_backend_pack_manager_model)
        add_test(
            NAME backend_pack_manager_model_contract
            COMMAND test_backend_pack_manager_model
        )
    endif()
    if(TARGET test_installer_verification_summary)
        add_test(
            NAME installer_verification_summary_contract
            COMMAND test_installer_verification_summary
        )
    endif()
    add_subdirectory(tests)
endif()

# Print configuration summary
message(STATUS "")
message(STATUS "========== CyxWiz Configuration ==========")
message(STATUS "Platform: ${CYXWIZ_PLATFORM}")
message(STATUS "Build Type: ${CMAKE_BUILD_TYPE}")
message(STATUS "C++ Standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "")
message(STATUS "Components:")
message(STATUS "  Engine (Desktop Client): ${CYXWIZ_BUILD_ENGINE}")
message(STATUS "  Server Node: ${CYXWIZ_BUILD_SERVER_NODE}")
message(STATUS "  MuJoCo Plugin: ${CYXWIZ_BUILD_MUJOCO_PLUGIN}")
message(STATUS "  Assistant Plugin: ${CYXWIZ_BUILD_ASSISTANT_PLUGIN}")
message(STATUS "  Tests: ${CYXWIZ_BUILD_TESTS}")
message(STATUS "")
message(STATUS "Compute Backends:")
message(STATUS "  CUDA: ${CYXWIZ_ENABLE_CUDA}")
message(STATUS "  OpenCL: ${CYXWIZ_ENABLE_OPENCL}")
message(STATUS "  ONNX Runtime: ${CYXWIZ_HAS_ONNX}")
message(STATUS "  ONNX Export: ${CYXWIZ_HAS_ONNX_EXPORT}")
message(STATUS "  GGUF/llama.cpp: ${CYXWIZ_HAS_GGUF}")
message(STATUS "  PyTorch/LibTorch: ${CYXWIZ_HAS_PYTORCH}")
message(STATUS "")
cyxwiz_print_provider_table()
message(STATUS "==========================================")
message(STATUS "")

# The smoke test executables of this folder use a scratch user folder and the
# test device switch too.
cyxwiz_scratch_user_folders_for_tests()
cyxwiz_test_device_switch_for_tests()

# Last: the test device switch's ctest rules, read after every folder with tests.
if(CYXWIZ_BUILD_TESTS)
    add_subdirectory(cmake/test_device_switch)
endif()
