cmake_minimum_required(VERSION 3.20)

project(cyxwiz-backend VERSION 0.1.0)

# Add cmake module path for custom Find modules
list(APPEND CMAKE_MODULE_PATH "${CMAKE_SOURCE_DIR}/cmake")

# ArrayFire is required: every computation runs on it (its CUDA, OpenCL or CPU
# backend; TOFIX140). INSTALL.md has the version and its download.
find_package(ArrayFire QUIET)
if(NOT ArrayFire_FOUND)
    message(FATAL_ERROR
        "ArrayFire is required: the backend computes on ArrayFire only (its CPU "
        "backend is the CPU option). Install ArrayFire and set ArrayFire_DIR to "
        "its CMake package directory.")
endif()
message(STATUS "ArrayFire found: ${ArrayFire_DIR}")
if(WIN32)
    include(CyxWizArrayFireWindows)
    get_filename_component(CYXWIZ_ARRAYFIRE_ROOT "${ArrayFire_DIR}/.." ABSOLUTE)
    cyxwiz_refuse_arrayfire_dll_conflict("${CYXWIZ_ARRAYFIRE_ROOT}")
endif()
# Find other packages
find_package(fmt CONFIG REQUIRED)
find_package(spdlog CONFIG REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)
# Linear and convex quadratic programs (TOFIX129 D10), the solver scipy uses.
find_package(highs CONFIG REQUIRED)

set(CYXWIZ_HAS_SENTENCEPIECE FALSE)
set(CYXWIZ_SENTENCEPIECE_TARGET "")
if(CYXWIZ_ENABLE_SENTENCEPIECE)
    find_package(sentencepiece CONFIG QUIET)
    if(TARGET sentencepiece::sentencepiece)
        set(CYXWIZ_SENTENCEPIECE_TARGET sentencepiece::sentencepiece)
    elseif(TARGET sentencepiece)
        set(CYXWIZ_SENTENCEPIECE_TARGET sentencepiece)
    elseif(TARGET sentencepiece-static)
        set(CYXWIZ_SENTENCEPIECE_TARGET sentencepiece-static)
    else()
        find_path(CYXWIZ_SENTENCEPIECE_INCLUDE_DIR
            NAMES sentencepiece_processor.h)
        if(CYXWIZ_SENTENCEPIECE_INCLUDE_DIR)
            cmake_path(GET CYXWIZ_SENTENCEPIECE_INCLUDE_DIR PARENT_PATH CYXWIZ_SENTENCEPIECE_ROOT_DIR)
            find_library(CYXWIZ_SENTENCEPIECE_LIBRARY_RELEASE
                NAMES sentencepiece
                PATHS "${CYXWIZ_SENTENCEPIECE_ROOT_DIR}/lib"
                NO_DEFAULT_PATH)
            find_library(CYXWIZ_SENTENCEPIECE_LIBRARY_DEBUG
                NAMES sentencepiece
                PATHS "${CYXWIZ_SENTENCEPIECE_ROOT_DIR}/debug/lib"
                NO_DEFAULT_PATH)
        endif()
        if(NOT CYXWIZ_SENTENCEPIECE_LIBRARY_RELEASE)
            find_library(CYXWIZ_SENTENCEPIECE_LIBRARY_RELEASE
                NAMES sentencepiece
                PATH_SUFFIXES lib)
        endif()
        if(NOT CYXWIZ_SENTENCEPIECE_LIBRARY_DEBUG)
            find_library(CYXWIZ_SENTENCEPIECE_LIBRARY_DEBUG
                NAMES sentencepiece
                PATH_SUFFIXES debug/lib)
        endif()
        if(NOT CYXWIZ_SENTENCEPIECE_INCLUDE_DIR OR
           NOT CYXWIZ_SENTENCEPIECE_LIBRARY_RELEASE)
            message(FATAL_ERROR
                "CYXWIZ_ENABLE_SENTENCEPIECE=ON but the official SentencePiece "
                "headers/library were not found. Install the manifest feature "
                "with: vcpkg install --x-feature=sentencepiece")
        endif()
        add_library(cyxwiz-sentencepiece UNKNOWN IMPORTED)
        set_target_properties(cyxwiz-sentencepiece PROPERTIES
            IMPORTED_LOCATION "${CYXWIZ_SENTENCEPIECE_LIBRARY_RELEASE}"
            IMPORTED_LOCATION_RELEASE "${CYXWIZ_SENTENCEPIECE_LIBRARY_RELEASE}"
            INTERFACE_INCLUDE_DIRECTORIES "${CYXWIZ_SENTENCEPIECE_INCLUDE_DIR}")
        if(CYXWIZ_SENTENCEPIECE_LIBRARY_DEBUG)
            set_target_properties(cyxwiz-sentencepiece PROPERTIES
                IMPORTED_LOCATION_DEBUG "${CYXWIZ_SENTENCEPIECE_LIBRARY_DEBUG}")
        endif()
        set(CYXWIZ_SENTENCEPIECE_TARGET cyxwiz-sentencepiece)
    endif()
    set(CYXWIZ_HAS_SENTENCEPIECE TRUE)
    message(STATUS "SentencePiece tokenizer provider target: ${CYXWIZ_SENTENCEPIECE_TARGET}")
endif()

# pybind11 is optional - controlled by parent CYXWIZ_HAS_PYTHON
if(CYXWIZ_HAS_PYTHON)
    find_package(pybind11 CONFIG QUIET)
endif()

# Find libsndfile (for audio I/O)
find_package(SndFile CONFIG QUIET)
if(SndFile_FOUND)
    message(STATUS "libsndfile found - audio processing enabled")
    set(CYXWIZ_HAS_SNDFILE TRUE)
else()
    message(WARNING "libsndfile not found - audio processing disabled")
    set(CYXWIZ_HAS_SNDFILE FALSE)
endif()

# Find DuckDB (optional - for SQL-based data loading)
find_package(DuckDB CONFIG QUIET)
if(DuckDB_FOUND)
    message(STATUS "DuckDB found - SQL data loading enabled")
    set(CYXWIZ_HAS_DUCKDB TRUE)
else()
    message(WARNING "DuckDB not found - SQL data loading disabled")
    set(CYXWIZ_HAS_DUCKDB FALSE)
endif()

# Source files
set(BACKEND_SOURCES
    src/core/engine.cpp
    src/core/tensor.cpp
    src/core/sequence_lengths.cpp
    src/core/tensor_factory.cpp
    src/core/tensor_utils.cpp
    src/core/tensor_shape.cpp
    src/core/tensor_reductions.cpp
    src/core/tensor_elementwise.cpp
    src/core/tensor_arithmetic.cpp
    src/core/tensor_comparison.cpp
    src/core/tensor_logical.cpp
    src/core/tensor_linalg.cpp
    src/core/tensor_broadcast.cpp
    src/core/tensor_indexing.cpp
    src/core/tensor_concat.cpp
    src/core/device.cpp
    src/core/debug_hooks.cpp
    src/core/device_identity.cpp
    src/core/device_identity.h
    src/core/loaded_library.cpp
    src/core/loaded_library.h
    src/core/device_memory.cpp
    src/core/dynamic_library.h
    src/core/device_probe.h
    src/core/memory_manager.cpp
    src/core/cyxwiz_c.cpp
    src/algorithms/optimizer.cpp
    src/algorithms/arrayfire_backend_utils.cpp
    src/algorithms/arrayfire_host_materialization.cpp
    src/algorithms/device_fft.cpp
    src/algorithms/providers/neural_provider_registry.cpp
    src/algorithms/providers/neural_device_interop.cpp
    src/algorithms/providers/neural_provider_dispatch.cpp
    src/algorithms/providers/compute_path_qualification.cpp
    src/algorithms/optimizers/optimizer_utils.cpp
    src/algorithms/optimizers/sgd.cpp
    src/algorithms/optimizers/adam_family.cpp
    src/algorithms/optimizers/gradient_clipping.cpp
    src/algorithms/optimizers/adaptive_optimizers.cpp
    src/algorithms/optimizers/lamb.cpp
    src/algorithms/optimizers/dense.cpp
    src/algorithms/optimizers/lr_warmup.cpp
    src/algorithms/loss.cpp
    src/algorithms/losses/loss_utils.cpp
    src/algorithms/losses/regression_losses.cpp
    src/algorithms/losses/audio_losses.cpp
    src/algorithms/losses/probability_losses.cpp
    src/algorithms/losses/classification_losses.cpp
    src/algorithms/losses/metric_learning_losses.cpp
    src/algorithms/losses/matching_pairs_loss.cpp
    src/algorithms/activation.cpp
    src/algorithms/layer.cpp
    src/algorithms/layers/layer_arrayfire_utils.cpp
    src/algorithms/layers/layer_recurrent_utils.cpp
    src/algorithms/layers/flatten.cpp
    src/algorithms/layers/dropout.cpp
    src/algorithms/layers/pooling.cpp
    src/algorithms/layers/pooling1d.cpp
    src/algorithms/layers/attentive_pool.cpp
    src/algorithms/layers/batch_norm.cpp
    src/algorithms/layers/embedding.cpp
    src/algorithms/layers/normalization.cpp
    src/algorithms/layers/layer_norm_arrayfire.cpp
    src/algorithms/layers/group_norm_arrayfire.cpp
    src/algorithms/layers/rms_norm.cpp
    src/algorithms/layers/conv1d.cpp
    src/algorithms/layers/conv2d.cpp
    src/algorithms/layers/depthwise_conv2d.cpp
    src/algorithms/layers/conv_transpose2d.cpp
    src/algorithms/layers/upsampling.cpp
    src/algorithms/layers/pixel_shuffle.cpp
    src/algorithms/layers/dense.cpp
    src/algorithms/layers/linear.cpp
    src/algorithms/layers/cosine_dense.cpp
    src/algorithms/layers/paired_embeddings.cpp
    src/algorithms/layers/multi_head_attention.cpp
    src/algorithms/layers/multi_head_attention_arrayfire.cpp
    src/algorithms/layers/transformer_layers.cpp
    src/algorithms/layers/gru.cpp
    src/algorithms/layers/gru_backward.cpp
    src/algorithms/layers/lstm.cpp
    src/algorithms/layers/rnn.cpp
    src/algorithms/layers/lstm_state_parameters.cpp
    src/algorithms/layers/lstm_initialization.cpp
    src/algorithms/layers/lstm_backward.cpp
    src/algorithms/layers/layer_utils.cpp
    src/algorithms/activations/relu.cpp
    src/algorithms/activations/sigmoid.cpp
    src/algorithms/activations/tanh.cpp
    src/algorithms/sequential.cpp
    src/algorithms/gradient_check.cpp
    src/algorithms/sequential/activation_modules.cpp
    src/algorithms/sequential/feedforward_modules.cpp
    src/algorithms/sequential/fused_mlp.cpp
    src/algorithms/sequential/spatial_modules.cpp
    src/algorithms/sequential/recurrent_modules.cpp
    src/algorithms/sequential/regularization_shape_modules.cpp
    src/algorithms/sequential/tensor_modules.cpp
    src/algorithms/sequential/attention_modules.cpp
    src/algorithms/sequential/length_alignment_modules.cpp
    src/algorithms/sequential/volume_modules.cpp
    src/algorithms/sequential/audio_modules.cpp
    src/algorithms/image/image_augmentation.cpp
    src/algorithms/image/image_quality.cpp
    src/algorithms/sequential/transformer_modules.cpp
    src/algorithms/sequential/normalization_modules.cpp
    src/algorithms/sequential/spatial_normalization_modules.cpp
    src/algorithms/sequential/model_io.cpp
    src/algorithms/scheduler.cpp
    src/algorithms/analysis_device.cpp
    src/algorithms/clustering_kmeans.cpp
    src/algorithms/clustering_dbscan.cpp
    src/algorithms/clustering_hierarchical.cpp
    src/algorithms/clustering_gmm.cpp
    src/algorithms/classic_ml_naive_bayes.cpp
    src/algorithms/classic_ml_knn.cpp
    src/algorithms/classic_ml_logistic.cpp
    src/algorithms/classic_ml_svm.cpp
    src/algorithms/classic_ml_svm_probability.cpp
    src/algorithms/word_embeddings.cpp
    src/algorithms/word2vec.cpp
    src/algorithms/glove.cpp
    src/algorithms/fasttext.cpp
    src/algorithms/fasttext_bin.cpp
    src/algorithms/clustering_evaluation.cpp
    src/algorithms/data_transform.cpp
    src/algorithms/statistical_tests.cpp
    src/algorithms/model_evaluation.cpp
    src/algorithms/evaluation/cross_validation.cpp
    src/algorithms/evaluation/classification_metrics.cpp
    src/algorithms/evaluation/roc_pr_curves.cpp
    src/algorithms/dimensionality_reduction.cpp
    src/algorithms/feature_importance.cpp
    src/algorithms/model_interpretability.cpp
    src/algorithms/linear_algebra.cpp
    src/algorithms/linear_algebra_tensor.cpp
    src/algorithms/linear_algebra_utilities.cpp
    src/algorithms/signal_processing.cpp
    src/algorithms/signal_processing_generation.cpp
    src/algorithms/signal_processing_windows.cpp
    src/algorithms/signal_processing_analysis.cpp
    src/algorithms/signal_processing_utilities.cpp
    src/algorithms/signal_processing_wavelet.cpp
    src/algorithms/signal_processing_convolution.cpp
    src/algorithms/signal_processing_filters.cpp
    src/algorithms/signal_processing_fft.cpp
    src/algorithms/signal_processing_spectrum.cpp
    src/algorithms/calculus.cpp
    src/algorithms/calibration.cpp
    src/algorithms/learning_rate_range.cpp
    src/algorithms/model_cost.cpp
    src/algorithms/expression.cpp
    src/algorithms/optimization_paths.cpp
    src/algorithms/optimization_programs.cpp
    src/algorithms/time_series.cpp
    src/algorithms/time_series/statistics.cpp
    src/algorithms/time_series/decomposition.cpp
    src/algorithms/time_series/diagnostics.cpp
    src/algorithms/time_series/stationarity.cpp
    src/algorithms/time_series/seasonality.cpp
    src/algorithms/time_series/forecasting.cpp
    src/algorithms/time_series/arima.cpp
    src/algorithms/time_series/series_device.cpp
    src/algorithms/time_series/windowing.cpp
    src/algorithms/text_processing.cpp
    src/algorithms/text_processing_tfidf.cpp
    src/algorithms/text_processing_embeddings.cpp
    src/algorithms/text_processing_frequency.cpp
    src/algorithms/text_processing_utilities.cpp
    src/algorithms/text_processing_words.cpp
    src/algorithms/text_processing_vader.cpp
    src/algorithms/text_unicode.cpp
    src/algorithms/tokenizer.cpp
    src/algorithms/tokenizer/vocabulary_persistence.cpp
    src/algorithms/tokenizer/byte_bpe.cpp
    src/algorithms/audio_processing.cpp
    src/algorithms/audio_activity.cpp
    src/algorithms/audio_level.cpp
    src/algorithms/audio_dsp.cpp
    src/algorithms/audio_kaldi.cpp
    src/algorithms/audio_measures.cpp
    src/algorithms/audio_resample.cpp
    src/algorithms/audio_room.cpp
    src/algorithms/audio_stft_gradient.cpp
    src/algorithms/audio_synthesis.cpp
    src/algorithms/audio_pitch.cpp
    src/algorithms/utilities.cpp
    src/algorithms/rl_interface.cpp
    src/algorithms/rl/ppo.cpp
    src/algorithms/rl/sac.cpp
    src/algorithms/rl/td3.cpp
    src/algorithms/rl/dqn.cpp
    src/algorithms/dataloader.cpp
    src/algorithms/data/synthetic_dataset.cpp
    src/algorithms/data/mnist_dataset.cpp
    src/algorithms/data/training_data_loader.cpp
    src/algorithms/data/training_data_factories.cpp
    src/core/data_loader.cpp
    src/core/data_loader_file_loading.cpp
    src/core/data_loader_queries.cpp
    src/core/data_loader_schema.cpp
    src/core/data_loader_conversion.cpp
    src/core/data_loader_batch_iterator.cpp
    # Distributed training
    src/algorithms/distributed/process_group.cpp
    src/algorithms/distributed/cpu_backend.cpp
    src/algorithms/distributed/ddp.cpp
    src/algorithms/distributed/distributed_sampler.cpp
    src/algorithms/distributed/distributed_trainer.cpp
    src/algorithms/distributed/distributed_trainer_checkpoint.cpp
)

# Header files
set(BACKEND_HEADERS
    include/cyxwiz/engine.h
    include/cyxwiz/tensor.h
    include/cyxwiz/device.h
    include/cyxwiz/device_memory.h
    include/cyxwiz/memory_manager.h
    include/cyxwiz/optimizer.h
    include/cyxwiz/optimizers/adaptive.h
    include/cyxwiz/optimizers/adam.h
    include/cyxwiz/optimizers/lamb.h
    include/cyxwiz/optimizers/dense.h
    include/cyxwiz/optimizers/optimizer_limits.h
    include/cyxwiz/optimizers/lr_warmup.h
    include/cyxwiz/optimizers/optimizer_base.h
    include/cyxwiz/optimizers/sgd.h
    include/cyxwiz/loss.h
    include/cyxwiz/losses/classification.h
    include/cyxwiz/losses/loss_base.h
    include/cyxwiz/losses/matching_pairs.h
    include/cyxwiz/losses/metric_learning.h
    include/cyxwiz/losses/probability.h
    include/cyxwiz/losses/regression.h
    include/cyxwiz/losses/audio.h
    include/cyxwiz/activation.h
    include/cyxwiz/layer.h
    include/cyxwiz/model.h
    include/cyxwiz/cyxwiz.h
    include/cyxwiz/version.h
    include/cyxwiz/cyxwiz_c.h
    include/cyxwiz/layers/attention.h
    include/cyxwiz/layers/convolution.h
    include/cyxwiz/layers/layer_base.h
    include/cyxwiz/layers/dense.h
    include/cyxwiz/layers/dropout.h
    include/cyxwiz/layers/embedding.h
    include/cyxwiz/layers/flatten.h
    include/cyxwiz/layers/normalization.h
    include/cyxwiz/layers/pooling.h
    include/cyxwiz/layers/recurrent.h
    include/cyxwiz/layers/transformer.h
    include/cyxwiz/layers/upsampling.h
    include/cyxwiz/layers/linear.h
    include/cyxwiz/layers/paired_embeddings.h
    include/cyxwiz/layers/linear_sparse_csr.h
    include/cyxwiz/activations/relu.h
    include/cyxwiz/activations/sigmoid.h
    include/cyxwiz/activations/tanh.h
    include/cyxwiz/sequential.h
    include/cyxwiz/scheduler.h
    include/cyxwiz/clustering.h
    include/cyxwiz/data_transform.h
    include/cyxwiz/statistical_tests.h
    include/cyxwiz/model_evaluation.h
    include/cyxwiz/dimensionality_reduction.h
    include/cyxwiz/feature_importance.h
    include/cyxwiz/model_interpretability.h
    include/cyxwiz/linear_algebra.h
    include/cyxwiz/signal_processing.h
    include/cyxwiz/audio_dsp.h
    include/cyxwiz/audio_layers.h
    include/cyxwiz/calculus.h
    include/cyxwiz/calibration.h
    include/cyxwiz/learning_rate_range.h
    include/cyxwiz/model_cost.h
    include/cyxwiz/expression.h
    include/cyxwiz/optimization.h
    include/cyxwiz/time_series.h
    include/cyxwiz/text_processing.h
    include/cyxwiz/utilities.h
    include/cyxwiz/rl_interface.h
    include/cyxwiz/data_loader.h
    include/cyxwiz/dataloader.h
    # Distributed training
    include/cyxwiz/distributed/process_group.h
    include/cyxwiz/distributed/cpu_backend.h
    include/cyxwiz/distributed/nccl_backend.h
    include/cyxwiz/distributed/ddp.h
    include/cyxwiz/distributed/distributed_sampler.h
    include/cyxwiz/distributed/distributed_trainer.h
)

# Create shared library (DLL/SO)
add_library(cyxwiz-backend SHARED
    ${BACKEND_SOURCES}
    ${BACKEND_HEADERS}
)

# Generate export header for DLL symbols
include(GenerateExportHeader)
generate_export_header(cyxwiz-backend
    BASE_NAME CYXWIZ
    EXPORT_FILE_NAME ${CMAKE_CURRENT_BINARY_DIR}/include/cyxwiz/cyxwiz_export.h
)

# Include directories
target_include_directories(cyxwiz-backend PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_BINARY_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

# Link libraries
target_link_libraries(cyxwiz-backend PUBLIC
    # Keep spdlog before its fmt dependency. Apple's static linker retains the
    # first duplicate archive, so the inverse order can leave fmt symbols used
    # by spdlog unresolved even though both imported targets are present.
    spdlog::spdlog
    fmt::fmt
    nlohmann_json::nlohmann_json
    cyxwiz-protocol
)

if(CYXWIZ_HAS_SENTENCEPIECE)
    target_link_libraries(cyxwiz-backend PRIVATE ${CYXWIZ_SENTENCEPIECE_TARGET})
    target_compile_definitions(cyxwiz-backend PUBLIC CYXWIZ_HAS_SENTENCEPIECE=1)
else()
    target_compile_definitions(cyxwiz-backend PUBLIC CYXWIZ_HAS_SENTENCEPIECE=0)
endif()

# Utilities exposes SHA/MD5 file and text hashing. Keep its advertised result
# truthful: enable the existing OpenSSL implementation when Crypto is
# available; callers that require SHA fail closed when it is unavailable.
find_package(OpenSSL QUIET)
if(OpenSSL_FOUND)
    target_link_libraries(cyxwiz-backend PRIVATE OpenSSL::Crypto)
    target_compile_definitions(cyxwiz-backend PRIVATE CYXWIZ_HAS_OPENSSL)
endif()

# Platform-specific libraries for distributed training
if(WIN32)
    target_link_libraries(cyxwiz-backend PRIVATE ws2_32)
endif()

target_link_libraries(cyxwiz-backend PUBLIC ArrayFire::af)
target_link_libraries(cyxwiz-backend PRIVATE highs::highs)
# Marks code that links ArrayFire; only sources shared with the ArrayFire-free
# installer (route qualification) still test it.
target_compile_definitions(cyxwiz-backend PUBLIC CYXWIZ_HAS_ARRAYFIRE)

# A neural provider module: a shared library of its own that the backend
# loads at run time when it is installed (its GPU pack, or beside the backend
# in a build), so cyxwiz-backend itself never imports the provider's toolkit
# (the NVIDIA module since TOFIX178 1.0(c), the OpenCL one since TOFIX116 S3).
# It links only the backend's headers and import library: the backend's link
# interface carries static libraries (cyxwiz-protocol, gRPC) that must exist
# once per process - a second copy in a module registers the same .proto files
# again in libprotobuf.dll, and protobuf aborts when the module loads in the
# Engine. The loader is provider_modules::Load (neural_provider_registry.cpp);
# package_release.py puts each module in its GPU pack.
function(cyxwiz_add_neural_provider_module target)
    cmake_parse_arguments(PARSE_ARGV 1 arg "" "" "SOURCES;LIBRARIES")
    if(CMAKE_VERSION VERSION_LESS 3.27)
        message(FATAL_ERROR "The neural provider modules need CMake 3.27 or newer ($<COMPILE_ONLY>)")
    endif()
    add_library(${target} SHARED ${arg_SOURCES})
    target_include_directories(${target} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src/algorithms/providers)
    target_link_libraries(${target} PRIVATE
        $<COMPILE_ONLY:cyxwiz-backend> $<TARGET_LINKER_FILE:cyxwiz-backend>
        spdlog::spdlog ${arg_LIBRARIES})
    add_dependencies(${target} cyxwiz-backend)
    set_target_properties(${target} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
endfunction()

# Optional OpenCL neural-network provider (tofix68, device-keyed dispatch
# tenant #2): hand-written tiled OpenCL GEMMs + fused cell kernels behind
# the same INeuralNetworkProvider boundary as the NVIDIA provider. OFF by
# default; independent of CUDA (an OpenCL ICD is the only requirement). A
# module of its own, cyxwiz-opencl-provider (TOFIX116 S3), shipped in the
# OpenCL GPU pack: cyxwiz-backend imports no OpenCL library.
# CYXWIZ_HAS_OPENCL_DNN_PROVIDER says the build made the module (tests and
# the absence reasons use it).
# Every neural provider is asked for by default, on every platform: a
# provider whose toolkit is present is built, one whose toolkit is missing
# warns and is left out (the configure prints the provider table). So every
# build, CI's included, compiles whatever it can and a platform-only build
# error shows at once. Before, the modules were OFF unless the gpu-dev
# presets (Windows and Linux only) turned them on, which hid a wrong header
# and a wrong module file name on macOS for as long as the module existed.
option(CYXWIZ_ENABLE_OPENCL_DNN_PROVIDER
       "Build the optional OpenCL neural-network provider module (OpenCL SDK or, on macOS, the system framework)" ON)
if(CYXWIZ_ENABLE_OPENCL_DNN_PROVIDER)
    find_package(OpenCL QUIET)
    if(OpenCL_FOUND)
        message(STATUS "OpenCL DNN provider module enabled (OpenCL ${OpenCL_VERSION_STRING})")
        cyxwiz_add_neural_provider_module(cyxwiz-opencl-provider
            SOURCES src/algorithms/providers/opencl_cell_provider.cpp
            LIBRARIES OpenCL::OpenCL ArrayFire::af)
        target_compile_definitions(cyxwiz-backend PUBLIC
            CYXWIZ_HAS_OPENCL_DNN_PROVIDER)
        set(CYXWIZ_HAS_OPENCL_DNN_PROVIDER TRUE)
        cyxwiz_record_provider("OpenCL (cyxwiz.opencl-cell)" BUILT
            "OpenCL ${OpenCL_VERSION_STRING}, module cyxwiz-opencl-provider")
        # Optional CLBlast GEMMs (vcpkg manifest feature `opencl-clblast`).
        # OFF by default; the provider's built-in tiled kernels remain the
        # fallback at runtime even when CLBlast is linked.
        option(CYXWIZ_ENABLE_OPENCL_CLBLAST
               "Use CLBlast GEMMs in the OpenCL neural provider" OFF)
        if(CYXWIZ_ENABLE_OPENCL_CLBLAST)
            find_package(CLBlast CONFIG QUIET)
            if(CLBlast_FOUND)
                message(STATUS "OpenCL DNN provider: CLBlast GEMMs enabled")
                target_link_libraries(cyxwiz-opencl-provider PRIVATE clblast)
                target_compile_definitions(cyxwiz-opencl-provider PRIVATE
                    CYXWIZ_HAS_OPENCL_CLBLAST)
            else()
                message(WARNING
                    "CYXWIZ_ENABLE_OPENCL_CLBLAST=ON but CLBlast was not "
                    "found (install the vcpkg feature opencl-clblast) - "
                    "using built-in GEMM kernels")
            endif()
        endif()
    else()
        message(WARNING
            "CYXWIZ_ENABLE_OPENCL_DNN_PROVIDER=ON but no OpenCL SDK was "
            "found - provider disabled")
        set(CYXWIZ_HAS_OPENCL_DNN_PROVIDER FALSE)
        cyxwiz_record_provider("OpenCL (cyxwiz.opencl-cell)" NOT_BUILT
            "no OpenCL SDK was found")
    endif()
else()
    cyxwiz_record_provider("OpenCL (cyxwiz.opencl-cell)" NOT_BUILT
        "CYXWIZ_ENABLE_OPENCL_DNN_PROVIDER was turned OFF (it is ON by default)")
endif()

# Optional oneAPI (SYCL) neural provider (tofix112 phase 5b, tenant #3):
# fused attention on ArrayFire's oneAPI backend. The kernels are a
# separate library built with the Intel DPC++ compiler (icx) and loaded
# at runtime by oneapi_sycl_provider.cpp, so cyxwiz-backend itself keeps
# building with the host compiler. OFF by default. The toolkit must be
# the SYCL generation ArrayFire's afoneapi links (sycl8 = oneAPI 2025.x).
option(CYXWIZ_ENABLE_ONEAPI_DNN_PROVIDER
       "Enable the optional oneAPI (SYCL) neural-network provider (needs the Intel DPC++ compiler)" ON)
if(CYXWIZ_ENABLE_ONEAPI_DNN_PROVIDER)
    # The compiler root: this variable when it is set; when it is empty, the
    # environment's CMPLR_ROOT, then ONEAPI_ROOT/compiler/latest, read at every
    # configure (cyxwiz_resolve_oneapi_compiler_root). A root cached empty by
    # an earlier configure therefore follows the environment once it is set.
    set(CYXWIZ_ONEAPI_COMPILER_ROOT "" CACHE PATH
        "Intel oneAPI DPC++ compiler root (holds bin/icx and the env script), e.g. D:/Intel/oneAPI/2025.1. Empty: CMPLR_ROOT, then ONEAPI_ROOT/compiler/latest, from the environment")
    cyxwiz_resolve_oneapi_compiler_root(_cyxwiz_oneapi_root "${CYXWIZ_ONEAPI_COMPILER_ROOT}")
    if(WIN32)
        set(_cyxwiz_icx "${_cyxwiz_oneapi_root}/bin/icx.exe")
        set(_cyxwiz_oneapi_env "${_cyxwiz_oneapi_root}/oneapi-vars.bat")
        if(NOT EXISTS "${_cyxwiz_oneapi_env}")
            set(_cyxwiz_oneapi_env "${_cyxwiz_oneapi_root}/env/vars.bat")
        endif()
        set(_cyxwiz_oneapi_kernels_name "cyxwiz-oneapi-kernels.dll")
    else()
        set(_cyxwiz_icx "${_cyxwiz_oneapi_root}/bin/icpx")
        set(_cyxwiz_oneapi_env "${_cyxwiz_oneapi_root}/env/vars.sh")
        set(_cyxwiz_oneapi_kernels_name "libcyxwiz-oneapi-kernels.so")
    endif()
    if(NOT _cyxwiz_oneapi_root STREQUAL "" AND EXISTS "${_cyxwiz_icx}" AND EXISTS "${_cyxwiz_oneapi_env}")
        message(STATUS "oneAPI DNN provider enabled (DPC++ at ${_cyxwiz_oneapi_root})")
        set(_cyxwiz_oneapi_src "${CMAKE_CURRENT_SOURCE_DIR}/oneapi/cyxwiz_oneapi_kernels.cpp")
        set(_cyxwiz_oneapi_hdr "${CMAKE_CURRENT_SOURCE_DIR}/oneapi/cyxwiz_oneapi_kernels.h")
        set(_cyxwiz_oneapi_out_dir "${CMAKE_CURRENT_BINARY_DIR}/oneapi")
        set(_cyxwiz_oneapi_out "${_cyxwiz_oneapi_out_dir}/${_cyxwiz_oneapi_kernels_name}")
        file(MAKE_DIRECTORY "${_cyxwiz_oneapi_out_dir}")
        if(WIN32)
            # icx on Windows needs the MSVC environment of the host compiler.
            string(REGEX REPLACE "/Tools/MSVC/.*$" "" _cyxwiz_vc_dir "${CMAKE_CXX_COMPILER}")
            set(_cyxwiz_vcvars "${_cyxwiz_vc_dir}/Auxiliary/Build/vcvars64.bat")
            file(TO_NATIVE_PATH "${_cyxwiz_vcvars}" _n_vcvars)
            file(TO_NATIVE_PATH "${_cyxwiz_oneapi_env}" _n_env)
            file(TO_NATIVE_PATH "${_cyxwiz_oneapi_src}" _n_src)
            file(TO_NATIVE_PATH "${_cyxwiz_oneapi_out}" _n_out)
            set(_cyxwiz_oneapi_script "${_cyxwiz_oneapi_out_dir}/build_oneapi_kernels.bat")
            file(WRITE "${_cyxwiz_oneapi_script}"
                "@echo off\r\n"
                "call \"${_n_vcvars}\" >nul || exit /b 1\r\n"
                "call \"${_n_env}\" --force >nul 2>nul\r\n"
                "icx -fsycl /nologo /EHsc /O2 /DNDEBUG /LD \"${_n_src}\" /Fe:\"${_n_out}\" || exit /b 1\r\n")
            set(_cyxwiz_oneapi_command cmd /c "${_cyxwiz_oneapi_script}")
        else()
            set(_cyxwiz_oneapi_script "${_cyxwiz_oneapi_out_dir}/build_oneapi_kernels.sh")
            file(WRITE "${_cyxwiz_oneapi_script}"
                "set -e\n"
                ". \"${_cyxwiz_oneapi_env}\" >/dev/null 2>&1 || true\n"
                "icpx -fsycl -O2 -DNDEBUG -fPIC -shared \"${_cyxwiz_oneapi_src}\" -o \"${_cyxwiz_oneapi_out}\"\n")
            set(_cyxwiz_oneapi_command sh "${_cyxwiz_oneapi_script}")
        endif()
        add_custom_command(
            OUTPUT "${_cyxwiz_oneapi_out}"
            COMMAND ${_cyxwiz_oneapi_command}
            DEPENDS "${_cyxwiz_oneapi_src}" "${_cyxwiz_oneapi_hdr}"
            COMMENT "Building oneAPI SYCL kernels with the Intel DPC++ compiler"
            VERBATIM)
        add_custom_target(cyxwiz-oneapi-kernels ALL DEPENDS "${_cyxwiz_oneapi_out}")
        add_dependencies(cyxwiz-backend cyxwiz-oneapi-kernels)
        # The provider looks for the kernels on the library search path (the
        # oneAPI GPU pack), then next to the backend library.
        add_custom_command(TARGET cyxwiz-backend POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${_cyxwiz_oneapi_out}" "$<TARGET_FILE_DIR:cyxwiz-backend>"
            VERBATIM)
        install(FILES "${_cyxwiz_oneapi_out}" DESTINATION bin)
        target_sources(cyxwiz-backend PRIVATE
            src/algorithms/providers/oneapi_sycl_provider.cpp
        )
        target_compile_definitions(cyxwiz-backend PUBLIC
            CYXWIZ_HAS_ONEAPI_DNN_PROVIDER)
        set(CYXWIZ_HAS_ONEAPI_DNN_PROVIDER TRUE)
        cyxwiz_record_provider("oneAPI (cyxwiz.oneapi-sycl-attention)" BUILT
            "DPC++ at ${_cyxwiz_oneapi_root}, kernels in ${_cyxwiz_oneapi_kernels_name}")
    else()
        if(_cyxwiz_oneapi_root STREQUAL "")
            set(_cyxwiz_oneapi_why "no DPC++ compiler root is set")
        else()
            set(_cyxwiz_oneapi_why "no DPC++ compiler under '${_cyxwiz_oneapi_root}' (looked for ${_cyxwiz_icx} and its environment script)")
        endif()
        message(WARNING
            "CYXWIZ_ENABLE_ONEAPI_DNN_PROVIDER=ON but ${_cyxwiz_oneapi_why}: the oneAPI "
            "provider is not built. To build it, ${CYXWIZ_ONEAPI_ROOT_HINT}.")
        set(CYXWIZ_HAS_ONEAPI_DNN_PROVIDER FALSE)
        cyxwiz_record_provider("oneAPI (cyxwiz.oneapi-sycl-attention)" NOT_BUILT
            "${_cyxwiz_oneapi_why}; ${CYXWIZ_ONEAPI_ROOT_HINT}")
    endif()
else()
    cyxwiz_record_provider("oneAPI (cyxwiz.oneapi-sycl-attention)" NOT_BUILT
        "CYXWIZ_ENABLE_ONEAPI_DNN_PROVIDER was turned OFF (it is ON by default)")
endif()

if(CYXWIZ_ENABLE_CUDA)
    # Keep CUDA backend support runtime-selected via ArrayFire.
    # Do not link CUDA runtime directly to avoid requiring cudart on non-NVIDIA systems.
    target_compile_definitions(cyxwiz-backend PUBLIC CYXWIZ_ENABLE_CUDA)
    message(STATUS "CUDA backend support enabled (runtime-selected via ArrayFire)")

    # Optional NVIDIA neural-network provider (tofix68): cuBLAS GEMMs +
    # fused cell kernels behind the INeuralNetworkProvider boundary. A
    # module of its own (cyxwiz-nvidia-provider, TOFIX178 1.0(c)): the
    # backend loads it at run time when it is installed (the CUDA GPU pack,
    # or next to the backend in a build), so cyxwiz-backend itself never
    # needs the CUDA libraries. CYXWIZ_HAS_NVIDIA_DNN_PROVIDER says the
    # build made the module (tests use it).
    option(CYXWIZ_ENABLE_NVIDIA_DNN_PROVIDER
           "Build the optional NVIDIA cuBLAS neural-network provider module (needs the CUDA Toolkit)" ON)
    if(CYXWIZ_ENABLE_NVIDIA_DNN_PROVIDER)
        find_package(CUDAToolkit QUIET)
        if(CUDAToolkit_FOUND)
            message(STATUS "NVIDIA DNN provider module enabled (CUDA Toolkit ${CUDAToolkit_VERSION})")
            # The CUDA runtime is linked statically: the pack ships cuBLAS
            # and NVRTC (ArrayFire's CUDA backend needs them too); the driver
            # API comes with the NVIDIA driver.
            cyxwiz_add_neural_provider_module(cyxwiz-nvidia-provider
                SOURCES src/algorithms/providers/nvidia_cublas_provider.cpp
                LIBRARIES CUDA::cudart_static CUDA::cublas CUDA::nvrtc CUDA::cuda_driver)
            include("${CMAKE_CURRENT_SOURCE_DIR}/../cmake/CyxWizCudaAttention.cmake")
            cyxwiz_embed_attention_ptx(cyxwiz-nvidia-provider)
            if(MSVC)
                # cudart_static.lib names the static CRT; the module uses the DLL CRT.
                target_link_options(cyxwiz-nvidia-provider PRIVATE /NODEFAULTLIB:LIBCMT)
            endif()
            target_compile_definitions(cyxwiz-backend PUBLIC
                CYXWIZ_HAS_NVIDIA_DNN_PROVIDER)
            set(CYXWIZ_HAS_NVIDIA_DNN_PROVIDER TRUE)
            cyxwiz_record_provider("NVIDIA (cyxwiz.nvidia-cublas-cell)" BUILT
                "CUDA Toolkit ${CUDAToolkit_VERSION}, module cyxwiz-nvidia-provider")
        else()
            message(WARNING
                "CYXWIZ_ENABLE_NVIDIA_DNN_PROVIDER=ON but the CUDA "
                "Toolkit was not found - provider disabled")
            set(CYXWIZ_HAS_NVIDIA_DNN_PROVIDER FALSE)
            cyxwiz_record_provider("NVIDIA (cyxwiz.nvidia-cublas-cell)" NOT_BUILT
                "the CUDA Toolkit was not found")
        endif()
    else()
        cyxwiz_record_provider("NVIDIA (cyxwiz.nvidia-cublas-cell)" NOT_BUILT
            "CYXWIZ_ENABLE_NVIDIA_DNN_PROVIDER was turned OFF (it is ON by default)")
    endif()

    # NCCL for distributed GPU training (optional).
    option(CYXWIZ_ENABLE_NCCL "Enable NCCL for distributed GPU training" ON)
    if(CYXWIZ_ENABLE_NCCL)
        find_package(CUDAToolkit QUIET)
        if(CUDAToolkit_FOUND)
            message(STATUS "CUDA Toolkit found: ${CUDAToolkit_VERSION}")
            find_package(NCCL QUIET)
            if(NCCL_FOUND)
                message(STATUS "NCCL found: ${NCCL_LIBRARIES}")
                if(NCCL_VERSION)
                    message(STATUS "  NCCL version: ${NCCL_VERSION}")
                endif()
                target_sources(cyxwiz-backend PRIVATE
                    src/algorithms/distributed/nccl_backend.cpp
                )
                target_link_libraries(cyxwiz-backend PUBLIC NCCL::nccl CUDA::cudart)
                target_compile_definitions(cyxwiz-backend PUBLIC CYXWIZ_HAS_NCCL)
                set(CYXWIZ_HAS_NCCL TRUE)
            else()
                message(WARNING "NCCL not found - distributed GPU training will use the native CPU distributed backend")
                message(STATUS "  NCCL can be installed from: https://developer.nvidia.com/nccl")
                set(CYXWIZ_HAS_NCCL FALSE)
            endif()
        else()
            message(WARNING "CUDA Toolkit not found - NCCL backend disabled")
            set(CYXWIZ_HAS_NCCL FALSE)
        endif()
    endif()
else()
    cyxwiz_record_provider("NVIDIA (cyxwiz.nvidia-cublas-cell)" NOT_BUILT
        "CYXWIZ_ENABLE_CUDA is OFF")
endif()

if(CYXWIZ_ENABLE_OPENCL)
    # Keep OpenCL runtime-selected via ArrayFire, like CUDA: device
    # identity resolves clGetDeviceInfo and afcl_get_device_id at runtime,
    # so the portable backend never imports OpenCL or afopencl.
    target_compile_definitions(cyxwiz-backend PUBLIC CYXWIZ_ENABLE_OPENCL)
endif()

if(CMAKE_DL_LIBS)
    target_link_libraries(cyxwiz-backend PRIVATE ${CMAKE_DL_LIBS})
endif()

# Link libsndfile if available (for reading audio files)
if(CYXWIZ_HAS_SNDFILE)
    target_link_libraries(cyxwiz-backend PRIVATE SndFile::sndfile)
    target_compile_definitions(cyxwiz-backend PRIVATE CYXWIZ_HAS_SNDFILE)
endif()

# Link DuckDB if available
if(CYXWIZ_HAS_DUCKDB)
    find_package(Threads REQUIRED)
    # DuckDB may provide either 'duckdb' or 'duckdb_static' target
    if(TARGET duckdb)
        target_link_libraries(cyxwiz-backend PRIVATE duckdb Threads::Threads)
    elseif(TARGET duckdb_static)
        target_link_libraries(cyxwiz-backend PRIVATE duckdb_static Threads::Threads)
    else()
        message(WARNING "DuckDB found but no valid target available")
    endif()
    target_compile_definitions(cyxwiz-backend PRIVATE CYXWIZ_HAS_DUCKDB)
    if(UNIX AND NOT APPLE)
        # Keep this static DuckDB copy private; see the map for the double
        # free it prevents when the Engine links its own copy.
        set(_cyxwiz_backend_map "${CMAKE_CURRENT_SOURCE_DIR}/cyxwiz-backend-linux.map")
        target_link_options(cyxwiz-backend PRIVATE
            "LINKER:--version-script=${_cyxwiz_backend_map}")
        set_property(TARGET cyxwiz-backend APPEND PROPERTY
            LINK_DEPENDS "${_cyxwiz_backend_map}")
    endif()
endif()

# Set properties
set_target_properties(cyxwiz-backend PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION 0
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN YES
)

# Python bindings (optional)
if(CYXWIZ_HAS_PYTHON AND pybind11_FOUND)
    pybind11_add_module(pycyxwiz
        python/bindings.cpp
        python/bindings_tensor.cpp
        python/bindings_module.cpp
        python/bindings_optimize.cpp
        python/bindings_utilities.cpp
        python/bindings_system.cpp
        python/bindings_model.cpp
    )

    target_link_libraries(pycyxwiz PRIVATE
        cyxwiz-backend
    )

    # pycyxwiz.nodes is Python source compiled into the module (Part C6).
    set(_pycyxwiz_nodes_inc ${CMAKE_CURRENT_BINARY_DIR}/generated/pycyxwiz_nodes_source.inc)
    add_custom_command(
        OUTPUT ${_pycyxwiz_nodes_inc}
        COMMAND ${CMAKE_COMMAND} -DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/python/pycyxwiz_nodes.py
                -DOUTPUT=${_pycyxwiz_nodes_inc} -DNAME=kPycyxwizNodesSource
                -P ${CMAKE_CURRENT_SOURCE_DIR}/../cmake/EmbedPythonSource.cmake
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/python/pycyxwiz_nodes.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../cmake/EmbedPythonSource.cmake
        COMMENT "Embedding pycyxwiz.nodes")
    target_sources(pycyxwiz PRIVATE ${_pycyxwiz_nodes_inc})
    # pycyxwiz.rl likewise (TOFIX195 S3.4)
    set(_pycyxwiz_rl_inc ${CMAKE_CURRENT_BINARY_DIR}/generated/pycyxwiz_rl_source.inc)
    add_custom_command(
        OUTPUT ${_pycyxwiz_rl_inc}
        COMMAND ${CMAKE_COMMAND} -DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/python/pycyxwiz_rl.py
                -DOUTPUT=${_pycyxwiz_rl_inc} -DNAME=kPycyxwizRlSource
                -P ${CMAKE_CURRENT_SOURCE_DIR}/../cmake/EmbedPythonSource.cmake
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/python/pycyxwiz_rl.py
                ${CMAKE_CURRENT_SOURCE_DIR}/../cmake/EmbedPythonSource.cmake
        COMMENT "Embedding pycyxwiz.rl")
    target_sources(pycyxwiz PRIVATE ${_pycyxwiz_rl_inc})
    target_include_directories(pycyxwiz PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)

    # Python subclasses of pycyxwiz.Module (TOFIX125 P3), pycyxwiz.text
    # against the text truth fixture (TOFIX129 D8), pycyxwiz.optimize /
    # calculus against the optimization fixture (D10) and pycyxwiz.utilities
    # against the utilities fixture (D12): run with the Python
    # pycyxwiz is built for; the backend DLLs are in the runtime folder.
    if(Python3_EXECUTABLE)
        foreach(_pycyxwiz_test python_modules python_nodes python_losses python_terms python_bundle python_text python_optimize python_model python_utilities python_system)
            add_test(NAME pycyxwiz_${_pycyxwiz_test}
                COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/python/tests/test_${_pycyxwiz_test}.py
                        $<TARGET_FILE_DIR:pycyxwiz> ${CMAKE_BINARY_DIR}/bin/$<CONFIG>)
            # Computes through pycyxwiz on the test device switch's device
            # (pycyxwiz_test_env.py): a GPU test (cmake/CyxWizTestDeviceSwitch.cmake).
            set_tests_properties(pycyxwiz_${_pycyxwiz_test} PROPERTIES LABELS gpu)
        endforeach()
    endif()
endif()

# Install rules
install(TARGETS cyxwiz-backend
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin
)

install(DIRECTORY include/cyxwiz
    DESTINATION include
)

if(CYXWIZ_HAS_PYTHON AND TARGET pycyxwiz)
    install(TARGETS pycyxwiz
        LIBRARY DESTINATION python
    )
endif()

# The pycyxwiz tests above follow the test device switch: ctest's rules for
# them (cmake/CyxWizTestDeviceSwitch.cmake). This folder has no test
# executables of its own.
if(COMMAND cyxwiz_test_device_switch_for_tests)
    cyxwiz_scratch_user_folders_for_tests()
    cyxwiz_test_device_switch_for_tests()
endif()









































