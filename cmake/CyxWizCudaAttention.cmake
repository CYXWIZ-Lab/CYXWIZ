# Keep the host compiler and its output out of the runtime distribution.
# Cross builds and older toolkits use the provider's runtime NVRTC path.
function(cyxwiz_embed_attention_ptx provider)
    option(CYXWIZ_EMBED_CUDA_ATTENTION "Compile common CUDA attention widths into the NVIDIA pack" ON)
    if(NOT CYXWIZ_EMBED_CUDA_ATTENTION OR CMAKE_CROSSCOMPILING OR CUDAToolkit_VERSION VERSION_LESS 11.8)
        return()
    endif()

    set(backend "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../cyxwiz-backend")
    set(generated "${CMAKE_CURRENT_BINARY_DIR}/attention/$<CONFIG>")
    set(ptx "${generated}/cyxwiz_attention_ptx.inc")
    add_executable(cyxwiz-attention-ptx EXCLUDE_FROM_ALL "${backend}/tools/compile_attention_ptx.cpp")
    target_include_directories(cyxwiz-attention-ptx PRIVATE "${backend}/src/algorithms/providers")
    target_link_libraries(cyxwiz-attention-ptx PRIVATE CUDA::nvrtc)
    set_target_properties(cyxwiz-attention-ptx PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${generated}")
    add_custom_command(OUTPUT "${ptx}"
        COMMAND "${CMAKE_COMMAND}" -E env --modify "PATH=path_list_prepend:${CUDAToolkit_BIN_DIR}"
                --modify "PATH=path_list_prepend:${CUDAToolkit_BIN_DIR}/x64"
                "$<TARGET_FILE:cyxwiz-attention-ptx>" cyxwiz_attention_ptx.inc.tmp
        COMMAND "${CMAKE_COMMAND}" -E rename "${ptx}.tmp" "${ptx}"
        WORKING_DIRECTORY "${generated}"
        DEPENDS cyxwiz-attention-ptx "${backend}/src/algorithms/providers/nvidia_attention_kernel.h"
        COMMENT "Preparing attention PTX for the NVIDIA provider" VERBATIM)
    target_sources(${provider} PRIVATE "${ptx}")
    target_include_directories(${provider} PRIVATE "${generated}")
    target_compile_definitions(${provider} PRIVATE CYXWIZ_EMBED_CUDA_ATTENTION)
endfunction()
