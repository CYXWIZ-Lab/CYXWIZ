# What the Vulkan part is built with: the Vulkan headers, the loader's library,
# the shader compiler glslc and the SPIR-V headers.

# Looks for them in the folder CYXWIZ_VULKAN_SDK, and only there, when it is
# set; else in the folder the environment's VULKAN_SDK names, and where the
# system keeps such things. Sets in the caller:
#   cyxwiz_vulkan_missing   what was not found, in words; empty when all was
#   cyxwiz_vulkan_include, cyxwiz_vulkan_library, cyxwiz_vulkan_glslc,
#   cyxwiz_vulkan_spirv     where they are
#   cyxwiz_vulkan_version   of the headers
function(cyxwiz_find_vulkan_tools)
    if(CYXWIZ_VULKAN_SDK)
        get_filename_component(sdk "${CYXWIZ_VULKAN_SDK}" ABSOLUTE BASE_DIR "${CMAKE_SOURCE_DIR}")
        set(places PATHS "${sdk}" NO_DEFAULT_PATH)
    else()
        set(places HINTS "$ENV{VULKAN_SDK}")
    endif()
    # Nothing is kept from one configure step to the next: another folder is looked at anew. CMake does not look for what a
    # variable of this name already holds, and a caller's variables are seen here
    foreach(name include library glslc spirv)
        unset(found_${name})
        unset(found_${name} CACHE)
    endforeach()
    find_path(found_include vulkan/vulkan.hpp ${places} PATH_SUFFIXES include Include NO_CACHE)
    find_library(found_library NAMES vulkan-1 vulkan ${places} PATH_SUFFIXES lib Lib NO_CACHE)
    find_program(found_glslc NAMES glslc ${places} PATH_SUFFIXES bin Bin NO_CACHE)
    find_path(found_spirv SPIRV-HeadersConfig.cmake ${places}
        PATH_SUFFIXES share/cmake/SPIRV-Headers lib/cmake/SPIRV-Headers Lib/cmake/SPIRV-Headers NO_CACHE)

    set(missing "")
    set(found_version "")
    if(NOT found_include)
        list(APPEND missing "the Vulkan headers")
    else()
        set(major_minor "")
        set(patch "")
        file(STRINGS "${found_include}/vulkan/vulkan_core.h" lines REGEX "^#define VK_HEADER_VERSION")
        foreach(line IN LISTS lines)
            if(line MATCHES "VK_HEADER_VERSION +([0-9]+)")
                set(patch "${CMAKE_MATCH_1}")
            elseif(line MATCHES "VK_MAKE_API_VERSION\\( *0, *([0-9]+), *([0-9]+)")
                set(major_minor "${CMAKE_MATCH_1}.${CMAKE_MATCH_2}")
            endif()
        endforeach()
        set(found_version "${major_minor}.${patch}")
        if(found_version VERSION_LESS CYXWIZ_GGML_PIN_VULKAN_HEADERS)
            list(APPEND missing "Vulkan headers of ${CYXWIZ_GGML_PIN_VULKAN_HEADERS} or newer (those in ${found_include} are ${found_version})")
        endif()
    endif()
    if(NOT found_library)
        list(APPEND missing "the Vulkan loader's library")
    endif()
    if(NOT found_glslc)
        list(APPEND missing "the shader compiler glslc")
    endif()
    if(NOT found_spirv)
        list(APPEND missing "the SPIR-V headers' package")
    endif()
    list(JOIN missing ", " missing)
    if(missing AND CYXWIZ_VULKAN_SDK)
        string(APPEND missing " in ${sdk}")
    endif()

    set(cyxwiz_vulkan_missing "${missing}" PARENT_SCOPE)
    foreach(name include library glslc spirv version)
        set(cyxwiz_vulkan_${name} "${found_${name}}" PARENT_SCOPE)
    endforeach()
endfunction()

# Whether on_few_processors works here. Sets `cyxwiz_few_processors` in the
# caller. Windows has all that it needs there.
function(cyxwiz_try_few_processors)
    set(works ON)
    if(NOT WIN32)
        execute_process(COMMAND sh "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/on_few_processors.sh" 1 true
            RESULT_VARIABLE ended OUTPUT_QUIET ERROR_QUIET)
        if(NOT ended EQUAL 0)
            set(works OFF)
        endif()
    endif()
    set(cyxwiz_few_processors ${works} PARENT_SCOPE)
endfunction()

# Decides whether the Vulkan part is built, by CYXWIZ_TEXT_RUNTIME_VULKAN, and
# sets `result` to ON or OFF. Says so in one line when AUTO leaves it out; with
# ON the configure step ends when something is missing.
macro(cyxwiz_choose_vulkan result)
    set(${result} OFF)
    if(NOT CYXWIZ_TEXT_RUNTIME_VULKAN MATCHES "^(AUTO|ON|OFF)$")
        message(FATAL_ERROR "CYXWIZ_TEXT_RUNTIME_VULKAN is '${CYXWIZ_TEXT_RUNTIME_VULKAN}'; it can be AUTO, ON or OFF.")
    endif()
    if(NOT CYXWIZ_TEXT_RUNTIME_VULKAN STREQUAL "OFF")
        set(cyxwiz_vulkan_advice "")
        if(CYXWIZ_TEXT_RUNTIME_ADDRESS_CHECK)
            set(cyxwiz_vulkan_not "the compiler's address checker is for the processor files only")
        elseif(APPLE)
            set(cyxwiz_vulkan_not "it is not made for macOS")
        else()
            cyxwiz_find_vulkan_tools()
            cyxwiz_try_few_processors()
            set(cyxwiz_vulkan_not "")
            if(cyxwiz_vulkan_missing)
                set(cyxwiz_vulkan_not "not found: ${cyxwiz_vulkan_missing}")
                set(cyxwiz_vulkan_advice " The Vulkan SDK (https://vulkan.lunarg.com) has all it needs; CYXWIZ_VULKAN_SDK names its folder.")
            elseif(NOT cyxwiz_few_processors)
                string(CONCAT cyxwiz_vulkan_not "its build starts up to 16 compilers at once and cannot be held to a few processors "
                    "here, which needs the taskset of util-linux")
            endif()
        endif()
        if(NOT cyxwiz_vulkan_not)
            set(${result} ON)
            message(STATUS "Text runtime: with the file for graphics cards, Vulkan ${cyxwiz_vulkan_version} (${cyxwiz_vulkan_include})")
        elseif(CYXWIZ_TEXT_RUNTIME_VULKAN STREQUAL "ON")
            message(FATAL_ERROR "The text runtime's file for graphics cards (CYXWIZ_TEXT_RUNTIME_VULKAN=ON) cannot be built: "
                "${cyxwiz_vulkan_not}.${cyxwiz_vulkan_advice}")
        else()
            message(STATUS "Text runtime: the file for graphics cards is left out (${cyxwiz_vulkan_not})")
        endif()
    endif()
endmacro()
