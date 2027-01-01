# Finds the source of the pinned ggml: a folder the builder names, or the
# pinned archive, downloaded while configuring.

# One SHA-256 over the files the processor part of ggml is built from: its
# build files, its public headers, src/ and src/ggml-cpu/. Line ends are
# counted as LF, so that a checkout on Windows and the archive give the same.
# Not counted: the folders of other device families, which are not built here.
function(cyxwiz_ggml_source_hash folder result)
    file(GLOB files RELATIVE "${folder}" LIST_DIRECTORIES false
        "${folder}/CMakeLists.txt" "${folder}/cmake/*" "${folder}/include/*.h"
        "${folder}/src/CMakeLists.txt" "${folder}/src/*.c" "${folder}/src/*.cpp" "${folder}/src/*.h")
    file(GLOB_RECURSE cpu_files RELATIVE "${folder}" LIST_DIRECTORIES false "${folder}/src/ggml-cpu/*")
    list(APPEND files ${cpu_files})
    list(SORT files COMPARE STRING CASE SENSITIVE)
    set(all "")
    foreach(file IN LISTS files)
        file(READ "${folder}/${file}" text)
        string(REPLACE "\r\n" "\n" text "${text}")
        string(SHA256 hash "${text}")
        string(APPEND all "${hash} ${file}\n")
    endforeach()
    string(SHA256 hash "${all}")
    set(${result} "${hash}" PARENT_SCOPE)
endfunction()

# Ends the configure step unless `folder` holds the pinned ggml: the version
# its build file states, then the hash of the files that are compiled.
function(cyxwiz_check_ggml_source folder)
    if(NOT EXISTS "${folder}/CMakeLists.txt" OR NOT EXISTS "${folder}/src/ggml-cpu/ggml-cpu.c")
        message(FATAL_ERROR "'${folder}' does not hold ggml's source: it needs CMakeLists.txt, include/ and src/. "
            "Point CYXWIZ_GGML_SOURCE_DIR at the 'ggml' folder of the pinned release (${CYXWIZ_GGML_PIN_TAG}), "
            "or leave it empty to download the pinned archive.")
    endif()
    file(STRINGS "${folder}/CMakeLists.txt" lines REGEX "^set\\(GGML_VERSION_(MAJOR|MINOR|PATCH) +[0-9]+\\)")
    set(found "")
    foreach(part MAJOR MINOR PATCH)
        set(number "?")
        foreach(line IN LISTS lines)
            if(line MATCHES "GGML_VERSION_${part} +([0-9]+)")
                set(number "${CMAKE_MATCH_1}")
            endif()
        endforeach()
        list(APPEND found "${number}")
    endforeach()
    list(JOIN found "." found)
    if(NOT found STREQUAL CYXWIZ_GGML_PIN_VERSION)
        message(FATAL_ERROR "'${folder}' holds ggml ${found}; this module is pinned to ggml "
            "${CYXWIZ_GGML_PIN_VERSION} (release ${CYXWIZ_GGML_PIN_TAG}).")
    endif()
    cyxwiz_ggml_source_hash("${folder}" hash)
    if(NOT hash STREQUAL CYXWIZ_GGML_PIN_SOURCE_SHA256)
        message(FATAL_ERROR "'${folder}' says it is ggml ${found}, but its files are not those of the pinned release "
            "${CYXWIZ_GGML_PIN_TAG}: their hash is ${hash}, the pin says ${CYXWIZ_GGML_PIN_SOURCE_SHA256}. "
            "Use an unchanged copy of the release.")
    endif()
endfunction()

# Sets `result` to the folder with the pinned ggml.
function(cyxwiz_find_ggml_source result)
    if(CYXWIZ_GGML_SOURCE_DIR)
        get_filename_component(folder "${CYXWIZ_GGML_SOURCE_DIR}" ABSOLUTE BASE_DIR "${CMAKE_SOURCE_DIR}")
        cyxwiz_check_ggml_source("${folder}")
        set(${result} "${folder}" PARENT_SCOPE)
        return()
    endif()

    set(url "${CYXWIZ_GGML_ARCHIVE_URL}")
    if(NOT url)
        set(url "${CYXWIZ_GGML_PIN_URL}")
    endif()
    set(place "${CMAKE_CURRENT_BINARY_DIR}/ggml-source")
    set(archive "${place}/ggml-${CYXWIZ_GGML_PIN_TAG}.tar.gz")
    set(unpacked "${place}/${CYXWIZ_GGML_PIN_ARCHIVE_SHA256}")

    # A finished unpack is renamed into its place as the last step, so a folder
    # of that name is always whole.
    if(NOT EXISTS "${unpacked}/ggml/CMakeLists.txt")
        message(STATUS "Text runtime: getting ggml ${CYXWIZ_GGML_PIN_VERSION} from ${url}")
        file(MAKE_DIRECTORY "${place}")
        file(DOWNLOAD "${url}" "${archive}" STATUS status TLS_VERIFY ON INACTIVITY_TIMEOUT 60)
        list(GET status 0 code)
        list(GET status 1 reason)
        if(NOT code EQUAL 0)
            file(REMOVE "${archive}")
            message(FATAL_ERROR "ggml's archive could not be downloaded from ${url}: ${reason}. Set "
                "CYXWIZ_GGML_ARCHIVE_URL to another address of the same archive (file:///... works), or "
                "CYXWIZ_GGML_SOURCE_DIR to a folder that holds ggml's source.")
        endif()
        file(SHA256 "${archive}" hash)
        if(NOT hash STREQUAL CYXWIZ_GGML_PIN_ARCHIVE_SHA256)
            file(REMOVE "${archive}")
            message(FATAL_ERROR "The archive from ${url} is not the pinned one and is not used: its SHA-256 is "
                "${hash}, the pin says ${CYXWIZ_GGML_PIN_ARCHIVE_SHA256}.")
        endif()
        set(work "${place}/unpack")
        file(REMOVE_RECURSE "${work}" "${unpacked}")
        file(ARCHIVE_EXTRACT INPUT "${archive}" DESTINATION "${work}" PATTERNS "*/ggml/*" "*/LICENSE")
        file(GLOB top LIST_DIRECTORIES true "${work}/*")
        list(LENGTH top count)
        if(NOT count EQUAL 1 OR NOT EXISTS "${top}/ggml/CMakeLists.txt")
            message(FATAL_ERROR "ggml's archive does not have the folders expected of it (one top folder with 'ggml' in it).")
        endif()
        file(RENAME "${top}" "${unpacked}")
        file(REMOVE_RECURSE "${work}")
        file(REMOVE "${archive}")
    endif()
    cyxwiz_check_ggml_source("${unpacked}/ggml")
    set(${result} "${unpacked}/ggml" PARENT_SCOPE)
endfunction()
