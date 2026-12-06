# The neural provider table of a configure: which optional providers this
# build makes, and why one is missing. cyxwiz-backend records each provider
# where it decides it; the configuration summary prints the table.
#
# A provider that was asked for and whose toolkit is missing warns and is left
# out; the configure does not fail (the gpu-dev preset relies on this).
#
# Each row is kept in global properties of its own (name, state, why by row
# number), never joined into one string, so a "why" may hold any text,
# including "|" and ";" (a list of toolkits, a path list).

# cyxwiz_record_provider(<name> <BUILT|NOT_BUILT> <why>)
function(cyxwiz_record_provider name state why)
    if(NOT state STREQUAL "BUILT" AND NOT state STREQUAL "NOT_BUILT")
        message(FATAL_ERROR "cyxwiz_record_provider: state must be BUILT or NOT_BUILT, not '${state}'")
    endif()
    get_property(count GLOBAL PROPERTY CYXWIZ_PROVIDER_TABLE_COUNT)
    if(NOT count)
        set(count 0)
    endif()
    set_property(GLOBAL PROPERTY "CYXWIZ_PROVIDER_TABLE_${count}_NAME" "${name}")
    set_property(GLOBAL PROPERTY "CYXWIZ_PROVIDER_TABLE_${count}_STATE" "${state}")
    set_property(GLOBAL PROPERTY "CYXWIZ_PROVIDER_TABLE_${count}_WHY" "${why}")
    math(EXPR count "${count} + 1")
    set_property(GLOBAL PROPERTY CYXWIZ_PROVIDER_TABLE_COUNT "${count}")
endfunction()

# cyxwiz_resolve_oneapi_compiler_root(<out> <given>)
# The Intel DPC++ compiler root a configure uses for the oneAPI provider:
# <given> (CYXWIZ_ONEAPI_COMPILER_ROOT) when it is set; when it is empty, the
# environment's CMPLR_ROOT, then its ONEAPI_ROOT with /compiler/latest (what
# oneAPI's setvars script sets). Empty when none of them is set. Read at every
# configure, so an empty cached root follows the environment.
function(cyxwiz_resolve_oneapi_compiler_root out given)
    set(root "${given}")
    if(root STREQUAL "" AND NOT "$ENV{CMPLR_ROOT}" STREQUAL "")
        set(root "$ENV{CMPLR_ROOT}")
    endif()
    if(root STREQUAL "" AND NOT "$ENV{ONEAPI_ROOT}" STREQUAL "")
        set(root "$ENV{ONEAPI_ROOT}/compiler/latest")
    endif()
    if(NOT root STREQUAL "")
        file(TO_CMAKE_PATH "${root}" root)
        string(REGEX REPLACE "/+$" "" root "${root}")
    endif()
    set(${out} "${root}" PARENT_SCOPE)
endfunction()

# How to give the configure the DPC++ compiler root, for the warning and the
# table row when it was not found.
set(CYXWIZ_ONEAPI_ROOT_HINT
    "set -DCYXWIZ_ONEAPI_COMPILER_ROOT=<the folder that holds bin/icx and the environment script, for example <oneAPI>/compiler/latest>, or set CMPLR_ROOT (or ONEAPI_ROOT) in the environment, as oneAPI's setvars script does")

function(cyxwiz_print_provider_table)
    get_property(count GLOBAL PROPERTY CYXWIZ_PROVIDER_TABLE_COUNT)
    message(STATUS "Neural providers (optional accelerators; ArrayFire runs whatever they do not):")
    if(NOT count)
        message(STATUS "  none recorded")
        return()
    endif()
    math(EXPR last "${count} - 1")
    foreach(row RANGE 0 ${last})
        get_property(name GLOBAL PROPERTY "CYXWIZ_PROVIDER_TABLE_${row}_NAME")
        get_property(state GLOBAL PROPERTY "CYXWIZ_PROVIDER_TABLE_${row}_STATE")
        get_property(why GLOBAL PROPERTY "CYXWIZ_PROVIDER_TABLE_${row}_WHY")
        if(state STREQUAL "BUILT")
            message(STATUS "  ${name}: built (${why})")
        else()
            message(STATUS "  ${name}: not built (${why})")
        endif()
    endforeach()
endfunction()
