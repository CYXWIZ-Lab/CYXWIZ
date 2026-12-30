# The command users type, cyxwiz-engine --export-package, on the example with two
# tables: it writes the package, says what it does and ends with 0; a graph it
# cannot export ends with 1, the reason on the error stream and no folder left.
# test_table_package tests what the command calls. Run by ctest:
#   cmake -DENGINE=<cyxwiz-engine> -DEXAMPLE=<examples/cyxgraph/time_to_event>
#         -DWORK=<scratch folder> -P export_package_command.cmake
# It leaves <WORK>/package for check_table_package.py, which scores with it.
cmake_minimum_required(VERSION 3.20)
file(REMOVE_RECURSE "${WORK}")
file(MAKE_DIRECTORY "${WORK}")

# Runs the command on `graph` in the folder WORK, where `out` is a path as one
# types it. An Engine that opened its window would not end: the time limit fails
# it.
function(export_package graph out)
    execute_process(COMMAND "${ENGINE}" --export-package "${EXAMPLE}/${graph}" "${out}"
                    WORKING_DIRECTORY "${WORK}" TIMEOUT 600
                    RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE errors)
    message("${graph}: ended with ${result}\n${output}${errors}")
    set(result "${result}" PARENT_SCOPE)
    set(output "${output}" PARENT_SCOPE)
    set(errors "${errors}" PARENT_SCOPE)
endfunction()

function(require_text text where)
    foreach(expected IN LISTS ARGN)
        string(FIND "${text}" "${expected}" at)
        if(at EQUAL -1)
            message(FATAL_ERROR "missing from ${where}: ${expected}")
        endif()
    endforeach()
endfunction()

export_package(time_to_event_two_tables.cyxgraph package)
if(NOT "${result}" STREQUAL "0")
    message(FATAL_ERROR "the export of the example should end with 0, and ended with ${result}")
endif()
require_text("${output}" "the output"
    "Steps:"
    "'Units' (Data Input)"
    "'Readings per unit' (GroupBy)"
    "Fitted on the Train rows, "
    "'Cox Model': "
    "Package: ")
file(GLOB_RECURSE found RELATIVE "${WORK}/package" "${WORK}/package/*")
list(SORT found)
set(expected LICENSE README.md model/n6_cox.json plan.json predict.py prepare.py requirements.txt)
if(NOT "${found}" STREQUAL "${expected}")
    message(FATAL_ERROR "the package holds ${found}, and should hold ${expected}")
endif()

export_package(time_to_event.cyxgraph refused)
if(NOT "${result}" STREQUAL "1")
    message(FATAL_ERROR "the export of a graph that trains a network should end with 1, and ended with ${result}")
endif()
require_text("${errors}" "the error stream" "This graph cannot be exported:" "the graph trains a network")
file(GLOB left RELATIVE "${WORK}" "${WORK}/*")
if(NOT "${left}" STREQUAL "package")
    message(FATAL_ERROR "a refused export should leave nothing, and the folder holds ${left}")
endif()
