# One device switch for every test: CYXWIZ_TEST_ARRAYFIRE_BACKEND = cpu |
# cuda | opencl | oneapi | default (unset: cpu), read before main() by
# cyxwiz-engine/tests/support/test_device_switch.cpp.
#
# Call cyxwiz_test_device_switch_for_tests() at the end of every CMakeLists
# that adds test executables or tests, beside
# cyxwiz_scratch_user_folders_for_tests() (scripts/checks/
# check_test_device_switch.py fails when one is missing). It adds the switch
# to each test, benchmark and tool executable of that directory
# (cyxwiz_test_executables) that links ArrayFire, directly or through any of
# its libraries, so a new test obeys the switch without asking.
#
# cmake/test_device_switch, the last folder ctest reads, turns that into ctest
# rules when ctest starts (cyxwiz_test_device_switch_ctest_rules). Every test
# gets the variables that hide the GPU stacks its switch value does not name
# (ENVIRONMENT_MODIFICATION), so a program that ships, run by a test, follows
# the switch too. Every test whose command or arguments name one of those
# executables or a shipped program that links ArrayFire, or that is labelled
# gpu where it is registered (a Python test that computes through pycyxwiz),
# gets the label gpu and SKIP_RETURN_CODE 77 (test_device_switch.h's
# kTestSkipReturnCode).
# When the switch names a GPU, or `default`, each of them also gets
# RESOURCE_LOCK gpu, so ctest runs them one at a time; a test whose
# ENVIRONMENT pins the switch to cpu is not labelled gpu and is never locked.
# CPU runs stay parallel. The switch also takes a machine-wide GPU lock itself,
# for runs outside ctest.

include_guard(GLOBAL)
include(CyxWizTestScratchUserFolders)

# Whether `target` runs ArrayFire: it or one of the libraries it links (private
# links included: a shared library's ArrayFire runs in the test's process).
function(_cyxwiz_target_runs_arrayfire target out_var)
    set(_seen)
    set(_pending ${target})
    set(_runs OFF)
    while(_pending)
        list(POP_FRONT _pending _item)
        if(_item IN_LIST _seen)
            continue()
        endif()
        list(APPEND _seen "${_item}")
        if(_item MATCHES "^(cyxwiz-backend|ArrayFire::af(cpu|cuda|opencl|oneapi)?)$")
            set(_runs ON)
            break()
        endif()
        if(NOT TARGET "${_item}")
            continue()
        endif()
        get_target_property(_aliased "${_item}" ALIASED_TARGET)
        if(_aliased)
            list(APPEND _pending "${_aliased}")
            continue()
        endif()
        set(_links)
        get_target_property(_imported "${_item}" IMPORTED)
        if(NOT _imported)
            get_target_property(_direct "${_item}" LINK_LIBRARIES)
            if(_direct)
                list(APPEND _links ${_direct})
            endif()
        endif()
        get_target_property(_interface "${_item}" INTERFACE_LINK_LIBRARIES)
        if(_interface)
            list(APPEND _links ${_interface})
        endif()
        foreach(_link IN LISTS _links)
            # $<LINK_ONLY:x>, $<BUILD_INTERFACE:x>: x. Other expressions name no target here.
            if(_link MATCHES "^\\$<(LINK_ONLY|BUILD_INTERFACE|BUILD_LOCAL_INTERFACE):([^$<>]+)>$")
                set(_link "${CMAKE_MATCH_2}")
            endif()
            if(NOT _link MATCHES "[$<>]")
                list(APPEND _pending "${_link}")
            endif()
        endforeach()
    endwhile()
    set(${out_var} ${_runs} PARENT_SCOPE)
endfunction()

function(cyxwiz_test_device_switch_for_tests)
    set(_source "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../cyxwiz-engine/tests/support/test_device_switch.cpp")
    cmake_path(NORMAL_PATH _source)
    cyxwiz_test_executables(_executables)
    foreach(_target IN LISTS _executables)
        _cyxwiz_target_runs_arrayfire(${_target} _runs)
        if(NOT _runs)
            continue()
        endif()
        if(NOT TARGET cyxwiz-backend)
            message(FATAL_ERROR "${_target} runs ArrayFire, but there is no cyxwiz-backend for the test device switch")
        endif()
        target_sources(${_target} PRIVATE "${_source}")
        # Its headers and the Device API it calls (the target may reach
        # ArrayFire only through a library's private link).
        set_property(TARGET ${_target} APPEND PROPERTY LINK_LIBRARIES cyxwiz-backend)
        set_property(GLOBAL APPEND PROPERTY CYXWIZ_TEST_DEVICE_SWITCH_EXECUTABLES ${_target})
    endforeach()
    set_property(GLOBAL APPEND PROPERTY CYXWIZ_TEST_DEVICE_SWITCH_TEST_FILES
        "${CMAKE_CURRENT_BINARY_DIR}/CTestTestfile.cmake")
endfunction()

# Writes the ctest rules (see the top of this file) for the tests of every
# directory that called cyxwiz_test_device_switch_for_tests(). Called once,
# from the last directory ctest reads: a TEST_INCLUDE_FILES script runs before
# the tests of its own folder, so only there have all others been read.
function(cyxwiz_test_device_switch_ctest_rules)
    get_property(_executables GLOBAL PROPERTY CYXWIZ_TEST_DEVICE_SWITCH_EXECUTABLES)
    get_property(_test_files GLOBAL PROPERTY CYXWIZ_TEST_DEVICE_SWITCH_TEST_FILES)
    # A test may also run a program that ships (cyxwiz-plugin-check from a
    # test script): it has no switch of its own, but it runs ArrayFire.
    foreach(_target IN LISTS CYXWIZ_SHIPPED_EXECUTABLES)
        if(TARGET ${_target})
            _cyxwiz_target_runs_arrayfire(${_target} _runs)
            if(_runs)
                list(APPEND _executables ${_target})
            endif()
        endif()
    endforeach()
    list(REMOVE_DUPLICATES _executables)
    list(REMOVE_DUPLICATES _test_files)
    set(_names)
    foreach(_target IN LISTS _executables)
        list(APPEND _names "$<TARGET_FILE_NAME:${_target}>")
    endforeach()
    set(_rules "${CMAKE_CURRENT_BINARY_DIR}/cyxwiz_test_device_switch_rules.cmake")
    file(READ "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/CyxWizTestDeviceSwitchRules.cmake.in" _template)
    string(REPLACE "@EXECUTABLES@" "${_names}" _template "${_template}")
    string(REPLACE "@TEST_FILES@" "${_test_files}" _template "${_template}")
    file(GENERATE OUTPUT "${_rules}" CONTENT "${_template}")
    set_property(DIRECTORY APPEND PROPERTY TEST_INCLUDE_FILES "${_rules}")
endfunction()
