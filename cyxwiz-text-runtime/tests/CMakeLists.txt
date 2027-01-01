# The module's own tests: one program, run once for each module file.

add_executable(cyxwiz-text-runtime-tests
    cases.cpp cases.h
    checks.h
    large_plan.cpp large_plan.h
    main.cpp
    model.cpp model.h
    module_file.cpp module_file.h
    plain_runtime.cpp plain_runtime.h
    sample_plans.h
    test_calls.cpp
    test_interface.cpp
    test_memory.cpp
    test_plans.cpp
    test_scores.cpp
    tests.h
    # The reader of the plan and the words are tested here too, compiled once more
    ../src/plan.cpp
    ../src/words.cpp)
cyxwiz_text_runtime_compile_like_the_module(cyxwiz-text-runtime-tests)
cyxwiz_text_runtime_link_like_the_module(cyxwiz-text-runtime-tests)
target_include_directories(cyxwiz-text-runtime-tests PRIVATE ../include ../src)
target_compile_definitions(cyxwiz-text-runtime-tests PRIVATE
    "CYXWIZ_TEXT_RUNTIME_CASES=\"${CMAKE_CURRENT_SOURCE_DIR}/fixtures\"")
if(CYXWIZ_TEXT_RUNTIME_ADDRESS_CHECK)
    target_compile_definitions(cyxwiz-text-runtime-tests PRIVATE CYXWIZ_TEXT_RUNTIME_ADDRESS_CHECKED)
endif()
target_link_libraries(cyxwiz-text-runtime-tests PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
if(WIN32)
    target_link_libraries(cyxwiz-text-runtime-tests PRIVATE psapi)
endif()
# Beside the module files, where it looks for them
set_target_properties(cyxwiz-text-runtime-tests PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${module_folder}")
add_dependencies(cyxwiz-text-runtime-tests cyxwiz-text-runtime)

foreach(level IN LISTS levels)
    add_test(NAME cyxwiz-text-runtime-${level} COMMAND cyxwiz-text-runtime-tests ${level})
    # And the scores once more with every operation of the library inside computed by itself: see main.cpp
    add_test(NAME cyxwiz-text-runtime-${level}-one-by-one COMMAND cyxwiz-text-runtime-tests ${level} --one-by-one)
    set_tests_properties(cyxwiz-text-runtime-${level} cyxwiz-text-runtime-${level}-one-by-one
                         PROPERTIES TIMEOUT 1800 LABELS text-runtime)
endforeach()

# In the whole project ctest treats these tests as it does every other: the graphics cards that its device switch does
# not name are hidden from them. The program has no ArrayFire in it, so it gets no source of the switch; and this folder
# built by itself has no switch.
if(COMMAND cyxwiz_test_device_switch_for_tests)
    cyxwiz_test_device_switch_for_tests()
endif()
