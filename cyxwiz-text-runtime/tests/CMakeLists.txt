# The module's own tests: one program, run once for each module file.

add_executable(cyxwiz-text-runtime-tests
    card_memory.cpp card_memory.h
    card_steps.h
    cases.cpp cases.h
    checks.h
    driver.cpp driver.h
    imports.h
    large_plan.cpp large_plan.h
    main.cpp
    model.cpp model.h
    module_file.cpp module_file.h
    plain_runtime.cpp plain_runtime.h
    sample_plans.h
    test_calls.cpp
    test_card_trouble.cpp
    test_cards.cpp
    test_interface.cpp
    test_library_rules.cpp
    test_memory.cpp
    test_plans.cpp
    test_scores.cpp
    tests.h
    # The reader of the plan, the words and the rules of graphics cards are tested here too, compiled once more
    ../src/plan.cpp
    ../src/vulkan/library_rules.cpp
    ../src/words.cpp)
cyxwiz_text_runtime_compile_like_the_module(cyxwiz-text-runtime-tests)
cyxwiz_text_runtime_link_like_the_module(cyxwiz-text-runtime-tests)
target_include_directories(cyxwiz-text-runtime-tests PRIVATE ../include ../src ../src/vulkan)
target_compile_definitions(cyxwiz-text-runtime-tests PRIVATE
    "CYXWIZ_TEXT_RUNTIME_CASES=\"${CMAKE_CURRENT_SOURCE_DIR}/fixtures\"")
if(CYXWIZ_TEXT_RUNTIME_ADDRESS_CHECK)
    target_compile_definitions(cyxwiz-text-runtime-tests PRIVATE CYXWIZ_TEXT_RUNTIME_ADDRESS_CHECKED)
endif()
if(with_vulkan)
    target_include_directories(cyxwiz-text-runtime-tests SYSTEM PRIVATE "${cyxwiz_vulkan_include}")
    target_compile_definitions(cyxwiz-text-runtime-tests PRIVATE CYXWIZ_TEXT_RUNTIME_WITH_VULKAN)
endif()
target_link_libraries(cyxwiz-text-runtime-tests PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
if(WIN32)
    target_link_libraries(cyxwiz-text-runtime-tests PRIVATE psapi)
endif()
# Beside the module files, where it looks for them
set_target_properties(cyxwiz-text-runtime-tests PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${module_folder}")
add_dependencies(cyxwiz-text-runtime-tests cyxwiz-text-runtime)

set(tested ${levels})
if(with_vulkan)
    list(APPEND tested vulkan)
endif()
foreach(level IN LISTS tested)
    add_test(NAME cyxwiz-text-runtime-${level} COMMAND cyxwiz-text-runtime-tests ${level})
    # And the scores once more with every operation of the library inside computed by itself: see main.cpp
    add_test(NAME cyxwiz-text-runtime-${level}-one-by-one COMMAND cyxwiz-text-runtime-tests ${level} --one-by-one)
    set_tests_properties(cyxwiz-text-runtime-${level} cyxwiz-text-runtime-${level}-one-by-one
                         PROPERTIES TIMEOUT 1800 LABELS text-runtime)
endforeach()

if(with_vulkan)
    # One test at a time has the graphics cards. Without a card the program says so and ends with 77: skipped, not passed
    set_tests_properties(cyxwiz-text-runtime-vulkan cyxwiz-text-runtime-vulkan-one-by-one
                         PROPERTIES LABELS "text-runtime;gpu" RESOURCE_LOCK gpu SKIP_RETURN_CODE 77)
endif()

# The whole project has a switch that says which device tests compute on, the processor when it is not set. It reaches
# programs that run ArrayFire by itself; this one has none in it, and reads the switch in main.cpp. This folder built by
# itself has no switch, and every card is tested.
if(COMMAND cyxwiz_test_device_switch_for_tests)
    cyxwiz_test_device_switch_for_tests()
    target_compile_definitions(cyxwiz-text-runtime-tests PRIVATE CYXWIZ_TEXT_RUNTIME_DEVICE_SWITCH)
endif()
