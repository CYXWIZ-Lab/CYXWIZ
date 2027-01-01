# Measures one module file; see main.cpp.

add_executable(cyxwiz-text-runtime-bench
    main.cpp
    ../tests/cases.cpp
    ../tests/large_plan.cpp
    ../tests/model.cpp
    ../tests/module_file.cpp
    ../src/plan.cpp
    ../src/words.cpp)
cyxwiz_text_runtime_compile_like_the_module(cyxwiz-text-runtime-bench)
cyxwiz_text_runtime_link_like_the_module(cyxwiz-text-runtime-bench)
target_include_directories(cyxwiz-text-runtime-bench PRIVATE ../include ../src ../tests)
target_link_libraries(cyxwiz-text-runtime-bench PRIVATE ${CMAKE_DL_LIBS})
set_target_properties(cyxwiz-text-runtime-bench PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${module_folder}")
add_dependencies(cyxwiz-text-runtime-bench cyxwiz-text-runtime)
