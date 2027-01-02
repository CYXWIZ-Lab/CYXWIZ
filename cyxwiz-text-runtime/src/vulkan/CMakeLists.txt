# The source that computes on graphics cards (../hardware.h). In a folder of its
# own because its compiler must believe less than the one of the rest: the
# library's functions are plain C by their declaration, and throw all the same.
# With /EHsc the compiler takes it that they do not, and may leave out what
# catches it.

if(MSVC)
    set(exceptions /EHs)
    string(REPLACE "/EHsc" "/EHs" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
endif()
add_library(cyxwiz-text-runtime-vulkan-hardware OBJECT EXCLUDE_FROM_ALL
    cards.cpp cards.h
    hardware_vulkan.cpp
    library_rules.cpp library_rules.h)
target_include_directories(cyxwiz-text-runtime-vulkan-hardware SYSTEM PRIVATE "${cyxwiz_vulkan_include}")
cyxwiz_text_runtime_add_code(cyxwiz-text-runtime-vulkan-hardware)
