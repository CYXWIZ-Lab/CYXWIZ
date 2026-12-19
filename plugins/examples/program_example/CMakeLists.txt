cmake_minimum_required(VERSION 3.20)
project(program_example_plugin LANGUAGES CXX)

# Inside the CyxWiz source tree the SDK targets already exist; elsewhere,
# configure with -DCMAKE_PREFIX_PATH=<the CyxWiz SDK folder>.
if(NOT TARGET CyxWiz::PluginSDK)
    find_package(CyxWizSDK REQUIRED)
endif()
if(NOT TARGET CyxWiz::PluginImGui)
    message(FATAL_ERROR "This CyxWiz SDK has no ImGui (CyxWiz::PluginImGui): a plugin with panels "
                        "needs an SDK from an Engine release that ships it.")
endif()

add_library(program_example SHARED program_example_plugin.cpp)
target_link_libraries(program_example PRIVATE CyxWiz::PluginSDK CyxWiz::PluginImGui)

if(TARGET cyxwiz-backend)
    set(_plugin_folder "${CMAKE_CURRENT_SOURCE_DIR}")
else()
    set(_plugin_folder "${CMAKE_BINARY_DIR}/program_example")
endif()
cyxwiz_plugin_folder(program_example FOLDER "${_plugin_folder}")

# The program the plugin brings, in programs/<id>/ of the plugin's folder as
# plugin.json says. It is a program of its own: it links no CyxWiz library
# and, with MSVC, carries its C++ runtime.
add_executable(count_primes count_primes.cpp)
target_compile_features(count_primes PRIVATE cxx_std_17)
foreach(_config "" _DEBUG _RELEASE _RELWITHDEBINFO _MINSIZEREL)
    set_target_properties(count_primes PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY${_config} "${_plugin_folder}/programs/count-primes")
endforeach()
if(MSVC)
    set_target_properties(count_primes PROPERTIES MSVC_RUNTIME_LIBRARY "MultiThreaded")
endif()
add_dependencies(program_example count_primes)
