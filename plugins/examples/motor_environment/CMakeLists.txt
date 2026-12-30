cmake_minimum_required(VERSION 3.20)
project(motor_environment_plugin LANGUAGES CXX)

# Inside the CyxWiz source tree the SDK targets already exist; elsewhere,
# configure with -DCMAKE_PREFIX_PATH=<the CyxWiz SDK folder>.
if(NOT TARGET CyxWiz::EnvironmentSDK)
    find_package(CyxWizSDK REQUIRED)
endif()

# Only headers: a plugin that is only environments links nothing of CyxWiz
add_library(motor_environment SHARED
    motor_environment.cpp
)
target_link_libraries(motor_environment PRIVATE CyxWiz::EnvironmentSDK)

# Inside the tree the library goes to bin/ beside plugin.json, where the
# Engine and its tests find it; against the SDK, to <build>/motor_environment.
if(TARGET cyxwiz-backend)
    cyxwiz_plugin_folder(motor_environment FOLDER "${CMAKE_CURRENT_SOURCE_DIR}")
else()
    cyxwiz_plugin_folder(motor_environment)
endif()
