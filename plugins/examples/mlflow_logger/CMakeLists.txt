cmake_minimum_required(VERSION 3.20)
project(mlflow_logger_plugin LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)

add_library(mlflow_logger SHARED
    mlflow_logger_plugin.cpp
)

# The plugin SDK (headers); this plugin draws, formats its log lines (it logs
# through its plugin context) and reads JSON, so ImGui, fmt and nlohmann_json too
target_link_libraries(mlflow_logger PRIVATE cyxwiz-plugin-sdk CyxWiz::PluginImGui fmt::fmt nlohmann_json::nlohmann_json)

# Output to bin/ subdirectory
set_target_properties(mlflow_logger PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/bin"
    LIBRARY_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_SOURCE_DIR}/bin"
    LIBRARY_OUTPUT_DIRECTORY_DEBUG "${CMAKE_CURRENT_SOURCE_DIR}/bin"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/bin"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_SOURCE_DIR}/bin"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG "${CMAKE_CURRENT_SOURCE_DIR}/bin"
)
