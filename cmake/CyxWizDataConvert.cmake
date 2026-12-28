# Attach the same XLSX / HDF5 adapters to every executable compiling DataConvertService.
# Found here so every directory that includes this file sees the same features.
find_package(Arrow CONFIG REQUIRED)
find_package(OpenXLSX CONFIG QUIET)
find_package(HighFive CONFIG QUIET)
if(TARGET OpenXLSX::OpenXLSX)
    include("${CMAKE_CURRENT_LIST_DIR}/CyxWizLibArchive.cmake")
endif()
# The adapters are compiled once, into cyxwiz-data-convert (made by the first
# call). The features they were built with are public, so every source that
# reads data_convert_formats.h or data_input_formats.h agrees with them.
function(cyxwiz_target_data_convert target_name)
    if(NOT TARGET cyxwiz-data-convert)
        set(_cyxwiz_adapters "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../cyxwiz-engine/src/core")
        add_library(cyxwiz-data-convert STATIC
            "${_cyxwiz_adapters}/excel_table_adapter.cpp"
            "${_cyxwiz_adapters}/hdf5_table_adapter.cpp")
        target_include_directories(cyxwiz-data-convert PUBLIC
            "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../cyxwiz-engine/src")
        target_link_libraries(cyxwiz-data-convert PUBLIC Arrow::arrow_shared)
        set_target_properties(cyxwiz-data-convert PROPERTIES CXX_STANDARD 20)
        if(WIN32)
            target_compile_definitions(cyxwiz-data-convert PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
        endif()
        if(TARGET OpenXLSX::OpenXLSX)
            target_sources(cyxwiz-data-convert PRIVATE "${_cyxwiz_adapters}/xlsx_archive_guard.cpp")
            target_link_libraries(cyxwiz-data-convert PUBLIC OpenXLSX::OpenXLSX LibArchive::LibArchive)
            target_compile_definitions(cyxwiz-data-convert PUBLIC CYXWIZ_HAS_XLSX)
        endif()
        if(HighFive_FOUND)
            target_link_libraries(cyxwiz-data-convert PUBLIC HighFive)
            target_compile_definitions(cyxwiz-data-convert PUBLIC CYXWIZ_HAS_HDF5)
        endif()
    endif()
    target_link_libraries(${target_name} PUBLIC cyxwiz-data-convert)
endfunction()
