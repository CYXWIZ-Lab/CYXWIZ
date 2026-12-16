# Make DEST hold exactly the files of SOURCE (cmake -DSOURCE=<dir> -DDEST=<dir> -P CyxWizSyncFolder.cmake).
#
# copy_directory never removes a file deleted from the source, so a build tree
# keeps it for good. This removes what the source no longer has and copies only
# changed files: the folder is never empty while a running program reads it.

cmake_minimum_required(VERSION 3.20)

if(NOT IS_DIRECTORY "${SOURCE}")
    message(FATAL_ERROR "CyxWizSyncFolder: no source folder ${SOURCE}")
endif()
if(NOT DEST)
    message(FATAL_ERROR "CyxWizSyncFolder: no DEST given")
endif()

file(GLOB_RECURSE _source_files RELATIVE "${SOURCE}" "${SOURCE}/*")
if(IS_DIRECTORY "${DEST}")
    file(GLOB_RECURSE _dest_files RELATIVE "${DEST}" "${DEST}/*")
    foreach(_file IN LISTS _dest_files)
        if(NOT _file IN_LIST _source_files)
            file(REMOVE "${DEST}/${_file}")
            message(STATUS "Removed ${DEST}/${_file} (no longer in the source)")
        endif()
    endforeach()
endif()
foreach(_file IN LISTS _source_files)
    get_filename_component(_folder "${DEST}/${_file}" DIRECTORY)
    file(MAKE_DIRECTORY "${_folder}")
    execute_process(COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${SOURCE}/${_file}" "${DEST}/${_file}"
                    RESULT_VARIABLE _copied)
    if(NOT _copied EQUAL 0)
        message(FATAL_ERROR "CyxWizSyncFolder: could not copy ${SOURCE}/${_file} to ${DEST}")
    endif()
endforeach()
