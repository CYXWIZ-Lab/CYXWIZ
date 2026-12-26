# ArrayFire's Windows installers from 3.10.1 on bring their own fmt.dll and
# spdlog.dll (versions 8 and 1.9), and the Engine ships newer ones under the
# same names. Windows loads the Engine's for ArrayFire too, so the programs
# build and then do not start ("entry point not found", 0xC0000139).

# Stops when the ArrayFire in <root> (the folder with cmake/ and lib/) has them.
function(cyxwiz_refuse_arrayfire_dll_conflict root)
    foreach(library fmt spdlog)
        if(EXISTS "${root}/lib/${library}.dll")
            message(FATAL_ERROR
                "The ArrayFire in ${root} brings its own ${library}.dll, which the Engine has too, in another "
                "version: the Engine would build and then not start. ArrayFire 3.10.1's Windows installers do "
                "this. Uninstall it, install ArrayFire 3.10.0 "
                "(https://arrayfire.gateway.scarf.sh/windows/3.10.0/ArrayFire.exe) and build again; the "
                "libraries vcpkg has built are kept.")
        endif()
    endforeach()
endfunction()

# The same check before project(), where vcpkg builds the libraries for hours:
# looks where the installer puts ArrayFire. cyxwiz-backend checks the one that
# find_package takes.
function(cyxwiz_check_arrayfire_before_libraries)
    set(roots)
    if(ArrayFire_DIR)
        list(APPEND roots "${ArrayFire_DIR}/..")
    else()
        if(DEFINED ENV{ArrayFire_DIR})
            list(APPEND roots "$ENV{ArrayFire_DIR}/..")
        endif()
        if(DEFINED ENV{AF_PATH})
            list(APPEND roots "$ENV{AF_PATH}")
        endif()
        foreach(folder $ENV{PATH})
            if(EXISTS "${folder}/af.dll")
                list(APPEND roots "${folder}/..")
            endif()
        endforeach()
        list(APPEND roots "$ENV{ProgramFiles}/ArrayFire/v3")
    endif()
    foreach(root ${roots})
        get_filename_component(root "${root}" ABSOLUTE)
        if(EXISTS "${root}/cmake/ArrayFireConfig.cmake")
            cyxwiz_refuse_arrayfire_dll_conflict("${root}")
            return()
        endif()
    endforeach()
    message(WARNING "ArrayFire was not found, and the build needs it once the libraries are ready. Install ArrayFire "
        "3.10.0 (https://arrayfire.gateway.scarf.sh/windows/3.10.0/ArrayFire.exe), or pass its cmake folder as "
        "-DArrayFire_DIR=<folder>")
endfunction()
