# x64-linux for a new Release build tree of build.sh: the folder above's
# triplet with the release libraries only (see x64-windows.cmake here).
include("${CMAKE_CURRENT_LIST_DIR}/../x64-linux.cmake")
set(VCPKG_BUILD_TYPE release)
# vcpkg hashes this file only: a change of the included one rebuilds too.
list(APPEND VCPKG_HASH_ADDITIONAL_FILES "${CMAKE_CURRENT_LIST_DIR}/../x64-linux.cmake")
