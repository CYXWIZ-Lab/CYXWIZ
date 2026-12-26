# x64-windows for a new Release build tree of build.bat: vcpkg's own triplet
# (vcpkg/triplets/x64-windows.cmake) with the release libraries only. vcpkg
# builds each library twice otherwise, and a Release tree never uses the debug
# ones (gRPC's alone take 16 GB while they build). build.bat --debug has its
# own tree, which gets both. The name stays x64-windows, so paths under
# vcpkg_installed do not change.
set(VCPKG_TARGET_ARCHITECTURE x64)
set(VCPKG_CRT_LINKAGE dynamic)
set(VCPKG_LIBRARY_LINKAGE dynamic)
set(VCPKG_BUILD_TYPE release)
