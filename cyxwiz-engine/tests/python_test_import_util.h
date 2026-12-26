#pragma once
// The pycyxwiz of this build for a test's own interpreter: on sys.path, and on
// Windows, where a module's DLLs come only from folders named to Python, with
// the folders that hold them.

#include <pybind11/embed.h>

#include <cstdlib>
#include <filesystem>
#include <string>

namespace cyxwiz::test {

inline void AddBuiltPycyxwiz(const std::filesystem::path& exe_dir, const std::filesystem::path& pycyxwiz_dir) {
    const pybind11::object path = pybind11::module_::import("sys").attr("path");
    path.attr("insert")(0, exe_dir.string());
    path.attr("insert")(0, pycyxwiz_dir.string());
#ifdef _WIN32
    const pybind11::module_ os = pybind11::module_::import("os");
    const auto add = [&](const std::filesystem::path& dir) {
        if (std::filesystem::is_directory(dir)) os.attr("add_dll_directory")(dir.string());
    };
    add(exe_dir);
    add(R"(C:\Program Files\ArrayFire\v3\lib)");
    if (const char* cuda = std::getenv("CUDA_PATH")) add(std::filesystem::path(cuda) / "bin");
#endif
}

}  // namespace cyxwiz::test
