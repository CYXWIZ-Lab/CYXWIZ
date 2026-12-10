#pragma once

// Starting the build's Python in a test that embeds it (pybind11::embed).
//
// The test was built against one Python (CYXWIZ_TEST_PYTHONHOME). Copied to a
// machine without that Python, it used to end in an uncaught exception from
// pybind11 (0xC0000409, or 0xE06D7363 under Intel's crash handler). Now a
// missing Python ends the test as skipped, after the checks that ran without
// Python, and an interpreter that does not start on a Python that is there is
// a failure with CPython's reason.

#include "test_device_switch.h"

#include <pybind11/embed.h>

#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <optional>
#include <string>

namespace cyxwiz::test {

// `failures` counts the checks that failed before Python is needed.
inline void StartBuildPython(std::optional<pybind11::scoped_interpreter>& interpreter,
                             const std::filesystem::path& home, int failures) {
    std::error_code error;
    if (!std::filesystem::is_directory(home, error)) {
        if (failures > 0) {
            std::cout << failures << " check(s) failed; the build's Python is not on this machine ("
                      << home.string() << "), so the checks that need it did not run\n";
            std::exit(EXIT_FAILURE);
        }
        SkipTest("the build's Python is not on this machine (" + home.string() +
                 "); the checks without Python passed");
    }
#ifdef _WIN32
    _putenv_s("PYTHONHOME", home.string().c_str());
#else
    setenv("PYTHONHOME", home.string().c_str(), 1);
#endif
    try {
        interpreter.emplace();
    } catch (const std::exception& e) {
        std::cout << "FAIL: Python does not start from " << home.string() << ": " << e.what() << '\n';
        std::exit(EXIT_FAILURE);
    }
}

}  // namespace cyxwiz::test
