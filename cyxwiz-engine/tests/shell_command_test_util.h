#pragma once

// A command line a test runs through the system's shell. Every argument that
// can hold a space is quoted by the caller.

#include <cstdlib>
#include <string>

namespace cyxwiz::test {

inline int RunShellCommand(const std::string& command) {
#ifdef _WIN32
    // cmd /c takes the outer pair of quotes away.
    return std::system(("\"" + command + "\"").c_str());
#else
    return std::system(command.c_str());
#endif
}

}  // namespace cyxwiz::test
