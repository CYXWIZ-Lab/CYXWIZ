#pragma once

// Counts what is checked and says what failed, with its place. A test goes on
// after a failure, so that one run shows them all.

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace checks {

inline uint64_t g_done = 0;
inline uint64_t g_failed = 0;
// What this run could not test, said again in its last line: a run without a
// failure must not read as if everything had been looked at.
inline std::vector<std::string> g_not_tested;

inline void NotTested(const std::string& what) {
    g_not_tested.push_back(what);
    std::printf("NOT TESTED HERE: %s\n", what.c_str());
    std::fflush(stdout);
}

inline bool Check(bool good, const char* what, const std::string& more, const char* file, int line) {
    ++g_done;
    if (!good) {
        ++g_failed;
        std::printf("FAILED %s:%d: %s%s%s\n", file, line, what, more.empty() ? "" : " -- ", more.c_str());
        std::fflush(stdout);
    }
    return good;
}

}  // namespace checks

#define CHECK(condition) ::checks::Check((condition), #condition, {}, __FILE__, __LINE__)
// `more`: words that help to see why, a std::string
#define CHECK_SAYING(condition, more) ::checks::Check((condition), #condition, (more), __FILE__, __LINE__)
