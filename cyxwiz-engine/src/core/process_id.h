#pragma once

// This process's id, for names that two Engines running at once must not
// share (a run's scratch folder under the shared temp folder).

#include <cstdint>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace cyxwiz {

inline std::uint64_t ThisProcessId() {
#ifdef _WIN32
    return static_cast<std::uint64_t>(_getpid());
#else
    return static_cast<std::uint64_t>(getpid());
#endif
}

} // namespace cyxwiz
