#pragma once

// The stamps the training trace and the crash run record put on every event:
// the UTC time to the second ("2026-12-10T07:20:21Z") and the calling
// thread's id. A training batch stamps about a dozen events; formatting each
// through a stream cost ~15 us (a tenth of a millisecond per batch, more than
// a small layer), so each thread keeps the current second's text and its own
// id, and formats again only when the second changes.

#include <chrono>
#include <ctime>
#include <sstream>
#include <string>
#include <thread>

namespace cyxwiz {

inline std::string TraceUtcSecondStamp() {
    const std::time_t now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    thread_local std::time_t formatted_second = static_cast<std::time_t>(-1);
    thread_local std::string formatted;
    if (now != formatted_second) {
        std::tm tm{};
#ifdef _WIN32
        gmtime_s(&tm, &now);
#else
        gmtime_r(&now, &tm);
#endif
        char text[32] = {};
        std::strftime(text, sizeof(text), "%Y-%m-%dT%H:%M:%SZ", &tm);
        formatted = text;
        formatted_second = now;
    }
    return formatted;
}

inline std::string TraceThreadIdText() {
    thread_local const std::string id = [] {
        std::ostringstream out;
        out << std::this_thread::get_id();
        return out.str();
    }();
    return id;
}

}  // namespace cyxwiz
