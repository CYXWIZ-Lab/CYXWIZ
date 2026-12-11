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

// A given time's UTC second; the crash run record formats a stage mark this
// way when it writes, not when the mark is made.
inline std::string TraceUtcSecondStamp(std::time_t second) {
    std::tm tm{};
#ifdef _WIN32
    gmtime_s(&tm, &second);
#else
    gmtime_r(&second, &tm);
#endif
    char text[32] = {};
    std::strftime(text, sizeof(text), "%Y-%m-%dT%H:%M:%SZ", &tm);
    return text;
}

inline std::string TraceUtcSecondStamp(std::chrono::system_clock::time_point time) {
    return TraceUtcSecondStamp(std::chrono::system_clock::to_time_t(time));
}

inline std::string TraceUtcSecondStamp() {
    const std::time_t now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    thread_local std::time_t formatted_second = static_cast<std::time_t>(-1);
    thread_local std::string formatted;
    if (now != formatted_second) {
        formatted = TraceUtcSecondStamp(now);
        formatted_second = now;
    }
    return formatted;
}

inline std::string TraceThreadIdText(std::thread::id id) {
    std::ostringstream out;
    out << id;
    return out.str();
}

inline std::string TraceThreadIdText() {
    thread_local const std::string id = TraceThreadIdText(std::this_thread::get_id());
    return id;
}

}  // namespace cyxwiz
