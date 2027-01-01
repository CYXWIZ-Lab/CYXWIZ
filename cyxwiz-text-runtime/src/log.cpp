#include "log.h"

#include "ggml.h"

#include <atomic>
#include <cstdio>
#include <cstring>
#include <thread>

namespace cyxwiz::text_runtime {

namespace {

// The function and its user pointer change together. A spin lock held for a few
// copies, never while the caller's function runs: that one may set a log.
class LogTarget {
public:
    void Set(cyxwiz_text_runtime_log log, void* user) {
        Lock();
        log_ = log;
        user_ = user;
        Unlock();
    }

    void Get(cyxwiz_text_runtime_log& log, void*& user) {
        Lock();
        log = log_;
        user = user_;
        Unlock();
    }

    // The last error the library told while no log was set. It says what went
    // wrong there, and right after that ends the program with no more than a
    // place in its source. One buffer for all threads, made when the file is
    // loaded: one for each thread would be taken from the system at its first
    // use, which may be the moment there is no memory left.
    void KeepError(const char* text) {
        Lock();
        std::snprintf(last_error_, sizeof(last_error_), "%s", text);
        Unlock();
    }
    void CopyError(char (&text)[256]) {
        Lock();
        std::memcpy(text, last_error_, sizeof(last_error_));
        Unlock();
    }

private:
    void Lock() {
        while (locked_.exchange(true, std::memory_order_acquire)) std::this_thread::yield();
    }
    void Unlock() { locked_.store(false, std::memory_order_release); }

    std::atomic<bool> locked_{false};
    cyxwiz_text_runtime_log log_ = nullptr;
    void* user_ = nullptr;
    char last_error_[256] = "";
};

LogTarget g_target;

bool HasLog() {
    cyxwiz_text_runtime_log log = nullptr;
    void* user = nullptr;
    g_target.Get(log, user);
    return log != nullptr;
}

void LibraryMessage(ggml_log_level level, const char* text, void*) {
    if (level == GGML_LOG_LEVEL_ERROR && !HasLog()) g_target.KeepError(text);
    switch (level) {
        case GGML_LOG_LEVEL_INFO: Log(LogLevel::Note, text); break;
        case GGML_LOG_LEVEL_WARN: Log(LogLevel::Warning, text); break;
        case GGML_LOG_LEVEL_ERROR: Log(LogLevel::Error, text); break;
        default: Log(LogLevel::Detail, text); break;
    }
}

// The library is about to end the program: when it gets no thread or not the few
// bytes it asks for, or meets a mistake. This stands in place of its own
// message, so without a log the words must be written here.
void LibraryEnds(const char* message) {
    if (HasLog()) {
        Log(LogLevel::Error, message);
        return;
    }
    char last_error[256] = "";
    g_target.CopyError(last_error);
    std::fprintf(stderr, "The library that computes for the text runtime cannot go on and ends this program.\n%s%s\n", last_error, message);
    std::fflush(stderr);
}

}  // namespace

void SetLog(cyxwiz_text_runtime_log log, void* user) { g_target.Set(log, user); }

void Log(LogLevel level, const char* text) {
    cyxwiz_text_runtime_log log = nullptr;
    void* user = nullptr;
    g_target.Get(log, user);
    if (log != nullptr) log(static_cast<int>(level), text, user);
}

void TakeLibraryMessages() {
    static const bool taken = [] {
        ggml_log_set(LibraryMessage, nullptr);
        ggml_set_abort_callback(LibraryEnds);
        return true;
    }();
    (void)taken;
}

}  // namespace cyxwiz::text_runtime
