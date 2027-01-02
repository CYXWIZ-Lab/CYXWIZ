#pragma once

#include <atomic>
#include <cstdint>

namespace cyxwiz {

// A debugger tab may miss a whole run. Invalidate cached lists after a
// successful publication, independently of the live training trace. Each
// reader remembers its own revision. Other processes still use Refresh.
class SavedRunRevision {
public:
    static std::uint64_t Current() { return revision_.load(std::memory_order_acquire); }
    static void Published() { revision_.fetch_add(1, std::memory_order_release); }

private:
    inline static std::atomic<std::uint64_t> revision_{0};
};

} // namespace cyxwiz
