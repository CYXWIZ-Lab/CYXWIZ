// own_programs.h - the programs that work for this node beside it: those that train its
// jobs. What they use of this computer is the node's use, and its limits are theirs too.
#pragma once

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <vector>

namespace cyxwiz::servernode::core {

namespace own_programs_detail {
inline std::mutex mutex;
inline std::vector<std::uint32_t> ids;
}  // namespace own_programs_detail

// Held while one starts, until it is on the list, and while a limit of the node's programs
// changes: one that starts meanwhile would keep the old limit.
inline std::mutex& OwnProgramsChange() {
    static std::mutex mutex;
    return mutex;
}

inline std::vector<std::uint32_t> OwnPrograms() {
    std::lock_guard<std::mutex> lock(own_programs_detail::mutex);
    return own_programs_detail::ids;
}

// One of them, by its process id, for as long as this lives
class OwnProgram {
public:
    explicit OwnProgram(std::uint32_t id) : id_(id) {
        std::lock_guard<std::mutex> lock(own_programs_detail::mutex);
        own_programs_detail::ids.push_back(id_);
    }
    ~OwnProgram() {
        std::lock_guard<std::mutex> lock(own_programs_detail::mutex);
        auto& ids = own_programs_detail::ids;
        ids.erase(std::find(ids.begin(), ids.end(), id_));
    }
    OwnProgram(const OwnProgram&) = delete;
    OwnProgram& operator=(const OwnProgram&) = delete;

private:
    std::uint32_t id_;
};

}  // namespace cyxwiz::servernode::core
