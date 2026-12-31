#pragma once

// The small waves of the recordings a Samples widget shows. Read by a task,
// never by the caller: from the loaded set's sound index, which has them
// (sound_index.h), else from the file. A page's waves come one by one; the
// ones shown last are kept, at most kKept.

#include "../sound_index.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cyxwiz::dashboard {

// Hands each of `files` (UTF-8 paths) and what it holds to `found`, from
// `index` when the set has the file (may be null). A file that is not there or
// cannot be read says so in SoundFacts::error. Stops when `stopped`.
void ReadWaves(const std::vector<std::string>& files, const SoundIndex* index, const std::function<bool()>& stopped,
               const std::function<void(const std::string& file, const SoundFacts& facts)>& found);

// UI thread only.
class SampleWaves {
public:
    static constexpr size_t kKept = 256;

    ~SampleWaves() { Stop(); }

    // `files` are shown now: those not kept are read, in place of the ones
    // still being read. `index`: of the loaded set they are of; may be null.
    void Show(const std::vector<std::string>& files, std::shared_ptr<const SoundIndex> index);
    // Once a frame: what was read since.
    void Take();
    // Null: not read yet.
    const SoundFacts* Find(const std::string& file);
    void Forget();  // all of it, so a file is read again
    size_t Kept() const { return kept_.size(); }

private:
    struct Found {
        std::mutex mutex;
        std::vector<std::pair<std::string, SoundFacts>> files;
    };
    void Stop();

    using Order = std::list<std::pair<std::string, SoundFacts>>;  // the last shown first
    Order order_;
    std::unordered_map<std::string, Order::iterator> kept_;
    std::shared_ptr<Found> found_;  // the running task's
    uint64_t task_ = 0;
};

}  // namespace cyxwiz::dashboard
