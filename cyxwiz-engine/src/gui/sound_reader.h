#pragma once

// Reads a recording's first minute for the screen (core/clip_preview.h) on a
// worker: the Asset Browser's clip, a window's list of recordings.

#include "../core/clip_preview.h"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>

namespace cyxwiz {

class SoundReader {
public:
    SoundReader() = default;
    ~SoundReader() { Forget(); }
    SoundReader(const SoundReader&) = delete;
    SoundReader& operator=(const SoundReader&) = delete;

    // Reads `file` in place of what there is. `read` is called on the UI
    // thread when it is there.
    void Read(const std::filesystem::path& file, std::function<void()> read = {});
    void Forget();
    // Null while it is read; it says itself why it could not be.
    const std::shared_ptr<const clip::Sound>& Sound() const { return sound_; }

private:
    std::shared_ptr<int> wanted_;  // the result comes back while it lives
    uint64_t task_ = 0;
    std::shared_ptr<const clip::Sound> sound_;
};

}  // namespace cyxwiz
