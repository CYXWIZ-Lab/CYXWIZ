#pragma once

#include "cyxwiz/audio_processing.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>

namespace pycyxwiz_bindings::audio_batch {

// Optional host-side cache of original mono samples. Never retain a crop,
// device array, normalized feature, label or draw. Rows in an active batch
// share the decoded buffer until their single packed upload.
class AudioClipCache {
    using Path = std::filesystem::path;
    using Audio = std::shared_ptr<const cyxwiz::AudioData>;
    struct Stamp {
        uintmax_t size;
        std::filesystem::file_time_type time;

        bool operator==(const Stamp&) const = default;
    };

    struct Entry {
        Stamp stamp;
        Audio audio;
        std::list<Path>::iterator position;
    };

    static Stamp Inspect(const Path& path) {
        std::error_code ec;
        const auto size = std::filesystem::file_size(path, ec);
        if (ec) throw std::invalid_argument("Cannot inspect audio file: " + ec.message());
        const auto time = std::filesystem::last_write_time(path, ec);
        if (ec) throw std::invalid_argument("Cannot check audio file modification time: " + ec.message());
        return {size, time};
    }

    void Drop(const Path& path) {
        auto it = entries_.find(path);
        used_ -= it->second.audio->samples.capacity() * sizeof(float);
        order_.erase(it->second.position);
        entries_.erase(it);
    }

public:
    explicit AudioClipCache(int64_t max_bytes) {
        if (max_bytes < 4 || max_bytes > (int64_t{1} << 32) || static_cast<uint64_t>(max_bytes) > SIZE_MAX)
            throw std::invalid_argument("AudioClipCache max_bytes must be in [4, 4294967296]");
        budget_ = static_cast<size_t>(max_bytes);
    }

    Audio Get(const Path& source) {
        const auto path = std::filesystem::absolute(source);
        const std::lock_guard<std::mutex> lock(mutex_);
        const auto stamp = Inspect(path);
        auto found = entries_.find(path);
        if (found != entries_.end()) {
            if (found->second.stamp == stamp) {
                order_.splice(order_.begin(), order_, found->second.position);
                return found->second.audio;
            }
            Drop(path);
        }

        // Do not trust a header to bound memory. For long recordings use
        // the regular window reader. Cap even the first attempted decode.
        const auto header = cyxwiz::AudioProcessing::ReadAudioHeader(path);
        const auto limit = static_cast<int64_t>(budget_ / sizeof(float));
        if (!header.valid || header.frames <= 0 || header.frames > limit) return {};
        auto clip = std::make_shared<cyxwiz::AudioData>(
            cyxwiz::AudioProcessing::ReadAudio(path, 0, limit + 1));
        if (!clip->valid) throw std::invalid_argument(clip->error_message);
        if (clip->samples.capacity() > budget_ / sizeof(float)) return {};
        if (!(Inspect(path) == stamp))
            throw std::invalid_argument("Audio changed during decode: " + clip->filepath);
        if (!std::all_of(clip->samples.begin(), clip->samples.end(), [](float v) { return std::isfinite(v); }))
            throw std::invalid_argument("Nonfinite audio in " + clip->filepath);

        const size_t bytes = clip->samples.capacity() * sizeof(float);
        while (used_ > budget_ - bytes || entries_.size() >= 4096) {
            // Do not pin a whole corpus in a batch of small crops.
            if (entries_.at(order_.back()).audio.use_count() > 1) return {};
            Drop(order_.back());
        }
        order_.push_front(path);
        try {
            entries_.emplace(path, Entry{stamp, clip, order_.begin()});
        } catch (...) {
            order_.pop_front();
            throw;
        }
        used_ += bytes;
        return clip;
    }

    size_t Bytes() const {
        const std::lock_guard<std::mutex> lock(mutex_);
        return used_;
    }

    void Clear() {
        const std::lock_guard<std::mutex> lock(mutex_);
        entries_.clear();
        order_.clear();
        used_ = 0;
    }

private:
    mutable std::mutex mutex_;
    size_t budget_, used_ = 0;
    std::list<Path> order_;
    std::map<Path, Entry> entries_;
};

}  // namespace pycyxwiz_bindings::audio_batch
