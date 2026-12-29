#pragma once

#include "cyxwiz/audio_crop.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>

namespace pycyxwiz_bindings::audio_batch {

// Host-only original mono samples. Long compressed files may retain a
// single source range and verified frame count. Each call makes a new
// draw before deciding whether those samples can be reused.
class AudioClipCache {
    using Path = std::filesystem::path;
    using Audio = std::shared_ptr<const cyxwiz::AudioData>;
    struct Stamp {
        uintmax_t size;
        std::filesystem::file_time_type time;

        bool operator==(const Stamp&) const = default;
    };

    using Range = cyxwiz::audio::training::SourceRange;
    struct Entry {
        Stamp stamp;
        Audio audio;
        Range range;  // zero frames for a complete clip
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

    Audio Get(const Path& source, const cyxwiz::audio::training::CropRequest* crop, Range& range) {
        const auto path = std::filesystem::absolute(source);
        const std::lock_guard<std::mutex> lock(mutex_);
        const auto stamp = Inspect(path);
        auto found = entries_.find(path);
        range = {};
        int previous_rate = 0;
        if (found != entries_.end()) {
            const auto& entry = found->second;
            if (entry.stamp == stamp) {
                if (entry.range.frames) {
                    if (!crop) return {};
                    previous_rate = entry.audio->sample_rate;
                    range = crop->Range(entry.range.frames, previous_rate);
                }
                if (range.first == entry.range.first && range.count == entry.range.count) {
                    order_.splice(order_.begin(), order_, entry.position);
                    return entry.audio;
                }
                // A previous row still uses this range. Avoid retaining a
                // series of different crops of the same file in the cache.
                if (entry.audio.use_count() > 1) {
                    range = {};
                    return {};
                }
            }
            Drop(path);
        }

        const auto limit = static_cast<int64_t>(budget_ / sizeof(float));
        auto clip = std::make_shared<cyxwiz::AudioData>();
        if (previous_rate) {
            // Same file, new draw. We already verified the frame count.
            *clip = cyxwiz::AudioProcessing::ReadAudio(path, range.first, range.count, previous_rate);
        } else {
            const auto header = cyxwiz::AudioProcessing::ReadAudioHeader(path);
            if (!header.valid) return {};
            if (header.frames <= 0 || header.frames > limit) {
                if (!crop || !header.sample_format.empty()) return {};
                *clip = cyxwiz::audio::training::ReadCrop(path, *crop, range);
            } else {
                // A header is not a memory bound. Request one extra sample
                // to distinguish an underestimated file from a complete one.
                *clip = cyxwiz::AudioProcessing::ReadAudio(path, 0, limit + 1);
                if (static_cast<int64_t>(clip->samples.size()) > limit) return {};
            }
        }
        if (!clip->valid) throw std::invalid_argument(clip->error_message);
        if (range.frames && (static_cast<int64_t>(clip->samples.size()) != range.count ||
                             (previous_rate && clip->sample_rate != previous_rate)))
            throw std::invalid_argument("Incorrect audio range: " + clip->filepath);
        if (!(Inspect(path) == stamp))
            throw std::invalid_argument("Audio changed during decode: " + clip->filepath);
        if (!std::all_of(clip->samples.begin(), clip->samples.end(), [](float v) { return std::isfinite(v); }))
            throw std::invalid_argument("Nonfinite audio in " + clip->filepath);

        // Geometric growth and the extra EOF probe can put capacity above
        // the budget even when the verified samples fit. Compact only
        // on that first tight admission, then charge the actual capacity.
        const size_t sample_limit = budget_ / sizeof(float);
        if (clip->samples.size() <= sample_limit && clip->samples.capacity() > sample_limit)
            clip->samples.shrink_to_fit();
        if (clip->samples.capacity() > sample_limit) return range.frames ? clip : nullptr;
        const size_t bytes = clip->samples.capacity() * sizeof(float);
        while (used_ > budget_ - bytes || entries_.size() >= 4096) {
            // Do not pin a whole corpus in a batch of small crops.
            if (entries_.at(order_.back()).audio.use_count() > 1) return {};
            Drop(order_.back());
        }
        order_.push_front(path);
        try {
            entries_.emplace(path, Entry{stamp, clip, range, order_.begin()});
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
