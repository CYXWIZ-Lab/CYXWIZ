#pragma once

#include "cyxwiz/audio_crop.h"

#include <algorithm>
#include <cmath>
#include <compare>
#include <filesystem>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace pycyxwiz_bindings::audio_batch {

// Host-only original mono samples. Long compressed files may retain several
// source ranges with the same verified frame count. Each call makes a new
// draw before deciding whether those samples can be reused.
class AudioClipCache {
    using Path = std::filesystem::path;
    using Audio = std::shared_ptr<const cyxwiz::AudioData>;
    struct Stamp {
        uintmax_t size;
        std::filesystem::file_time_type time;

        bool operator==(const Stamp&) const = default;
    };

    using Index = cyxwiz::audio::training::VorbisSeekIndex;
    using Range = cyxwiz::audio::training::SourceRange;
    using Request = cyxwiz::audio::training::CropRequest;
    struct Key {
        Path path;
        int64_t first = 0, count = 0;  // zero count for a complete clip
        auto operator<=>(const Key&) const = default;
    };
    struct Entry {
        Stamp stamp;
        Audio audio;
        int64_t frames;
        std::list<Key>::iterator position;
        std::shared_ptr<const Index> index;
    };

    static Stamp Inspect(const Path& path) {
        std::error_code ec;
        const auto size = std::filesystem::file_size(path, ec);
        if (ec) throw std::invalid_argument("Cannot inspect audio file: " + ec.message());
        const auto time = std::filesystem::last_write_time(path, ec);
        if (ec) throw std::invalid_argument("Cannot check audio file modification time: " + ec.message());
        return {size, time};
    }

    using Entries = std::map<Key, Entry>;
    Entries::iterator Drop(Entries::iterator it) {
        used_ -= it->second.audio->samples.capacity() * sizeof(float);
        order_.erase(it->second.position);
        return entries_.erase(it);
    }

    Audio Hit(const Entry& entry) {
        order_.splice(order_.begin(), order_, entry.position);
        return entry.audio;
    }

    bool Admit(const Path& path, Stamp stamp, const Range& range, const std::shared_ptr<cyxwiz::AudioData>& clip,
               std::shared_ptr<const Index> index = {}) {
        // A spare EOF probe or vector growth must not exclude an exact fit.
        const size_t limit = budget_ / sizeof(float);
        if (clip->samples.size() <= limit && clip->samples.capacity() > limit) clip->samples.shrink_to_fit();
        if (clip->samples.capacity() > limit) return false;
        const Key key{path, range.first, range.count};
        if (entries_.contains(key)) return true;  // duplicate draw in this batch
        const size_t bytes = clip->samples.capacity() * sizeof(float);
        while (used_ > budget_ - bytes || entries_.size() >= 4096) {
            const auto last = entries_.find(order_.back());
            // Do not pin a whole corpus in a batch of small crops.
            if (last->second.audio.use_count() > 1) return false;
            Drop(last);
        }
        order_.push_front(key);
        try {
            // One shared index per recording, bounded even if only a tiny
            // window remains. Limit digests to one byte per retained float.
            if (index && index->blocks.capacity() > clip->samples.size() / sizeof(Index::Digest)) index.reset();
            entries_.emplace(key, Entry{stamp, clip, range.frames, order_.begin(), std::move(index)});
        } catch (...) {
            order_.pop_front();
            throw;
        }
        used_ += bytes;
        return true;
    }

    static void Validate(const cyxwiz::AudioData& clip) {
        if (!clip.valid) throw std::invalid_argument(clip.error_message);
        if (!std::all_of(clip.samples.begin(), clip.samples.end(), [](float v) { return std::isfinite(v); }))
            throw std::invalid_argument("Nonfinite audio in " + clip.filepath);
    }

public:
    struct View {
        Audio audio;
        Range range;
    };

    explicit AudioClipCache(int64_t max_bytes) {
        if (max_bytes < 4 || max_bytes > (int64_t{1} << 32) || static_cast<uint64_t>(max_bytes) > SIZE_MAX)
            throw std::invalid_argument("AudioClipCache max_bytes must be in [4, 4294967296]");
        budget_ = static_cast<size_t>(max_bytes);
    }

    // Empty requests mean a whole file or head crop. Return no views when
    // the caller should use its normal uncached path.
    std::vector<View> Get(const Path& source, const std::vector<Request>& requests) {
        const auto path = std::filesystem::absolute(source);
        const std::lock_guard<std::mutex> lock(mutex_);
        const auto stamp = Inspect(path);
        auto found = entries_.lower_bound(Key{path});
        if (found != entries_.end() && found->first.path == path && !(found->second.stamp == stamp)) {
            do {
                found = Drop(found);
            } while (found != entries_.end() && found->first.path == path);
        }
        const auto rows = std::max<size_t>(1, requests.size());
        const auto limit = static_cast<int64_t>(budget_ / sizeof(float));
        int64_t frames = 0;
        int hz = 0;
        std::shared_ptr<const Index> index;
        if (found != entries_.end() && found->first.path == path) {
            if (!found->second.frames) return std::vector<View>(rows, View{Hit(found->second), {}});
            frames = found->second.frames;
            hz = found->second.audio->sample_rate;
            index = found->second.index;
        } else {
            const auto header = cyxwiz::AudioProcessing::ReadAudioHeader(path);
            if (!header.valid) return {};
            if (header.frames > 0 && header.frames <= limit) {
                // A header is not a memory bound. Probe one extra sample.
                auto clip = std::make_shared<cyxwiz::AudioData>(cyxwiz::AudioProcessing::ReadAudio(path, 0, limit + 1));
                if (static_cast<int64_t>(clip->samples.size()) > limit) return {};
                Validate(*clip);
                if (!(Inspect(path) == stamp)) throw std::invalid_argument("Audio changed during decode: " + clip->filepath);
                if (!Admit(path, stamp, {}, clip)) return {};
                return std::vector<View>(rows, View{clip, {}});
            }
            if (!header.sample_format.empty()) return {};
        }
        if (requests.empty()) return {};

        std::vector<View> views(rows);
        std::vector<size_t> missing;
        std::vector<Request> pending;
        for (size_t i = 0; i < rows; ++i) {
            if (frames) {
                // Different resampling phases can use identical source PCM.
                // Recompute skip for this draw even on a cache hit.
                auto& range = views[i].range;
                range = requests[i].Range(frames, hz);
                const auto it = entries_.find(Key{path, range.first, range.count});
                if (it != entries_.end()) {
                    views[i].audio = Hit(it->second);
                    continue;
                }
            }
            missing.push_back(i);
            pending.push_back(requests[i]);
        }
        if (missing.empty()) return views;

        std::vector<cyxwiz::audio::training::DecodedCrop> decoded;
        if (pending.size() == 1 && frames && !index) {
            auto& item = decoded.emplace_back();
            item.range = views[missing.front()].range;
            item.audio = cyxwiz::AudioProcessing::ReadAudio(path, item.range.first, item.range.count, hz);
        } else {
            decoded = cyxwiz::audio::training::ReadCachedCrops(path, pending, frames, budget_ / 16, index);
        }
        if (!(Inspect(path) == stamp))
            throw std::invalid_argument("Audio changed during decode: " + decoded.front().audio.filepath);
        for (const auto& [range, clip] : decoded) {
            Validate(clip);
            if (static_cast<int64_t>(clip.samples.size()) != range.count || (hz && clip.sample_rate != hz))
                throw std::invalid_argument("Incorrect audio range: " + clip.filepath);
        }
        for (size_t j = 0; j < missing.size(); ++j) {
            auto& [range, data] = decoded[j];
            auto clip = std::make_shared<cyxwiz::AudioData>(std::move(data));
            Admit(path, stamp, range, clip, index);
            views[missing[j]] = {clip, range};
        }
        return views;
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
    std::list<Key> order_;
    Entries entries_;
};

}  // namespace pycyxwiz_bindings::audio_batch
