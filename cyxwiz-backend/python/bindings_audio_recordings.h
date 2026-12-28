#pragma once

#include "cyxwiz/audio_processing.h"
#include "cyxwiz/audio_training_draws.h"

#include <arrayfire.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <vector>

namespace pycyxwiz_bindings::audio_batch {
namespace py = pybind11;
namespace dsp = cyxwiz::audio;

template <class T>
void Read(py::dict& opts, const char* name, T& value) {
    if (opts.contains(name)) value = opts.attr("pop")(name).cast<T>();
}

inline constexpr int64_t kRoomLimit = int64_t{1} << 20;
inline constexpr int64_t kRecordingLimit = int64_t{1} << 30;

// Immutable, scoped to one device and rate. The caller supplies usable files
// in manifest order. Store one device vector or index files for on-demand reads.
class AudioRecordings {
public:
    AudioRecordings(const std::vector<std::filesystem::path>& paths, int rate, bool rooms,
                    const std::string& storage)
        : rate_(rate), rooms_(rooms), backend_(af::getActiveBackend()), device_(af::getDevice()) {
        if (rate <= 0 || paths.empty() || paths.size() > kRecordingLimit)
            throw std::invalid_argument("Supply recordings and a positive destination rate");
        if (storage != "device" && storage != "stream")
            throw std::invalid_argument("Recording storage must be 'device' or 'stream'");
        const bool stream = storage == "stream";
        // Validate lengths before allocating. A streamed bank has no
        // contiguous device allocation, so its limit applies per file.
        int64_t total = 0;
        for (size_t i = 0; i < paths.size(); ++i) {
            auto header = cyxwiz::AudioProcessing::ReadAudioHeader(paths[i]);
            if (!header.valid)
                throw std::invalid_argument("Recording " + std::to_string(i) + ": " + header.error_message);
            if (auto reason = dsp::ValidateResample(header.sample_rate, rate); !reason.empty())
                throw std::invalid_argument(reason);
            if (header.frames < 0 || header.sample_format.empty()) {
                const auto facts = cyxwiz::AudioProcessing::CheckAudio(paths[i]);
                if (!facts.valid)
                    throw std::invalid_argument("Recording " + std::to_string(i) + ": " + facts.error_message);
                header.frames = facts.frames;
            }
            if (header.frames <= 0 || header.frames > std::numeric_limits<int32_t>::max())
                throw std::invalid_argument("Recording " + std::to_string(i) + " is empty or too long");
            const auto n = dsp::ResampledLength(header.frames, header.sample_rate, rate);
            if (n < 1 || n > kRecordingLimit - total || (rooms && n > kRoomLimit))
                throw std::invalid_argument("Recording " + std::to_string(i) + " exceeds the room or bank sample limit");
            items_.push_back({total, n, 0});
            if (stream) {
                const auto path = std::filesystem::absolute(paths[i]);
                files_.push_back({path, header.sample_rate, header.frames, std::filesystem::file_size(path),
                                  std::filesystem::last_write_time(path)});
            } else {
                total += n;
            }
        }
        if (stream) return;
        if (paths.size() > 1) samples_ = af::array(static_cast<dim_t>(total), f32);
        for (size_t i = 0; i < paths.size(); ++i) {
            auto x = cyxwiz::AudioProcessing::ReadAudio(paths[i], 0, items_[i].length + 1, rate);
            if (!x.valid || x.samples.empty())
                throw std::invalid_argument("Cannot load recording " + x.filepath + ": " + x.error_message);
            if (x.samples.size() > std::numeric_limits<int32_t>::max() ||
                !dsp::ValidateResample(x.sample_rate, rate).empty() ||
                dsp::ResampledLength(x.samples.size(), x.sample_rate, rate) != items_[i].length)
                throw std::invalid_argument("Recording length changed while loading: " + x.filepath);
            if (!std::all_of(x.samples.begin(), x.samples.end(), [](float v) { return std::isfinite(v); }))
                throw std::invalid_argument("Nonfinite recording: " + x.filepath);
            af::array sound(x.samples.size(), x.samples.data());
            if (rate != x.sample_rate) sound = dsp::Resample(sound, x.sample_rate, rate);
            sound.eval();
            if (paths.size() == 1) samples_ = std::move(sound);
            else samples_(Range(items_[i])) = sound;
        }
    }

    void Check(int rate, bool rooms) const {
        if (rooms != rooms_ || rate_ != rate || backend_ != af::getActiveBackend() || device_ != af::getDevice())
            throw std::invalid_argument("Reload the recordings for this pin, sample rate and active device");
    }

    // In stream mode a selection identifies its file by index. Convert to
    // device offsets only at the boundary with RecordingPieces.
    struct Selection {
        size_t index = 0;
        int64_t start = 0;
        bool active = false;
    };

    Selection Pick(float choice, float start) const {
        const auto index = static_cast<size_t>(dsp::training::PositionOf(choice, static_cast<int64_t>(items_.size())));
        return {index, dsp::training::PositionOf(start, items_[index].length), true};
    }

    af::array Pieces(const std::vector<Selection>& picks, dim_t samples) const {
        if (samples < 1 || samples > kRecordingLimit)
            throw std::invalid_argument("Recorded noise length exceeds the device index limit");
        if (files_.empty()) {
            std::vector<dsp::RecordingPiece> pieces;
            pieces.reserve(picks.size());
            for (const auto& pick : picks)
                pieces.push_back({items_[pick.index].first, items_[pick.index].length, pick.start});
            return dsp::RecordingPieces(samples_, pieces, samples);
        }
        std::map<size_t, af::array> short_clips;
        af::array out = af::constant(0, samples, picks.size(), f32);
        for (size_t i = 0; i < picks.size(); ++i) {
            const auto& pick = picks[i];
            if (!pick.active) continue;
            const auto length = items_[pick.index].length;
            af::array clip;
            if (length <= samples) {
                // A draw can wrap through a short clip thousands of times.
                const auto& whole = Whole(pick.index, short_clips);
                clip = dsp::RecordingPieces(whole, {{0, length, pick.start}}, samples);
            } else {
                const auto tail = std::min<int64_t>(samples, length - pick.start);
                clip = Window(pick.index, pick.start, tail);
                if (tail < samples) clip = af::join(0, clip, Window(pick.index, 0, samples - tail));
            }
            out(af::span, static_cast<int>(i)) = clip;
        }
        return out;
    }

    af::array Responses(const std::vector<Selection>& picks) const {
        int64_t taps = 1;
        for (const auto& p : picks)
            if (p.active) taps = std::max(taps, items_[p.index].length);
        if (taps > std::numeric_limits<int32_t>::max() / static_cast<int64_t>(picks.size()))
            throw std::overflow_error("Room batch exceeds the device index limit");
        std::map<size_t, af::array> rooms;
        if (picks.size() == 1) return Whole(picks.front().index, rooms);
        auto responses = af::constant(0, taps, picks.size(), f32);
        for (size_t i = 0; i < picks.size(); ++i) {
            if (!picks[i].active) continue;
            const auto index = picks[i].index;
            responses(af::seq(0, static_cast<double>(items_[index].length - 1)), static_cast<int>(i)) =
                Whole(index, rooms);
        }
        return responses;
    }

private:
    struct File {
        std::filesystem::path path;
        int rate;
        int64_t frames;
        uintmax_t bytes;
        std::filesystem::file_time_type modified;

        void Check() const {
            std::error_code ec;
            if (std::filesystem::file_size(path, ec) != bytes || ec ||
                std::filesystem::last_write_time(path, ec) != modified || ec)
                throw std::invalid_argument("Recording unavailable or changed. Reload the bank: " + path.string());
        }
    };

    // Keep the global resampling phase and the filter's context on both
    // sides. No sample outside the selected interval enters the mix.
    af::array Window(size_t index, int64_t first, int64_t count) const {
        const auto& file = files_[index];
        file.Check();
        const auto window = dsp::ResampleWindowOf(first, file.rate, rate_);
        const auto wanted = window.skip + count;
        const auto frames = std::min(file.frames - window.input_first,
                                     dsp::ResampleInputLength(wanted, file.rate, rate_));
        auto x = cyxwiz::AudioProcessing::ReadAudio(file.path, window.input_first, wanted, rate_);
        if (!x.valid || x.sample_rate != file.rate || static_cast<int64_t>(x.samples.size()) != frames ||
            dsp::ResampledLength(frames, file.rate, rate_) < wanted)
            throw std::invalid_argument("Cannot read recording window: " + x.filepath + " " + x.error_message);
        file.Check();
        if (!std::all_of(x.samples.begin(), x.samples.end(), [](float v) { return std::isfinite(v); }))
            throw std::invalid_argument("Nonfinite recording: " + x.filepath);
        af::array sound(x.samples.size(), x.samples.data());
        if (file.rate != rate_) sound = dsp::Resample(sound, file.rate, rate_);
        if (window.skip == 0 && sound.dims(0) == count) return sound;
        return sound(af::seq(static_cast<double>(window.skip), static_cast<double>(wanted - 1)));
    }

    af::array Whole(size_t index, std::map<size_t, af::array>& cache) const {
        if (files_.empty()) return samples_(Range(items_[index]));
        auto [it, inserted] = cache.try_emplace(index);
        if (inserted) it->second = Window(index, 0, items_[index].length);
        return it->second;
    }

    std::vector<File> files_;
    static af::seq Range(const dsp::RecordingPiece& p) {
        return af::seq(static_cast<double>(p.first), static_cast<double>(p.first + p.length - 1));
    }

    int rate_;
    bool rooms_;
    af::Backend backend_;
    int device_;
    af::array samples_;
    std::vector<dsp::RecordingPiece> items_;
};

struct SourceOptions {
    std::shared_ptr<AudioRecordings> noise_bank, room_bank;
    float recorded_noise_probability = 0, recorded_snr_min_db = 5, recorded_snr_max_db = 25;
    float room_probability = 0, echo_min_s = 0.2f, echo_max_s = 0.8f, direct_min_db = 0, direct_max_db = 12;
    std::string rooms = "recorded";
    int rate = 0;
    int64_t taps = 0;

    void Parse(py::dict& opts, int sample_rate) {
        rate = sample_rate;
        Read(opts, "noise_bank", noise_bank);
        Read(opts, "room_bank", room_bank);
        Read(opts, "recorded_noise_probability", recorded_noise_probability);
        Read(opts, "recorded_snr_min_db", recorded_snr_min_db);
        Read(opts, "recorded_snr_max_db", recorded_snr_max_db);
        Read(opts, "rooms", rooms);
        Read(opts, "room_probability", room_probability);
        Read(opts, "echo_min_s", echo_min_s);
        Read(opts, "echo_max_s", echo_max_s);
        Read(opts, "direct_min_db", direct_min_db);
        Read(opts, "direct_max_db", direct_max_db);
        if (rooms != "recorded" && rooms != "made") throw std::invalid_argument("Use recorded or made rooms");
        if (room_bank && rooms == "made") throw std::invalid_argument("Made rooms do not use room_bank");
        if (noise_bank) noise_bank->Check(rate, false);
        if (room_bank) room_bank->Check(rate, true);
        if (recorded_noise_probability > 0 && !noise_bank) throw std::invalid_argument("Supply noise_bank");
        if (room_probability > 0 && rooms == "recorded" && !room_bank) throw std::invalid_argument("Supply room_bank");
        if (!(recorded_snr_min_db <= recorded_snr_max_db && dsp::training::ValidDbFactor(-recorded_snr_min_db) &&
              dsp::training::ValidDbFactor(-recorded_snr_max_db)))
            throw std::invalid_argument("Invalid recorded noise SNR range");
        if (!(echo_min_s > 0 && echo_min_s <= echo_max_s && echo_max_s <= 10 &&
              direct_min_db >= dsp::kMinDirectToEchoDb && direct_min_db <= direct_max_db && std::isfinite(direct_max_db)))
            throw std::invalid_argument("Invalid echo duration or direct-to-echo ratio");
        if (room_probability > 0 && rooms == "made") {
            taps = static_cast<int64_t>(std::ceil(static_cast<double>(echo_max_s) * rate)) + 1;
            if (taps > kRoomLimit) throw std::invalid_argument("Made room exceeds the room sample limit");
        }
    }
};

struct SourceDraw {
    float recorded_snr_db = std::numeric_limits<float>::infinity(), recording = 0, start = 0;
    bool echo = false;
    float room = 0, echo_s = 0, direct_db = 0;
    uint64_t room_key = 0;
};

// Studio order is gain, room, recorded noise, then generated noise. Each
// group here has the same real length. Short clips are padded only later.
template <class Options>
af::array ApplySources(af::array out, const Options& o, const std::vector<size_t>& rows, const af::array& lengths) {
    const auto count = static_cast<dim_t>(rows.size());
    std::vector<SourceDraw> draws(rows.size());
    bool echo = false, noise = false;
    for (size_t i = 0; i < rows.size(); ++i) {
        dsp::training::DrawSources(o, dsp::training::Key(o.round, o.Row(rows[i])), bool(o.noise_bank),
                                   o.room_probability > 0, o.rooms == "made", draws[i]);
        echo |= draws[i].echo;
        noise |= std::isfinite(draws[i].recorded_snr_db);
    }
    if (echo) {
        af::array responses;
        if (o.rooms == "made") {
            if (o.taps > std::numeric_limits<int32_t>::max() / count)
                throw std::overflow_error("Made room batch exceeds the device index limit");
            std::vector<dsp::MadeRoom> rooms;
            for (const auto& d : draws)
                rooms.push_back(d.echo ? dsp::MadeRoom{d.echo_s, d.direct_db, d.room_key}
                                       : dsp::MadeRoom{o.echo_max_s, std::numeric_limits<float>::infinity(), 0});
            responses = dsp::MakeRoomResponses(o.taps, o.rate, rooms);
        } else {
            std::vector<AudioRecordings::Selection> pieces;
            for (const auto& d : draws)
                pieces.push_back(d.echo ? o.room_bank->Pick(d.room, 0) : AudioRecordings::Selection{});
            responses = o.room_bank->Responses(pieces);
        }
        out = dsp::AddRoomEcho(out, responses, lengths);
    }
    if (noise) {
        std::vector<float> snr;
        std::vector<AudioRecordings::Selection> pieces;
        for (const auto& d : draws) {
            snr.push_back(d.recorded_snr_db);
            pieces.push_back(std::isfinite(d.recorded_snr_db) ? o.noise_bank->Pick(d.recording, d.start)
                                                              : AudioRecordings::Selection{});
        }
        out = dsp::AddNoise(out, o.noise_bank->Pieces(pieces, out.dims(0)), af::array(count, snr.data()), lengths);
    }
    return out;
}

}  // namespace pycyxwiz_bindings::audio_batch
