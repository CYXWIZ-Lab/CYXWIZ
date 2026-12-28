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
// in manifest order. Keep a single packed vector so pieces wrap on device.
class AudioRecordings {
public:
    AudioRecordings(const std::vector<std::filesystem::path>& paths, int rate, bool rooms)
        : rate_(rate), rooms_(rooms), backend_(af::getActiveBackend()), device_(af::getDevice()) {
        if (rate <= 0 || paths.empty() || paths.size() > kRecordingLimit)
            throw std::invalid_argument("Supply recordings and a positive destination rate");
        // Size the packed bank first. Reject oversized recordings before a
        // full decode or upload. Only one file needs temporary device space.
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
            total += n;
        }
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

    dsp::RecordingPiece Pick(float choice, float start) const {
        auto piece = items_[dsp::training::PositionOf(choice, static_cast<int64_t>(items_.size()))];
        piece.start = dsp::training::PositionOf(start, piece.length);
        return piece;
    }

    af::array Pieces(const std::vector<dsp::RecordingPiece>& pieces, dim_t samples) const {
        return dsp::RecordingPieces(samples_, pieces, samples);
    }

    af::array Responses(const std::vector<dsp::RecordingPiece>& pieces) const {
        int64_t taps = 1;
        for (const auto& p : pieces) taps = std::max(taps, p.length);
        if (taps > std::numeric_limits<int32_t>::max() / static_cast<int64_t>(pieces.size()))
            throw std::overflow_error("Room batch exceeds the device index limit");
        if (pieces.size() == 1) return samples_(Range(pieces.front()));
        auto responses = af::constant(0, taps, pieces.size(), f32);
        for (size_t i = 0; i < pieces.size(); ++i) {
            const auto& p = pieces[i];
            if (p.length) responses(af::seq(0, static_cast<double>(p.length - 1)), static_cast<int>(i)) = samples_(Range(p));
        }
        return responses;
    }

private:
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
            std::vector<dsp::RecordingPiece> pieces;
            for (const auto& d : draws)
                pieces.push_back(d.echo ? o.room_bank->Pick(d.room, 0) : dsp::RecordingPiece{});
            responses = o.room_bank->Responses(pieces);
        }
        out = dsp::AddRoomEcho(out, responses, lengths);
    }
    if (noise) {
        std::vector<float> snr;
        std::vector<dsp::RecordingPiece> pieces;
        for (const auto& d : draws) {
            snr.push_back(d.recorded_snr_db);
            pieces.push_back(o.noise_bank->Pick(d.recording, d.start));
        }
        out = dsp::AddNoise(out, o.noise_bank->Pieces(pieces, out.dims(0)), af::array(count, snr.data()), lengths);
    }
    return out;
}

}  // namespace pycyxwiz_bindings::audio_batch
