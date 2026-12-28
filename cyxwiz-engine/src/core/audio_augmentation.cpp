#include "audio_augmentation.h"
#include "audio_draw_capture.h"

#include "audio_manifest.h"
#include "batch_uploads.h"

#include <cyxwiz/audio_dsp.h>

#include <arrayfire.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>

namespace cyxwiz {

namespace {

// Each draw is uniform number `index` of the clip's stream (audio_dsp.h's
// CounterUniform): the stream's key comes from the epoch's round and the row,
// apart from the Random clip window's draw (audio_clip_policy.cpp), which
// reads CounterHash(round ^ CounterHash(row)).
constexpr uint64_t kAugmentationStream = 0x41554731ull;  // "AUG1"
constexpr uint64_t kNoiseStream = 0x4E4F495345ull;       // "NOISE"
constexpr uint64_t kRoomStream = 0x524F4F4D31ull;        // "ROOM1"
constexpr uint64_t kGainApplies = 0, kGainValue = 1, kNoiseApplies = 2, kNoiseValue = 3, kFrequencyApplies = 4,
                   kTimeApplies = 5, kRecordedApplies = 6, kRecordedValue = 7, kRecording = 8, kRecordingStart = 9,
                   kRoomApplies = 10, kRoomChoice = 11, kRoomRatio = 12;
constexpr uint64_t kFrequencyMasks = 16;   // mask m: 16 + 2m (width), 17 + 2m (start)
constexpr uint64_t kTimeMasks = 1024;      // mask m: 1024 + 2m, 1025 + 2m

float Between(float low, float high, float u) { return low + (high - low) * u; }

// Position floor(u x count) of `count`, u in [0, 1).
int64_t PositionOf(float u, int64_t count) {
    return std::clamp<int64_t>(static_cast<int64_t>(static_cast<double>(u) * static_cast<double>(count)), 0, count - 1);
}

int64_t MadeRoomTaps(const AudioAugmentationSpec& spec, int sample_rate) {
    return static_cast<int64_t>(std::ceil(static_cast<double>(spec.echo_max_s) * sample_rate)) + 1;
}

const AudioAugmentationSource& SourceOf(const std::shared_ptr<AudioAugmentationSource>& source, const char* what) {
    if (!source || source->Count() == 0)
        throw std::runtime_error(std::string("the Audio Augmentation's ") + what + " recordings were not loaded for this run");
    return *source;
}

// Up to `count` masks of up to `param` positions in `size`, as
// mask_along_axis draws them; empty ones are left out.
void DrawSpans(uint64_t key, uint64_t first_index, int count, int param, int64_t size,
               std::vector<std::pair<int64_t, int64_t>>& spans) {
    if (size <= 0) return;
    const int widest = static_cast<int>(std::min<int64_t>(param, size));  // inside the axis (a clip's own frames)
    for (int m = 0; m < count; ++m) {
        const uint64_t at = first_index + 2 * static_cast<uint64_t>(m);
        const audio::MaskSpan span =
            audio::MaskSpanOf(audio::CounterUniform(key, at), audio::CounterUniform(key, at + 1), widest, size);
        if (span.end > span.first) spans.emplace_back(span.first, span.end);
    }
}

}  // namespace

std::string RoomRecordingsRefusal(const AudioManifest& rooms, int sample_rate) {
    for (const size_t row : rooms.UsableRows()) {
        const double seconds = rooms.rows[row].Seconds();
        if (seconds * sample_rate <= static_cast<double>(kMaxRoomSamples)) continue;
        return "'" + rooms.rows[row].path + "' is " + std::to_string(std::lround(seconds)) +
               " s long, and a room recording (the echo of one short sound) has at most " +
               std::to_string(kMaxRoomSamples / std::max(1, sample_rate)) + " s at " + std::to_string(sample_rate) + " Hz";
    }
    return {};
}

std::string MadeRoomsRefusal(const AudioAugmentationSpec& spec, int sample_rate) {
    if (!spec.Room() || spec.rooms != AudioRooms::Made || MadeRoomTaps(spec, sample_rate) <= kMaxRoomSamples) return {};
    return "echo_max_s must be at most " + std::to_string(kMaxRoomSamples / std::max(1, sample_rate)) + " at " +
           std::to_string(sample_rate) + " Hz";
}

uint64_t AudioAugmentationKey(uint64_t round, int64_t row) {
    return audio::CounterHash(audio::CounterHash(round ^ kAugmentationStream) ^ static_cast<uint64_t>(row));
}

AudioWaveformDraws DrawAudioWaveform(const AudioAugmentationSpec& spec, uint64_t round, int64_t row) {
    const uint64_t key = AudioAugmentationKey(round, row);
    AudioWaveformDraws draws;
    if (audio::CounterUniform(key, kGainApplies) < spec.gain_probability)
        draws.gain_db = Between(spec.gain_min_db, spec.gain_max_db, audio::CounterUniform(key, kGainValue));
    if (audio::CounterUniform(key, kNoiseApplies) < spec.noise_probability) {
        draws.snr_db = Between(spec.snr_min_db, spec.snr_max_db, audio::CounterUniform(key, kNoiseValue));
        draws.noise_key = audio::CounterHash(key ^ kNoiseStream);
    }
    if (spec.RecordedNoise() && audio::CounterUniform(key, kRecordedApplies) < spec.recorded_noise_probability) {
        draws.recorded_snr_db =
            Between(spec.recorded_snr_min_db, spec.recorded_snr_max_db, audio::CounterUniform(key, kRecordedValue));
        draws.recording = audio::CounterUniform(key, kRecording);
        draws.start = audio::CounterUniform(key, kRecordingStart);
    }
    if (spec.Room() && audio::CounterUniform(key, kRoomApplies) < spec.room_probability) {
        draws.echo = true;
        draws.room = audio::CounterUniform(key, kRoomChoice);
        if (spec.rooms == AudioRooms::Made) {
            draws.echo_s = Between(spec.echo_min_s, spec.echo_max_s, draws.room);
            draws.direct_db = Between(spec.direct_min_db, spec.direct_max_db, audio::CounterUniform(key, kRoomRatio));
            draws.room_key = audio::CounterHash(key ^ kRoomStream);
        }
    }
    return draws;
}

AudioMaskDraws DrawAudioMasks(const AudioAugmentationSpec& spec, uint64_t round, int64_t row, int64_t bins,
                              int64_t own_frames) {
    const uint64_t key = AudioAugmentationKey(round, row);
    AudioMaskDraws draws;
    if (audio::CounterUniform(key, kFrequencyApplies) < spec.freq_mask_probability)
        DrawSpans(key, kFrequencyMasks, spec.freq_masks, spec.freq_mask_bins, bins, draws.bins);
    if (audio::CounterUniform(key, kTimeApplies) < spec.time_mask_probability)
        DrawSpans(key, kTimeMasks, spec.time_masks, spec.time_mask_frames, own_frames, draws.frames);
    return draws;
}

af::array AugmentAudioWaveforms(const af::array& waveforms, const std::vector<int32_t>& own_samples,
                                const std::vector<int64_t>& rows, uint64_t round, const AudioAugmentationSpec& spec,
                                int sample_rate, const AudioAugmentationRecordings& recordings, const char* uploader,
                                af::array* clean) {
    const size_t clips = rows.size();
    std::vector<AudioWaveformDraws> drawn(clips);
    std::vector<float> gain(clips), snr(clips), recorded_snr(clips);
    std::vector<unsigned long long> keys(clips);
    bool any_gain = false, any_noise = false, any_recorded = false, any_echo = false;
    for (size_t c = 0; c < clips; ++c) {
        drawn[c] = DrawAudioWaveform(spec, round, rows[c]);
        const AudioWaveformDraws& draws = drawn[c];
        gain[c] = draws.gain_db;
        snr[c] = draws.snr_db;
        recorded_snr[c] = draws.recorded_snr_db;
        keys[c] = draws.noise_key;
        any_gain = any_gain || draws.gain_db != 0.0f;
        any_noise = any_noise || std::isfinite(draws.snr_db);
        any_recorded = any_recorded || std::isfinite(draws.recorded_snr_db);
        any_echo = any_echo || draws.echo;
    }
    af::array out = waveforms;
    const auto count = static_cast<dim_t>(clips);
    if (any_gain) {
        RecordBatchUpload(uploader, "augmentation draws", BatchUploadReason::Index, {clips}, DataType::Float32);
        out = audio::Gain(out, af::array(count, gain.data()));
    }
    if (clean) {
        out.eval();  // read twice: by the steps below, and as the clean clips
        *clean = out;
    }
    if (any_echo) {
        // One response per clip; a clip that draws no echo gets one that
        // leaves it as it is.
        af::array responses;
        if (spec.rooms == AudioRooms::Made) {
            if (const std::string refusal = MadeRoomsRefusal(spec, sample_rate); !refusal.empty())
                throw std::invalid_argument("the Audio Augmentation's " + refusal);
            std::vector<audio::MadeRoom> rooms(clips);
            for (size_t c = 0; c < clips; ++c)
                rooms[c] = drawn[c].echo ? audio::MadeRoom{drawn[c].echo_s, drawn[c].direct_db, drawn[c].room_key}
                                         : audio::MadeRoom{spec.echo_max_s, std::numeric_limits<float>::infinity(), 0};
            RecordBatchUpload(uploader, "augmentation draws", BatchUploadReason::Index, {clips, 4}, DataType::Int32);
            // As many samples as the longest room the node can draw, so a
            // clip's room does not depend on the batch it is in.
            responses = audio::MakeRoomResponses(MadeRoomTaps(spec, sample_rate), sample_rate, rooms);
        } else {
            (void)SourceOf(recordings.rooms, "room");
            std::vector<int64_t> which(clips, -1);
            for (size_t c = 0; c < clips; ++c)
                if (drawn[c].echo) which[c] = PositionOf(drawn[c].room, static_cast<int64_t>(recordings.rooms->Count()));
            responses = recordings.rooms->Whole(which);
        }
        out = audio::AddRoomEcho(out, responses, af::array(count, own_samples.data()));
    }
    if (any_recorded) {
        const AudioAugmentationSource& noise = SourceOf(recordings.noise, "noise");
        std::vector<int64_t> which(clips, -1), starts(clips, 0);
        for (size_t c = 0; c < clips; ++c) {
            if (!std::isfinite(recorded_snr[c])) continue;
            which[c] = PositionOf(drawn[c].recording, static_cast<int64_t>(noise.Count()));
            starts[c] = PositionOf(drawn[c].start, noise.Samples(static_cast<size_t>(which[c])));
        }
        RecordBatchUpload(uploader, "augmentation draws", BatchUploadReason::Index, {clips}, DataType::Float32);
        out = audio::AddNoise(out, recordings.noise->Pieces(which, starts, static_cast<int64_t>(waveforms.dims(0))),
                              af::array(count, recorded_snr.data()), af::array(count, own_samples.data()));
    }
    if (any_noise) {
        // The noise keys (u64, counted as two int32 a clip), the SNRs and the
        // clips' lengths; the noise itself is made on the device.
        RecordBatchUpload(uploader, "augmentation draws", BatchUploadReason::Index, {clips, 4}, DataType::Int32);
        const af::array noise = audio::CounterNormal(waveforms.dims(0), af::array(count, keys.data()));
        out = audio::AddNoise(out, noise, af::array(count, snr.data()), af::array(count, own_samples.data()));
    }
    if (AudioDrawCapture::active) AudioDrawCapture::active->waveform = std::move(drawn);
    return out;
}

af::array MaskAudioFeatures(const af::array& features, const std::vector<int32_t>& own_frames,
                            const std::vector<int64_t>& rows, uint64_t round, const AudioAugmentationSpec& spec,
                            size_t blocks, size_t extra, const char* uploader) {
    const size_t clips = rows.size();
    const int64_t in_blocks = features.dims(0) - static_cast<int64_t>(extra);
    if (blocks < 1 || in_blocks < 1 || in_blocks % static_cast<int64_t>(blocks) != 0)
        throw std::invalid_argument("audio masks: " + std::to_string(in_blocks) + " bins are not " +
                                    std::to_string(blocks) + " blocks of one width");
    const int64_t bins = in_blocks / static_cast<int64_t>(blocks);  // one block's
    std::vector<AudioMaskDraws> draws(clips);
    size_t most_bins = 0, most_frames = 0;
    for (size_t c = 0; c < clips; ++c) {
        draws[c] = DrawAudioMasks(spec, round, rows[c], bins, own_frames[c]);
        most_bins = std::max(most_bins, draws[c].bins.size());
        most_frames = std::max(most_frames, draws[c].frames.size());
    }
    af::array out = features;
    // `copies`: each span again `copies` times, `step` further along each time
    // (a frequency band in every block of bins).
    const auto apply = [&](size_t drawn, int axis, std::vector<std::pair<int64_t, int64_t>> AudioMaskDraws::*spans,
                           size_t copies, int64_t step) {
        if (drawn == 0) return;
        const size_t most = drawn * copies;
        // (masks, clips), mask fastest; a clip with fewer masks gets empty ones.
        std::vector<int32_t> firsts(most * clips, 0), ends(most * clips, 0);
        for (size_t c = 0; c < clips; ++c)
            for (size_t m = 0; m < (draws[c].*spans).size(); ++m)
                for (size_t copy = 0; copy < copies; ++copy) {
                    const int64_t shift = static_cast<int64_t>(copy) * step;
                    firsts[c * most + copy * drawn + m] = static_cast<int32_t>((draws[c].*spans)[m].first + shift);
                    ends[c * most + copy * drawn + m] = static_cast<int32_t>((draws[c].*spans)[m].second + shift);
                }
        RecordBatchUpload(uploader, "augmentation draws", BatchUploadReason::Index, {clips, most, 2}, DataType::Int32);
        const auto shape_masks = static_cast<dim_t>(most), shape_clips = static_cast<dim_t>(clips);
        out = audio::MaskAlongAxis(out, af::array(shape_masks, shape_clips, firsts.data()),
                                   af::array(shape_masks, shape_clips, ends.data()), axis);
    };
    apply(most_bins, 0, &AudioMaskDraws::bins, blocks, bins);
    apply(most_frames, 1, &AudioMaskDraws::frames, 1, 0);
    if (AudioDrawCapture::active) AudioDrawCapture::active->masks = std::move(draws);
    return out;
}

std::string AudioAugmentationSummary(const AudioAugmentationSpec& spec) {
    std::ostringstream text;
    const auto add = [&text](const std::string& part) { text << (text.tellp() > 0 ? ", " : "") << part; };
    const auto number = [](float value) {
        std::ostringstream out;
        out.imbue(std::locale::classic());
        out << value;
        return out.str();
    };
    if (spec.gain_probability > 0.0f)
        add("gain " + number(spec.gain_min_db) + " to " + number(spec.gain_max_db) + " dB (p " +
            number(spec.gain_probability) + ")");
    if (spec.Room())
        add((spec.rooms == AudioRooms::Made
                 ? "made rooms with an echo of " + number(spec.echo_min_s) + " to " + number(spec.echo_max_s) +
                       " s and the direct sound " + number(spec.direct_min_db) + " to " + number(spec.direct_max_db) +
                       " dB above it (p "
                 : std::string("recorded rooms (p ")) +
            number(spec.room_probability) + ")");
    if (spec.RecordedNoise())
        add("recorded noise at " + number(spec.recorded_snr_min_db) + " to " + number(spec.recorded_snr_max_db) +
            " dB SNR (p " + number(spec.recorded_noise_probability) + ")");
    if (spec.noise_probability > 0.0f)
        add("Gaussian noise at " + number(spec.snr_min_db) + " to " + number(spec.snr_max_db) + " dB SNR (p " +
            number(spec.noise_probability) + ")");
    if (spec.freq_mask_probability > 0.0f && spec.freq_masks > 0)
        add(std::to_string(spec.freq_masks) + " frequency mask" + (spec.freq_masks > 1 ? "s" : "") + " of up to " +
            std::to_string(spec.freq_mask_bins) + " bins (p " + number(spec.freq_mask_probability) + ")");
    if (spec.time_mask_probability > 0.0f && spec.time_masks > 0)
        add(std::to_string(spec.time_masks) + " time mask" + (spec.time_masks > 1 ? "s" : "") + " of up to " +
            std::to_string(spec.time_mask_frames) + " frames (p " + number(spec.time_mask_probability) + ")");
    const std::string done = text.str();
    return done.empty() ? "nothing" : done;
}

}  // namespace cyxwiz
