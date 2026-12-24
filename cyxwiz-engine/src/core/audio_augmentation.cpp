#include "audio_augmentation.h"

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
constexpr uint64_t kGainApplies = 0, kGainValue = 1, kNoiseApplies = 2, kNoiseValue = 3, kFrequencyApplies = 4,
                   kTimeApplies = 5;
constexpr uint64_t kFrequencyMasks = 16;   // mask m: 16 + 2m (width), 17 + 2m (start)
constexpr uint64_t kTimeMasks = 1024;      // mask m: 1024 + 2m, 1025 + 2m

float Between(float low, float high, float u) { return low + (high - low) * u; }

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

uint64_t AudioAugmentationKey(uint64_t round, int64_t row) {
    return audio::CounterHash(audio::CounterHash(round ^ kAugmentationStream) ^ static_cast<uint64_t>(row));
}

AudioWaveformDraws DrawAudioWaveform(const AudioAugmentationSpec& spec, uint64_t round, int64_t row) {
    const uint64_t key = AudioAugmentationKey(round, row);
    AudioWaveformDraws draws;
    draws.snr_db = std::numeric_limits<float>::infinity();
    if (audio::CounterUniform(key, kGainApplies) < spec.gain_probability)
        draws.gain_db = Between(spec.gain_min_db, spec.gain_max_db, audio::CounterUniform(key, kGainValue));
    if (audio::CounterUniform(key, kNoiseApplies) < spec.noise_probability) {
        draws.snr_db = Between(spec.snr_min_db, spec.snr_max_db, audio::CounterUniform(key, kNoiseValue));
        draws.noise_key = audio::CounterHash(key ^ kNoiseStream);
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
                                const char* uploader) {
    const size_t clips = rows.size();
    std::vector<float> gain(clips), snr(clips);
    std::vector<unsigned long long> keys(clips);
    bool any_gain = false, any_noise = false;
    for (size_t c = 0; c < clips; ++c) {
        const AudioWaveformDraws draws = DrawAudioWaveform(spec, round, rows[c]);
        gain[c] = draws.gain_db;
        snr[c] = draws.snr_db;
        keys[c] = draws.noise_key;
        any_gain = any_gain || draws.gain_db != 0.0f;
        any_noise = any_noise || std::isfinite(draws.snr_db);
    }
    af::array out = waveforms;
    const auto count = static_cast<dim_t>(clips);
    if (any_gain) {
        RecordBatchUpload(uploader, "augmentation draws", BatchUploadReason::Index, {clips}, DataType::Float32);
        out = audio::Gain(out, af::array(count, gain.data()));
    }
    if (any_noise) {
        // The noise keys (u64, counted as two int32 a clip), the SNRs and the
        // clips' lengths; the noise itself is made on the device.
        RecordBatchUpload(uploader, "augmentation draws", BatchUploadReason::Index, {clips, 4}, DataType::Int32);
        const af::array noise = audio::CounterNormal(waveforms.dims(0), af::array(count, keys.data()));
        out = audio::AddNoise(out, noise, af::array(count, snr.data()), af::array(count, own_samples.data()));
    }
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
    if (spec.noise_probability > 0.0f)
        add("noise at " + number(spec.snr_min_db) + " to " + number(spec.snr_max_db) + " dB SNR (p " +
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
