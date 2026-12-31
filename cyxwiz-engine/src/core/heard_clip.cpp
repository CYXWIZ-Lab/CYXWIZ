#include "heard_clip.h"

#include "algorithms/arrayfire_host_materialization.h"
#include "audio_clip_policy.h"
#include "audio_features.h"
#include "audio_manifest.h"
#include "path_text.h"
#include "recording_steps.h"
#include "sound_gallery_presentation.h"
#include "waveform_batch.h"

#include <cyxwiz/audio_dsp.h>

#include <arrayfire.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace cyxwiz {

namespace {

// The steps read a recording from its start to its end; a longer one than this
// is not, for a picture of it.
constexpr int64_t kLongestReadSeconds = 600;

std::string Seconds(int64_t samples, int rate) { return SoundLengthText(static_cast<double>(samples) / rate); }

std::string GainText(float gain) {
    const double db = 20.0 * std::log10(static_cast<double>(gain));
    if (std::fabs(db) < 0.05) return "Its level stays as it is.";
    char text[64];
    std::snprintf(text, sizeof(text), "Made %.1f dB %s.", std::fabs(db), db > 0.0 ? "louder" : "softer");
    return text;
}

std::vector<float> Host(const af::array& values, int64_t samples) {
    std::vector<float> host(static_cast<size_t>(samples));
    MaterializeArrayFireToHost(values(af::seq(static_cast<double>(samples))).as(f32), host.data(),
                               ArrayFireHostSyncCategory::OutputMaterialization, "HearClip", "arrayfire_one_clip");
    return host;
}

}  // namespace

std::string HeardClipKey(const AudioPreprocessingConfig& config) {
    return RecordingStepsText(config, 16000);  // the rate is the set's: with another one it was loaded again
}

HeardClip HearClip(const DataRegistry::AudioDatasetEntry& entry, const AudioPreprocessingConfig& config, size_t row) {
    HeardClip heard;
    const bool steps = HasRecordingSteps(config);
    try {
        const AudioManifestRow& recording = entry.manifest->rows.at(row);
        if (const std::string why = recording.WhyLeftOut(); !why.empty()) throw std::runtime_error("training leaves it out: " + why);
        const int rate = entry.target_sr;
        const int64_t cap = AudioSetClipSamples(entry), shown = static_cast<int64_t>(rate) * clip::kShownSeconds;
        const bool whole = entry.clip_mode == AudioClipMode::Whole;
        const int64_t total = RecordingSamples(recording, rate);
        if (steps && total > kLongestReadSeconds * rate)
            throw std::runtime_error("it is longer than 10 minutes, and the steps on whole recordings are done for the screen "
                                     "only up to that");
        if (const std::string refusal = RecordingStepsRefusal(config, rate); !refusal.empty()) throw std::runtime_error(refusal);

        const auto window_of = [&](int64_t length) {
            return whole ? AudioClipWindow{0, length}
                         : AudioClipWindowOf(entry.clip_mode, length, cap, false, 0, static_cast<int64_t>(row));
        };
        AudioClipWindow window = window_of(total);
        int64_t skip = 0;
        const int64_t wanted = std::min(window.samples, shown + 1);  // one more says whether it goes on
        const AudioData read = ReadClipWindow(entry.folder_path / PathFromText(recording.path), recording.sample_rate,
                                              steps ? 0 : window.first, steps ? 0 : wanted, rate, skip);
        if (!read.valid) throw std::runtime_error(read.error_message);
        int64_t own = audio::ResampledLength(static_cast<int64_t>(read.samples.size()), read.sample_rate, rate) - skip;
        if (!steps) own = std::min(own, wanted);

        heard.what = recording.sample_rate == rate ? "At the file's " + sound_gallery::RateText(rate) + "."
                                                   : "Read at " + sound_gallery::RateText(rate) + ".";
        std::vector<float> samples;
        int64_t left = total;
        if (!steps && read.sample_rate == rate) {
            samples.assign(read.samples.begin(), read.samples.begin() + own);
        } else {
            const int64_t room = steps ? std::max(own, RecordingStepsLeastSamples(config, rate)) : own;
            const WaveformBatch batch = MakeWaveformBatch("Samples", {read}, {static_cast<int64_t>(row)}, rate, room, {skip});
            af::array wave = af::flat(batch.waveform.GetRowMajorFlatArray());
            if (steps) {
                std::vector<int32_t> length{static_cast<int32_t>(own)};
                std::vector<float> gain;
                PreparedAudioActivity counted;
                wave = af::flat(RunRecordingSteps(wave, length, rate, config, counted, &gain));
                left = length.front();
                if (config.voice_activity)
                    heard.what += counted.kept_whole > 0
                                      ? std::string(" Nothing in it is above its background, so it is kept whole.")
                                      : " " + Seconds(own - left, rate) + " of silence taken out.";
                if (config.level) heard.what += " " + GainText(gain.front());
                window = window_of(left);
                wave = wave(af::seq(static_cast<double>(window.first), static_cast<double>(window.first + window.samples - 1)));
                own = std::min(window.samples, shown + 1);
            }
            samples = Host(wave, own);
        }
        if (!whole && left > window.samples) {
            const char* where = entry.clip_mode == AudioClipMode::Head     ? " Cut to its first "
                                : entry.clip_mode == AudioClipMode::Centre ? " Cut to its middle "
                                                                           : " Every epoch draws another part; here its middle ";
            heard.what += where + Seconds(window.samples, rate) + ".";
        } else if (!whole && left < cap) {
            heard.what += " Filled with silence to " + Seconds(cap, rate) + ".";
        }

        clip::Sound& sound = heard.sound;
        sound.cut = static_cast<int64_t>(samples.size()) > shown;
        if (sound.cut) samples.resize(static_cast<size_t>(shown));
        sound.sample_rate = rate;
        sound.peaks = PeaksOf(samples);
        const SoundLevel level = LevelOf(samples);
        sound.level = LevelText(level);
        heard.rms = level.rms;
        sound.length = SoundLengthText(static_cast<double>(window.samples) / rate);
        sound.format = sound_gallery::FormatText(rate, 1);
        sound.samples = std::make_shared<const std::vector<float>>(std::move(samples));
    } catch (const std::exception& e) {
        heard.sound = {};
        heard.sound.error = std::string("The model does not hear it: ") + e.what() + ".";
    }
    return heard;
}

}  // namespace cyxwiz
