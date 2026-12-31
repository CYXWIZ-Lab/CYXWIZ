#include "heard_clip.h"

#include "algorithms/arrayfire_host_materialization.h"
#include "audio_clip_policy.h"
#include "audio_features.h"
#include "audio_manifest.h"
#include "path_text.h"
#include "sound_gallery_presentation.h"
#include "waveform_batch.h"

#include <cyxwiz/audio_dsp.h>

#include <arrayfire.h>

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace cyxwiz {

namespace {

// Silence is judged on a recording from its start to its end; a longer one
// than this is not, for a picture of it.
constexpr int64_t kLongestTrimmedSeconds = 600;

std::string Seconds(int64_t samples, int rate) { return SoundLengthText(static_cast<double>(samples) / rate); }

std::vector<float> Host(const af::array& values, int64_t samples) {
    std::vector<float> host(static_cast<size_t>(samples));
    MaterializeArrayFireToHost(values(af::seq(static_cast<double>(samples))).as(f32), host.data(),
                               ArrayFireHostSyncCategory::OutputMaterialization, "HearClip", "arrayfire_one_clip");
    return host;
}

}  // namespace

HeardClip HearClip(const DataRegistry::AudioDatasetEntry& entry, const std::optional<AudioVoiceActivity>& activity,
                   size_t row) {
    HeardClip heard;
    try {
        const AudioManifestRow& recording = entry.manifest->rows.at(row);
        if (const std::string why = recording.WhyLeftOut(); !why.empty()) throw std::runtime_error("training leaves it out: " + why);
        const int rate = entry.target_sr;
        const int64_t cap = AudioSetClipSamples(entry), shown = static_cast<int64_t>(rate) * clip::kShownSeconds;
        const bool whole = entry.clip_mode == AudioClipMode::Whole;
        const int64_t total = RecordingSamples(recording, rate);
        if (activity && total > kLongestTrimmedSeconds * rate)
            throw std::runtime_error("it is longer than 10 minutes, and its silence is taken out for the screen only up to that");

        const auto window_of = [&](int64_t length) {
            return whole ? AudioClipWindow{0, length}
                         : AudioClipWindowOf(entry.clip_mode, length, cap, false, 0, static_cast<int64_t>(row));
        };
        AudioClipWindow window = window_of(total);
        int64_t skip = 0;
        const int64_t wanted = std::min(window.samples, shown + 1);  // one more says whether it goes on
        const AudioData read = ReadClipWindow(entry.folder_path / PathFromText(recording.path), recording.sample_rate,
                                              activity ? 0 : window.first, activity ? 0 : wanted, rate, skip);
        if (!read.valid) throw std::runtime_error(read.error_message);
        int64_t own = audio::ResampledLength(static_cast<int64_t>(read.samples.size()), read.sample_rate, rate) - skip;
        if (!activity) own = std::min(own, wanted);

        heard.what = recording.sample_rate == rate ? "At the file's " + sound_gallery::RateText(rate) + "."
                                                   : "Read at " + sound_gallery::RateText(rate) + ".";
        std::vector<float> samples;
        int64_t left = total;
        if (!activity && read.sample_rate == rate) {
            samples.assign(read.samples.begin(), read.samples.begin() + own);
        } else {
            const int64_t room = activity ? std::max(own, MinimumClipSamples(AudioActivityFrames(rate))) : own;
            const WaveformBatch batch = MakeWaveformBatch("Samples", {read}, {static_cast<int64_t>(row)}, rate, room, {skip});
            af::array wave = af::flat(batch.waveform.GetRowMajorFlatArray());
            if (activity) {
                const auto length = static_cast<int32_t>(own);
                const audio::AudioFeatureSpec frames = AudioActivityFrames(rate);
                const af::array lengths(1, &length);
                af::array kept;
                const af::array trimmed = audio::TrimSilence(
                    wave, lengths, audio::VoiceActivity(wave, lengths, frames, activity->spec), frames, activity->trim, kept);
                left = kept.as(s32).scalar<int>();
                if (left < 1) {
                    left = own;
                    heard.what += " Nothing in it is above its background, so it is kept whole.";
                } else {
                    wave = af::flat(trimmed);
                    heard.what += " " + Seconds(own - left, rate) + " of silence taken out.";
                }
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
        sound.level = LevelText(LevelOf(samples));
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
