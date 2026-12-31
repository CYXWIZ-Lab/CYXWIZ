#include "recording_steps.h"

#include "algorithms/arrayfire_host_materialization.h"
#include "audio_clip_policy.h"
#include "audio_features.h"

#include <cyxwiz/audio_dsp.h>

#include <algorithm>
#include <cstdio>
#include <type_traits>

namespace cyxwiz {

namespace {

std::string Number(double value) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.9g", value);
    return text;
}

template <typename T>
std::vector<T> OnePerClip(const af::array& values, size_t clips, const char* why) {
    std::vector<T> host(clips);
    MaterializeArrayFireToHost(values.as(std::is_same_v<T, int32_t> ? s32 : f32), host.data(),
                               ArrayFireHostSyncCategory::OutputMaterialization, "RunRecordingSteps",
                               "arrayfire_one_value_per_clip", "prepared_audio_set_write", why);
    return host;
}

af::array WithoutSilence(const af::array& waves, std::vector<int32_t>& own, int sample_rate,
                         const AudioVoiceActivity& activity, PreparedAudioActivity& counted) {
    const auto clips = static_cast<dim_t>(own.size());
    const audio::AudioFeatureSpec frames = AudioActivityFrames(sample_rate);
    const af::array lengths(clips, own.data());
    af::array kept;
    const af::array trimmed = audio::TrimSilence(waves, lengths, audio::VoiceActivity(waves, lengths, frames, activity.spec),
                                                 frames, activity.trim, kept);
    const af::array nothing = af::tile(af::moddims(kept, 1, clips) < 1, static_cast<unsigned>(waves.dims(0)));
    af::array out = af::select(nothing, waves, trimmed);
    out.eval();
    const auto left = OnePerClip<int32_t>(kept, own.size(), "the samples a Voice Activity leaves of each recording of a chunk");
    for (size_t c = 0; c < own.size(); ++c) {
        counted.recorded += own[c];
        if (left[c] > 0 && left[c] < own[c]) ++counted.shorter;
        if (left[c] < 1) ++counted.kept_whole;
        else own[c] = left[c];
        counted.kept += own[c];
        counted.shortest = counted.shortest == 0 ? own[c] : std::min<int64_t>(counted.shortest, own[c]);
        counted.longest = std::max<int64_t>(counted.longest, own[c]);
    }
    return out;
}

}  // namespace

bool HasRecordingSteps(const AudioPreprocessingConfig& config) { return config.voice_activity || config.level; }

std::string VoiceActivityText(const AudioVoiceActivity& activity, int sample_rate) {
    const audio::AudioFeatureSpec frames = AudioActivityFrames(sample_rate);
    return std::string("voice_activity=") + kAudioTrimWords.at(static_cast<size_t>(activity.trim)) +
           " threshold=" + Number(activity.spec.threshold) + " range_db=" + Number(activity.spec.range_db) +
           " shortest_ms=" + Number(activity.spec.shortest_ms) + " hold_ms=" + Number(activity.spec.hold_ms) +
           " n_fft=" + std::to_string(frames.n_fft) + " win_length=" + std::to_string(frames.WinLength()) +
           " hop=" + std::to_string(frames.HopLength());
}

std::string LevelStepText(const AudioLevel& level) {
    return "level=" + Number(level.spec.target_db) + " peak=" + Number(level.spec.peak_db) +
           " most_gain=" + Number(level.spec.most_gain_db);
}

std::string RecordingStepsText(const AudioPreprocessingConfig& config, int sample_rate) {
    std::string text = config.voice_activity ? VoiceActivityText(*config.voice_activity, sample_rate) : std::string();
    if (!config.level) return text;
    const std::string level = LevelStepText(*config.level);
    if (text.empty()) return level;
    return config.level->after_voice_activity ? text + "\n" + level : level + "\n" + text;
}

std::string RecordingStepsRefusal(const AudioPreprocessingConfig& config, int sample_rate) {
    if (config.voice_activity)
        if (const std::string wrong = audio::ValidateVoiceActivity(config.voice_activity->spec, AudioActivityFrames(sample_rate));
            !wrong.empty())
            return "the silence cannot be found: " + wrong;
    if (config.level)
        if (const std::string wrong = audio::ValidateLevel(config.level->spec); !wrong.empty())
            return "the level cannot be evened out: " + wrong;
    return {};
}

int64_t RecordingStepsLeastSamples(const AudioPreprocessingConfig& config, int sample_rate) {
    return config.voice_activity ? MinimumClipSamples(AudioActivityFrames(sample_rate)) : 1;
}

uint64_t RecordingStepsBytes(const AudioPreprocessingConfig& config, uint64_t samples) {
    // The marks spread to samples, the order they leave, the trimmed clip and
    // the bands' power: its spectra are computed in blocks bounded there.
    uint64_t values = config.voice_activity ? 6 * samples : 0;
    if (config.level) values += 2 * samples;  // each clip's own samples, and the result
    return values * sizeof(float);
}

af::array RunRecordingSteps(const af::array& waves, std::vector<int32_t>& own, int sample_rate,
                            const AudioPreprocessingConfig& config, PreparedAudioActivity& counted,
                            std::vector<float>* gains) {
    af::array sound = waves;
    if (gains) gains->assign(own.size(), 1.0f);
    const auto even = [&] {
        const af::array lengths(static_cast<dim_t>(own.size()), own.data());
        af::array factors;
        sound = audio::EvenLevel(sound, lengths, config.level->spec, gains ? &factors : nullptr);
        if (gains) *gains = OnePerClip<float>(factors, own.size(), "the gain that evens out the level of each recording of a chunk");
    };
    if (config.level && !config.level->after_voice_activity) even();
    if (config.voice_activity) {
        sound = WithoutSilence(sound, own, sample_rate, *config.voice_activity, counted);
    }
    if (config.level && config.level->after_voice_activity) even();
    return sound;
}

}  // namespace cyxwiz
