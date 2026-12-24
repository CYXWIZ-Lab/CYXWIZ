#include "audio_preparation.h"

#include "audio_clip_mode.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <utility>
#include <vector>

namespace cyxwiz {
namespace {

// The fewest digits that read back as the same float.
std::string Shown(float value) {
    char text[32];
    for (int digits = 6; digits <= 9; ++digits) {
        std::snprintf(text, sizeof(text), "%.*g", digits, static_cast<double>(value));
        if (std::strtof(text, nullptr) == value) break;
    }
    return text;
}

// The record's word for a model that reads the raw waveform (no feature node).
constexpr const char* kWaveformWord = "waveform";

// The node's name as the canvas shows it; the raw waveform without one.
std::string FeatureLabel(AudioFeatureType type) {
    if (type == AudioFeatureType::None) return "raw waveform";
    return type == AudioFeatureType::MelSpectrogram ? "Mel Spectrogram" : AudioFeatureName(type);
}

// What the model reads, as a sentence part.
std::string ModelInput(AudioFeatureType type) {
    if (type == AudioFeatureType::None) return "the raw waveform (no feature node)";
    return (type == AudioFeatureType::MFCC ? "an " : "a ") + FeatureLabel(type);
}

template <typename Enum, size_t Count>
std::string Word(const std::array<const char*, Count>& words, Enum value) {
    return words.at(static_cast<size_t>(value));
}

template <typename Enum, size_t Count>
Enum FromWord(const std::array<const char*, Count>& words, const nlohmann::json& j, const char* name) {
    const std::string word = j.at(name).get<std::string>();
    for (size_t i = 0; i < Count; ++i)
        if (word == words[i]) return static_cast<Enum>(i);
    throw std::runtime_error(std::string("unknown audio ") + name + " '" + word + "'");
}

// The deltas in words.
std::string DeltaPart(AudioDeltas deltas) {
    switch (deltas) {
        case AudioDeltas::Delta: return "its deltas";
        case AudioDeltas::DeltaDelta: return "its deltas and delta-deltas";
        case AudioDeltas::None: break;
    }
    return "none";
}

// What the feature is made with, in words: only the settings it uses, and a 0
// that means "follow another setting" as the value it gives.
using Settings = std::vector<std::pair<std::string, std::string>>;

Settings SettingsOf(const AudioPreparation& p) {
    if (p.feature == AudioFeatureType::None) return {};  // the waveform: no feature settings
    const auto& s = p.spec;
    const bool mel = p.feature != AudioFeatureType::Spectrogram;
    const auto whole = [](int64_t value) { return std::to_string(value); };
    Settings out = {{"n_fft", whole(s.n_fft)},
                    {"window length", whole(s.WinLength())},
                    {"hop length", whole(s.HopLength())},
                    {"window", Word(kAudioWindowWords, s.window)},
                    {"centre frames", s.center ? "on" : "off"}};
    if (s.center) out.push_back({"padding", Word(kAudioPadWords, s.pad_mode)});
    if (mel) {
        out.push_back({"n_mels", whole(s.n_mels)});
        out.push_back({"fmin", Shown(s.f_min)});
        out.push_back({"fmax", Shown(s.FMax())});
        out.push_back({"mel scale", Word(kAudioMelScaleWords, s.mel_scale)});
        out.push_back({"mel norm", Word(kAudioMelNormWords, s.mel_norm)});
    }
    out.push_back({"power", Shown(s.power)});
    out.push_back({"scale", Word(kAudioScaleWords, s.scale)});
    if (s.scale == audio::FeatureScale::Decibel) out.push_back({"top dB", Shown(s.top_db > 0.0f ? s.top_db : 0.0f)});
    if (s.scale != audio::FeatureScale::Linear) out.push_back({"floor", Shown(s.floor)});
    if (p.feature == AudioFeatureType::MFCC) out.push_back({"n_mfcc", whole(s.n_mfcc)});
    out.push_back({"deltas", DeltaPart(p.deltas)});
    if (p.deltas != AudioDeltas::None) out.push_back({"delta window", whole(p.delta_win_length) + " frames"});
    return out;
}

std::string Changed(const std::string& what, const std::string& now, const std::string& was) {
    return "the " + what + " is now " + now + "; the model trained with " + was;
}

// How the pitch is measured and scaled, in words.
Settings PitchSettingsOf(const AudioPitchConfig& p) {
    return {{"lowest pitch", Shown(p.spec.f_min) + " Hz"},
            {"highest pitch", Shown(p.spec.f_max) + " Hz"},
            {"voicing threshold", Shown(p.spec.threshold)},
            {"normalization", p.per_speaker ? "per speaker" : "whole set"}};
}

// A clip word as a sentence part.
std::string ClipPart(const std::string& word) {
    if (word == "head") return "its start, cut at the length (head)";
    if (word == "centre") return "its middle, cut at the length (centre)";
    if (word == "random") return "a window drawn each epoch, the middle for Validation and Test (random)";
    if (word == "whole") return "the whole recording (whole clip)";
    if (word == "start_zero_pad") return "its start with the padding after it read as sound (an older Engine)";
    return word;
}

// A normalization word as a sentence part.
std::string Scaling(const std::string& word) {
    if (word == "none") return "none, the features as the node gives them";
    if (word == "same") return "one mean and std typed on Normalize (same)";
    if (word == "per_bin") return "one mean and std per bin fitted on the Train clips (per bin)";
    if (word == "per_clip") return "each clip by the mean and std of its own frames (per clip)";
    if (word == "clip") return "each clip to mean 0 and std 1 over its frames and padding, without a node (an older Engine)";
    return word;
}

}  // namespace

std::optional<AudioPreparation> RunAudioPreparation(const TrainingConfiguration& config) {
    const auto& audio = config.audio_preprocessing;
    // A feature node in a graph whose data is not audio computes nothing.
    // Audio without a feature node: the model reads the raw waveform.
    if (config.preprocessing_domain != PreprocessingDomain::Audio && (!audio.has_feature_node || audio.clip_samples == 0))
        return std::nullopt;
    if (audio.has_feature_node && audio.feature_type == AudioFeatureType::None) return std::nullopt;
    AudioPreparation preparation;
    preparation.feature = audio.has_feature_node ? audio.feature_type : AudioFeatureType::None;
    preparation.spec = audio.spec;
    preparation.deltas = audio.deltas;
    preparation.delta_win_length = audio.delta_win_length;
    preparation.clip_samples = audio.clip_samples;
    preparation.clip = AudioClipModeWord(audio.clip_mode);
    preparation.normalization = config.preprocessing.has_normalization ? config.preprocessing.norm_statistics : "none";
    preparation.pitch = audio.pitch;
    return preparation;
}

std::string AudioPreparationChange(const AudioPreparation& trained, const AudioPreparation& now) {
    if (trained.feature != now.feature) {
        if (trained.feature != AudioFeatureType::None && now.feature != AudioFeatureType::None)
            return Changed("feature node", ModelInput(now.feature), ModelInput(trained.feature));
        return "the model's input is now " + ModelInput(now.feature) + "; the model trained on " +
               ModelInput(trained.feature);
    }
    if (trained.spec.dsp_version != now.spec.dsp_version)
        return "this Engine computes audio features by version " + std::to_string(now.spec.dsp_version) +
               "; the model trained with version " + std::to_string(trained.spec.dsp_version);
    if (trained.clip != now.clip)
        return Changed("part of each recording a clip takes", ClipPart(now.clip), ClipPart(trained.clip));
    AudioPreparation current = now;
    if (trained.clip_samples == 0 || now.clip_samples == 0) {
        current.spec.sample_rate = trained.spec.sample_rate;  // fmax 0 follows it
    } else {
        if (trained.spec.sample_rate != now.spec.sample_rate)
            return Changed("recordings' sample rate", std::to_string(now.spec.sample_rate) + " Hz",
                           std::to_string(trained.spec.sample_rate) + " Hz");
        if (now.clip != "whole" && trained.clip_samples != now.clip_samples)
            return Changed("clip length", std::to_string(now.clip_samples) + " samples",
                           std::to_string(trained.clip_samples));
    }
    const Settings was = SettingsOf(trained), is = SettingsOf(current);
    for (size_t i = 0; i < was.size() && i < is.size(); ++i)
        if (was[i] != is[i]) return Changed(FeatureLabel(now.feature) + "'s " + is[i].first, is[i].second, was[i].second);
    if (trained.channels != now.channels) return Changed("way channels are mixed", now.channels, trained.channels);
    if (trained.normalization != now.normalization)
        return Changed("scaling of the features", Scaling(now.normalization), Scaling(trained.normalization));
    if (trained.pitch.has_value() != now.pitch.has_value())
        return now.pitch ? "the graph now reads the recordings' pitch; the model trained without it"
                         : "the graph no longer reads the recordings' pitch; the model trained with it";
    if (!now.pitch) return {};
    if (trained.pitch->spec.pitch_version != now.pitch->spec.pitch_version)
        return "this Engine measures pitch by version " + std::to_string(now.pitch->spec.pitch_version) +
               "; the model trained with version " + std::to_string(trained.pitch->spec.pitch_version);
    const Settings pitch_was = PitchSettingsOf(*trained.pitch), pitch_is = PitchSettingsOf(*now.pitch);
    for (size_t i = 0; i < pitch_was.size(); ++i)
        if (pitch_was[i] != pitch_is[i]) return Changed("Pitch's " + pitch_is[i].first, pitch_is[i].second, pitch_was[i].second);
    return {};
}

std::string CheckpointAudioRefusal(const std::optional<AudioPreparation>& recorded, const TrainingConfiguration& now) {
    const auto run = RunAudioPreparation(now);
    if (!run && !recorded) return {};
    if (!run)
        return "the checkpoint's model reads the " + FeatureLabel(recorded->feature) +
               " of recordings, and this graph gives it none";
    if (!recorded)
        return "the checkpoint does not record how recordings became its features (an older Engine saved it, or its run "
               "read no recordings): train again";
    return AudioPreparationChange(*recorded, *run);
}

namespace {

nlohmann::json FeatureToJson(const AudioPreparation& p) {
    const auto& s = p.spec;
    if (p.feature == AudioFeatureType::None)
        return {{"dsp_version", s.dsp_version},
                {"decode", {{"sample_rate", s.sample_rate}, {"channels", p.channels}}},
                {"clip", {{"samples", p.clip_samples}, {"part", p.clip}}},
                {"feature", {{"type", kWaveformWord}}},
                {"normalization", p.normalization}};
    return {{"dsp_version", s.dsp_version},
            {"decode", {{"sample_rate", s.sample_rate}, {"channels", p.channels}}},
            {"clip", {{"samples", p.clip_samples}, {"part", p.clip}}},
            {"feature",
             {{"type", AudioFeatureName(p.feature)},
              {"n_fft", s.n_fft},
              {"win_length", s.win_length},
              {"hop_length", s.hop_length},
              {"window", Word(kAudioWindowWords, s.window)},
              {"center", s.center},
              {"pad_mode", Word(kAudioPadWords, s.pad_mode)},
              {"power", s.power},
              {"n_mels", s.n_mels},
              {"fmin", s.f_min},
              {"fmax", s.f_max},
              {"mel_scale", Word(kAudioMelScaleWords, s.mel_scale)},
              {"mel_norm", Word(kAudioMelNormWords, s.mel_norm)},
              {"scale", Word(kAudioScaleWords, s.scale)},
              {"floor", s.floor},
              {"top_db", s.top_db},
              {"n_mfcc", s.n_mfcc},
              {"deltas", Word(kAudioDeltaWords, p.deltas)},
              {"delta_win_length", p.delta_win_length}}},
            {"normalization", p.normalization}};
}

}  // namespace

nlohmann::json AudioPreparationToJson(const AudioPreparation& p) {
    nlohmann::json j = FeatureToJson(p);
    if (p.pitch)
        j["pitch"] = {{"version", p.pitch->spec.pitch_version},
                      {"fmin", p.pitch->spec.f_min},
                      {"fmax", p.pitch->spec.f_max},
                      {"threshold", p.pitch->spec.threshold},
                      {"per_speaker", p.pitch->per_speaker}};
    return j;
}

AudioPreparation AudioPreparationFromJson(const nlohmann::json& j) {
    AudioPreparation p;
    auto& s = p.spec;
    s.dsp_version = j.at("dsp_version").get<int>();
    s.sample_rate = j.at("decode").at("sample_rate").get<int>();
    p.channels = j.at("decode").at("channels").get<std::string>();
    p.clip_samples = j.at("clip").at("samples").get<int64_t>();
    p.clip = j.at("clip").at("part").get<std::string>();
    const auto& f = j.at("feature");
    const std::string type = f.at("type").get<std::string>();
    p.normalization = j.at("normalization").get<std::string>();
    if (j.contains("pitch")) {
        const auto& pitch = j.at("pitch");
        AudioPitchConfig read;
        read.spec.pitch_version = pitch.at("version").get<int>();
        read.spec.f_min = pitch.at("fmin").get<float>();
        read.spec.f_max = pitch.at("fmax").get<float>();
        read.spec.threshold = pitch.at("threshold").get<float>();
        read.per_speaker = pitch.at("per_speaker").get<bool>();
        p.pitch = read;
    }
    if (type == kWaveformWord) return p;  // the raw waveform: no feature settings
    for (const auto known : {AudioFeatureType::Spectrogram, AudioFeatureType::MelSpectrogram, AudioFeatureType::MFCC})
        if (type == AudioFeatureName(known)) p.feature = known;
    if (p.feature == AudioFeatureType::None) throw std::runtime_error("unknown audio feature '" + type + "'");
    s.n_fft = f.at("n_fft").get<int>();
    s.win_length = f.at("win_length").get<int>();
    s.hop_length = f.at("hop_length").get<int>();
    s.window = FromWord<audio::WindowType>(kAudioWindowWords, f, "window");
    s.center = f.at("center").get<bool>();
    s.pad_mode = FromWord<audio::PadMode>(kAudioPadWords, f, "pad_mode");
    s.power = f.at("power").get<float>();
    s.n_mels = f.at("n_mels").get<int>();
    s.f_min = f.at("fmin").get<float>();
    s.f_max = f.at("fmax").get<float>();
    s.mel_scale = FromWord<audio::MelScale>(kAudioMelScaleWords, f, "mel_scale");
    s.mel_norm = FromWord<audio::MelNorm>(kAudioMelNormWords, f, "mel_norm");
    s.scale = FromWord<audio::FeatureScale>(kAudioScaleWords, f, "scale");
    s.floor = f.at("floor").get<float>();
    s.top_db = f.at("top_db").get<float>();
    s.n_mfcc = f.at("n_mfcc").get<int>();
    // A record from before deltas has neither: none.
    if (f.contains("deltas")) p.deltas = FromWord<AudioDeltas>(kAudioDeltaWords, f, "deltas");
    if (f.contains("delta_win_length")) p.delta_win_length = f.at("delta_win_length").get<int>();
    return p;
}

}  // namespace cyxwiz
