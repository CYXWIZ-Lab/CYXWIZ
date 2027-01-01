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
    if (type == AudioFeatureType::KaldiFilterbank) return "Kaldi Filterbank";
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

// The extra values in words, "loudness (RMS), spectral centroid", or "none".
std::string FrameValuesPart(const AudioFrameValues& values) {
    static constexpr std::array<const char*, 5> kNames{"loudness (RMS)", "zero crossings", "spectral centroid",
                                                       "spectral bandwidth", "spectral rolloff"};
    const auto on = AudioFrameValueFlags(values);
    std::string text;
    for (size_t i = 0; i < on.size(); ++i)
        if (on[i]) text += (text.empty() ? "" : ", ") + std::string(kNames[i]);
    return text.empty() ? "none" : text;
}

// A double setting as the node shows it.
std::string ShownExact(double value) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.12g", value);
    return text;
}

// What the feature is made with, in words: only the settings it uses, and a 0
// that means "follow another setting" as the value it gives.
using Settings = std::vector<std::pair<std::string, std::string>>;

Settings SettingsOf(const AudioPreparation& p) {
    if (p.feature == AudioFeatureType::None) return {};  // the waveform: no feature settings
    const auto& s = p.spec;
    const bool mel = p.feature == AudioFeatureType::MelSpectrogram || p.feature == AudioFeatureType::MFCC;
    const auto whole = [](int64_t value) { return std::to_string(value); };
    const auto on_off = [](bool on) { return std::string(on ? "on" : "off"); };
    if (p.feature == AudioFeatureType::KaldiFilterbank) {
        const audio::KaldiFbankSpec k = AudioKaldiSpecOf(p.options, s.sample_rate);
        return {{"frame length", ShownExact(k.frame_length_ms) + " ms"},
                {"frame shift", ShownExact(k.frame_shift_ms) + " ms"},
                {"window", Word(kAudioKaldiWindowWords, k.window)},
                {"pre-emphasis", Shown(k.preemphasis)},
                {"remove each frame's mean", on_off(k.remove_dc_offset)},
                {"only whole frames", on_off(k.snip_edges)},
                {"FFT length to a power of two", on_off(k.round_to_power_of_two)},
                {"bands", whole(k.n_mels)},
                {"lowest frequency", Shown(k.f_min) + " Hz"},
                {"highest frequency", Shown(k.FMax()) + " Hz"},
                {"spectrum", k.use_power ? "power" : "magnitude"},
                {"logarithm", on_off(k.use_log)},
                {"sample scale", p.options.kaldi_sixteen_bit ? "times 32768" : "as recorded"}};
    }
    Settings out = {{"n_fft", whole(s.n_fft)},
                    {"window length", whole(s.WinLength())},
                    {"hop length", whole(s.HopLength())},
                    {"window", Word(kAudioWindowWords, s.window)},
                    {"centre frames", s.center ? "on" : "off"}};
    if (s.center) out.push_back({"padding", Word(kAudioPadWords, s.pad_mode)});
    if (p.feature == AudioFeatureType::Chroma) {
        out.push_back({"classes", whole(p.options.chroma_classes)});
        out.push_back({"tuning", Shown(p.options.chroma_tuning)});
        return out;
    }
    out.push_back({"pre-emphasis", Shown(p.options.preemphasis)});
    if (mel) {
        out.push_back({"n_mels", whole(s.n_mels)});
        out.push_back({"fmin", Shown(s.f_min)});
        out.push_back({"fmax", Shown(s.FMax())});
        out.push_back({"mel scale", Word(kAudioMelScaleWords, s.mel_scale)});
        out.push_back({"mel norm", Word(kAudioMelNormWords, s.mel_norm)});
    }
    out.push_back({"power", Shown(s.power)});
    out.push_back({"scale", p.options.pcen ? std::string(kAudioPcenWord) : Word(kAudioScaleWords, s.scale)});
    if (p.options.pcen) {
        const audio::PcenSpec& pcen = *p.options.pcen;
        out.push_back({"PCEN gain", Shown(pcen.gain)});
        out.push_back({"PCEN bias", Shown(pcen.bias)});
        out.push_back({"PCEN power", Shown(pcen.power)});
        out.push_back({"PCEN time constant", Shown(pcen.time_constant) + " s"});
        out.push_back({"PCEN epsilon", Shown(pcen.epsilon)});
    }
    if (s.scale == audio::FeatureScale::Decibel) out.push_back({"top dB", Shown(s.top_db > 0.0f ? s.top_db : 0.0f)});
    if (s.scale != audio::FeatureScale::Linear) out.push_back({"floor", Shown(s.floor)});
    if (p.feature == AudioFeatureType::MFCC) out.push_back({"n_mfcc", whole(s.n_mfcc)});
    out.push_back({"deltas", DeltaPart(p.deltas)});
    if (p.deltas != AudioDeltas::None) out.push_back({"delta window", whole(p.delta_win_length) + " frames"});
    out.push_back({"extra values per frame", FrameValuesPart(p.options.frame_values)});
    if (p.options.frame_values.rolloff) out.push_back({"rolloff share", Shown(p.options.frame_values.rolloff_share)});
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

// How the silence is found and which of it goes, in words.
Settings VoiceActivitySettingsOf(const AudioVoiceActivity& a) {
    return {{"part removed", a.trim == audio::SilenceTrim::All ? "all silence" : "the silence at the ends"},
            {"threshold", Shown(a.spec.threshold)},
            {"hold", Shown(a.spec.hold_ms) + " ms"},
            {"shortest sound", Shown(a.spec.shortest_ms) + " ms"},
            {"range", Shown(a.spec.range_db) + " dB"}};
}

Settings LevelSettingsOf(const AudioLevel& l) {
    return {{"level", Shown(l.spec.target_db) + " dB"},
            {"peak limit", Shown(l.spec.peak_db) + " dB"},
            {"most gain", Shown(l.spec.most_gain_db) + " dB"},
            {"place", l.after_voice_activity ? "after the silence is taken out" : "before the silence is taken out"}};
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

namespace {

AudioPreparation PreparationOf(const AudioPreprocessingConfig& audio, std::string normalization) {
    AudioPreparation preparation;
    preparation.feature = audio.has_feature_node ? audio.feature_type : AudioFeatureType::None;
    preparation.spec = audio.spec;
    preparation.deltas = audio.deltas;
    preparation.delta_win_length = audio.delta_win_length;
    preparation.options = audio.options;
    preparation.clip_samples = audio.clip_samples;
    preparation.clip = AudioClipModeWord(audio.clip_mode);
    preparation.normalization = std::move(normalization);
    preparation.pitch = audio.pitch;
    preparation.voice_activity = audio.voice_activity;
    preparation.level = audio.level;
    return preparation;
}

std::string Normalization(const TrainingConfiguration& config) {
    return config.preprocessing.has_normalization ? config.preprocessing.norm_statistics : "none";
}

}  // namespace

std::optional<AudioPreparation> PinAudioPreparation(const TrainingConfiguration& config, const std::string& pin) {
    const SoundSteps* const sounds = config.loader_pins.SoundsOf(pin);
    if (!sounds) return std::nullopt;
    return PreparationOf(sounds->features, config.preprocessing.norm_part == pin ? Normalization(config) : "none");
}

std::optional<AudioPreparation> RunAudioPreparation(const TrainingConfiguration& config) {
    const auto& audio = config.audio_preprocessing;
    for (const auto& [pin, sounds] : config.loader_pins.sounds)
        if (sounds.features.feature_node_id == audio.feature_node_id) return PinAudioPreparation(config, pin);
    // A feature node in a graph whose data is not audio computes nothing.
    // Audio without a feature node: the model reads the raw waveform.
    if (config.preprocessing_domain != PreprocessingDomain::Audio && (!audio.has_feature_node || audio.clip_samples == 0))
        return std::nullopt;
    if (audio.has_feature_node && audio.feature_type == AudioFeatureType::None) return std::nullopt;
    return PreparationOf(audio, Normalization(config));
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
    if (trained.voice_activity.has_value() != now.voice_activity.has_value())
        return now.voice_activity ? "a Voice Activity node now takes silence out of the recordings; the model trained on them with their silence"
                                  : "no Voice Activity node takes silence out of the recordings now; the model trained on them with it taken out";
    if (now.voice_activity) {
        const Settings silence_was = VoiceActivitySettingsOf(*trained.voice_activity),
                       silence_is = VoiceActivitySettingsOf(*now.voice_activity);
        for (size_t i = 0; i < silence_was.size(); ++i)
            if (silence_was[i] != silence_is[i])
                return Changed("Voice Activity's " + silence_is[i].first, silence_is[i].second, silence_was[i].second);
    }
    if (trained.level.has_value() != now.level.has_value())
        return now.level ? "an Even Out the Level node now brings the recordings to one level; the model trained on them as they were"
                         : "no Even Out the Level node brings the recordings to one level now; the model trained on them evened out";
    if (now.level) {
        const Settings level_was = LevelSettingsOf(*trained.level), level_is = LevelSettingsOf(*now.level);
        for (size_t i = 0; i < level_was.size(); ++i)
            if (level_was[i] != level_is[i] && (level_was[i].first != "place" || now.voice_activity))
                return Changed("recordings' " + level_is[i].first, level_is[i].second, level_was[i].second);
    }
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

// A Kaldi Filterbank's settings: nothing of the spec's.
nlohmann::json KaldiToJson(const AudioFeatureOptions& options) {
    const audio::KaldiFbankSpec& k = options.kaldi;
    return {{"type", AudioFeatureName(AudioFeatureType::KaldiFilterbank)},
            {"frame_length_ms", k.frame_length_ms},
            {"frame_shift_ms", k.frame_shift_ms},
            {"window", Word(kAudioKaldiWindowWords, k.window)},
            {"preemphasis", k.preemphasis},
            {"remove_dc_offset", k.remove_dc_offset},
            {"round_to_power_of_two", k.round_to_power_of_two},
            {"snip_edges", k.snip_edges},
            {"n_mels", k.n_mels},
            {"fmin", k.f_min},
            {"fmax", k.f_max},
            {"use_power", k.use_power},
            {"use_log", k.use_log},
            {"sixteen_bit", options.kaldi_sixteen_bit}};
}

void KaldiFromJson(const nlohmann::json& f, AudioFeatureOptions& options) {
    audio::KaldiFbankSpec& k = options.kaldi;
    k.frame_length_ms = f.at("frame_length_ms").get<double>();
    k.frame_shift_ms = f.at("frame_shift_ms").get<double>();
    k.window = FromWord<audio::KaldiWindow>(kAudioKaldiWindowWords, f, "window");
    k.preemphasis = f.at("preemphasis").get<float>();
    k.remove_dc_offset = f.at("remove_dc_offset").get<bool>();
    k.round_to_power_of_two = f.at("round_to_power_of_two").get<bool>();
    k.snip_edges = f.at("snip_edges").get<bool>();
    k.n_mels = f.at("n_mels").get<int>();
    k.f_min = f.at("fmin").get<float>();
    k.f_max = f.at("fmax").get<float>();
    k.use_power = f.at("use_power").get<bool>();
    k.use_log = f.at("use_log").get<bool>();
    options.kaldi_sixteen_bit = f.at("sixteen_bit").get<bool>();
}

// The options that are on, into the feature's fields: a record without them
// is the one an Engine before them wrote.
void OptionsToJson(const AudioFeatureOptions& options, nlohmann::json& f) {
    if (options.preemphasis != 0.0f) f["preemphasis"] = options.preemphasis;
    if (options.pcen)
        f["pcen"] = {{"gain", options.pcen->gain},
                     {"bias", options.pcen->bias},
                     {"power", options.pcen->power},
                     {"time_constant", options.pcen->time_constant},
                     {"epsilon", options.pcen->epsilon}};
    const AudioFrameValues& values = options.frame_values;
    if (values.Count() == 0) return;
    const auto on = AudioFrameValueFlags(values);
    for (size_t i = 0; i < on.size(); ++i)
        if (on[i]) f["frame_values"].push_back(kAudioFrameValueWords[i]);
    if (values.rolloff) f["rolloff_share"] = values.rolloff_share;
}

void OptionsFromJson(const nlohmann::json& f, AudioFeatureOptions& options) {
    if (f.contains("preemphasis")) options.preemphasis = f.at("preemphasis").get<float>();
    if (f.contains("pcen")) {
        const auto& pcen = f.at("pcen");
        options.pcen = audio::PcenSpec{pcen.at("gain").get<float>(), pcen.at("bias").get<float>(),
                                       pcen.at("power").get<float>(), pcen.at("time_constant").get<float>(),
                                       pcen.at("epsilon").get<float>()};
    }
    if (!f.contains("frame_values")) return;
    AudioFrameValues& values = options.frame_values;
    const std::array<bool*, 5> flags{&values.rms, &values.zero_crossings, &values.centroid, &values.bandwidth,
                                     &values.rolloff};
    for (const auto& word : f.at("frame_values")) {
        const std::string name = word.get<std::string>();
        size_t i = 0;
        while (i < flags.size() && name != kAudioFrameValueWords[i]) ++i;
        if (i == flags.size()) throw std::runtime_error("unknown audio value per frame '" + name + "'");
        *flags[i] = true;
    }
    if (values.rolloff) values.rolloff_share = f.at("rolloff_share").get<float>();
}

nlohmann::json FeatureToJson(const AudioPreparation& p) {
    const auto& s = p.spec;
    if (p.feature == AudioFeatureType::None)
        return {{"dsp_version", s.dsp_version},
                {"decode", {{"sample_rate", s.sample_rate}, {"channels", p.channels}}},
                {"clip", {{"samples", p.clip_samples}, {"part", p.clip}}},
                {"feature", {{"type", kWaveformWord}}},
                {"normalization", p.normalization}};
    if (p.feature == AudioFeatureType::KaldiFilterbank)
        return {{"dsp_version", s.dsp_version},
                {"decode", {{"sample_rate", s.sample_rate}, {"channels", p.channels}}},
                {"clip", {{"samples", p.clip_samples}, {"part", p.clip}}},
                {"feature", KaldiToJson(p.options)},
                {"normalization", p.normalization}};
    nlohmann::json j = {
        {"dsp_version", s.dsp_version},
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
    if (p.feature == AudioFeatureType::Chroma) {
        j["feature"]["n_chroma"] = p.options.chroma_classes;
        j["feature"]["tuning"] = p.options.chroma_tuning;
    }
    OptionsToJson(p.options, j["feature"]);
    return j;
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
    if (p.voice_activity)
        j["voice_activity"] = {{"remove", Word(kAudioTrimWords, p.voice_activity->trim)},
                               {"threshold", p.voice_activity->spec.threshold},
                               {"hold_ms", p.voice_activity->spec.hold_ms},
                               {"shortest_ms", p.voice_activity->spec.shortest_ms},
                               {"range_db", p.voice_activity->spec.range_db}};
    if (p.level)
        j["level"] = {{"level_db", p.level->spec.target_db},
                      {"peak_db", p.level->spec.peak_db},
                      {"most_gain_db", p.level->spec.most_gain_db},
                      {"after_voice_activity", p.level->after_voice_activity}};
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
    if (j.contains("voice_activity")) {
        const auto& silence = j.at("voice_activity");
        AudioVoiceActivity read;
        read.trim = FromWord<audio::SilenceTrim>(kAudioTrimWords, silence, "remove");
        read.spec.threshold = silence.at("threshold").get<float>();
        read.spec.hold_ms = silence.at("hold_ms").get<float>();
        read.spec.shortest_ms = silence.at("shortest_ms").get<float>();
        read.spec.range_db = silence.at("range_db").get<float>();
        p.voice_activity = read;
    }
    if (j.contains("level")) {
        const auto& level = j.at("level");
        AudioLevel read;
        read.spec.target_db = level.at("level_db").get<float>();
        read.spec.peak_db = level.at("peak_db").get<float>();
        read.spec.most_gain_db = level.at("most_gain_db").get<float>();
        read.after_voice_activity = level.at("after_voice_activity").get<bool>();
        p.level = read;
    }
    if (type == kWaveformWord) return p;  // the raw waveform: no feature settings
    for (const auto known : {AudioFeatureType::Spectrogram, AudioFeatureType::MelSpectrogram, AudioFeatureType::MFCC,
                             AudioFeatureType::KaldiFilterbank, AudioFeatureType::Chroma})
        if (type == AudioFeatureName(known)) p.feature = known;
    if (p.feature == AudioFeatureType::None) throw std::runtime_error("unknown audio feature '" + type + "'");
    if (p.feature == AudioFeatureType::KaldiFilterbank) {
        KaldiFromJson(f, p.options);
        return p;
    }
    if (p.feature == AudioFeatureType::Chroma) {
        p.options.chroma_classes = f.at("n_chroma").get<int>();
        p.options.chroma_tuning = f.at("tuning").get<float>();
    }
    OptionsFromJson(f, p.options);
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
