#include "clip_preview.h"

#include "algorithms/arrayfire_host_materialization.h"
#include "audio_clip_policy.h"
#include "audio_features.h"
#include "audio_formats.h"
#include "audio_input_presentation.h"
#include "path_text.h"

#include <arrayfire.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

namespace cyxwiz::clip {

namespace {

constexpr const char* kDot = " \xC2\xB7 ";

std::string ChannelsText(int channels) {
    return channels == 1 ? "mono" : channels == 2 ? "stereo" : std::to_string(channels) + " channels";
}

// The header of a file of a type the Engine reads; else `error` says why not.
AudioFileHeader ReadHeader(const std::filesystem::path& file, const audio_formats::Format* type, std::string& error) {
    if (type && !type->read) {
        error = "The Engine does not read " + std::string(type->name) + " files. It reads " +
                audio_formats::ReadFormatsText() + ".";
        return {};
    }
    AudioFileHeader header = AudioProcessing::ReadAudioHeader(file);
    if (!header.valid) error = "Cannot read the recording: " + header.error_message;
    return header;
}

Mel Compute(const Sound& sound, const AudioPreprocessingConfig& config, int sample_rate, const std::string& prefix,
            const std::string& suffix) {
    Mel mel;
    mel.caption = prefix + MelSettingsText(config.spec, config.options.pcen ? "PCEN" : nullptr);
    if (config.options.preemphasis != 0.0f) mel.caption += ", with pre-emphasis";
    try {
        if (!sound.samples || sound.samples->empty()) throw std::runtime_error("the clip has no samples");
        AudioData resampled;
        const std::vector<float>* samples = sound.samples.get();
        if (sample_rate != sound.sample_rate) {
            AudioData clip;
            clip.samples = *samples;
            clip.num_samples = clip.samples.size();
            clip.sample_rate = clip.original_sample_rate = sound.sample_rate;
            clip.valid = true;
            resampled = AudioProcessing::Resample(clip, sample_rate);
            if (!resampled.valid) throw std::runtime_error(resampled.error_message);
            samples = &resampled.samples;
        }
        const af::array values = FeaturesOf(*samples, sample_rate, config);
        mel.picture = FeaturePictureOf(values);
        mel.caption += kDot + Counted(values.dims(1), "frame") + suffix;
    } catch (const std::exception& e) {
        mel.error = std::string("No Mel: ") + e.what();
    }
    return mel;
}

}  // namespace

af::array FeaturesOf(const std::vector<float>& samples, int sample_rate, const AudioPreprocessingConfig& config) {
    // As training does with a clip too short for one frame.
    std::vector<float> padded = samples;
    padded.resize(std::max<size_t>(padded.size(), static_cast<size_t>(std::max<int64_t>(1, AudioFeatureLeastSamples(config, sample_rate)))), 0.0f);
    if (const AudioFeatureShape shape = AudioFeatureShapeOf(config, sample_rate, static_cast<int64_t>(padded.size())); !shape.error.empty())
        throw std::runtime_error(shape.error);
    std::vector<int32_t> own;
    af::array values = ComputeAudioFeatures(Tensor({1, padded.size()}, padded.data()), {static_cast<int32_t>(samples.size())},
                                            sample_rate, config, own);
    // The clip's own frames: what a batch fills up after them is no sound.
    if (!own.empty() && own.front() > 0 && own.front() < values.dims(1)) {
        values = values(af::span, af::seq(static_cast<double>(own.front()))).copy();
    }
    return values;
}

MelPicture FeaturePictureOf(const af::array& values) {
    const auto bins = static_cast<size_t>(values.dims(0)), frames = static_cast<size_t>(values.dims(1));
    std::vector<float> host(bins * frames);  // bins first in memory: row by row of [frames, bins]
    MaterializeArrayFireToHost(values.as(f32), host.data(), ArrayFireHostSyncCategory::OutputMaterialization,
                               "clip preview Mel", "arrayfire_clip_preview");
    return MelPictureOf(host, frames, bins);
}

Recording ReadRecording(const std::filesystem::path& file) {
    Recording recording;
    recording.file = file;
    try {
        recording.name = PathText(file.filename());
        recording.header = ReadHeader(file, audio_formats::Find(PathText(file.extension())), recording.error);
        if (!recording.error.empty()) return recording;
        if (const double seconds = recording.Seconds(); seconds >= 0.0)
            recording.facts = SoundLengthText(seconds) + kDot;
        recording.facts += std::to_string(recording.header.sample_rate) + " Hz";
        if (recording.header.channels > 1) recording.facts += kDot + ChannelsText(recording.header.channels);
    } catch (const std::exception& e) {
        recording.error = std::string("Cannot read the recording: ") + e.what();
    }
    return recording;
}

Sound ReadSound(const std::filesystem::path& file) {
    Sound sound;
    try {
        const audio_formats::Format* type = audio_formats::Find(PathText(file.extension()));
        sound.header = ReadHeader(file, type, sound.error);
        if (!sound.error.empty()) return sound;
        const int64_t shown = static_cast<int64_t>(sound.header.sample_rate) * kShownSeconds;
        AudioData data = AudioProcessing::ReadAudio(file, 0, shown + 1);  // one more says whether it goes on
        if (!data.valid) {
            sound.error = "Cannot read the recording: " + data.error_message;
            return sound;
        }
        sound.cut = static_cast<int64_t>(data.samples.size()) > shown;
        if (sound.cut) data.samples.resize(static_cast<size_t>(shown));
        sound.sample_rate = data.sample_rate;
        sound.peaks = PeaksOf(data.samples);
        sound.level = LevelText(LevelOf(data.samples));
        const auto decoded = static_cast<int64_t>(data.samples.size());
        const int64_t frames = sound.cut ? sound.header.frames : decoded;
        sound.length = frames > 0 ? SoundLengthText(static_cast<double>(frames) / sound.sample_rate) + kDot +
                                        Counted(frames, "sample")
                                  : "more than " + SoundLengthText(kShownSeconds);
        sound.format = (type ? std::string(type->name) : std::string("Audio")) + kDot +
                       std::to_string(sound.sample_rate) + " Hz" + kDot + ChannelsText(sound.header.channels);
        if (!sound.header.sample_format.empty()) sound.format += kDot + sound.header.sample_format;
        sound.samples = std::make_shared<const std::vector<float>>(std::move(data.samples));
    } catch (const std::exception& e) {
        sound.error = std::string("Cannot read the recording: ") + e.what();
    }
    return sound;
}

std::optional<GraphMel> FindGraphMel(const std::vector<::gui::MLNode>& nodes, const std::vector<::gui::NodeLink>& links,
                                     const std::string& graph_name) {
    for (const auto& input : nodes) {
        if (input.type != ::gui::NodeType::DataInput) continue;
        GraphMel mel;
        int id = -1;
        const auto found = audio_input_view::FindFeatureAfterInput(nodes, links, input.id, mel.config, &id);
        const auto node = std::find_if(nodes.begin(), nodes.end(), [id](const ::gui::MLNode& n) { return n.id == id; });
        if (node == nodes.end() || node->type != ::gui::NodeType::MelSpectrogram) continue;
        mel.node = node->name;
        mel.graph = graph_name;
        if (found == audio_input_view::FeatureAfterInput::Invalid) mel.error = ReadAudioFeatureNode(*node, mel.config);
        if (const auto rate = input.parameters.find("sample_rate"); rate != input.parameters.end())
            mel.sample_rate = std::max(0, std::atoi(rate->second.c_str()));
        mel.key = graph_name + '\n' + node->name + '\n' + std::to_string(mel.sample_rate) + '\n' +
                  audio_input_view::FeatureNodeKey(nodes, found, id);
        return mel;
    }
    return std::nullopt;
}

audio::AudioFeatureSpec FinerSpec(int sample_rate) {
    audio::AudioFeatureSpec spec;
    spec.sample_rate = sample_rate;
    spec.n_fft = 1 << std::clamp(static_cast<int>(std::lround(std::log2(std::max(1, sample_rate) * 0.032))), 5, 14);
    spec.win_length = spec.n_fft;
    spec.hop_length = spec.n_fft / 4;
    spec.n_mels = 40;
    spec.scale = audio::FeatureScale::Decibel;
    spec.top_db = 80.0f;
    return spec;
}

Mel FinerMel(const Sound& sound) {
    AudioPreprocessingConfig config;
    config.has_feature_node = true;
    config.feature_type = AudioFeatureType::MelSpectrogram;
    config.spec = FinerSpec(sound.sample_rate);
    return Compute(sound, config, sound.sample_rate, "",
                   kDot + std::string("a view setting only, the graph is unchanged"));
}

Mel MelOfGraph(const Sound& sound, const GraphMel& graph) {
    const std::string prefix = (graph.graph.empty() ? "" : graph.graph + "'s ") + graph.node + ": ";
    if (!graph.error.empty()) return {"No Mel: " + graph.error, {}, prefix + "its settings are wrong"};
    AudioPreprocessingConfig config = graph.config;
    config.deltas = AudioDeltas::None;  // the picture is the Mel itself
    config.options.frame_values = {};
    const int rate = graph.sample_rate > 0 ? graph.sample_rate : sound.sample_rate;
    std::string suffix;
    if (rate != sound.sample_rate)
        suffix += kDot + std::string("at ") + std::to_string(rate) + " Hz, as its Data Input reads it";
    if (graph.config.deltas != AudioDeltas::None) suffix += kDot + std::string("its deltas are not shown");
    if (graph.config.options.frame_values.Count() > 0) suffix += kDot + std::string("its extra values are not shown");
    return Compute(sound, config, rate, prefix, suffix);
}

}  // namespace cyxwiz::clip
