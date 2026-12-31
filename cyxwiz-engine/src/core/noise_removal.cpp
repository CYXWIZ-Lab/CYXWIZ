#include "noise_removal.h"

#include "audio_features.h"
#include "graph_node_factory.h"
#include "graph_topology_utils.h"
#include "node_value_reader.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace cyxwiz {

namespace {

int SamplesOf(float milliseconds, int sample_rate) {
    return static_cast<int>(std::floor(static_cast<double>(milliseconds) * sample_rate / 1000.0 + 0.5));
}

}  // namespace

const ::gui::NodeLink* ClipsWireInto(const ::gui::MLNode& node, const ::gui::NodePin* pin,
                                     const std::vector<::gui::MLNode>& nodes, const std::vector<::gui::NodeLink>& links) {
    if (!pin) return nullptr;
    const auto wire = std::find_if(links.begin(), links.end(), [&](const ::gui::NodeLink& link) {
        return link.to_node == node.id && link.to_pin == pin->id;
    });
    if (wire == links.end()) return nullptr;
    const auto from = std::find_if(nodes.begin(), nodes.end(),
                                   [&](const ::gui::MLNode& other) { return other.id == wire->from_node; });
    if (from == nodes.end()) return nullptr;
    switch (from->type) {
        case ::gui::NodeType::DataInput:
        case ::gui::NodeType::DataSplit:
        case ::gui::NodeType::DataLoader:
        case ::gui::NodeType::VoiceActivity:
        case ::gui::NodeType::EvenLevel:
        case ::gui::NodeType::AudioAugmentation: break;
        default: return nullptr;
    }
    const auto leaves = std::find_if(from->outputs.begin(), from->outputs.end(),
                                     [&](const ::gui::NodePin& out) { return out.id == wire->from_pin; });
    if (leaves == from->outputs.end() || leaves->type == ::gui::PinType::Labels) return nullptr;
    const ::gui::MLNode* source =
        from->type == ::gui::NodeType::DataInput ? &*from : ::gui::DataInputUpstreamOf(*from, nodes, links);
    if (!source) return nullptr;
    const auto category = source->parameters.find("file_category");
    return category != source->parameters.end() && category->second == "audio" ? &*wire : nullptr;
}

std::string ReadApplyMask(const std::map<std::string, std::string>& parameters, ApplyMaskSettings& settings) {
    // The frames are a Spectrogram's: read by its own rule.
    ::gui::MLNode frames{};
    frames.type = ::gui::NodeType::Spectrogram;
    for (const char* name : {"n_fft", "win_length", "hop_length", "window", "center", "pad_mode"})
        if (const auto held = parameters.find(name); held != parameters.end()) frames.parameters.insert(*held);
    AudioPreprocessingConfig read_frames;
    std::string error = ReadAudioFeatureNode(frames, read_frames);
    settings.frames = read_frames.spec;
    NodeValueReader read{parameters, std::move(error)};
    read.Choice(kMaskKindParameter, kMaskKindWords, settings.kind);
    read.Flag(kSoundGradientParameter, settings.sound_gradient);
    return read.error;
}

void KeepMaskFrames(const audio::AudioFeatureSpec& frames, std::map<std::string, std::string>& parameters) {
    parameters["n_fft"] = std::to_string(frames.n_fft);
    parameters["win_length"] = std::to_string(frames.WinLength());
    parameters["hop_length"] = std::to_string(frames.HopLength());
    parameters["window"] = kAudioWindowWords[static_cast<size_t>(frames.window)];
    parameters["center"] = frames.center ? "true" : "false";
    parameters["pad_mode"] = kAudioPadWords[static_cast<size_t>(frames.pad_mode)];
}

const ::gui::MLNode* MaskFeatureNodeOf(const ::gui::MLNode& apply_mask, const std::vector<::gui::MLNode>& nodes,
                                       const std::vector<::gui::NodeLink>& links) {
    if (apply_mask.inputs.empty()) return nullptr;
    const int pin = apply_mask.inputs.front().id;
    const auto wire = std::find_if(links.begin(), links.end(), [pin](const ::gui::NodeLink& l) { return l.to_pin == pin; });
    if (wire == links.end()) return nullptr;
    const auto before = CollectAncestorNodeIds(wire->from_node, LinksOfRows(nodes, links));
    const auto feature = std::find_if(nodes.begin(), nodes.end(), [&](const ::gui::MLNode& node) {
        return IsAudioFeatureNode(node.type) && (node.id == wire->from_node || before.count(node.id) > 0);
    });
    return feature == nodes.end() ? nullptr : &*feature;
}

std::string MaskKindNote(const ApplyMaskSettings& settings) {
    const std::string values = std::to_string(settings.MaskColumns());
    return settings.kind == ApplyMaskModule::MaskKind::Complex
               ? "Two values for each frequency: " + values +
                     " a frame. It can also mend the phase, and needs a stronger model."
               : "One value for each frequency: " + values + " a frame. The last layer before it: " + values +
                     " units and a Sigmoid.";
}

bool InverseIsRoughAtTheEnd(const audio::AudioFeatureSpec& frames) {
    return frames.window == audio::WindowType::Hann && 2 * frames.HopLength() >= frames.WinLength();
}

std::string ReadSiSdrLoss(const std::map<std::string, std::string>& parameters, bool& zero_mean) {
    NodeValueReader read{parameters};
    read.Flag(kZeroMeanParameter, zero_mean);
    return read.error;
}

std::string ReadStftLoss(const std::map<std::string, std::string>& parameters, StftLossSettings& settings) {
    NodeValueReader read{parameters};
    const auto weight = [&read](const char* name, float& out) {
        read.Real(name, out);
        if (out < 0.0f) read.Refuse(name, read.Text(name), "0 or more");
    };
    weight("convergence_weight", settings.options.convergence_weight);
    weight("magnitude_weight", settings.options.magnitude_weight);
    if (settings.options.convergence_weight == 0.0f && settings.options.magnitude_weight == 0.0f)
        read.Refuse("magnitude_weight", read.Text("magnitude_weight"),
                    "above 0 when convergence_weight is 0 (there is nothing to learn from otherwise)");
    for (StftLossSettings::Resolution& resolution : settings.resolutions) {
        read.Real(resolution.window, resolution.window_ms);
        if (!(resolution.window_ms > 0.0f && resolution.window_ms <= 1000.0f))
            read.Refuse(resolution.window, read.Text(resolution.window), "above 0 and at most 1000");
        read.Real(resolution.hop, resolution.hop_ms);
        if (!(resolution.hop_ms > 0.0f && resolution.hop_ms <= resolution.window_ms))
            read.Refuse(resolution.hop, read.Text(resolution.hop),
                        std::string("above 0 and at most ") + resolution.window);
    }
    return read.error;
}

std::vector<StftResolution> StftLossResolutions(const StftLossSettings& settings, int sample_rate) {
    std::vector<StftResolution> resolutions;
    for (const StftLossSettings::Resolution& of : settings.resolutions) {
        StftResolution resolution{1, SamplesOf(of.window_ms, sample_rate), SamplesOf(of.hop_ms, sample_rate)};
        while (resolution.n_fft < resolution.win_length) resolution.n_fft *= 2;
        resolutions.push_back(resolution);
    }
    return resolutions;
}

std::string StftLossRefusal(const StftLossSettings& settings, int sample_rate) {
    if (sample_rate <= 0) return "the recordings' sample rate is not known: load them first";
    const std::vector<StftResolution> resolutions = StftLossResolutions(settings, sample_rate);
    for (size_t i = 0; i < resolutions.size(); ++i) {
        const StftResolution& resolution = resolutions[i];
        const StftLossSettings::Resolution& of = settings.resolutions[i];
        if (resolution.win_length >= 2 && resolution.hop_length >= 1) continue;
        const bool window = resolution.win_length < 2;
        return std::string(window ? of.window : of.hop) + " is less than " + (window ? "2 samples" : "1 sample") + " at " +
               std::to_string(sample_rate) + " Hz: make it longer";
    }
    return {};
}

std::string StftLossRateNote(const StftLossSettings& settings, int sample_rate) {
    const std::string always = "In milliseconds, so they fit any sample rate.";
    if (sample_rate <= 0 || !StftLossRefusal(settings, sample_rate).empty()) return always;
    std::string text = "At " + std::to_string(sample_rate) + " Hz: FFT ";
    const std::vector<StftResolution> resolutions = StftLossResolutions(settings, sample_rate);
    for (size_t i = 0; i < resolutions.size(); ++i)
        text += (i == 0 ? "" : i + 1 == resolutions.size() ? " and " : ", ") + std::to_string(resolutions[i].n_fft);
    return text + ". " + always;
}

}  // namespace cyxwiz
