// A graph that takes noise out of recordings, at Compile (TOFIX251 251.21d):
//
//   Data Loader -> Audio Augmentation -> Spectrogram -> Normalize -> layers -> Apply Mask (Mask)
//                                     \-------------------------------------> Apply Mask (Sound)
//   Data Loader -> Targets of the losses, which read the Apply Mask's sound
//
// The batch then holds the sound itself beside the features, in parts bound to
// the pins the sounds leave by, and no labels. Two things make or break such a
// run: the clean clips must be exactly what enters the Audio Augmentation (its
// gain is on both sides; a Voice Activity before it has cut both), and
// something must be added between them and the model.

#include "graph_compiler.h"

#include "audio_features.h"
#include "error_codes.h"
#include "graph_compiler_dataset_hooks.h"
#include "graph_node_factory.h"
#include "loss_node_types.h"
#include "noise_removal.h"
#include "paired_speech_text.h"
#include "sequence_paths.h"

#include <algorithm>
#include <string>
#include <string_view>
#include <vector>

namespace cyxwiz {

namespace {

const gui::MLNode* NodeById(const std::vector<gui::MLNode>& nodes, int id) {
    const auto found = std::find_if(nodes.begin(), nodes.end(), [id](const gui::MLNode& n) { return n.id == id; });
    return found == nodes.end() ? nullptr : &*found;
}

const gui::NodeLink* LinkInto(const std::vector<gui::NodeLink>& links, const gui::NodePin* pin) {
    if (!pin) return nullptr;
    const auto found =
        std::find_if(links.begin(), links.end(), [pin](const gui::NodeLink& l) { return l.to_pin == pin->id; });
    return found == links.end() ? nullptr : &*found;
}

const gui::NodePin* InputOf(const gui::MLNode& node, size_t index) {
    return index < node.inputs.size() ? &node.inputs[index] : nullptr;
}

std::string Quoted(const gui::MLNode* node) { return "'" + (node ? node->name : std::string("a node")) + "'"; }

void Report(TrainingConfiguration& config, IssueLevel level, const gui::MLNode& on, std::string words,
            const char* code) {
    config.issues.push_back({level, on.id, on.name, std::move(words), code});
}

// The nodes of `type` on the training path.
std::vector<const gui::MLNode*> OnPath(const TrainingConfiguration& config, const std::vector<gui::MLNode>& nodes,
                                       gui::NodeType type) {
    std::vector<const gui::MLNode*> found;
    for (const CompiledGraphNode& planned : config.graph_plan.nodes)
        if (planned.type == type)
            if (const gui::MLNode* node = NodeById(nodes, planned.node_id)) found.push_back(node);
    return found;
}

// Why a loss's Targets cannot train on the clips as they are wired; empty when
// they can. `enters` brings the Audio Augmentation its clips.
std::string CleanTargetsRefusal(const gui::MLNode& loss, const gui::NodeLink& wire, const gui::MLNode* augmentation,
                                const gui::NodeLink* enters, const std::vector<gui::MLNode>& nodes) {
    const gui::MLNode* from = NodeById(nodes, wire.from_node);
    if (!augmentation)
        return Quoted(&loss) + " compares the model with the clips themselves, and the model hears the same clips: "
               "nothing adds noise between them. Put an Audio Augmentation with noise after " + Quoted(from) +
               ", and let the model read its output";
    const gui::MLNode* feeder = enters ? NodeById(nodes, enters->from_node) : nullptr;
    if (from == augmentation)
        return Quoted(&loss) + " takes its Targets from " + Quoted(augmentation) + ", the sound the model hears: nothing "
               "adds noise between them. Wire Targets from " +
               (feeder ? Quoted(feeder) + ", which feeds its Audio pin" : "what feeds its Audio pin");
    if (enters && wire.from_pin != enters->from_pin)
        return Quoted(&loss) + " must compare with the clips as they enter " + Quoted(augmentation) + ": its Targets come "
               "from " + Quoted(from) + ", and " + Quoted(feeder) + " feeds the Audio pin there. Wire Targets from " +
               Quoted(feeder);
    return {};
}

}  // namespace

std::map<int, std::vector<size_t>> GraphCompiler::CompileSoundParts(const std::vector<gui::MLNode>& nodes,
                                                                    const std::vector<gui::NodeLink>& links,
                                                                    TrainingConfiguration& config) const {
    std::map<int, std::vector<size_t>> shapes;
    const auto refuse = [&config](const gui::MLNode& on, std::string words) {
        Report(config, IssueLevel::Error, on, std::move(words), errors::Compiler::InvalidConnectivity);
    };
    const auto masks = OnPath(config, nodes, gui::NodeType::ApplyMask);
    const auto augmentations = OnPath(config, nodes, gui::NodeType::AudioAugmentation);
    const gui::MLNode* augmentation = augmentations.empty() ? nullptr : augmentations.front();
    const gui::NodeLink* enters = augmentation ? LinkInto(links, InputOf(*augmentation, 0)) : nullptr;

    // The losses on the clips themselves. A sound loss reads nothing else.
    const gui::MLNode* on_clips = nullptr;
    const gui::MLNode* on_other = nullptr;
    const gui::NodeLink* clean = enters;
    bool sound_loss_refused = false;
    for (CompiledLoss& loss : config.losses) {
        const gui::MLNode* node = NodeById(nodes, loss.node_id);
        if (!node) continue;
        const gui::NodePin* targets = LossTargetsPin(*node);
        const gui::NodeLink* wire =
            LossReadsTargetLengths(loss.type) ? ClipsWireInto(*node, targets, nodes, links) : nullptr;
        if (!wire) {
            on_other = node;
            const gui::NodeLink* other = IsSoundLossType(loss.type) ? LinkInto(links, targets) : nullptr;
            if (!other) continue;  // no sound loss, or an unwired pin: the required-input check's
            const bool speech = config.HasFields();
            refuse(*node, Quoted(node) + " compares the prediction with clean clips, and its Targets come from " +
                              Quoted(NodeById(nodes, other->from_node)) +
                              (speech ? ", which gives paired speech: open the recordings as Audio, and wire Targets from "
                                        "what feeds an Audio Augmentation's Audio pin"
                                      : ", which gives no sound: wire them from what feeds the Audio Augmentation's Audio "
                                        "pin"));
            sound_loss_refused = true;
            continue;
        }
        if (std::string refusal = CleanTargetsRefusal(*node, *wire, augmentation, enters, nodes); !refusal.empty())
            refuse(*node, std::move(refusal));
        if (const auto reduction = node->parameters.find("reduction");
            reduction != node->parameters.end() && reduction->second == "none")
            Report(config, IssueLevel::Error, *node,
                   "Reduction none gives a value per sample; training needs one number: choose mean or sum",
                   errors::Compiler::InvalidParameter);
        if (!on_clips) on_clips = node;
        if (!clean) clean = wire;
        loss.target_part = kCleanPart;
        loss.target_padded = true;
    }

    for (const gui::MLNode* mask : masks) {
        const gui::NodePin* pin = InputOf(*mask, 1);
        const gui::NodeLink* sound = LinkInto(links, pin);
        const gui::MLNode* from = sound ? NodeById(nodes, sound->from_node) : nullptr;
        // An unwired pin is the required-input check's; a second mask may
        // clean what the first one gave.
        if (!from || from == augmentation || from->type == gui::NodeType::ApplyMask) continue;
        if (!augmentation && on_clips && ClipsWireInto(*mask, pin, nodes, links)) continue;  // refused at the loss
        refuse(*mask, Quoted(mask) + " cleans the sound the model heard, and its Sound comes from " + Quoted(from) +
                          (augmentation ? ": wire it from " + Quoted(augmentation) + "'s output"
                                        : ": wire it from the output of an Audio Augmentation that adds noise"));
    }
    if (!on_clips) {
        // Its sound trains nothing yet: a loss refused above says why.
        if (!masks.empty() && !sound_loss_refused)
            refuse(*masks.front(), Quoted(masks.front()) + " gives sound, and no loss compares it with the clean clips: "
                                       "wire it to the Prediction of an SI-SDR Loss or a Multi-Resolution STFT Loss, and "
                                       "that loss's Targets from what feeds the Audio Augmentation's Audio pin");
        return shapes;
    }
    if (on_other && !sound_loss_refused)
        refuse(*on_other, Quoted(on_other) + " reads the labels, and " + Quoted(on_clips) + " the clean clips: a run "
                              "trains on one of them. Remove one, or give each a graph of its own");

    // The parts, each on the pin its sound leaves by.
    const gui::MLNode* feature = nullptr;
    for (const CompiledGraphNode& planned : config.graph_plan.nodes)
        if (!feature && IsAudioFeatureNode(planned.type)) feature = NodeById(nodes, planned.node_id);
    const auto clips = GraphAudioClipsOf(config.dataset_name);
    const std::vector<size_t> waves =
        clips && clips->samples > 0 ? std::vector<size_t>{static_cast<size_t>(clips->samples), 1} : std::vector<size_t>{};
    const auto part = [&](const char* name, int node_id, int pin_id, FieldRole role, bool padded) {
        CompiledFieldPin field;
        field.name = name;
        field.pin_id = pin_id;
        field.role = role;
        field.lengths_padded = padded;
        field.dtype = DataType::Float32;
        field.node_id = node_id;
        if (std::string_view(name) != kSpeechAudioField) field.sample_shape = waves;
        config.fields.push_back(std::move(field));
    };
    const bool heard_known = augmentation && !augmentation->outputs.empty();
    const int heard_node = heard_known ? augmentation->id : clean->from_node;
    const int heard_pin = heard_known ? augmentation->outputs.front().id : clean->from_pin;
    const bool features = feature && !feature->outputs.empty();
    // Clips of one length are read to their end, silence and all, as without
    // the other parts; whole clips each to its own.
    part(kSpeechAudioField, features ? feature->id : heard_node, features ? feature->outputs.front().id : heard_pin,
         FieldRole::Input, clips && clips->clip_mode == AudioClipMode::Whole);
    // Without a mask that reads it, the SI-SDR gain alone does: also where the
    // model reads the waveform, which a Normalize may have scaled.
    part(kSoundPart, heard_node, heard_pin,
         std::any_of(masks.begin(), masks.end(),
                     [&](const gui::MLNode* mask) {
                         const gui::NodeLink* sound = LinkInto(links, InputOf(*mask, 1));
                         return sound && sound->from_pin == heard_pin;
                     })
             ? FieldRole::Input
             : FieldRole::Unwired,
         true);
    part(kCleanPart, clean->from_node, clean->from_pin, FieldRole::Target, true);
    config.field_node_id = clean->from_node;
    config.audio_preprocessing.reads_waves = true;
    config.target.value_kind = TargetValueKind::Sound;

    if (!waves.empty()) shapes[heard_pin] = shapes[clean->from_pin] = waves;
    return shapes;
}

std::vector<size_t> GraphCompiler::CompileApplyMask(const gui::MLNode& node, const std::vector<gui::MLNode>& nodes,
                                                    const std::vector<gui::NodeLink>& links,
                                                    const std::unordered_map<int, std::vector<size_t>>& pin_shapes,
                                                    TrainingConfiguration& config, CompiledLayer& layer) const {
    const auto refuse = [&](std::string words, const char* code) {
        Report(config, IssueLevel::Error, node, Quoted(&node) + std::move(words), code);
    };
    const auto shape_from = [&](const gui::NodeLink* link) {
        const auto found = link ? pin_shapes.find(link->from_pin) : pin_shapes.end();
        return found == pin_shapes.end() ? std::vector<size_t>{} : found->second;
    };
    // As long as the sound it cleans; its own refusal is CompileSoundParts'.
    const std::vector<size_t> cleaned = shape_from(LinkInto(links, InputOf(node, 1)));
    const gui::NodeLink* mask = LinkInto(links, InputOf(node, 0));
    if (!mask) return cleaned;

    // The frames are its Spectrogram's.
    const gui::MLNode* feature = MaskFeatureNodeOf(node, nodes, links);
    if (!feature) {
        refuse(" puts its mask on the frequencies of a Spectrogram, and none leads to its Mask pin: read the noisy "
               "sound with a Spectrogram, and make the mask from it",
               errors::Compiler::InvalidConnectivity);
        return cleaned;
    }
    if (feature->type != gui::NodeType::Spectrogram) {
        refuse(" puts its mask on the frequencies of a Spectrogram, and the model reads " + Quoted(feature) +
                   ", whose values are no frequencies to put it on: use a Spectrogram there",
               errors::Compiler::InvalidConnectivity);
        return cleaned;
    }
    AudioPreprocessingConfig read;
    if (!ReadAudioFeatureNode(*feature, read).empty()) return cleaned;  // refused at the Spectrogram
    if (read.deltas != AudioDeltas::None) {
        refuse(" puts its mask on the frequencies of " + Quoted(feature) + ", and the deltas it adds are no frequencies: "
                   "set Deltas there to None",
               errors::Compiler::InvalidParameter);
        return cleaned;
    }
    ApplyMaskSettings settings;
    if (const std::string error = ReadApplyMask(node.parameters, settings); !error.empty()) {
        refuse(": " + error, errors::Compiler::InvalidParameter);
        return cleaned;
    }
    settings.frames = read.spec;
    if (const std::string error = audio::ValidateInverseStft(settings.frames); !error.empty()) {
        refuse(" cannot turn the frames of " + Quoted(feature) + " back into sound: " + error,
               errors::Compiler::InvalidParameter);
        return cleaned;
    }
    KeepMaskFrames(settings.frames, layer.parameters);
    const gui::NodeLink* sound = LinkInto(links, InputOf(node, 1));
    const gui::MLNode* cleans = sound ? NodeById(nodes, sound->from_node) : nullptr;
    layer.parameters[kSoundGradientParameter] = cleans && cleans->type == gui::NodeType::ApplyMask ? "true" : "false";
    if (InverseIsRoughAtTheEnd(settings.frames))
        Report(config, IssueLevel::Warning, *feature,
               Quoted(feature) + " has a hop of " + std::to_string(settings.frames.HopLength()) + " for a window of " +
                   std::to_string(settings.frames.WinLength()) + ", and " + Quoted(&node) + " turns its frames back into "
                   "sound: with a hop of half the window or more, a small error of the mask grows large in a clip's last "
                   "samples. Set Hop length to a quarter of the window, " +
                   std::to_string(std::max(1, settings.frames.WinLength() / 4)),
               errors::Compiler::InvalidParameter);

    // One row a frame, one value a frequency.
    const gui::MLNode* from = NodeById(nodes, mask->from_node);
    const std::vector<size_t> given = shape_from(mask);
    const size_t wanted = settings.MaskColumns();
    if (!given.empty() && given.size() != 2) {
        std::string text;
        for (const size_t size : given) text += (text.empty() ? "" : ", ") + std::to_string(size);
        refuse(" needs a row of " + std::to_string(wanted) + " values for each frame of " + Quoted(feature) + ", and " +
                   Quoted(from) + " gives [" + text + "] a clip: keep the frames (an LSTM or GRU that returns its "
                   "sequences, then a Time Distributed layer and not a Dense)",
               errors::Compiler::TensorShapeMismatch);
        return cleaned;
    }
    if (given.size() == 2 && given.back() != wanted) {
        const bool complex = settings.kind == ApplyMaskModule::MaskKind::Complex;
        refuse(" needs " + std::to_string(wanted) + " values a frame, " + (complex ? "two" : "one") +
                   " for each frequency of " + Quoted(feature) + " (N FFT " + std::to_string(settings.frames.n_fft) +
                   "), and " + Quoted(from) + " gives " + std::to_string(given.back()) + ": set the units of the last "
                   "layer before it to " + std::to_string(wanted),
               errors::Compiler::TensorShapeMismatch);
        return cleaned;
    }
    const size_t frames = config.input_shape.size() == 2 ? config.input_shape.front() : 0;
    const SequencePaths paths = ResolveSequencePaths(config);
    const auto path = paths.outputs.find(mask->from_node);
    const bool fewer = path != paths.outputs.end() && path->second.origin && !path->second.windows.empty();
    if (fewer || (given.size() == 2 && frames > 0 && given.front() != frames)) {
        const std::string changes =
            fewer ? "'" + config.layers[path->second.windows.back().layer].name + "' changes the number of frames"
                  : Quoted(from) + " gives " + std::to_string(given.front()) + " rows for " + std::to_string(frames) +
                        " frames";
        refuse(" needs one row of the mask for each frame of " + Quoted(feature) + ", and " + changes +
                   ": use padding 'same' and stride 1 in the layers before it",
               errors::Compiler::TensorShapeMismatch);
    }
    return cleaned;
}

void GraphCompiler::CheckNoiseRemoval(const std::vector<gui::MLNode>& nodes, TrainingConfiguration& config) const {
    const AudioPreprocessingConfig& sound = config.audio_preprocessing;
    const auto clips = GraphAudioClipsOf(config.dataset_name);
    const gui::MLNode* deaf_to_level = nullptr;  // the first loss, while none sees how loud the prediction is
    bool level_seen = false;
    for (const CompiledLoss& loss : config.losses) {
        const gui::MLNode* node = NodeById(nodes, loss.node_id);
        if (!node) continue;
        const auto refuse = [&](const std::string& words) {
            Report(config, IssueLevel::Error, *node, Quoted(node) + ": " + words, errors::Compiler::InvalidParameter);
        };
        if (loss.type == gui::NodeType::SISDRLoss) {
            bool zero_mean = false;
            if (const std::string error = ReadSiSdrLoss(loss.params, zero_mean); !error.empty()) refuse(error);
            if (!deaf_to_level) deaf_to_level = node;
            continue;
        }
        level_seen = true;
        if (loss.type != gui::NodeType::MultiResolutionStftLoss) continue;
        StftLossSettings settings;
        std::string error = ReadStftLoss(loss.params, settings);
        const int rate = clips ? clips->sample_rate : 0;
        if (error.empty() && rate > 0) error = StftLossRefusal(settings, rate);
        if (!error.empty()) {
            refuse(error);
            continue;
        }
        if (rate <= 0) continue;
        // Half a window is mirrored past each end of a clip.
        const std::vector<StftResolution> resolutions = StftLossResolutions(settings, rate);
        const auto longest = std::max_element(resolutions.begin(), resolutions.end(),
                                              [](const auto& a, const auto& b) { return a.n_fft < b.n_fft; });
        const bool whole = clips->clip_mode == AudioClipMode::Whole && clips->shortest > 0;
        const int64_t samples = whole ? clips->shortest : clips->samples;
        if (samples <= 0 || samples > longest->n_fft / 2) continue;
        const std::string name = settings.resolutions[static_cast<size_t>(longest - resolutions.begin())].name;
        refuse("its " + name + " window needs clips of more than " + std::to_string(longest->n_fft / 2) +
               " samples, and " + (whole ? "the shortest recording has " : "the clips have ") + std::to_string(samples) +
               ": make that window shorter, or " + (whole ? "take the shortest recordings out" : "the clips longer"));
    }
    if (!UsesSoundTargets(config)) return;

    if (deaf_to_level && !level_seen)
        Report(config, IssueLevel::Warning, *deaf_to_level,
               Quoted(deaf_to_level) + " does not see how loud the prediction is, and no other loss does, so the level can "
                   "drift: add a Multi-Resolution STFT Loss, or an L1 Loss with a small Weight, on the same prediction",
               errors::Compiler::GenericIssue);

    const auto augmentations = OnPath(config, nodes, gui::NodeType::AudioAugmentation);
    if (!sound.has_augmentation || augmentations.empty()) return;  // refused at the losses, or its settings are
    const gui::MLNode& augmentation = *augmentations.front();
    const AudioAugmentationSpec& spec = sound.augmentation;
    if (!spec.AddsSound()) {
        const bool unwired = spec.recorded_noise_probability > 0.0f && spec.noise_dataset.empty();
        Report(config, IssueLevel::Error, augmentation,
               Quoted(&augmentation) + " adds no noise and no room, so the model hears the clean clips and has nothing to "
                   "take out: " +
                   (unwired ? "wire a Data Input with noise recordings to its Noise pin, or give Gaussian noise or Room a "
                              "probability above 0"
                            : "give its Gaussian noise, Recorded noise or Room a probability above 0"),
               errors::Compiler::InvalidParameter);
    } else if (!sound.AugmentsHeldOut()) {
        const bool validation = config.val_ratio > 0.0f || config.dataset_roles.dev.IsSupplied();
        const bool test = config.test_ratio > 0.0f || config.dataset_roles.test.IsSupplied();
        if (validation || test)
            Report(config, IssueLevel::Error, augmentation,
                   Quoted(&augmentation) + " changes the Train clips only, so " +
                       (validation && test ? "Validation and Test" : validation ? "Validation" : "Test") +
                       " would hear clean recordings, with nothing to take out: set its Applies to setting to Train, "
                       "Validation and Test",
                   errors::Compiler::InvalidParameter);
    }
    if (spec.OnFeatures())
        Report(config, IssueLevel::Warning, augmentation,
               Quoted(&augmentation) + " also masks frequencies and frames, which hides from the model what it has to "
                   "clean: set the probabilities of its Frequency masks and Time masks to 0",
               errors::Compiler::GenericIssue);
}

}  // namespace cyxwiz
