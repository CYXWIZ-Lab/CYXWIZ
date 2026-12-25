#include "speak_model.h"

#include "algorithms/arrayfire_host_materialization.h"
#include "audio_clip_policy.h"
#include "audio_normalize.h"
#include "audio_preparation.h"
#include "dataset_batcher.h"
#include "graph_executable_model.h"
#include "model_builder.h"
#include "model_graph_compile.h"
#include "normalize_divisor.h"
#include "path_text.h"
#include "pitch_statistics.h"
#include "sequence_length_readers.h"
#include "training_checkpoint.h"
#include "training_pass.h"
#include "transformer_configuration_policy.h"

#include <arrayfire.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace cyxwiz {

namespace {

[[noreturn]] void CannotSpeak(const std::string& why) { throw std::runtime_error("This model cannot speak: " + why); }

void RequireNotCancelled(const SpeakCancel& cancel) {
    if (cancel && cancel()) throw std::runtime_error("Loading was cancelled");
}

std::string NumberText(double value) {
    std::ostringstream text;
    text << value;
    return text.str();
}

// The stored graph without the names of its datasets: a set loaded under the
// same name in this Engine is another run's, and Compile would read it.
std::string WithoutDatasetNames(const std::string& graph_json) {
    auto document = nlohmann::json::parse(graph_json, nullptr, false);
    if (!document.is_object() || !document.contains("nodes") || !document["nodes"].is_array()) return graph_json;
    for (auto& node : document["nodes"])
        if (node.is_object() && node.contains("parameters") && node["parameters"].is_object())
            node["parameters"].erase("dataset_name");
    return document.dump();
}

// The samples `frames` frames of `spec` come back as (audio::InverseStft).
int64_t SamplesOf(const audio::AudioFeatureSpec& spec, int64_t frames) {
    return spec.n_fft - (spec.center ? 2 * (spec.n_fft / 2) : 0) + spec.HopLength() * (frames - 1);
}

// "3 characters", "1 character".
std::string Count(size_t count, const char* one) {
    return std::to_string(count) + " " + one + (count == 1 ? "" : "s");
}

std::string Quoted(const std::vector<std::string>& names) {
    std::string text;
    for (size_t i = 0; i < names.size() && i < 10; ++i) text += (i ? ", '" : "'") + names[i] + "'";
    return text + (names.size() > 10 ? ", ..." : "");
}

std::vector<float> HostValues(const af::array& values, const char* what) {
    std::vector<float> host(static_cast<size_t>(values.elements()));
    MaterializeArrayFireToHost(values, host.data(), ArrayFireHostSyncCategory::OutputMaterialization,
                               "SpeakModel::Speak", "arrayfire_spoken_audio", "output_materialization", what);
    return host;
}

}  // namespace

SpeakModel::SpeakModel() = default;
SpeakModel::~SpeakModel() {
    // The weights are freed on the device that holds them, whatever this thread was on.
    try {
        if (model_) ActivateDevice();
    } catch (const std::exception&) {  // the device is gone, and its memory with it
    }
}

void SpeakModel::ActivateDevice() const {
    const auto activation = Device(device_.type, device_.device_id).ActivateExact(false);
    if (!activation.success)
        throw std::runtime_error("Cannot use the model's device: " + activation.message +
                                 ". Choose an available device in Preferences > Devices and load the model again.");
}

std::unique_ptr<SpeakModel> SpeakModel::Load(const std::filesystem::path& checkpoint_path, const SpeakCancel& cancel,
                                             const SpeakProgress& progress) {
    std::unique_ptr<SpeakModel> loaded(new SpeakModel);
    if (const auto selected = Device::GetProcessDevice()) {
        loaded->device_ = *selected;
        loaded->ActivateDevice();
    } else if (const auto* current = Device::GetCurrentDevice()) {
        loaded->device_ = {current->GetType(), current->GetDeviceId()};
    }
    RequireNotCancelled(cancel);

    if (progress) progress("Reading the checkpoint", 0, 3);
    std::string error;
    const auto checkpoint = OpenChosenCheckpoint(checkpoint_path, error);
    if (!checkpoint) throw std::runtime_error(error);
    RequireNotCancelled(cancel);

    if (progress) progress("Compiling its graph", 1, 3);
    if (checkpoint->Identity().graph_json.empty())
        CannotSpeak("its checkpoint does not hold the graph it was trained with (an older Engine saved it). Train "
                    "again");
    if (!CompileModelGraph(WithoutDatasetNames(checkpoint->Identity().graph_json), loaded->config_, error))
        CannotSpeak("the graph in its checkpoint does not compile in this Engine. " + error);
    loaded->speak_ = BuildSpeakPlan(loaded->config_);
    loaded->facts_.checkpoint = checkpoint->Path();
    loaded->facts_.mel_output = loaded->speak_.mel_output;
    if (!loaded->config_.mel_to_audio.empty()) {
        const CompiledMelToAudio& node = loaded->config_.mel_to_audio.front();
        loaded->facts_.start.griffin_lim_steps = node.griffin_lim_steps;
        loaded->facts_.start.momentum = node.momentum;
        loaded->facts_.start.refine_steps = node.refine_steps;
    }
    loaded->ReadPreparation(*checkpoint);
    RequireNotCancelled(cancel);

    if (progress) progress("Building the model and loading the weights", 2, 3);
    auto built = BuildExecutableFromConfig(loaded->config_, checkpoint->Preparation().label_policy.get());
    if (!built.ok() || !built.model) CannotSpeak("its graph cannot be built. " + built.error_message);
    auto* graph = dynamic_cast<GraphExecutableModel*>(built.model.get());
    if (!graph) CannotSpeak("its graph has no Length Regulator to run");
    built.model.release();
    loaded->model_.reset(graph);
    if (!checkpoint->LoadModel(*graph, error)) throw std::runtime_error(error);
    graph->RunOnlyPart(loaded->speak_.plan);
    graph->SetTraining(false);
    for (const size_t layer : loaded->speak_.regulators) {
        auto* regulator = dynamic_cast<LengthRegulatorModule*>(graph->LayerModule(layer));
        if (!regulator) CannotSpeak("'" + loaded->config_.layers[layer].name + "' did not build as a Length Regulator");
        loaded->regulators_.push_back(regulator);
        loaded->duration_scales_.push_back(regulator->DurationScale());
    }
    for (const size_t layer : loaded->speak_.averages) {
        auto* average = dynamic_cast<DurationAverageModule*>(graph->LayerModule(layer));
        if (!average) CannotSpeak("'" + loaded->config_.layers[layer].name + "' did not build as a Duration Average");
        loaded->averages_.push_back(average);
    }
    loaded->FindLimits();
    RequireNotCancelled(cancel);
    if (progress) progress("Ready", 3, 3);
    return loaded;
}

void SpeakModel::ReadPreparation(const CheckpointView& checkpoint) {
    const auto& preparation = checkpoint.Preparation();
    // How the recordings became the Mel the model learnt: its own record.
    if (!preparation.audio) CannotSpeak(CheckpointAudioRefusal(std::nullopt, config_));
    const AudioPreparation& made = *preparation.audio;
    AudioPreparation here = made;
    here.spec.dsp_version = audio::AudioFeatureSpec{}.dsp_version;
    if (const std::string change = AudioPreparationChange(made, here); !change.empty())
        CannotSpeak(change + ". Train again with this Engine");
    if (made.feature != AudioFeatureType::MelSpectrogram)
        CannotSpeak("it was trained on " +
                    (made.feature == AudioFeatureType::None ? std::string("the raw waveform")
                                                            : std::string("the ") + AudioFeatureName(made.feature)) +
                    ", and only a Mel Spectrogram is turned back into sound. Use a Mel Spectrogram node and train "
                    "again");
    if (const std::string no_sound = MelIsNoSound(made.deltas, made.options); !no_sound.empty())
        CannotSpeak("its Mel Spectrogram node " + no_sound + " and train again");
    facts_.mel = made.spec;

    // Settings that lose what a sound needs (a hop past the window, no centre
    // under a Hann window) are found now, on a few silent frames.
    try {
        const int64_t frames = 2 + facts_.mel.n_fft / std::max(1, facts_.mel.HopLength());
        audio::MelToAudioOptions quick;
        quick.refine_steps = 0;
        quick.griffin_lim_steps = 0;
        audio::MelToAudio(af::constant(0.0f, facts_.mel.n_mels, frames), facts_.mel, quick).eval();
    } catch (const std::invalid_argument& e) {
        CannotSpeak("its Mel Spectrogram settings do not go back to sound. " + std::string(e.what()));
    }

    // Normalize, as the run applied it.
    if (preparation.role_transform && preparation.role_transform->normalize) {
        const RoleTransform& transform = *preparation.role_transform;
        if (transform.statistics == "per_clip") CannotSpeak(kSpeechPerClipRefusal);
        if (transform.statistics == "same") {
            scaling_ = Scaling::Same;
            norm_mean_ = transform.norm_mean;
            norm_std_ = NormalizeDivisor(transform.norm_std);
        } else if (const FittedStep* step = FindFittedStep(preparation.fitted_steps, kAudioBinStatistics);
                   step && transform.statistics == "per_bin") {
            scaling_ = Scaling::PerBin;
            bin_statistics_ = AudioBinStatisticsOf(*step);
            if (bin_statistics_.mean.size() != static_cast<size_t>(facts_.mel.n_mels))
                CannotSpeak("its Normalize holds statistics for " + Count(bin_statistics_.mean.size(), "bin") +
                            ", and its Mel has " + std::to_string(facts_.mel.n_mels) + ". Train again");
        } else if (transform.statistics == "per_bin") {
            CannotSpeak("the statistics of its Normalize (Per bin) were not kept with it: train again");
        } else {
            CannotSpeak("its Normalize (" + transform.statistics + ") cannot be undone on a Mel it makes. Use Per bin "
                        "or Same and train again");
        }
    }

    // The text's characters and the speakers, fitted on the Train rows.
    const FittedStep* characters = FindFittedStep(preparation.fitted_steps, kTextCharacters);
    if (!characters) CannotSpeak("the model's character vocabulary was not kept with it: train again");
    vocabulary_ = CharacterVocabularyOf(*characters);
    facts_.lowercase = vocabulary_.lowercase;
    // [PAD] [UNK] [BOS] [EOS] come first.
    facts_.characters.assign(vocabulary_.tokens.begin() + 4, vocabulary_.tokens.end());
    if (speak_.reads_speaker) {
        const FittedStep* speakers = FindFittedStep(preparation.fitted_steps, kSpeakerMap);
        if (!speakers) CannotSpeak("the model's speaker map was not kept with it: train again");
        facts_.speakers = SpeakerMapOf(*speakers);
    }
    // The unit of the pitch it predicts, for a shift in semitones.
    facts_.predicts_pitch = !speak_.averages.empty();
    if (facts_.predicts_pitch) {
        const FittedStep* pitch = FindFittedStep(preparation.fitted_steps, kAudioPitchStatistics);
        if (!pitch) CannotSpeak("the scale of the pitch it was trained on was not kept with it: train again");
        pitch_scale_ = std::make_unique<const PitchStatistics>(PitchStatisticsOf(*pitch));
    }
}

// What one Speak may be as long as: the sound's cap, and the position tables
// the characters or the frames go through.
void SpeakModel::FindLimits() {
    const auto& spec = facts_.mel;
    const int64_t rate = spec.sample_rate;
    facts_.max_frames = static_cast<size_t>((kMaxSpokenSeconds * rate - SamplesOf(spec, 1)) / spec.HopLength() + 1);
    frames_limit_ = std::to_string(kMaxSpokenSeconds) + " seconds of sound";
    // Every character lasts at least a frame.
    facts_.max_characters = facts_.max_frames;
    characters_limit_ = frames_limit_ + ", at least one frame each";

    const auto domains = DomainsReachingLayers(config_);
    const auto text = FieldIndex(config_, kSpeechTextField);
    for (size_t i = 0; i < config_.layers.size(); ++i) {
        const CompiledLayer& layer = config_.layers[i];
        const auto& run = speak_.plan.nodes;
        if (layer.type != gui::NodeType::PositionalEncoding ||
            std::none_of(run.begin(), run.end(), [&](const auto& node) { return node.node_id == layer.node_id; }))
            continue;
        TransformerConfiguration table;
        if (ResolveTransformerConfiguration(layer.type, layer.parameters, table)) continue;  // Compile refused it
        const std::string named = "the position table of '" + layer.name + "' (Max Sequence Length)";
        for (const SequenceLengthsDomain& domain : domains[i]) {
            if (domain.made_by && table.max_sequence_length < facts_.max_frames) {
                facts_.max_frames = table.max_sequence_length;
                frames_limit_ = named;
            } else if (!domain.made_by && domain.field == text && table.max_sequence_length < facts_.max_characters) {
                facts_.max_characters = table.max_sequence_length;
                characters_limit_ = named;
            }
        }
    }
    for (LengthRegulatorModule* regulator : regulators_) regulator->SetMaxSpeakFrames(facts_.max_frames);

    // The duration scale of each regulator over the speed stays in 0.25 .. 4.
    for (const float scale : duration_scales_) {
        facts_.min_speed = std::max(facts_.min_speed, scale / 4.0f);
        facts_.max_speed = std::min(facts_.max_speed, scale / 0.25f);
    }
}

int64_t SpeakModel::SpeakerId(const std::string& speaker) const {
    const auto& speakers = facts_.speakers;
    if (!speak_.reads_speaker) {
        if (speaker.empty()) return -1;
        throw std::runtime_error("This model reads no speaker (the Data Loader's speaker pin was not wired), so it "
                                 "cannot speak as '" + speaker + "'. Leave the speaker empty.");
    }
    if (speaker.empty() && speakers.size() == 1) return 0;
    const auto found = std::find(speakers.begin(), speakers.end(), speaker);
    if (found != speakers.end()) return found - speakers.begin();
    throw std::runtime_error((speaker.empty() ? "Choose a speaker"
                                              : "The model was not trained on a speaker '" + speaker + "'") +
                             ". It knows " + Quoted(speakers) + ".");
}

void SpeakModel::SetSpeed(float speed) {
    if (!(speed >= facts_.min_speed && speed <= facts_.max_speed))
        throw std::runtime_error("The speed must be from " + NumberText(facts_.min_speed) + " to " +
                                 NumberText(facts_.max_speed) + " for this model (1 is its own speed, 2 twice as "
                                 "fast), not " + NumberText(speed) + ".");
    for (size_t i = 0; i < regulators_.size(); ++i) regulators_[i]->SetDurationScale(duration_scales_[i] / speed);
}

// The model reads (ln Hz - mean) / std of each speaker (pitch_statistics.h), so
// a semitone is ln 2 / 12 over this speaker's std.
void SpeakModel::SetPitch(float semitones, int64_t speaker) {
    if (!(semitones >= -kMaxPitchShift && semitones <= kMaxPitchShift))
        throw std::runtime_error("The pitch shift must be from " + NumberText(-kMaxPitchShift) + " to " +
                                 NumberText(kMaxPitchShift) + " semitones (0 is the model's own pitch, 12 an octave "
                                 "up), not " + NumberText(semitones) + ".");
    if (semitones != 0.0f && !facts_.predicts_pitch)
        throw std::runtime_error("This model predicts no pitch, so its voice cannot be moved by " +
                                 NumberText(semitones) + " semitones. Leave the pitch shift at 0, or add a Pitch and "
                                 "a Duration Average node with a pitch head to its graph and train again.");
    if (!pitch_scale_) return;
    const double shift = semitones * std::log(2.0) / 12.0 / pitch_scale_->Of(static_cast<int32_t>(speaker)).std;
    for (DurationAverageModule* average : averages_) average->SetPredictedShift(static_cast<float>(shift));
}

// The model on one text: its Mel (bins, frames), Normalize undone.
af::array SpeakModel::MakeMel(const std::vector<int32_t>& ids, int64_t speaker, SpokenAudio& spoken) {
    const std::string regulator = "Length Regulator '" + config_.layers[speak_.regulators.front()].name + "'";
    const std::vector<int64_t> text(ids.begin(), ids.end());
    const auto length = static_cast<int32_t>(text.size());
    Batch batch;
    batch.size = 1;
    batch.fields.push_back({kSpeechTextField, Tensor({1, text.size()}, text.data(), DataType::Int64),
                            Tensor({1}, &length, DataType::Int32)});
    if (speak_.reads_speaker)
        batch.fields.push_back({kSpeechSpeakerField, Tensor({1}, &speaker, DataType::Int64), Tensor()});
    TrainingStepInput step;
    step.batch = &batch;
    step.size = 1;
    Tensor made;
    try {
        made = ForwardStep(*model_, config_, step);
    } catch (const std::domain_error& e) {
        // The Length Regulator's durations, or the Duration Average's pitch: each names itself.
        const bool pitch = std::string(e.what()).find("Duration Average") != std::string::npos;
        throw std::runtime_error("The model predicted " + std::string(pitch ? "pitch values" : "durations") +
                                 " that are not finite numbers (NaN or infinity) for " +
                                 (pitch ? "Duration Average '" + config_.layers[speak_.averages.front()].name + "'"
                                        : regulator) +
                                 ": its training broke down. Use an earlier checkpoint, or train again with a lower "
                                 "learning rate.");
    } catch (const std::length_error&) {
        throw std::runtime_error("The model would make more than " + Count(facts_.max_frames, "frame") +
                                 " from this text (" + regulator + " adds up its predicted durations), the most it makes at "
                                 "once (" + frames_limit_ + "). Speak a shorter text, or speak faster.");
    }
    const auto& shape = made.Shape();
    if (shape.size() != 3 || shape[0] != 1 || shape[2] != static_cast<size_t>(facts_.mel.n_mels))
        throw std::runtime_error(speak_.mel_output + " gives " + TensorShapeText(shape) + ", not a Mel of " +
                                 std::to_string(facts_.mel.n_mels) + " bins per frame.");
    spoken.frames = shape[1];
    spoken.bins = shape[2];
    af::array mel = af::reorder(made.GetSemanticArray().as(f32), 2, 1, 0);
    if (scaling_ == Scaling::Same) {
        mel = UndoNormalizeAudio(mel, norm_mean_, norm_std_);
    } else if (scaling_ == Scaling::PerBin) {
        af::array mean, std_dev;
        AudioBinValues(bin_statistics_, mean, std_dev);
        mel = UndoNormalizeAudio(mel, mean, std_dev);
    }
    mel.eval();
    if (af::anyTrue<bool>(af::isNaN(mel) || af::isInf(mel)))
        throw std::runtime_error("The Mel from " + speak_.mel_output + " holds values that are not finite numbers "
                                 "(NaN or infinity): the model's training broke down. Use an earlier checkpoint, or "
                                 "train again with a lower learning rate.");
    const af::array durations = regulators_.front()->LastDurations().GetSemanticArray().as(s32);
    spoken.frames_per_character.resize(text.size());
    MaterializeArrayFireToHost(af::flat(durations), spoken.frames_per_character.data(),
                               ArrayFireHostSyncCategory::OutputMaterialization, "SpeakModel::Speak",
                               "arrayfire_spoken_audio", "output_materialization", "frames per character");
    return mel;
}

SpokenAudio SpeakModel::Speak(const std::string& text, const std::string& speaker, const SpeakOptions& options,
                              const SpeakCancel& cancel, const SpeakProgress& progress) {
    // Every setting is checked before the model runs.
    if (options.griffin_lim_steps < 0) throw std::runtime_error("The Griffin-Lim steps must be 0 or more.");
    if (options.refine_steps < 0) throw std::runtime_error("The refinement steps must be 0 or more.");
    if (!(options.momentum >= 0.0f && options.momentum < 1.0f))
        throw std::runtime_error("The Griffin-Lim momentum must be 0 or more and below 1.");
    SetSpeed(options.speed);
    const int64_t speaker_id = SpeakerId(speaker);
    SetPitch(options.pitch_semitones, speaker_id);
    if (!IsUtf8(text)) throw std::runtime_error("The text is not valid UTF-8.");

    SpokenAudio spoken;
    spoken.sample_rate = facts_.mel.sample_rate;
    spoken.text = NormalizeSpeechText(text, vocabulary_.lowercase);
    const size_t characters = SpeechCharacterCount(spoken.text);
    if (characters == 0) throw std::runtime_error("There is no text to speak.");
    if (characters > facts_.max_characters)
        throw std::runtime_error("The text has " + Count(characters, "character") + ", and this model speaks at most " +
                                 std::to_string(facts_.max_characters) + " at once (" + characters_limit_ +
                                 "). Speak it in shorter parts.");
    const auto stopped = [&] {
        spoken.cancelled = cancel && cancel();
        return spoken.cancelled;
    };
    const SpeechTokenIds ids = EncodeSpeechText(std::vector<std::string>{spoken.text}, vocabulary_, &spoken.unknown);
    if (stopped()) return spoken;

    ActivateDevice();
    if (progress) progress("Making the Mel", 0, 1);
    af::array mel = MakeMel(ids.ids, speaker_id, spoken);
    if (stopped()) return spoken;

    // Griffin-Lim takes the spectrum of its own sound, which needs half a
    // window of samples.
    const int64_t samples = SamplesOf(facts_.mel, static_cast<int64_t>(spoken.frames));
    if (samples < MinimumClipSamples(facts_.mel))
        throw std::runtime_error("The model makes only " + Count(spoken.frames, "frame") + " from this text (" +
                                 std::to_string(samples) + " samples), too short to become sound. Speak a longer "
                                 "text, or speak slower.");
    spoken.mel = HostValues(mel, "mel");

    const std::string stage = "Turning the Mel into sound";
    if (progress) progress(stage, 0, options.griffin_lim_steps);
    audio::MelToAudioOptions to_audio;
    to_audio.refine_steps = options.refine_steps;
    to_audio.griffin_lim_steps = options.griffin_lim_steps;
    to_audio.momentum = options.momentum;
    to_audio.on_step = [&](int step, int steps) {
        if (stopped()) return false;
        if (progress) progress(stage, step, steps);
        return true;
    };
    const af::array sound = audio::MelToAudio(mel, facts_.mel, to_audio);
    if (spoken.cancelled) return spoken;
    if (af::anyTrue<bool>(af::isNaN(sound) || af::isInf(sound)))
        throw std::runtime_error("The Mel from " + speak_.mel_output + " is too loud to become sound (its values pass "
                                 "what a float holds): the model's training broke down. Use an earlier checkpoint.");
    spoken.samples = HostValues(sound, "samples");
    if (progress) progress(stage, options.griffin_lim_steps, options.griffin_lim_steps);
    return spoken;
}

}  // namespace cyxwiz
