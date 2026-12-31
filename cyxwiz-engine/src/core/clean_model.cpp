#include "clean_model.h"

#include "algorithms/arrayfire_host_values.h"
#include "audio_features.h"
#include "audio_preparation.h"
#include "batch_uploads.h"
#include "dataset_batcher.h"
#include "graph_compiler_dataset_hooks.h"
#include "label_policy.h"
#include "model_builder.h"
#include "noise_removal.h"
#include "paired_speech_text.h"
#include "recording_steps.h"
#include "sound_gain.h"
#include "training_checkpoint.h"
#include "training_pass.h"

#include <arrayfire.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace cyxwiz {

namespace {

constexpr const char* kReader = "CleanModel";

// At most this many pieces in one batch, whatever the training's batches were.
constexpr int64_t kMostPiecesAtOnce = 16;

[[noreturn]] void CannotClean(const std::string& why) {
    throw std::runtime_error("This model cannot clean a recording: " + why);
}

}  // namespace

CleanModel::CleanModel() = default;
CleanModel::~CleanModel() {
    if (model_) device_.ActivateToFree();
}

std::unique_ptr<CleanModel> CleanModel::Load(const std::filesystem::path& checkpoint_path, const ModelCancel& cancel,
                                             const ModelProgress& progress) {
    std::unique_ptr<CleanModel> loaded(new CleanModel);
    loaded->device_ = ModelDevice::Selected();
    RequireLoadGoesOn(cancel);

    if (progress) progress("Reading the checkpoint", 0, 3);
    std::string error;
    const auto checkpoint = OpenChosenCheckpoint(checkpoint_path, error);
    if (!checkpoint) throw std::runtime_error(error);
    loaded->facts_.checkpoint = checkpoint->Path();
    RequireLoadGoesOn(cancel);

    if (progress) progress("Compiling its graph", 1, 3);
    loaded->CompileGraph(*checkpoint);
    loaded->ReadNormalize(*checkpoint);
    RequireLoadGoesOn(cancel);

    if (progress) progress("Building the model and loading the weights", 2, 3);
    auto built = BuildExecutableFromConfig(loaded->config_, checkpoint->Preparation().label_policy.get());
    if (!built.ok() || !built.model) CannotClean("its graph cannot be built. " + built.error_message);
    loaded->model_ = std::move(built.model);
    if (!checkpoint->LoadModel(*loaded->model_, error)) throw std::runtime_error(error);
    loaded->model_->SetTraining(false);
    RequireLoadGoesOn(cancel);
    if (progress) progress("Ready", 3, 3);
    return loaded;
}

void CleanModel::CompileGraph(const CheckpointView& checkpoint) {
    const std::string& graph = checkpoint.Identity().graph_json;
    const std::optional<AudioPreparation>& made = checkpoint.Preparation().audio;
    // The graph as it compiles for clips of `samples` samples of `mode`: the
    // checkpoint names the clips, and the data set is not here.
    std::string why;
    const auto compiled = [&](AudioClipMode mode, int64_t samples) -> std::optional<TrainingConfiguration> {
        std::optional<ClipsOfUnnamedDataset> as_these;
        if (made) {
            GraphAudioClips clips;
            clips.sample_rate = made->spec.sample_rate;
            clips.samples = samples;
            clips.clip_mode = mode;
            as_these.emplace(std::move(clips));
        }
        TrainingConfiguration config;
        if (!CompileStoredGraph(graph, config, why)) return std::nullopt;
        return config;
    };
    AudioClipMode trained_mode = AudioClipMode::Head;
    if (made) ReadAudioClipMode(made->clip, trained_mode);  // an older Engine's word is refused below
    const int64_t trained = made ? made->clip_samples : 0;
    if (made && trained < 1) CannotClean("its checkpoint does not say how long its clips were. Train again");
    auto config = compiled(trained_mode, trained);
    // Another kind of model may not compile without its data: it keeps classes, or no recordings.
    const LabelPolicy* labels = checkpoint.Preparation().label_policy.get();
    const bool another_kind = !graph.empty() && (!made || (labels && labels->num_classes > 0));
    if (config ? !UsesSoundTargets(*config) : another_kind)
        CannotClean("it was not trained to take noise out: no loss compares the sound it gives with a clean one. Choose "
                    "a run whose loss is SI-SDR or Multi-Resolution STFT on the clean clips");
    if (!config) CannotClean(why);
    if (!made) CannotClean(CheckpointAudioRefusal(std::nullopt, *config));
    if (const std::string change = CheckpointAudioRefusal(made, *config); !change.empty())
        CannotClean(change + ". Train again with this Engine");

    facts_.sample_rate = made->spec.sample_rate;
    facts_.trained_samples = trained;
    facts_.trained_without_silence = config->audio_preprocessing.voice_activity.has_value();
    if (config->audio_preprocessing.level) facts_.trained_level_db = config->audio_preprocessing.level->spec.target_db;
    facts_.zero_mean = SiSdrZeroMean(*config);
    if (config->audio_preprocessing.has_feature_node)
        facts_.input = AudioFeatureName(config->audio_preprocessing.feature_type);
    for (const CompiledLayer& layer : config->layers) {
        ApplyMaskSettings mask;
        if (layer.type != gui::NodeType::ApplyMask || !ReadApplyMask(layer.parameters, mask).empty()) continue;
        facts_.mask_frames = mask.frames;
        facts_.complex_mask = mask.kind == ApplyMaskModule::MaskKind::Complex;
    }

    // The longest pieces the model takes. Whole clips compile only when every
    // layer reads any number of frames, up to these many (a position table's).
    int64_t piece = std::max(trained, int64_t{kPieceSeconds} * facts_.sample_rate);
    auto any_length = compiled(AudioClipMode::Whole, piece);
    if (!any_length && piece > trained) {
        piece = trained;
        any_length = compiled(AudioClipMode::Whole, piece);
    }
    facts_.any_length = any_length.has_value();
    config_ = std::move(any_length ? *any_length : *config);

    const AudioPreprocessingConfig& audio = config_.audio_preprocessing;
    least_samples_ = audio.has_feature_node ? AudioFeatureLeastSamples(audio, facts_.sample_rate) : 1;
    // A second of overlap, or a quarter of a short piece; the pieces start on
    // the frames of the whole recording.
    const int64_t overlap = std::min<int64_t>(facts_.sample_rate, piece / 4);
    const int64_t hop = audio.has_feature_node ? AudioFeatureHop(audio, facts_.sample_rate) : 1;
    facts_.pieces = SoundPieces::Of(piece, overlap, piece - overlap >= hop ? hop : 1);
    batch_samples_ = static_cast<int64_t>(config_.batch_size) * trained;
}

void CleanModel::ReadNormalize(const CheckpointView& checkpoint) {
    const PreparationManifest& preparation = checkpoint.Preparation();
    if (!preparation.role_transform) {
        if (config_.preprocessing.has_normalization)
            CannotClean("how its Normalize scaled the clips was not kept with it: train again");
        return;
    }
    normalize_.Set(*preparation.role_transform);
    if (normalize_.Statistics() != "per_bin") return;
    if (config_.input_shape.empty()) CannotClean("its graph does not say how many bins it reads: train again");
    if (!normalize_.TakeBins(preparation.fitted_steps, config_.input_shape.back()))
        CannotClean("the statistics of its Normalize (Per bin) were not kept with it: train again");
}

bool CleanModel::Clean(const std::vector<float>& heard, const SoundPieces& pieces, std::vector<float>& cleaned,
                       const ModelCancel& cancel, const ModelProgress& progress) {
    if (!facts_.any_length && pieces.piece != facts_.pieces.piece)
        throw std::logic_error("CleanModel: this model takes pieces of " + std::to_string(facts_.pieces.piece) +
                               " samples only");
    device_.Activate();
    // No more sound in one batch than a training batch held.
    const int64_t at_once = std::clamp<int64_t>(batch_samples_ / std::max<int64_t>(1, pieces.piece), 1, kMostPiecesAtOnce);
    // A model of recordings at one level gets this one at that level, and its
    // sound goes back to the recording's own.
    std::vector<float> even;
    const float gain = LevelledForModel(heard, even);
    const bool finished = RunInPieces(
        gain == 1.0f ? heard : even, pieces, static_cast<size_t>(at_once),
        [this](const std::vector<float>& some, size_t count, int64_t samples) { return CleanPieces(some, count, samples); },
        [&](size_t done, size_t count) {
            if (cancel && cancel()) return false;
            if (progress) progress("Cleaning", static_cast<int>(done), static_cast<int>(count));
            return true;
        },
        cleaned);
    if (gain != 1.0f)
        for (float& sample : cleaned) sample /= gain;
    return finished;
}

float CleanModel::LevelledForModel(const std::vector<float>& heard, std::vector<float>& even) {
    AudioPreprocessingConfig steps = config_.audio_preprocessing;
    if (!steps.level || heard.empty()) return 1.0f;
    try {
        // The gain training would give it: with a Voice Activity before the
        // level, that of what it leaves. The silence itself stays in the file.
        const auto samples = static_cast<dim_t>(heard.size());
        const auto length = static_cast<int32_t>(heard.size());
        const int64_t room = std::max<int64_t>(length, RecordingStepsLeastSamples(steps, facts_.sample_rate));
        const af::array given(samples, heard.data());
        const af::array wave =
            room == length ? given : af::join(0, given, af::constant(0.0f, static_cast<dim_t>(room) - samples, f32));
        std::vector<int32_t> own{length};
        std::vector<float> gains;
        PreparedAudioActivity counted;
        (void)RunRecordingSteps(wave, own, facts_.sample_rate, steps, counted, &gains);
        even.resize(heard.size());
        for (size_t i = 0; i < heard.size(); ++i) even[i] = heard[i] * gains.front();
        return gains.front();
    } catch (const af::exception& e) {
        throw std::runtime_error(DeviceError("Evening out the level", e));
    }
}

std::vector<float> CleanModel::CleanPieces(const std::vector<float>& pieces, size_t count, int64_t samples) {
    // What the model gets: the pieces, or silence after them up to the length it needs.
    const int64_t given = std::max(facts_.any_length ? samples : facts_.pieces.piece, least_samples_);
    const auto clips = static_cast<dim_t>(count);
    try {
        const af::array uploaded(static_cast<dim_t>(samples), clips, pieces.data());
        RecordBatchUpload(kReader, "waveforms", BatchUploadReason::Batch, {count, static_cast<size_t>(samples)},
                          DataType::Float32);
        const af::array waves =
            given == samples ? uploaded : af::join(0, uploaded, af::constant(0.0f, given - samples, clips, f32));
        const Tensor sound = Tensor::FromRowMajorFlatArray(af::flat(waves), {count, static_cast<size_t>(given)});

        // As AudioDatasetBatcher makes a batch: the features with Normalize,
        // and the sound itself, each with every clip's own length; one too
        // short for a frame has the silence after it as its own.
        const std::vector<int32_t> own(count, static_cast<int32_t>(std::max(samples, least_samples_)));
        std::vector<int32_t> own_frames = own;
        const AudioPreprocessingConfig& audio = config_.audio_preprocessing;
        const af::array read = audio.has_feature_node
                                   ? ComputeAudioFeatures(sound, own, facts_.sample_rate, audio, own_frames)
                                   : af::moddims(waves, 1, given, clips);
        af::array features = normalize_.Apply(read, own_frames, audio);
        features.eval();
        const auto lengths = [&](const std::vector<int32_t>& each) {
            return Tensor({count}, each.data(), DataType::Int32);
        };
        Batch batch;
        batch.size = count;
        batch.fields.push_back({kSpeechAudioField,
                                Tensor::FromRowMajorFlatArray(af::flat(features),
                                                              {count, static_cast<size_t>(features.dims(1)),
                                                               static_cast<size_t>(features.dims(0))}),
                                lengths(own_frames)});
        if (config_.FieldNamed(kSoundPart))
            batch.fields.push_back({kSoundPart, sound.Reshape({count, static_cast<size_t>(given), 1}), lengths(own)});

        TrainingStepInput step;
        step.batch = &batch;
        step.size = count;
        const Tensor made = ForwardStep(*model_, config_, step);
        if (made.NumElements() != count * static_cast<size_t>(given))
            throw std::runtime_error("The model gives " + TensorShapeText(made.Shape()) + " for " +
                                     std::to_string(count) + " pieces of " + std::to_string(given) +
                                     " samples, not a sound of that length.");
        af::array cleaned = af::moddims(made.GetRowMajorFlatArray().as(f32), given, clips);
        if (given > samples) cleaned = cleaned(af::seq(0.0, static_cast<double>(samples - 1)), af::span);
        std::vector<float> host(pieces.size());
        MaterializeArrayFireToHost(cleaned, host.data(), ArrayFireHostSyncCategory::OutputMaterialization,
                                   "CleanModel::Clean", "arrayfire_cleaned_sound", "output_materialization",
                                   "a batch of cleaned pieces");
        if (!std::all_of(host.begin(), host.end(), [](float value) { return std::isfinite(value); }))
            throw std::runtime_error("The model gives samples that are not finite numbers (NaN or infinity): its "
                                     "training broke down. Use an earlier checkpoint, or train again with a lower "
                                     "learning rate.");
        return host;
    } catch (const af::exception& e) {
        throw std::runtime_error(DeviceError("Cleaning", e));
    }
}

}  // namespace cyxwiz
