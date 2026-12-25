#include "voice_model.h"

#include "audio_clip_policy.h"
#include "audio_features.h"
#include "audio_manifest.h"
#include "audio_preparation.h"
#include "audio_shortest_clip.h"
#include "dataset_batcher.h"
#include "executable_model.h"
#include "graph_compiler_dataset_hooks.h"
#include "label_policy.h"
#include "model_builder.h"
#include "model_graph_compile.h"
#include "path_text.h"
#include "prepared_audio_reader.h"
#include "training_checkpoint.h"
#include "training_pass.h"

#include <arrayfire.h>

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace cyxwiz {

namespace {

// Recordings that go through the model together.
constexpr size_t kRecordingsAtATime = 16;

[[noreturn]] void CannotCompare(const std::string& why) {
    throw std::runtime_error("This model cannot compare voices: " + why);
}

void RequireNotCancelled(const VoiceCancel& cancel) {
    if (cancel && cancel()) throw std::runtime_error("Loading was cancelled");
}

// Whether a side node names the layer whose rows are compared.
bool NamesAnEmbedding(const TrainingConfiguration& config) {
    return config.pair_metrics || config.retrieval_metrics || config.embedding_output || config.pair_score_output;
}

}  // namespace

VoiceModel::VoiceModel() = default;
VoiceModel::~VoiceModel() {
    // The weights are freed on the device that holds them, whatever this thread was on.
    try {
        if (model_) ActivateDevice();
    } catch (const std::exception&) {  // the device is gone, and its memory with it
    }
}

void VoiceModel::ActivateDevice() const {
    const auto activation = Device(device_.type, device_.device_id).ActivateExact(false);
    if (!activation.success)
        throw std::runtime_error("Cannot use the model's device: " + activation.message +
                                 ". Choose an available device in Preferences > Devices and load the model again.");
}

std::unique_ptr<VoiceModel> VoiceModel::Load(const std::filesystem::path& checkpoint_path, const VoiceCancel& cancel) {
    std::unique_ptr<VoiceModel> loaded(new VoiceModel);
    if (const auto selected = Device::GetProcessDevice()) {
        loaded->device_ = *selected;
        loaded->ActivateDevice();
    } else if (const auto* current = Device::GetCurrentDevice()) {
        loaded->device_ = {current->GetType(), current->GetDeviceId()};
    }
    RequireNotCancelled(cancel);

    std::string error;
    const auto checkpoint = OpenChosenCheckpoint(checkpoint_path, error);
    if (!checkpoint) throw std::runtime_error(error);
    RequireNotCancelled(cancel);
    const std::string& graph = checkpoint->Identity().graph_json;
    if (graph.empty())
        CannotCompare("its checkpoint does not hold the graph it was trained with (an older Engine saved it). Train "
                      "again");
    const PreparationManifest& preparation = checkpoint->Preparation();
    if (!preparation.audio) CannotCompare("it was not trained on recordings");
    const AudioPreparation& made = *preparation.audio;
    Facts& facts = loaded->facts_;
    if (!ReadAudioClipMode(made.clip, facts.clip_mode))
        CannotCompare("its checkpoint names a clip mode this Engine does not know ('" + made.clip + "'). Train again");
    facts.sample_rate = made.spec.sample_rate;
    loaded->clip_samples_ = made.clip_samples;

    // The layers' sizes follow from the clips it learnt from, and a Cosine
    // Dense's from the Train classes counted then.
    GraphAudioClips clips;
    clips.sample_rate = made.spec.sample_rate;
    clips.samples = made.clip_samples;
    clips.clip_mode = facts.clip_mode;
    const LabelPolicy* labels = preparation.label_policy.get();
    {
        const ClipsOfUnnamedDataset as_trained(clips);
        if (!CompileModelGraph(WithCountedClasses(WithoutDatasetNames(graph), labels ? labels->num_classes : 0),
                               loaded->config_, error))
            CannotCompare("the graph in its checkpoint does not compile in this Engine. " + error);
    }
    if (const std::string refusal = CheckpointAudioRefusal(preparation.audio, loaded->config_); !refusal.empty())
        CannotCompare(refusal);
    if (!NamesAnEmbedding(loaded->config_))
        CannotCompare("no node of its graph says which layer gives the voice. Wire a Pair Metrics node to the layer "
                      "before the class outputs and train again");
    // Only recordings as they are: the augmentation is a training pass's.
    loaded->config_.audio_preprocessing.has_augmentation = false;
    RequireNotCancelled(cancel);

    auto built = BuildExecutableFromConfig(loaded->config_, labels);
    if (!built.ok() || !built.model) CannotCompare("its graph cannot be built. " + built.error_message);
    loaded->model_ = std::move(built.model);
    if (!checkpoint->LoadModel(*loaded->model_, error)) throw std::runtime_error(error);
    loaded->model_->SetTraining(false);
    loaded->normalize_ = preparation.role_transform;
    loaded->fitted_steps_ = preparation.fitted_steps;

    facts.checkpoint = checkpoint->Path();
    facts.embedding_layer = loaded->config_.embedding_layer;
    if (facts.clip_mode != AudioClipMode::Whole)
        facts.clip_seconds = static_cast<double>(made.clip_samples) / std::max(1, facts.sample_rate);
    facts.scores = checkpoint->TestPairScores(facts.no_scores);
    if (!facts.scores && facts.no_scores.empty())
        facts.no_scores = "no threshold is kept with this checkpoint: run Train > Test > Run Test on it";
    RequireNotCancelled(cancel);
    return loaded;
}

std::vector<std::vector<float>> VoiceModel::Embed(const std::vector<std::filesystem::path>& recordings,
                                                  const VoiceCancel& cancel) {
    if (recordings.empty()) return {};
    ActivateDevice();
    const auto stopped = [&cancel] { return cancel && cancel(); };

    // The recordings as a data set of their own, read as the training read its.
    DataRegistry::AudioDatasetEntry entry;
    entry.files = recordings;
    entry.folder_path = recordings.front().parent_path();
    entry.target_sr = facts_.sample_rate;
    entry.clip_mode = facts_.clip_mode;
    // Half a sample more: the seconds come back as the samples they are of.
    entry.max_duration = static_cast<float>((static_cast<double>(clip_samples_) + 0.5) / facts_.sample_rate);
    const AudioManifestProgress go_on = [&stopped](size_t, size_t) { return !stopped(); };
    try {
        LoadAudioManifest(entry, go_on);
    } catch (const std::exception&) {
        if (stopped()) return {};
        throw;
    }
    const auto& rows = entry.manifest->rows;
    for (size_t i = 0; i < rows.size(); ++i)
        if (!rows[i].Usable())
            throw std::runtime_error("'" + PathText(recordings[i].filename()) + "' cannot be used: " + rows[i].unusable);
    if (facts_.clip_mode == AudioClipMode::Whole) {
        const AudioClipBounds bounds = AudioSetClipBounds(entry);
        if (const auto refusal =
                RefuseShortestClip(config_, {facts_.sample_rate, bounds.shortest, bounds.samples}, "the recordings"))
            throw std::runtime_error(refusal->message);
    }

    PreparedAudioReader reader(entry, config_.audio_preprocessing, static_cast<int>(kRecordingsAtATime), "VoiceModel");
    reader.SetPreparedCheck(ShortestTrimmedClipCheck(config_, entry));
    if (normalize_) reader.SetNormalize(*normalize_);
    reader.PrepareFittedSteps(fitted_steps_, /*may_fit=*/false, {});
    try {
        reader.PrepareData(stopped);
    } catch (const std::exception&) {
        if (stopped()) return {};
        throw;
    }

    std::vector<std::vector<float>> voices;
    voices.reserve(rows.size());
    for (size_t begin = 0; begin < rows.size(); begin += kRecordingsAtATime) {
        if (stopped()) return {};
        std::vector<size_t> indices;
        for (size_t i = begin; i < rows.size() && i < begin + kRecordingsAtATime; ++i) indices.push_back(i);
        std::vector<int32_t> frames;
        af::array features =
            reader.Scale(reader.ClipFeatures(indices.data(), indices.size(), /*train=*/false, 0, frames), frames);
        features.eval();
        Batch batch;
        batch.data = Tensor::FromRowMajorFlatArray(
            af::flat(features),
            {indices.size(), static_cast<size_t>(features.dims(1)), static_cast<size_t>(features.dims(0))});
        batch.lengths = Tensor({indices.size()}, frames.data(), DataType::Int32);
        batch.size = indices.size();
        const Tensor embeddings = ForwardEmbeddings(*model_, config_, batch);
        const auto& shape = embeddings.Shape();
        if (shape.size() != 2 || shape[0] != indices.size())
            throw std::runtime_error("'" + facts_.embedding_layer + "' does not give one row of numbers per recording");
        const float* values = embeddings.ReadData<float>();
        for (size_t r = 0; r < shape[0]; ++r) voices.emplace_back(values + r * shape[1], values + (r + 1) * shape[1]);
    }
    return voices;
}

}  // namespace cyxwiz
