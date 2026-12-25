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
#include "metric_learning_evaluation.h"
#include "metric_learning_metrics.h"
#include "model_builder.h"
#include "model_graph_compile.h"
#include "path_text.h"
#include "prepared_audio_reader.h"
#include "training_checkpoint.h"
#include "training_pass.h"

#include <arrayfire.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace cyxwiz {

namespace {

// Recordings that go through the model together, and the seconds of sound a
// batch may hold with each as long as its longest: whole recordings can be
// hours long, and the device's memory is not.
constexpr size_t kRecordingsAtATime = 16;
constexpr int64_t kSecondsAtATime = 480;

// How many of the recordings from `begin` on go through together; one at least.
size_t TogetherFrom(const std::vector<int64_t>& samples, size_t begin, int64_t most_samples) {
    int64_t longest = samples[begin];
    size_t count = 1;
    for (; count < kRecordingsAtATime && begin + count < samples.size(); ++count) {
        longest = std::max(longest, samples[begin + count]);
        if (longest * static_cast<int64_t>(count + 1) > most_samples) break;
    }
    return count;
}

[[noreturn]] void CannotCompare(const std::string& why) {
    throw std::runtime_error("This model cannot compare voices: " + why);
}

// Below this a recording holds no voice, only silence or a converter's last
// bits (-80 dB).
constexpr double kSilentRms = 1e-4;

// Whether a side node names the layer whose rows are compared.
bool NamesAnEmbedding(const TrainingConfiguration& config) {
    return config.pair_metrics || config.retrieval_metrics || config.embedding_output || config.pair_score_output;
}

// How the graph compares two rows: as its Pair Metrics or Pair Score Output
// says, else as the loss that made them does.
bool ComparesByCosine(const TrainingConfiguration& config) {
    if (config.pair_metrics) return config.pair_cosine;
    if (config.pair_score_output) return config.pair_score_mode == "cosine_similarity";
    const auto by_angle = [](gui::NodeType loss) {
        return loss == gui::NodeType::AngularMarginLoss || loss == gui::NodeType::CosineEmbeddingLoss;
    };
    return by_angle(config.loss_type) || std::any_of(config.losses.begin(), config.losses.end(),
                                                     [&](const CompiledLoss& loss) { return by_angle(loss.type); });
}

// Null when the file cannot be looked at: it is then heard, which says why.
std::optional<std::pair<uint64_t, int64_t>> SizeAndTime(const std::filesystem::path& file) {
    std::error_code error;
    const auto bytes = std::filesystem::file_size(file, error);
    if (error) return std::nullopt;
    const auto time = std::filesystem::last_write_time(file, error);
    if (error) return std::nullopt;
    return std::pair{static_cast<uint64_t>(bytes), static_cast<int64_t>(time.time_since_epoch().count())};
}

std::string SecondsText(double seconds) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.2f s", seconds);
    return text;
}

double LengthOf(const std::vector<float>& numbers) {
    double sum = 0.0;
    for (const float value : numbers) sum += static_cast<double>(value) * value;
    return std::sqrt(sum);
}

void BringToLengthOne(std::vector<float>& numbers) {
    const double length = LengthOf(numbers);
    if (!(length > 0.0)) return;
    for (float& value : numbers) value = static_cast<float>(value / length);
}

}  // namespace

VoiceModel::VoiceModel() = default;
VoiceModel::~VoiceModel() {
    if (model_) device_.ActivateToFree();
}

std::unique_ptr<VoiceModel> VoiceModel::Load(const std::filesystem::path& checkpoint_path, const ModelCancel& cancel,
                                             const ModelProgress& progress) {
    std::unique_ptr<VoiceModel> loaded(new VoiceModel);
    loaded->device_ = ModelDevice::Selected();
    RequireLoadGoesOn(cancel);

    if (progress) progress("Reading the checkpoint", 0, 3);
    std::string error;
    const auto checkpoint = OpenChosenCheckpoint(checkpoint_path, error);
    if (!checkpoint) throw std::runtime_error(error);
    RequireLoadGoesOn(cancel);

    if (progress) progress("Compiling its graph", 1, 3);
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
        if (!CompileStoredGraph(WithCountedClasses(checkpoint->Identity().graph_json, labels ? labels->num_classes : 0),
                                loaded->config_, error))
            CannotCompare(labels && labels->num_classes > 0 ? error : "it was not trained on recordings of known people");
    }
    if (const std::string refusal = CheckpointAudioRefusal(preparation.audio, loaded->config_); !refusal.empty())
        CannotCompare(refusal);
    if (!NamesAnEmbedding(loaded->config_))
        CannotCompare("no node of its graph says which layer gives the voice. Wire a Pair Metrics node to the layer "
                      "before the class outputs and train again");
    // Only recordings as they are: the augmentation is a training pass's.
    loaded->config_.audio_preprocessing.has_augmentation = false;
    RequireLoadGoesOn(cancel);

    if (progress) progress("Building the model and loading the weights", 2, 3);
    auto built = BuildExecutableFromConfig(loaded->config_, labels);
    if (!built.ok() || !built.model) CannotCompare("its graph cannot be built. " + built.error_message);
    loaded->model_ = std::move(built.model);
    if (!checkpoint->LoadModel(*loaded->model_, error)) throw std::runtime_error(error);
    loaded->model_->SetTraining(false);
    loaded->normalize_ = preparation.role_transform;
    loaded->fitted_steps_ = preparation.fitted_steps;

    facts.checkpoint = checkpoint->Path();
    facts.embedding_layer = loaded->config_.embedding_layer;
    facts.numbers = loaded->config_.embedding_size;
    facts.cosine = ComparesByCosine(loaded->config_);
    facts.tested_on_others = loaded->config_.dataset_roles.policy.whole_classes;
    loaded->unit_length_ = facts.cosine || MetricEvaluationSpecFor(loaded->config_).normalize;
    if (facts.clip_mode != AudioClipMode::Whole)
        facts.clip_seconds = static_cast<double>(made.clip_samples) / std::max(1, facts.sample_rate);
    facts.scores = checkpoint->TestPairScores(facts.no_scores);
    // A cosine's threshold says nothing about a distance.
    if (facts.scores && facts.scores->cosine != facts.cosine) {
        facts.scores.reset();
        facts.no_scores = "its last Test compared by the " + std::string(facts.cosine ? "distance" : "cosine");
    }
    if (!facts.scores) {
        const bool tests_give_one = loaded->config_.pair_metrics && loaded->config_.pair_every_pair;
        if (!tests_give_one)
            facts.no_scores = "only a Pair Metrics node over every pair of the part gives one. Set its Pairs so, and "
                              "train again";
        else
            facts.no_scores = (facts.no_scores.empty() ? std::string("no whole Test of it was kept") : facts.no_scores) +
                              ". Run Train > Test > Run Test with it, then choose it again";
    }
    RequireLoadGoesOn(cancel);
    if (progress) progress("Ready", 3, 3);
    return loaded;
}

std::vector<std::vector<float>> VoiceModel::Embed(const std::vector<std::filesystem::path>& recordings,
                                                  const ModelCancel& cancel, const ModelProgress& progress) {
    std::vector<HeardKey> keys;
    keys.reserve(recordings.size());
    std::vector<std::filesystem::path> fresh;
    std::vector<HeardKey> fresh_keys;
    for (const auto& recording : recordings) {
        const auto now = SizeAndTime(recording);
        keys.emplace_back(recording, now ? now->first : 0, now ? now->second : 0);
        if (now && heard_.count(keys.back())) continue;
        if (std::find(fresh_keys.begin(), fresh_keys.end(), keys.back()) != fresh_keys.end()) continue;
        fresh.push_back(recording);
        fresh_keys.push_back(keys.back());
    }
    if (!fresh.empty() && !Hear(fresh, fresh_keys, cancel, progress)) return {};
    std::vector<std::vector<float>> voices;
    voices.reserve(keys.size());
    for (const HeardKey& key : keys) voices.push_back(heard_.at(key));
    return voices;
}

bool VoiceModel::Hear(const std::vector<std::filesystem::path>& recordings, const std::vector<HeardKey>& keys,
                      const ModelCancel& cancel, const ModelProgress& progress) {
    device_.Activate();
    const auto stopped = [&cancel] { return cancel && cancel(); };
    const int count = static_cast<int>(recordings.size());
    if (progress) progress("Reading the recordings", 0, 1);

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
        if (stopped()) return false;
        throw;
    }
    const auto& rows = entry.manifest->rows;
    const auto name = [&recordings](size_t i) { return "'" + PathText(recordings[i].filename()) + "'"; };
    std::vector<int64_t> read(rows.size());  // the samples the model reads of each
    for (size_t i = 0; i < rows.size(); ++i) {
        if (!rows[i].Usable()) throw std::runtime_error(name(i) + " cannot be used: " + rows[i].unusable);
        if (rows[i].rms < kSilentRms)
            throw std::runtime_error(name(i) + " is silent: there is no voice in it to compare. Choose another recording.");
        const int64_t samples = RecordingSamples(rows[i], facts_.sample_rate);
        if (facts_.clip_mode == AudioClipMode::Whole &&
            RefuseShortestClip(config_, {facts_.sample_rate, samples, samples}, name(i)))
            throw std::runtime_error(name(i) + " is too short for this model: it has " + SecondsText(rows[i].Seconds()) +
                                     ". Choose a longer recording.");
        read[i] = facts_.clip_mode == AudioClipMode::Whole ? samples : clip_samples_;
    }

    PreparedAudioReader reader(entry, config_.audio_preprocessing, static_cast<int>(kRecordingsAtATime), "VoiceModel");
    // Recordings long enough can still be too short without their silence (Voice Activity).
    if (const auto too_short = ShortestTrimmedClipCheck(config_, entry))
        reader.SetPreparedCheck([&, too_short](const PreparedAudioSet& set) {
            if (too_short(set).empty()) return std::string();
            const auto& left = set.Activity();
            return (count == 1 ? name(0) : std::string("One of the recordings")) +
                   " is too short for this model without its silence: " +
                   SecondsText(static_cast<double>(left->shortest) / left->sample_rate) +
                   " of sound is left. Choose a longer recording.";
        });
    if (normalize_) reader.SetNormalize(*normalize_);
    reader.PrepareFittedSteps(fitted_steps_, /*may_fit=*/false, {});
    try {
        reader.PrepareData(stopped);
    } catch (const std::exception&) {
        if (stopped()) return false;
        throw;
    }

    for (size_t begin = 0, together = 0; begin < rows.size(); begin += together) {
        if (stopped()) return false;
        together = TogetherFrom(read, begin, kSecondsAtATime * facts_.sample_rate);
        if (progress) progress("Hearing the recordings", static_cast<int>(begin), count);
        std::vector<size_t> indices(together);
        std::iota(indices.begin(), indices.end(), begin);
        std::vector<int32_t> frames;
        af::array features =
            reader.Scale(reader.ClipFeatures(indices.data(), indices.size(), AudioClipDraw{}, frames), frames);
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
        for (size_t r = 0; r < shape[0]; ++r) {
            std::vector<float> voice(values + r * shape[1], values + (r + 1) * shape[1]);
            if (!std::all_of(voice.begin(), voice.end(), [](float value) { return std::isfinite(value); }))
                throw std::runtime_error("The model gives numbers that are not finite (NaN or infinity) for " +
                                         name(begin + r) + ": its training broke down. Use an earlier checkpoint, or "
                                         "train again with a lower learning rate.");
            if (unit_length_ && !(LengthOf(voice) > 0.0))
                throw std::runtime_error("The model gives only zeros for " + name(begin + r) + ", which point nowhere: "
                                         "there is nothing to compare. Choose another recording.");
            heard_[keys[begin + r]] = std::move(voice);
        }
    }
    return !stopped();  // also when it was stopped during the last batch
}

std::vector<float> VoiceModel::VoiceOf(const std::vector<std::vector<float>>& embeddings) const {
    std::vector<float> voice(embeddings.front().size(), 0.0f);
    for (std::vector<float> each : embeddings) {
        if (each.size() != voice.size()) throw std::invalid_argument("the recordings' embeddings differ in length");
        if (unit_length_) BringToLengthOne(each);
        for (size_t i = 0; i < voice.size(); ++i) voice[i] += each[i] / static_cast<float>(embeddings.size());
    }
    if (unit_length_) BringToLengthOne(voice);
    return voice;
}

double VoiceModel::Score(const std::vector<std::vector<float>>& voice1,
                         const std::vector<std::vector<float>>& voice2) const {
    if (voice1.empty() || voice2.empty()) throw std::invalid_argument("each voice needs a recording");
    device_.Activate();
    const std::vector<float> a = VoiceOf(voice1), b = VoiceOf(voice2);
    if (a.size() != b.size()) throw std::invalid_argument("the recordings' embeddings differ in length");
    const PairRowScores scores = ComputePairRowScores(Tensor({1, a.size()}, a.data()), Tensor({1, b.size()}, b.data()),
                                                      facts_.cosine);
    return facts_.cosine ? scores.cosines.front() : scores.distances.front();
}

}  // namespace cyxwiz
