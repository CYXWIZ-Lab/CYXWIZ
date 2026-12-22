// Monotonic Alignment in the training step (TOFIX251 251.16a commit 3, design
// tofix251_s16 sections 15, 16, 17 and 19): the aligner graph of
// paired_speech_graph_test_util.h (text -> Embedding -> Means head ->
// Monotonic Alignment <- the audio through the Mel node; a Length Regulator
// 'Prior' of the Means by its Durations into an MSE on the audio; a 'Decoder'
// regulator into an L1 on the audio; a duration head whose MSE Loss reads
// the aligner's Durations as its target, log(1 + target)) compiled as the
// Engine compiles it and trained by the training executor on a synthetic
// corpus made here: six characters, each with its own Mel template (12 bins,
// drawn once), each row's frames its characters' templates repeated by known
// durations (2 to 5 frames) plus noise of 0.1, rows of 3 to 6 characters
// with no character twice in a row, padded in batches of 4 (16 Train rows, 4
// Validation rows).
//
// Checked: the run completes, validation included (its evaluation reads the
// made target too); the prior loss falls to under a fifth of its first
// epoch's, and the duration loss falls; after the run the aligner's
// durations meet ruling Q3 on every Train row: each row's real characters
// sum exactly to its own frames (the aligner reads the text's lengths on
// slot 0 and the audio's on slot 1, beside longer rows of its batch), its
// padded characters get 0, and each boundary (the running sum) is within one
// frame of the known durations. At a step, before training and after it,
// the duration loss's target is the aligner's output as the loss reads it:
// log(1 + durations) in Float32, with the text's lengths. And A7's words
// (SpeechAlignRefusal): a row with more characters than Mel frames is
// refused by line and path; one with as many is read. The speech batcher's
// own A7 check (PrepareData, before the first step) is in
// test_speech_batcher.
// Prints "test device:" (CYXWIZ_TEST_ARRAYFIRE_BACKEND) and its time.
#include "../src/core/audio_manifest.h"
#include "../src/core/dataset_batcher.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/graph_compiler_dataset_hooks.h"
#include "../src/core/model_builder.h"
#include "../src/core/paired_speech_text.h"
#include "../src/core/training_executor.h"
#include "../src/core/training_pass.h"
#include "oracle/training_oracle_test.h"
#include "paired_speech_graph_test_util.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace cyxwiz::test::paired_graph;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    if (!condition) {
        ++failures;
        std::cout << "  FAIL: " << message << "\n";
    }
}

constexpr size_t kBins = 12;
constexpr size_t kCharacters = 6;    // their ids 4..9 (after the vocabulary's special tokens)
constexpr int64_t kFirstId = 4;
constexpr size_t kBatch = 4;
constexpr size_t kTrainRows = 16;
constexpr size_t kValidationRows = 4;
constexpr int kEpochs = 80;          // a torch model of this graph met Q3 within 40 on 30 corpora and seeds
constexpr float kNoise = 0.1f;
constexpr int64_t kHop = 128;        // the graph's Mel node
constexpr int64_t kLongestFrames = 40;

// splitmix64: the same numbers on every compiler (the standard
// distributions are not).
struct Draws {
    uint64_t state = 0;
    uint64_t Next() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    double Uniform() { return static_cast<double>(Next() >> 11) * (1.0 / 9007199254740992.0); }
    int Between(int low, int high) { return low + static_cast<int>(Next() % static_cast<uint64_t>(high - low + 1)); }
    double Normal() {
        const double u1 = 1.0 - Uniform();
        const double u2 = Uniform();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
    }
};

struct Row {
    std::vector<int64_t> ids;
    std::vector<int32_t> durations;  // the known ones
    std::vector<float> frames;       // [sum(durations), kBins]
    int32_t FrameCount() const {
        int32_t sum = 0;
        for (const int32_t d : durations) sum += d;
        return sum;
    }
};

struct Corpus {
    std::vector<std::vector<float>> templates;  // one per character, kBins each
    std::vector<Row> train, validation;
};

Corpus MakeCorpus(uint64_t seed) {
    Draws draws{seed};
    Corpus corpus;
    corpus.templates.assign(kCharacters, std::vector<float>(kBins));
    for (auto& mel : corpus.templates)
        for (float& value : mel) value = static_cast<float>(draws.Normal());
    const auto row = [&]() {
        Row r;
        const int characters = draws.Between(3, 6);
        while (static_cast<int>(r.ids.size()) < characters) {
            const int64_t id = kFirstId + draws.Between(0, static_cast<int>(kCharacters) - 1);
            if (!r.ids.empty() && r.ids.back() == id) continue;
            r.ids.push_back(id);
            r.durations.push_back(draws.Between(2, 5));
        }
        for (size_t t = 0; t < r.ids.size(); ++t) {
            const auto& mel = corpus.templates[static_cast<size_t>(r.ids[t] - kFirstId)];
            for (int32_t f = 0; f < r.durations[t]; ++f)
                for (size_t c = 0; c < kBins; ++c)
                    r.frames.push_back(mel[c] + kNoise * static_cast<float>(draws.Normal()));
        }
        return r;
    };
    for (size_t i = 0; i < kTrainRows; ++i) corpus.train.push_back(row());
    for (size_t i = 0; i < kValidationRows; ++i) corpus.validation.push_back(row());
    return corpus;
}

// The parts a speech batcher gives in Align mode (no durations part): the
// text padded with [PAD] to the batch's longest, the audio's Mel frames (the
// graph's Mel node hands them on as they are) padded with 0, each with its
// rows' lengths.
cyxwiz::Batch MakeBatch(const Row* rows, size_t n) {
    size_t width = 0, frames = 0;
    for (size_t b = 0; b < n; ++b) {
        width = std::max(width, rows[b].ids.size());
        frames = std::max(frames, static_cast<size_t>(rows[b].FrameCount()));
    }
    std::vector<int64_t> text(n * width, cyxwiz::kSpeechTextPadId);
    std::vector<float> audio(n * frames * kBins, 0.0f);
    std::vector<int32_t> text_lengths(n), audio_lengths(n);
    for (size_t b = 0; b < n; ++b) {
        std::copy(rows[b].ids.begin(), rows[b].ids.end(), text.begin() + static_cast<std::ptrdiff_t>(b * width));
        std::copy(rows[b].frames.begin(), rows[b].frames.end(),
                  audio.begin() + static_cast<std::ptrdiff_t>(b * frames * kBins));
        text_lengths[b] = static_cast<int32_t>(rows[b].ids.size());
        audio_lengths[b] = rows[b].FrameCount();
    }
    cyxwiz::Batch batch;
    batch.fields.push_back({cyxwiz::kSpeechTextField, cyxwiz::Tensor({n, width}, text.data(), cyxwiz::DataType::Int64),
                            cyxwiz::Tensor({n}, text_lengths.data(), cyxwiz::DataType::Int32)});
    batch.fields.push_back({cyxwiz::kSpeechAudioField,
                            cyxwiz::Tensor({n, frames, kBins}, audio.data(), cyxwiz::DataType::Float32),
                            cyxwiz::Tensor({n}, audio_lengths.data(), cyxwiz::DataType::Int32)});
    batch.size = n;
    return batch;
}

// The corpus in file order, Train and Validation by phase, batches of 4.
class SyntheticSpeech final : public cyxwiz::IBatcher {
public:
    explicit SyntheticSpeech(const Corpus& corpus) : corpus_(corpus) {}
    cyxwiz::Batch GetNextBatch() override {
        const auto& rows = Rows();
        if (next_ >= rows.size()) return cyxwiz::Batch{};
        const size_t n = std::min(kBatch, rows.size() - next_);
        cyxwiz::Batch batch = MakeBatch(rows.data() + next_, n);
        next_ += n;
        batch.last = next_ >= rows.size();
        return batch;
    }
    void Reset() override { next_ = 0; }
    bool IsEpochComplete() const override { return next_ >= Rows().size(); }
    size_t GetNumBatches() const override { return (Rows().size() + kBatch - 1) / kBatch; }
    size_t GetNumSamples() const override { return Rows().size(); }
    void SetPhase(cyxwiz::BatcherPhase phase) override {
        phase_ = phase;
        next_ = 0;
    }
    bool HasPhase(cyxwiz::BatcherPhase phase) const override {
        return phase == cyxwiz::BatcherPhase::Train || phase == cyxwiz::BatcherPhase::Val;
    }
    void SetRoleTransform(const cyxwiz::RoleTransform&) override {}
    void SetFlatten(bool) override {}

    const std::vector<Row>& Rows() const {
        return phase_ == cyxwiz::BatcherPhase::Val ? corpus_.validation : corpus_.train;
    }

private:
    const Corpus& corpus_;
    cyxwiz::BatcherPhase phase_ = cyxwiz::BatcherPhase::Train;
    size_t next_ = 0;
};

// A loaded paired set the compile reads (its texts and its longest
// recording, kLongestFrames Mel frames), no durations column.
void Install() {
    auto manifest = std::make_shared<cyxwiz::AudioManifest>();
    manifest->paired = true;
    manifest->fingerprint = "monotonic alignment training";
    const char* const texts[8] = {"the cat sat", "a dog ran", "we sing", "hello there",
                                  "red sky",     "blue sea",  "old tree", "my hat"};
    for (size_t i = 0; i < 8; ++i) {
        cyxwiz::AudioManifestRow row;
        row.path = "clip" + std::to_string(i) + ".wav";
        row.sample_rate = 8000;
        row.channels = 1;
        row.frames = kHop * (kLongestFrames - 1) - 64 * static_cast<int64_t>(i);
        row.rms = 0.1;
        row.text = texts[i];
        row.line = i + 2;
        manifest->rows.push_back(row);
    }
    cyxwiz::GraphCompilerDatasetHooks hooks;
    hooks.is_dataset_registered = [](const std::string&) { return true; };
    hooks.labels_from_structure = [](const std::string& category) -> std::optional<bool> {
        return category == "paired_speech";
    };
    hooks.preprocessing_domain = [](const std::string& category) -> std::optional<cyxwiz::PreprocessingDomain> {
        if (category == "paired_speech") return cyxwiz::PreprocessingDomain::Audio;
        return std::nullopt;
    };
    cyxwiz::SetGraphCompilerDatasetHooks(hooks);
    cyxwiz::GraphDatasetCatalog catalog;
    catalog.is_kind = [](const std::string&, cyxwiz::GraphDatasetKind kind) {
        return kind == cyxwiz::GraphDatasetKind::Audio;
    };
    std::shared_ptr<const cyxwiz::AudioManifest> shared = manifest;
    catalog.audio_clips = [shared](const std::string&) -> std::optional<cyxwiz::GraphAudioClips> {
        return cyxwiz::GraphAudioClips{8000, kHop * (kLongestFrames - 1), cyxwiz::AudioClipMode::Whole,
                                       kHop * (kLongestFrames - 1) - 64 * 7, shared};
    };
    cyxwiz::SetGraphDatasetCatalog(catalog);
}

std::vector<float> Floats(const cyxwiz::Tensor& tensor) {
    const float* data = tensor.ReadData<float>();
    return std::vector<float>(data, data + tensor.NumElements());
}

std::vector<int32_t> Ints(const cyxwiz::Tensor& tensor) {
    const int32_t* data = tensor.ReadData<int32_t>();
    return std::vector<int32_t>(data, data + tensor.NumElements());
}

size_t LossIndex(const cyxwiz::TrainingConfiguration& config, int node_id) {
    for (size_t i = 0; i < config.losses.size(); ++i)
        if (config.losses[i].node_id == node_id) return i;
    return config.losses.size();
}

// How the aligner's durations meet ruling Q3 on a pass's rows.
struct Alignment {
    size_t rows = 0;
    size_t sums_exact = 0;     // real characters sum to the row's frames, padded ones 0
    size_t within_one = 0;     // and each boundary within one frame of the known
    size_t exact = 0;          // the known durations exactly
    bool targets_read = true;  // the duration loss's target was the aligner's output at every step
};

// One pass of `batcher`'s Train rows through `model` as a step reads them:
// the forward, then the made target read after it (ReadMadeTargets); the
// aligner's Durations against the known ones, and the duration loss's
// target (loss `duration`) against log(1 + those durations) with the text's
// lengths.
Alignment AlignTrainRows(cyxwiz::IExecutableModel& model, const cyxwiz::TrainingConfiguration& config,
                         SyntheticSpeech& batcher, int aligner, int aligner_pin, size_t duration,
                         const std::string& when) {
    Alignment out;
    batcher.SetPhase(cyxwiz::BatcherPhase::Train);
    batcher.Reset();
    model.SetTraining(false);
    cyxwiz::TrainingPassBatches batches(batcher, config);
    cyxwiz::TrainingStepInput step;
    size_t first_row = 0;
    while (batches.Next(step)) {
        Check(step.ForLoss(duration).targets == nullptr, when + ": before the forward the made target is not read");
        cyxwiz::ForwardStep(model, config, step);
        batches.ReadMadeTargets(model, step);
        const cyxwiz::Tensor durations = model.OutputOf(aligner, aligner_pin);
        const size_t n = step.size;
        const size_t width = durations.Shape().size() == 2 ? durations.Shape()[1] : 0;
        Check(durations.GetDataType() == cyxwiz::DataType::Int32 && durations.Shape().size() == 2 &&
                  durations.Shape()[0] == n,
              when + ": the aligner's Durations are Int32 [rows, characters]");
        if (width == 0) return out;
        const std::vector<int32_t> found = Ints(durations);

        // The duration loss's target: the aligner's output as it reads it.
        const cyxwiz::TrainingStepInput made = step.ForLoss(duration);
        bool same = made.targets && made.targets->GetDataType() == cyxwiz::DataType::Float32 &&
                    made.targets->Shape() == durations.Shape() && made.target_lengths &&
                    made.target_lengths->MaxLength() == width;
        if (same) {
            const std::vector<float> targets = Floats(*made.targets);
            const std::vector<int32_t> lengths = Ints(made.target_lengths->Lengths());
            for (size_t i = 0; same && i < found.size(); ++i)
                same = std::abs(targets[i] - std::log1p(static_cast<float>(found[i]))) <= 1e-6f;
            for (size_t b = 0; same && b < n; ++b)
                same = lengths[b] == static_cast<int32_t>(batcher.Rows()[first_row + b].ids.size());
        }
        out.targets_read = out.targets_read && same;

        if (first_row == 0) {
            // The debugger evaluates the primary loss on a borrowed sample.
            auto sample_config = config;
            sample_config.losses = {config.losses[duration]};
            cyxwiz::Tensor storage;
            auto sample = cyxwiz::TrainingPassBatches::SampleStep(*step.batch, sample_config, storage);
            Check(!sample.targets, when + ": sample waits for model-produced durations");
            cyxwiz::TrainingPassBatches::ResolveSampleTarget(model, sample_config, sample, storage);
            Check(sample.targets == &storage && made.targets && sample.target_lengths &&
                      sample.target_lengths->MaxLength() == width && Floats(storage) == Floats(*made.targets),
                  when + ": debugger keeps the same converted duration targets as training");
        }

        for (size_t b = 0; b < n; ++b) {
            const Row& row = batcher.Rows()[first_row + b];
            ++out.rows;
            int32_t sum = 0, known = 0, worst = 0;
            bool padded_zero = true, exact = true;
            for (size_t t = 0; t < width; ++t) {
                const int32_t d = found[b * width + t];
                if (t >= row.ids.size()) {
                    padded_zero = padded_zero && d == 0;
                    continue;
                }
                sum += d;
                known += row.durations[t];
                worst = std::max(worst, std::abs(sum - known));
                exact = exact && d == row.durations[t];
            }
            if (sum == row.FrameCount() && padded_zero) ++out.sums_exact;
            if (sum == row.FrameCount() && padded_zero && worst <= 1) ++out.within_one;
            if (exact) ++out.exact;
        }
        first_row += n;
    }
    return out;
}

void CheckTraining(const fs::path& work) {
    std::cout << "the aligner graph trains\n";
    const Aligner a = AlignerGraph(kBins);
    cyxwiz::TrainingConfiguration config = Compile(a.g);
    Check(!config.HasErrors(), "it compiles: " + ErrorsOf(config));
    if (config.HasErrors()) return;
    const size_t prior = LossIndex(config, a.prior_loss);
    const size_t duration = LossIndex(config, a.duration_loss);
    Check(prior < config.losses.size() && duration < config.losses.size() &&
              config.losses[duration].target_made_by.node_id == a.aligner,
          "the prior loss and the duration loss (its target the aligner's) are the run's");
    if (prior >= config.losses.size() || duration >= config.losses.size()) return;
    const int aligner_pin = config.losses[duration].target_made_by.pin_id;

    config.epochs = kEpochs;
    config.batch_size = static_cast<int>(kBatch);
    config.learning_rate = 0.01f;
    config.model_seed = 251;
    config.shuffle = false;
    config.save_best_checkpoint = false;
    config.early_stopping_patience = 0;
    config.validation_freq = 1;
    config.log_interval = 0;
    config.checkpoint_dir = (work / "run").string();

    const Corpus corpus = MakeCorpus(251);
    auto batcher = std::make_shared<SyntheticSpeech>(corpus);

    // At a step of an untrained model: the made target is the aligner's
    // output, and each row's durations sum to its own frames.
    {
        auto fresh = cyxwiz::BuildExecutableFromConfig(config);
        Check(fresh.ok(), "it builds: " + fresh.error_message);
        if (!fresh.ok()) return;
        const Alignment before =
            AlignTrainRows(*fresh.model, config, *batcher, a.aligner, aligner_pin, duration, "untrained");
        Check(before.targets_read, "untrained: the duration loss's target is log(1 + the aligner's Durations) with "
                                   "the text's lengths");
        Check(before.rows == kTrainRows && before.sums_exact == kTrainRows,
              "untrained: every row's durations sum to its own frames, its padded characters 0 (" +
                  std::to_string(before.sums_exact) + " of " + std::to_string(before.rows) + ")");
    }

    cyxwiz::RoleBatchers roles;
    roles.train = batcher;
    roles.dev = batcher;
    auto executor = std::make_unique<cyxwiz::TrainingExecutor>(config, cyxwiz::RunBatchers::Roles(std::move(roles)));
    executor->Train(kEpochs, static_cast<int>(kBatch), nullptr, nullptr, nullptr);
    const auto metrics = executor->GetMetrics();
    Check(metrics.terminal_status == "completed",
          "the run completes (" + metrics.terminal_status + ": " + metrics.terminal_reason + ")");
    Check(metrics.loss_histories.size() == config.losses.size(), "each loss has its history");
    if (metrics.loss_histories.size() != config.losses.size()) return;
    const auto& prior_history = metrics.loss_histories[prior];
    const auto& duration_history = metrics.loss_histories[duration];
    Check(prior_history.train.size() == static_cast<size_t>(kEpochs) &&
              duration_history.train.size() == static_cast<size_t>(kEpochs),
          "every epoch trained");
    if (prior_history.train.size() != static_cast<size_t>(kEpochs) ||
        duration_history.train.size() != static_cast<size_t>(kEpochs))
        return;
    std::cout << "  prior loss " << prior_history.train.front() << " -> " << prior_history.train.back()
              << ", duration loss " << duration_history.train.front() << " -> " << duration_history.train.back()
              << "\n";
    Check(prior_history.train.back() < 0.2f * prior_history.train.front(),
          "the prior loss falls to under a fifth of its first epoch's");
    Check(duration_history.train.back() < duration_history.train.front(), "the duration loss falls");
    Check(!prior_history.val.empty() && std::isfinite(prior_history.val.back()) && !duration_history.val.empty() &&
              std::isfinite(duration_history.val.back()),
          "validation evaluates every loss, the duration loss on the made target too");

    auto model = executor->ReleaseModel();
    Check(model != nullptr, "the model is kept");
    if (!model) return;
    const Alignment after = AlignTrainRows(*model, config, *batcher, a.aligner, aligner_pin, duration, "trained");
    std::cout << "  trained: " << after.exact << " of " << after.rows << " rows exactly the known durations\n";
    Check(after.targets_read, "trained: the duration loss's target is log(1 + the aligner's Durations) with the "
                              "text's lengths");
    Check(after.rows == kTrainRows && after.sums_exact == kTrainRows,
          "trained: every row's durations sum exactly to its own frames");
    Check(after.within_one == kTrainRows,
          "trained (ruling Q3): each boundary within one frame of the known durations (" +
              std::to_string(after.within_one) + " of " + std::to_string(after.rows) + " rows)");
}

// A7 (SpeechAlignRefusal): a row with more characters than Mel frames.
void CheckTooFewFrames() {
    std::cout << "a row with fewer frames than characters\n";
    cyxwiz::AudioManifest manifest;
    manifest.paired = true;
    for (const auto& [text, line] : {std::pair{"the cat sat", 2}, std::pair{"A dog", 3}}) {
        cyxwiz::AudioManifestRow row;
        row.path = "wavs/clip" + std::to_string(line) + ".wav";
        row.text = text;
        row.line = static_cast<size_t>(line);
        manifest.rows.push_back(row);
    }
    Check(cyxwiz::SpeechAlignRefusal(manifest, {0, 1}, {11, 4}, true) ==
              "line 3 ('wavs/clip3.wav') has 5 characters and 4 Mel frames: Align gives every character at least "
              "one frame, so a recording needs at least as many frames as characters. Use a smaller hop length on "
              "the Mel node, or leave the row out.",
          "A7: refused by line and path, in its words");
    Check(cyxwiz::SpeechAlignRefusal(manifest, {0, 1}, {11, 5}, true).empty(),
          "as many frames as characters are read");
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_monotonic_alignment_training")) return 1;
    const auto start = std::chrono::steady_clock::now();
    const fs::path work = fs::temp_directory_path() /
                          ("cyxwiz_monotonic_alignment_" +
                           std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    Install();
    try {
        CheckTraining(work);
        CheckTooFewFrames();
    } catch (const std::exception& error) {
        Check(false, std::string("threw: ") + error.what());
    }
    std::error_code ec;
    fs::remove_all(work, ec);
    const auto ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
    std::cout << "test_monotonic_alignment_training: " << ms << " ms\n";
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " (" << failures << " failures)\n";
    return failures == 0 ? 0 : 1;
}
