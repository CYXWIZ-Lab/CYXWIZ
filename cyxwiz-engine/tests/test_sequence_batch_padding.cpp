// Sequence batches padded to their longest row, not the context
// (SequenceBatcherConfig::pad_to_longest_row): each batch's steps for causal LM windows, preference
// pairs, tagged sentences and word + POS packing; a mixed batch as long as
// its longest row and the same ids, targets and lengths as the full-length
// batch's first steps; resume skipping, the batch count and drop_last as
// before; the gate that keeps full padding for a model that reads it; and
// the same loss and gradients for a short batch as for the full-length one
// through a causal decoder, a bidirectional LSTM tagger and the DPO step.
#include "core/model_builder.h"
#include "core/preference_step.h"
#include "core/sequence_batcher.h"
#include "core/training_batcher_setup.h"
#include "core/training_pass.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <limits>
#include <vector>

using namespace cyxwiz;

namespace {

int failures = 0;
int checks = 0;

void Require(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        std::cerr << "FAIL: " << what << "\n";
        ++failures;
    }
}

constexpr int64_t kIgnore = -100;
constexpr size_t kContext = 8;
constexpr size_t kVocabulary = 7;

std::vector<int64_t> Host64(const Tensor& tensor) {
    const int64_t* values = tensor.ReadData<int64_t>();
    return std::vector<int64_t>(values, values + tensor.NumElements());
}

std::vector<int32_t> Host32(const Tensor& tensor) {
    const int32_t* values = tensor.ReadData<int32_t>();
    return std::vector<int32_t>(values, values + tensor.NumElements());
}

std::vector<float> HostF(const Tensor& tensor) {
    const float* values = tensor.ReadData<float>();
    return std::vector<float>(values, values + tensor.NumElements());
}

// An unpadded token window of n ids (a window holds up to context + 1: the
// last target), ids 1.. cycling below the vocabulary; 0 is the pad id.
SequenceSample Window(size_t n, int64_t first = 1) {
    SequenceSample sample;
    for (size_t i = 0; i < n; ++i) sample.word_ids.push_back(1 + (first + static_cast<int64_t>(i)) % 6);
    return sample;
}

SequenceBatcherConfig CausalConfig(size_t batch_size, bool short_batches) {
    SequenceBatcherConfig config;
    config.batch_size = batch_size;
    config.max_sequence_length = kContext;
    config.create_causal_lm_targets = true;
    config.word_pad_id = 0;
    config.target_ignore_index = kIgnore;
    config.tag_ignore_index = kIgnore;
    config.pad_to_longest_row = short_batches;
    return config;
}

std::vector<Batch> Drain(SequenceBatcher& batcher) {
    std::vector<Batch> batches;
    for (Batch batch = batcher.GetNextBatch(); batch.size > 0; batch = batcher.GetNextBatch())
        batches.push_back(std::move(batch));
    return batches;
}

// `tensor` [rows, full, inner...] cut to its first `steps` steps.
std::vector<int64_t> FirstSteps(const Tensor& tensor, size_t steps) {
    const auto& shape = tensor.Shape();
    const size_t rows = shape[0], full = shape[1], inner = shape.size() > 2 ? shape[2] : 1;
    const std::vector<int64_t> values = Host64(tensor);
    std::vector<int64_t> cut;
    for (size_t r = 0; r < rows; ++r)
        for (size_t s = 0; s < steps; ++s)
            for (size_t k = 0; k < inner; ++k) cut.push_back(values[(r * full + s) * inner + k]);
    return cut;
}

// Every value of `tensor` past its first `steps` steps is `fill`.
bool RestIs(const Tensor& tensor, size_t steps, int64_t fill) {
    const auto& shape = tensor.Shape();
    const size_t rows = shape[0], full = shape[1], inner = shape.size() > 2 ? shape[2] : 1;
    const std::vector<int64_t> values = Host64(tensor);
    for (size_t r = 0; r < rows; ++r)
        for (size_t s = steps; s < full; ++s)
            for (size_t k = 0; k < inner; ++k)
                if (values[(r * full + s) * inner + k] != fill) return false;
    return true;
}

// A short batch is the full-length one's first steps, the rest padding.
void RequireSameBatch(const Batch& short_batch, const Batch& full, const std::string& what) {
    const size_t steps = short_batch.data.Shape().at(1);
    Require(short_batch.size == full.size && short_batch.row_ids == full.row_ids, what + ": same rows");
    Require(steps <= full.data.Shape().at(1), what + ": no longer than the full length");
    Require(FirstSteps(short_batch.data, steps) == Host64(short_batch.data), what + ": data is [rows, steps(, 2)]");
    Require(FirstSteps(full.data, steps) == Host64(short_batch.data), what + ": the same ids");
    Require(Host32(short_batch.lengths) == Host32(full.lengths), what + ": the same lengths");
    if (!full.labels.Shape().empty()) {
        Require(short_batch.labels.Shape() == std::vector<size_t>({short_batch.size, steps}), what + ": labels shape");
        Require(FirstSteps(full.labels, steps) == Host64(short_batch.labels), what + ": the same targets");
        Require(RestIs(full.labels, steps, kIgnore), what + ": the cut targets were all ignored");
    }
    if (full.HasPair()) {
        Require(short_batch.paired_data.Shape() == short_batch.labels.Shape(), what + ": the pair shares the length");
        Require(FirstSteps(full.paired_data, steps) == Host64(short_batch.paired_data), what + ": rejected ids");
        Require(FirstSteps(full.paired_labels, steps) == Host64(short_batch.paired_labels), what + ": rejected targets");
        Require(RestIs(full.paired_labels, steps, kIgnore), what + ": the cut rejected targets were ignored");
        Require(Host32(short_batch.paired_lengths) == Host32(full.paired_lengths), what + ": rejected lengths");
    }
}

std::vector<size_t> Steps(const std::vector<Batch>& batches) {
    std::vector<size_t> steps;
    for (const auto& batch : batches) steps.push_back(batch.data.Shape().at(1));
    return steps;
}

void BatcherChecks() {
    // Causal LM windows: 3, 6 and 2 tokens, one longer than the context (its
    // last target is the id past the row), one with a prompt mask.
    std::vector<SequenceSample> windows = {Window(3), Window(6, 2), Window(2, 3), Window(kContext + 1, 4),
                                           Window(5, 5)};
    windows[4].target_mask = {0, 0, 1, 1};
    {
        auto cfg = CausalConfig(2, false);
        cfg.drop_last = true;
        SequenceBatcher drop(windows, cfg);
        drop.SkipBatches(2);
        Require(drop.IsEpochComplete(), "skipping all full batches leaves no dropped tail");
        const size_t maximum = std::numeric_limits<size_t>::max();
        drop.Reset();
        drop.SkipBatches(maximum / 2 + 1);
        Require(drop.IsEpochComplete(), "oversized sequence skips stop at the end");
        SequenceBatcher huge(windows, CausalConfig(maximum, false));
        Require(huge.GetNumBatches() == 1, "count the single partial sequence batch without overflow");
    }
    {
        SequenceBatcher short_batches(windows, CausalConfig(2, true));
        SequenceBatcher full(windows, CausalConfig(2, false));
        Require(short_batches.GetNumBatches() == full.GetNumBatches(), "windows: the same batch count");
        const auto a = Drain(short_batches), b = Drain(full);
        Require(Steps(a) == std::vector<size_t>({6, kContext, 5}), "windows: each batch as long as its longest row");
        Require(Steps(b) == std::vector<size_t>({kContext, kContext, kContext}), "windows: full length without it");
        for (size_t i = 0; i < std::min(a.size(), b.size()); ++i)
            RequireSameBatch(a[i], b[i], "windows batch " + std::to_string(i));
        Require(std::fabs(short_batches.MeanBatchSteps() - (6.0 + 8.0 + 5.0) / 3.0) < 1e-9, "windows: mean steps");
        Require(full.MeanBatchSteps() == static_cast<double>(kContext), "windows: mean steps at full length");
    }

    // Rounded up to a multiple (few distinct shapes for the device's buffer
    // cache), never past the context; the same targets, the rest ignored.
    {
        SequenceBatcherConfig rounded = CausalConfig(2, true);
        rounded.pad_step_multiple = 4;
        SequenceBatcher short_batches(windows, rounded);
        SequenceBatcher full(windows, CausalConfig(2, false));
        const auto a = Drain(short_batches), b = Drain(full);
        Require(Steps(a) == std::vector<size_t>({kContext, kContext, kContext}),
                "rounded: 6 and 5 round up to 8, the context caps the long row");
        SequenceBatcher small_batch({Window(3), Window(2, 2)}, rounded);
        const auto c = Drain(small_batch);
        Require(Steps(c) == std::vector<size_t>({4}), "rounded: 3 rounds up to 4");
        SequenceBatcher small_full({Window(3), Window(2, 2)}, CausalConfig(2, false));
        const auto d = Drain(small_full);
        if (!c.empty() && !d.empty()) RequireSameBatch(c[0], d[0], "rounded batch");
        for (size_t i = 0; i < std::min(a.size(), b.size()); ++i)
            RequireSameBatch(a[i], b[i], "rounded windows batch " + std::to_string(i));
    }

    // A window ending in pad ids (a Text Tokenizer's padded row): its padding
    // is not a real token, so the batch stops at its last real one.
    {
        SequenceSample padded = Window(3);
        padded.word_ids.insert(padded.word_ids.end(), 4, 0);
        SequenceBatcher short_batches({padded}, CausalConfig(1, true));
        SequenceBatcher full({padded}, CausalConfig(1, false));
        const auto a = Drain(short_batches), b = Drain(full);
        Require(Steps(a) == std::vector<size_t>({3}), "padded window: 3 steps");
        if (!a.empty() && !b.empty()) RequireSameBatch(a[0], b[0], "padded window");
    }

    // Preference pairs: chosen and rejected share the longer one's length.
    {
        std::vector<SequenceSample> pairs = {Window(3), Window(4, 2)};
        pairs[0].rejected_word_ids = Window(7, 3).word_ids;
        pairs[0].target_mask = {0, 1};
        pairs[0].rejected_target_mask = {0, 1, 1, 1, 1, 1};
        pairs[1].rejected_word_ids = Window(2, 4).word_ids;
        SequenceBatcher short_batches(pairs, CausalConfig(1, true));
        SequenceBatcher full(pairs, CausalConfig(1, false));
        const auto a = Drain(short_batches), b = Drain(full);
        Require(Steps(a) == std::vector<size_t>({7, 4}), "pairs: the longer half's length");
        for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
            Require(a[i].paired_data.Shape() == a[i].data.Shape(), "pairs: one shape for both halves");
            RequireSameBatch(a[i], b[i], "pairs batch " + std::to_string(i));
        }
    }

    // Tagged sentences, and the word + POS packing: words and tags as long as
    // the sentence.
    for (const bool pack : {false, true}) {
        std::vector<SequenceSample> sentences(3);
        const std::vector<size_t> words = {2, 5, 3};
        for (size_t s = 0; s < sentences.size(); ++s)
            for (size_t i = 0; i < words[s]; ++i) {
                sentences[s].word_ids.push_back(static_cast<int64_t>(1 + i));
                sentences[s].pos_ids.push_back(static_cast<int64_t>(2 + i));
                sentences[s].tag_ids.push_back(static_cast<int64_t>(i % 3));
            }
        SequenceBatcherConfig config;
        config.batch_size = 2;
        config.max_sequence_length = 0;  // the longest sentence
        config.tag_ignore_index = kIgnore;
        config.pack_pos_ids = pack;
        config.pad_to_longest_row = true;
        SequenceBatcher short_batches(sentences, config);
        config.pad_to_longest_row = false;
        SequenceBatcher full(sentences, config);
        const auto a = Drain(short_batches), b = Drain(full);
        const std::string what = pack ? "POS packing" : "tags";
        Require(Steps(a) == std::vector<size_t>({5, 3}), what + ": each batch as long as its longest sentence");
        Require(Steps(b) == std::vector<size_t>({5, 5}), what + ": the longest sentence without it");
        if (pack && !a.empty()) Require(a[1].data.Shape() == std::vector<size_t>({1, 3, 2}), what + ": [rows, steps, 2]");
        for (size_t i = 0; i < std::min(a.size(), b.size()); ++i)
            RequireSameBatch(a[i], b[i], what + " batch " + std::to_string(i));
    }

    // Shuffled, resumed and drop_last: the same rows in the same batches.
    {
        std::vector<SequenceSample> many;
        for (size_t i = 0; i < 11; ++i) many.push_back(Window(2 + i % 7, static_cast<int64_t>(i)));
        SequenceBatcherConfig config = CausalConfig(3, true);
        config.shuffle = true;
        config.drop_last = true;
        config.seed = 7;
        SequenceBatcher short_batches(many, config);
        config.pad_to_longest_row = false;
        SequenceBatcher full(many, config);
        Require(short_batches.GetNumBatches() == 3 && full.GetNumBatches() == 3, "drop_last: 3 of 11 rows in 3s");
        short_batches.BeginEpoch(99);
        full.BeginEpoch(99);
        const auto a = Drain(short_batches), b = Drain(full);
        Require(a.size() == 3 && b.size() == 3, "drop_last: the remainder is left out");
        for (size_t i = 0; i < std::min(a.size(), b.size()); ++i)
            RequireSameBatch(a[i], b[i], "shuffled batch " + std::to_string(i));
        Require(!a.empty() && a.back().last, "drop_last: the third batch is the last");

        short_batches.BeginEpoch(99);
        short_batches.SkipBatches(2);
        const auto resumed = Drain(short_batches);
        Require(resumed.size() == 1, "resume: one batch left after skipping two");
        if (!resumed.empty() && a.size() == 3) {
            Require(resumed[0].row_ids == a[2].row_ids, "resume: the third batch's rows");
            RequireSameBatch(resumed[0], b[2], "resumed batch");
        }
    }
}

CompiledLayer Layer(gui::NodeType type, std::map<std::string, std::string> parameters, int units = 0) {
    CompiledLayer layer;
    layer.type = type;
    layer.parameters = std::move(parameters);
    layer.units = units;
    return layer;
}

TrainingConfiguration LanguageModel(gui::NodeType loss) {
    TrainingConfiguration cfg;
    cfg.sequence_batch.enabled = true;
    cfg.sequence_batch.create_causal_lm_targets = true;
    cfg.input_size = kContext;
    cfg.output_size = kVocabulary;
    cfg.loss_type = loss;
    cfg.optimizer_type = gui::NodeType::SGD;
    cfg.learning_rate = 0.01f;
    cfg.layers = {
        Layer(gui::NodeType::Embedding, {{"num_embeddings", std::to_string(kVocabulary)}, {"embedding_dim", "8"}}),
        Layer(gui::NodeType::PositionalEncoding, {{"d_model", "8"}, {"max_sequence_length", std::to_string(kContext)},
                                                   {"encoding_type", "learned"}}),
        Layer(gui::NodeType::TransformerDecoder,
              {{"d_model", "8"}, {"num_heads", "2"}, {"dim_feedforward", "16"}, {"dropout", "0"},
               {"norm_first", "true"}}),
        Layer(gui::NodeType::TimeDistributed, {{"units", std::to_string(kVocabulary)}}, kVocabulary)};
    return cfg;
}

TrainingConfiguration Tagger() {
    TrainingConfiguration cfg;
    cfg.sequence_batch.enabled = true;
    cfg.input_size = kContext;
    cfg.output_size = 3;
    cfg.loss_type = gui::NodeType::CrossEntropyLoss;
    cfg.optimizer_type = gui::NodeType::SGD;
    cfg.learning_rate = 0.01f;
    cfg.layers = {
        Layer(gui::NodeType::Embedding, {{"num_embeddings", std::to_string(kVocabulary)}, {"embedding_dim", "6"}}),
        Layer(gui::NodeType::LSTM, {{"hidden_size", "5"}, {"bidirectional", "true"}, {"return_sequences", "true"}}),
        Layer(gui::NodeType::TimeDistributed, {{"units", "3"}}, 3)};
    return cfg;
}

void GateChecks() {
    std::string why;
    Require(SequenceBatchesPadToLongest(LanguageModel(gui::NodeType::CrossEntropyLoss), &why),
            "gate: a causal decoder takes short batches (" + why + ")");
    Require(SequenceBatchesPadToLongest(Tagger(), &why), "gate: a length-reading BiLSTM tagger does (" + why + ")");
    TrainingConfiguration empty;
    Require(SequenceBatchesPadToLongest(empty), "gate: no layers, nothing reads the padding");

    TrainingConfiguration flat = LanguageModel(gui::NodeType::CrossEntropyLoss);
    flat.layers.insert(flat.layers.begin() + 3, Layer(gui::NodeType::Flatten, {}));
    flat.layers[3].name = "Flatten";
    why.clear();
    Require(!SequenceBatchesPadToLongest(flat, &why), "gate: a Flatten needs the full length");
    Require(why.find("Flatten") != std::string::npos, "gate: names the layer (" + why + ")");

    TrainingConfiguration unmasked = Tagger();
    unmasked.layers[1].parameters["return_sequences"] = "false";
    Require(!SequenceBatchesPadToLongest(unmasked), "gate: an LSTM that ends the steps keeps full padding");
}

TrainingStepInput Step(const Batch& batch, StepKind kind) {
    TrainingStepInput step;
    step.batch = &batch;
    step.kind = kind;
    step.targets = &batch.labels;
    step.size = batch.size;
    step.ignore_index = kIgnore;
    return step;
}

float MaxDifference(const std::map<std::string, Tensor>& a, const std::map<std::string, Tensor>& b) {
    float worst = a.size() == b.size() ? 0.0f : INFINITY;
    for (const auto& [name, tensor] : a) {
        const auto it = b.find(name);
        if (it == b.end() || it->second.Shape() != tensor.Shape()) return INFINITY;
        const auto x = HostF(tensor), y = HostF(it->second);
        for (size_t i = 0; i < x.size(); ++i) worst = std::max(worst, std::fabs(x[i] - y[i]));
    }
    return worst;
}

// One batch's loss and gradients, short and full: the same up to rounding.
void RequireSameStep(IExecutableModel& model, Loss& loss, const TrainingConfiguration& cfg, const Batch& short_batch,
                     const Batch& full, StepKind kind, const std::string& what) {
    const TrainingStepInput a = Step(short_batch, kind), b = Step(full, kind);
    model.SetTraining(true);
    Tensor short_out = ForwardStep(model, cfg, a);
    const float short_loss = loss.Forward(short_out, *a.targets).ReadData<float>()[0];
    BackwardStep(model, loss, short_out, a);
    const auto short_grads = DeepCopyTensors(model.GetGradients());
    Tensor full_out = ForwardStep(model, cfg, b);
    const float full_loss = loss.Forward(full_out, *b.targets).ReadData<float>()[0];
    BackwardStep(model, loss, full_out, b);
    const auto full_grads = model.GetGradients();
    Require(std::isfinite(short_loss) && std::fabs(short_loss - full_loss) <= 1e-5f * std::max(1.0f, full_loss),
            what + ": the same loss (short " + std::to_string(short_loss) + ", full " + std::to_string(full_loss) +
                ")");
    const float grad_gap = MaxDifference(short_grads, full_grads);
    Require(!short_grads.empty() && grad_gap <= 1e-5f, what + ": the same gradients (gap " + std::to_string(grad_gap) +
                                                            ")");
}

void LossChecks() {
    std::vector<SequenceSample> windows = {Window(3), Window(6, 2), Window(2, 3), Window(kContext + 1, 4),
                                           Window(5, 5)};
    windows[1].target_mask = {0, 0, 0, 1, 1};
    {
        const TrainingConfiguration cfg = LanguageModel(gui::NodeType::CrossEntropyLoss);
        BuiltExecutableModel built = BuildExecutableFromConfig(cfg);
        if (!built.ok() || !built.loss) throw std::runtime_error("causal model: " + built.error_message);
        SequenceBatcher short_batches(windows, CausalConfig(2, true));
        SequenceBatcher full(windows, CausalConfig(2, false));
        const auto a = Drain(short_batches), b = Drain(full);
        Require(a.size() == 3 && b.size() == 3 && a[0].data.Shape()[1] < kContext, "causal: a short batch to compare");
        for (size_t i = 0; i < std::min(a.size(), b.size()); ++i)
            RequireSameStep(*built.model, *built.loss, cfg, a[i], b[i], StepKind::NextToken,
                            "causal decoder batch " + std::to_string(i));
    }
    {
        const TrainingConfiguration cfg = Tagger();
        BuiltExecutableModel built = BuildExecutableFromConfig(cfg);
        if (!built.ok() || !built.loss) throw std::runtime_error("tagger: " + built.error_message);
        Require(built.model->ReadsSequenceLengths(), "tagger: the BiLSTM reads the lengths");
        std::vector<SequenceSample> sentences(3);
        const std::vector<size_t> words = {2, 5, 3};
        for (size_t s = 0; s < sentences.size(); ++s)
            for (size_t i = 0; i < words[s]; ++i) {
                sentences[s].word_ids.push_back(static_cast<int64_t>(1 + (i + s) % 6));
                sentences[s].tag_ids.push_back(static_cast<int64_t>((i + s) % 3));
            }
        SequenceBatcherConfig config;
        config.batch_size = 2;
        config.max_sequence_length = kContext;
        config.tag_ignore_index = kIgnore;
        config.pad_to_longest_row = true;
        SequenceBatcher short_batches(sentences, config);
        config.pad_to_longest_row = false;
        SequenceBatcher full(sentences, config);
        const auto a = Drain(short_batches), b = Drain(full);
        for (size_t i = 0; i < std::min(a.size(), b.size()); ++i)
            RequireSameStep(*built.model, *built.loss, cfg, a[i], b[i], StepKind::Tags,
                            "BiLSTM tagger batch " + std::to_string(i));
    }
    {
        // DPO: the pair loss and its summed gradients
        const TrainingConfiguration cfg = LanguageModel(gui::NodeType::PreferencePairLoss);
        BuiltExecutableModel built = BuildExecutableFromConfig(cfg);
        if (!built.ok()) throw std::runtime_error("preference model: " + built.error_message);
        std::string error;
        auto reference = BuildPreferenceReference(cfg, *built.model, true, "", error);
        if (!reference) throw std::runtime_error("preference reference: " + error);
        // One step away from the reference, so the margins are not all 0.
        auto params = built.model->GetParameters();
        for (auto& [name, tensor] : params) tensor = tensor * 1.1f;
        built.model->SetParameters(params);
        std::vector<SequenceSample> pairs = {Window(3), Window(4, 2)};
        pairs[0].rejected_word_ids = Window(6, 3).word_ids;
        pairs[1].rejected_word_ids = Window(2, 4).word_ids;
        pairs[1].target_mask = {0, 1, 1};
        pairs[1].rejected_target_mask = {0};
        SequenceBatcher short_batches(pairs, CausalConfig(2, true));
        SequenceBatcher full(pairs, CausalConfig(2, false));
        const auto a = Drain(short_batches), b = Drain(full);
        Require(a.size() == 1 && b.size() == 1 && a[0].data.Shape()[1] == 6, "pairs: one batch of 6 steps");
        if (a.size() == 1 && b.size() == 1) {
            built.model->SetTraining(true);
            const auto x = RunPreferenceBatch(*built.model, *reference, a[0], 0.5f, kIgnore, true);
            const auto y = RunPreferenceBatch(*built.model, *reference, b[0], 0.5f, kIgnore, true);
            const float lx = x.loss.ReadData<float>()[0], ly = y.loss.ReadData<float>()[0];
            Require(std::fabs(lx - ly) <= 1e-5f, "pairs: the same DPO loss (" + std::to_string(lx) + ", " +
                                                     std::to_string(ly) + ")");
            const auto mx = HostF(x.margins), my = HostF(y.margins);
            bool same = mx.size() == my.size();
            for (size_t i = 0; same && i < mx.size(); ++i) same = std::fabs(mx[i] - my[i]) <= 1e-5f;
            Require(same, "pairs: the same margins");
            Require(MaxDifference(x.gradients, y.gradients) <= 1e-5f, "pairs: the same gradients");
        }
    }
}

}  // namespace

int main() {
    try {
        BatcherChecks();
        GateChecks();
        LossChecks();
    } catch (const std::exception& e) {
        std::cerr << "FAIL: exception: " << e.what() << "\n";
        ++failures;
    }
    if (failures > 0) {
        std::cerr << failures << " of " << checks << " checks failed\n";
        return 1;
    }
    std::cout << "test_sequence_batch_padding: all " << checks << " checks passed\n";
    return 0;
}
