// One batch type for every kind of data (Engine 2.0 core, TOFIX242 2.5a; owner
// decision Q4): the token batchers (SequenceBatcher in memory,
// ParquetSequenceBatcher on disk) are IBatchers and make the same Batch as
// the row batchers: `data` the token ids [batch, seq], or word and POS ids
// side by side [batch, seq, 2] for a graph whose first layer fuses their
// embeddings (the batcher packs them; the host pack and the attention-mask
// rewrite before every forward are gone), `labels` the tags or the next
// tokens [batch, seq]. What a step does with a batch is the run's step kind,
// from its label policy.
//
// No maths changed: the trajectories below (word + POS fusion BiLSTM tagger,
// BiLSTM tagger, causal LM; per step the running loss, at the end every
// parameter and the metrics, printed exactly with %a) are the ones the
// separate batch types gave, compared line by line before and after the
// merge (bitwise on CPU). The BiLSTM tagger against PyTorch stays
// test_oracle_train's (bilstm_tagger), the token windows' epoch replay
// test_oracle_data's.

#include "oracle/training_oracle_test.h"
#include "oracle/train_oracle_support.h"
#include "../src/core/arrow_dataset.h"
#include "../src/core/debug_run_paths.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/sequence_arrow_batcher.h"
#include "../src/core/training_executor.h"

#include <arrow/api.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using gui::NodeType;

namespace {

int g_failures = 0;

void Check(bool condition, const std::string& what) {
    if (!condition) {
        ++g_failures;
        std::cout << "FAIL: " << what << std::endl;
    }
}

std::string Exact(double value) {
    char text[48];
    std::snprintf(text, sizeof(text), "%a", value);
    return text;
}

std::string ShapeText(const std::vector<size_t>& shape) {
    std::string text = "[";
    for (size_t i = 0; i < shape.size(); ++i) text += (i ? ", " : "") + std::to_string(shape[i]);
    return text + "]";
}

// Sentences of 2 to 6 tokens with their POS tags and entity tags.
std::shared_ptr<arrow::Table> NerTable() {
    struct Row {
        const char* tokens;
        const char* pos;
        const char* tags;
    };
    const std::vector<Row> rows = {
        {"John lives in Berlin", "NNP VBZ IN NNP", "B-PER O O B-LOC"},
        {"Mary works", "NNP VBZ", "B-PER O"},
        {"Anna moved to Paris last year", "NNP VBD TO NNP JJ NN", "B-PER O O B-LOC O O"},
        {"Rome is old", "NNP VBZ JJ", "B-LOC O O"},
        {"Paul and Mary met in Rome", "NNP CC NNP VBD IN NNP", "B-PER O B-PER O O B-LOC"},
        {"Berlin sleeps", "NNP VBZ", "B-LOC O"},
        {"Anna went to Berlin", "NNP VBD TO NNP", "B-PER O O B-LOC"},
        {"Paul lives in Paris now", "NNP VBZ IN NNP RB", "B-PER O O B-LOC O"},
    };
    arrow::StringBuilder tokens;
    arrow::StringBuilder pos;
    arrow::StringBuilder tags;
    for (const auto& row : rows) {
        (void)tokens.Append(row.tokens);
        (void)pos.Append(row.pos);
        (void)tags.Append(row.tags);
    }
    std::shared_ptr<arrow::Array> token_array;
    std::shared_ptr<arrow::Array> pos_array;
    std::shared_ptr<arrow::Array> tag_array;
    (void)tokens.Finish(&token_array);
    (void)pos.Finish(&pos_array);
    (void)tags.Finish(&tag_array);
    const auto schema = arrow::schema({arrow::field("tokens", arrow::utf8()), arrow::field("pos_tags", arrow::utf8()),
                                       arrow::field("ner_tags", arrow::utf8())});
    return arrow::Table::Make(schema, {token_array, pos_array, tag_array}, static_cast<int64_t>(rows.size()));
}

enum class Kind { Tagger, FusedTagger, CausalLM };

// Token ids -> Embedding (or word + POS fusion) -> bidirectional LSTM over
// every step -> a Dense head per token; Cross Entropy (ignore_index -100);
// Adam. Tagging splits the 8 sentences 4 / 2 / 2 (validation and the held-out
// test run too); the causal LM reads the same sentences' tokens.
cyxwiz::TrainingConfiguration Config(Kind kind, const fs::path& work, const std::string& name) {
    cyxwiz::test::GraphBuilder g;
    const int data = g.Data({6}, "one_batch_type");
    const int last = g.Chain(data, {g.Add(NodeType::Embedding, "Tokens", {{"num_embeddings", "32"}, {"embedding_dim", "4"}}),
                                    g.Add(NodeType::LSTM, "Recurrent",
                                          {{"input_size", "4"}, {"hidden_size", "3"}, {"bidirectional", "true"},
                                           {"return_sequences", "true"}}),
                                    g.Add(NodeType::TimeDistributed, "Head", {{"units", "3"}})});
    const int loss = g.Add(NodeType::CrossEntropyLoss, "Loss", {{"ignore_index", "-100"}});
    const int adam = g.Add(NodeType::Adam, "Adam", {{"learning_rate", "0.01"}});
    g.Finish(data, last, loss, adam);
    const auto graph = g.Take();
    cyxwiz::GraphCompiler compiler;
    cyxwiz::TrainingConfiguration config = compiler.Compile(graph.nodes, graph.links, true);
    for (const auto& issue : config.issues)
        if (issue.level == cyxwiz::IssueLevel::Error) std::cout << "    compile: " << issue.message << "\n";
    Check(config.is_valid, name + ": the graph compiles");
    if (kind == Kind::FusedTagger) {
        // The Word + POS Embeddings joined by a Concatenate compile to this
        // one first layer (MakeSequenceFeatureFusionLayer): 3 + 1 = the LSTM's 4.
        cyxwiz::CompiledLayer fusion;
        fusion.type = NodeType::Concatenate;
        fusion.name = "Word + POS";
        fusion.parameters = {{"sequence_feature_fusion", "true"}, {"word_num_embeddings", "32"},
                             {"word_embedding_dim", "3"}, {"pos_num_embeddings", "16"}, {"pos_embedding_dim", "1"}};
        fusion.input_shape = config.layers.front().input_shape;
        fusion.output_shape = config.layers.front().output_shape;
        config.layers.front() = fusion;
    }
    config.dataset_name = "one_batch_type";
    config.batch_size = 2;
    config.train_ratio = kind == Kind::CausalLM ? 1.0f : 0.5f;
    config.val_ratio = kind == Kind::CausalLM ? 0.0f : 0.25f;
    config.test_ratio = kind == Kind::CausalLM ? 0.0f : 0.25f;
    config.dataset_roles.policy.shuffle = false;
    config.shuffle = true;
    config.num_workers = 0;
    config.model_seed = 7;
    config.dataloader_seed = 7;
    config.split_seed = 7;
    config.save_best_checkpoint = false;
    config.early_stopping_patience = 0;
    config.log_interval = 1;
    config.checkpoint_dir = (work / name).string();
    config.sequence_batch.enabled = true;
    config.sequence_batch.token_column = "tokens";
    config.sequence_batch.max_sequence_length = 6;
    if (kind == Kind::CausalLM) {
        config.sequence_batch.create_causal_lm_targets = true;
    } else {
        config.sequence_batch.tag_column = "ner_tags";
    }
    if (kind == Kind::FusedTagger) config.sequence_batch.pos_column = "pos_tags";
    return config;
}

// ------------------------------------------------------------ the contract --

// A token batcher is an IBatcher; a word + POS fusion graph's batch holds both
// ids side by side, the word ids as the word-only batch holds them; the
// labels are the tags, padded with the run's ignore_index.
void TestFusionBatch(const fs::path& work, const std::shared_ptr<cyxwiz::ArrowDataset>& dataset) {
    auto fused = cyxwiz::BuildSequenceBatcherFromArrowDataset(dataset, Config(Kind::FusedTagger, work, "fused"), 4);
    auto words = cyxwiz::BuildSequenceBatcherFromArrowDataset(dataset, Config(Kind::Tagger, work, "words"), 4);
    Check(fused.success() && words.success(), "the token batchers build: " + fused.error_message + words.error_message);
    if (!fused.success() || !words.success()) return;
    cyxwiz::IBatcher& fused_batcher = *fused.batcher;
    cyxwiz::IBatcher& word_batcher = *words.batcher;
    const cyxwiz::Batch batch = fused_batcher.GetNextBatch();
    const cyxwiz::Batch word_batch = word_batcher.GetNextBatch();
    Check(batch.data.Shape() == std::vector<size_t>({4, 6, 2}) && batch.data.GetDataType() == cyxwiz::DataType::Int64,
          "a fusion batch's data is word and POS ids [4, 6, 2] Int64 (got " + ShapeText(batch.data.Shape()) + ")");
    Check(word_batch.data.Shape() == std::vector<size_t>({4, 6}) &&
              word_batch.data.GetDataType() == cyxwiz::DataType::Int64,
          "a word-only batch's data is the word ids [4, 6] Int64 (got " + ShapeText(word_batch.data.Shape()) + ")");
    Check(batch.labels.Shape() == std::vector<size_t>({4, 6}) && batch.labels.GetDataType() == cyxwiz::DataType::Int64,
          "a tagging batch's labels are the tags [4, 6] Int64 (got " + ShapeText(batch.labels.Shape()) + ")");
    if (batch.data.Shape() != std::vector<size_t>({4, 6, 2}) || word_batch.data.Shape() != std::vector<size_t>({4, 6}))
        return;
    const int64_t* ids = batch.data.ReadData<int64_t>();
    const int64_t* word_ids = word_batch.data.ReadData<int64_t>();
    const int64_t* tags = batch.labels.ReadData<int64_t>();
    bool same_words = true;
    bool pos_at_real_tokens = true;
    for (size_t i = 0; i < 24; ++i) {
        same_words = same_words && ids[i * 2] == word_ids[i];
        const bool real = tags[i] != -100;
        pos_at_real_tokens = pos_at_real_tokens && (real ? ids[i * 2 + 1] != fused.pos_pad_id
                                                         : ids[i * 2 + 1] == fused.pos_pad_id);
    }
    Check(same_words, "the fusion batch's word ids are the word-only batch's");
    Check(pos_at_real_tokens, "the fusion batch's POS ids are at the real tokens, the POS pad id after them");
}

// A causal LM's batch: the window's ids and the next token per position.
void TestNextTokenBatch(const fs::path& work, const std::shared_ptr<cyxwiz::ArrowDataset>& dataset) {
    auto built = cyxwiz::BuildSequenceBatcherFromArrowDataset(dataset, Config(Kind::CausalLM, work, "lm"), 2);
    Check(built.success(), "the causal LM batcher builds: " + built.error_message);
    if (!built.success()) return;
    built.batcher->BeginEpoch(1);
    const cyxwiz::Batch batch = built.batcher->GetNextBatch();
    Check(batch.data.Shape() == std::vector<size_t>({2, 6}) && batch.labels.Shape() == std::vector<size_t>({2, 6}),
          "a causal LM batch: ids and next tokens [2, 6] (got " + ShapeText(batch.data.Shape()) + " and " +
              ShapeText(batch.labels.Shape()) + ")");
    if (batch.data.NumElements() != 12 || batch.labels.NumElements() != 12) return;
    const int64_t* ids = batch.data.ReadData<int64_t>();
    const int64_t* next = batch.labels.ReadData<int64_t>();
    bool shifted = true;
    for (size_t row = 0; row < 2; ++row)
        for (size_t t = 0; t + 1 < 6; ++t)
            if (next[row * 6 + t] != -100) shifted = shifted && next[row * 6 + t] == ids[row * 6 + t + 1];
    Check(shifted, "each position's target is the next token");
}

// A fusion graph without a POS column: its first batch refuses, naming the POS
// ids (the forward refused it before).
void TestFusionWithoutPos(const fs::path& work, const std::shared_ptr<cyxwiz::ArrowDataset>& dataset) {
    auto config = Config(Kind::FusedTagger, work, "no_pos");
    config.sequence_batch.pos_column.clear();
    auto built = cyxwiz::BuildSequenceBatcherFromArrowDataset(dataset, config, 4);
    Check(built.success(), "the fusion batcher without POS builds: " + built.error_message);
    if (!built.success()) return;
    std::string error;
    try {
        (void)built.batcher->GetNextBatch();
    } catch (const std::exception& e) {
        error = e.what();
    }
    Check(error.find("requires POS ids") != std::string::npos,
          "a fusion batch without POS ids is refused (got '" + error + "')");
}

// Every batcher continues inside an epoch (TOFIX242 2.6e): IBatcher's
// SkipBatches reads and discards the batches it passes over, so every draw
// they make is consumed, and stops at the epoch's end; the token batchers
// skip too.
class Rows final : public cyxwiz::IBatcher {
public:
    cyxwiz::Batch GetNextBatch() override {
        if (IsEpochComplete()) return {};
        cyxwiz::Batch batch;
        batch.size = 1;
        batch.row_ids = {static_cast<int64_t>(served_++)};
        batch.last = IsEpochComplete();
        return batch;
    }
    void Reset() override { served_ = 0; }
    bool IsEpochComplete() const override { return served_ >= 5; }
    size_t GetNumBatches() const override { return 5; }
    size_t GetNumSamples() const override { return 5; }
    void SetRoleTransform(const cyxwiz::RoleTransform&) override {}
    void SetFlatten(bool) override {}
    size_t Served() const { return served_; }

private:
    size_t served_ = 0;
};

void TestSkipBatches(const fs::path& work, const std::shared_ptr<cyxwiz::ArrowDataset>& dataset) {
    Rows rows;
    std::string error;
    cyxwiz::Batch third;
    try {
        rows.SkipBatches(2);
        third = rows.GetNextBatch();
        rows.SkipBatches(10);
    } catch (const std::exception& e) {
        error = e.what();
    }
    Check(error.empty() && third.row_ids == std::vector<int64_t>{2} && rows.Served() == 5 && rows.IsEpochComplete(),
          "a row batcher skips by reading the batches it passes over, up to the epoch's end (got '" + error + "')");
    auto built = cyxwiz::BuildSequenceBatcherFromArrowDataset(dataset, Config(Kind::Tagger, work, "skip"), 1);
    if (!built.success()) return;
    // The same epoch twice (its seed alone orders it)
    built.batcher->BeginEpoch(5);
    built.batcher->SkipBatches(2);
    const cyxwiz::Batch token_third = built.batcher->GetNextBatch();
    built.batcher->BeginEpoch(5);
    (void)built.batcher->GetNextBatch();
    (void)built.batcher->GetNextBatch();
    const cyxwiz::Batch read = built.batcher->GetNextBatch();
    Check(token_third.row_ids == read.row_ids && !token_third.row_ids.empty(),
          "a token batcher's skip passes over the batches it skips");
}

// ---------------------------------------------------------- trajectories --

// Two epochs; prints the trajectory exactly. Returns false when the run failed.
bool Trajectory(Kind kind, const std::string& name, const fs::path& work,
                const std::shared_ptr<cyxwiz::ArrowDataset>& dataset) {
    cyxwiz::TrainingConfiguration config = Config(kind, work, name);
    auto build = cyxwiz::BuildSequenceBatcherFromArrowDataset(dataset, config, config.batch_size);
    if (!build.success()) {
        Check(false, name + ": the batcher builds: " + build.error_message);
        return false;
    }
    cyxwiz::ApplySequenceBatcherBuildResultToTrainingConfig(build, config);
    cyxwiz::TrainingExecutor executor(config, cyxwiz::RunBatchers::Sequence(std::move(build.batcher), build.id_to_label));
    std::string losses;
    bool finite = true;
    try {
        executor.Train(2, config.batch_size, [&](int, int, int, float loss, float) {
            losses += " " + Exact(loss);
            finite = finite && std::isfinite(loss);
        });
    } catch (const std::exception& e) {
        Check(false, name + ": trains (" + e.what() + ")");
        return false;
    }
    const auto metrics = executor.GetMetrics();
    Check(metrics.terminal_status == "completed", name + ": completes (" + metrics.terminal_status + ": " +
                                                      metrics.terminal_reason + ")");
    // Every parameter: its sum and its sum of squares, in key order
    double sum = 0.0;
    double squares = 0.0;
    size_t values = 0;
    if (cyxwiz::IExecutableModel* model = executor.GetExecutableModel()) {
        for (const auto& [key, tensor] : model->GetParameters()) {
            const float* v = tensor.ReadData<float>();
            for (size_t i = 0; i < tensor.NumElements(); ++i) {
                sum += v[i];
                squares += static_cast<double>(v[i]) * v[i];
            }
            values += tensor.NumElements();
        }
    }
    Check(finite && values > 0, name + ": finite losses and trained parameters");
    std::cout << "trajectory " << name << ": losses" << losses << "\n";
    std::cout << "trajectory " << name << ": parameters " << values << " sum " << Exact(sum) << " squares "
              << Exact(squares) << "\n";
    std::cout << "trajectory " << name << ": train loss " << Exact(metrics.train_loss) << " token accuracy "
              << Exact(metrics.train_token_accuracy) << " tokens " << metrics.train_token_count << "; validation "
              << Exact(metrics.val_loss) << " " << Exact(metrics.val_token_accuracy) << " " << metrics.val_token_count
              << "; test " << Exact(metrics.test_loss) << " " << Exact(metrics.test_token_accuracy) << " "
              << metrics.test_token_count << "\n";
    return true;
}

}  // namespace

int main() {
    const fs::path work = fs::temp_directory_path() / "cyxwiz_one_batch_type";
    std::error_code ignored;
    fs::remove_all(work, ignored);
    fs::create_directories(work);
    const cyxwiz::ScopedDebugRunRootOverrideForTesting debug_root(work / "debug_runs");
    if (!cyxwiz::test::BeginTrainingOracleTest("test_one_batch_type")) return 1;

    const auto dataset = std::make_shared<cyxwiz::ArrowDataset>(NerTable(), "one_batch_type");
    TestFusionBatch(work, dataset);
    TestNextTokenBatch(work, dataset);
    TestFusionWithoutPos(work, dataset);
    TestSkipBatches(work, dataset);
    Trajectory(Kind::FusedTagger, "word + POS fusion BiLSTM tagger", work, dataset);
    Trajectory(Kind::Tagger, "BiLSTM tagger", work, dataset);
    Trajectory(Kind::CausalLM, "causal LM", work, dataset);

    if (const std::string problem = cyxwiz::test::TrainingDeviceProblem(); !problem.empty())
        Check(false, "training device: " + problem);
    fs::remove_all(work, ignored);
    if (g_failures > 0) {
        std::cout << g_failures << " failure(s)\n";
        return 1;
    }
    std::cout << "one batch type passed\n";
    return 0;
}
