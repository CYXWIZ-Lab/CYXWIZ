// One ignore_index for token tagging (Engine 2.0 core, TOFIX242 2.4f), as
// causal LM targets already had: the loss's ignore_index (Cross Entropy, NLL)
// is the id the sequence batcher fills the padded tags with, and the metrics
// leave it out. An NER Sequence Builder (or Data Loader) value of -1 beside a
// loss's -100 used to fill the padding with -1, which the loss refused at the
// first batch as a class outside its outputs; it now trains with the padding
// ignored, exactly as a -100 / -100 run does. A loss without an ignore_index
// keeps the builder's value. The run's label policy records the mode and the
// value; Run Test refuses a graph whose ignore_index changed since training.
//
// Oracle: the -100 / -100 run is the one test_oracle_train holds to PyTorch
// (the bilstm_tagger trajectory, nn.CrossEntropyLoss(ignore_index=-100) over
// padded token targets); here the -1 / -100 run equals it bitwise, and the
// tokens its metrics count are the real tokens only (PyTorch's mean over the
// targets that are not ignore_index).

#include "oracle/training_oracle_test.h"
#include "oracle/train_oracle_support.h"
#include "../src/core/arrow_dataset.h"
#include "../src/core/debug_run_paths.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/label_policy.h"
#include "../src/core/sequence_arrow_batcher.h"
#include "../src/core/training_executor.h"
#include "../src/core/training_recipe.h"

#include <arrow/api.h>

#include <cstdio>
#include <filesystem>
#include <iostream>
#include <memory>
#include <sstream>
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

std::string Shown(double value) {
    char text[48];
    std::snprintf(text, sizeof(text), "%.9g", value);
    return text;
}

// Sentences of 2 to 6 tokens, padded to 6: every batch holds padded tags.
std::shared_ptr<arrow::Table> NerTable() {
    const std::vector<std::pair<std::string, std::string>> rows = {
        {"John lives in Berlin", "B-PER O O B-LOC"},
        {"Mary works", "B-PER O"},
        {"Anna moved to Paris last year", "B-PER O O B-LOC O O"},
        {"Rome is old", "B-LOC O O"},
        {"Paul and Mary met in Rome", "B-PER O B-PER O O B-LOC"},
        {"Berlin sleeps", "B-LOC O"},
        {"Anna went to Berlin", "B-PER O O B-LOC"},
        {"Paul lives in Paris now", "B-PER O O B-LOC O"},
    };
    arrow::StringBuilder tokens;
    arrow::StringBuilder tags;
    for (const auto& [text, labels] : rows) {
        (void)tokens.Append(text);
        (void)tags.Append(labels);
    }
    std::shared_ptr<arrow::Array> token_array;
    std::shared_ptr<arrow::Array> tag_array;
    (void)tokens.Finish(&token_array);
    (void)tags.Finish(&tag_array);
    const auto schema = arrow::schema({arrow::field("tokens", arrow::utf8()), arrow::field("ner_tags", arrow::utf8())});
    return arrow::Table::Make(schema, {token_array, tag_array}, static_cast<int64_t>(rows.size()));
}

size_t RealTokens() {
    return 4 + 2 + 6 + 3 + 6 + 2 + 4 + 5;
}

// Token ids -> Embedding -> LSTM over every step -> a Dense head per token
// (NLL: then Softmax and Tensor Log, the log-probabilities it takes;
// TOFIX242 2.7a), the loss `loss` with ignore_index -100, Adam. The sequence contract is set
// as a token-tagging Data Input and NER Sequence Builder set it, the
// builder's ignore_index `builder_ignore`.
cyxwiz::TrainingConfiguration TaggerConfig(NodeType loss, int builder_ignore, const fs::path& work,
                                           const std::string& name, bool loss_has_ignore = true) {
    cyxwiz::test::GraphBuilder g;
    const int data = g.Data({6}, "ner_ignore_index");
    int last = g.Chain(data, {g.Add(NodeType::Embedding, "Tokens", {{"num_embeddings", "32"}, {"embedding_dim", "4"}}),
                              g.Add(NodeType::LSTM, "Recurrent",
                                    {{"input_size", "4"}, {"hidden_size", "3"}, {"return_sequences", "true"}}),
                              g.Add(NodeType::TimeDistributed, "Tags", {{"units", "3"}})});
    if (loss == NodeType::NLLLoss)
        last = g.Chain(last, {g.Add(NodeType::Softmax, "Tag probabilities"), g.Add(NodeType::TensorLog, "Log")});
    std::map<std::string, std::string> loss_params;
    if (loss_has_ignore) loss_params["ignore_index"] = "-100";
    const int loss_node = g.Add(loss, "Loss", loss_params);
    const int adam = g.Add(NodeType::Adam, "Adam", {{"learning_rate", "0.01"}});
    g.Finish(data, last, loss_node, adam);
    const auto graph = g.Take();
    cyxwiz::GraphCompiler compiler;
    cyxwiz::TrainingConfiguration config = compiler.Compile(graph.nodes, graph.links, true);
    for (const auto& issue : config.issues)
        if (issue.level == cyxwiz::IssueLevel::Error) std::cout << "    compile: " << issue.message << "\n";
    Check(config.is_valid, name + ": the tagger graph compiles");
    if (!loss_has_ignore) config.loss_params.erase("ignore_index");
    config.dataset_name = "ner_ignore_index";
    config.batch_size = 4;
    config.train_ratio = 1.0f;
    config.val_ratio = 0.0f;
    config.test_ratio = 0.0f;
    config.shuffle = false;
    config.num_workers = 0;
    config.model_seed = 7;
    config.dataloader_seed = 7;
    config.save_best_checkpoint = false;
    config.early_stopping_patience = 0;
    config.log_interval = 1;
    config.checkpoint_dir = (work / name).string();
    config.sequence_batch.enabled = true;
    config.sequence_batch.token_column = "tokens";
    config.sequence_batch.tag_column = "ner_tags";
    config.sequence_batch.max_sequence_length = 6;
    config.sequence_batch.ignore_index = builder_ignore;
    return config;
}

struct TaggerRun {
    std::string error;
    std::vector<float> losses;  // per step
    cyxwiz::TrainingMetrics metrics;
    std::vector<int64_t> first_tags;  // the first batch's tag ids
    std::shared_ptr<const cyxwiz::LabelPolicy> policy;
    cyxwiz::TrainingConfiguration trained;
};

TaggerRun Train(cyxwiz::TrainingConfiguration config, const std::shared_ptr<cyxwiz::ArrowDataset>& dataset) {
    TaggerRun out;
    {
        auto peek = cyxwiz::BuildSequenceBatcherFromArrowDataset(dataset, config, config.batch_size);
        if (!peek.success()) {
            out.error = "the sequence batcher builds: " + peek.error_message;
            return out;
        }
        peek.batcher->SetPhase(cyxwiz::BatcherPhase::Train);
        const auto batch = peek.batcher->GetNextBatch();
        const int64_t* ids = batch.labels.ReadData<int64_t>();
        out.first_tags.assign(ids, ids + batch.labels.NumElements());
    }
    auto build = cyxwiz::BuildSequenceBatcherFromArrowDataset(dataset, config, config.batch_size);
    if (!build.success()) {
        out.error = "the sequence batcher builds: " + build.error_message;
        return out;
    }
    cyxwiz::ApplySequenceBatcherBuildResultToTrainingConfig(build, config);
    cyxwiz::TrainingExecutor executor(config, cyxwiz::RunBatchers::Sequence(std::move(build.batcher), build.id_to_label));
    try {
        executor.Train(2, config.batch_size, [&](int, int, int, float loss, float) { out.losses.push_back(loss); });
    } catch (const std::exception& e) {
        out.error = e.what();  // the run's failure, also in its metrics
    }
    out.metrics = executor.GetMetrics();
    if (out.metrics.terminal_status != "completed")
        out.error = out.metrics.terminal_status + ": " + out.metrics.terminal_reason;
    out.policy = executor.GetLabelPolicy();
    out.trained = executor.GetConfig();
    return out;
}

std::string Losses(const std::vector<float>& losses) {
    std::string text = "[";
    for (size_t i = 0; i < losses.size(); ++i) text += (i ? ", " : "") + Shown(losses[i]);
    return text + "]";
}

// The NER Sequence Builder's -1 beside the loss's -100: one value, the loss's.
void TestBuilderValueGivesWayToTheLoss(const fs::path& work, const std::shared_ptr<cyxwiz::ArrowDataset>& dataset) {
    for (const NodeType loss : {NodeType::CrossEntropyLoss, NodeType::NLLLoss}) {
        const std::string name = loss == NodeType::CrossEntropyLoss ? "Cross Entropy" : "NLL";
        const TaggerRun reference = Train(TaggerConfig(loss, -100, work, "reference"), dataset);
        Check(reference.error.empty(), name + ": the -100 / -100 run trains (" + reference.error + ")");
        const TaggerRun builder = Train(TaggerConfig(loss, -1, work, "builder"), dataset);
        Check(builder.error.empty(), name + ": the builder's -1 with the loss's -100 trains (" + builder.error + ")");
        bool padded = false;
        bool minus_one = false;
        for (const int64_t id : builder.first_tags) {
            padded = padded || id == -100;
            minus_one = minus_one || id == -1;
        }
        Check(padded && !minus_one, name + ": the padded tags hold the loss's -100, never the builder's -1");
        Check(!builder.losses.empty() && builder.losses == reference.losses,
              name + ": the same step losses as -100 / -100 (" + Losses(builder.losses) + " against " +
                  Losses(reference.losses) + ")");
        Check(builder.metrics.train_token_count == RealTokens() &&
                  reference.metrics.train_token_count == RealTokens(),
              name + ": the metrics count the real tokens only, " + std::to_string(RealTokens()) + " (got " +
                  std::to_string(builder.metrics.train_token_count) + " and " +
                  std::to_string(reference.metrics.train_token_count) + ")");
        Check(builder.metrics.train_token_accuracy == reference.metrics.train_token_accuracy,
              name + ": the same token accuracy as -100 / -100 (" + Shown(builder.metrics.train_token_accuracy) +
                  " against " + Shown(reference.metrics.train_token_accuracy) + ")");
        Check(builder.policy && builder.policy->mode == cyxwiz::LabelMode::SequenceTags &&
                  builder.policy->ignore_index == -100 && builder.policy->num_classes == 3,
              name + ": the run's label policy: token tags, 3 tags, ignore_index -100");
        Check(builder.trained.sequence_batch.ignore_index == -100,
              name + ": the trained configuration records -100 (the saved model's value)");
    }
    // A loss without an ignore_index keeps the builder's value for the fill,
    // the loss and the metrics.
    const TaggerRun own = Train(TaggerConfig(NodeType::CrossEntropyLoss, -1, work, "own", false), dataset);
    Check(own.error.empty(), "a loss without ignore_index trains with the builder's -1 (" + own.error + ")");
    bool minus_one = false;
    for (const int64_t id : own.first_tags) minus_one = minus_one || id == -1;
    Check(minus_one, "without the loss's value the padded tags hold the builder's -1");
    Check(own.policy && own.policy->ignore_index == -1 && own.metrics.train_token_count == RealTokens(),
          "without the loss's value the policy holds -1 and the metrics count the real tokens (got " +
              std::to_string(own.metrics.train_token_count) + ")");
}

// The compile: an NER Sequence Builder at -1 and a Cross Entropy or NLL loss
// at -100 give one contract value, the loss's.
void TestCompileTiesTheBuilderToTheLoss() {
    for (const NodeType loss : {NodeType::CrossEntropyLoss, NodeType::NLLLoss}) {
        cyxwiz::test::GraphBuilder g;
        const int data = g.Data({6}, "ner_ignore_index");
        const int builder = g.Add(NodeType::NERSequenceBuilder, "NER Sequence Builder",
                                  {{"token_column", "tokens"}, {"tag_column", "ner_tags"},
                                   {"max_sequence_length", "6"}, {"ignore_index", "-1"}});
        const int dense = g.Add(NodeType::Dense, "Dense", {{"units", "3"}});
        g.Connect(data, builder);
        g.Connect(builder, dense);
        const int loss_node = g.Add(loss, "Loss", {{"ignore_index", "-100"}});
        const int adam = g.Add(NodeType::Adam, "Adam");
        g.Finish(data, dense, loss_node, adam);
        const auto graph = g.Take();
        cyxwiz::GraphCompiler compiler;
        const auto config = compiler.Compile(graph.nodes, graph.links, true);
        const std::string name = loss == NodeType::CrossEntropyLoss ? "Cross Entropy" : "NLL";
        Check(config.sequence_batch.enabled, name + ": the NER Sequence Builder makes a sequence contract");
        Check(config.sequence_batch.ignore_index == -100 && config.sequence_batch.target_ignore_index == -100,
              name + ": the compiled padding value is the loss's -100 (got " +
                  std::to_string(config.sequence_batch.ignore_index) + " / " +
                  std::to_string(config.sequence_batch.target_ignore_index) + ")");
    }
}

// Run Test of a token-window model: the windows are padded with the graph's
// current value, so a changed ignore_index is a changed graph.
void TestRunTestRefusesAChangedIgnoreIndex(const fs::path& work) {
    auto trained = TaggerConfig(NodeType::CrossEntropyLoss, -100, work, "changed");
    auto now = trained;
    Check(cyxwiz::TrainedGraphChange(trained, now).empty(), "the same sequence graph is no change");
    now.loss_params["ignore_index"] = "0";
    const std::string change = cyxwiz::TrainedGraphChange(trained, now);
    Check(change.find("ignore_index is now 0") != std::string::npos,
          "a sequence graph whose ignore_index changed since training is a change (got '" + change + "')");
}

}  // namespace

int main() {
    const fs::path work = fs::temp_directory_path() / "cyxwiz_sequence_ignore_index";
    std::error_code ignored;
    fs::remove_all(work, ignored);
    fs::create_directories(work);
    const cyxwiz::ScopedDebugRunRootOverrideForTesting debug_root(work / "debug_runs");
    if (!cyxwiz::test::BeginTrainingOracleTest("test_sequence_ignore_index")) return 1;

    const auto dataset = std::make_shared<cyxwiz::ArrowDataset>(NerTable(), "ner_ignore_index");
    TestCompileTiesTheBuilderToTheLoss();
    TestBuilderValueGivesWayToTheLoss(work, dataset);
    TestRunTestRefusesAChangedIgnoreIndex(work);

    if (const std::string problem = cyxwiz::test::TrainingDeviceProblem(); !problem.empty())
        Check(false, "training device: " + problem);
    fs::remove_all(work, ignored);
    if (g_failures > 0) {
        std::cout << g_failures << " failure(s)\n";
        return 1;
    }
    std::cout << "one ignore_index for token tagging passed\n";
    return 0;
}
