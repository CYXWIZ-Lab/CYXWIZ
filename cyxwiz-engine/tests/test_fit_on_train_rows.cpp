// Fit on the Train rows (TOFIX178 S0-g2 / g3): a pipeline run for a training
// graph marks each Data Input row's partition ("__partition__": 0 train,
// 1 validation, 2 test) with the shared split rule, and the steps that learn
// from the data learn from the Train rows only, then transform every row,
// like scikit-learn's fit(X_train).transform(X). Expected values come from
// scikit-learn 1.8 fitted on the Train rows (StandardScaler, TfidfVectorizer
// with norm=None, CountVectorizer) and from the smoothing formula on the
// Train rows (TargetEncoder). Steps that rebuild the table row for row carry
// the partition; exports leave it out. A stratified split that cannot be
// made stops a run whose step learns from the Train rows, with the reason.
// Select Columns keeps the marks; a step that leaves them out is named in a
// warning.

#include "../src/core/arrow_dataset.h"
#include "../src/core/training_input_preparation.h"
#include "../src/core/data_registry.h"
#include "../src/core/debug_preparation.h"
#include "../src/core/debug_run_paths.h"
#include "../src/core/materialization_cache.h"
#include "../src/core/text_token_metadata.h"
#include "../src/core/node_executors/count_vectorizer_operator.h"
#include "../src/core/node_executors/feature_matrix_utils.h"
#include "../src/core/node_executors/linear_algebra_operators.h"
#include "../src/core/node_executors/pca_operator.h"
#include "../src/core/node_executors/preprocessing_operators.h"
#include "../src/core/node_executors/text_tokenizer_operator.h"
#include "../src/core/node_executors/tfidf_vectorizer_operator.h"
#include "../src/core/pipeline_data_steps.h"
#include "../src/core/pipeline_executor.h"
#include "../src/core/sparse_feature_dataset.h"
#include "../src/core/sparse_feature_dataset_batcher.h"
#include "../src/core/sparse_feature_dataset_cache.h"
#include "../src/core/split_partitioning.h"

#include <arrow/api.h>
#include <arrow/util/key_value_metadata.h>
#include <nlohmann/json.hpp>
#include <spdlog/sinks/base_sink.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

using namespace cyxwiz;
namespace fs = std::filesystem;

namespace {
void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}

// Rows 0, 1, 2 and 5 are Train rows; row 3 validation, row 4 test. The
// validation and test rows hold what would change a fit on every row: a
// large a, the word "zebra", a blue row with y = 1.
std::shared_ptr<arrow::Table> Table(bool marked = true) {
    arrow::DoubleBuilder a, y;
    arrow::StringBuilder text, c;
    arrow::Int8Builder partition;
    const double av[] = {1, 2, 4, 10, 7, 3}, yv[] = {1, 0, 1, 1, 0, 1};
    const char* tv[] = {"cat dog", "dog fish", "cat cat bird", "zebra cat", "zebra dog", "fish"};
    const char* cv[] = {"red", "blue", "red", "blue", "green", "blue"};
    const int8_t pv[] = {0, 0, 0, 1, 2, 0};
    for (int i = 0; i < 6; ++i) {
        (void)a.Append(av[i]);
        (void)y.Append(yv[i]);
        (void)text.Append(tv[i]);
        (void)c.Append(cv[i]);
        (void)partition.Append(pv[i]);
    }
    std::shared_ptr<arrow::Array> aa, yy, tt, cc, pp;
    (void)a.Finish(&aa);
    (void)y.Finish(&yy);
    (void)text.Finish(&tt);
    (void)c.Finish(&cc);
    (void)partition.Finish(&pp);
    std::vector<std::shared_ptr<arrow::Field>> fields = {arrow::field("a", arrow::float64()), arrow::field("y", arrow::float64()),
                                                         arrow::field("text", arrow::utf8()), arrow::field("c", arrow::utf8())};
    std::vector<std::shared_ptr<arrow::Array>> columns = {aa, yy, tt, cc};
    if (marked) {
        fields.push_back(arrow::field(kSplitPartitionColumn, arrow::int8()));
        columns.push_back(pp);
    }
    return arrow::Table::Make(arrow::schema(fields), columns);
}

std::shared_ptr<arrow::Table> Run(IPipelineOperator& op, const std::map<std::string, std::string>& params,
                                  const std::shared_ptr<arrow::Table>& input) {
    std::string error;
    Check(op.Configure(params, error), op.GetName() + " configure: " + error);
    auto out = op.Apply(input);
    Check(out.ok(), op.GetName() + " apply: " + out.status().ToString());
    return *out;
}

std::vector<double> Column(const std::shared_ptr<arrow::Table>& t, const std::string& name) {
    std::vector<double> out;
    auto col = t->GetColumnByName(name);
    Check(col != nullptr, "column '" + name + "' present");
    for (const auto& chunk : col->chunks())
        for (int64_t i = 0; i < chunk->length(); ++i)
            out.push_back(std::static_pointer_cast<arrow::DoubleScalar>(*(*chunk->GetScalar(i))->CastTo(arrow::float64()))->value);
    return out;
}

void Expect(const std::vector<double>& got, const std::vector<double>& want, const std::string& what) {
    Check(got.size() == want.size(), what + ": row count");
    for (size_t i = 0; i < want.size(); ++i)
        Check(std::fabs(got[i] - want[i]) <= 2e-5 * std::max(1.0, std::fabs(want[i])),
              what + ": row " + std::to_string(i + 1) + " got " + std::to_string(got[i]) + ", want " + std::to_string(want[i]));
}

// The vectorizer's features are numbered (prefix0, prefix1, ...): there are as
// many as `want` has terms, and each term's scikit-learn column is one of them.
void ExpectFeatures(const std::shared_ptr<arrow::Table>& out, const std::string& prefix,
                    const std::map<std::string, std::vector<double>>& want, const std::string& what) {
    std::vector<std::vector<double>> features;
    for (const auto& field : out->schema()->fields())
        if (field->name().rfind(prefix, 0) == 0) features.push_back(Column(out, field->name()));
    Check(features.size() == want.size(), what + ": " + std::to_string(want.size()) + " features (none from validation / test rows only), got " +
                                              std::to_string(features.size()));
    for (const auto& [term, values] : want) {
        bool found = false;
        for (const auto& feature : features) {
            bool same = feature.size() == values.size();
            for (size_t i = 0; same && i < values.size(); ++i)
                same = std::fabs(feature[i] - values[i]) <= 2e-5 * std::max(1.0, std::fabs(values[i]));
            found = found || same;
        }
        Check(found, what + ": the scikit-learn column of '" + term + "'");
    }
}

void CheckPartitionCarried(const std::shared_ptr<arrow::Table>& out, const std::string& what) {
    const auto column = out->GetColumnByName(kSplitPartitionColumn);
    Check(column && column->type()->id() == arrow::Type::INT8, what + ": the rows' partition is carried");
    Check(TrainRowMask(out) == std::vector<bool>({true, true, true, false, false, true}), what + ": the same partition");
}

void CheckOperators() {
    const auto table = Table();
    Check(TrainRowMask(table) == std::vector<bool>({true, true, true, false, false, true}), "Train row mask");
    Check(TrainRowMask(Table(false)).empty(), "an unmarked table has no mask");
    Check((*TrainRowsOf(table))->num_rows() == 4, "TrainRowsOf keeps the four Train rows");
    Check((*TrainRowsOf(Table(false)))->num_rows() == 6, "TrainRowsOf keeps every row of an unmarked table");

    {
        StandardScalerOperator op;
        auto out = Run(op, {{"columns", "a"}}, table);
        Expect(Column(out, "a"), {-1.3416407864998738, -0.4472135954999579, 1.3416407864998738, 6.7082039324993685,
                                  4.024922359499621, 0.4472135954999579},
               "Standard scaler fitted on the Train rows");
    }
    {
        TargetEncoderOperator op;
        auto out = Run(op, {{"columns", "c"}, {"target_col", "y"}, {"smoothing", "1"}}, table);
        // Blue would be (3 * 2/3 + 0.8) / 4 = 0.7 with the validation row's y.
        Expect(Column(out, "c"), {0.9166666666666666, 0.5833333333333334, 0.9166666666666666, 0.5833333333333334, 0.75,
                                  0.5833333333333334},
               "Target encoder: category means from the Train rows; green (no Train row) gets the Train mean");
    }
    {
        // A missing target on a Train row is left out of the fit, not spread
        // as NaN into every value (TOFIX223 0.9). Row 5 (blue, Train) has no
        // target: Train rows 0, 1, 2 give mean 2/3, red (2 * 1 + 2/3) / 3,
        // blue (0 + 2/3) / 2.
        arrow::DoubleBuilder y;
        (void)y.AppendValues({1, 0, 1, 1, 0});
        (void)y.AppendNull();
        std::shared_ptr<arrow::Array> yy;
        (void)y.Finish(&yy);
        auto missing = *table->SetColumn(table->schema()->GetFieldIndex("y"), arrow::field("y", arrow::float64()),
                                         std::make_shared<arrow::ChunkedArray>(yy));
        TargetEncoderOperator op;
        auto out = Run(op, {{"columns", "c"}, {"target_col", "y"}, {"smoothing", "1"}}, missing);
        Expect(Column(out, "c"), {8.0 / 9.0, 1.0 / 3.0, 8.0 / 9.0, 1.0 / 3.0, 2.0 / 3.0, 1.0 / 3.0},
               "Target encoder: a row with a missing target is left out of the fit");
    }
    const std::map<std::string, std::string> text_params = {
        {"text_col", "text"}, {"label_col", ""}, {"norm", "none"}, {"ngram_range", "1,1"}, {"stop_words", "none"},
        {"output_format", "dense"}};
    {
        TFIDFVectorizerOperator op;
        auto params = text_params;
        params["use_idf"] = "true";
        params["smooth_idf"] = "true";
        params["min_df"] = "1";
        auto out = Run(op, params, table);
        ExpectFeatures(out, "tfidf_",
                       {{"bird", {0, 0, 1.916290731874155, 0, 0, 0}},
                        {"cat", {1.5108256237659907, 0, 3.0216512475319814, 1.5108256237659907, 0, 0}},
                        {"dog", {1.5108256237659907, 1.5108256237659907, 0, 0, 1.5108256237659907, 0}},
                        {"fish", {0, 1.5108256237659907, 0, 0, 0, 1.5108256237659907}}},
                       "TF-IDF");
        CheckPartitionCarried(out, "TF-IDF");

        // Sparse output: the dataset carries the partition, its cache file
        // keeps it, and the batcher serves the Train rows the vectorizer
        // learned from (it no longer splits the rows again).
        TFIDFVectorizerOperator sparse_op;
        params["output_format"] = "sparse";
        std::string error;
        Check(sparse_op.Configure(params, error), "sparse TF-IDF configure: " + error);
        auto sparse = sparse_op.ApplySparse(table, "fit_on_train_sparse");
        Check(sparse.ok(), "sparse TF-IDF: " + sparse.status().ToString());
        const std::vector<int8_t> want = {0, 0, 0, 1, 2, 0};
        Check((*sparse)->GetPartition() == want, "sparse TF-IDF carries the rows' partition");
        Check((*sparse)->GetNumFeatures() == 4, "sparse TF-IDF: 4 features (none from validation / test rows only)");
        const fs::path file = fs::temp_directory_path() / "cyxwiz_fit_on_train_rows.csr.arrow";
        Check(SparseFeatureDatasetCache::SaveAtomically(**sparse, file.string()).ok(), "save the sparse dataset");
        auto loaded = SparseFeatureDatasetCache::Load(file.string());
        Check(loaded.ok() && (*loaded)->GetPartition() == want, "the cache file keeps the partition");

        // Truncated SVD reads the sparse features without a dense copy (TOFIX129
        // D9): the same components as on the dense tfidf_* columns.
        TruncatedSVDOperator on_dense, on_sparse;
        const auto from_dense = Run(on_dense, {{"feature_cols", "tfidf_0,tfidf_1,tfidf_2,tfidf_3"}, {"n_components", "2"}}, out);
        const fs::path sparse_state = file.string() + ".cyxstate.json";
        fs::remove(sparse_state);  // a run saves its values at a new path
        Check(on_sparse.Configure({{"n_components", "2"}, {"state_path", sparse_state.string()}}, error),
              "sparse Truncated SVD configure: " + error);
        const auto from_sparse = on_sparse.ApplySparseInput(**sparse);
        Check(from_sparse.ok(), "Truncated SVD on sparse TF-IDF: " + from_sparse.status().ToString());
        Expect(Column(*from_sparse, "svd_0"), Column(from_dense, "svd_0"), "Truncated SVD: sparse = dense, component 1");
        Expect(Column(*from_sparse, "svd_1"), Column(from_dense, "svd_1"), "Truncated SVD: sparse = dense, component 2");
        CheckPartitionCarried(*from_sparse, "Truncated SVD on sparse features");
        TruncatedSVDOperator sparse_reuse;
        Check(sparse_reuse.Configure({{"n_components", "2"}, {"operation_mode", "transform_only"},
                                      {"state_path", sparse_state.string()}}, error), "configure sparse SVD reuse");
        const auto restored = sparse_reuse.ApplySparseInput(**sparse);
        Check(restored.ok(), "load sparse SVD state: " + restored.status().ToString());
        Expect(Column(*restored, "svd_1"), Column(*from_sparse, "svd_1"), "sparse SVD saved map projects the same rows");
        fs::remove(sparse_state);
        std::error_code ec;
        fs::remove(file, ec);
        for (const auto& [phase, rows] : std::vector<std::pair<BatcherPhase, size_t>>{
                 {BatcherPhase::Train, 4}, {BatcherPhase::Val, 1}, {BatcherPhase::Test, 1}}) {
            SparseFeatureDatasetBatcher batcher(*loaded, 2, false, 0.8f, phase == BatcherPhase::Train, phase, 0.1f);
            Check(batcher.GetNumSamples() == rows, "the sparse batcher serves the marked rows of each phase");
        }
    }
    {
        CountVectorizerOperator op;
        auto params = text_params;
        params["binary"] = "false";
        auto out = Run(op, params, table);
        ExpectFeatures(out, "count_",
                       {{"bird", {0, 0, 1, 0, 0, 0}}, {"cat", {1, 0, 2, 1, 0, 0}}, {"dog", {1, 1, 0, 0, 1, 0}},
                        {"fish", {0, 1, 0, 0, 0, 1}}},
                       "Count");
        CheckPartitionCarried(out, "Count");
    }
    {
        TextTokenizerOperator marked, every;
        const std::map<std::string, std::string> params = {{"text_col", "text"}, {"label_col", ""}};
        auto out = Run(marked, params, table);
        const auto unmarked = Run(every, params, Table(false));
        Check(marked.GetLastVocabSize() + 1 == every.GetLastVocabSize(),
              "Tokenizer: the vocabulary leaves out 'zebra' (only in validation / test rows): " +
                  std::to_string(marked.GetLastVocabSize()) + " vs " + std::to_string(every.GetLastVocabSize()));
        CheckPartitionCarried(out, "Tokenizer");
        using Audit = sample_trace::VocabularyAudit;
        const auto fit = sample_trace::ReadVocabularyAudit(*out->schema(), out->num_rows());
        const auto all = sample_trace::ReadVocabularyAudit(*unmarked->schema(), unmarked->num_rows());
        Check(fit.kind == Audit::Train && fit.fitted == 4 && fit.applied == 6, "Tokenizer: marked fit and apply");
        Check(all.kind == Audit::Unmarked && all.fitted == 6 && all.applied == 6, "Tokenizer: no role assumption");
        Check(!sample_trace::ReadVocabularyAudit(*out->schema(), 3).Available(), "Tokenizer: stale row count");
        for (const auto* bad : {"1/7/6", "1/4/6x", "2/1/6", "3/1/-1", "4/1/2", "7/1/2", "4/9223372036854775808/-1"})
            Check(!sample_trace::DecodeVocabularyAudit(bad).Available(), "Tokenizer: invalid counts are unavailable");

        auto metadata = out->schema()->metadata()->Copy();
        metadata->Append(sample_trace::kVocabularyAuditKey, "1/2/6");
        Check(!sample_trace::ReadVocabularyAudit(*out->schema()->WithMetadata(metadata)).Available(),
              "Tokenizer: conflicting evidence is unavailable");
        metadata = out->schema()->metadata()->Copy();
        Check(metadata->Delete(sample_trace::kVocabularyAuditKey).ok(), "Tokenizer: remove audit for legacy fixture");
        const auto legacy = out->schema()->WithMetadata(metadata);
        Check(!sample_trace::ReadVocabularyAudit(*legacy).Available() &&
                  SchemaForTrainingIdentity(*out->schema()) == legacy->ToString(true) &&
                  ComputeSchemaFingerprint(out->schema()) == ComputeSchemaFingerprint(legacy),
              "Tokenizer: original token metadata and schema identity are unchanged");

        Check(marked.BeginStream(table->schema()).ok(), "Tokenizer: begin stream");
        for (int offset : {0, 3}) {
            auto rows = TrainRowsOf(table->Slice(offset, 3));
            Check(rows.ok() && marked.FitBatch(*rows).ok(), "Tokenizer: stream fit");
        }
        Check(marked.EndFit().ok(), "Tokenizer: stream end fit");
        auto batch = marked.ApplyBatch(table->Slice(0, 3));
        Check(batch.ok() && marked.EndStream().ok(), "Tokenizer: stream apply");
        const auto stream = sample_trace::ReadVocabularyAudit(*(*batch)->schema(), (*batch)->num_rows());
        Check(stream.kind == Audit::Stream && stream.fitted == 4 && stream.applied == -1,
              "Tokenizer: streamed fit counts span batches, first batch size is not a total");

        const auto temp = fs::temp_directory_path() /
                          ("cyxwiz_fit_audit_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        Check(fs::create_directory(temp), "Tokenizer: create temporary directory");
        auto saved = params;
        saved["vocab_file"] = (temp / "vocab.json").string();
        saved["vocab_build_if_missing"] = "true";
        const auto built = Run(marked, saved, table);
        const auto loaded = Run(marked, saved, table);
        const auto external = sample_trace::ReadVocabularyAudit(*loaded->schema(), loaded->num_rows());
        Check(sample_trace::ReadVocabularyAudit(*built->schema()).kind == Audit::Train &&
                  external.kind == Audit::External && external.fitted == 0 && external.applied == 6,
              "Tokenizer: a newly built vocabulary differs from an external load");
        Check(marked.BeginStream(table->schema()).ok() && marked.FitBatch(table).ok() && marked.EndFit().ok(),
              "Tokenizer: begin external stream");
        const auto replay = marked.ApplyBatch(table);
        Check(replay.ok() && marked.EndStream().ok(), "Tokenizer: apply external stream");
        const auto reused = sample_trace::ReadVocabularyAudit(*(*replay)->schema());
        Check(reused.kind == Audit::External && reused.fitted == 0 && reused.applied == -1,
              "Tokenizer: external stream resets previous fit count");
        {
            ScopedDebugRunRootOverrideForTesting root(temp);
            debug_prep::History history;
            history.origin = "Training input";
            Check(debug_prep::Save(history, "legacy", 1), "Tokenizer: save pre-audit history");
            const auto old = debug_prep::Load("legacy", 1);
            Check(old && !old->vocabulary.Available() && !old->column_measured, "Tokenizer: read pre-audit history");
            history.vocabulary = fit;
            history.column_measured = true;
            Check(debug_prep::Save(history, "captured", 2, true), "Tokenizer: save run-owned history");
            const auto restored = debug_prep::Load("captured", 2, true);
            Check(restored && restored->column_measured && restored->vocabulary.kind == Audit::Train &&
                      restored->vocabulary.fitted == 4 && restored->vocabulary.applied == 6,
                  "Tokenizer: fit evidence survives restart");
        }
        fs::remove_all(temp);
    }
}

// The executor marks the rows (g2) and the scaler learns from the Train rows.
void CheckExecutor() {
    const fs::path dir = fs::temp_directory_path() / "cyxwiz_test_fit_on_train_rows";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    const fs::path csv_path = dir / "rows.csv";
    {
        std::ofstream csv(csv_path, std::ios::binary);
        csv << "a,y\n";
        for (int i = 1; i <= 20; ++i) csv << i * i << ',' << (i % 2 ? "odd" : "even") << '\n';
    }
    const auto pipeline = [&](bool split) {
        nlohmann::json j;
        j["nodes"] = nlohmann::json::array(
            {{{"id", 1}, {"type", "DataInput"}, {"name", "Rows"},
              {"parameters", {{"source_type", "file"}, {"file_path", csv_path.string()}, {"type", "csv"},
                              {"has_header", "true"}, {"delimiter", ","}, {"label_column", "y"},
                              {"force_disk_backed", "false"}}}},
             {{"id", 2}, {"type", "StandardScaler"}, {"name", "Scale"}, {"parameters", {{"columns", "a"}}}}});
        j["links"] = nlohmann::json::array({{{"start_node", 1}, {"end_node", 2}}});
        if (split)
            j["training_split"] = {{"label_column", "y"}, {"train", 0.8}, {"val", 0.1}, {"test", 0.1},
                                   {"seed", 42}, {"stratified", true}, {"shuffle", true}};
        return j.dump();
    };
    auto& registry = DataRegistry::Instance();
    const auto scaled = [&](PipelineExecutor& executor) {
        const auto it = executor.NodeResults().find(2);
        Check(it != executor.NodeResults().end(), "the scaler's result is named");
        const auto dataset = registry.GetArrowDataset(it->second);
        Check(dataset && dataset->GetArrowTable(), "the scaler's result is in memory");
        return dataset->GetArrowTable();
    };

    PipelineExecutor plain;
    Check(plain.ExecutePipeline(pipeline(false)), "a run without a split: " + plain.GetLastError());
    Check(scaled(plain)->schema()->GetFieldIndex(kSplitPartitionColumn) < 0, "no split: the rows are not marked");

    auto invalid = nlohmann::json::parse(pipeline(true));
    invalid["training_split"]["training_input"] = 1;
    invalid["training_split"]["label_column"] = "absent";
    PipelineExecutor missing;
    Check(!missing.ExecutePipeline(invalid.dump()), "unavailable source label must stop before fitting");
    Check(missing.GetLastError().find("absent") != std::string::npos,
          "missing target diagnostic names the column: " + missing.GetLastError());

    PipelineExecutor split;
    Check(split.ExecutePipeline(pipeline(true)), "a run with the training split: " + split.GetLastError());
    const auto out = scaled(split);
    const auto mask = TrainRowMask(out);
    Check(mask.size() == 20, "the scaler's rows carry their partition");
    // The same rows the training batcher takes (the shared rule, stratified on y).
    const auto source = registry.GetArrowDataset(split.NodeResults().at(1));
    auto expected = AddSplitPartitionColumn(
        source->GetArrowTable(), SplitPartitionOptions{"y", 0.8f, 0.1f, 0.1f, true, 42u, true, "test"});
    Check(expected.ok(), "the shared rule partitions the rows");
    Check(TrainRowMask(*expected) == mask, "the run's partition is the shared split rule's");
    const auto a = Column(out, "a");
    double sum = 0, squares = 0;
    int rows = 0;
    for (size_t i = 0; i < a.size(); ++i)
        if (mask[i]) sum += a[i], squares += a[i] * a[i], ++rows;
    Check(rows == 16, "16 Train rows of 20");
    const double mean = sum / rows, variance = squares / rows - mean * mean;
    Check(std::fabs(mean) < 1e-5 && std::fabs(variance - 1.0) < 1e-4,
          "the scaler learned from the Train rows: their mean " + std::to_string(mean) + ", variance " +
              std::to_string(variance));

    // An export writes the data, not the partition.
    const fs::path exported = dir / "out.csv";
    Check(registry.ExportTableCSV(split.NodeResults().at(2), exported.string()), "export the scaled rows");
    std::ifstream in(exported);
    std::string header;
    std::getline(in, header);
    Check(header.find(kSplitPartitionColumn) == std::string::npos, "the export leaves out the partition: " + header);
    in.close();

    // Execute Pipeline runs Fill Missing on the 16 Train rows. Normalize
    // reads batches from the Data Loader and belongs to training.
    {
        using gui::NodeType;
        const auto node = [](int id, NodeType type, const char* name) {
            gui::MLNode n{};
            n.id = id;
            n.type = type;
            n.name = name;
            n.inputs = {{id * 10 + 1}};
            n.outputs = {{id * 10 + 2}};
            return n;
        };
        auto source_node = node(1, NodeType::DataInput, "Rows");
        source_node.parameters = nlohmann::json::parse(pipeline(true))["nodes"][0]["parameters"]
                                     .get<std::map<std::string, std::string>>();
        auto fill_node = node(2, NodeType::FillMissingValues, "Fill");
        fill_node.parameters = {{"strategy", "mean"}, {"columns", "a"}, {"label_col", "y"}};
        auto partition = node(3, NodeType::DataSplit, "Split");
        partition.parameters = {{"stratified", "true"}, {"label_column", "y"}};
        auto normalize = node(5, NodeType::Normalize, "Normalize (each column)");
        normalize.parameters = {{"statistics", "training"}, {"per", "column"}};
        const std::vector<gui::MLNode> nodes = {source_node, fill_node, partition,
            node(4, NodeType::DataLoader, "Loader"), normalize, node(6, NodeType::Dense, "Model")};
        const std::vector<gui::NodeLink> links = {{1,1,12,2,21}, {2,2,22,3,31}, {3,3,32,4,41},
                                                 {4,4,42,5,51}, {5,5,52,6,61}};
        nlohmann::json j;
        std::string error;
        Check(PipelineJsonFromGraph(nodes, links, j, error), "serialize a training graph: " + error);
        auto broken = j;
        const auto omitted = LeaveTrainingNodesOut(nodes, j);
        Check(omitted.size() == 4 && omitted.contains(5) && j["nodes"].size() == 2 &&
                  j["links"].size() == 1 && j["training_split"] == broken["training_split"],
              "only the two data steps run with the original split");
        const fs::path fill_root = dir / "fill_artifacts";
        PipelineExecutor fill;
        fill.SetArtifactRoot(fill_root.string());
        Check(fill.ExecutePipeline(j.dump()), "a fill with the training split: " + fill.GetLastError());
        int64_t fit_rows = -1;
        for (const auto& entry : fs::recursive_directory_iterator(fill_root, ec)) {
            if (entry.path().string().find(".cyxstate.json") == std::string::npos) continue;
            std::ifstream state_in(entry.path());
            const auto state = nlohmann::json::parse(state_in, nullptr, false);
            if (!state.is_discarded()) fit_rows = state.value("fit_rows", int64_t{-1});
        }
        Check(fit_rows == 16, "the fill's state records its 16 Train rows, not " + std::to_string(fit_rows));

        // An actually unconnected Normalize must still fail visibly.
        broken["links"].erase(3);
        Check(!LeaveTrainingNodesOut(nodes, broken).contains(5), "an orphaned Normalize remains in validation");
        int failed_id = -1;
        std::string status;
        fill.SetNodeExecutionCallback([&](int id, PipelineNodeExecutionEvent event, const std::string& message) {
            if (event == PipelineNodeExecutionEvent::Error) {
                failed_id = id;
                status = message;
            }
        });
        Check(!fill.ExecutePipeline(broken.dump()) && failed_id == 5 &&
                  status.find("Normalize (each column)") != std::string::npos &&
                  status.find("requires an input connection") != std::string::npos,
              "the canvas receives the failing node and reason: " + status);
        const auto facts = fill.GetNodeRunFacts();
        Check(facts.contains(5) && facts.at(5).error == status && !facts.at(5).finished_at.empty() &&
                  facts.at(5).completion_id > facts.at(2).completion_id && !facts.at(5).stale,
              "the validation error is the latest Data Studio result");
        fill.SetNodeExecutionCallback({});

        // Restoring a previously successful graph must replace the failure
        // even if the original step could otherwise be served from cache.
        auto missing_link = j;
        missing_link["links"].clear();
        Check(!fill.ExecutePipeline(missing_link.dump()) && !fill.GetNodeRunFacts().at(2).error.empty() &&
                  !fill.NodeResults().contains(2), "validation replaces the earlier Fill result");
        Check(fill.ExecutePipeline(j.dump()) && fill.GetNodeRunFacts().at(2).error.empty() &&
                  fill.GetNodeRunFacts().at(2).completion_id > facts.at(5).completion_id,
              "the corrected Fill step produces a fresh success");
    }

    // The file changes and the same executor runs again (TOFIX223 0.8): the
    // steps read the new rows, not the partitioned copy of the old ones.
    {
        std::ofstream csv(csv_path, std::ios::binary | std::ios::trunc);
        csv << "a,y\n";
        for (int i = 1; i <= 30; ++i) csv << i * 3 << ',' << (i % 2 ? "odd" : "even") << '\n';
    }
    Check(split.ExecutePipeline(pipeline(true)), "the run after the file changed: " + split.GetLastError());
    const auto reloaded = registry.GetArrowDataset(split.NodeResults().at(1));
    Check(reloaded && reloaded->GetNumRows() == 30, "the Data Input re-read the changed file");
    const auto rescaled = scaled(split);
    Check(rescaled->num_rows() == 30,
          "the scaler reads the changed file's 30 rows, not the 20 of the old split copy (got " +
              std::to_string(rescaled->num_rows()) + ")");
    Check(TrainRowMask(rescaled).size() == 30, "the new rows carry their partition");
    fs::remove_all(dir, ec);
}
// A step that fitted the Train rows predicts every row slice by slice
// (PredictInSlices): a slice holds no more cells than the fit read, and the
// answers come back in row order across slices and chunks.
void CheckPredictInSlices() {
    Check(PredictSliceRows(20000, 5000) == 20000, "a slice of a wide table holds as many rows as the fit");
    Check(PredictSliceRows(8, 5000) == 838, "a small fit of a wide table gets slices of 4,194,304 cells");
    Check(PredictSliceRows(8, 1) == 65536 && PredictSliceRows(1000000, 5) == 65536, "no slice passes 65,536 rows");
    Check(PredictSliceRows(0, 0) == 65536, "no rows and no features still give a slice size");

    // 70,000 rows of one column x = the row number, in two uneven chunks: two
    // slices (65,536 and 4,464 rows) whose answers are the row numbers.
    const int64_t rows = 70000, first_chunk = 30001;
    arrow::DoubleBuilder head, tail;
    bool appended = true;
    for (int64_t i = 0; i < rows; ++i)
        appended = appended && (i < first_chunk ? head : tail).Append(static_cast<double>(i)).ok();
    std::shared_ptr<arrow::Array> head_chunk, tail_chunk;
    Check(appended && head.Finish(&head_chunk).ok() && tail.Finish(&tail_chunk).ok(), "build the x column");
    const std::vector<std::shared_ptr<arrow::ChunkedArray>> columns = {
        std::make_shared<arrow::ChunkedArray>(arrow::ArrayVector{head_chunk, tail_chunk})};
    const auto table = arrow::Table::Make(arrow::schema({arrow::field("x", arrow::float64())}), columns);
    std::vector<size_t> slices;
    const std::vector<std::string> features = {"x"};
    const auto answers = PredictInSlices<double>(
        table, features, "test", 8, [&slices](const std::vector<std::vector<double>>& matrix) {
            slices.push_back(matrix.size());
            std::vector<double> out;
            for (const auto& row : matrix) out.push_back(row[0]);
            return out;
        });
    Check(answers.ok(), "predict in slices: " + answers.status().ToString());
    Check(slices == std::vector<size_t>{65536, 4464}, "70,000 rows of one feature are two slices");
    bool in_order = answers.ok() && answers->size() == static_cast<size_t>(rows);
    for (size_t i = 0; in_order && i < answers->size(); ++i) in_order = (*answers)[i] == static_cast<double>(i);
    Check(in_order, "the answers are in row order across slices and chunks");
}

// A model step's columns stay marked across a step that runs as SQL (a Row
// Filter here): DuckDB hands back plain fields, and the run marks the result
// again by column name, so a model step after the filter still leaves the
// first model's prediction out of an empty feature list (TOFIX274 274.2a).
void CheckModelOutputMarkCrossesSqlSteps() {
    const fs::path dir = fs::temp_directory_path() / "cyxwiz_test_model_output_mark";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    const fs::path csv_path = dir / "rows.csv";
    {
        std::ofstream csv(csv_path, std::ios::binary);
        csv << "a,y\n";
        // A number label, so the prediction is a number column: one an empty
        // feature list would take if it were not marked.
        for (int i = 1; i <= 20; ++i) csv << (i % 2 ? i : 100 + i) << ',' << i % 2 << '\n';
    }
    nlohmann::json j;
    j["nodes"] = nlohmann::json::array(
        {{{"id", 1}, {"type", "DataInput"}, {"name", "Rows"},
          {"parameters", {{"source_type", "file"}, {"file_path", csv_path.string()}, {"type", "csv"},
                          {"has_header", "true"}, {"delimiter", ","}, {"label_column", "y"},
                          {"force_disk_backed", "false"}}}},
         {{"id", 2}, {"type", "NaiveBayesClassifier"}, {"name", "First model"},
          {"parameters", {{"target_col", "y"}, {"model_path", (dir / "first.cyxclassic.json").string()}}}},
         {{"id", 3}, {"type", "FilterRows"}, {"name", "Keep labelled"}, {"parameters", {{"condition", "y IS NOT EMPTY"}}}}});
    j["links"] = nlohmann::json::array({{{"start_node", 1}, {"end_node", 2}}, {{"start_node", 2}, {"end_node", 3}}});
    PipelineExecutor run;
    Check(run.ExecutePipeline(j.dump()), "a model step, then a Row Filter: " + run.GetLastError());
    const auto table_of = [&run](int node) -> std::shared_ptr<arrow::Table> {
        const auto it = run.NodeResults().find(node);
        const auto dataset = it == run.NodeResults().end() ? nullptr : DataRegistry::Instance().GetArrowDataset(it->second);
        return dataset ? dataset->GetArrowTable() : nullptr;
    };
    const auto predicted = table_of(2);
    const auto filtered = table_of(3);
    Check(predicted && predicted->schema()->GetFieldByName("prediction") &&
              IsModelOutputField(*predicted->schema()->GetFieldByName("prediction")),
          "the model step marks its prediction column");
    Check(filtered && filtered->num_rows() == 20 && filtered->schema()->GetFieldByName("prediction") &&
              filtered->schema()->GetFieldByName("a"),
          "the Row Filter keeps the 20 rows and both columns");
    if (filtered && filtered->schema()->GetFieldByName("prediction") && filtered->schema()->GetFieldByName("a")) {
        Check(IsModelOutputField(*filtered->schema()->GetFieldByName("prediction")),
              "the prediction column is still marked after the Row Filter");
        Check(!IsModelOutputField(*filtered->schema()->GetFieldByName("a")),
              "the Row Filter marks no column of the data");
        Check(filtered->schema()->GetFieldByName("prediction")->type()->id() != arrow::Type::STRING,
              "the prediction of a number label is a number column");
        std::vector<std::string> features;
        Check(ResolveFeatureColumns(filtered, {}, "y", "test", features).ok() && features == std::vector<std::string>{"a"},
              "an empty feature list after the Row Filter leaves the prediction out");
    }
    fs::remove_all(dir, ec);
}

// Remove Duplicates in a training graph compares the data, not the split's
// partition column (TOFIX223 0.10): 40 distinct rows, each twice, shuffled
// 80 / 10 / 10. A copy in Train and its twin in Test once both stayed.
void CheckRemoveDuplicatesAcrossSplit() {
    const fs::path dir = fs::temp_directory_path() / "cyxwiz_test_dedup_split";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    const fs::path csv_path = dir / "twins.csv";
    {
        std::ofstream csv(csv_path, std::ios::binary);
        csv << "a,y\n";
        for (int copy = 0; copy < 2; ++copy)
            for (int i = 1; i <= 40; ++i) csv << i * 7 << ',' << (i % 2 ? "odd" : "even") << '\n';
    }
    nlohmann::json j;
    j["nodes"] = nlohmann::json::array(
        {{{"id", 1}, {"type", "DataInput"}, {"name", "Rows"},
          {"parameters", {{"source_type", "file"}, {"file_path", csv_path.string()}, {"type", "csv"},
                          {"has_header", "true"}, {"delimiter", ","}, {"label_column", "y"},
                          {"force_disk_backed", "false"}}}},
         {{"id", 2}, {"type", "RemoveDuplicates"}, {"name", "Dedup"}, {"parameters", nlohmann::json::object()}}});
    j["links"] = nlohmann::json::array({{{"start_node", 1}, {"end_node", 2}}});
    j["training_split"] = {{"label_column", "y"}, {"train", 0.8}, {"val", 0.1}, {"test", 0.1},
                           {"seed", 42}, {"stratified", false}, {"shuffle", true}};
    PipelineExecutor executor;
    Check(executor.ExecutePipeline(j.dump()), "the dedup run: " + executor.GetLastError());
    const auto it = executor.NodeResults().find(2);
    Check(it != executor.NodeResults().end(), "Remove Duplicates' result is named");
    const auto dataset = DataRegistry::Instance().GetArrowDataset(it->second);
    Check(dataset && dataset->GetArrowTable(), "Remove Duplicates' result is in memory");
    const auto out = dataset->GetArrowTable();
    Check(out->num_rows() == 40, "40 distinct rows stay, whatever partition each copy fell in (got " +
                                     std::to_string(out->num_rows()) + ")");
    Check(out->schema()->GetFieldIndex(kSplitPartitionColumn) >= 0, "the kept rows carry their partition");
    fs::remove_all(dir, ec);
}

// Supplied Validation / Test inputs (S0-g4): their rows join the training
// rows with partition 1 / 2; the scaler learns from the training rows only
// and transforms them all.
// Linear Solve and Linear Projection (TOFIX129 D9). One table: x = (a . y) /
// (a . a) over the Train rows (a = 1, 2, 4, 3; y = 1, 0, 1, 1): 8 / 30.
// Two Data Inputs through the executor: A = [2 1; 1 3], b = (5, 10) from a
// second table on pin 2 gives x = (1, 3); a projection by a named matrix
// (x1: 1, x2: -1) gives x1 - x2.
void CheckSolveAndProjection() {
    LinearSolveOperator one;
    const auto x = Run(one, {{"a_cols", "a"}, {"b_cols", "y"}}, Table());
    Expect(Column(x, "x_y"), {8.0 / 30.0}, "Linear Solve: least squares on the Train rows");

    const fs::path dir = fs::temp_directory_path() / "cyxwiz_test_linear_steps";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    const auto write = [&](const char* name, const char* text) {
        std::ofstream(dir / name, std::ios::binary) << text;
        return (dir / name).string();
    };
    const std::string a_csv = write("a.csv", "x1,x2\n2,1\n1,3\n");
    const std::string b_csv = write("b.csv", "t\n5\n10\n");
    const std::string m_csv = write("m.csv", "column,p\nx2,-1\nx1,1\n");
    const auto input = [](int id, const std::string& path) {
        return nlohmann::json{{"id", id}, {"type", "DataInput"}, {"name", "In" + std::to_string(id)},
                              {"parameters", {{"source_type", "file"}, {"file_path", path}, {"type", "csv"}, {"has_header", "true"},
                                              {"delimiter", ","}, {"force_disk_backed", "false"}}}};
    };
    auto& registry = DataRegistry::Instance();
    const auto result = [&](PipelineExecutor& executor, int id) {
        const auto it = executor.NodeResults().find(id);
        Check(it != executor.NodeResults().end(), "node " + std::to_string(id) + " has a result");
        return registry.GetArrowDataset(it->second)->GetArrowTable();
    };
    nlohmann::json solve;
    solve["nodes"] = nlohmann::json::array({input(1, a_csv), input(2, b_csv),
                                            {{"id", 3}, {"type", "LinearSolve"}, {"name", "Solve"}, {"parameters", {{"b_cols", "t"}}}}});
    solve["links"] = nlohmann::json::array({{{"start_node", 1}, {"end_node", 3}, {"end_pin_index", 0}},
                                            {{"start_node", 2}, {"end_node", 3}, {"end_pin_index", 1}}});
    PipelineExecutor solver;
    Check(solver.ExecutePipeline(solve.dump()), "Linear Solve over two Data Inputs: " + solver.GetLastError());
    Expect(Column(result(solver, 3), "x_t"), {1.0, 3.0}, "Linear Solve: A from one table, b from another");

    nlohmann::json project;
    project["nodes"] = nlohmann::json::array({input(1, a_csv), input(2, m_csv),
                                              {{"id", 3}, {"type", "LinearProjection"}, {"name", "Project"}, {"parameters", nlohmann::json::object()}}});
    project["links"] = nlohmann::json::array({{{"start_node", 1}, {"end_node", 3}, {"end_pin_index", 0}},
                                              {{"start_node", 2}, {"end_node", 3}, {"end_pin_index", 1}}});
    PipelineExecutor projector;
    Check(projector.ExecutePipeline(project.dump()), "Linear Projection with a Matrix input: " + projector.GetLastError());
    Expect(Column(result(projector, 3), "p"), {1.0, -2.0}, "Linear Projection: the matrix rows matched by name");

    // Two tables of different lengths are refused; a missing Matrix too.
    const std::string short_b = write("b2.csv", "t\n5\n");
    solve["nodes"][1] = input(2, short_b);
    PipelineExecutor uneven;
    Check(!uneven.ExecutePipeline(solve.dump()) && uneven.GetLastError().find("line up row by row") != std::string::npos,
          "Linear Solve: two tables of different lengths: " + uneven.GetLastError());
    LinearProjectionOperator alone;
    std::string error;
    Check(alone.Configure({}, error) && !alone.Apply(Table()).ok(), "Linear Projection without a Matrix is refused");

    // The coefficient read must observe cancellation before shape validation.
    alone.SetSecondTable(Table()->SelectColumns({0}).ValueOrDie());
    const auto mismatch = alone.Apply(Table());
    Check(!mismatch.ok() && mismatch.status().IsInvalid(), "Linear Projection refuses a six-row matrix for two features");
    PipelineOperatorExecutionContext context;
    context.cancellation_requested = [] { return true; };
    alone.SetExecutionContext(context);
    Check(alone.Apply(Table()).status().IsCancelled(), "Linear Projection can stop while reading the matrix");
    fs::remove_all(dir, ec);
}

void CheckSuppliedInputs() {
    // The helper: columns by name, the supplied label renamed, a cast, extra
    // columns left out, a missing column refused.
    {
        arrow::DoubleBuilder a;
        arrow::Int8Builder p;
        arrow::StringBuilder y;
        for (int i = 0; i < 2; ++i) (void)a.Append(i), (void)p.Append(0), (void)y.Append("u");
        std::shared_ptr<arrow::Array> aa, pp, yy;
        (void)a.Finish(&aa), (void)p.Finish(&pp), (void)y.Finish(&yy);
        const auto marked = arrow::Table::Make(
            arrow::schema({arrow::field("a", arrow::float64()), arrow::field("y", arrow::utf8()),
                           arrow::field(kSplitPartitionColumn, arrow::int8())}),
            {aa, yy, pp});
        arrow::Int64Builder sa;
        arrow::StringBuilder kind, extra;
        (void)sa.Append(7), (void)kind.Append("v"), (void)extra.Append("x");
        std::shared_ptr<arrow::Array> saa, kk, ee;
        (void)sa.Finish(&saa), (void)kind.Finish(&kk), (void)extra.Finish(&ee);
        const auto supplied = arrow::Table::Make(
            arrow::schema({arrow::field("extra", arrow::utf8()), arrow::field("kind", arrow::utf8()),
                           arrow::field("a", arrow::int64())}),
            {ee, kk, saa});
        auto joined = AppendSuppliedRows(marked, supplied, 1, "y", "kind", "Validation");
        Check(joined.ok(), "supplied rows join: " + joined.status().ToString());
        Check((*joined)->num_rows() == 3 && (*joined)->num_columns() == 3, "3 rows, the training input's columns");
        Check(PartitionValues(*joined) == std::vector<int8_t>({0, 0, 1}), "the supplied row is partition 1");
        Check(Column(*joined, "a").back() == 7.0, "the supplied int64 column is cast to the training input's double");
        auto missing = AppendSuppliedRows(marked, supplied->RemoveColumn(2).ValueOrDie(), 2, "y", "kind", "Test");
        Check(!missing.ok() && missing.status().message().find("Test input has no column 'a'") != std::string::npos,
              "a missing column is refused naming the input: " + missing.status().ToString());
    }

    const fs::path dir = fs::temp_directory_path() / "cyxwiz_test_supplied_inputs";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    const auto write = [&](const std::string& name, const std::string& text) {
        std::ofstream out(dir / name, std::ios::binary);
        out << text;
        return (dir / name).string();
    };
    // Training a = 1..10 (mean 5.5); Validation and Test values far away: a
    // fit on every row would move the mean.
    std::string train = "a,y\n";
    for (int i = 1; i <= 10; ++i) train += std::to_string(i) + "," + (i % 2 ? "odd" : "even") + "\n";
    const std::string train_csv = write("train.csv", train);
    const std::string val_csv = write("val.csv", "note,a,kind\nx,100,odd\nx,200,even\n");
    const std::string test_csv = write("test.csv", "a,y\n1000,odd\n");
    const auto input = [](int id, const std::string& path, const std::string& label) {
        return nlohmann::json{{"id", id}, {"type", "DataInput"}, {"name", "In" + std::to_string(id)},
                              {"parameters", {{"source_type", "file"}, {"file_path", path}, {"type", "csv"},
                                              {"has_header", "true"}, {"delimiter", ","},
                                              {"label_column", label}, {"force_disk_backed", "false"}}}};
    };
    const auto pipeline = [&](const std::string& val_path) {
        nlohmann::json j;
        j["nodes"] = nlohmann::json::array(
            {input(1, train_csv, "y"), input(3, val_path, "kind"), input(4, test_csv, "y"),
             {{"id", 2}, {"type", "StandardScaler"}, {"name", "Scale"}, {"parameters", {{"columns", "a"}}}}});
        j["links"] = nlohmann::json::array({{{"start_node", 1}, {"end_node", 2}}});
        j["training_split"] = {{"label_column", "y"}, {"train", 1.0}, {"val", 0.0}, {"test", 0.0},
                               {"seed", 42}, {"stratified", false}, {"shuffle", true},
                               {"training_input", 1}, {"validation_input", 3}, {"test_input", 4},
                               {"validation_label_column", "kind"}, {"test_label_column", "y"}};
        return j.dump();
    };
    auto& registry = DataRegistry::Instance();
    PipelineExecutor run;
    Check(run.ExecutePipeline(pipeline(val_csv)), "a run with supplied inputs: " + run.GetLastError());
    const auto out = registry.GetArrowDataset(run.NodeResults().at(2))->GetArrowTable();
    Check(out->num_rows() == 13, "10 training + 2 Validation + 1 Test rows: " + std::to_string(out->num_rows()));
    const auto parts = PartitionValues(out);
    Check(std::count(parts.begin(), parts.end(), 0) == 10 && std::count(parts.begin(), parts.end(), 1) == 2 &&
              std::count(parts.begin(), parts.end(), 2) == 1,
          "partitions 10 / 2 / 1");
    // Fitted on 1..10: mean 5.5, population std sqrt(8.25).
    const double sd = std::sqrt(8.25);
    const auto a = Column(out, "a");
    Expect({a[0], a[10], a[11], a[12]}, {(1 - 5.5) / sd, (100 - 5.5) / sd, (200 - 5.5) / sd, (1000 - 5.5) / sd},
           "the scaler learned from the training rows and transformed the supplied rows");

    // Neither supplied input has a wire to the scaler. Both are dependencies
    // because their rows join the training input before the transform.
    const auto changed_val = write("new_val.csv", "note,a,kind\nx,300,odd\n");
    const auto updated = pipeline(changed_val);
    const bool val_stale = !run.CurrentNodeResult(updated, 2);
    Check(run.ExecutePipeline(updated), "recompute the scaler after replacing Validation");
    const auto after_val = registry.GetArrowDataset(run.NodeResults().at(2))->GetArrowTable();
    Check(after_val->num_rows() == 12 && val_stale, "changed Validation must invalidate the old 13-row table");
    Expect({Column(after_val, "a")[10]}, {(300 - 5.5) / sd}, "new Validation uses training statistics");

    auto changed_test = nlohmann::json::parse(updated);
    changed_test["nodes"][2]["parameters"]["file_path"] = write("new_test.csv", "a,y\n400,odd\n500,even\n");
    const auto test_only = nlohmann::json{{"nodes", nlohmann::json::array({changed_test["nodes"][2]})},
                                           {"links", nlohmann::json::array()}};
    Check(run.ExecutePipeline(test_only.dump()), "refresh the supplied Test source separately");
    Check(run.GetNodeRunFacts().at(2).stale, "a partial Test refresh marks the scaler result stale");
    Check(!run.CurrentNodeResult(changed_test.dump(), 2), "a newer supplied Test result invalidates the scaler");
    Check(run.ExecutePipeline(changed_test.dump()), "rerun using the refreshed Test source");
    const auto after_test = registry.GetArrowDataset(run.NodeResults().at(2))->GetArrowTable();
    Check(after_test->num_rows() == 13, "one validation and two test rows");
    const auto values = Column(after_test, "a");
    Expect({values[11], values[12]}, {(400 - 5.5) / sd, (500 - 5.5) / sd}, "new Test uses training statistics");
    const auto stamp = run.GetNodeRunFacts().at(2).completion_id;
    Check(run.ExecutePipeline(changed_test.dump()) && run.GetNodeRunFacts().at(2).completion_id == stamp,
          "a repeat with unchanged supplied sources keeps the scaler");

    PipelineExecutor refused;
    const std::string bad_val = write("bad_val.csv", "b,kind\n1,odd\n");
    Check(!refused.ExecutePipeline(pipeline(bad_val)) &&
              refused.GetLastError().find("Validation input has no column 'a'") != std::string::npos,
          "a Validation input without the training columns fails the run: " + refused.GetLastError());
    fs::remove_all(dir, ec);
}
}  // namespace

// PCA (TOFIX129 D9): the means and the component come from the Train rows,
// then every row is projected: scikit-learn 1.8's
// PCA(n_components=1).fit(X[[0, 1, 2, 5]]).transform(X) on (a, y). Fitted on
// every row it would be (-3.5, -2.5, -0.5, 5.5, 2.5, -1.5). The saved values
// project an unmarked table the same way.
void CheckPCA() {
    const std::vector<double> want = {-1.4611759914, -0.5831323328, 1.5188201928, 7.4788125611, 4.3835279741, 0.5254881314};
    PCAOperator pca;
    const auto out = Run(pca, {{"feature_cols", "a,y"}, {"n_components", "1"}}, Table());
    Expect(Column(out, "pc_0"), want, "PCA fitted on the Train rows");
    CheckPartitionCarried(out, "PCA");
    const auto beside = Run(pca, {{"feature_cols", "a,y"}, {"n_components", "1"}, {"keep_columns", "true"}}, Table());
    Expect(Column(beside, "pc_0"), want, "PCA beside the input");
    Check(beside->GetColumnByName("text") != nullptr, "PCA beside the input: the other columns kept");
    {
        // The label passes through unchanged (TOFIX223 0.7): a float target
        // keeps its fractions, a missing target stays missing, a text label
        // stays text. It once came out as int32: 2.75 -> 2, null -> class 0.
        arrow::DoubleBuilder target_builder;
        (void)target_builder.AppendValues({0.25, 2.75, -1.5});
        (void)target_builder.AppendNull();
        (void)target_builder.AppendValues({7.125, 3.5});
        std::shared_ptr<arrow::Array> target;
        (void)target_builder.Finish(&target);
        auto with_target = *Table()->AddColumn(0, arrow::field("target", arrow::float64()),
                                                 std::make_shared<arrow::ChunkedArray>(target));
        PCAOperator labelled;
        const auto out_target = Run(labelled, {{"feature_cols", "a,y"}, {"n_components", "1"}, {"label_col", "target"}}, with_target);
        const auto y = out_target->GetColumnByName("y");
        Check(y != nullptr && y->type()->Equals(arrow::float64()), "PCA: the label keeps its float type");
        Check(y && y->length() == 6 && y->null_count() == 1, "PCA: the missing label stays missing");
        if (y && y->length() == 6 && y->type()->Equals(arrow::float64())) {
            std::vector<double> values;
            std::vector<bool> present;
            for (const auto& chunk : y->chunks()) {
                const auto& doubles = static_cast<const arrow::DoubleArray&>(*chunk);
                for (int64_t i = 0; i < doubles.length(); ++i) {
                    present.push_back(doubles.IsValid(i));
                    values.push_back(doubles.IsValid(i) ? doubles.Value(i) : 0.0);
                }
            }
            Check(!present[3], "PCA: row 3's label is the missing one");
            Check(values[0] == 0.25 && values[1] == 2.75 && values[2] == -1.5 && values[4] == 7.125 && values[5] == 3.5,
                  "PCA: the label values pass through unchanged");
        }
        PCAOperator text_labelled;
        const auto out_text = Run(text_labelled, {{"feature_cols", "a,y"}, {"n_components", "1"}, {"label_col", "c"}}, Table());
        const auto text_y = out_text->GetColumnByName("y");
        Check(text_y && text_y->type()->Equals(arrow::utf8()) &&
                  std::static_pointer_cast<arrow::StringScalar>(*text_y->GetScalar(1))->ToString() == "blue",
              "PCA: a text label stays text");
    }
    {
        // A second PCA beside the first would add pc_0 twice: refused with the reason.
        PCAOperator twice;
        std::string error;
        Check(twice.Configure({{"feature_cols", "a,y"}, {"n_components", "1"}, {"keep_columns", "true"}}, error), "PCA configure: " + error);
        const auto again = twice.Apply(beside);
        Check(!again.ok() && again.status().ToString().find("already has a column 'pc_0'") != std::string::npos,
              "PCA beside an input that has pc_0: " + (again.ok() ? std::string("ran") : again.status().ToString()));
    }

    const fs::path state = fs::temp_directory_path() / "cyxwiz_fit_on_train_pca.cyxstate.json";
    fs::remove(state);
    PCAOperator fit;
    Run(fit, {{"feature_cols", "a,y"}, {"n_components", "1"}, {"state_path", state.string()}}, Table());
    PCAOperator reuse;
    const auto again = Run(reuse, {{"feature_cols", "a,y"}, {"n_components", "1"}, {"operation_mode", "transform_only"},
                                   {"state_path", state.string()}},
                           Table(false));
    Expect(Column(again, "pc_0"), want, "PCA from its saved values on an unmarked table");
    PCAOperator other;
    std::string error;
    Check(other.Configure({{"feature_cols", "a,y"}, {"n_components", "1"}, {"center", "false"}, {"operation_mode", "transform_only"},
                           {"state_path", state.string()}},
                          error) &&
              !other.Apply(Table(false)).ok(),
          "PCA: saved values fitted with other settings are refused");
    fs::remove(state);
}

void CheckTrainSubsetAndLabels() {
    NumberColumns rows;
    const auto input = Table(false);
    Check(ReadNumberColumns(input, {"a", "y"}, "test", rows).ok(), "read the unsplit matrix");
    Check(!TrainSubset(input, rows), "reuse all complete rows when there is no split");
    const auto split = TrainSubset(Table(), rows);
    Check(split && split->rows == std::vector<int64_t>({0, 1, 2, 5}) &&
              split->data == std::vector<double>({1, 2, 4, 3, 1, 0, 1, 1}),
          "only Train rows are packed in column order");
    const NumberColumns only_train{6, {0, 5}, 1, {1, 3}};
    Check(!TrainSubset(Table(), only_train), "no copy when all complete rows are Train");
    const NumberColumns none{6, {3, 4}, 1, {10, 7}};
    const auto empty = TrainSubset(Table(), none);
    Check(empty && empty->rows.empty() && empty->data.empty(), "empty Train subset stays distinct from all rows");

    arrow::Int64Builder labels;
    constexpr int64_t large = 9007199254740993LL;
    Check(labels.Append(-1).ok() && labels.Append(large).ok() && labels.AppendNull().ok() &&
              labels.AppendValues({2, 3, 4, 5}).ok(), "build nullable labels");
    const auto values = labels.Finish().ValueOrDie();
    const auto column = std::make_shared<arrow::ChunkedArray>(
        arrow::ArrayVector{values->Slice(1, 2), values->Slice(3, 4)});
    const auto metadata = arrow::key_value_metadata({"role"}, {"label"});
    arrow::Int8Builder splits;
    Check(splits.AppendValues({0, 0, 0, 1}).ok() && splits.AppendNull().ok() && splits.Append(0).ok(),
          "build a partition with an unassigned row");
    const auto partition = std::make_shared<arrow::ChunkedArray>(splits.Finish().ValueOrDie());
    const auto table = arrow::Table::Make(
        arrow::schema({arrow::field("label", arrow::int64(), true, metadata),
                       arrow::field(kSplitPartitionColumn, arrow::int8())}),
        arrow::ChunkedArrayVector{column, partition});
    LinearMap map;
    map.outputs = {"projected"};
    const auto project = [&](const NumberColumns& source) {
        return LinearMapTable(table, map, source, std::vector<double>(source.rows.size(), 0.0),
                              false, "label", "test").ValueOrDie();
    };
    const auto full = project(rows);
    Check(full->GetColumnByName("y") == column && full->ValidateFull().ok() &&
              full->schema()->GetFieldByName("y")->metadata()->Equals(*metadata),
          "unchanged order reuses the original label chunks and metadata");
    Check(full->GetColumnByName(kSplitPartitionColumn) == partition, "unchanged order shares the split");
    const NumberColumns mixed{6, {4, 2}, 1, {7, 4}};
    const auto kept = project(mixed);
    Check(TrainRowMask(kept) == std::vector<bool>({false, true}) &&
              !kept->GetColumnByName(kSplitPartitionColumn)->GetScalar(0).ValueOrDie()->is_valid,
          "an unassigned row cannot become Train after gathering");
    std::swap(rows.rows.front(), rows.rows.back());
    const auto reordered = project(rows)->GetColumnByName("y");
    Check(reordered != column && reordered->GetScalar(0).ValueOrDie()->ToString() == "5" &&
              reordered->GetScalar(5).ValueOrDie()->ToString() == std::to_string(large) &&
              !reordered->GetScalar(1).ValueOrDie()->is_valid, "same length with reordered IDs gathers exact labels");
    const auto reduced = project(only_train)->GetColumnByName("y");
    Check(reduced->length() == 2 && reduced->GetScalar(0).ValueOrDie()->ToString() == std::to_string(large) &&
              reduced->GetScalar(1).ValueOrDie()->ToString() == "5", "skipped rows still gather by source ID");
}

// Truncated SVD and Whitening (TOFIX129 D9), fitted on the Train rows of
// (a, y): scikit-learn 1.8's TruncatedSVD(1, algorithm="arpack") and
// PCA(2, whiten=True), and ZCA ((x - mean) V diag(1 / sqrt(λ)) V^T, the
// covariance's eigenvectors with n - 1) from numpy.
void CheckLinearSteps() {
    TruncatedSVDOperator svd;
    const auto s = Run(svd, {{"feature_cols", "a,y"}, {"n_components", "1"}}, Table());
    Expect(Column(s, "svd_0"), {1.2287401639, 1.9288812994, 4.122062113, 9.9087060113, 6.751084548, 3.1576214633}, "Truncated SVD");
    CheckPartitionCarried(s, "Truncated SVD");
    WhiteningOperator pca;
    const auto w = Run(pca, {{"feature_cols", "a,y"}, {"n_components", "2"}}, Table());
    Expect(Column(w, "white_0"), {-1.1253105883, -0.4490937385, 1.1697047137, 5.7597353176, 3.3759317648, 0.404699613}, "PCA whitening 1");
    Expect(Column(w, "white_1"), {0.8771489985, -1.4311934929, 0.1569968969, -1.2833073064, -2.6314469956, 0.3970475974}, "PCA whitening 2");
    WhiteningOperator zca;
    const auto z = Run(zca, {{"feature_cols", "a,y"}, {"method", "zca"}, {"keep_columns", "true"}}, Table());
    Expect(Column(z, "a_white"), {-1.2189321934, -0.281099197, 1.143805273, 5.8692802058, 3.6567965803, 0.3562261175}, "ZCA a");
    Expect(Column(z, "y_white"), {0.7415649624, -1.4734256824, 0.2908034395, -0.6107196064, -2.2246948873, 0.4410572805}, "ZCA y");
    Check(z->GetColumnByName("text") != nullptr, "ZCA beside the input");

    // A direction with no variance needs epsilon; too many components are refused.
    WhiteningOperator flat;
    std::string error;
    for (const auto* count : {"2147483648", "9999999999999999999999"}) {
        TruncatedSVDOperator invalid;
        Check(!invalid.Configure({{"feature_cols", "a,a2"}, {"n_components", count}}, error) &&
                  !flat.Configure({{"feature_cols", "a,a2"}, {"n_components", count}}, error),
              "reject component counts that overflow int or long");
    }
    Check(flat.Configure({{"feature_cols", "a,a2"}}, error), "whitening configure");
    auto two = Table();
    two = *two->AddColumn(two->num_columns(), arrow::field("a2", arrow::float64()), two->GetColumnByName("a"));
    const auto refused = flat.Apply(two);
    Check(!refused.ok() && refused.status().message().find("no variance") != std::string::npos, "whitening: a direction with no variance is refused");
    Check(flat.Configure({{"feature_cols", "a,a2"}, {"n_components", "1"}}, error) && flat.Apply(two).ok(), "whitening: fewer components then run");
    TruncatedSVDOperator wide;
    Check(wide.Configure({{"feature_cols", "a,y"}, {"n_components", "3"}}, error) && !wide.Apply(Table()).ok(), "Truncated SVD: k above the features");

    // The saved values on an unmarked table.
    const fs::path state = fs::temp_directory_path() / "cyxwiz_fit_on_train_svd.cyxstate.json";
    fs::remove(state);
    TruncatedSVDOperator fit;
    Run(fit, {{"feature_cols", "a,y"}, {"n_components", "1"}, {"state_path", state.string()}}, Table());
    // A failed output must neither report completion nor replace the good
    // one-component map. Reload it below to verify it still projects.
    TruncatedSVDOperator bad_label;
    bool completed = false;
    bad_label.SetProgressCallback([&](const PipelineOperatorProgress& event) {
        if (event.stage == "Complete") completed = true;
    });
    Check(bad_label.Configure({{"feature_cols", "a,y"}, {"n_components", "2"}, {"label_col", "absent"},
                               {"state_path", state.string()}}, error),
          "configure SVD with a missing output label");
    const auto absent = bad_label.Apply(Table());
    Check(!absent.ok() && absent.status().message().find("label column 'absent'") != std::string::npos && !completed,
          "SVD reports a missing label before declaring success");
    WhiteningOperator collision;
    Check(collision.Configure({{"feature_cols", "a,y"}, {"method", "zca"}, {"keep_columns", "true"},
                               {"state_path", state.string()}}, error),
          "configure ZCA with a conflicting output name");
    const auto conflict = collision.Apply(z);
    Check(!conflict.ok() && conflict.status().message().find("already has a column 'a_white'") != std::string::npos,
          "whitening refuses to replace an existing feature column");
    TruncatedSVDOperator reuse;
    Expect(Column(Run(reuse, {{"feature_cols", "a,y"}, {"n_components", "1"}, {"operation_mode", "transform_only"}, {"state_path", state.string()}},
                      Table(false)),
                  "svd_0"),
           {1.2287401639, 1.9288812994, 4.122062113, 9.9087060113, 6.751084548, 3.1576214633}, "Truncated SVD from its saved values");
    fs::remove(state);

    // A feature whose name holds a comma: quoted in feature_cols, and its
    // output name survives the saved values.
    const auto rename = [](std::shared_ptr<arrow::Table> t) {
        std::vector<std::string> names = t->ColumnNames();
        for (auto& n : names)
            if (n == "a") n = "a, x";
        return *t->RenameColumns(names);
    };
    const fs::path comma_state = fs::temp_directory_path() / "cyxwiz_fit_on_train_zca_comma.cyxstate.json";
    fs::remove(comma_state);
    WhiteningOperator comma_fit;
    const auto cz = Run(comma_fit, {{"feature_cols", "\"a, x\",y"}, {"method", "zca"}, {"state_path", comma_state.string()}},
                        rename(Table()));
    Expect(Column(cz, "a, x_white"), {-1.2189321934, -0.281099197, 1.143805273, 5.8692802058, 3.6567965803, 0.3562261175}, "ZCA on a name with a comma");
    WhiteningOperator comma_reuse;
    Expect(Column(Run(comma_reuse, {{"feature_cols", "\"a, x\",y"}, {"method", "zca"}, {"operation_mode", "transform_only"},
                                    {"state_path", comma_state.string()}},
                      rename(Table(false))),
                  "a, x_white"),
           {-1.2189321934, -0.281099197, 1.143805273, 5.8692802058, 3.6567965803, 0.3562261175}, "ZCA from saved values on a name with a comma");
    fs::remove(comma_state);
}

void CheckGraphSplitPolicy() {
    using gui::NodeType;
    const auto node = [](int id, NodeType type) {
        gui::MLNode n{};
        n.id = id;
        n.type = type;
        n.inputs = {{id * 10 + 1}, {id * 10 + 2}, {id * 10 + 3}};
        n.outputs = {{id * 10 + 4}};
        return n;
    };
    auto source = node(9, NodeType::DataInput);
    source.parameters = {{"file_category", "text"}, {"text_label_column", "genre"}};
    auto tokenizer = node(2, NodeType::TextTokenizer);
    tokenizer.parameters["label_col"] = "genre";
    auto split = node(3, NodeType::DataSplit);
    split.parameters["stratified"] = "true";
    const auto loader = node(4, NodeType::DataLoader);
    const auto loss = node(5, NodeType::CrossEntropyLoss);
    std::vector<gui::NodeLink> links = {{1,9,94,2,21}, {2,2,24,3,31}, {3,3,34,4,41}, {4,4,44,5,51}};
    const auto policy = TrainingSplitPolicyOf({source, tokenizer, split, loader, loss}, links);
    Check(policy && policy->stratified && policy->label_column == "genre",
          "partitioning must read the text target before tokenization");
    auto spaced = source;
    spaced.parameters["text_label_column"] = " genre";
    const auto as_named = TrainingSplitPolicyOf({spaced, tokenizer, split, loader, loss}, links);
    Check(as_named && as_named->label_column == " genre", "a column whose name begins with a space is read by that name");
    const auto restored = TrainingSplitPolicyFromJson({{"training_split", TrainingSplitPolicyJson(*policy)}});
    Check(restored && restored->label_column == "genre", "pipeline and cache retain the raw label");

    auto renamed = split;
    renamed.parameters["label_column"] = "y";
    const auto mapped = TrainingSplitPolicyOf({source, tokenizer, renamed, loader, loss}, links);
    Check(mapped && mapped->label_column == "genre", "map the declared token class output to its source label");
    auto first = node(2, NodeType::RenameColumns);
    first.parameters["mapping"] = "genre:category,extra:other";
    auto second = node(7, NodeType::RenameColumns);
    second.parameters["rename_map"] = "foo:bar; category:target";
    renamed.parameters["label_column"] = "target";
    const auto twice = TrainingSplitPolicyOf({renamed, first, loader, second, loss, source},
        {{1,9,94,2,21}, {2,2,24,7,71}, {3,7,74,3,31}, {4,3,34,4,41}, {5,4,44,5,51}});
    Check(twice && twice->label_column == "genre", "follow both rename steps back to the source field");
    auto other = node(8, NodeType::DataSplit);
    other.parameters["label_column"] = "wrong";
    links.push_back({7,9,94,8,81});
    auto unused = node(6, NodeType::MSELoss);
    const auto scoped = TrainingSplitPolicyOf({other, unused, loss, loader, split, tokenizer, source}, links);
    Check(scoped && scoped->label_column == "genre" && !scoped->continuous_target &&
              TrainingInputFeeder({other, split, tokenizer, source, loader, loss}, links) == 2,
          "unrelated nodes and creation order cannot override the active path");
    links.pop_back();
    auto val = node(10, NodeType::DataInput);
    val.parameters = {{"file_category", "text"}, {"text_label_column", "dev_kind"}};
    auto test = node(11, NodeType::DataInput);
    test.parameters = {{"file_category", "text"}, {"text_label_column", "test_kind"}};
    auto supplied = links;
    supplied.push_back({5,10,104,3,32});
    supplied.push_back({6,11,114,3,33});
    const auto roles = TrainingSplitPolicyOf({test, val, source, tokenizer, split, loader, loss}, supplied);
    Check(roles && roles->training_input == 9 && roles->validation_label_column == "dev_kind" &&
              roles->test_label_column == "test_kind" && roles->train == 1,
          "each supplied pin resolves its own label");
    source.parameters["label_column"] = "category";
    links = {{1,9,94,3,31}, {3,3,34,4,41}, {4,4,44,5,51}};
    const auto generic = TrainingSplitPolicyOf({source, split, loader, loss}, links);
    Check(generic && generic->label_column == "category", "explicit input label takes precedence");
    split.parameters["label_column"] = " score ";
    const auto override_label = TrainingSplitPolicyOf({source, split, loader, node(5, NodeType::MSELoss)}, links);
    Check(override_label && override_label->label_column == "score" && override_label->continuous_target,
          "split override and connected continuous loss");
    source.parameters.erase("label_column");
    source.parameters["file_category"] = "tabular";
    split.parameters.erase("label_column");
    const auto none = TrainingSplitPolicyOf({source, split, loader, loss}, links);
    Check(none && none->label_column.empty(), "a stale text setting cannot label a tabular graph");
    split.parameters["stratified"] = "false";
    split.parameters["shuffle"] = "false";
    Check(!TrainingSplitPolicyOf({source, split, loader, loss}, links), "ordered input keeps row order");
    const std::vector<gui::NodeLink> fitting = {{1,9,94,2,21}, {2,2,24,3,31}, {3,3,34,4,41}, {4,4,44,5,51}};
    auto fill = node(2,NodeType::FillMissingValues);
    const auto ordered = TrainingSplitPolicyOf({source, fill, split, loader, loss}, fitting);
    Check(ordered && !ordered->shuffle && !ordered->stratified && ordered->training_input == 9,
          "mark ordered partitions before fitting the replacement");
    fill.parameters["operation_mode"] = "transform_only";
    Check(!TrainingSplitPolicyOf({source, fill, split, loader, loss}, fitting),
          "no new fit when applying saved state");
    Check(!TrainingSplitPolicyOf({source, tokenizer, split, loader, loss}, links),
          "a disconnected fitting node cannot change the ordered split");
    split.parameters["shuffle"] = "true";
    const auto shuffled = TrainingSplitPolicyOf({source, split, loader, loss}, links);
    Check(shuffled && shuffled->shuffle && !shuffled->stratified, "explicit shuffle without labels");
    auto series = node(2, NodeType::TimeSeriesWindow);
    links = {{1,9,94,2,21}, {2,2,24,3,31}, {3,3,34,4,41}, {4,4,44,5,51}};
    Check(!TrainingSplitPolicyOf({source, series, split, loader, loss}, links),
          "a time series path owns its partition");
}

// A label with an empty cell: the source's rows are still marked, those rows
// a group of their own, so a Row Filter after the Data Input can drop them
// and a scaler after it learns from the Train rows only. A stratified split
// that cannot be made (quantile bins of a text target): the run stops with
// the reason when a step after the Data Input learns from the Train rows (it
// would learn from every row, the Validation and Test rows too), and goes on
// with the rows unmarked when no step learns.
void CheckSplitThatCannotBeMade() {
    const fs::path dir = fs::temp_directory_path() / "cyxwiz_test_fit_on_train_rows_unsplit";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    const fs::path csv_path = dir / "rows.csv";
    {
        std::ofstream csv(csv_path, std::ios::binary);
        csv << "a,y,word\n";
        for (int i = 1; i <= 20; ++i) {
            csv << i * i << ',';
            if (i != 7) csv << i % 2;
            csv << ',' << (i % 3 == 0 ? "low" : "high") << '\n';
        }
    }
    const auto pipeline = [&](const std::string& label, bool by_bins, const std::vector<nlohmann::json>& steps) {
        nlohmann::json j;
        j["nodes"] = nlohmann::json::array(
            {{{"id", 1}, {"type", "DataInput"}, {"name", "Rows"},
              {"parameters", {{"source_type", "file"}, {"file_path", csv_path.string()}, {"type", "csv"},
                              {"has_header", "true"}, {"delimiter", ","}, {"label_column", label},
                              {"force_disk_backed", "false"}}}}});
        j["links"] = nlohmann::json::array();
        int previous = 1;
        for (const auto& step : steps) {
            j["nodes"].push_back(step);
            j["links"].push_back({{"start_node", previous}, {"end_node", step["id"]}});
            previous = step["id"].get<int>();
        }
        j["training_split"] = {{"label_column", label}, {"train", 0.8}, {"val", 0.1}, {"test", 0.1},
                               {"seed", 42}, {"stratified", true}, {"shuffle", true}};
        if (by_bins) j["training_split"]["continuous_target"] = true;
        return j.dump();
    };
    const nlohmann::json scale = {{"id", 3}, {"type", "StandardScaler"}, {"name", "Scale"},
                                  {"parameters", {{"columns", "a"}}}};
    const nlohmann::json drop = {{"id", 2}, {"type", "FilterRows"}, {"name", "Drop Missing"},
                                 {"parameters", {{"condition", "y IS NOT EMPTY"}}}};
    const auto table_of = [](const PipelineExecutor& run, int node) -> std::shared_ptr<arrow::Table> {
        const auto it = run.NodeResults().find(node);
        const auto dataset = it == run.NodeResults().end() ? nullptr : DataRegistry::Instance().GetArrowDataset(it->second);
        return dataset ? dataset->GetArrowTable() : nullptr;
    };

    // The empty label, by its classes or by the target's quantile bins: the
    // rows are marked and the Row Filter drops the row without a label.
    for (const bool by_bins : {false, true}) {
        const std::string how = by_bins ? " (quantile bins)" : " (classes)";
        PipelineExecutor cleaned;
        Check(cleaned.ExecutePipeline(pipeline("y", by_bins, {drop, scale})),
              "a label with an empty cell is a group of its own" + how + ": " + cleaned.GetLastError());
        const auto rows = table_of(cleaned, 3);
        const auto parts = rows ? PartitionValues(rows) : std::vector<int8_t>();
        Check(rows && rows->num_rows() == 19 && parts.size() == 19 &&
                  std::count(parts.begin(), parts.end(), int8_t{0}) >= 14,
              "the Row Filter drops it and the scaler's rows keep their partition" + how);
    }

    // Quantile bins of a text target cannot be made.
    PipelineExecutor learning;
    const bool ran = learning.ExecutePipeline(pipeline("word", true, {scale}));
    const std::string error = learning.GetLastError();
    Check(!ran && error.find("'word'") != std::string::npos && error.find("'Scale'") != std::string::npos &&
              error.find("Stratified") != std::string::npos,
          "a split that cannot be made stops a run whose step learns from the Train rows, with the reason: " + error);
    // Parts of whole classes need a class in every row: the same stop, and
    // the way out it names is the Data Split's Parts are made of (Stratified
    // has no say there).
    {
        nlohmann::json whole = nlohmann::json::parse(pipeline("y", false, {scale}));
        whole["training_split"]["whole_classes"] = true;
        PipelineExecutor classes;
        const bool went = classes.ExecutePipeline(whole.dump());
        const std::string why = classes.GetLastError();
        Check(!went && why.find("a class in every row") != std::string::npos && why.find("'Scale'") != std::string::npos &&
                  why.find("Parts are made of to Rows") != std::string::npos && why.find("Stratified") == std::string::npos,
              "a split of whole classes that cannot be made names the Data Split's Parts are made of: " + why);
    }
    PipelineExecutor filtering;
    nlohmann::json keep_all = drop;
    keep_all["parameters"]["condition"] = "a IS NOT EMPTY";
    Check(filtering.ExecutePipeline(pipeline("word", true, {keep_all})),
          "with no step that learns, the run goes on: " + filtering.GetLastError());
    const auto unmarked = table_of(filtering, 2);
    Check(unmarked && unmarked->num_rows() == 20 && unmarked->schema()->GetFieldIndex(kSplitPartitionColumn) < 0,
          "and its 20 rows are not marked (training splits them itself)");
    // Training on all rows keeps the graph's test rows out by these marks:
    // with no marks it stops, with or without a step that learns, and names
    // the way out at the Data Split.
    for (const bool whole_classes : {false, true}) {
        nlohmann::json all =
            nlohmann::json::parse(whole_classes ? pipeline("y", false, {keep_all}) : pipeline("word", true, {keep_all}));
        all["training_split"]["all_rows"] = true;
        if (whole_classes) all["training_split"]["whole_classes"] = true;
        PipelineExecutor every_row;
        const bool went = every_row.ExecutePipeline(all.dump());
        const std::string why = every_row.GetLastError();
        const bool way_out = whole_classes ? why.find("Parts are made of to Rows") != std::string::npos &&
                                                 why.find("Stratified") == std::string::npos
                                           : why.find("turn the Data Split's Stratified off") != std::string::npos;
        Check(!went && why.find("Training on all rows marks the rows") != std::string::npos &&
                  why.find("cannot be marked") != std::string::npos && way_out,
              std::string("training on all rows stops when its rows cannot be marked") +
                  (whole_classes ? " (whole classes)" : " (stratified)") + ": " + why);
    }
    fs::remove_all(dir, ec);
}

class WarningLines : public spdlog::sinks::base_sink<std::mutex> {
public:
    std::string text;

protected:
    void sink_it_(const spdlog::details::log_msg& msg) override {
        if (msg.level == spdlog::level::warn) text += std::string(msg.payload.data(), msg.payload.size()) + "\n";
    }
    void flush_() override {}
};

// A step between the Data Input and one that learns from the Train rows:
// Select Columns keeps the marks, a query that names its columns drops them
// unless it names them too, and a Group By makes other rows. Whoever drops
// them is named; the scaler's values show which rows it learned from.
void CheckMarksThroughColumnSteps() {
    const fs::path dir = fs::temp_directory_path() / "cyxwiz_test_marks_through_columns";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    const fs::path csv_path = dir / "rows.csv";
    {
        std::ofstream csv(csv_path, std::ios::binary);
        csv << "a,y,word\n";
        for (int i = 1; i <= 20; ++i) csv << i * i << ',' << i % 2 << ',' << (i % 3 == 0 ? "low" : "high") << '\n';
    }
    const nlohmann::json scale = {{"type", "StandardScaler"}, {"name", "Scale"}, {"parameters", {{"columns", "a"}}}};
    const auto sql = [](const std::string& query) {
        return nlohmann::json{{"type", "SQLQuery"}, {"name", "Pick"},
                              {"parameters", {{"sql_contract_version", "1"}, {"input_alias", "input"}, {"query", query}}}};
    };
    const nlohmann::json filter = {{"type", "FilterRows"}, {"name", "Keep"}, {"parameters", {{"condition", "a IS NOT EMPTY"}}}};
    struct Case {
        std::string what;
        std::vector<nlohmann::json> steps;
        bool split, keeps;
        std::string named, way_out;
    };
    const std::string own_graph = "in a graph of its own";
    const std::vector<Case> cases = {
        {"Select Columns", {{{"type", "SelectColumns"}, {"name", "Pick"}, {"parameters", {{"columns", "a,y"}}}}, scale}, true, true, "", ""},
        {"a query of every column", {sql("SELECT * FROM input"), scale}, true, true, "", ""},
        {"a query that names the marks", {sql("SELECT a, __partition__ FROM input"), scale}, true, true, "", ""},
        {"a query that names its columns", {sql("SELECT a, y FROM input"), scale}, true, false, "'Pick'", "Add __partition__"},
        {"that query and a filter after it", {sql("SELECT a, y FROM input"), filter, scale}, true, false, "'Pick'", "Add __partition__"},
        {"a Group By", {{{"type", "GroupBy"}, {"name", "Totals"},
                         {"parameters", {{"group_columns", "y"}, {"aggregations", "SUM(a) AS total"}}}},
                        {{"type", "StandardScaler"}, {"name", "Scale"}, {"parameters", {{"columns", "total"}}}}},
         true, false, "'Totals'", own_graph},
        {"no Data Split", {sql("SELECT a, y FROM input"), scale}, false, false, "", ""},
        {"no step that learns", {sql("SELECT a, y FROM input"), filter}, true, false, "", ""}};
    for (const Case& c : cases) {
        nlohmann::json j;
        j["nodes"] = nlohmann::json::array(
            {{{"id", 1}, {"type", "DataInput"}, {"name", "Rows"},
              {"parameters", {{"source_type", "file"}, {"file_path", csv_path.string()}, {"type", "csv"},
                              {"has_header", "true"}, {"delimiter", ","}, {"label_column", "y"},
                              {"force_disk_backed", "false"}}}}});
        j["links"] = nlohmann::json::array();
        int id = 1;
        for (nlohmann::json step : c.steps) {
            step["id"] = id + 1;
            j["nodes"].push_back(step);
            j["links"].push_back({{"start_node", id}, {"end_node", id + 1}});
            ++id;
        }
        if (c.split)
            j["training_split"] = {{"label_column", "y"}, {"train", 0.6}, {"val", 0.2}, {"test", 0.2},
                                   {"seed", 42}, {"stratified", false}, {"shuffle", true}};
        const auto lines = std::make_shared<WarningLines>();
        spdlog::default_logger()->sinks().push_back(lines);
        PipelineExecutor run;
        const bool ran = run.ExecutePipeline(j.dump());
        spdlog::default_logger()->sinks().pop_back();
        Check(ran, c.what + ": " + run.GetLastError());
        const bool said = lines->text.find("learns from every row") != std::string::npos;
        Check(said == !c.named.empty(), c.what + (said ? ": no warning is due: " : ": a warning is due: ") + lines->text);
        if (said)
            Check(lines->text.find("'Scale' learns from every row") != std::string::npos &&
                      lines->text.find(c.named + " before it left out") != std::string::npos &&
                      lines->text.find(c.way_out) != std::string::npos,
                  c.what + ": the warning names both steps and the way out: " + lines->text);
        const auto result = run.NodeResults().find(id);
        const auto dataset = result == run.NodeResults().end() ? nullptr : DataRegistry::Instance().GetArrowDataset(result->second);
        const auto table = dataset ? dataset->GetArrowTable() : nullptr;
        Check(table && (table->schema()->GetFieldIndex(kSplitPartitionColumn) >= 0) == c.keeps,
              c.what + (c.keeps ? ": the rows keep their marks" : ": the rows have no marks"));
        if (!c.keeps) continue;
        // Learned from the Train rows: their scaled values have mean 0, all
        // rows' values do not.
        const auto scaled = Column(table, "a");
        const auto parts = PartitionValues(table);
        double train = 0.0, all = 0.0;
        for (size_t i = 0; i < scaled.size(); ++i) {
            all += scaled[i];
            if (parts[i] == 0) train += scaled[i];
        }
        Check(scaled.size() == 20 && std::count(parts.begin(), parts.end(), int8_t{0}) == 12 && std::fabs(train) < 1e-4 &&
                  std::fabs(all) > 1e-3,
              c.what + ": the scaler learned from the 12 Train rows (sums " + std::to_string(train) + " and " + std::to_string(all) + ")");
    }
    fs::remove_all(dir, ec);
}

int main() {
    CheckGraphSplitPolicy();
    CheckOperators();
    CheckPCA();
    CheckTrainSubsetAndLabels();
    CheckLinearSteps();
    CheckSolveAndProjection();
    CheckExecutor();
    CheckPredictInSlices();
    CheckModelOutputMarkCrossesSqlSteps();
    CheckSplitThatCannotBeMade();
    CheckMarksThroughColumnSteps();
    CheckRemoveDuplicatesAcrossSplit();
    CheckSuppliedInputs();
    std::cout << "fit on Train rows: scaler, target encoder, PCA, Truncated SVD, Whitening, Linear Solve, TF-IDF, count and tokenizer learn from the Train rows "
                 "(scikit-learn values); the run marks rows with the shared split rule; supplied Validation / Test rows join and are transformed; exports leave the partition out. OK\n";
    return 0;
}
