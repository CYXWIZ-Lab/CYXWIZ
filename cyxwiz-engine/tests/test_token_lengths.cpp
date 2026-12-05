// Each padded row's real tokens (Engine 2.0 core, TOFIX242 2.5d, design Q22,
// Q28, Q29): Batch::lengths, int32 [batch], counted by the batcher that holds
// the ids. A Text Tokenizer's table (tok_0 .. tok_{L-1}, padded at the end
// with its pad_value) read in memory (the rows kept resident or gathered per
// batch) or from a Parquet file; token sequences (tagging, causal LM
// windows). A row padded at the front or with a pad inside its text is
// refused, naming its role and row; a row of pads only reads as one token,
// told once per pass of its role. No padding contract (a table without a
// tokenizer, columns that are not only token slots): no lengths.

#include "core/arrow_dataset.h"
#include "core/dataset_batcher.h"
#include "core/parquet_arrow_batcher.h"
#include "core/parquet_backed_dataset.h"
#include "core/sequence_batcher.h"
#include "core/token_lengths.h"
#include "role_transform_test_util.h"
#include "computation_truth/test_device_selection.h"

#include <arrow/api.h>
#include <spdlog/sinks/ringbuffer_sink.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void Check(bool condition, const std::string& what) {
    if (!condition) {
        ++g_failures;
        std::cout << "FAIL: " << what << std::endl;
    }
}

std::string Text(const std::vector<int32_t>& values) {
    std::string text = "[";
    for (size_t i = 0; i < values.size(); ++i) text += (i ? ", " : "") + std::to_string(values[i]);
    return text + "]";
}

std::vector<int32_t> LengthsOf(const cyxwiz::Batch& batch) {
    if (!batch.HasLengths()) return {};
    if (batch.lengths.GetDataType() != cyxwiz::DataType::Int32) return {-1};
    const int32_t* values = batch.lengths.ReadData<int32_t>();
    return std::vector<int32_t>(values, values + batch.lengths.NumElements());
}

// Messages logged while it is alive.
class LogCapture {
public:
    LogCapture() : sink_(std::make_shared<spdlog::sinks::ringbuffer_sink_mt>(1000)) {
        spdlog::default_logger()->sinks().push_back(sink_);
    }
    ~LogCapture() {
        auto& sinks = spdlog::default_logger()->sinks();
        sinks.erase(std::remove(sinks.begin(), sinks.end(), sink_), sinks.end());
    }
    size_t Count(const std::string& text) const {
        const auto lines = sink_->last_formatted();
        return static_cast<size_t>(std::count_if(lines.begin(), lines.end(), [&](const std::string& line) {
            return line.find(text) != std::string::npos;
        }));
    }

private:
    std::shared_ptr<spdlog::sinks::ringbuffer_sink_mt> sink_;
};

// A Text Tokenizer's table: `rows` of token ids (8 slots each) and a label;
// `extra`: one more feature column that is not a token slot.
std::shared_ptr<arrow::Table> TokenTable(const std::vector<std::vector<float>>& rows, bool extra = false) {
    std::vector<std::shared_ptr<arrow::Field>> fields;
    std::vector<std::shared_ptr<arrow::Array>> arrays;
    for (size_t slot = 0; slot < 8; ++slot) {
        arrow::FloatBuilder builder;
        for (const auto& row : rows) (void)builder.Append(row[slot]);
        std::shared_ptr<arrow::Array> array;
        (void)builder.Finish(&array);
        fields.push_back(arrow::field("tok_" + std::to_string(slot), arrow::float32()));
        arrays.push_back(array);
    }
    if (extra) {
        arrow::FloatBuilder builder;
        for (size_t i = 0; i < rows.size(); ++i) (void)builder.Append(static_cast<float>(i));
        std::shared_ptr<arrow::Array> array;
        (void)builder.Finish(&array);
        fields.push_back(arrow::field("length_hint", arrow::float32()));
        arrays.push_back(array);
    }
    arrow::Int32Builder labels;
    for (size_t i = 0; i < rows.size(); ++i) (void)labels.Append(static_cast<int32_t>(i % 2));
    std::shared_ptr<arrow::Array> label_array;
    (void)labels.Finish(&label_array);
    fields.push_back(arrow::field("y", arrow::int32()));
    arrays.push_back(label_array);
    return arrow::Table::Make(arrow::schema(fields), arrays, static_cast<int64_t>(rows.size()));
}

cyxwiz::RoleTransform Padded(int64_t pad_id) {
    auto transform = cyxwiz::test::ClassIndexTargets();
    transform.token_padding = cyxwiz::TokenPadding{pad_id};
    return transform;
}

// The tokens of rows of 3, 8, none and 5 (pad id 0).
const std::vector<std::vector<float>> kRows = {
    {7, 4, 9, 0, 0, 0, 0, 0},
    {5, 6, 7, 8, 9, 10, 11, 12},
    {0, 0, 0, 0, 0, 0, 0, 0},
    {3, 3, 2, 8, 1, 0, 0, 0},
};

std::string FirstBatchError(cyxwiz::IBatcher& batcher) {
    try {
        batcher.Reset();
        (void)batcher.GetNextBatch();
    } catch (const std::exception& e) {
        return e.what();
    }
    return {};
}

// In memory: the rows kept resident and gathered per batch give the same
// lengths; the run's role names the row of pads, once.
void TestArrowTable() {
    for (const bool resident : {true, false}) {
        const std::string mode = resident ? "resident rows" : "rows gathered per batch";
        auto dataset = std::make_shared<cyxwiz::ArrowDataset>(TokenTable(kRows), "token_lengths_arrow");
        cyxwiz::ArrowDatasetBatcher batcher(dataset, "y", 4, false, 1.0f, true);
        batcher.SetDeviceResidentFeatures(resident);
        batcher.SetRoleTransform(Padded(0));
        LogCapture log;
        batcher.Reset();
        const cyxwiz::Batch batch = batcher.GetNextBatch();
        Check(LengthsOf(batch) == std::vector<int32_t>({3, 8, 1, 5}),
              mode + ": the lengths are each row's real tokens, a row of pads 1 (got " + Text(LengthsOf(batch)) + ")");
        batcher.Reset();
        (void)batcher.GetNextBatch();
        Check(log.Count("1 Train row(s) hold no tokens, only the pad id 0") == 1,
              mode + ": the row of pads is told once (" +
                  std::to_string(log.Count("hold no tokens")) + " times over two passes)");
        auto picked = batcher.GetSourceSamples({3, 0});
        Check(picked && LengthsOf(*picked) == std::vector<int32_t>({5, 3}),
              mode + ": rows picked by number carry their lengths");
    }
    {
        auto dataset = std::make_shared<cyxwiz::ArrowDataset>(TokenTable(kRows), "token_lengths_no_tokenizer");
        cyxwiz::ArrowDatasetBatcher batcher(dataset, "y", 4, false, 1.0f, true);
        batcher.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
        batcher.Reset();
        Check(!batcher.GetNextBatch().HasLengths(), "a table without a tokenizer gets no lengths");
    }
    {
        auto dataset = std::make_shared<cyxwiz::ArrowDataset>(TokenTable(kRows, true), "token_lengths_extra");
        cyxwiz::ArrowDatasetBatcher batcher(dataset, "y", 4, false, 1.0f, true);
        batcher.SetRoleTransform(Padded(0));
        batcher.Reset();
        Check(!batcher.GetNextBatch().HasLengths(),
              "features that are not only the token columns get no lengths");
    }
    for (const bool resident : {true, false}) {
        const std::string mode = resident ? " (resident rows)" : " (rows gathered per batch)";
        auto front = kRows;
        front[1] = {0, 0, 4, 5, 6, 0, 0, 0};
        auto dataset = std::make_shared<cyxwiz::ArrowDataset>(TokenTable(front), "token_lengths_front");
        cyxwiz::ArrowDatasetBatcher batcher(dataset, "y", 4, false, 1.0f, true);
        batcher.SetDeviceResidentFeatures(resident);
        batcher.SetRoleTransform(Padded(0));
        const std::string error = FirstBatchError(batcher);
        Check(error.find("Train row 1 has token 4 at position 2 after the pad id 0 at position 0 (padded at the "
                         "front): rows must be padded at the end; pad the text after its tokens") != std::string::npos,
              "a row padded at the front is refused, naming its role and row" + mode + " (got '" + error + "')");

        auto inside = kRows;
        inside[3] = {3, 3, 0, 8, 1, 0, 0, 0};
        auto inside_dataset = std::make_shared<cyxwiz::ArrowDataset>(TokenTable(inside), "token_lengths_inside");
        cyxwiz::ArrowDatasetBatcher inside_batcher(inside_dataset, "y", 4, false, 1.0f, true);
        inside_batcher.SetDeviceResidentFeatures(resident);
        inside_batcher.SetRoleTransform(Padded(0));
        const std::string inside_error = FirstBatchError(inside_batcher);
        Check(inside_error.find("Train row 3 has token 8 at position 3 after the pad id 0 at position 2 (a pad "
                                "inside the text)") != std::string::npos,
              "a pad inside the text is refused" + mode + " (got '" + inside_error + "')");
    }
    {
        // Another pad id: 0 is then a token.
        auto rows = kRows;
        rows[0] = {0, 4, 9, 2, 2, 2, 2, 2};
        rows[1] = {5, 6, 7, 8, 9, 10, 11, 12};
        rows[2] = {2, 2, 2, 2, 2, 2, 2, 2};
        rows[3] = {3, 0, 0, 2, 2, 2, 2, 2};
        auto dataset = std::make_shared<cyxwiz::ArrowDataset>(TokenTable(rows), "token_lengths_pad_2");
        cyxwiz::ArrowDatasetBatcher batcher(dataset, "y", 4, false, 1.0f, true);
        batcher.SetRoleTransform(Padded(2));
        batcher.Reset();
        const auto lengths = LengthsOf(batcher.GetNextBatch());
        Check(lengths == std::vector<int32_t>({3, 8, 1, 3}),
              "the pad id is the tokenizer's (2 here; 0 is a token): got " + Text(lengths));
    }
}

// From a Parquet file: the same lengths and refusals.
void TestParquetTable() {
    const auto path = std::filesystem::temp_directory_path() / "cyxwiz_token_lengths.parquet";
    {
        cyxwiz::ArrowDataset source(TokenTable(kRows), "token_lengths_parquet_source");
        Check(source.ExportParquet(path.string()), "the Parquet fixture is written");
    }
    {
        auto dataset = cyxwiz::ParquetBackedDataset::Open(path.string(), "token_lengths_parquet");
        Check(dataset != nullptr, "the Parquet fixture opens");
        if (dataset) {
            cyxwiz::ParquetArrowBatcher batcher(dataset, "y", 4, false, 1.0f, true);
            batcher.SetRoleTransform(Padded(0));
            LogCapture log;
            batcher.Reset();
            const auto lengths = LengthsOf(batcher.GetNextBatch());
            Check(lengths == std::vector<int32_t>({3, 8, 1, 5}),
                  "Parquet: the lengths are each row's real tokens (got " + Text(lengths) + ")");
            Check(log.Count("1 Train row(s) hold no tokens") == 1, "Parquet: the row of pads is told");
            auto picked = batcher.GetSourceSamples({1, 2});
            Check(picked && LengthsOf(*picked) == std::vector<int32_t>({8, 1}),
                  "Parquet: rows picked by number carry their lengths");
        }
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
    auto front = kRows;
    front[2] = {0, 9, 0, 0, 0, 0, 0, 0};
    {
        cyxwiz::ArrowDataset source(TokenTable(front), "token_lengths_parquet_front_source");
        Check(source.ExportParquet(path.string()), "the front-padded Parquet fixture is written");
    }
    {
        auto dataset = cyxwiz::ParquetBackedDataset::Open(path.string(), "token_lengths_parquet_front");
        if (dataset) {
            cyxwiz::ParquetArrowBatcher batcher(dataset, "y", 4, false, 1.0f, true);
            batcher.SetRoleTransform(Padded(0));
            const std::string error = FirstBatchError(batcher);
            Check(error.find("ParquetArrowBatcher: Train row 2 has token 9 at position 1 after the pad id 0 at "
                             "position 0 (padded at the front)") != std::string::npos,
                  "Parquet: a row padded at the front is refused (got '" + error + "')");
        }
    }
    std::filesystem::remove(path, ec);
}

// Token sequences: a tagged sentence's words (at most the row's length), a
// causal LM window's tokens up to its last that is not the pad id.
void TestSequences() {
    std::vector<cyxwiz::SequenceSample> tagged(3);
    tagged[0].word_ids = {4, 5, 6};
    tagged[0].tag_ids = {1, 2, 1};
    tagged[1].word_ids = {4, 5, 6, 7, 8, 9, 10, 11};
    tagged[1].tag_ids = {1, 1, 1, 1, 1, 1, 1, 1};
    tagged[2].word_ids = {};
    tagged[2].tag_ids = {};
    cyxwiz::SequenceBatcherConfig config;
    config.batch_size = 3;
    config.max_sequence_length = 6;
    LogCapture log;
    cyxwiz::SequenceBatcher tagging(tagged, config);
    Check(log.Count("1 of 3 sequences hold no tokens") == 1, "a sentence of no tokens is told");
    const auto tag_lengths = LengthsOf(tagging.GetNextBatch());
    Check(tag_lengths == std::vector<int32_t>({3, 6, 1}),
          "tagging: each sentence's words, at most the row's 6, an empty one 1 (got " + Text(tag_lengths) + ")");

    std::vector<cyxwiz::SequenceSample> windows(2);
    windows[0].word_ids = {5, 6, 7, 8, 0, 0};  // the last window of a document, padded with 0
    windows[1].word_ids = {9, 10, 11, 12, 13, 14};
    cyxwiz::SequenceBatcherConfig lm;
    lm.batch_size = 2;
    lm.create_causal_lm_targets = true;
    lm.word_pad_id = 0;
    cyxwiz::SequenceBatcher causal(windows, lm);
    const auto lm_lengths = LengthsOf(causal.GetNextBatch());
    Check(lm_lengths == std::vector<int32_t>({4, 6}),
          "causal LM: each window's tokens before its padding (got " + Text(lm_lengths) + ")");
}

}  // namespace

int main() {
    if (!cyxwiz::test::SelectTestDeviceFromEnvironment()) {
        std::cerr << "the requested device could not be activated\n";
        return 1;
    }
    TestArrowTable();
    TestParquetTable();
    TestSequences();
    if (g_failures > 0) {
        std::cout << g_failures << " failure(s)\n";
        return 1;
    }
    std::cout << "token lengths passed\n";
    return 0;
}
