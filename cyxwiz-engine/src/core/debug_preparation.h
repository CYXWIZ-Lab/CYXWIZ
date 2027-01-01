#pragma once

#include "split_vocabulary_audit.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace arrow { class Table; }
namespace cyxwiz {
class IBatcher;
struct TrainingConfiguration;
class StudioLiveDebug;
struct DebugSampleRequest;
struct PreparedStepResult;
struct DebugTraceRecord;

// Bounded, run-owned evidence. Only numeric model features are retained.
// The table, file paths, text, labels and row identifiers never enter the recording.
namespace debug_prep {
constexpr size_t kColumns = 128, kRows = 2048, kCells = 8192, kBins = 40, kEvents = 64;
struct Stage {
    int node = -1;
    std::string name, status;
    int64_t rows = -1;
    double seconds = -1;
};
struct Column {
    std::string name;
    bool normalized = false;
    double mean = 0, deviation = 1;
    bool observed_fill = false;
    double fill = 0;
    size_t missing = 0, contributors = 0;
    double low = 0, high = 0;
    std::vector<int> bins;
    double Scale() const { return 1.0 / deviation; }
    double Offset() const { return -mean / deviation; }
};
struct Row {
    int part = -1; // 0 Train, 1 Validation, 2 Test, -1 excluded or unknown
    std::vector<double> values; // prepared values, before Normalize
    std::vector<bool> missing; // null in the original feature
};
// Model-space fill, captured once from the actual training reader. It contains
// no file path or row identifiers and is independent of the row preview window.
struct TrainingReference {
    static constexpr size_t kRows = 512, kWidth = 8192;
    size_t used = 0, available = 0;
    std::vector<float> means;
    bool Valid() const;
};
struct History {
    TrainingReference reference;
    std::string origin, reason, strategy;
    int source = -1, split = -1, fill = -1, loader = -1, normalize = -1;
    size_t first = 0, selected = 0, total = 0, width = 0;
    size_t train = 0, validation = 0, test = 0, fitted = 0;
    bool mapped = false, whole = false;
    std::vector<Stage> stages;
    std::vector<Column> columns;
    std::vector<Row> rows;
    sample_trace::VocabularyAudit vocabulary;
    bool column_measured = false;
    bool Valid() const;
    const Row* At(size_t index) const;
    std::vector<size_t> Filter(int part) const;
};
const char* Part(int part);
void BindTraining(StudioLiveDebug& live, const DebugSampleRequest& graph, const std::string& input, uint64_t revision);
void CaptureReference(History& history, const TrainingConfiguration& config, IBatcher* train,
                      IBatcher* validation, const std::function<bool()>& stop = {});
void ObserveSteps(History& h, const PreparedStepResult& step, const DebugSampleRequest& request);
void CaptureTable(History& h, const DebugSampleRequest& request, const TrainingConfiguration& config,
                  const std::shared_ptr<arrow::Table>& raw, const std::shared_ptr<arrow::Table>& prepared,
                  IBatcher& train, IBatcher& validation, IBatcher& test);
bool Save(const History& h, const std::string& run, uint64_t graph, bool training = false);
std::shared_ptr<History> Load(const std::string& run, uint64_t graph, bool training = false);
} // namespace debug_prep
} // namespace cyxwiz
