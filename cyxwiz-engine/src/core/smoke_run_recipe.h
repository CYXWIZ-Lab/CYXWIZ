#pragma once

#include "sequence_arrow_batcher.h"
#include <nlohmann/json_fwd.hpp>
#include <stdexcept>

namespace arrow { class Table; }
namespace cyxwiz {
struct TrainingStepInput;
namespace smoke {
struct Unavailable : std::runtime_error { using std::runtime_error::runtime_error; };

SequenceArrowBatcherBuildResult BuildTokens(TrainingConfiguration& config, int size);
std::shared_ptr<arrow::Table> ForecastTable(const TrainingConfiguration& config);
void RecordBatch(nlohmann::json& payload, const TrainingConfiguration& config, const TrainingStepInput& step,
                 IBatcher& source, const arrow::Table* windows, size_t train);
} // namespace smoke
} // namespace cyxwiz
