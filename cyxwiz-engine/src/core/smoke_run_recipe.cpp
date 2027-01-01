#include "smoke_run_recipe.h"

#include "arrow_dataset.h"
#include "data_registry.h"
#include "debug_numerics.h"
#include "graph_training_prep.h"
#include "loss_node_types.h"
#include <arrayfire.h>
#include "sample_transform_history.h"
#include "split_partitioning.h"
#include "training_pass.h"

#include <arrow/api.h>
#include <algorithm>
#include <cmath>
#include <set>

namespace cyxwiz::smoke {

SequenceArrowBatcherBuildResult BuildTokens(TrainingConfiguration& config, int size) {
    auto& data = DataRegistry::Instance();
    auto& roles = config.dataset_roles;
    LaunchBlock block;
    if (!ValidateSuppliedRolePreflight(roles, config, block))
        throw Unavailable(block.error_message.empty() ? block.detail : block.error_message);
    auto table = data.GetArrowDataset(config.dataset_name);
    const auto role = [&](const DatasetSourceRef& part) {
        auto source = part.IsSupplied() ? data.GetArrowDataset(part.dataset_name) : nullptr;
        if (table && part.IsSupplied() && !source)
            throw Unavailable("Load the supplied sequence table " + part.dataset_name + " in memory.");
        return source;
    };
    auto dev = role(roles.dev), test = role(roles.test);
    SequenceArrowBatcherBuildResult built;
    if (table) {
        built = BuildSequenceBatcherFromArrowDataset(table, config, size, dev, test);
    } else {
        const auto source = [&](const DatasetSourceRef& part, const std::shared_ptr<ArrowDataset>& memory) {
            SequenceWindowSource result;
            if (memory) result.table = memory->GetArrowTable();
            else if (part.IsSupplied()) result.file = data.GetParquetBackedDataset(part.dataset_name);
            if (part.IsSupplied() && result.Empty()) throw Unavailable("Missing sequence source " + part.dataset_name);
            return result;
        };
        SequenceWindowSource train;
        train.file = data.GetParquetBackedDataset(config.dataset_name);
        if (train.Empty()) throw Unavailable("Load the prepared sequence dataset before running Smoke.");
        built = BuildSequenceBatcherFromWindowSources(train, config, size, source(roles.dev, dev), source(roles.test, test));
    }
    if (!built.success() || !built.labels || built.id_to_label.empty())
        throw Unavailable(built.error_message.empty() ? "The sequence reader has no label policy." : built.error_message);
    ApplySequenceBatcherBuildResultToTrainingConfig(built, config);
    return built;
}

std::shared_ptr<arrow::Table> ForecastTable(const TrainingConfiguration& config) {
    auto source = DataRegistry::Instance().GetArrowDataset(config.dataset_name);
    auto table = source ? source->GetArrowTable() : nullptr;
    const auto require = [&](const char* name, arrow::Type::type type) {
        const auto column = table ? table->GetColumnByName(name) : nullptr;
        if (!column || column->type()->id() != type || column->null_count())
            throw Unavailable(std::string("Cannot verify chronological windows. Prepare Time Series Split with ") + name + ".");
    };
    require(kSplitPartitionColumn, arrow::Type::INT8);
    require("__target_start_index", arrow::Type::INT64);
    require("__target_end_index", arrow::Type::INT64);
    if (config.dataset_roles.dev.IsSupplied() || config.dataset_roles.test.IsSupplied())
        throw Unavailable("A forecast check requires the original partitioned window table.");
    return table;
}

namespace {
void RecordWindows(nlohmann::json& recipe, const Batch& batch, const arrow::Table& table) {
    const auto column = [&](const char* name, int64_t row) {
        const auto cell = table.GetColumnByName(name)->GetScalar(row);
        if (!cell.ok() || !(*cell)->is_valid) throw Unavailable("Missing forecast window identity.");
        return *cell;
    };
    const auto* span = batch.trace && !batch.trace->steps.empty() && batch.trace->steps.front().name == "Forecast window"
                           ? &batch.trace->steps.front().decisions : nullptr;
    for (size_t i = 0; i < batch.size; ++i) {
        const auto row = batch.row_ids[i];
        if (row < 0 || row >= table.num_rows() ||
            std::static_pointer_cast<arrow::Int8Scalar>(column(kSplitPartitionColumn, row))->value != 0)
            throw Unavailable("The prepared forecast window is outside Train.");
        const auto start = std::static_pointer_cast<arrow::Int64Scalar>(column("__target_start_index", row))->value;
        const auto end = std::static_pointer_cast<arrow::Int64Scalar>(column("__target_end_index", row))->value;
        if (start < 0 || end < start) throw Unavailable("The forecast target has invalid source boundaries.");
        recipe["rows"].push_back({{"row", row}, {"first", start}, {"last", end},
                                  {"range", span && i < span->size() ? span->at(i) : std::string{}}});
    }
}

void RecordRisk(nlohmann::json& recipe, const Batch& batch, size_t train) {
    if (train != batch.size || std::set<int64_t>(batch.row_ids.begin(), batch.row_ids.end()).size() != train)
        throw Unavailable("A Cox check needs every Train row exactly once in one batch.");
    const auto& targets = batch.labels;
    if (targets.Shape() != std::vector<size_t>{train, 2} || targets.GetDataType() != DataType::Float32)
        throw Unavailable("Cox needs one duration and one event flag per Train row.");
    // The entire displayed cohort is bounded to 32 pairs. These are the actual
    // targets before the update. The Cox loss and gradient stay on the device.
    const auto* y = targets.ReadData<float>();
    size_t events = 0, largest = 0;
    for (size_t i = 0; i < train; ++i) {
        const float time = y[2*i], event = y[2*i+1];
        if (!std::isfinite(time) || time < 0 || (event != 0 && event != 1))
            throw Unavailable("Check the duration and binary event columns.");
        size_t count = 0;
        if (event == 1) {
            ++events;
            for (size_t j = 0; j < train; ++j) count += y[2*j] >= time;
            largest = std::max(largest, count);
        }
        recipe["rows"].push_back({{"row", batch.row_ids[i]}, {"time", time}, {"event", event == 1}, {"at_risk", count}});
    }
    recipe["events"] = events;
    const auto reason = DebugLossBatch::CoxIssue(train, events, largest);
    if (!reason.empty()) throw Unavailable(reason + " No informative Cox comparison. C-index is unavailable.");
}

void RecordTokens(nlohmann::json& recipe, const TrainingStepInput& step) {
    const auto& batch = *step.batch;
    const auto& shape = batch.labels.Shape();
    if (batch.HasPair()) throw Unavailable("Preference pairs need the reference model. Use Train.");
    if (shape.size() != 2 || shape[0] != batch.size || !shape[1] || !batch.HasLengths() ||
        batch.lengths.NumElements() != batch.size || batch.lengths.GetDataType() != DataType::Int32 ||
        batch.data.GetDataType() != DataType::Int64 || batch.labels.GetDataType() != DataType::Int64 ||
        batch.data.Shape().size() < 2 || batch.data.Shape()[0] != batch.size || batch.data.Shape()[1] != shape[1])
        throw Unavailable("Cannot verify the token, target and length axes.");
    recipe["ignore"] = step.ignore_index;
    recipe["width"] = shape[1];
    const auto* lengths = batch.lengths.ReadData<int32_t>();
    // Preview the first positions only. Never pull the full logits or a long
    // context to the host. The training loss reads the complete target.
    const size_t width = std::min<size_t>(shape[1], 32);
    auto prefix = [&](const Tensor& tensor) {
        const size_t stride = tensor.Shape().size() == 3 ? tensor.Shape()[2] : 1;
        auto rows = af::moddims(tensor.GetRowMajorFlatArray(), static_cast<dim_t>(shape[1] * stride),
                               static_cast<dim_t>(batch.size));
        af::array first = rows(af::seq(0, static_cast<double>((width-1)*stride), static_cast<double>(stride)), af::span);
        return Tensor::FromRowMajorFlatArray(af::flat(first), {batch.size, width});
    };
    auto words = prefix(batch.data), labels = prefix(batch.labels);
    const auto* x = words.ReadData<int64_t>();
    const auto* y = labels.ReadData<int64_t>();
    for (size_t i = 0; i < batch.size; ++i) {
        if (lengths[i] < 1 || static_cast<size_t>(lengths[i]) > shape[1])
            throw Unavailable("The token length does not fit the padded batch.");
        recipe["rows"].push_back({{"row", batch.row_ids[i]}, {"length", lengths[i]},
            {"input", std::vector<int64_t>(x+i*width, x+(i+1)*width)},
            {"target", std::vector<int64_t>(y+i*width, y+(i+1)*width)}});
    }
}

void RecordFields(nlohmann::json& recipe, const Batch& batch, const TrainingConfiguration& config, IBatcher& source) {
    for (const auto& field : config.fields) {
        if (field.role == FieldRole::Unwired) continue;
        const auto* part = batch.FindField(field.name);
        if (!part || part->values.Shape().empty() || part->values.Shape().front() != batch.size ||
            (field.lengths_padded && !part->HasLengths()))
            throw Unavailable("The batch is missing aligned values or lengths for " + field.name + ".");
    }
    for (auto row : batch.row_ids) {
        auto name = source.SourceSampleName(static_cast<size_t>(row));
        recipe["rows"].push_back({{"row", row}, {"name", name.substr(name.find_last_of("/\\")+1)}});
    }
    for (const auto& field : batch.fields) {
        recipe["fields"].push_back({{"name",field.name}, {"shape",field.values.Shape()}});
        if (!field.HasLengths()) continue;
        if (field.lengths.GetDataType() != DataType::Int32 || field.lengths.NumElements() != batch.size ||
            field.values.Shape().size() < 2)
            throw Unavailable("Invalid lengths for " + field.name + ".");
        const auto* lengths = field.lengths.ReadData<int32_t>();
        for (size_t i = 0; i < batch.size; ++i)
            if (lengths[i] <= 0 || static_cast<size_t>(lengths[i]) > field.values.Shape()[1])
                throw Unavailable("Check the length of " + field.name + " at row " + std::to_string(batch.row_ids[i]) + ".");
        recipe["fields"].back()["lengths"] = std::vector<int32_t>(lengths, lengths+batch.size);
    }
}
} // namespace

void RecordBatch(nlohmann::json& payload, const TrainingConfiguration& config, const TrainingStepInput& step,
                 IBatcher& source, const arrow::Table* windows, size_t train) {
    const auto& batch = *step.batch;
    const bool risk = LossComparesRows(config.loss_type);
    if (!windows && !risk && step.Rows() && !config.HasFields()) return;
    if (!batch.size || batch.size > 32 || batch.row_ids.size() != batch.size ||
        std::any_of(batch.row_ids.begin(),batch.row_ids.end(),[](auto row){return row < 0;}))
        throw Unavailable("Train source row identity is missing or the batch exceeds 32 rows.");
    auto& recipe = payload["recipe"];
    recipe["kind"] = windows ? "Forecast windows" : risk ? "Cox risk set" : config.HasFields() ? "Paired inputs" :
        step.kind == StepKind::Tags ? "Token tags" : "Next token";
    if (windows) RecordWindows(recipe, batch, *windows);
    else if (risk) RecordRisk(recipe, batch, train);
    else if (config.HasFields()) RecordFields(recipe, batch, config, source);
    else RecordTokens(recipe, step);
}
} // namespace cyxwiz::smoke
