#include "debug_preparation.h"
#include "debug_sample_source.h"
#include "debug_run_paths.h"
#include "dataset_batcher.h"
#include "sample_trace_sources.h"
#include "text_token_metadata.h"
#include "atomic_json_file.h"

#include <arrow/api.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>

namespace cyxwiz::debug_prep {
namespace {
constexpr size_t kFileLimit = 2 * 1024 * 1024;
using Json = nlohmann::json;
using Table = std::shared_ptr<arrow::Table>;

std::filesystem::path File(const std::string& id, bool training) {
    if (id.empty() || id.size() > 180 || id == "." || id == ".." ||
        id.find_first_not_of("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ._-") != std::string::npos)
        return {};
    const auto root = GetDebugRunStoreRoot();
    if (root.empty()) return {};
    return training ? root / id / "layers" / "preparation.json" : root / id / "preparation.json";
}

const gui::MLNode* Find(const DebugSampleRequest& request, int id) {
    if (request.nodes)
        for (const auto& n : *request.nodes)
            if (n.id == id) return &n;
    return nullptr;
}

// Only proven row-preserving paths may use source ordinals. Same-size SQL,
// joins, sorting and externally supplied partitions are not such a proof.
bool BindPath(History& h, const DebugSampleRequest& request, const TrainingConfiguration& config) {
    if (!request.nodes || !request.links || h.source < 0) return false;
    if (config.dataset_roles.dev.IsSupplied() || config.dataset_roles.test.IsSupplied()) return false;
    int tail = h.source;
    if (h.split >= 0) {
        int feeder = -1;
        for (const auto& edge : *request.links) {
            if (edge.to_node != h.split) continue;
            if (feeder != -1) return false;
            feeder = edge.from_node;
        }
        if (feeder != h.source) {
            const auto* n = Find(request, feeder);
            if (!n || n->type != gui::NodeType::FillMissingValues) return false;
            int inputs = 0;
            for (const auto& edge : *request.links) {
                if (edge.to_node != feeder) continue;
                if (edge.from_node != h.source || ++inputs > 1) return false;
            }
            if (inputs != 1) return false;
            h.fill = feeder;
            const auto strategy = n->parameters.find("strategy");
            h.strategy = strategy == n->parameters.end() ? "mean" : strategy->second;
        }
        tail = h.split;
    } else if (config.training_data_needs_pipeline_run)
        return false;
    for (const auto& edge : *request.links) {
        if (edge.from_node != tail) continue;
        const auto* node = Find(request, edge.to_node);
        if (!node || node->type != gui::NodeType::DataLoader) continue;
        if (h.loader >= 0 && h.loader != node->id) {
            h.loader = -1;
            break;
        }
        h.loader = node->id;
    }
    return true;
}

template <class T>
double Numeric(const std::shared_ptr<arrow::Scalar>& s) {
    return static_cast<double>(static_cast<const T&>(*s).value);
}

bool Read(const std::shared_ptr<arrow::ChunkedArray>& column, size_t row, double& number, bool& missing) {
    const auto result = column->GetScalar(static_cast<int64_t>(row));
    if (!result.ok()) return false;
    const auto& s = *result;
    missing = !s->is_valid;
    if (missing) return true;
    switch (s->type->id()) {
    case arrow::Type::DOUBLE:
        number = Numeric<arrow::DoubleScalar>(s);
        break;
    case arrow::Type::FLOAT:
        number = Numeric<arrow::FloatScalar>(s);
        break;
    case arrow::Type::INT8:
        number = Numeric<arrow::Int8Scalar>(s);
        break;
    case arrow::Type::INT16:
        number = Numeric<arrow::Int16Scalar>(s);
        break;
    case arrow::Type::INT32:
        number = Numeric<arrow::Int32Scalar>(s);
        break;
    case arrow::Type::INT64:
        number = Numeric<arrow::Int64Scalar>(s);
        break;
    case arrow::Type::UINT8:
        number = Numeric<arrow::UInt8Scalar>(s);
        break;
    case arrow::Type::UINT16:
        number = Numeric<arrow::UInt16Scalar>(s);
        break;
    case arrow::Type::UINT32:
        number = Numeric<arrow::UInt32Scalar>(s);
        break;
    case arrow::Type::UINT64:
        number = Numeric<arrow::UInt64Scalar>(s);
        break;
    default:
        return false;
    }
    missing = std::isnan(number);
    return !std::isinf(number);
}

void Distribution(Column& c, const std::vector<Row>& rows, size_t j) {
    std::vector<double> train;
    for (const auto& row : rows) {
        if (row.missing[j]) {
            if (!c.observed_fill) {
                c.observed_fill = true;
                c.fill = row.values[j];
            }
            if (row.part == 0) ++c.missing;
        } else if (row.part == 0)
            train.push_back(row.values[j]);
    }
    c.contributors = train.size();
    if (train.empty()) return;
    const auto bounds = std::minmax_element(train.begin(), train.end());
    c.low = *bounds.first;
    c.high = *bounds.second;
    c.bins.resize(kBins);
    for (double x : train) {
        const double t = c.high == c.low ? 0.5 : (x - c.low) / (c.high - c.low);
        ++c.bins[std::min(kBins - 1, size_t(t * kBins))];
    }
}
} // namespace

const char* Part(int part) {
    return part == 0 ? "Train" : part == 1 ? "Validation" : part == 2 ? "Test" : "Unassigned";
}

const Row* History::At(size_t index) const {
    return index >= first && index - first < rows.size() ? &rows[index - first] : nullptr;
}

std::vector<size_t> History::Filter(int part) const {
    std::vector<size_t> indices;
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        if (part == -1 || part == r.part ||
            (part == 3 && std::find(r.missing.begin(), r.missing.end(), true) != r.missing.end()))
            indices.push_back(first + i);
    }
    return indices;
}

bool TrainingReference::Valid() const {
    return used > 0 && used <= kRows && used <= available && !means.empty() && means.size() <= kWidth &&
           std::all_of(means.begin(), means.end(), [](float v) { return std::isfinite(v); });
}

bool History::Valid() const {
    if (!vocabulary.Valid() || columns.size() > kColumns || rows.size() > kRows || stages.size() > kEvents ||
        rows.size() * columns.size() > kCells || first > total || rows.size() > total - first ||
        (!rows.empty() && (!At(selected) || columns.empty() || !mapped)))
        return false;
    for (const auto& c : columns) {
        if (c.name.empty() || c.name.size() > 512 || (!c.bins.empty() && c.bins.size() != kBins) ||
            !std::isfinite(c.mean) || !std::isfinite(c.deviation) || c.deviation <= 0 ||
            std::any_of(c.bins.begin(), c.bins.end(), [](int n) { return n < 0 || n > int(kRows); }))
            return false;
    }
    for (const auto& r : rows) {
        if (r.part < -1 || r.part > 2 || r.values.size() != columns.size() || r.missing.size() != columns.size())
            return false;
        for (double v : r.values)
            if (!std::isfinite(v)) return false;
    }
    return true;
}

void ObserveSteps(History& h, const PreparedStepResult& step, const DebugSampleRequest& request) {
    h.origin = step.cancelled   ? "Canceled"
               : !step.ok       ? "Failed"
               : step.from_disk ? "Cache hit"
               : step.ran       ? "Prepared"
                                : "Direct input";
    std::vector<std::pair<uint64_t, Stage>> ordered;
    for (const auto& [id, fact] : step.observations) {
        const auto* n = Find(request, id);
        if (!n || (fact.finished_at.empty() && fact.error.empty())) continue;
        ordered.emplace_back(fact.completion_id,
                             Stage{id, n->name, fact.error.empty() ? "Completed" : "Failed", fact.rows, fact.seconds});
    }
    std::stable_sort(ordered.begin(), ordered.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    for (auto& item : ordered)
        h.stages.push_back(std::move(item.second));
    if (h.stages.size() > kEvents) h.stages.erase(h.stages.begin(), h.stages.end() - kEvents);
}

void CaptureTable(History& h, const DebugSampleRequest& request, const TrainingConfiguration& config, const Table& raw,
                  const Table& prepared, IBatcher& train, IBatcher& validation, IBatcher& test) {
    h.source = config.data_source_node_id;
    h.split = config.has_data_split ? config.data_split_node_id : -1;
    h.selected = request.index;
    const auto& norm = config.preprocessing;
    if (norm.has_normalization) h.normalize = norm.norm_node_id;
    h.fitted = norm.norm_measured_samples;
    h.column_measured = norm.norm_measured && norm.norm_per_column;
    if (prepared) h.vocabulary = sample_trace::ReadVocabularyAudit(*prepared->schema(), prepared->num_rows());
    const auto* a = dynamic_cast<const ArrowDatasetBatcher*>(sample_trace::Prepared(&train));
    const auto* b = dynamic_cast<const ArrowDatasetBatcher*>(sample_trace::Prepared(&validation));
    const auto* c = dynamic_cast<const ArrowDatasetBatcher*>(sample_trace::Prepared(&test));
    if (!a || !b || !c || !a->SharesSource(*b) || !a->SharesSource(*c)) {
        h.reason = "The partitions do not share one in-memory source.";
        return;
    }
    h.train = a->PartitionRowCount();
    h.validation = b->PartitionRowCount();
    h.test = c->PartitionRowCount();
    h.total = prepared ? static_cast<size_t>(prepared->num_rows()) : 0;
    if (config.preprocessing_domain == PreprocessingDomain::Text || !raw || !prepared || h.selected >= h.total ||
        raw->num_rows() != prepared->num_rows() || !BindPath(h, request, config)) {
        h.reason = "No verified one-to-one path from the source to this prepared row.";
        return;
    }
    const auto names = train.FeatureColumnNames();
    h.width = names.size();
    if (!h.width) {
        h.reason = "No named numeric model inputs were recorded.";
        return;
    }
    const size_t width = std::min(kColumns, h.width);
    // SourceSamplePart performs a linear lookup. Bound that fallback for
    // legacy sources without an explicit partition column.
    const auto roles = prepared->GetColumnByName("__partition__");
    const size_t lookups = roles ? kRows : std::max<size_t>(1, 8000000 / h.total);
    const size_t count = std::min({kRows, kCells / width, h.total, lookups});
    h.first = std::min(h.selected > count / 2 ? h.selected - count / 2 : 0, h.total - count);
    std::vector<Row> rows(count);
    for (size_t i = 0; i < count; ++i) {
        const auto index = h.first + i;
        auto& row = rows[i];
        if (roles) {
            double v = -1;
            bool absent = false;
            if (Read(roles, index, v, absent) && !absent && (v == 0 || v == 1 || v == 2)) row.part = int(v);
            continue;
        }
        for (auto* batcher : {&train, &validation, &test}) {
            if (const auto part = batcher->SourceSamplePart(index)) {
                row.part = *part == BatcherPhase::Train ? 0 : *part == BatcherPhase::Val ? 1 : 2;
                break;
            }
        }
    }
    std::vector<Column> columns;
    for (size_t j = 0; j < width; ++j) {
        if (request.stop && request.stop()) {
            h.reason = "Row capture canceled.";
            return;
        }
        auto before = raw->GetColumnByName(names[j]);
        auto after = prepared->GetColumnByName(names[j]);
        if (!before || !after || names[j].empty() || names[j].size() > 512) {
            h.reason = "A model feature could not be matched to its input column.";
            return;
        }
        Column field;
        field.name = names[j];
        if (norm.has_normalization && (norm.norm_statistics == "same" || norm.norm_measured)) {
            if (norm.norm_per_column && j < norm.norm_channel_mean.size() && j < norm.norm_channel_std.size() &&
                j < norm.norm_channel_names.size() && norm.norm_channel_names[j] == names[j]) {
                field.mean = norm.norm_channel_mean[j];
                field.deviation = norm.norm_channel_std[j];
                field.normalized = field.deviation > 0;
            } else if (!norm.norm_per_column && !norm.norm_per_channel) {
                field.mean = norm.norm_mean;
                field.deviation = norm.norm_std;
                field.normalized = field.deviation > 0;
            }
        }
        for (size_t i = 0; i < count; ++i) {
            double x = 0, y = 0;
            bool missing = false, empty = false;
            if (!Read(before, h.first + i, x, missing) || !Read(after, h.first + i, y, empty) || empty ||
                (missing && h.fill < 0) || (!missing && x != y)) {
                h.reason = "Feature values changed outside a verified fill. Row history was withheld.";
                return;
            }
            rows[i].values.push_back(y);
            rows[i].missing.push_back(missing);
        }
        Distribution(field, rows, j);
        columns.push_back(std::move(field));
    }
    h.whole = count == h.total;
    h.mapped = true;
    h.columns = std::move(columns);
    h.rows = std::move(rows);
}

// A separate local attachment keeps example values out of trace exports.
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(Stage, node, name, status, rows, seconds)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(Column, name, normalized, mean, deviation, observed_fill, fill, missing,
                                   contributors, low, high, bins)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(Row, part, values, missing)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(History, origin, reason, strategy, source, split, fill, loader, normalize, first,
                                   selected, total, width, train, validation, test, fitted, mapped, whole, stages,
                                   columns, rows)

bool Save(const History& h, const std::string& run, uint64_t graph, bool training) {
    try {
        const auto file = File(run, training);
        if (file.empty() || !h.Valid() || h.origin.empty()) return false;
        Json doc{{"version", 1}, {"run", run}, {"graph", graph}, {"history", h}};
        // Optional v1 evidence. Existing recordings retain the original history.
        if (h.column_measured) doc["history"]["column_measured"] = true;
        if (h.vocabulary.Available())
            doc["history"]["vocabulary_fit_v1"] = sample_trace::EncodeVocabularyAudit(h.vocabulary);
        if (h.reference.Valid()) {
            doc["history"]["training_reference_v1"] = {
                {"used", h.reference.used}, {"available", h.reference.available}, {"means", h.reference.means}};
            if (doc.dump(2).size() + 2 > kFileLimit) doc["history"].erase("training_reference_v1");
        }
        if (doc.dump(2).size() + 2 > kFileLimit) return false;
        std::filesystem::create_directories(file.parent_path());
        return WriteJsonFileAtomically(file, doc);
    } catch (const std::exception&) {
        return false;
    }
}

std::shared_ptr<History> Load(const std::string& run, uint64_t graph, bool training) {
    try {
        const auto file = File(run, training);
        std::error_code ec;
        if (file.empty() || std::filesystem::file_size(file, ec) > kFileLimit || ec) return {};
        std::ifstream in(file, std::ios::binary);
        const auto json = Json::parse(in);
        if (json.at("version") != 1 || json.at("run") != run || json.at("graph") != graph) return {};
        const auto& recorded = json.at("history");
        auto h = std::make_shared<History>(recorded.get<History>());
        if (recorded.contains("column_measured") && recorded.at("column_measured").is_boolean())
            h->column_measured = recorded.at("column_measured").get<bool>();
        if (const auto fit = recorded.find("vocabulary_fit_v1"); fit != recorded.end() && fit->is_string())
            h->vocabulary = sample_trace::DecodeVocabularyAudit(fit->get_ref<const std::string&>());
        // A missing or damaged optional reference must not invalidate other evidence.
        if (const auto r = recorded.find("training_reference_v1"); r != recorded.end() && r->is_object()) {
            try {
                const auto& means = r->at("means");
                if (means.is_array() && means.size() <= TrainingReference::kWidth &&
                    r->at("used").is_number_unsigned() && r->at("available").is_number_unsigned()) {
                    TrainingReference ref{r->at("used").get<size_t>(), r->at("available").get<size_t>(),
                                          means.get<std::vector<float>>()};
                    if (ref.Valid()) h->reference = std::move(ref);
                }
            } catch (const Json::exception&) {}
        }
        return h->Valid() ? h : nullptr;
    } catch (const std::exception&) {
        return {};
    }
}
} // namespace cyxwiz::debug_prep
