// What a graph's Row Filters keep of a loaded set of recordings or pictures,
// by the set's index (media_row_filter.h). The registry gives it to the compiler
// as its row_filter lookup (data_registry_utils.cpp): a host without the registry
// has no index and says so.

#include "media_row_filter_index.h"

#include "arrow_dataset.h"
#include "audio_manifest.h"
#include "count_text.h"
#include "data_registry.h"
#include "filter_condition_sql.h"
#include "graph_compiler_dataset_hooks.h"
#include "image_index_service.h"
#include "path_text.h"
#include "sound_index_service.h"
#include "sql_identifier.h"
#include "sql_transform.h"

#include <arrow/api.h>

#include <algorithm>
#include <cstdint>
#include <deque>
#include <iterator>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace cyxwiz {

namespace {

constexpr const char* kPath = "path";
constexpr const char* kRowNumber = "cyxwiz_row";

template <typename T>
T Value(arrow::Result<T> result) {
    if (!result.ok()) throw std::runtime_error(result.status().ToString());
    return std::move(result).ValueOrDie();
}

std::string WithSlashes(std::string path) {
    std::replace(path.begin(), path.end(), '\\', '/');
    return path;
}

// Every path of the column, in order.
std::vector<std::string> Texts(const arrow::ChunkedArray& column) {
    std::vector<std::string> texts;
    texts.reserve(static_cast<size_t>(column.length()));
    for (const auto& chunk : column.chunks()) {
        const auto& values = dynamic_cast<const arrow::StringArray&>(*chunk);
        for (int64_t i = 0; i < values.length(); ++i) texts.push_back(values.IsNull(i) ? std::string() : values.GetString(i));
    }
    return texts;
}

std::string WithoutPrefix(const std::string& message) {
    constexpr const char* kNode = "FilterRows: ";
    return message.starts_with(kNode) ? message.substr(std::string(kNode).size()) : message;
}

// The first column the condition names that the index does not have.
std::string MissingColumn(const arrow::Schema& schema, const std::string& condition) {
    std::vector<FilterConditionToken> tokens;
    std::string error;
    if (TokenizeFilterCondition(condition, tokens, error))
        for (const FilterConditionToken& token : tokens)
            if (token.kind == FilterConditionTokenKind::Identifier && schema.GetFieldIndex(token.value) < 0) return token.value;
    return {};
}

// `sounds`: the set, when it is one of recordings.
GraphRowFilterResult FilterBy(const std::shared_ptr<arrow::Table>& index, const std::string& folder,
                              const DataRegistry::AudioDatasetEntry* sounds, const std::vector<std::string>& conditions) {
    GraphRowFilterResult result;
    result.steps.resize(conditions.size());
    const auto listed = index->GetColumnByName(kPath);
    if (!listed) throw std::runtime_error("the index has no column 'path'");
    std::vector<std::string> paths = Texts(*listed);
    // A run knows a recording by its path inside the folder, a picture by the
    // one that is listed.
    if (sounds)
        for (std::string& path : paths) path = PathInsideFolder(path, folder);

    // The columns the conditions name, and the row's number.
    std::set<std::string> named;
    std::string select = "SELECT " + QuoteSqlIdentifier(kRowNumber);
    bool wrong = false;
    for (size_t i = 0; i < conditions.size(); ++i) {
        std::string expression, error;
        std::vector<FilterConditionToken> tokens;
        if (conditions[i].empty()) error = "it has no condition: say which rows to keep";
        else if (const std::string missing = MissingColumn(*index->schema(), conditions[i]); !missing.empty())
            error = "the set has no column '" + missing + "'" +
                    (sounds && !sounds->csv_path.empty()
                         ? ". Its labels file gives its columns while it is the file that was loaded: if you changed it, "
                           "select Apply on the Data Input"
                         : std::string());
        else if (!FilterConditionSql(*index->schema(), conditions[i], expression, error, &tokens)) error = WithoutPrefix(error);
        result.steps[i].error = error;
        wrong = wrong || !error.empty();
        if (!error.empty()) continue;
        for (const FilterConditionToken& token : tokens)
            if (token.kind == FilterConditionTokenKind::Identifier) named.insert(token.value);
        select += ", COALESCE(" + expression + ", FALSE)";
    }
    if (wrong) return result;

    std::vector<std::shared_ptr<arrow::Field>> fields;
    std::vector<std::shared_ptr<arrow::ChunkedArray>> columns;
    for (const std::string& name : named) {
        const int at = index->schema()->GetFieldIndex(name);
        fields.push_back(index->schema()->field(at));
        if (name == kPath) {
            arrow::StringBuilder inside;
            for (const std::string& path : paths)
                if (const auto status = inside.Append(sounds ? path : PathInsideFolder(path, folder)); !status.ok())
                    throw std::runtime_error(status.ToString());
            columns.push_back(std::make_shared<arrow::ChunkedArray>(Value(inside.Finish())));
        } else {
            columns.push_back(index->column(at));
        }
    }
    arrow::Int64Builder numbers;
    for (int64_t row = 0; row < index->num_rows(); ++row)
        if (const auto status = numbers.Append(row); !status.ok()) throw std::runtime_error(status.ToString());
    fields.push_back(arrow::field(kRowNumber, arrow::int64(), false));
    columns.push_back(std::make_shared<arrow::ChunkedArray>(Value(numbers.Finish())));

    SqlTransform sql;
    sql.AllowAnyTypes();
    const SqlTransformResult answer =
        sql.Run(select + " FROM files", {{"files", arrow::Table::Make(arrow::schema(fields), columns, index->num_rows())}});
    if (!answer.ok || !answer.table) throw std::runtime_error(answer.error.empty() ? "the query failed" : answer.error);

    // The filter that leaves each row out: the first one that does not keep it.
    constexpr uint32_t kUnusable = UINT32_MAX;           // no filter's doing: it cannot be read, or has no label
    std::vector<uint32_t> left_out_by(paths.size(), 0);  // 0: kept
    if (sounds)
        for (size_t row = 0; row < paths.size(); ++row)
            if (!sounds->manifest->rows[row].Usable()) left_out_by[row] = kUnusable;
    arrow::TableBatchReader batches(*answer.table);
    std::shared_ptr<arrow::RecordBatch> batch;
    while (true) {
        if (const auto status = batches.ReadNext(&batch); !status.ok()) throw std::runtime_error(status.ToString());
        if (!batch) break;
        const auto& row = dynamic_cast<const arrow::Int64Array&>(*batch->column(0));
        for (size_t f = conditions.size(); f-- > 0;) {
            const auto& kept = dynamic_cast<const arrow::BooleanArray&>(*batch->column(static_cast<int>(f) + 1));
            for (int64_t i = 0; i < batch->num_rows(); ++i)
                if (uint32_t& by = left_out_by.at(static_cast<size_t>(row.Value(i))); !kept.Value(i) && by != kUnusable)
                    by = static_cast<uint32_t>(f + 1);
        }
    }
    // A run leaves a file out, not a row: a picture that is listed twice goes
    // with both of its rows.
    if (!sounds) {
        std::unordered_map<std::string_view, uint32_t> left;
        for (size_t row = 0; row < paths.size(); ++row)
            if (left_out_by[row] != 0) left.try_emplace(paths[row], left_out_by[row]);
        if (!left.empty())
            for (size_t row = 0; row < paths.size(); ++row)
                if (left_out_by[row] == 0)
                    if (const auto other = left.find(paths[row]); other != left.end()) left_out_by[row] = other->second;
    }
    const size_t usable = paths.size() - static_cast<size_t>(std::count(left_out_by.begin(), left_out_by.end(), kUnusable));
    size_t reaching = usable;
    for (size_t f = 0; f < conditions.size(); ++f) {
        result.steps[f].read = reaching;
        result.steps[f].left_out =
            static_cast<size_t>(std::count(left_out_by.begin(), left_out_by.end(), static_cast<uint32_t>(f + 1)));
        reaching -= result.steps[f].left_out;
    }
    if (reaching == usable) return result;

    std::unordered_set<std::string> classes, with_rows;
    std::vector<std::string> in_order;
    if (const auto names = index->GetColumnByName("label_name")) {
        const std::vector<std::string> of_row = Texts(*names);
        for (size_t row = 0; row < of_row.size(); ++row) {
            if (of_row[row].empty() || left_out_by[row] == kUnusable) continue;
            if (classes.insert(of_row[row]).second) in_order.push_back(of_row[row]);
            if (left_out_by[row] == 0) with_rows.insert(of_row[row]);
        }
    }
    for (std::string& name : in_order)
        if (!with_rows.contains(name)) result.emptied_classes.push_back(std::move(name));
    std::sort(result.emptied_classes.begin(), result.emptied_classes.end());
    result.left_out.reserve(usable - reaching);
    for (size_t row = 0; row < paths.size(); ++row)
        if (left_out_by[row] != 0 && left_out_by[row] != kUnusable) result.left_out.push_back(std::move(paths[row]));
    return result;
}

// The last answers: a graph is compiled after every edit, and most edits touch
// no filter.
struct Kept {
    std::weak_ptr<arrow::Table> index;
    std::string folder;
    std::vector<std::string> conditions;
    GraphRowFilterResult result;
};
constexpr size_t kKept = 8;

std::string WhyNoIndex(const ImageIndexStatus& status, const char* many) {
    if (status.state == ImageIndexStatus::State::Failed) return "it could not be made: " + status.error;
    if (status.state == ImageIndexStatus::State::Building)
        return CountText(status.done) + " of " + CountText(status.total) + " " + many +
               " are measured so far: compile again when it is done";
    return "it is not made yet: open Data Studio > Explore > Samples to measure the " + std::string(many);
}

}  // namespace

std::string PathInsideFolder(const std::string& path, const std::string& folder) {
    std::string inside = WithSlashes(path);
    std::string root = WithSlashes(folder);
    if (root.empty()) return inside;
    if (root.back() != '/') root += '/';
    return inside.starts_with(root) ? inside.substr(root.size()) : inside;
}

GraphRowFilterResult FilterMediaRows(const std::string& dataset, const std::vector<std::string>& conditions) {
    auto& registry = DataRegistry::Instance();
    const auto pictures = registry.CopyImageDatasetEntry(dataset);
    const auto held = registry.GetArrowDataset(DataRegistry::ImageIndexName(dataset));
    auto index = held ? held->GetArrowTable() : nullptr;
    const auto sounds = pictures ? std::nullopt : registry.CopyAudioDatasetEntry(dataset);
    // One of the recordings that were loaded before is not of these.
    if (!pictures && (!sounds || !sounds->manifest || (index && index->num_rows() != static_cast<int64_t>(sounds->manifest->rows.size()))))
        index = nullptr;
    GraphRowFilterResult result;
    if (!index) {
        result.no_index = pictures ? WhyNoIndex(GetImageIndexStatus(dataset), "pictures")
                                   : WhyNoIndex(GetSoundIndexStatus(dataset), "recordings");
        return result;
    }
    const std::string folder = pictures ? pictures->folder_path : PathText(sounds->folder_path);

    static std::mutex mutex;
    static std::deque<Kept> kept;
    {
        const std::lock_guard<std::mutex> lock(mutex);
        for (const Kept& k : kept)
            if (k.index.lock() == index && k.folder == folder && k.conditions == conditions) return k.result;
    }
    try {
        result = FilterBy(index, folder, sounds ? &*sounds : nullptr, conditions);
    } catch (const std::exception& e) {
        result = {};
        result.steps.resize(conditions.size());
        for (auto& step : result.steps) step.error = std::string("the index cannot be filtered: ") + e.what();
        return result;
    }
    const std::lock_guard<std::mutex> lock(mutex);
    std::erase_if(kept, [](const Kept& k) { return k.index.expired(); });
    if (kept.size() == kKept) kept.pop_back();
    kept.push_front({index, folder, conditions, result});
    return result;
}

std::string PictureWithoutIndex(const std::string& dataset, const std::vector<std::string>& files) {
    const auto held = DataRegistry::Instance().GetArrowDataset(DataRegistry::ImageIndexName(dataset));
    const auto index = held ? held->GetArrowTable() : nullptr;
    const auto listed = index ? index->GetColumnByName(kPath) : nullptr;
    if (!listed) return {};
    const std::vector<std::string> paths = Texts(*listed);
    if (paths == files) return {};
    const std::unordered_set<std::string_view> known(paths.begin(), paths.end());
    const auto missing = std::find_if(files.begin(), files.end(), [&](const std::string& file) { return !known.contains(file); });
    return missing == files.end() ? std::string() : *missing;
}

}  // namespace cyxwiz
