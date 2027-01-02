#include "dashboard_samples.h"

#include "../count_text.h"
#include "../data_registry.h"
#include "../path_text.h"
#include "../project_data_path.h"

#include <arrow/api.h>

#include <algorithm>
#include <map>
#include <string_view>

namespace cyxwiz::dashboard {

namespace {

constexpr size_t kMostWords = 2000;    // bytes of a text drawn
constexpr size_t kMostValue = 200;     // of a value among others
constexpr size_t kMostValues = 24;     // columns of a row's values

std::string Quoted(const std::string& name) {
    std::string q = "\"";
    for (const char c : name) q += c == '"' ? std::string("\"\"") : std::string(1, c);
    return q + "\"";
}

// `text` cut after at most `most` bytes, between two characters.
std::string Cut(std::string text, size_t most) {
    if (text.size() <= most) return text;
    while (most > 0 && (static_cast<unsigned char>(text[most]) & 0xC0) == 0x80) --most;
    text.resize(most);
    return text + "...";
}

std::string CellText(const arrow::ChunkedArray& column, int64_t row) {
    const auto cell = column.GetScalar(row);
    return cell.ok() && (*cell)->is_valid ? (*cell)->ToString() : std::string();
}

// \\server\share\...: a file another computer has. Windows takes either slash.
bool OnAnotherComputer(std::string_view path) {
    const auto slash = [](char c) { return c == '\\' || c == '/'; };
    return path.size() > 1 && slash(path[0]) && slash(path[1]);
}

// A picked value keeps the rows that have it: a class, a category, a group.
bool Picks(const ColumnContract* column) {
    if (!column) return false;
    return column->role == ColumnRole::Category || column->role == ColumnRole::Group ||
           (column->role == ColumnRole::Target && column->type != "float");
}

void SetFile(Sample& sample, const std::string& cell, const SampleFiles& files) {
    if (cell.empty()) {
        sample.problem = "This row names no file.";
        return;
    }
    const std::filesystem::path named = PathFromText(cell), file = PathFromText(files.folder) / named;
    sample.name = PathText(file.filename());
    sample.path = PathText(file);
    if (!files.loaded_set && OnAnotherComputer(cell) && !OnAnotherComputer(files.folder))
        sample.problem = "The file is on another computer (" + cell + "): it is not opened from there only to be shown.";
    else if (files.folder.empty() && !files.loaded_set && !named.is_absolute())
        sample.problem = "'" + cell + "' has no folder: give the folder of the files in the widget's settings.";
}

}  // namespace

std::string SetOfIndex(const std::string& table) {
    static const std::string ending = DataRegistry::ImageIndexName({});
    if (table.size() <= ending.size() || !table.ends_with(ending)) return {};
    std::string set = table.substr(0, table.size() - ending.size());
    const auto& registry = DataRegistry::Instance();
    return registry.IsImageDataset(set) || registry.IsAudioDataset(set) ? set : std::string();
}

void SetRolesOfIndex(DatasetContract& contract) {
    // sound_index.h and image_index.h write these.
    static const std::map<std::string_view, ColumnRole> roles = {
        {"path", ColumnRole::FilePath},      {"file", ColumnRole::Id},          {"label", ColumnRole::Id},
        {"label_name", ColumnRole::Target},  {"seconds", ColumnRole::Numeric},  {"sample_rate", ColumnRole::Numeric},
        {"channels", ColumnRole::Numeric},   {"level_db", ColumnRole::Numeric}, {"peak_db", ColumnRole::Numeric},
        {"silence", ColumnRole::Numeric},    {"clipped", ColumnRole::Numeric},  {"bytes", ColumnRole::Numeric},
        {"width", ColumnRole::Numeric},      {"height", ColumnRole::Numeric},   {"readable", ColumnRole::Category},
        {"text", ColumnRole::Text},          {"found", ColumnRole::Category},     {"verdict", ColumnRole::Category},
        {"copy_of", ColumnRole::Ignore},     {"duplicate_of", ColumnRole::Ignore}};
    const bool has_target = contract.Target().has_value();
    for (ColumnContract& column : contract.columns) {
        const auto role = roles.find(column.name);
        if (role == roles.end() || column.source != RoleSource::Inferred || (role->second == ColumnRole::Target && has_target)) continue;
        column.role = role->second;
        column.reason = "a column of the set's index";
    }
}

ColumnLooks LookAtColumns(const std::string& table, const DatasetProfile& profile, const std::string& folder, const QueryRunner& run) {
    ColumnLooks looks;
    std::string select;
    size_t columns = 0;
    for (const ProfiledColumn& column : profile.columns) {
        if (column.facts.type != ColumnFacts::Type::Text || column.facts.non_null == 0) continue;
        select += (select.empty() ? "" : ", ") + Quoted(column.facts.name);
        if (++columns == kLookColumns) break;
    }
    if (select.empty()) return looks;
    QueryRequest request;
    request.inputs = {table};
    request.label = "Looking at the columns";
    request.cache = true;
    request.sql = "SELECT " + select + " FROM " + Quoted(table) + " USING SAMPLE reservoir(" + std::to_string(kLookRows) + " ROWS) REPEATABLE (42)";
    const QueryResult result = run(request);
    if (!result.ok || !result.table) return looks;
    ColumnSampleOptions options;
    options.folder = folder;
    options.rows_in_all = profile.rows;
    for (const ColumnSample& sample : SampleColumns(*result.table, options)) {
        const std::vector<TypeChoice> types = TypesOfColumn(sample);
        if (!types.empty()) looks.push_back({sample.name, types.front().type->preview, types.front().guess.warning});
    }
    return looks;
}

SampleFiles FilesOf(const SamplesSpec& samples, const std::string& table, const std::string& source, const std::string& project_root) {
    SampleFiles files;
    files.loaded_set = !SetOfIndex(table).empty();
    if (!samples.folder.empty()) files.folder = ResolveProjectDataPath(samples.folder, project_root);
    else if (!files.loaded_set && !source.empty())
        files.folder = PathText(PathFromText(ResolveProjectDataPath(source, project_root)).parent_path());
    return files;
}

SamplePage SamplesOf(const SamplesSpec& spec, const arrow::Table& rows, TypeOfData::Preview preview, const DatasetContract& contract,
                     const SampleFiles& files) {
    SamplePage page;
    if (rows.num_rows() == 0) return page;
    const auto matching = rows.GetColumnByName(kSamplesMatching);
    if (matching)
        if (const auto count = matching->GetScalar(0); count.ok() && (*count)->is_valid)
            if (const auto number = (*count)->CastTo(arrow::int64()); number.ok())
                page.matching = std::static_pointer_cast<arrow::Int64Scalar>(*number)->value;
    const auto shown = spec.show.empty() ? nullptr : rows.GetColumnByName(spec.show);
    const bool shows_files = preview == TypeOfData::Preview::Picture || preview == TypeOfData::Preview::Sound;
    page.samples.resize(static_cast<size_t>(rows.num_rows()));
    for (int64_t row = 0; row < rows.num_rows(); ++row) {
        Sample& sample = page.samples[static_cast<size_t>(row)];
        for (const std::string& title : spec.titles) {
            const auto column = rows.GetColumnByName(title);
            std::string text = column ? CellText(*column, row) : std::string();
            if (text.empty()) continue;
            const bool picks = text.size() <= kMostValue && Picks(contract.Find(title));
            sample.titles.push_back({title, Cut(std::move(text), kMostValue), picks});
        }
        if (shown) {
            const std::string cell = CellText(*shown, row);
            if (shows_files) SetFile(sample, cell, files);
            else sample.words = Cut(cell, kMostWords);
            continue;
        }
        for (int c = 0; c < rows.num_columns() && sample.values.size() < kMostValues; ++c) {
            const std::string& name = rows.field(c)->name();
            if (name == kSamplesMatching || std::find(spec.titles.begin(), spec.titles.end(), name) != spec.titles.end()) continue;
            sample.values.push_back({name, Cut(CellText(*rows.column(c), row), kMostValue)});
        }
    }
    return page;
}

int PagesOf(const SamplesSpec& spec, int64_t matching) {
    const int64_t per_page = std::max(1, spec.per_page);
    return static_cast<int>(std::clamp<int64_t>((matching + per_page - 1) / per_page, 1, INT32_MAX));
}

std::string PageText(const SamplesSpec& spec, int64_t matching, size_t shown) {
    if (shown == 0) return "none";
    const uint64_t before = static_cast<uint64_t>(std::max(0, spec.page)) * static_cast<uint64_t>(std::max(1, spec.per_page));
    const std::string first = CountText(before + 1), last = CountText(before + shown);
    return (shown == 1 ? first : first + " to " + last) + " of " + CountText(static_cast<uint64_t>(matching));
}

std::string TitleText(const Sample& sample) {
    std::string text;
    for (const Sample::Value& value : sample.titles) text += (text.empty() ? "" : ", ") + value.text;
    return text.empty() ? sample.name : text;
}

bool IsPicked(const FilterState& filters, const std::string& widget_id, const Sample::Value& value) {
    return std::any_of(filters.predicates.begin(), filters.predicates.end(), [&](const FilterPredicate& p) {
        return p.source_widget == widget_id && p.field == value.column && p.op == FilterPredicate::Op::In && p.values.size() == 1 &&
               p.values.front() == value.text;
    });
}

void PickValue(FilterState& filters, const std::string& widget_id, const Sample::Value& value) {
    FilterPredicate picked;
    picked.field = value.column;
    picked.source_widget = widget_id;
    if (!IsPicked(filters, widget_id, value)) picked.values = {value.text};
    filters.Set(std::move(picked));  // no values: the filter goes
}

}  // namespace cyxwiz::dashboard
