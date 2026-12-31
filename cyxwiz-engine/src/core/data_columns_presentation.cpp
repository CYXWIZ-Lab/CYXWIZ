#include "data_columns_presentation.h"

#include "count_text.h"
#include "dataset_profiler.h"

#include <arrow/type.h>
#include <fmt/format.h>

#include <algorithm>
#include <optional>

namespace cyxwiz::data_columns_view {

namespace {

const char* const kNotUsed = "not used";

std::string CountOfRows(size_t count, size_t rows) {
    if (count == 0) return "0";
    const double share = rows > 0 ? 100.0 * static_cast<double>(count) / static_cast<double>(rows) : 0.0;
    return CountText(count) + (share < 0.1 ? " (under 0.1%)" : fmt::format(" ({:.1f}%)", share));
}

// Of equal names the profile's own order says which is which.
const ProfiledColumn* ProfiledAt(const DatasetProfile* profile, size_t column, const std::string& name) {
    if (!profile || !profile->ok()) return nullptr;
    if (column < profile->columns.size() && profile->columns[column].facts.name == name) return &profile->columns[column];
    return profile->Find(name);
}

void CountValues(ColumnRow& row, const ColumnSample& sample, const DatasetProfile* profile) {
    if (const ProfiledColumn* counted = ProfiledAt(profile, row.column, row.name)) {
        row.distinct = CountText(counted->facts.distinct) + (profile->exact && counted->facts.distinct_exact ? "" : " (about)");
        // Training refuses an empty text as it does an empty cell.
        row.missing = CountOfRows(counted->missing + counted->empty_text, profile->rows);
        return;
    }
    const bool counted = !sample.texts.empty() || !sample.numbers.empty() || sample.Present() == 0;
    const std::string more = sample.AllRows() ? "" : " or more";
    row.distinct = counted ? CountText(sample.facts.distinct) + more : "";
    if (sample.AllRows()) row.missing = CountOfRows(sample.missing, sample.rows);
    else if (sample.missing == 0) row.missing = "none in " + CountText(sample.looked_at) + " rows";
    else row.missing = fmt::format("about {:.1f}%", 100.0 * static_cast<double>(sample.missing) / static_cast<double>(sample.looked_at));
}

std::vector<TypeOption> OptionsOf(const ColumnSample& sample, const std::vector<std::shared_ptr<const TypeOfData>>& types) {
    std::vector<TypeOption> options;
    for (const TypeChoice& choice : TypesOfColumn(sample)) {
        const auto at = std::find(types.begin(), types.end(), choice.type);
        options.push_back({choice.type->id, choice.type->word, choice.guess.reason, choice.guess.warning,
                           static_cast<size_t>(at - types.begin()), options.empty()});
    }
    return options;
}

const std::pair<std::string, std::string>* RoleOf(const ColumnsFacts& facts, const std::string& name) {
    const auto role = std::find_if(facts.kept_out.begin(), facts.kept_out.end(), [&](const auto& r) { return r.first == name; });
    return role == facts.kept_out.end() ? nullptr : &*role;
}

std::string RoleWord(const std::string& id) {
    const auto role = RoleFromId(id);
    return role ? RoleLabel(*role) : id;
}

}  // namespace

SetColumns SetOf(const ColumnsFacts& facts) {
    arrow::FieldVector fields;
    for (const ColumnSample& sample : facts.samples) fields.push_back(arrow::field(sample.name, sample.stored));
    ColumnSettings settings;
    settings.types = facts.types;
    settings.label = facts.label;
    settings.more_targets = facts.more_targets;
    for (const auto& [column, role] : facts.kept_out) settings.kept_out.push_back(column);
    return TableColumns(arrow::Schema(std::move(fields)), settings, &facts.samples);
}

ColumnsView BuildColumnsView(const ColumnsFacts& facts) {
    ColumnsView view;
    const auto types = TypesOfData::Instance().All();
    for (const auto& type : types) view.how_found.emplace_back(type->word, type->how_found);

    const SetColumns set = SetOf(facts);
    view.pins = facts.pins.empty() ? PinsForSet(set) : facts.pins;
    std::vector<std::string> pin_of(set.size());
    for (size_t p = 0; p < view.pins.size(); ++p)
        for (const int column : ColumnsOfPin(view.pins, p, set)) {
            std::string& pins = pin_of[static_cast<size_t>(column)];
            pins += (pins.empty() ? "" : ", ") + view.pins[p].name;
        }

    std::map<std::string, size_t> names;
    for (const SetColumn& column : set) ++names[column.name];
    size_t in_use = 0;
    for (size_t i = 0; i < set.size(); ++i) {
        const ColumnSample& sample = facts.samples[i];
        const SetColumn& column = set[i];
        if (column.name.rfind("__", 0) == 0) continue;  // the run's own, never an input
        ColumnRow row;
        row.column = i;
        row.name = column.name;
        row.options = OptionsOf(sample, types);
        row.chosen = column.known == SetColumn::Known::Chosen;
        const auto option = std::find_if(row.options.begin(), row.options.end(), [&](const TypeOption& o) { return o.id == column.type; });
        if (option != row.options.end()) {
            row.type = *option;
        } else if (!column.type.empty()) {
            const auto type = std::find_if(types.begin(), types.end(), [&](const auto& t) { return t->id == column.type; });
            row.type.id = column.type;
            row.type.word = type != types.end() ? (*type)->word : column.type;
            row.type.reason = "chosen by you";
            row.type.warning = type != types.end() ? "its cells do not look like " + (*type)->word + ": training may refuse them"
                                                   : "nothing loaded adds this type: turn on its plugin, or choose another type";
            row.type.place = static_cast<size_t>(type - types.begin());
            row.options.push_back(row.type);
        }
        if (const auto type = TypesOfData::Instance().Find(column.type)) {
            row.preview = type->preview;
            row.in_the_file = DescribeColumn(*type, sample);
        } else if (!sample.examples.empty()) {
            row.in_the_file = sample.examples.front();
        }
        CountValues(row, sample, facts.profile);

        row.in_use = column.in_use && !column.type.empty();
        row.pin = row.in_use && !pin_of[i].empty() ? pin_of[i] : kNotUsed;
        const auto* role = RoleOf(facts, column.name);
        if (column.label) {
            row.can_turn_off = false;
            row.use_note = "the label, chosen on the Data Input";
        } else if (column.target > 0) {
            row.can_turn_off = false;
            row.use_note = "the loss reads it with the label";
        } else if (column.type.empty()) {
            row.type.reason = row.use_note = NoTypeReason(sample);
        } else if (role && role->second != "ignore") {
            row.use_note = "kept out by its role: " + RoleWord(role->second);
        } else if (!role && !column.in_use) {
            row.use_note = "numbers stored as text are not an input until you turn them on";
        } else if (row.in_use && pin_of[i].empty()) {
            row.use_note = "no pin reads it: match the pins to the data again, or add one";
        }
        if (!row.type.warning.empty() && (row.in_use || column.type.empty())) row.warnings.push_back(row.type.warning);
        if (names[column.name] > 1) {
            row.warnings.push_back("another column has the same name: rename one, or a pin of that name reads the first");
        }
        in_use += row.in_use;
        view.rows.push_back(std::move(row));
    }

    for (const auto& [name, count] : names)
        if (count > 1) view.warnings.push_back(CountText(count) + " columns are named '" + name + "'. Rename them, so each can be told from the others.");
    if (const std::string problem = PinsProblem(view.pins); !problem.empty()) view.warnings.push_back(problem);
    for (std::string& problem : WiredPinProblems(view.pins, set, facts.wired)) view.warnings.push_back(std::move(problem));
    view.summary = CountText(in_use) + " of " + CountText(view.rows.size()) + (view.rows.size() == 1 ? " column" : " columns") + " in use, " +
                   CountText(view.pins.size()) + (view.pins.size() == 1 ? " pin" : " pins");
    return view;
}

// The row's column alone, as SetOf gives it: the guess is not made again for
// every other one.
static SetColumn ColumnOf(const ColumnsFacts& facts, const ColumnRow& row) {
    ColumnsFacts one;
    one.samples = {facts.samples[row.column]};
    one.types = facts.types;
    one.kept_out = facts.kept_out;
    if (!row.can_turn_off) {
        one.label = facts.label;
        one.more_targets = facts.more_targets;
    }
    return SetOf(one).front();
}

void SetUse(ColumnsFacts& facts, const ColumnRow& row, bool in_use) {
    if (!row.can_turn_off || row.in_use == in_use) return;
    std::erase_if(facts.kept_out, [&](const auto& role) { return role.first == row.name; });
    if (!in_use) facts.kept_out.emplace_back(row.name, "ignore");
    else if (!ColumnOf(facts, row).in_use && !row.type.id.empty()) facts.types[row.name] = row.type.id;
}

void SetType(ColumnsFacts& facts, const ColumnRow& row, const std::string& type) {
    const bool was_in_use = row.in_use;
    facts.types.erase(row.name);
    const SetColumn found = ColumnOf(facts, row);
    if (found.type != type || found.in_use != was_in_use) facts.types[row.name] = type;
}

}  // namespace cyxwiz::data_columns_view
