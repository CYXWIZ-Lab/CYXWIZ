#include "data_columns_presentation.h"

#include "audio_clip_mode.h"
#include "count_text.h"
#include "dataset_profiler.h"
#include "label_column_resolver.h"
#include "split_partitioning.h"

#include <arrow/api.h>
#include <fmt/format.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <span>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace cyxwiz::data_columns_view {

namespace {

using Types = std::vector<std::shared_ptr<const TypeOfData>>;
using FirstOfName = std::unordered_map<std::string_view, size_t>;

const char* const kDrawnBy = "the Data Loader draws the rows by it: change its Weight column there";
const char* const kNoName = "the column has no name to choose it by: give it one in the file first";
const char* const kStoredAsText = "numbers stored as text are not an input until you turn them on";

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

void CountValues(ColumnLook& look, const ColumnSample& sample) {
    const bool counted = !sample.texts.empty() || !sample.numbers.empty() || sample.Present() == 0;
    look.distinct = counted ? CountText(sample.facts.distinct) + (sample.AllRows() ? "" : " or more") : "";
    if (sample.AllRows()) look.missing = CountOfRows(sample.missing, sample.rows);
    else if (sample.missing == 0) look.missing = "none in " + CountText(sample.looked_at) + " rows";
    else look.missing = fmt::format("about {:.1f}%", 100.0 * static_cast<double>(sample.missing) / static_cast<double>(sample.looked_at));
}

std::vector<TypeOption> OptionsOf(const ColumnSample& sample, const Types& types) {
    std::vector<TypeOption> options;
    for (const TypeChoice& choice : TypesOfColumn(sample)) {
        const auto at = std::find(types.begin(), types.end(), choice.type);
        options.push_back({choice.type->id, choice.type->word, choice.guess.reason, choice.guess.warning,
                           DescribeColumn(*choice.type, sample), static_cast<size_t>(at - types.begin()), options.empty()});
    }
    return options;
}

const std::string* Role(const SavedColumns& saved, const std::string& column) {
    const auto role = saved.roles.find(column);
    return role == saved.roles.end() ? nullptr : &role->second;
}

struct RoleOfUse {
    ColumnUse use;
    const char* id;
};
constexpr RoleOfUse kKeepingRoles[] = {{ColumnUse::Group, "group"}, {ColumnUse::Weight, "weight"}, {ColumnUse::Id, "id"}, {ColumnUse::Off, "ignore"}};

ColumnUse UseOfRole(const std::string* role) {
    for (const RoleOfUse& keeping : kKeepingRoles)
        if (role && *role == keeping.id) return keeping.use;
    return ColumnUse::Input;
}

const char* UseWord(ColumnUse use) {
    switch (use) {
        case ColumnUse::Input: return "Input";
        case ColumnUse::Label: return "Label";
        case ColumnUse::Event: return "Event";
        case ColumnUse::Group: return "Group";
        case ColumnUse::Weight: return "Weight";
        case ColumnUse::Id: return "ID";
        case ColumnUse::Off: return "Not used";
    }
    return "";
}

ColumnSettings SettingsOf(const ColumnsFacts& facts) {
    ColumnSettings settings;
    settings.types = facts.saved.types;
    settings.label = facts.saved.label;
    if (facts.more_targets) settings.more_targets = *facts.more_targets;
    else if (!facts.saved.event.empty()) settings.more_targets = {facts.saved.event};
    for (const auto& [column, role] : facts.saved.roles)
        if (UseOfRole(&role) != ColumnUse::Input) settings.kept_out.push_back(column);
    if (!facts.weight_column.empty()) settings.kept_out.push_back(facts.weight_column);
    if (!facts.saved.loaded.empty()) {
        const std::unordered_set<std::string_view> loaded(facts.saved.loaded.begin(), facts.saved.loaded.end());
        for (const ColumnLook& look : facts.looks)
            if (!loaded.count(look.name) && look.name != facts.time_column) settings.kept_out.push_back(look.name);
    }
    return settings;
}

const std::vector<TypeOption>& OptionsAs(const ColumnLook& look, bool label) { return label ? look.as_label : look.options; }

SetColumns SetOfLooks(std::span<const ColumnLook> looks, const ColumnSettings& settings) {
    arrow::FieldVector fields;
    fields.reserve(looks.size());
    for (const ColumnLook& look : looks) fields.push_back(arrow::field(look.name, look.stored));
    return TableColumns(arrow::Schema(std::move(fields)), settings, [&](size_t i) {
        const auto& options = OptionsAs(looks[i], !settings.label.empty() && looks[i].name == settings.label);
        return options.empty() ? std::string() : options.front().id;
    });
}

// The row's column alone, as the page gives it: nothing is worked out again for
// the others.
SetColumn ColumnOf(const ColumnsFacts& facts, const ColumnRow& row) {
    return SetOfLooks(std::span(facts.looks).subspan(row.look, 1), SettingsOf(facts)).front();
}

// The type of a column that none of its options is: one it was given.
TypeOption TypeGiven(const std::string& id, const Types& types, bool by_user) {
    const auto type = std::find_if(types.begin(), types.end(), [&](const auto& t) { return t->id == id; });
    TypeOption given;
    given.id = id;
    given.word = type != types.end() ? (*type)->word : id;
    given.place = static_cast<size_t>(type - types.begin());
    if (!by_user) return given;
    given.reason = "chosen by you";
    given.warning = type != types.end() ? "its cells do not look like " + (*type)->word + ": training may refuse them"
                                        : "nothing loaded adds this type: turn on its plugin, or choose another type";
    return given;
}

}  // namespace

std::vector<ColumnLook> LookAtColumns(const arrow::Table& table, ColumnSampleOptions options) {
    options.label.clear();
    const Types types = TypesOfData::Instance().All();
    const std::vector<int64_t> rows = SampleRowsOf(static_cast<size_t>(table.num_rows()));
    std::vector<ColumnLook> looks(static_cast<size_t>(table.num_columns()));
    for (size_t i = 0; i < looks.size(); ++i) {
        ColumnLook& look = looks[i];
        const int column = static_cast<int>(i);
        ColumnSample sample = SampleColumn(table.schema()->field(column)->name(), table.column(column), rows, options);
        look.name = sample.name;
        look.stored = sample.stored;
        look.options = OptionsOf(sample, types);
        if (look.options.empty()) look.no_type = NoTypeReason(sample);
        if (!sample.examples.empty()) look.example = sample.examples.front();
        CountValues(look, sample);
        sample.label = true;
        look.as_label = OptionsOf(sample, types);
    }
    return looks;
}

namespace {

// Each column's look by its name. Of two columns of one name it is the first,
// and is given once.
class LooksByName {
public:
    explicit LooksByName(const std::vector<ColumnLook>& looks) {
        for (const ColumnLook& look : looks) by_name_.emplace(look.name, &look);
    }
    const ColumnLook* Take(const std::string& name) {
        const auto found = by_name_.find(name);
        return found == by_name_.end() ? nullptr : std::exchange(found->second, nullptr);
    }

private:
    std::unordered_map<std::string_view, const ColumnLook*> by_name_;
};

bool StoredAsText(const ColumnLook& look) {
    return look.stored && (look.stored->id() == arrow::Type::STRING || look.stored->id() == arrow::Type::LARGE_STRING);
}

void AddWrittenTypes(std::vector<TypeOption>& options, const std::vector<TypeOption>& written) {
    for (const TypeOption& option : written) {
        const auto type = TypesOfData::Instance().Find(option.id);
        if (!type || !type->as_written || std::any_of(options.begin(), options.end(), [&](const TypeOption& o) { return o.id == option.id; })) continue;
        options.push_back(option);
        options.back().best = false;
        if (option.id == kTextType) options.back().reason = "its cells can be read as they are written in the file";
    }
}

}  // namespace

std::vector<ColumnLook> LooksOf(const FileLooks& read, const std::vector<std::string>& as_written) {
    const bool of_file = (read.part || read.loaded.empty()) && !read.found.empty();
    std::vector<ColumnLook> looks = of_file ? read.found : read.loaded;
    LooksByName loaded(read.loaded), found(read.found), written(read.written);
    const std::unordered_set<std::string_view> texts(as_written.begin(), as_written.end());
    for (ColumnLook& look : looks) {
        const ColumnLook* in_memory = loaded.Take(look.name);
        const ColumnLook* as_found = found.Take(look.name);
        const ColumnLook* as_text = written.Take(look.name);
        const bool read_as_text = as_text && texts.count(look.name) > 0;
        // What was loaded is known from more rows, when it was read that way.
        const bool memory_is_found = in_memory && !read_as_text && (!as_found || !as_text || StoredAsText(*in_memory) == StoredAsText(*as_found));
        const ColumnLook* types = memory_is_found ? in_memory : as_found ? as_found : in_memory;
        const ColumnLook* cells = !read_as_text ? types : in_memory && StoredAsText(*in_memory) ? in_memory : as_text;
        if (!types) continue;  // the second of a name
        ColumnLook shown = *types;
        shown.example = cells->example;
        shown.distinct = cells->distinct;
        shown.missing = cells->missing;
        if (as_text) {
            AddWrittenTypes(shown.options, as_text->options);
            AddWrittenTypes(shown.as_label, as_text->as_label);
            if (!shown.options.empty()) shown.no_type.clear();
        }
        look = std::move(shown);
    }
    return looks;
}

// --- What the node saves ---------------------------------------------------

bool SavedColumns::Loads(const std::string& column) const {
    return loaded.empty() || std::find(loaded.begin(), loaded.end(), column) != loaded.end();
}

SavedColumns ReadSavedColumns(const std::map<std::string, std::string>& parameters, std::vector<std::string>& problems) {
    SavedColumns saved;
    const auto text = [&](const char* key) {
        const auto value = parameters.find(key);
        return value == parameters.end() ? std::string() : value->second;
    };
    saved.label = text(kLabelParameter);
    saved.event = text(kEventParameter);
    if (std::string error; !ReadColumnTypes(text(kColumnTypesParameter), saved.types, error)) problems.push_back(error);
    if (std::string error; !ReadColumnReading(text(kColumnReadingParameter), saved.readings, error)) problems.push_back(error);
    if (const std::string loaded = text(kLoadedParameter); !loaded.empty()) {
        const auto names = nlohmann::json::parse(loaded, nullptr, false);
        bool readable = names.is_array();
        if (readable)
            for (const auto& name : names) {
                readable = readable && name.is_string();
                if (readable) saved.loaded.push_back(name.get<std::string>());
            }
        if (!readable) {
            saved.loaded.clear();
            problems.push_back("The list of the columns to read from the file cannot be read (selected_columns), so every column is read.");
        }
    }
    if (const std::string roles = text(kRolesParameter); !roles.empty()) {
        const auto parsed = nlohmann::json::parse(roles, nullptr, false);
        if (parsed.is_object()) {
            for (const auto& [column, role] : parsed.items())
                if (role.is_string()) saved.roles[column] = role.get<std::string>();
        } else {
            problems.push_back("What the columns are used for cannot be read (column_roles), so none is kept out of the inputs. Choose it again here.");
        }
    }
    return saved;
}

void WriteSavedColumns(const SavedColumns& before, const SavedColumns& now, std::map<std::string, std::string>& parameters) {
    const auto write = [&](const char* key, std::string text) {
        if (text.empty()) parameters.erase(key);
        else parameters[key] = std::move(text);
    };
    // A name that is not UTF-8 cannot be written in JSON as it is.
    const auto json = [](const auto& value) {
        return nlohmann::json(value).dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
    };
    if (now.label != before.label) parameters[kLabelParameter] = now.label;
    if (now.event != before.event) write(kEventParameter, now.event);
    if (now.loaded != before.loaded) parameters[kLoadedParameter] = json(now.loaded);
    if (now.types != before.types) write(kColumnTypesParameter, ColumnTypesText(now.types));
    if (now.roles != before.roles) write(kRolesParameter, now.roles.empty() ? std::string() : json(now.roles));
    if (now.readings != before.readings) write(kColumnReadingParameter, ColumnReadingText(now.readings));
}

SavedColumns EditsOn(const SavedColumns& before, const SavedColumns& edited, SavedColumns now) {
    if (edited.label != before.label) now.label = edited.label;
    if (edited.event != before.event) now.event = edited.event;
    if (edited.loaded != before.loaded) now.loaded = edited.loaded;
    const auto each = [](const auto& was, const auto& is, auto& of) {
        for (const auto& [column, value] : was)
            if (!is.count(column)) of.erase(column);
        for (const auto& [column, value] : is)
            if (const auto old = was.find(column); old == was.end() || old->second != value) of[column] = value;
    };
    each(before.types, edited.types, now.types);
    each(before.roles, edited.roles, now.roles);
    each(before.readings, edited.readings, now.readings);
    return now;
}

bool KeepColumnsThere(SavedColumns& saved, const std::vector<std::string>& there, const std::vector<std::string>& needed) {
    const std::unordered_set<std::string_view> names(there.begin(), there.end());
    if (!names.count(saved.label)) saved.label.clear();
    if (saved.loaded.empty()) return true;
    const std::unordered_set<std::string_view> loaded(saved.loaded.begin(), saved.loaded.end());
    std::unordered_set<std::string_view> always(needed.begin(), needed.end());
    always.insert(saved.label);
    always.insert(saved.event);
    std::vector<std::string> now;
    std::unordered_set<std::string_view> taken;  // a list of names reads the first of two equal ones
    bool any = false, same = loaded.size() == saved.loaded.size();
    for (const std::string& name : there) {
        const bool chosen = loaded.count(name) > 0;
        any = any || chosen;
        if ((!chosen && (name.empty() || !always.count(name))) || !taken.insert(name).second) continue;
        now.push_back(name);
        same = same && chosen;
    }
    // The load takes them in the list's order, so one that fits stays as it is.
    if (any && !(same && now.size() == loaded.size())) saved.loaded = std::move(now);
    return any;
}

// --- The page --------------------------------------------------------------

SetColumns SetOf(const ColumnsFacts& facts) {
    if (facts.fixed) {
        SetColumns read(facts.looks.size());
        for (size_t i = 0; i < read.size(); ++i) {
            const ColumnLook& look = facts.looks[i];
            read[i] = {look.name, look.options.empty() ? std::string() : look.options.front().id, SetColumn::Known::Guessed, false};
        }
        for (const SetColumn& column : *facts.fixed) {
            const auto at = std::find_if(read.begin(), read.end(), [&](const SetColumn& c) { return c.name == column.name; });
            if (at == read.end()) continue;
            const auto& options = OptionsAs(facts.looks[static_cast<size_t>(at - read.begin())], column.label);
            *at = column;
            if (at->type.empty() && !options.empty()) at->type = options.front().id;
        }
        return read;
    }
    SetColumns set = SetOfLooks(facts.looks, SettingsOf(facts));
    for (SetColumn& column : set)
        if (column.label && !facts.label_type.empty()) column.type = facts.label_type;
    return set;
}

namespace {

std::string PartsLine(const RowShares& shares, size_t rows) {
    const auto normalized = split_partition_detail::Normalize(static_cast<float>(shares.train), static_cast<float>(shares.validation), static_cast<float>(shares.test));
    const auto counts = split_partition_detail::CountsPerClass({rows}, normalized).front();
    const std::string about = shares.about ? "about " : "";
    return "Rows: Train " + about + CountText(counts[0]) + ", Validation " + about + CountText(counts[1]) + ", Test " + about + CountText(counts[2]) + " (" +
           shares.split + ")";
}

// What the last check of the cells says of all the rows, and whether it still
// holds. Of columns that need none any more it says nothing.
void SayWhatWasRead(const ColumnsFacts& facts, const SetColumns& set, ColumnsView& view) {
    const bool needed = !facts.fixed && NeedsCheck(set, facts.saved.readings);
    const CheckedTable* check = needed ? facts.check.get() : nullptr;
    size_t rows = facts.rows;
    if (check && check->problem.empty() && !check->found.stopped) {
        view.usable = CountText(check->found.usable) + " of " + CountText(check->found.rows) + (check->found.rows == 1 ? " row usable" : " rows usable");
        view.all_usable = check->found.usable == check->found.rows;
        rows = check->found.usable;
    }
    if (facts.checking) {
        view.check_line = kReadingRows;
    } else if (check && !check->problem.empty()) {
        view.check_line = check->problem;
        view.check_warns = true;
    } else if (check && check->found.stopped) {
        view.check_line = kReadingStopped;
        view.check_warns = true;
    } else if (check && check->read_with != ReadWith(facts)) {
        view.check_line = kReadAgain;
        view.check_warns = true;
    } else if (!check && needed) {
        view.check_line = kNotReadYet;
    }
    if (facts.shares && rows > 0) view.parts = PartsLine(*facts.shares, rows);
}

}  // namespace

ColumnsView BuildColumnsView(const ColumnsFacts& facts) {
    ColumnsView view;
    const Types types = TypesOfData::Instance().All();
    const SetColumns set = SetOf(facts);
    if (!facts.steps_between) view.pins = !facts.pins.empty() ? facts.pins : facts.has_loader ? DataAndLabels(set) : PinsForSet(set);

    FirstOfName first;
    std::unordered_map<std::string_view, size_t> count;
    first.reserve(set.size());
    count.reserve(set.size());
    for (size_t i = 0; i < set.size(); ++i) {
        first.emplace(set[i].name, i);
        ++count[set[i].name];
    }
    std::vector<std::string> pin_of(set.size());
    for (size_t p = 0; p < view.pins.size(); ++p) {
        const auto read = [&](size_t column) { pin_of[column] += (pin_of[column].empty() ? "" : ", ") + view.pins[p].name; };
        if (view.pins[p].from == DataPin::From::Columns) {
            for (const std::string& name : view.pins[p].columns)
                if (const auto at = first.find(name); at != first.end()) read(at->second);
        } else {
            for (const int column : ColumnsOfPin(view.pins, p, set)) read(static_cast<size_t>(column));
        }
    }

    size_t in_use = 0;
    const std::unordered_set<std::string_view> loaded(facts.saved.loaded.begin(), facts.saved.loaded.end());
    view.rows.reserve(set.size());
    for (size_t i = 0; i < set.size(); ++i) {
        const ColumnLook& look = facts.looks[i];
        const SetColumn& column = set[i];
        if (column.name.rfind("__", 0) == 0) continue;  // the run's own, never an input
        ColumnRow row;
        row.look = i;
        row.name = column.name;
        row.chosen = !facts.fixed && facts.saved.types.count(column.name) > 0 && column.known == SetColumn::Known::Chosen;
        const auto& options = OptionsAs(look, column.label);
        const auto option = std::find_if(options.begin(), options.end(), [&](const TypeOption& o) { return o.id == column.type; });
        if (option != options.end()) row.type = *option;
        else if (!column.type.empty()) row.type = TypeGiven(column.type, types, row.chosen);
        row.in_the_file = row.type.in_the_file.empty() ? look.example : row.type.in_the_file;
        if (const ProfiledColumn* counted = ProfiledAt(facts.profile, i, row.name)) {
            row.distinct = CountText(counted->facts.distinct) + (facts.profile->exact && counted->facts.distinct_exact ? "" : " (about)");
            // Training refuses an empty text as it does an empty cell.
            row.missing = CountOfRows(counted->missing + counted->empty_text, facts.profile->rows);
        } else {
            row.distinct = look.distinct;
            row.missing = look.missing;
        }

        row.in_use = column.in_use && !column.type.empty();
        row.pin = !row.in_use ? kNotUsed : facts.steps_between ? kNextStep : pin_of[i].empty() ? kNotUsed : pin_of[i];
        const std::string* role = Role(facts.saved, column.name);
        const bool of_name = first.at(column.name) == i;  // of two columns of one name the first is the label
        if (column.label) row.use = ColumnUse::Label;
        else if (!facts.fixed) row.use = of_name && !facts.saved.event.empty() && column.name == facts.saved.event ? ColumnUse::Event : UseOfRole(role);
        if (row.use != ColumnUse::Input && row.use != ColumnUse::Off) row.use_word = UseWord(row.use);
        if (facts.fixed) {
            row.can_turn = false;
            row.use_note = row.type_note = facts.fixed_note;
        } else if (column.label) {
            row.can_turn = false;
            row.use_note = "the label: choose another one, or another use for this column";
            if (!facts.label_type.empty()) row.type_note = "The loss of the graph says how the label is read: " + row.type.word + ".";
        } else if (column.target > 0) {
            row.can_turn = false;
            row.use_note = "the loss reads it with the label";
        } else if (column.type.empty()) {
            row.can_turn = false;
            row.type.reason = row.use_note = look.no_type;
        } else if (!loaded.empty() && !loaded.count(column.name) && column.name != facts.time_column) {
            row.use_note = "not read from the file: turn it on to read it";
        } else if (!facts.weight_column.empty() && column.name == facts.weight_column) {
            row.can_turn = false;
            row.use_note = kDrawnBy;
        } else if (UseOfRole(role) != ColumnUse::Input) {
            if (*role != "ignore") row.use_note = std::string("kept out of the inputs: its use is ") + UseWord(row.use);
        } else if (!column.in_use) {
            row.use_note = kStoredAsText;
        } else if (pin_of[i].empty() && !facts.steps_between) {
            row.use_note = "no pin reads it: match the pins to the data again on the Data Loader, or add one";
        } else if (row.use == ColumnUse::Event) {
            row.use_note = "the loss of the graph reads no event, so it is an input";
        }
        if (!row.type.warning.empty() && (row.in_use || column.type.empty())) row.warnings.push_back(row.type.warning);
        if (count.at(column.name) > 1)
            row.warnings.push_back("another column has the same name: rename one, or a pin of that name reads the first");
        in_use += row.pin != kNotUsed;
        view.rows.push_back(std::move(row));
    }

    for (size_t i = 0; i < set.size(); ++i)
        if (const size_t same = count.at(set[i].name); same > 1 && first.at(set[i].name) == i)
            view.warnings.push_back(CountText(same) + " columns are named '" + set[i].name + "'. Rename them, so each can be told from the others.");
    if (facts.fixed && !facts.looks.empty())
        for (const SetColumn& column : *facts.fixed)
            if (!first.count(column.name))
                view.warnings.push_back("'" + column.name + "' is not a column of this data. Choose another one on the Source tab.");
    if (!facts.fixed && !facts.looks.empty()) {
        const auto missing = [&](const std::string& name) { return !name.empty() && !first.count(name); };
        if (missing(facts.saved.label))
            view.warnings.push_back("The label '" + facts.saved.label + "' is not a column of this data. Choose another one, or it is taken off when you apply.");
        if (missing(facts.saved.event))
            view.warnings.push_back("The event column '" + facts.saved.event + "' is not a column of this data. Choose another one.");
    }
    view.summary = CountText(in_use) + " of " + CountText(view.rows.size()) + (view.rows.size() == 1 ? " column" : " columns") + " in use";
    if (!facts.steps_between) {
        if (const std::string problem = PinsProblem(view.pins); !problem.empty()) view.warnings.push_back(problem);
        for (std::string& problem : WiredPinProblems(view.pins, set, facts.wired)) view.warnings.push_back(std::move(problem));
        view.summary += ", " + CountText(view.pins.size()) + (view.pins.size() == 1 ? " pin" : " pins");
    }

    SayWhatWasRead(facts, set, view);
    if (view.rows.empty()) return view;
    const auto label = std::find_if(view.rows.begin(), view.rows.end(), [](const ColumnRow& row) { return row.use == ColumnUse::Label; });
    if (label != view.rows.end()) view.label_line = "The label is '" + label->name + "'.";
    else if (!facts.fixed) view.label_line = "No column is the label: every column in use is an input. A loss needs one, unless a pin gives it its targets.";
    if (!facts.split_label.empty() && (label == view.rows.end() || label->name != facts.split_label))
        view.label_line += " The Data Split of the graph takes '" + facts.split_label + "' instead.";
    else if (label == view.rows.end() && !facts.fixed && facts.label_note.empty())
        for (size_t i = 0; i < view.rows.size() && !view.label_offer; ++i)
            if (!view.rows[i].type.id.empty() && LooksLikeLabelColumnName(view.rows[i].name)) view.label_offer = i;
    return view;
}

std::string HowFoundText() {
    std::string text;
    for (const auto& type : TypesOfData::Instance().All()) text += type->word + (type->how_found.empty() ? "" : ": " + type->how_found) + ". ";
    return text + "A plugin can add a type.";
}

std::vector<TypeChoiceRow> TypeChoicesOf(const ColumnsFacts& facts, const ColumnRow& row) {
    std::vector<TypeChoiceRow> choices;
    const auto& options = OptionsAs(facts.looks[row.look], row.use == ColumnUse::Label);
    for (const auto& type : TypesOfData::Instance().All()) {
        const auto option = std::find_if(options.begin(), options.end(), [&](const TypeOption& o) { return o.id == type->id; });
        const bool reads = option != options.end();
        choices.push_back({type->id, type->word, choices.size(), reads,
                           reads ? option->reason + (option->warning.empty() ? "" : ". " + option->warning)
                                 : "It cannot read this column. " + type->word + ": " + type->how_found + "."});
    }
    return choices;
}

std::vector<UseChoice> UseChoicesOf(const ColumnsFacts& facts, const ColumnRow& row) {
    const std::string no_type = row.type.id.empty() ? facts.looks[row.look].no_type : std::string();
    const bool drawn_by = !facts.weight_column.empty() && row.name == facts.weight_column;
    const std::string no_name = row.name.empty() ? kNoName : "";
    const std::string label_first = !no_name.empty() ? no_name :
                                    facts.saved.label.empty() ? "Choose the label first: the loss reads the event with it." :
                                    row.use == ColumnUse::Label ? "This column is the label. Choose another label first." : "";
    std::vector<UseChoice> choices = {
        {ColumnUse::Input, UseWord(ColumnUse::Input), "The model reads it.", drawn_by ? kDrawnBy : no_type},
        {ColumnUse::Label, UseWord(ColumnUse::Label),
         "What the model learns to give. One column; the one that was the label is an input again.\n\n"
         "A loss for classes reads, from the Train rows, whole numbers 0 to K-1 (K: the model's class outputs) as they are; other whole "
         "numbers (1..3, -1 / +1) numbered in number order; texts in sorted order (texts that are all numbers as numbers: 1, 2, 10). A "
         "fraction, more different values than the K outputs, or a Validation / Test class the Train rows lack stops the run, naming "
         "the value and its rows.\n"
         "A loss for numbers reads the values as they are, one a row: its last layer has one output.\n"
         "Of a table in memory with no step before the Data Split, compiling the graph already checks every row.",
         no_name.empty() ? no_type : no_name},
        {ColumnUse::Event, UseWord(ColumnUse::Event),
         "Read with the label by a loss that takes both (Cox Loss): 1 = the event happened, 0 = it had not when the row was followed for "
         "the last time. The label is then the time, a number above 0. Every row needs both. With another loss it is an input.\n"
         "The Data Split of the graph can name another label and event.",
         label_first},
        {ColumnUse::Group, UseWord(ColumnUse::Group), "Kept out of the inputs. The rows of one group, as those of one person, stay in one part of the split.", ""},
        {ColumnUse::Weight, UseWord(ColumnUse::Weight),
         "Kept out of the inputs: how much a row counts. To draw rows by it, choose it as the Weight column on the Data Loader.", ""},
        {ColumnUse::Id, UseWord(ColumnUse::Id), "Kept out of the inputs: it names the row.", ""},
        {ColumnUse::Off, UseWord(ColumnUse::Off), "Kept out of the inputs.", ""},
    };
    if (!facts.label_note.empty())
        for (UseChoice& choice : choices)
            if (choice.use == ColumnUse::Label || row.use == ColumnUse::Label) choice.problem = facts.label_note;
    return choices;
}

// --- The card of a column --------------------------------------------------

namespace {

using Values = std::map<std::string, std::string>;

std::string ValueOf(const Values& values, const char* key) {
    const auto value = values.find(key);
    return value == values.end() ? std::string() : value->second;
}

const Values& ReadingOf(const SavedColumns& saved, const std::string& column) {
    static const Values none;
    const auto reading = saved.readings.find(column);
    return reading == saved.readings.end() ? none : reading->second;
}

struct Way {
    const char* value;  // what it writes; "": the setting is not there
    const char* word;
    const char* help;
    // The only way there is; or on by itself, and a press turns it off.
    enum class Kind { One, Fixed, OnByItself } kind = Kind::One;
};

// A setting a type has.
struct SettingRule {
    const char* type;
    const char* key;
    const char* label;
    const char* help;
    std::vector<Way> ways;  // none: a whole number, or a column of `choose_from`
    int least = 0, most = 0;
    int first = 0;  // the number it begins with; 0: not set
    const char* clear = "";
    const char* before = "";
    std::string (*after)(const Values&) = nullptr;
    std::string (*note)(const ColumnsView&, const ColumnRow&, const Values&, bool& warns) = nullptr;
    // It is there only with a value of another setting; `with_value` "": any.
    const char* with = nullptr;
    const char* with_value = "";
    const char* choose_from = nullptr;  // columns of this type, when more than one is in use
};

std::string FrameText(const Values& values) {
    const int hop = std::atoi(ValueOf(values, kCountedHopReading).c_str()), rate = std::atoi(ValueOf(values, kCountedRateReading).c_str());
    return hop > 0 && rate > 0 ? fmt::format("Hz = {:.2f} ms a frame", 1000.0 * hop / rate) : "Hz";
}

// "'Mu Naf' and 'mu naf' are the same text", of the column's own first text.
std::string CaseNote(const ColumnsView&, const ColumnRow& row, const Values& values, bool&) {
    std::string lower, upper;
    size_t words = 0;
    for (const char c : row.in_the_file.substr(0, row.in_the_file.find(':'))) {
        const auto byte = static_cast<unsigned char>(c);
        if (c == ' ' && ++words == 2) break;
        if (c != ' ' && (byte >= 0x80 || !std::isalpha(byte))) {
            lower.clear();
            break;
        }
        const bool first = upper.empty() || upper.back() == ' ';
        lower += static_cast<char>(std::tolower(byte));
        upper += static_cast<char>(first ? std::toupper(byte) : std::tolower(byte));
    }
    if (lower.empty()) lower = "yes", upper = "Yes";
    return "\"" + upper + "\" and \"" + lower + "\" are " + (ValueOf(values, kLowerCaseReading) == "false" ? "two texts" : "the same text");
}

std::vector<std::string> InUse(const ColumnsView& view, std::string_view type) {
    std::vector<std::string> names;
    for (const ColumnRow& row : view.rows)
        if (row.in_use && row.type.id == type) names.push_back(row.name);
    return names;
}

// The column a list counts in or for: the chosen one, or the only one there is.
std::string Counted(const ColumnsView& view, const Values& values, const char* key, const char* type) {
    const std::vector<std::string> names = InUse(view, type);
    const std::string chosen = ValueOf(values, key);
    if (std::find(names.begin(), names.end(), chosen) != names.end()) return chosen;
    return names.size() == 1 ? names.front() : std::string();
}

std::string CountedNote(const ColumnsView& view, const ColumnRow&, const Values& values, bool& warns) {
    const std::string in = ValueOf(values, kCountedInReading);
    if (in.empty()) return "Its numbers are given to the graph as they are.";
    const auto missing = [&](const char* key, const char* type, const char* word) -> std::string {
        if (!Counted(view, values, key, type).empty()) return {};
        warns = true;
        return InUse(view, type).empty() ? std::string("No ") + word + " column is in use: turn on the one its numbers are about."
                                         : std::string("More than one ") + word + " column is in use: choose the one its numbers are about.";
    };
    if (const std::string sound = missing(kCountedSoundReading, kSoundType, "Sound"); !sound.empty()) return sound;
    if (const std::string text = missing(kCountedTextReading, kTextType, "Text"); !text.empty()) return text;
    const std::string what = in == "seconds" ? "seconds" : in == "milliseconds" ? "milliseconds" : "frames";
    return "Each number says how many " + what + " a character of '" + Counted(view, values, kCountedTextReading, kTextType) + "' lasts in '" +
           Counted(view, values, kCountedSoundReading, kSoundType) + "'. A row's numbers must add up to its recording.";
}

// Every setting of every type, in the order of the card.
const std::vector<SettingRule>& SettingRules() {
    static const std::vector<SettingRule> rules = [] {
        std::vector<SettingRule> all;
        SettingRule rate;
        rate.type = kSoundType;
        rate.key = kSampleRateReading;
        rate.label = "Sample rate";
        rate.help = "The samples a second every recording is read at: one with another rate is changed to it. Empty: the "
                    "rate that most of the files have.";
        rate.least = 1;
        rate.most = 384000;
        rate.clear = "As in the files";
        rate.after = [](const Values& values) {
            return std::string(ValueOf(values, kSampleRateReading).empty() ? "Hz, that of most files" : "Hz") + ", one channel; each recording is read whole";
        };
        all.push_back(rate);

        SettingRule text;
        text.type = kTextType;
        text.key = kLowerCaseReading;
        text.label = "Read as";
        text.help = "";
        text.ways = {{"", "Characters", "Each character of the text is one token.", Way::Kind::Fixed},
                     {"false", "Lower case", "Read every text in lower case, so 'A' and 'a' are one token.", Way::Kind::OnByItself}};
        text.note = CaseNote;
        all.push_back(text);

        SettingRule counted;
        counted.type = kNumberListType;
        counted.key = kCountedInReading;
        counted.label = "Counted in";
        counted.help = "";
        counted.ways = {{"", "Only numbers", "The numbers count nothing: the graph reads them as they are."},
                        {"mel_frames", "This Mel's frames", "Frames of the Mel Spectrogram that reads the sounds: whole numbers, one for each character."},
                        {"frames", "Other frames", "Frames made at another hop or sample rate: whole numbers, one for each character. They are converted to "
                                                   "this Mel's frames; the file is not changed."},
                        {"seconds", "Seconds", "One number for each character, such as 0.081. Use 3 decimals or more: with 2, long recordings add up too far "
                                               "off. They are converted to this Mel's frames; the file is not changed."},
                        {"milliseconds", "Milliseconds", "One number for each character, such as 81. They are converted to this Mel's frames; the file is not "
                                                         "changed."}};
        counted.note = CountedNote;
        all.push_back(counted);

        const AudioDurationsCount usual;
        SettingRule hop;
        hop.type = kNumberListType;
        hop.key = kCountedHopReading;
        hop.label = "";
        hop.help = "Samples from one frame to the next where the numbers were made";
        hop.least = 1;
        hop.most = 1000000;
        hop.first = usual.hop;
        hop.before = "One frame every";
        hop.after = [](const Values&) { return std::string("samples at"); };
        hop.with = kCountedInReading;
        hop.with_value = "frames";
        all.push_back(hop);
        SettingRule at = hop;
        at.key = kCountedRateReading;
        at.help = "The sample rate the numbers were made at";
        at.most = 384000;
        at.first = usual.rate;
        at.before = "";
        at.after = FrameText;
        all.push_back(at);

        SettingRule sound;
        sound.type = kNumberListType;
        sound.key = kCountedSoundReading;
        sound.label = "In the sound";
        sound.help = "The column of recordings its numbers count in";
        sound.with = kCountedInReading;
        sound.choose_from = kSoundType;
        all.push_back(sound);
        SettingRule of = sound;
        of.key = kCountedTextReading;
        of.label = "For the text";
        of.help = "The column of texts it has a number for each character of";
        of.choose_from = kTextType;
        all.push_back(of);
        return all;
    }();
    return rules;
}

// Whether the setting is there beside the others of its column.
bool IsThere(const SettingRule& rule, const Values& values) {
    if (!rule.with) return true;
    const std::string with = ValueOf(values, rule.with);
    return !with.empty() && (!*rule.with_value || with == rule.with_value);
}

// A type's line that says what Apply does not: where it is not a setting.
struct TypeNote {
    const char* type;
    const char* title;
    const char* key;  // said when this setting is there
    const char* label;
    const char* text;
};
constexpr TypeNote kTypeNotes[] = {
    {kCategoryType, "Values of a Category column", "", "", ""},
    {kNumberListType, "", kCountedInReading, "Not used?",
     "Turn the column off when a Monotonic Alignment node finds the durations while training."},
};

std::vector<CardSetting> SettingsOfRow(const ColumnsView& view, const ColumnRow& row, const Values& values) {
    std::vector<CardSetting> settings;
    for (const SettingRule& rule : SettingRules()) {
        if (row.type.id != rule.type || !IsThere(rule, values)) continue;
        const std::string value = ValueOf(values, rule.key);
        CardSetting setting;
        setting.key = rule.key;
        setting.label = rule.label;
        setting.help = rule.help;
        setting.before = rule.before;
        if (rule.after) setting.after = rule.after(values);
        if (rule.note) setting.note = rule.note(view, row, values, setting.note_warns);
        for (const Way& way : rule.ways) {
            if (way.kind == Way::Kind::Fixed) setting.buttons.push_back({way.word, way.help, true, false, ""});
            else if (way.kind == Way::Kind::OnByItself) setting.buttons.push_back({way.word, way.help, value != way.value, true, value != way.value ? way.value : ""});
            else setting.buttons.push_back({way.word, way.help, value == way.value, value != way.value, way.value});
        }
        if (rule.choose_from) {
            const std::vector<std::string> names = InUse(view, rule.choose_from);
            if (names.size() < 2) continue;
            for (const std::string& name : names) setting.buttons.push_back({name, rule.help, name == value, name != value, name});
        }
        if (setting.buttons.empty()) {
            setting.least = rule.least;
            setting.most = rule.most;
            if (const int number = std::atoi(value.c_str()); number > 0) setting.number = number;
            if (setting.number) setting.clear = rule.clear;
        }
        settings.push_back(std::move(setting));
    }
    return settings;
}

CardLine MadeLine(const MadeOfSound& made) {
    CardLine line;
    line.label = "Becomes";
    line.values = {made.warning.empty() ? made.words : made.words.empty() ? made.warning : made.words + ". " + made.warning};
    line.hover = made.frames;
    line.tone = made.warning.empty() ? CheckTone::Plain : CheckTone::Warning;
    line.show_node = made.node;
    line.link = made.node >= 0 ? "Show on canvas" : made.can_add ? "Add a Mel Spectrogram" : "";
    return line;
}

std::vector<std::string> LinesOf(const std::string& text) {
    std::vector<std::string> lines;
    for (size_t from = 0; from < text.size();) {
        const size_t to = std::min(text.find('\n', from), text.size());
        if (to > from) lines.push_back(text.substr(from, to - from));
        from = to + 1;
    }
    return lines;
}

}  // namespace

bool NeedsCheck(const SetColumns& set, const ColumnReadings& readings) {
    return std::any_of(set.begin(), set.end(), [&](const SetColumn& column) {
        if (!column.in_use) return false;
        if (column.type == kSoundType) return true;
        const auto reading = column.type == kNumberListType ? readings.find(column.name) : readings.end();
        return reading != readings.end() && reading->second.count(kCountedInReading) > 0;
    });
}

std::string ReadWith(const ColumnsFacts& facts) {
    std::map<std::string, std::string> parameters;
    WriteSavedColumns({}, facts.saved, parameters);
    std::string text;
    for (const auto& [key, value] : parameters) text += key + "=" + value + "\n";
    return text + facts.weight_column + "\n" + facts.feature;
}

ColumnCard CardOf(const ColumnsFacts& facts, const ColumnsView& view, const ColumnRow& row) {
    ColumnCard card;
    if (facts.fixed || row.type.id.empty()) return card;
    const Values& values = ReadingOf(facts.saved, row.name);
    card.settings = SettingsOfRow(view, row, values);
    if (!card.settings.empty()) card.title = "Settings of a " + row.type.word + " column";
    if (const auto made = facts.made_of.find(row.name); made != facts.made_of.end() && row.in_use && row.type.id == kSoundType)
        card.lines.push_back(MadeLine(made->second));

    const ColumnCheck* found = nullptr;
    if (facts.check && NeedsCheck(SetOf(facts), facts.saved.readings))
        if (const auto at = facts.check->found.columns.find(row.name); at != facts.check->found.columns.end()) found = &at->second;
    if (found && row.in_use) {
        for (const ColumnFact& fact : found->facts) {
            CardLine line;
            if (&fact == found->facts.data() || (&fact)[-1].name != fact.name) line.label = fact.name;
            line.values = LinesOf(fact.value);
            line.hover = fact.example.empty() ? "" : "The first: " + fact.example;
            line.tone = fact.tone;
            card.lines.push_back(std::move(line));
        }
        for (const ReadingHint& hint : found->hints) {
            const bool taken = std::all_of(hint.settings.begin(), hint.settings.end(), [&](const auto& setting) { return ValueOf(values, setting.first.c_str()) == setting.second; });
            card.hints.push_back({hint, taken});
        }
    }
    for (const TypeNote& note : kTypeNotes) {
        if (row.type.id != note.type) continue;
        if (*note.title && !card.lines.empty()) card.title = note.title;
        if (*note.key && values.count(note.key)) {
            card.closing_label = note.label;
            card.closing = note.text;
        }
    }
    if (card.title.empty() && !card.lines.empty()) card.title = "What its cells hold";
    return card;
}

// --- Edits -----------------------------------------------------------------

void SetLoaded(ColumnsFacts& facts, const ColumnRow& row, bool loaded) {
    SavedColumns& saved = facts.saved;
    if (saved.Loads(row.name) == loaded) return;
    // In the order of the file, each name once.
    const std::unordered_set<std::string_view> names(saved.loaded.begin(), saved.loaded.end());
    std::unordered_set<std::string_view> taken;
    std::vector<std::string> now;
    bool all = facts.looks_whole;
    for (const ColumnLook& look : facts.looks) {
        const bool read = look.name == row.name ? loaded : names.empty() || names.count(look.name);
        all = all && read;
        if (read && taken.insert(look.name).second) now.push_back(look.name);
    }
    if (now.empty()) return;  // an empty list means all of them
    saved.loaded = all ? std::vector<std::string>() : std::move(now);
}

std::string WhyLoaded(const ColumnsFacts& facts, const ColumnRow& row) {
    if (row.use == ColumnUse::Label) return "The label is read from the file.";
    if (row.use == ColumnUse::Event) return "The loss reads it with the label.";
    if (facts.fixed && row.in_use) return "Its use on the Source tab reads it.";
    if (!facts.time_column.empty() && row.name == facts.time_column) return "The rows are put in its order: change the time column on the Source tab.";
    if (!facts.weight_column.empty() && row.name == facts.weight_column) return "The Data Loader draws the rows by it: change its Weight column there.";
    const bool alone = std::none_of(facts.looks.begin(), facts.looks.end(),
                                    [&](const ColumnLook& look) { return look.name != row.name && facts.saved.Loads(look.name); });
    return alone ? "It is the only column that is read." : "";
}

void SetUse(ColumnsFacts& facts, const ColumnRow& row, ColumnUse use) {
    if (row.use == use && (use != ColumnUse::Input || row.in_use)) return;
    SavedColumns& saved = facts.saved;
    if (saved.label == row.name) saved.label.clear();
    if (saved.event == row.name) saved.event.clear();
    if (UseOfRole(Role(saved, row.name)) != ColumnUse::Input) saved.roles.erase(row.name);
    for (const RoleOfUse& keeping : kKeepingRoles)
        if (keeping.use == use) saved.roles[row.name] = keeping.id;
    if (use == ColumnUse::Label) saved.label = row.name;
    if (use == ColumnUse::Event) saved.event = row.name;
    // The loss reads the event with the label, and never alone.
    if (saved.label.empty()) saved.event.clear();
    if (use == ColumnUse::Off) return;
    SetLoaded(facts, row, true);
    // The label's type is not the one it has as an input.
    if (use != ColumnUse::Input) return;
    if (const SetColumn input = ColumnOf(facts, row); !input.in_use && !input.type.empty()) saved.types[row.name] = input.type;
}

void SetType(ColumnsFacts& facts, const ColumnRow& row, const std::string& type) {
    facts.saved.types.erase(row.name);
    const SetColumn found = ColumnOf(facts, row);
    if (found.type != type || (found.in_use && !found.type.empty()) != row.in_use) facts.saved.types[row.name] = type;
    if (const auto reading = facts.saved.readings.find(row.name); reading != facts.saved.readings.end()) {
        const auto& rules = SettingRules();
        std::erase_if(reading->second, [&](const auto& setting) {
            return std::none_of(rules.begin(), rules.end(), [&](const SettingRule& rule) { return type == rule.type && setting.first == rule.key; });
        });
        if (reading->second.empty()) facts.saved.readings.erase(reading);
    }
}

void SetReading(ColumnsFacts& facts, const ColumnRow& row, const std::string& key, const std::string& value) {
    Values& values = facts.saved.readings[row.name];
    if (value.empty()) values.erase(key);
    else values[key] = value;
    for (const SettingRule& rule : SettingRules()) {
        if (row.type.id != rule.type || !rule.with) continue;
        if (!IsThere(rule, values)) values.erase(rule.key);
        else if (rule.first > 0) values.try_emplace(rule.key, std::to_string(rule.first));
    }
    if (values.empty()) facts.saved.readings.erase(row.name);
}

void TakeHint(ColumnsFacts& facts, const ColumnRow& row, const ReadingHint& hint) {
    // First those that others hang on, then these: what one brings with it is the hint's own.
    for (int pass = 0; pass < 2; ++pass)
        for (const auto& [key, value] : hint.settings) SetReading(facts, row, key, value);
}

}  // namespace cyxwiz::data_columns_view
