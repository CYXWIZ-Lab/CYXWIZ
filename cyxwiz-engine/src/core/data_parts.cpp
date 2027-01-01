#include "data_parts.h"

#include "data_types.h"

#include <arrow/type.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <charconv>
#include <limits>
#include <memory>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace cyxwiz {

namespace {

constexpr const char* kEvery = "*";
constexpr const char* kLabelColumn = "*label";
constexpr int64_t kMostCutAfter = std::numeric_limits<int32_t>::max();

bool IsSpace(char c) { return static_cast<unsigned char>(c) <= 0x20; }

std::string Trimmed(const std::string& text) {
    size_t from = 0, to = text.size();
    while (from < to && IsSpace(text[from])) ++from;
    while (to > from && IsSpace(text[to - 1])) --to;
    return text.substr(from, to - from);
}

bool IsMark(char c) { return c == ':' || c == ';' || c == '(' || c == ')' || c == ',' || c == '=' || c == '"'; }

std::string NameText(const std::string& name) {
    const bool plain = !name.empty() && !IsSpace(name.front()) && !IsSpace(name.back()) && name.front() != '*' &&
                       std::none_of(name.begin(), name.end(), [](char c) { return IsMark(c) || static_cast<unsigned char>(c) < 0x20; });
    if (plain) return name;
    std::string quoted = "\"";
    for (const char c : name) {
        if (c == '"') quoted += '"';
        quoted += c;
    }
    return quoted + '"';
}

class PinsReader {
public:
    explicit PinsReader(const std::string& text) : text_(text) {}

    bool Read(std::vector<DataPin>& pins, std::string& error) {
        do {
            DataPin pin;
            if (!ReadPin(pin)) {
                error = "The pins of the Data Loader cannot be read: " + error_ + " (character " + std::to_string(at_ + 1) + ").";
                return false;
            }
            pins.push_back(std::move(pin));
        } while (Take(';'));
        return true;
    }

    std::vector<DataPin> ReadWhatCan() {
        std::vector<DataPin> pins;
        do {
            if (!ReadPin(pins.emplace_back())) SkipPin();
        } while (Take(';'));
        while (!pins.empty() && pins.back().name.empty() && pins.back().type.empty()) pins.pop_back();
        return pins;
    }

private:
    // To the ';' that ends the pin, or the end.
    void SkipPin() {
        for (bool quoted = false; at_ < text_.size() && (quoted || text_[at_] != ';'); ++at_)
            if (text_[at_] == '"') quoted = !quoted;
    }
    bool Refuse(const std::string& why) {
        if (error_.empty()) error_ = why;
        return false;
    }
    void SkipSpaces() {
        while (at_ < text_.size() && IsSpace(text_[at_])) ++at_;
    }
    bool Take(char mark) {
        SkipSpaces();
        if (at_ >= text_.size() || text_[at_] != mark) return false;
        ++at_;
        return true;
    }

    // A name, bare up to the next mark or in double quotes.
    bool Name(std::string& name, bool* quoted = nullptr) {
        SkipSpaces();
        const bool in_quotes = at_ < text_.size() && text_[at_] == '"';
        if (quoted) *quoted = in_quotes;
        name.clear();
        if (!in_quotes) {
            const size_t from = at_;
            while (at_ < text_.size() && !IsMark(text_[at_])) ++at_;
            name = Trimmed(text_.substr(from, at_ - from));
            return true;
        }
        for (++at_; at_ < text_.size(); ++at_) {
            if (text_[at_] == '"') {
                if (at_ + 1 >= text_.size() || text_[at_ + 1] != '"') {
                    ++at_;
                    return true;
                }
                ++at_;
            }
            name += text_[at_];
        }
        return Refuse("a double quote is not closed");
    }

    bool ReadPin(DataPin& pin) {
        bool quoted = false;
        if (!Name(pin.name, &quoted)) return false;
        if (pin.name.empty() && !quoted) return Refuse("a pin has no name");
        const std::string which = "pin '" + pin.name + "'";
        if (!Take(':')) return Refuse("after the name of " + which + " a ':' is missing");
        if (!Name(pin.type)) return false;
        if (pin.type.empty()) return Refuse(which + " has no type of data");
        if (!Take('(')) return Refuse("after the type of " + which + " a '(' is missing");
        if (!Take(')')) {
            do {
                std::string column;
                if (!Name(column, &quoted)) return false;
                const bool alone = pin.columns.empty() && pin.from == DataPin::From::Columns;
                if (!quoted && (column == kEvery || column == kLabelColumn) && alone) {
                    pin.from = column == kEvery ? DataPin::From::Together : DataPin::From::Label;
                } else if (pin.from != DataPin::From::Columns || (!quoted && !column.empty() && column.front() == '*')) {
                    return Refuse(which + " reads (*), (*label) or columns by name, not a mix of them");
                } else if (column.empty() && !quoted) {
                    return Refuse(which + " has a column without a name");
                } else {
                    pin.columns.push_back(std::move(column));
                }
            } while (Take(','));
            if (!Take(')')) return Refuse("after the columns of " + which + " a ')' is missing");
        }
        for (SkipSpaces(); at_ < text_.size() && text_[at_] != ';'; SkipSpaces())
            if (!Setting(pin, which)) return false;
        return true;
    }

    bool Setting(DataPin& pin, const std::string& which) {
        const size_t from = at_;
        const size_t end = std::min(text_.find_first_of("; \t\r\n", from), text_.size());
        const std::string setting = text_.substr(from, end - from);
        const size_t equals = setting.find('=');
        const std::string key = setting.substr(0, equals);
        const std::string value = equals == std::string::npos ? std::string() : setting.substr(equals + 1);
        const auto twice = [&] { return Refuse(which + " has the setting '" + key + "' twice"); };
        if (key == "shorter" && !value.empty()) {
            if (!pin.shorter_rows.empty()) return twice();
            pin.shorter_rows = value;
        } else if (key == "cut") {
            if (pin.cut_after != 0) return twice();
            const auto [stop, failed] = std::from_chars(value.data(), value.data() + value.size(), pin.cut_after);
            if (failed != std::errc() || stop != value.data() + value.size() || pin.cut_after < 1 ||
                pin.cut_after > kMostCutAfter)
                return Refuse("'cut' of " + which + " must be a whole number, 1 or more, not '" + value + "'");
        } else if (key == "as") {
            if (pin.stored_as) return twice();
            DataType dtype{};
            if (!StoredTypeFromId(value, dtype))
                return Refuse("'as' of " + which + " must be float32, float64, int32, int64 or uint8, not '" + value + "'");
            pin.stored_as = dtype;
        } else {
            return Refuse(which + " has a setting this version does not know: '" + setting + "'");
        }
        at_ = end;
        return true;
    }

    const std::string& text_;
    size_t at_ = 0;
    std::string error_;
};

bool ReadsTogether(const std::string& type) {
    const auto entry = TypesOfData::Instance().Find(type);
    return entry && entry->columns_together;
}

// A column that can be an input: the run's own "__" columns never are.
bool IsInput(const SetColumn& column) {
    return column.in_use && !column.label && column.target == 0 && !column.type.empty() && column.name.rfind("__", 0) != 0;
}

bool GoesTogether(const SetColumn& column) {
    return IsInput(column) && column.known != SetColumn::Known::Guessed && ReadsTogether(column.type);
}

int FindColumn(const SetColumns& set, const std::string& name) {
    for (size_t i = 0; i < set.size(); ++i)
        if (set[i].name == name) return static_cast<int>(i);
    return -1;
}

int LabelColumn(const SetColumns& set) {
    for (size_t i = 0; i < set.size(); ++i)
        if (set[i].label) return static_cast<int>(i);
    return -1;
}

// An input a pin can name. A second column of one name cannot be told from the
// first, which may be the label.
bool IsNamedInput(const SetColumns& set, size_t at) { return IsInput(set[at]) && FindColumn(set, set[at].name) == static_cast<int>(at); }

// Each name's first column, for a look at many of them.
std::unordered_map<std::string_view, size_t> FirstOfName(const SetColumns& set) {
    std::unordered_map<std::string_view, size_t> first;
    first.reserve(set.size());
    for (size_t i = 0; i < set.size(); ++i) first.emplace(set[i].name, i);
    return first;
}

// The columns pins read by name, by position in the set.
std::vector<bool> NamedColumns(const std::vector<DataPin>& pins, const SetColumns& set) {
    std::vector<bool> named(set.size(), false);
    const auto first = FirstOfName(set);
    for (const DataPin& pin : pins)
        for (const std::string& name : pin.columns)
            if (const auto at = first.find(name); at != first.end()) named[at->second] = true;
    return named;
}

using PinNames = std::unordered_set<std::string>;
PinNames NamesOf(const std::vector<DataPin>& pins) {
    PinNames names;
    for (const DataPin& pin : pins) names.insert(pin.name);
    return names;
}

std::string FreeName(const std::string& name, const PinNames& taken) {
    std::string free = name;
    for (int number = 2; taken.count(free); ++number) free = name + " " + std::to_string(number);
    return free;
}

DataPin LabelPin(const std::string& name, const SetColumns& set) {
    const int label = LabelColumn(set);
    DataPin pin;
    pin.name = name;
    pin.type = label >= 0 && !set[static_cast<size_t>(label)].type.empty() ? set[static_cast<size_t>(label)].type : kCategoryType;
    pin.from = DataPin::From::Label;
    return pin;
}

std::string PinNameOf(const SetColumn& column, size_t at) {
    const std::string name = Trimmed(column.name);
    return name.empty() ? "column " + std::to_string(at + 1) : name;
}

// A pin for every input that no pin of `pins` reads, at the end of it.
void AddUnread(std::vector<DataPin>& pins, const SetColumns& set) {
    const std::vector<bool> named = NamedColumns(pins, set);
    const auto first = FirstOfName(set);
    PinNames taken = NamesOf(pins);
    for (size_t i = 0; i < set.size(); ++i) {
        const SetColumn& column = set[i];
        if (named[i] || !IsInput(column)) continue;
        DataPin pin;
        pin.type = column.type;
        if (GoesTogether(column)) {
            const auto same = [&](const DataPin& p) { return p.from == DataPin::From::Together && p.type == column.type; };
            if (std::any_of(pins.begin(), pins.end(), same)) continue;
            size_t columns = 0;
            for (size_t k = 0; k < set.size(); ++k)
                if (!named[k] && GoesTogether(set[k]) && set[k].type == column.type) ++columns;
            std::string word = TypesOfData::Instance().Find(column.type)->word;
            for (char& c : word) c = c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
            pin.name = columns == 1 ? PinNameOf(column, i) : word;
            pin.from = DataPin::From::Together;
        } else {
            if (first.at(column.name) != i) continue;  // as IsNamedInput
            pin.name = PinNameOf(column, i);
            pin.columns = {column.name};
        }
        pin.name = FreeName(pin.name, taken);
        taken.insert(pin.name);
        pins.push_back(std::move(pin));
    }
    const int label = LabelColumn(set);
    const bool has_label = std::any_of(pins.begin(), pins.end(), [](const DataPin& p) { return p.from == DataPin::From::Label; });
    if (label >= 0 && !has_label && !named[static_cast<size_t>(label)])
        pins.push_back(LabelPin(FreeName(PinNameOf(set[static_cast<size_t>(label)], static_cast<size_t>(label)), taken), set));
}

bool IsDataAndLabels(const std::vector<DataPin>& pins) {
    return pins.size() == 2 && pins[0].name == kDataPin && pins[1].name == kLabelsPin && pins[1].from == DataPin::From::Label;
}

// Whether the set has a column the pin names, `in_use` or at all.
bool HasColumn(const DataPin& pin, const SetColumns& set, bool in_use) {
    return std::any_of(pin.columns.begin(), pin.columns.end(), [&](const std::string& name) {
        const int at = FindColumn(set, name);
        return at >= 0 && (!in_use || set[static_cast<size_t>(at)].in_use);
    });
}

// Settings the pin's type does not have are taken off, one that was set for
// another type.
void KeepSettingsOfType(DataPin& pin) {
    const auto type = TypesOfData::Instance().Find(pin.type);
    if (!type) return;
    if (!pin.shorter_rows.empty() && !type->FindShorterRows(pin.shorter_rows)) pin.shorter_rows.clear();
    if (type->cut_unit.empty()) pin.cut_after = 0;
    if (pin.stored_as && std::find(type->stored_as.begin(), type->stored_as.end(), *pin.stored_as) == type->stored_as.end())
        pin.stored_as.reset();
}

// `origin`: for each pin after the change its position before, -1 for a new one.
std::vector<PinMove> MovesOf(size_t before, const std::vector<int>& origin) {
    std::vector<int> to(before, -1);
    for (size_t i = 0; i < origin.size(); ++i)
        if (origin[i] >= 0) to[static_cast<size_t>(origin[i])] = static_cast<int>(i);
    std::vector<PinMove> moves;
    for (size_t i = 0; i < before; ++i)
        if (to[i] != static_cast<int>(i)) moves.push_back({static_cast<int>(i), to[i]});
    return moves;
}

std::string Quoted(const std::string& name) { return "'" + name + "'"; }

std::string NamesText(const std::vector<std::string>& names) {
    std::string text;
    for (const std::string& name : names) text += (text.empty() ? "" : ", ") + Quoted(name);
    return text;
}

bool IsWired(const std::vector<bool>& wired, size_t at) { return at < wired.size() && wired[at]; }

// For each pin whose columns the set does not have, the column it takes: the
// one of its own name, else the first of its type, that nothing reads; -1 for
// none. Names first for every pin, so no pin takes the column another one is
// named after. `read`: the columns pins read now.
std::vector<int> ColumnsTaken(const std::vector<DataPin>& pins, const SetColumns& set, std::vector<bool> read) {
    std::vector<int> taken(pins.size(), -1);
    for (const bool by_name : {true, false}) {
        for (size_t p = 0; p < pins.size(); ++p) {
            const DataPin& pin = pins[p];
            if (pin.from != DataPin::From::Columns || taken[p] >= 0 || HasColumn(pin, set, false)) continue;
            for (size_t i = 0; i < set.size(); ++i) {
                const SetColumn& column = set[i];
                const bool fits = by_name ? column.name == pin.name && (column.type == pin.type || column.known == SetColumn::Known::Guessed)
                                          : column.type == pin.type;
                if (!fits || read[i] || !IsNamedInput(set, i)) continue;
                taken[p] = static_cast<int>(i);
                read[i] = true;
                break;
            }
        }
    }
    return taken;
}

}  // namespace

std::string ColumnTypesText(const std::map<std::string, std::string>& types) {
    if (types.empty()) return {};
    // A name that is not UTF-8 cannot be written in JSON as it is.
    return nlohmann::json(types).dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

bool ReadColumnTypes(const std::string& text, std::map<std::string, std::string>& types, std::string& error) {
    std::map<std::string, std::string> read;
    error.clear();
    if (!text.empty()) {
        const auto parsed = nlohmann::json::parse(text, nullptr, false);
        bool readable = parsed.is_object();
        if (readable)
            for (const auto& [column, type] : parsed.items()) {
                readable = readable && type.is_string() && !type.get_ref<const std::string&>().empty();
                if (readable) read[column] = type.get<std::string>();
            }
        if (!readable) {
            error = "The types chosen for the columns cannot be read (column_types is not a list of columns and their types). "
                    "Choose them again on the Data Input.";
            return false;
        }
    }
    types = std::move(read);
    return true;
}

std::vector<std::string> ColumnsAsWritten(const std::map<std::string, std::string>& data_input) {
    std::map<std::string, std::string> types;
    std::string error;
    const auto chosen = data_input.find(kColumnTypesParameter);
    if (chosen == data_input.end() || !ReadColumnTypes(chosen->second, types, error)) return {};
    return ColumnsReadAsWritten(types);
}

std::vector<std::string> ColumnsReadAsWritten(const std::map<std::string, std::string>& types) {
    std::vector<std::string> columns;
    for (const auto& [column, type] : types)
        if (const auto entry = TypesOfData::Instance().Find(type); entry && entry->as_written) columns.push_back(column);
    return columns;
}

std::string ColumnReadingText(const ColumnReadings& readings) {
    ColumnReadings written = readings;
    std::erase_if(written, [](const auto& column) { return column.second.empty(); });
    if (written.empty()) return {};
    return nlohmann::json(written).dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

bool ReadColumnReading(const std::string& text, ColumnReadings& readings, std::string& error) {
    ColumnReadings read;
    error.clear();
    if (!text.empty()) {
        const auto parsed = nlohmann::json::parse(text, nullptr, false);
        bool readable = parsed.is_object();
        if (readable)
            for (const auto& [column, settings] : parsed.items()) {
                readable = readable && settings.is_object();
                if (!readable) break;
                for (const auto& [name, value] : settings.items()) {
                    readable = readable && value.is_string();
                    if (readable) read[column][name] = value.get<std::string>();
                }
            }
        if (!readable) {
            error = "How the columns are read cannot be read (column_reading is not a list of columns and their settings). "
                    "Set it again on the Data Input.";
            return false;
        }
    }
    readings = std::move(read);
    return true;
}

SetColumns TableColumns(const arrow::Schema& schema, const ColumnSettings& settings, const std::vector<ColumnSample>* samples) {
    if (!samples) return TableColumns(schema, settings, std::function<std::string(size_t)>());
    return TableColumns(schema, settings, [samples](size_t column) {
        const std::vector<TypeChoice> guesses = column < samples->size() ? TypesOfColumn((*samples)[column]) : std::vector<TypeChoice>();
        return guesses.empty() ? std::string() : guesses.front().type->id;
    });
}

SetColumns TableColumns(const arrow::Schema& schema, const ColumnSettings& settings, const std::function<std::string(size_t)>& best) {
    const std::unordered_set<std::string_view> kept_out(settings.kept_out.begin(), settings.kept_out.end());
    SetColumns set(static_cast<size_t>(schema.num_fields()));
    for (size_t i = 0; i < set.size(); ++i) {
        SetColumn& column = set[i];
        const auto& field = schema.field(static_cast<int>(i));
        column.name = field->name();
        // Of two columns of one name the first is the label, or the target.
        const auto first = [&] { return FindColumn(set, column.name) == static_cast<int>(i); };
        column.label = !settings.label.empty() && column.name == settings.label && first();
        const auto target = std::find(settings.more_targets.begin(), settings.more_targets.end(), column.name);
        if (target != settings.more_targets.end() && !column.label && first()) column.target = static_cast<size_t>(target - settings.more_targets.begin()) + 1;
        column.in_use = column.label || column.target > 0 || !kept_out.count(column.name);
        if (const auto chosen = settings.types.find(column.name); chosen != settings.types.end()) {
            column.type = chosen->second;
            column.known = SetColumn::Known::Chosen;
            continue;
        }
        const auto stored = TypesOfData::Instance().ToldByStorage(field->type());
        if (stored && !(column.label && best)) {
            column.type = stored->id;
            column.known = SetColumn::Known::Stored;
        } else if (best) {
            column.type = best(i);
            if (!column.label && ReadsTogether(column.type)) column.in_use = false;
        }
    }
    return set;
}

SetColumns FolderColumns(const std::string& type, bool classes) {
    SetColumns set;
    set.push_back({kFilesColumn, type, SetColumn::Known::Stored, true, false});
    if (classes) set.push_back({kFolderColumn, kCategoryType, SetColumn::Known::Stored, true, true});
    return set;
}

std::string PinsText(const std::vector<DataPin>& pins) {
    std::string text;
    for (const DataPin& pin : pins) {
        text += (text.empty() ? "" : "; ") + NameText(pin.name) + ": " + NameText(pin.type) + "(";
        if (pin.from == DataPin::From::Together) text += kEvery;
        if (pin.from == DataPin::From::Label) text += kLabelColumn;
        if (pin.from == DataPin::From::Columns)
            for (size_t i = 0; i < pin.columns.size(); ++i) text += (i ? ", " : "") + NameText(pin.columns[i]);
        text += ")";
        if (!pin.shorter_rows.empty()) text += " shorter=" + pin.shorter_rows;
        if (pin.cut_after > 0) text += " cut=" + std::to_string(pin.cut_after);
        if (pin.stored_as) text += std::string(" as=") + StoredTypeId(*pin.stored_as);
    }
    return text;
}

bool ParsePins(const std::string& text, std::vector<DataPin>& pins, std::string& error) {
    std::vector<DataPin> read;
    error.clear();
    if (!PinsReader(text).Read(read, error)) return false;
    pins = std::move(read);
    return true;
}

std::vector<DataPin> ReadablePins(const std::string& text) { return PinsReader(text).ReadWhatCan(); }

std::string PinsProblem(const std::vector<DataPin>& pins) {
    if (pins.empty()) return "The Data Loader has no pins. Add one, or match them to the data again.";
    std::unordered_set<std::string_view> names;
    for (size_t i = 0; i < pins.size(); ++i) {
        const DataPin& pin = pins[i];
        if (Trimmed(pin.name).empty()) return "Pin " + std::to_string(i + 1) + " of the Data Loader has no name. Give it one.";
        if (!names.insert(pin.name).second) return "Two pins of the Data Loader are named " + Quoted(pin.name) + ". Rename one of them.";
        const auto type = TypesOfData::Instance().Find(pin.type);
        const std::string which = "Pin " + Quoted(pin.name);
        if (!type)
            return which + " gives data of the type " + Quoted(pin.type) +
                   ", which is not there. Turn on the plugin that adds it, or choose another type.";
        const std::string is = which + " is " + type->word;
        if (!type->columns_together && pin.from == DataPin::From::Together)
            return is + ", whose columns have a pin each. Choose its column.";
        if (!type->columns_together && pin.columns.size() > 1) return is + " and reads one column. Choose one of " + NamesText(pin.columns) + ".";
        if (!pin.shorter_rows.empty() && !type->FindShorterRows(pin.shorter_rows))
            return is + ", which cannot fill up shorter rows with " + Quoted(pin.shorter_rows) + ". Choose another way.";
        if (pin.cut_after > 0 && type->cut_unit.empty()) return is + ", whose rows are not cut. Set Cut after to never.";
        if (pin.cut_after < 0 || pin.cut_after > kMostCutAfter)
            return is + " and cannot be cut after " + std::to_string(pin.cut_after) + ". Set Cut after to never or to 1 to " + std::to_string(kMostCutAfter) + ".";
        if (pin.stored_as && std::find(type->stored_as.begin(), type->stored_as.end(), *pin.stored_as) == type->stored_as.end())
            return is + ", which is not stored as " + StoredTypeId(*pin.stored_as) + ". Choose another Stored as.";
    }
    return {};
}

std::vector<DataPin> DataAndLabels(const SetColumns& set) {
    DataPin data;
    data.name = kDataPin;
    data.type = kNumbersType;
    data.from = DataPin::From::Together;
    const auto together = std::find_if(set.begin(), set.end(), GoesTogether);
    if (together != set.end()) {
        data.type = together->type;
    } else {
        for (size_t i = 0; i < set.size() && data.columns.empty(); ++i) {
            if (!IsNamedInput(set, i)) continue;
            data.type = set[i].type;
            data.from = DataPin::From::Columns;
            data.columns = {set[i].name};
        }
    }
    return {std::move(data), LabelPin(kLabelsPin, set)};
}

std::vector<DataPin> PinsForSet(const SetColumns& set) {
    std::vector<DataPin> pins;
    AddUnread(pins, set);
    const auto inputs = std::count_if(pins.begin(), pins.end(), [](const DataPin& p) { return p.from != DataPin::From::Label; });
    return inputs > 1 ? pins : DataAndLabels(set);
}

std::string FreePinName(const std::string& name, const std::vector<DataPin>& pins) {
    return FreeName(name, NamesOf(pins));
}

std::vector<int> ColumnsOfPin(const std::vector<DataPin>& pins, size_t pin, const SetColumns& set) {
    std::vector<int> columns;
    if (pin >= pins.size()) return columns;
    const DataPin& reading = pins[pin];
    if (reading.from == DataPin::From::Label) {
        const int label = LabelColumn(set);
        if (label < 0) return columns;
        for (size_t i = 0; i < set.size(); ++i)
            if (set[i].target > 0) columns.push_back(static_cast<int>(i));
        std::sort(columns.begin(), columns.end(), [&](int a, int b) { return set[static_cast<size_t>(a)].target < set[static_cast<size_t>(b)].target; });
        columns.insert(columns.begin(), label);
    } else if (reading.from == DataPin::From::Columns) {
        for (const std::string& name : reading.columns)
            if (const int at = FindColumn(set, name); at >= 0) columns.push_back(at);
    } else {
        const std::vector<bool> named = NamedColumns(pins, set);
        for (size_t i = 0; i < set.size(); ++i)
            if (!named[i] && GoesTogether(set[i]) && set[i].type == reading.type) columns.push_back(static_cast<int>(i));
    }
    return columns;
}

PinsChange AddPin(std::vector<DataPin> pins, DataPin pin) {
    pin.name = FreePinName(Trimmed(pin.name).empty() ? "pin" : pin.name, pins);
    pins.push_back(std::move(pin));
    return {std::move(pins), {}, {}};
}

PinsChange RemovePin(std::vector<DataPin> pins, size_t at) {
    if (at >= pins.size()) return {std::move(pins), {}, {}};
    std::vector<int> origin;
    for (size_t i = 0; i < pins.size(); ++i)
        if (i != at) origin.push_back(static_cast<int>(i));
    std::vector<PinMove> moves = MovesOf(pins.size(), origin);
    pins.erase(pins.begin() + static_cast<std::ptrdiff_t>(at));
    return {std::move(pins), std::move(moves), {}};
}

PinsChange MovePin(std::vector<DataPin> pins, size_t from, size_t to) {
    if (from >= pins.size() || to >= pins.size()) return {std::move(pins), {}, {}};
    std::vector<int> origin(pins.size());
    for (size_t i = 0; i < origin.size(); ++i) origin[i] = static_cast<int>(i);
    const auto move = [&](auto& list) {
        const auto at = list.begin();
        const auto f = static_cast<std::ptrdiff_t>(from), t = static_cast<std::ptrdiff_t>(to);
        if (from < to) std::rotate(at + f, at + f + 1, at + t + 1);
        else std::rotate(at + t, at + f, at + f + 1);
    };
    move(origin);
    move(pins);
    std::vector<PinMove> moves = MovesOf(pins.size(), origin);
    return {std::move(pins), std::move(moves), {}};
}

PinsChange MatchPins(const std::vector<DataPin>& pins, const SetColumns& set, const std::vector<bool>& wired) {
    PinsChange change;
    std::vector<int> origin;
    const bool any_wired = std::find(wired.begin(), wired.end(), true) != wired.end();
    std::vector<DataPin> fresh = PinsForSet(set);
    // Data and Labels follow the set, unless the user chose Data's columns.
    if (pins.empty() || (IsDataAndLabels(pins) && !HasColumn(pins[0], set, true) && (IsDataAndLabels(fresh) || !any_wired))) {
        for (DataPin& pin : fresh) {
            const auto same = std::find_if(pins.begin(), pins.end(), [&](const DataPin& p) { return p.name == pin.name; });
            origin.push_back(same == pins.end() ? -1 : static_cast<int>(same - pins.begin()));
            if (same == pins.end() || same->type != pin.type) continue;
            pin.shorter_rows = same->shorter_rows;
            pin.cut_after = same->cut_after;
            pin.stored_as = same->stored_as;
        }
        change.pins = std::move(fresh);
    } else {
        std::vector<bool> read(set.size(), false);
        for (size_t i = 0; i < pins.size(); ++i)
            for (const int column : ColumnsOfPin(pins, i, set)) read[static_cast<size_t>(column)] = true;
        const std::vector<int> taken = ColumnsTaken(pins, set, read);
        const bool stay_two = IsDataAndLabels(pins) && IsDataAndLabels(fresh);
        for (size_t i = 0; i < pins.size(); ++i) {
            DataPin pin = pins[i];
            const std::string which = "Pin " + Quoted(pin.name);
            bool reads = true;
            if (pin.from == DataPin::From::Columns) {
                std::vector<std::string> there;
                for (const std::string& name : pin.columns)
                    if (const int at = FindColumn(set, name); at >= 0 && set[static_cast<size_t>(at)].in_use) there.push_back(name);
                if (there.empty()) {
                    if (taken[i] >= 0) {
                        const std::string& name = set[static_cast<size_t>(taken[i])].name;
                        change.reports.push_back(which + " now reads column " + Quoted(name) +
                                                 (pin.columns.empty() ? "." : ": the data has no " + NamesText(pin.columns) + "."));
                        pin.columns = {name};
                    } else {
                        reads = pin.columns.empty();  // one made by hand waits for its column
                    }
                } else {
                    if (!IsWired(wired, i)) pin.columns = there;
                    const SetColumn& column = set[static_cast<size_t>(FindColumn(set, there.front()))];
                    if (there.size() == 1 && column.known == SetColumn::Known::Chosen && !column.type.empty() && column.type != pin.type) {
                        pin.type = column.type;
                        KeepSettingsOfType(pin);
                        const auto type = TypesOfData::Instance().Find(pin.type);
                        if (type && !type->columns_together) pin.columns = there;
                        change.reports.push_back(which + " is " + (type ? type->word : pin.type) + " now, as its column.");
                    }
                }
            } else {
                reads = !ColumnsOfPin(pins, i, set).empty();
                if (pin.from == DataPin::From::Label && reads) {
                    const std::string type = LabelPin(pin.name, set).type;
                    if (type != pin.type) {
                        pin.type = type;
                        KeepSettingsOfType(pin);
                    }
                }
            }
            const bool stays = IsWired(wired, i) || (stay_two && pin.from == DataPin::From::Label);
            if (!reads && !stays) {
                change.reports.push_back(which + " is removed: the data has no column for it, and nothing was wired to it.");
                continue;
            }
            origin.push_back(static_cast<int>(i));
            change.pins.push_back(std::move(pin));
        }
        AddUnread(change.pins, set);
        origin.resize(change.pins.size(), -1);
        if (change.pins.empty()) change.pins = std::move(fresh);
    }
    origin.resize(change.pins.size(), -1);
    change.moves = MovesOf(pins.size(), origin);

    std::vector<bool> wired_now(change.pins.size(), false);
    for (size_t i = 0; i < origin.size(); ++i)
        if (origin[i] >= 0) wired_now[i] = IsWired(wired, static_cast<size_t>(origin[i]));
    for (std::string& problem : WiredPinProblems(change.pins, set, wired_now)) change.reports.push_back(std::move(problem));
    return change;
}

std::vector<std::string> WiredPinProblems(const std::vector<DataPin>& pins, const SetColumns& set, const std::vector<bool>& wired) {
    std::vector<std::string> problems;
    for (size_t i = 0; i < pins.size(); ++i) {
        if (!IsWired(wired, i)) continue;
        const DataPin& pin = pins[i];
        const std::string which = "Pin " + Quoted(pin.name) + " is wired and ";
        const std::string wires = ", or remove its wires.";
        if (pin.from == DataPin::From::Label) {
            if (LabelColumn(set) < 0) problems.push_back(which + "gives the label, and none is chosen: choose the label on the Data Input" + wires);
        } else if (pin.from == DataPin::From::Together) {
            const auto type = TypesOfData::Instance().Find(pin.type);
            if (ColumnsOfPin(pins, i, set).empty())
                problems.push_back(which + "reads the columns of type " + (type ? type->word : Quoted(pin.type)) +
                                   ", and the data has none in use: turn one on on the Data Input" + wires);
        } else if (pin.columns.empty()) {
            problems.push_back(which + "reads no column: choose one" + wires);
        } else {
            std::vector<std::string> gone, off;
            for (const std::string& name : pin.columns) {
                const int at = FindColumn(set, name);
                if (at < 0) gone.push_back(name);
                else if (!set[static_cast<size_t>(at)].in_use) off.push_back(name);
            }
            if (!gone.empty()) problems.push_back(which + "reads " + NamesText(gone) + ", which the data does not have: choose another column" + wires);
            if (!off.empty()) problems.push_back(which + "reads " + NamesText(off) + ", which is turned off on the Data Input: turn it on" + wires);
        }
    }
    return problems;
}

std::vector<DataPin> RecordingPins(const RecordingColumns& columns) {
    const auto pin = [](const char* name, const char* type, const std::string& column) {
        DataPin made;
        made.name = name;
        made.type = type;
        if (!column.empty()) made.columns = {column};
        return made;
    };
    std::vector<DataPin> pins = {
        pin(kSpeechTextField, kTextType, columns.text), pin(kSpeechSpeakerField, kCategoryType, columns.speaker),
        pin(kSpeechAudioField, kSoundType, columns.audio), pin(kSpeechDurationsField, kNumberListType, columns.durations)};
    pins[3].stored_as = DataType::Int32;  // whole frames
    return pins;
}

std::map<std::string, std::string> RecordingColumnTypes(const RecordingColumns& columns) {
    std::map<std::string, std::string> types;
    for (const auto& [column, type] : {std::pair{columns.audio, kSoundType}, std::pair{columns.text, kTextType},
                                       std::pair{columns.speaker, kCategoryType}, std::pair{columns.durations, kNumberListType}})
        if (!column.empty()) types.emplace(column, type);
    return types;
}

}  // namespace cyxwiz
