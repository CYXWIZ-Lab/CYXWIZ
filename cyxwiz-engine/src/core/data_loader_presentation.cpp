#include "data_loader_presentation.h"

#include "count_text.h"
#include "graph_node_factory.h"
#include "loss_node_types.h"
#include "node_metadata_registry.h"
#include "node_value_reader.h"

#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <string_view>
#include <tuple>
#include <unordered_set>
#include <utility>

namespace cyxwiz::loader_view {

namespace {

namespace keys = loader_keys;

std::string Quoted(const std::string& name) { return "'" + name + "'"; }

std::string Trimmed(const std::string& text) {
    const size_t from = text.find_first_not_of(" \t\r\n");
    return from == std::string::npos ? std::string() : text.substr(from, text.find_last_not_of(" \t\r\n") - from + 1);
}

std::string NamesText(const std::vector<std::string>& names) {
    std::string text;
    for (const std::string& name : names) text += (text.empty() ? "" : ", ") + Quoted(name);
    return text;
}

const ParameterDefinition* Definition(const std::string& key) {
    auto& registry = NodeMetadataRegistry::Instance();
    registry.Initialize();
    const NodeMetadata* metadata = registry.GetMetadata(gui::NodeType::DataLoader);
    if (!metadata) return nullptr;
    for (const auto& parameter : metadata->parameters)
        if (parameter.name == key) return &parameter;
    return nullptr;
}

// A type's word and its place in the list, whose length is the place of one
// that is not there (its id is its word then).
std::pair<std::string, size_t> WordAndPlace(const std::string& id) {
    const auto types = TypesOfData::Instance().All();
    for (size_t i = 0; i < types.size(); ++i)
        if (types[i]->id == id) return {types[i]->word, i};
    return {id, types.size()};
}

int ColumnAt(const SetColumns& set, const std::string& name) {
    for (size_t i = 0; i < set.size(); ++i)
        if (set[i].name == name) return static_cast<int>(i);
    return -1;
}

// Which columns are the first of their name: of columns of one name a pin reads
// the first. All at once, for a table of thousands of them.
std::vector<bool> FirstOfTheirName(const SetColumns& set) {
    std::unordered_set<std::string_view> names;
    names.reserve(set.size());
    std::vector<bool> first;
    first.reserve(set.size());
    for (const SetColumn& column : set) first.push_back(names.insert(column.name).second);
    return first;
}

const SetColumn* LabelOf(const SetColumns& set) {
    const auto label = std::find_if(set.begin(), set.end(), [](const SetColumn& column) { return column.label; });
    return label == set.end() ? nullptr : &*label;
}

bool IsRunsOwn(const std::string& column) { return column.rfind("__", 0) == 0; }

// A row that is filled up to another's length, of a pin or of the set.
bool HasFilledRows(const Settings& settings, const Facts& facts) {
    std::vector<DataPin> pins;
    std::string error;
    ParsePins(settings.Text(kPinsParameter), pins, error);
    const auto fills = [](const std::string& id) {
        const auto type = TypesOfData::Instance().Find(id);
        return type && type->join == TypeOfData::Join::Fill;
    };
    if (!pins.empty()) return std::any_of(pins.begin(), pins.end(), [&](const DataPin& pin) { return fills(pin.type); });
    return std::any_of(facts.set.begin(), facts.set.end(),
                       [&](const SetColumn& column) { return column.in_use && !column.label && fills(column.type); });
}

std::string ReadsText(const std::vector<DataPin>& pins, size_t at, const SetColumns& set) {
    const DataPin& pin = pins[at];
    if (pin.from == DataPin::From::Label) {
        const std::vector<int> columns = ColumnsOfPin(pins, at, set);
        if (columns.empty()) return "the label column";
        std::vector<std::string> names;
        for (const int column : columns) names.push_back(set[static_cast<size_t>(column)].name);
        std::string text = "the label column " + Quoted(names.front());
        names.erase(names.begin());
        // What the loss reads after it.
        if (names.size() > 8) text += ", with " + CountText(names.size()) + " more, " + Quoted(names.front()) + " to " + Quoted(names.back());
        else if (!names.empty()) text += ", with " + NamesText(names);
        return text;
    }
    if (pin.from == DataPin::From::Together) {
        const std::vector<int> columns = ColumnsOfPin(pins, at, set);
        if (columns.size() == 1) return "column " + Quoted(set[static_cast<size_t>(columns.front())].name);
        return columns.empty() ? "every column of its type" : CountText(columns.size()) + " columns";
    }
    if (pin.columns.empty()) return "no column chosen";
    if (pin.columns.size() == 1) return "column " + Quoted(pin.columns.front());
    return pin.columns.size() > 3 ? CountText(pin.columns.size()) + " columns" : "columns " + NamesText(pin.columns);
}

void TakeType(DataPin& pin, const std::string& type) {
    if (pin.type == type) return;
    pin.type = type;
    pin.shorter_rows.clear();
    pin.cut_after = 0;
    pin.stored_as.reset();
}

// The column that says what types a pin can be: its first.
int ColumnOf(const DataPin& pin, const SetColumns& set) {
    if (pin.from == DataPin::From::Columns) return pin.columns.empty() ? -1 : ColumnAt(set, pin.columns.front());
    for (size_t i = 0; i < set.size(); ++i)
        if (pin.from == DataPin::From::Label ? set[i].label : set[i].in_use && !set[i].label && set[i].type == pin.type)
            return static_cast<int>(i);
    return -1;
}

bool CanRead(const Facts& facts, int column, const std::string& type) {
    if (column < 0 || static_cast<size_t>(column) >= facts.readable_as.size()) return true;
    const auto& types = facts.readable_as[static_cast<size_t>(column)];
    return types.empty() || std::find(types.begin(), types.end(), type) != types.end();
}

}  // namespace

// --- Settings -------------------------------------------------------------

std::string MissingMeans(const std::string& key) {
    const ParameterDefinition* definition = Definition(key);
    if (!definition) return {};
    return definition->absent_value.empty() ? definition->default_value : definition->absent_value;
}

Settings::Settings(std::map<std::string, std::string> saved) : saved_(std::move(saved)) {}

std::string Settings::Text(const std::string& key) const {
    if (const auto edit = edits_.find(key); edit != edits_.end()) return edit->second ? *edit->second : MissingMeans(key);
    const auto saved = saved_.find(key);
    return saved == saved_.end() || saved->second.empty() ? MissingMeans(key) : saved->second;
}

int Settings::Int(const std::string& key) const {
    int value = 0;
    if (ReadNodeNumber(Text(key), value) || ReadNodeNumber(MissingMeans(key), value)) return value;
    return 0;
}

double Settings::Number(const std::string& key) const {
    double value = 0.0;
    if (ReadNodeNumber(Text(key), value) || ReadNodeNumber(MissingMeans(key), value)) return value;
    return 0.0;
}

void Settings::Set(const std::string& key, const std::string& value) {
    edits_.erase(key);
    if (value != Text(key)) edits_[key] = value;
}

void Settings::Set(const std::string& key, double value) { Set(key, fmt::format("{}", value)); }

void Settings::Remove(const std::string& key) {
    edits_.erase(key);
    if (saved_.count(key) > 0) edits_[key] = std::nullopt;
}

void Settings::WriteTo(std::map<std::string, std::string>& parameters) const {
    for (const auto& [key, value] : edits_) {
        if (value) parameters[key] = *value;
        else parameters.erase(key);
    }
}

std::map<std::string, std::string> Settings::Values() const {
    std::map<std::string, std::string> values = saved_;
    WriteTo(values);
    return values;
}

Meaning MeaningOf(const std::string& key, const Settings& settings, const Facts& facts) {
    // Read only beside another setting: locked until that one is chosen.
    const auto beside = [](const char* words) { return Meaning{std::string("Read with ") + words + ".", true}; };
    const auto nothing = [&](std::string reason) {
        const std::string value = settings.Text(key);
        const bool off = value == MissingMeans(key) || value.empty() || value == "0" || value == "false" || value == "rows";
        return Meaning{std::move(reason), off};
    };
    if (key == keys::kRowsShare && settings.Text(keys::kRowsToUse) != "share") return beside("Rows to use: A share");
    if (key == "resume_checkpoint_every_minutes" && settings.Int("keep_resume_checkpoints") <= 0)
        return beside("Keep resume checkpoints");
    if (key == keys::kSimilarLengths || key == keys::kBatchBy || key == keys::kBatchLength) {
        if (facts.loaded && !facts.set.empty() && (facts.one_length || !HasFilledRows(settings, facts))) {
            Meaning none = nothing("Every row has one size here, so nothing is filled up.");
            // On is what a new node has, and it changes nothing here.
            if (key == keys::kSimilarLengths) none.locked = true;
            return none;
        }
        if (key == keys::kBatchLength && settings.Text(keys::kBatchBy) != "length") return beside("Count by: Length");
        return {};
    }
    const bool balance = key == "balance_mode" || key == "balance_target" || key == "balance_seed";
    if (key == keys::kRowsPerClass || key == "balance_classes" || balance) {
        if (facts.loaded && !facts.no_classes.empty()) return nothing("There are no classes here: " + facts.no_classes + ".");
        if (balance && !settings.On("balance_classes")) return beside("Balance training classes");
        return {};
    }
    if (key == keys::kViewsPerRow && facts.random && !*facts.random)
        return nothing("No step of the graph changes a row at random, so the copies would be equal.");
    if (key == keys::kWeightColumn && facts.loaded) {
        if (!facts.table) return nothing("Only a table has a column that says how often a row is drawn.");
        if (facts.number_columns.empty()) return nothing("The data has no number column.");
    }
    return {};
}

std::string Conflict(const Settings& settings) {
    std::string error;
    const LoaderSettings read = ReadLoaderSettings(settings.Values(), error);
    if (!error.empty()) return error + ".";
    return LoaderSettingsConflict(read, settings.On("balance_classes"), settings.Int("batch_size"));
}

std::string BalanceMode(const Settings& settings) {
    if (!settings.On("balance_classes")) return "none";
    // As Compile reads it: any case, and with a space.
    std::string mode = settings.Text("balance_mode");
    for (char& c : mode) c = c == ' ' ? '_' : c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
    return mode.empty() || mode == "none" ? "oversample" : mode;
}

void ChooseBalanceMode(Settings& settings, const std::string& mode) {
    if (mode == BalanceMode(settings)) return;
    settings.Set("balance_classes", mode != "none");
    settings.Set("balance_mode", mode);
}

StopAfter StopAfterOf(const Settings& settings) {
    if (settings.Int(keys::kStopAfterSteps) > 0) return StopAfter::Steps;
    return settings.Int(keys::kStopAfterMinutes) > 0 ? StopAfter::Minutes : StopAfter::AllEpochs;
}

void ChooseStopAfter(Settings& settings, StopAfter choice) {
    if (choice == StopAfterOf(settings)) return;
    settings.Set(keys::kStopAfterSteps, choice == StopAfter::Steps ? 1000 : 0);
    settings.Set(keys::kStopAfterMinutes, choice == StopAfter::Minutes ? 60 : 0);
}

std::string AlsoStopsAfter(const Settings& settings) {
    const int minutes = settings.Int(keys::kStopAfterMinutes);
    if (StopAfterOf(settings) != StopAfter::Steps || minutes <= 0) return {};
    return "or after " + CountText(static_cast<uint64_t>(minutes)) + (minutes == 1 ? " minute" : " minutes") +
           ", whichever comes first";
}

std::string BatchesAnEpochText(const Settings& settings, const Facts& facts) {
    // As row_order.h makes an epoch: one batch, or one round of the rows, is
    // gone through again when more batches are asked for.
    if (const int batches = settings.Int(keys::kBatchesPerEpoch); batches > 0)
        return CountText(static_cast<uint64_t>(batches)) + (batches == 1 ? " batch per epoch" : " batches per epoch");
    if (settings.Text(keys::kRowsToUse) == "one_batch") return "1 batch per epoch";
    int batch_size = settings.Int("batch_size");
    if (facts.rows <= 0 || batch_size < 1) return {};
    if (settings.Text(keys::kBatchBy) == "length") return "as many batches per epoch as the lengths fill";
    // The weighted sampler alone draws as many rows as there are.
    if (const std::string balance = BalanceMode(settings);
        balance != "none" && balance != "weighted_sampler" && facts.no_classes.empty())
        return "as many batches per epoch as the balanced classes fill";
    double rows = static_cast<double>(facts.rows) * facts.train_share;
    if (settings.Text(keys::kRowsToUse) == "share") rows *= settings.Number(keys::kRowsShare);
    bool drop_last = settings.On("drop_last");
    const int per_class = settings.Int(keys::kRowsPerClass);
    if (per_class > 0) {
        batch_size = std::max(1, batch_size / per_class) * per_class;  // whole classes, and every batch is full
        drop_last = false;
    }
    const double batches = drop_last ? std::floor(rows / batch_size) : std::ceil(rows / batch_size);
    // Data of fewer classes than fit in a batch makes more, smaller ones.
    return (per_class > 0 ? "at least " : "about ") + CountText(static_cast<uint64_t>(std::max(0.0, batches))) + (batches == 1.0 ? " batch per epoch" : " batches per epoch");
}

std::string SimilarLengthsText(double as_they_come, double similar) {
    const auto percent = [](double share) { return fmt::format("{:.1f} %", share * 100.0); };
    if (as_they_come >= 0.0 && similar >= 0.0)
        return "for this data: " + percent(as_they_come) + " filler becomes " + percent(similar) + " (see the batch)";
    if (as_they_come >= 0.0) return "without it " + percent(as_they_come) + " of this data's batches is filler (see the batch)";
    if (similar >= 0.0) return "with it " + percent(similar) + " of this data's batches is filler (see the batch)";
    return "rows of about one length share a batch, so less of it is filler; See a batch measures it";
}

std::string DescriptionText(const Settings& settings) {
    std::string text = "epochs=" + settings.Text("epochs") + ", batch=" + settings.Text("batch_size") +
                       (settings.On("shuffle") ? ", shuffled" : ", ordered");
    if (settings.On("balance_classes")) text += ", balanced=" + BalanceMode(settings);
    return text;
}

// --- Pins -----------------------------------------------------------------

NodePins PinsOf(const gui::MLNode& loader, const Facts& facts, const RecordingColumns& recordings) {
    NodePins node;
    if (gui::HasSavedPins(loader)) {
        node.saved = true;
        const std::string& list = loader.parameters.at(kPinsParameter);
        std::string error;
        node.pins = ReadablePins(list);  // as its pins on the canvas
        if (ParsePins(list, node.pins, error)) node.problem = PinsProblem(node.pins);
        else node.problem = error + " Match them to the data again.";
        if (!node.pins.empty()) return node;
    } else if (gui::IsPairedSpeechDataLoader(loader)) {
        node.fixed = true;
        node.pins = RecordingPins(recordings);
        return node;
    }
    node.pins = DataAndLabels(facts.set);
    return node;
}

PinsDraft::PinsDraft(std::vector<DataPin> pins) : first_(pins), pins_(std::move(pins)) {
    before_.resize(pins_.size());
    for (size_t i = 0; i < before_.size(); ++i) before_[i] = static_cast<int>(i);
}

void PinsDraft::Take(const PinsChange& change) {
    std::vector<int> before(change.pins.size(), -1);
    for (size_t i = 0; i < before_.size(); ++i) {
        const auto move = std::find_if(change.moves.begin(), change.moves.end(),
                                       [&](const PinMove& m) { return m.from == static_cast<int>(i); });
        const int to = move == change.moves.end() ? static_cast<int>(i) : move->to;
        if (to >= 0 && static_cast<size_t>(to) < before.size()) before[static_cast<size_t>(to)] = before_[i];
    }
    pins_ = change.pins;
    before_ = std::move(before);
}

void PinsDraft::Edit(size_t at, DataPin pin) {
    if (at < pins_.size()) pins_[at] = std::move(pin);
}

PinsChange PinsDraft::Change() const {
    PinsChange change;
    change.pins = pins_;
    std::vector<int> to(first_.size(), -1);
    for (size_t i = 0; i < before_.size(); ++i)
        if (before_[i] >= 0) to[static_cast<size_t>(before_[i])] = static_cast<int>(i);
    for (size_t i = 0; i < to.size(); ++i)
        if (to[i] != static_cast<int>(i)) change.moves.push_back({static_cast<int>(i), to[i]});
    return change;
}

std::string CheckedPinName(const std::vector<DataPin>& pins, size_t at, const std::string& typed, std::string& problem) {
    const std::string name = Trimmed(typed);
    problem.clear();
    if (name.empty()) problem = "A pin needs a name.";
    for (size_t i = 0; i < pins.size(); ++i)
        if (i != at && pins[i].name == name) problem = "Another pin is named " + Quoted(name) + ".";
    return name;
}

DataPin WithType(const DataPin& pin, const std::string& type) {
    DataPin changed = pin;
    if (changed.type == type) return changed;
    TakeType(changed, type);
    const auto entry = TypesOfData::Instance().Find(type);
    // The columns read together have no name to keep, and one of several is not known.
    if (changed.from == DataPin::From::Together || (changed.columns.size() > 1 && !(entry && entry->columns_together))) {
        changed.columns.clear();
        changed.from = entry && entry->columns_together ? DataPin::From::Together : DataPin::From::Columns;
    }
    return changed;
}

std::vector<ColumnChoice> ColumnChoices(const std::vector<DataPin>& pins, size_t at, const Facts& facts) {
    std::vector<ColumnChoice> choices;
    if (at >= pins.size()) return choices;
    const DataPin& pin = pins[at];
    using From = DataPin::From;
    const auto type = TypesOfData::Instance().Find(pin.type);
    if (type && type->columns_together)
        choices.push_back({"Every column of type " + type->word + " that no other pin reads", From::Together, {}, pin.from == From::Together, {}});
    const SetColumn* label = LabelOf(facts.set);
    choices.push_back({"The label column", From::Label, {}, pin.from == From::Label,
                       label ? Quoted(label->name) + " now" : "none is chosen on the Data Input"});
    const std::vector<bool> first = FirstOfTheirName(facts.set);
    for (size_t i = 0; i < facts.set.size(); ++i) {
        const SetColumn& column = facts.set[i];
        if (IsRunsOwn(column.name) || !first[i]) continue;
        std::string note = column.type.empty() ? "no type reads it" : WordAndPlace(column.type).first;
        if (column.name == facts.weight_column) note += ", the Weight column";
        else if (column.target > 0) note += ", read by the loss with the label";
        else if (!column.in_use) note += ", not in use on the Data Input";
        const bool chosen = pin.from == From::Columns && std::find(pin.columns.begin(), pin.columns.end(), column.name) != pin.columns.end();
        choices.push_back({column.name, From::Columns, column.name, chosen, std::move(note)});
    }
    return choices;
}

DataPin WithColumn(const DataPin& pin, const ColumnChoice& choice, const Facts& facts) {
    DataPin changed = pin;
    changed.from = choice.from;
    if (choice.from != DataPin::From::Columns) {
        changed.columns.clear();
        const SetColumn* label = LabelOf(facts.set);
        if (choice.from == DataPin::From::Label) TakeType(changed, label && !label->type.empty() ? label->type : kCategoryType);
        return changed;
    }
    const int at = ColumnAt(facts.set, choice.column);
    const std::string type = at < 0 ? std::string() : facts.set[static_cast<size_t>(at)].type;
    const auto entry = TypesOfData::Instance().Find(pin.type);
    // A type whose columns come from one pin takes several: a choice puts one in or out.
    if (entry && entry->columns_together && type == pin.type && pin.from == DataPin::From::Columns && !pin.columns.empty()) {
        const auto there = std::find(changed.columns.begin(), changed.columns.end(), choice.column);
        if (there == changed.columns.end()) changed.columns.push_back(choice.column);
        else if (changed.columns.size() > 1) changed.columns.erase(there);
        return changed;
    }
    // A pin that waited for a column takes the type found for it.
    const bool waited = pin.from == DataPin::From::Columns && pin.columns.empty();
    changed.columns = {choice.column};
    const bool reads = at >= 0 && static_cast<size_t>(at) < facts.readable_as.size() && !facts.readable_as[static_cast<size_t>(at)].empty() &&
                       CanRead(facts, at, pin.type);
    if (!type.empty() && (waited || !reads)) TakeType(changed, type);
    return changed;
}

std::vector<TypeChoiceRow> TypeChoices(const DataPin& pin, const Facts& facts) {
    const int column = ColumnOf(pin, facts.set);
    std::vector<TypeChoiceRow> rows;
    const auto types = TypesOfData::Instance().All();
    for (size_t i = 0; i < types.size(); ++i) {
        TypeChoiceRow row{types[i]->id, types[i]->word, i, {}};
        if (!CanRead(facts, column, row.id))
            row.problem = "The cells of " + Quoted(facts.set[static_cast<size_t>(column)].name) + " are not " + row.word + ".";
        rows.push_back(std::move(row));
    }
    std::stable_partition(rows.begin(), rows.end(), [](const TypeChoiceRow& row) { return row.problem.empty(); });
    return rows;
}

DataPin PinFor(const SetColumn& column) {
    DataPin pin;
    pin.name = Trimmed(column.name);
    pin.type = column.type.empty() ? (column.label ? kCategoryType : kTextType) : column.type;
    if (column.label) pin.from = DataPin::From::Label;
    else pin.columns = {column.name};
    return pin;
}

PinsView BuildPins(const std::vector<DataPin>& pins, const std::vector<int>& outputs, const gui::MLNode& loader,
                   const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links, const Facts& facts,
                   int batch_size) {
    PinsView view;
    std::vector<bool> read(facts.set.size(), false);
    for (size_t i = 0; i < pins.size(); ++i) {
        const DataPin& pin = pins[i];
        PinRow row;
        row.at = i;
        row.name = pin.name;
        std::tie(row.type, row.type_place) = WordAndPlace(pin.type);
        row.reads = ReadsText(pins, i, facts.set);
        const std::vector<int> columns = ColumnsOfPin(pins, i, facts.set);
        for (const int column : columns) read[static_cast<size_t>(column)] = true;
        if (const auto type = TypesOfData::Instance().Find(pin.type)) {
            row.stored_as = StoredTypeId(pin.stored_as ? *pin.stored_as : type->stored_as.front());
            const std::array<size_t, 1> extents{type->columns_together ? columns.size() : 0};
            row.in_a_batch = BatchShapeText(*type, static_cast<size_t>(std::max(batch_size, 1)), extents);
            const bool fills = type->join == TypeOfData::Join::Fill;
            const ShorterRows* shorter = fills ? type->FindShorterRows(pin.shorter_rows) : nullptr;
            row.shorter_rows = shorter ? shorter->words : type->axes.empty() ? "one value a row" : "rows of one size";
            row.can_cut = !type->cut_unit.empty();
            row.cut_unit = type->cut_unit;
        }

        const int output = i < outputs.size() ? outputs[i] : -1;
        const int pin_id = output >= 0 && static_cast<size_t>(output) < loader.outputs.size()
                               ? loader.outputs[static_cast<size_t>(output)].id
                               : -1;
        bool model = false, loss = false;
        std::vector<int> reached;
        for (const auto& link : links) {
            if (pin_id < 0 || link.from_pin != pin_id) continue;
            row.wired = true;
            const auto target = std::find_if(nodes.begin(), nodes.end(), [&](const gui::MLNode& node) { return node.id == link.to_node; });
            if (target == nodes.end()) continue;
            const auto input = std::find_if(target->inputs.begin(), target->inputs.end(),
                                            [&](const gui::NodePin& p) { return p.id == link.to_pin; });
            const bool answer = IsBuiltInLossNodeType(target->type) || (input != target->inputs.end() && input->type == gui::PinType::Labels);
            (answer ? loss : model) = true;
            if (std::find(reached.begin(), reached.end(), target->id) == reached.end()) {
                reached.push_back(target->id);
                row.nodes += (row.nodes.empty() ? "" : ", ") + target->name;
            }
            row.wires += (row.wires.empty() ? "" : ", ") + Quoted(target->name) + (input == target->inputs.end() ? "" : " " + input->name);
        }
        row.wired_to = model && loss ? "the model and the loss" : model ? "the model" : loss ? "the loss" : row.wired ? "a step" : "nothing yet";
        if (row.nodes.empty()) row.nodes = row.wired_to;
        if (row.wired && facts.loaded) {
            std::vector<bool> only(pins.size(), false);
            only[i] = true;
            for (const std::string& problem : WiredPinProblems(pins, facts.set, only))
                row.problem += (row.problem.empty() ? "" : " ") + problem;
        }
        view.rows.push_back(std::move(row));
    }

    const std::vector<bool> first = FirstOfTheirName(facts.set);
    for (size_t i = 0; i < facts.set.size(); ++i) {
        const SetColumn& column = facts.set[i];
        if (read[i] || IsRunsOwn(column.name)) continue;
        UnusedColumn unused;
        unused.name = column.name;
        unused.column = i;
        if (!column.type.empty()) std::tie(unused.type, unused.type_place) = WordAndPlace(column.type);
        if (column.name == facts.weight_column) unused.note = "It is the Weight column (Balance): it says how often a row is drawn.";
        else if (column.target > 0) unused.note = "The loss reads it with the label column, at the label's pin.";
        else if (column.type.empty()) unused.note = "No type of data reads it.";
        else if (!column.in_use) unused.note = "It is not in use on the Data Input. Turn it on there.";
        else if (!first[i])
            unused.note = "Another column has the same name, and a pin reads the first.";
        view.unused.push_back(std::move(unused));
    }
    if (const size_t n = view.unused.size(); n > 0)
        view.unused_line = CountText(n) + (n == 1 ? " more column" : " more columns") + " in the file, not used";

    if (!facts.linked)
        view.note = "No data reaches this Data Loader yet. Link a Data Input to it, through a Data Split or straight.";
    else if (!facts.loaded)
        view.note = "The data of " + Quoted(facts.source) + " is not loaded. Press Apply in its dialog, and its columns are shown here.";
    return view;
}

std::vector<std::pair<std::string, std::string>> PinFacts(const PinsView& view) {
    std::vector<std::pair<std::string, std::string>> facts;
    facts.reserve(view.rows.size());
    for (const PinRow& row : view.rows) facts.emplace_back(row.name, row.type + ", wired to " + row.wired_to);
    return facts;
}

std::vector<std::string> MatchLines(const std::vector<DataPin>& pins, const PinsChange& change) {
    std::vector<std::string> lines = change.reports;
    std::vector<int> before(change.pins.size(), -1);
    for (size_t i = 0; i < pins.size(); ++i) {
        const auto move = std::find_if(change.moves.begin(), change.moves.end(),
                                       [&](const PinMove& m) { return m.from == static_cast<int>(i); });
        const int to = move == change.moves.end() ? static_cast<int>(i) : move->to;
        const std::string which = "Pin " + Quoted(pins[i].name);
        const bool told = std::any_of(change.reports.begin(), change.reports.end(),
                                      [&](const std::string& report) { return report.rfind(which + " ", 0) == 0; });
        if (to < 0) {
            if (!told) lines.push_back(which + " is removed.");
            continue;
        }
        before[static_cast<size_t>(to)] = static_cast<int>(i);
        const DataPin& now = change.pins[static_cast<size_t>(to)];
        if (!told && (now.type != pins[i].type || now.from != pins[i].from || now.columns != pins[i].columns))
            lines.push_back(which + " is " + WordAndPlace(now.type).first + " now, from " + ReadsText(change.pins, static_cast<size_t>(to), {}) + ".");
    }
    for (size_t i = 0; i < before.size(); ++i)
        if (before[i] < 0)
            lines.push_back("Pin " + Quoted(change.pins[i].name) + " is added: " + WordAndPlace(change.pins[i].type).first + ", from " +
                            ReadsText(change.pins, i, {}) + ".");
    return lines;
}

}  // namespace cyxwiz::loader_view
