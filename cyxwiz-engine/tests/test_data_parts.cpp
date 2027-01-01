// The pins of a Data Loader as data (core/data_parts.h): the saved list reads
// back whatever the names, an old graph keeps Data and Labels where its links
// expect them, no edit moves a link without saying so, and a wired pin is never
// taken away.

#include "data_column_test_util.h"

#include "core/data_parts.h"
#include "core/graph_node_factory.h"
#include "core/label_column_resolver.h"

#include <algorithm>
#include <random>

using namespace cyxwiz;
using namespace data_columns_test;

namespace {

using From = DataPin::From;
using Known = SetColumn::Known;

DataPin Pin(const std::string& name, const std::string& type, std::vector<std::string> columns) {
    DataPin pin;
    pin.name = name;
    pin.type = type;
    pin.columns = std::move(columns);
    return pin;
}
DataPin Pin(const std::string& name, const std::string& type, From from) {
    DataPin pin = Pin(name, type, std::vector<std::string>{});
    pin.from = from;
    return pin;
}

SetColumn Col(const std::string& name, const std::string& type, Known known = Known::Guessed) { return {name, type, known, true, false}; }
SetColumn Label(const std::string& name, const std::string& type) { return {name, type, Known::Guessed, true, true}; }

std::vector<std::string> NamesOf(const std::vector<DataPin>& pins) {
    std::vector<std::string> names;
    for (const DataPin& pin : pins) names.push_back(pin.name);
    return names;
}

using Names = std::vector<std::string>;
using Moves = std::vector<PinMove>;

std::vector<DataPin> Parsed(const std::string& text) {
    std::vector<DataPin> pins;
    std::string error;
    if (!ParsePins(text, pins, error)) std::printf("       %s\n", error.c_str());
    return pins;
}

void TestSavedList() {
    const std::string text = "text: text(text) shorter=set cut=200; speaker: category(speaker); audio: sound(file); durations: number_list(durations) as=int32";
    const auto pins = Parsed(text);
    Check(PinsText(pins) == text, "a list is written as it was read");
    Check(pins.size() == 4 && pins[0].cut_after == 200 && pins[0].shorter_rows == "set" && pins[3].stored_as == DataType::Int32, "with its settings");
    Check(PinsProblem(pins).empty(), "and can be used: " + PinsProblem(pins));
    const auto usual = Parsed("Data: numbers(*); Labels: category(*label)");
    Check(usual.size() == 2 && usual[0].from == From::Together && usual[1].from == From::Label, "(*) reads the type's columns, (*label) the label");

    const std::vector<std::string> odd = {"",        " ",      "a b",   " edges ",   "say \"hi\"", "\"",          "a;b",      "x: y(z)", "k=v",
                                          "a,b",     "*",      "*label", "Gr\xC3\xB6\xC3\x9F" "e", "tab\there", "two\nlines", "(", "caf\xC3\xA9 *", "''"};
    bool same = true;
    for (const std::string& name : odd) {
        const std::vector<DataPin> list = {Pin(name, "text", {name, "plain", name + name}), Pin("last", "numbers", From::Together)};
        const bool back = Parsed(PinsText(list)) == list;
        if (!back) std::printf("       not read back: %s\n", PinsText(list).c_str());
        same = same && back;
    }
    Check(same, "names with quotes, marks, spaces, line ends and umlauts are read back");
    DataPin waiting = Pin("new", "picture", std::vector<std::string>{});
    Check(Parsed(PinsText({waiting})) == std::vector<DataPin>{waiting}, "a pin that waits for its column is kept");
}

void TestBrokenList() {
    const std::pair<const char*, const char*> broken[] = {
        {"", "no name"}, {"text", "':' is missing"}, {"text: text", "'(' is missing"}, {"text: text(a", "')' is missing"}, {"text: (a)", "no type"},
        {"text: text(a);", "no name"}, {"text: text(\"a)", "not closed"}, {"text: text(a) cut=0", "1 or more"}, {"text: text(a) cut=-5", "1 or more"},
        {"text: text(a) cut=12x", "1 or more"}, {"text: text(a) cut=99999999999", "1 or more"}, {"text: text(a) cut=5 cut=6", "twice"},
        {"text: text(a) as=int8", "must be float32"}, {"text: text(a) colour=red", "does not know"}, {"text: text(a) shorter=", "does not know"},
        {"text: text(*, a)", "not a mix"}, {"text: text(a, *)", "not a mix"}, {"text: text(*every)", "not a mix"}, {"text: text(a,,b)", "without a name"},
        {"{\"text\": 1}", "':' is missing"}};
    for (const auto& [text, why] : broken) {
        std::vector<DataPin> pins = {Pin("kept", "text", {"a"})};
        std::string error;
        const bool read = ParsePins(text, pins, error);
        Check(!read && Has(error, why) && Has(error, "character") && pins.size() == 1 && pins[0].name == "kept", std::string("'") + text + "': " + error);
    }
    // Every way to cut a good list short is refused or a whole shorter list;
    // none is read past its end.
    const std::string whole = "\"a \"\"b\"\"\": text(\"x,y\", z) cut=12 as=int64; Labels: category(*label)";
    for (size_t length = 0; length <= whole.size(); ++length) {
        std::vector<DataPin> pins;
        std::string error;
        if (!ParsePins(whole.substr(0, length), pins, error) && error.empty()) Check(false, "a refusal has a sentence");
    }
    Check(Parsed(whole).size() == 2, "a list cut short is refused in words");
    // As far as it can be read: each pin at its place.
    const auto names = [](const std::string& text) { return NamesOf(ReadablePins(text)); };
    Check(ReadablePins(whole) == Parsed(whole), "a whole list is read as it is");
    Check(names("a: text(x) pad=\"1;2\"; : text(y); c: text(\"p;q\", *); d: text(z)") == Names{"a", "", "c", "d"}, "a pin that cannot be read keeps its place");
    Check(names("a: text(x);") == Names{"a"} && names("(((").empty() && names("").empty(), "nothing at the end is no pin");
}

void TestProblems() {
    const auto why = [](const std::string& text) { return PinsProblem(Parsed(text)); };
    Check(Has(PinsProblem({}), "no pins"), "no pins: " + PinsProblem({}));
    Check(Has(why("a: text(x); a: text(y)"), "Two pins"), "two of one name: " + why("a: text(x); a: text(y)"));
    Check(Has(why("\" \": text(x)"), "has no name"), "a name of spaces: " + why("\" \": text(x)"));
    Check(Has(why("a: point_cloud(x)"), "plugin"), "a type that is not there: " + why("a: point_cloud(x)"));
    Check(Has(why("a: text(*)"), "a pin each"), "all texts in one pin: " + why("a: text(*)"));
    Check(Has(why("a: text(x, y)"), "reads one column"), "two texts in one pin: " + why("a: text(x, y)"));
    Check(Has(why("a: text(x) shorter=mirror"), "cannot fill up"), "a filling it does not have: " + why("a: text(x) shorter=mirror"));
    Check(Has(why("a: category(x) cut=5"), "not cut"), "a cut of single values: " + why("a: category(x) cut=5"));
    for (const int64_t cut : {int64_t{-5}, int64_t{3000000000}}) {
        auto pins = Parsed("a: text(x)");
        pins[0].cut_after = cut;
        Check(Has(PinsProblem(pins), "cannot be cut after"), "a cut that would not be read back: " + PinsProblem(pins));
    }
    Check(Has(why("a: numbers(x) as=int32"), "not stored as int32"), "a stored type it does not have: " + why("a: numbers(x) as=int32"));
}

void TestDataAndLabels() {
    // Exactly Data and Labels, at the positions the links of old graphs name.
    const auto usual = [](const std::vector<DataPin>& pins) { return NamesOf(pins) == Names{"Data", "Labels"} && pins[1].from == From::Label; };
    const SetColumns table = {Col("a", "numbers", Known::Stored), Col("b", "numbers", Known::Stored), Label("y", "category")};
    Check(usual(DataAndLabels(table)) && DataAndLabels(table)[0].from == From::Together, "a table of numbers and a label");
    Check(PinsForSet(table) == DataAndLabels(table), "is one input and one answer");
    const auto pictures = FolderColumns(kPictureType, true);
    Check(usual(PinsForSet(pictures)) && PinsForSet(pictures)[0].columns == Names{kFilesColumn}, "a folder of pictures and its folders' names");
    Check(usual(PinsForSet(FolderColumns(kSoundType, false))), "a folder of sounds without classes keeps the place of Labels");
    Check(usual(PinsForSet({})) && usual(DataAndLabels({})), "and so does a set without columns");
    const SetColumns mixed = {Col("note", "text"), Col("a", "numbers", Known::Stored), Label("y", "numbers")};
    Check(usual(DataAndLabels(mixed)) && DataAndLabels(mixed)[0].type == kNumbersType, "an old graph on a table with a text column reads its numbers, as before");
    const SetColumns twice = {Label("y", "category"), Col("y", "text"), Col("note", "text")};
    Check(DataAndLabels(twice)[0].columns == Names{"note"}, "a column with the label's name is not read as Data: by that name the pin would read the label");
    gui::MLNode loader;
    loader.type = gui::NodeType::DataLoader;
    int next = 1;
    gui::BuildDataLoaderOutputs(loader, next);
    Check(loader.outputs.size() == 2 && loader.outputs[0].name == kDataPin && loader.outputs[1].name == kLabelsPin, "the names are the node's own of today");

    // The columns of Data are those the table batchers read today, by position.
    std::vector<std::pair<std::string, Column>> columns = {{"x", Whole({1})},      {"note", Texts({"a"})},   {"x", Reals({1.0})},       {"flag", Flags({true})},
                                                           {"y", Whole({0})},      {"id", Whole({4})},       {"__partition__", Whole({0})}, {"n", Texts({"5"})},
                                                           {"d", Cells<arrow::Date32Builder, int32_t>({1})}, {"last one", Whole({1})}};
    const auto schema = TableOf(columns)->schema();
    ColumnSettings settings;
    settings.label = "y";
    settings.kept_out = {"id"};
    const auto samples = SampleColumns(*TableOf(columns));
    for (const auto* looked : {static_cast<const std::vector<ColumnSample>*>(nullptr), &samples}) {
        const SetColumns set = TableColumns(*schema, settings, looked);
        Check(ColumnsOfPin(DataAndLabels(set), 0, set) == NumericBatchFeatureColumns(schema, {schema->GetFieldIndex("y")}, {}, {"id"}),
              std::string("Data reads the columns training reads today, ") + (looked ? "after" : "without") + " a look at the cells");
        Check(ColumnsOfPin(DataAndLabels(set), 1, set) == std::vector<int>{4}, "and Labels the label");
    }
}

void TestMoreTargets() {
    // What a loss reads after the label is no input: Data gives the model no
    // answer, and Labels gives them all, in the loss's order.
    const auto schema = arrow::schema({arrow::field("y_2", arrow::float64()), arrow::field("a", arrow::float64()), arrow::field("y", arrow::float64()),
                                       arrow::field("y_1", arrow::float64()), arrow::field("y_3", arrow::float64())});
    ColumnSettings settings;
    settings.label = "y";
    settings.more_targets = {"y_1", "y_2"};
    const SetColumns set = TableColumns(*schema, settings);
    const auto pins = DataAndLabels(set);
    Check(ColumnsOfPin(pins, 0, set) == NumericBatchFeatureColumns(schema, {2, 3, 0}, {}, {}) && ColumnsOfPin(pins, 0, set) == std::vector<int>{1, 4},
          "a continuous target of three columns is not among the inputs, as today; a fourth column is");
    Check(ColumnsOfPin(pins, 1, set) == std::vector<int>{2, 3, 0}, "Labels reads the three in the target's order, not the table's");
    Check(PinsForSet(set) == pins && MatchPins(pins, set, {true, true}).pins == pins, "and none of them gets a pin of its own");
}

void TestPinsOfColumns() {
    const SetColumns set = {Col("file", "sound"), Col("text", "text"), Col("speaker", "category"), Col("h", "numbers", Known::Stored),
                            Col("w", "numbers", Known::Stored), {"skip", "text", Known::Guessed, false, false}, Col("", "text"), Label("mood", "category")};
    const auto pins = PinsForSet(set);
    Check(NamesOf(pins) == Names{"file", "text", "speaker", "numbers", "column 7", "mood"}, "a pin a column, the numbers share one, the label last");
    Check(ColumnsOfPin(pins, 3, set) == std::vector<int>{3, 4} && ColumnsOfPin(pins, 5, set) == std::vector<int>{7}, "each reads its own");
    Check(PinsProblem(pins).empty() && Parsed(PinsText(pins)) == pins, "and the list is saved and read back");
    const SetColumns clash = {Col("numbers", "text"), Col("a", "numbers", Known::Stored), Col("b", "numbers", Known::Stored), Col("note", "text"), Col("note", "text"),
                              Label("numbers 2", "category")};
    Check(NamesOf(PinsForSet(clash)) == Names{"numbers", "numbers 2", "note", "numbers 2 2"}, "names that are taken get a number; of two columns of one name the first has the pin");
    const SetColumns one = {Col("t", "text"), Col("a", "numbers", Known::Stored)};
    Check(NamesOf(PinsForSet(one)) == Names{"t", "a"}, "a single number column gives its name, and without a label there is no label pin");
    // A column a pin names is not read twice.
    auto own = PinsForSet(one);
    own.push_back(Pin("speaker", "category", {"a"}));
    Check(ColumnsOfPin(own, 1, one).empty(), "a number column with a pin of its own is not among the numbers");
    Check(ColumnsOfPin(own, 9, one).empty(), "a position without a pin reads nothing");
}

void TestEdits() {
    const auto pins = Parsed("a: text(a); b: text(b); c: text(c); d: text(d)");
    const PinsChange added = AddPin(pins, Pin("b", "sound", {"x"}));
    Check(NamesOf(added.pins) == Names{"a", "b", "c", "d", "b 2"} && added.moves.empty(), "a new pin goes to the end with a free name, and moves nothing");
    const PinsChange removed = RemovePin(pins, 1);
    Check(NamesOf(removed.pins) == Names{"a", "c", "d"} && removed.moves == Moves{{1, -1}, {2, 1}, {3, 2}}, "a removed pin says which later ones moved");
    Check(RemovePin(pins, 3).moves == Moves{{3, -1}} && RemovePin(pins, 9).pins == pins, "the last one moves nothing; one that is not there is no change");
    const PinsChange down = MovePin(pins, 0, 2);
    Check(NamesOf(down.pins) == Names{"b", "c", "a", "d"} && down.moves == Moves{{0, 2}, {1, 0}, {2, 1}}, "a pin moved down");
    const PinsChange up = MovePin(pins, 3, 1);
    Check(NamesOf(up.pins) == Names{"a", "d", "b", "c"} && up.moves == Moves{{1, 2}, {2, 3}, {3, 1}}, "a pin moved up");
    Check(MovePin(pins, 2, 2).moves.empty() && MovePin(pins, 2, 9).pins == pins, "moved nowhere");
    // Applied to the links, the moves keep every wire on the pin it had.
    for (const PinsChange& change : {removed, down, up}) {
        bool kept = true;
        for (size_t before = 0; before < pins.size(); ++before) {
            int at = static_cast<int>(before);
            for (const PinMove& move : change.moves)
                if (move.from == static_cast<int>(before)) at = move.to;
            kept = kept && (at < 0 ? before == 1 : change.pins[static_cast<size_t>(at)] == pins[before]);
        }
        Check(kept, "a link that follows the moves stays on its pin");
    }
}

void TestMatch() {
    const auto pins = Parsed("text: text(line); speaker: category(who); audio: sound(wav); durations: number_list(durations) as=int32");
    const SetColumns other = {Col("file", "sound"), Col("speaker", "category"), Col("line", "text"), Col("length", "numbers", Known::Stored)};
    const PinsChange change = MatchPins(pins, other, {true, true, true, true});
    Check(NamesOf(change.pins) == Names{"text", "speaker", "audio", "durations", "length"} && change.moves.empty(), "wired pins stay where they are, and a new column's pin goes to the end");
    Check(change.pins[0] == pins[0], "a pin keeps the column the data has");
    Check(change.pins[1].columns == Names{"speaker"}, "else it takes the one of its own name");
    Check(change.pins[2].columns == Names{"file"}, "else the first of its type");
    Check(change.pins[3] == pins[3], "a wired pin whose column is gone stays as it is");
    Check(std::any_of(change.reports.begin(), change.reports.end(), [](const std::string& r) { return Has(r, "'durations'") && Has(r, "does not have"); }), "and is reported");
    for (const std::string& report : change.reports) std::printf("       %s\n", report.c_str());

    const PinsChange loose = MatchPins(pins, other, {true, false, false, false});
    Check(NamesOf(loose.pins) == Names{"text", "speaker", "audio", "length"} && loose.moves == Moves{{3, -1}}, "a pin nothing is wired to goes with its column");
    const PinsChange again = MatchPins(change.pins, other, {true, true, true, true, false});
    Check(again.pins == change.pins && again.moves.empty(), "matching twice changes nothing more");

    // A name goes before a type, whatever the order of the columns.
    const SetColumns two = {Col("answer", "text"), Col("first", "text")};
    const PinsChange named = MatchPins(Parsed("question: text(q); answer: text(a)"), two, {true, true});
    Check(named.pins[0].columns == Names{"first"} && named.pins[1].columns == Names{"answer"}, "a pin does not take the column another one is named after");
    const PinsChange guessed = MatchPins(Parsed("who: category(speaker)"), {Col("code", "category"), Col("who", "text")}, {true});
    Check(guessed.pins[0].columns == Names{"who"} && guessed.pins[0].type == kCategoryType, "its own name goes before a guess of the column's type");

    SetColumns off = other;
    off[2].in_use = false;
    const auto problems = WiredPinProblems(pins, off, {true});
    Check(problems.size() == 1 && Has(problems[0], "turned off"), "a wired column that is turned off: " + (problems.empty() ? "" : problems[0]));
    off.push_back(Col("second", "text"));
    Check(MatchPins(pins, off, {true}).pins[0].columns == Names{"line"}, "and keeps it: only a column that is gone is replaced by another");
    Check(MatchPins(pins, off, {}).pins[0].name == "speaker", "a pin nothing is wired to goes when its column is turned off");
    SetColumns chosen = other;
    chosen[2] = Col("line", "category", Known::Chosen);
    auto cut = pins;
    cut[0].cut_after = 50;
    const PinsChange typed = MatchPins(cut, chosen, {true});
    Check(typed.pins[0].type == kCategoryType && typed.pins[0].cut_after == 0, "a type the user chose for the column is its pin's, without the settings it does not have");
    const PinsChange fewer = MatchPins(Parsed("size: numbers(gone, code)"), {Col("code", "category", Known::Chosen)}, {true});
    Check(PinsProblem(fewer.pins).empty() && fewer.pins[0].columns == Names{"code"}, "and it reads that column alone, when the type has a pin a column: " + PinsProblem(fewer.pins));
}

void TestMatchData() {
    const SetColumns table = {Col("a", "numbers", Known::Stored), Label("y", "category")};
    const auto usual = DataAndLabels(table);
    const std::vector<bool> both = {true, true};
    const PinsChange pictures = MatchPins(usual, FolderColumns(kPictureType, true), both);
    Check(NamesOf(pictures.pins) == Names{"Data", "Labels"} && pictures.pins[0].type == kPictureType && pictures.moves.empty() && pictures.reports.empty(),
          "wired Data and Labels follow a set of another type");
    const SetColumns several = {Col("t", "text"), Col("a", "numbers", Known::Stored), Label("y", "category")};
    Check(NamesOf(MatchPins(usual, several, {}).pins) == Names{"t", "a", "y"}, "a loader with no wires gets the pins of its set");
    Check(NamesOf(MatchPins(usual, several, both).pins) == Names{"Data", "Labels", "t"}, "with wires it keeps Data and Labels, and the text gets a pin at the end");
    Check(MatchPins({}, table, {}).pins == usual, "no pins are the set's");
    Check(NamesOf(MatchPins(usual, {}, both).pins) == Names{"Data", "Labels"} && MatchPins(usual, {}, both).reports.size() == 2, "a set without columns reports both and takes none away");
    const auto some = Parsed("Data: numbers(a); Labels: category(*label)");
    const SetColumns wide = {Col("a", "numbers", Known::Stored), Col("b", "numbers", Known::Stored), Label("y", "category")};
    const PinsChange kept = MatchPins(some, wide, both);
    Check(kept.pins[0] == some[0], "columns the user chose for Data are not made more");
    Check(kept.pins.size() == 3 && ColumnsOfPin(kept.pins, 2, wide) == std::vector<int>{1}, "the others get their own pin");
    const SetColumns texts = {Col("note", "text")};
    const auto first = MatchPins({}, texts, {});
    const auto second = MatchPins(first.pins, texts, {});
    Check(NamesOf(second.pins) == Names{"Data", "Labels"} && second.pins == first.pins && second.reports.empty(), "matched twice, a set without a label keeps Labels in its place");
    // A pin whose column is gone takes none that another pin reads by (*).
    const auto with_age = Parsed("Data: numbers(*); age: numbers(age); Labels: category(*label)");
    const PinsChange aged = MatchPins(with_age, wide, {true, true, true});
    Check(aged.pins == with_age && ColumnsOfPin(aged.pins, 0, wide) == std::vector<int>{0, 1}, "a pin without its column does not take one from Data");
    auto cut = Parsed("Data: text(note) cut=99; Labels: category(*label)");
    Check(MatchPins(cut, {Col("line", "text"), Label("y", "category")}, both).pins[0].cut_after == 99, "Data's settings stay with its type");
}

void TestAnyList() {
    // Lists and sets nobody would think of: a list reads back as it was, and
    // matching keeps every wired pin and gives no list that cannot be used.
    const char* const types[] = {kNumbersType, kCategoryType, kTextType, kNumberListType, kSoundType};
    const char* const names[] = {"a", "b", "Data", "Labels", "*label", "x; y(\"z\")", " ", "__p", "numbers"};
    std::mt19937 rng(11);
    int not_read_back = 0, wire_lost = 0, spoilt = 0;
    for (int run = 0; run < 20000; ++run) {
        SetColumns set(rng() % 6);
        for (SetColumn& column : set) column = {names[rng() % 9], types[rng() % 5], static_cast<Known>(rng() % 3), rng() % 5 != 0, false};
        if (!set.empty() && rng() % 2) set.front().label = set.front().in_use = true;
        std::vector<DataPin> pins;
        std::vector<bool> wired;
        for (size_t left = rng() % 5; left > 0; --left) {
            DataPin pin = Pin(FreePinName(names[rng() % 9], pins), types[rng() % 5], static_cast<From>(rng() % 3));
            if (pin.from == From::Columns)
                for (size_t columns = rng() % 3; columns > 0; --columns) pin.columns.push_back(names[rng() % 9]);
            if (rng() % 4 == 0) pin.cut_after = 1 + rng() % 9;
            pins.push_back(std::move(pin));
            wired.push_back(rng() % 2 == 0);
        }
        not_read_back += !pins.empty() && Parsed(PinsText(pins)) != pins;
        const PinsChange change = MatchPins(pins, set, wired);
        for (size_t i = 0; i < pins.size(); ++i) {
            int at = static_cast<int>(i);
            for (const PinMove& move : change.moves)
                if (move.from == static_cast<int>(i)) at = move.to;
            wire_lost += wired[i] && (at < 0 || change.pins.at(static_cast<size_t>(at)).name != pins[i].name);
        }
        spoilt += PinsProblem(pins).empty() && !PinsProblem(change.pins).empty();
    }
    Check(not_read_back == 0, "20,000 random lists are read back, " + std::to_string(not_read_back) + " are not");
    Check(wire_lost == 0, "matched to random sets every wired pin stays, " + std::to_string(wire_lost) + " do not");
    Check(spoilt == 0, "and a list that can be used stays one, " + std::to_string(spoilt) + " do not");
}

void TestRecordingPins() {
    const auto pins = RecordingPins({"file", "text", "speaker", "durations"});
    Check(NamesOf(pins) == std::vector<std::string>{"text", "speaker", "audio", "durations"}, "a pin a column");
    Check(PinsText(pins) == "text: text(text); speaker: category(speaker); audio: sound(file); durations: number_list(durations) as=int32", PinsText(pins));
    Check(PinsProblem(pins).empty(), "can be used");
    const auto fewer = RecordingPins({"wav", "line", "", ""});
    Check(fewer.size() == 4 && fewer[1].columns.empty() && Parsed(PinsText(fewer)) == fewer, "a table without speakers and durations keeps their positions");
    Check(WiredPinProblems(fewer, {Col("wav", "sound"), Col("line", "text")}, {true, false, true, false}).empty(), "and nothing is said while they are not wired");
    Check(WiredPinProblems(fewer, {Col("wav", "sound"), Col("line", "text")}, {true, true, true, false}).size() == 1, "one that is wired is named");
}

void TestColumnTypes() {
    std::map<std::string, std::string> types = {{"a \"b\"", "category"}, {"Gr\xC3\xB6\xC3\x9F" "e", "text"}}, back;
    std::string error;
    Check(ReadColumnTypes(ColumnTypesText(types), back, error) && back == types, "the chosen types are read back");
    Check(ColumnTypesText({}).empty() && ReadColumnTypes("", back, error) && back.empty(), "none are nothing");
    for (const char* broken : {"[1]", "{\"a\": 1}", "{\"a\"", "{\"a\": \"\"}"})
        Check(!ReadColumnTypes(broken, back, error) && !error.empty(), std::string("'") + broken + "' is refused");
    const cyxwiz::ColumnReadings readings = {{"a \"b\"", {{cyxwiz::kLowerCaseReading, "false"}}}, {"d", {{cyxwiz::kCountedInReading, "frames"}, {cyxwiz::kCountedHopReading, "256"}}}};
    cyxwiz::ColumnReadings read;
    Check(cyxwiz::ReadColumnReading(cyxwiz::ColumnReadingText(readings), read, error) && read == readings, "how the columns are read is read back");
    Check(cyxwiz::ColumnReadingText({{"a", {}}}).empty() && cyxwiz::ReadColumnReading("", read, error) && read.empty(), "a column without settings is not written");
    for (const char* broken : {"[1]", "{\"a\": 1}", "{\"a\"", "{\"a\": {\"rate\": 1}}"})
        Check(!cyxwiz::ReadColumnReading(broken, read, error) && !error.empty() && read.empty(), std::string("the settings '") + broken + "' are refused");
    const auto schema = arrow::schema({arrow::field("code", arrow::int64()), arrow::field("n", arrow::utf8()), arrow::field("y", arrow::int64()), arrow::field("y", arrow::int64())});
    ColumnSettings settings;
    settings.types = {{"code", "category"}, {"n", "numbers"}};
    settings.label = "y";
    const SetColumns set = TableColumns(*schema, settings);
    Check(set[0].type == kCategoryType && set[1].type == kNumbersType && set[1].in_use, "a chosen type holds, and text chosen as Numbers is an input");
    Check(set[2].label && !set[3].label, "of two columns with the label's name the first is the label");
    const auto text = SampleColumns(*TableOf({{"n", Texts({"1", "2"})}, {"a", Whole({1, 2})}}));
    const SetColumns guessed = TableColumns(*arrow::schema({arrow::field("n", arrow::utf8()), arrow::field("a", arrow::int64())}), {}, &text);
    Check(guessed[0].type == kNumbersType && !guessed[0].in_use && guessed[1].in_use, "numbers stored as text wait until the user turns them on");
}

}  // namespace

int main() {
    try {
        TestSavedList();
        TestBrokenList();
        TestProblems();
        TestDataAndLabels();
        TestMoreTargets();
        TestPinsOfColumns();
        TestEdits();
        TestMatch();
        TestMatchData();
        TestAnyList();
        TestRecordingPins();
        TestColumnTypes();
    } catch (const std::exception& e) {
        Check(false, std::string("stopped by: ") + e.what());
    }
    std::printf(failures == 0 ? "All tests passed\n" : "%d tests failed\n", failures);
    return failures == 0 ? 0 : 1;
}
