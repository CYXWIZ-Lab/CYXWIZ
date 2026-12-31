// The Data Input's Columns page as data (core/data_columns_presentation.h):
// what each row says of its column, what turning it off or giving it another
// type writes, and that a type registered only here gets its row, its pin and
// its place in the saved list without another file knowing it.

#include "data_column_test_util.h"

#include "core/data_columns_presentation.h"
#include "core/dataset_profiler.h"

#include <chrono>

using namespace cyxwiz;
using namespace cyxwiz::data_columns_view;
using namespace data_columns_test;

namespace {

ColumnsFacts FactsOf(const std::vector<std::pair<std::string, Column>>& columns, const std::string& label = "") {
    ColumnsFacts facts;
    ColumnSampleOptions options;
    options.label = label;
    facts.samples = SampleColumns(*TableOf(columns), options);
    facts.label = label;
    return facts;
}

const ColumnRow& Row(const ColumnsView& view, const std::string& name) {
    for (const ColumnRow& row : view.rows)
        if (row.name == name) return row;
    throw std::runtime_error("no row " + name);
}

std::vector<std::optional<std::string>> Repeat(const std::vector<std::string>& cells, size_t count) {
    std::vector<std::optional<std::string>> all;
    for (size_t i = 0; i < count; ++i) all.push_back(cells[i % cells.size()]);
    return all;
}

std::vector<std::pair<std::string, Column>> Recordings() {
    std::vector<std::optional<std::string>> files, texts, lengths;
    for (int i = 0; i < 360; ++i) {
        files.push_back("wavs/u" + std::to_string(i) + ".wav");
        texts.push_back("mu " + std::string(static_cast<size_t>(1 + i % 8), 'a') + std::to_string(i));
        lengths.push_back("5 6 4 " + std::to_string(i % 9));
    }
    return {{"file", Texts(files)}, {"text", Texts(texts)}, {"speaker", Texts(Repeat({"low", "mid", "high"}, 360))}, {"durations", Texts(lengths)}};
}

void TestTheDrawing() {
    const ColumnsView view = BuildColumnsView(FactsOf(Recordings()));
    Check(view.rows.size() == 4 && view.warnings.empty(), "a row a column, and nothing to warn about");
    Check(Row(view, "file").type.word == "Sound" && Row(view, "text").type.word == "Text" && Row(view, "speaker").type.word == "Category" &&
              Row(view, "durations").type.word == "Number list",
          "Sound, Text, Category and Number list");
    Check(Row(view, "speaker").in_the_file == "high, low, mid" && Row(view, "file").in_the_file == "wavs/u0.wav: sound files", "each says what its cells hold");
    Check(Row(view, "speaker").pin == "speaker" && Row(view, "file").preview == TypeOfData::Preview::Sound, "its pin, and how a cell is shown");
    Check(Row(view, "speaker").distinct == "3" && Row(view, "speaker").missing == "0", "its different and missing values");
    Check(Row(view, "speaker").type.best && Has(Row(view, "speaker").type.reason, "3 different values in 360 rows"), "and why it is what it is: " + Row(view, "speaker").type.reason);
    const auto& options = Row(view, "speaker").options;
    Check(options.size() == 2 && options[1].word == "Text" && !options[1].best, "with the other types it can have");
    Check(view.summary == "4 of 4 columns in use, 4 pins", view.summary);
    Check(PinsText(view.pins) == "file: sound(file); text: text(text); speaker: category(speaker); durations: number_list(durations)", PinsText(view.pins));
    Check(view.how_found.size() == TypesOfData::Instance().All().size() && view.how_found.front().first == "Numbers", "the help is a line for each type");
}

void TestUse() {
    ColumnsFacts facts = FactsOf({{"a", Reals({1.5, 2.5, 3.5})}, {"b", Reals({4, 5, 6})}, {"t", Texts({"1", "2", "3"})}, {"day", Cells<arrow::Date32Builder, int32_t>({1, 2, 3})},
                                  {"y", Whole({0, 1, 0})}, {"__partition__", Whole({0, 0, 1})}},
                                 "y");
    ColumnsView view = BuildColumnsView(facts);
    Check(view.rows.size() == 5, "the run's own columns have no row");
    Check(Row(view, "a").pin == "Data" && Row(view, "b").pin == "Data" && Row(view, "y").pin == "Labels", "one input and an answer are Data and Labels");
    Check(!Row(view, "y").can_turn_off && Has(Row(view, "y").use_note, "label"), "the label is turned off by choosing another one");
    const ColumnRow text = Row(view, "t");
    Check(!text.in_use && text.pin == "not used" && text.type.word == "Numbers" && Has(text.use_note, "stored as text"), "numbers stored as text are off, and say why: " + text.use_note);
    Check(!Row(view, "day").in_use && Row(view, "day").type.id.empty() && Has(Row(view, "day").use_note, "date32"), "a column no type reads says so: " + Row(view, "day").use_note);
    const std::string before = PinsText(view.pins);

    SetUse(facts, text, true);
    Check(facts.types.at("t") == kNumbersType, "turned on, its type is chosen");
    view = BuildColumnsView(facts);
    Check(Row(view, "t").in_use && Row(view, "t").chosen && Row(view, "t").pin == "Data", "and it is one of Data's columns");
    SetUse(facts, Row(view, "t"), false);
    SetUse(facts, Row(view, "b"), false);
    view = BuildColumnsView(facts);
    Check(!Row(view, "t").in_use && !Row(view, "b").in_use && facts.kept_out.size() == 2 && facts.kept_out[1].second == "ignore", "turned off is the role ignore");
    SetUse(facts, Row(view, "b"), true);
    SetUse(facts, Row(view, "t"), true);
    SetUse(facts, Row(BuildColumnsView(facts), "y"), false);
    view = BuildColumnsView(facts);
    Check(Row(view, "b").in_use && Row(view, "t").in_use && facts.kept_out.empty(), "and on again");
    Check(PinsText(view.pins) == before, "the pins are the same list all along");

    facts.more_targets = {"b"};
    view = BuildColumnsView(facts);
    Check(Row(view, "b").pin == "Labels" && !Row(view, "b").can_turn_off && Has(Row(view, "b").use_note, "with the label"), "a further target is shown at Labels, not as an input: " + Row(view, "b").use_note);
    facts.more_targets.clear();

    facts.kept_out = {{"a", "id"}};
    view = BuildColumnsView(facts);
    Check(!Row(view, "a").in_use && Has(Row(view, "a").use_note, "ID"), "a role that keeps a column out is named: " + Row(view, "a").use_note);
}

void TestType() {
    ColumnsFacts facts = FactsOf({{"code", Whole({3, 5, 3, 5})}, {"a", Reals({1, 2.5, 3, 4})}});
    ColumnsView view = BuildColumnsView(facts);
    Check(Row(view, "code").type.word == "Numbers" && !Row(view, "code").chosen, "whole numbers are Numbers first");
    SetType(facts, Row(view, "code"), kCategoryType);
    view = BuildColumnsView(facts);
    Check(Row(view, "code").type.word == "Category" && Row(view, "code").chosen && Row(view, "code").pin == "code" && Row(view, "a").pin == "a", "read as Category it has a pin of its own");
    SetType(facts, Row(view, "code"), kNumbersType);
    Check(facts.types.empty(), "the type its cells say takes the choice away");
    SetType(facts, Row(view, "code"), kSoundType);
    view = BuildColumnsView(facts);
    Check(Row(view, "code").type.word == "Sound" && !Row(view, "code").warnings.empty(), "a type its cells do not look like is kept, with a warning: " +
                                                                                        (Row(view, "code").warnings.empty() ? "" : Row(view, "code").warnings[0]));
    facts.types["code"] = "gone_type";
    view = BuildColumnsView(facts);
    Check(Has(Row(view, "code").type.warning, "plugin") && Row(view, "code").type.word == "gone_type", "a type whose plugin is gone is named");
    Check(!view.warnings.empty() && Has(view.warnings[0], "gone_type"), "and so on the page: " + (view.warnings.empty() ? "" : view.warnings[0]));

    ColumnsFacts text = FactsOf({{"n", Texts({"1", "2"})}, {"a", Whole({1, 2})}});
    SetUse(text, Row(BuildColumnsView(text), "n"), true);
    SetType(text, Row(BuildColumnsView(text), "n"), kNumbersType);
    Check(Row(BuildColumnsView(text), "n").in_use, "choosing the same type again does not turn a column off");
}

void TestCounts() {
    ColumnsFacts facts = FactsOf({{"t", Texts({"a", "b", "", std::nullopt, "a"})}, {"x", Reals({1, 1, 1, 1, std::nan("")})}});
    ColumnsView view = BuildColumnsView(facts);
    Check(Row(view, "t").distinct == "2" && Row(view, "t").missing == "2 (40.0%)", "of a short table every cell is counted: " + Row(view, "t").missing);
    DatasetProfile profile;
    profile.rows = 1234567;
    profile.exact = false;
    profile.columns.resize(2);
    profile.columns[0].facts.name = "t";
    profile.columns[0].facts.distinct = 54321;
    profile.columns[0].missing = 100;
    profile.columns[0].empty_text = 23;
    profile.columns[1].facts.name = "x";
    facts.profile = &profile;
    view = BuildColumnsView(facts);
    Check(Row(view, "t").distinct == "54,321 (about)" && Row(view, "t").missing == "123 (under 0.1%)", "the profile's counts are of every row: " + Row(view, "t").distinct + ", " + Row(view, "t").missing);
    profile.error = "stopped";
    Check(Row(BuildColumnsView(facts), "t").distinct == "2", "a profile that failed is not shown");

    std::vector<std::optional<int64_t>> many(5000, 7);
    for (size_t i = 0; i < many.size(); i += 2) many[i].reset();
    const ColumnsView half = BuildColumnsView(FactsOf({{"x", Whole(many)}, {"full", Whole(std::vector<std::optional<int64_t>>(5000, 7))}}));
    Check(Has(Row(half, "x").missing, "about ") && Row(half, "x").distinct == "1 or more" && Row(half, "full").missing == "none in 1,000 rows",
          "of a long one the rows looked at are said: " + Row(half, "x").missing + ", " + Row(half, "full").missing);
}

void TestWarnings() {
    ColumnsFacts facts = FactsOf({{"note", Texts({"a b", "c d"})}, {"note", Texts({"e f", "g h"})}, {"Gr\xC3\xB6\xC3\x9F" "e \"x\"", Texts({std::nullopt, std::nullopt})}});
    const ColumnsView view = BuildColumnsView(facts);
    Check(view.rows.size() == 3 && view.rows[0].in_the_file != view.rows[1].in_the_file, "two columns of one name each show their own cells");
    Check(view.warnings.size() == 1 && Has(view.warnings[0], "2 columns are named 'note'"), "and are named: " + (view.warnings.empty() ? "" : view.warnings[0]));
    Check(view.rows[0].pin == "note" && view.rows[1].pin == "not used" && view.rows[1].in_use, "the second has no pin");
    Check(!view.rows[2].warnings.empty() && Has(view.rows[2].warnings[0], "every cell is empty"), "an empty column is warned about");
    std::string error;
    ParsePins("audio: sound(wav); note: text(note)", facts.pins, error);
    facts.wired = {true, true};
    const ColumnsView saved = BuildColumnsView(facts);
    Check(saved.pins == facts.pins && saved.warnings.size() == 2 && Has(saved.warnings[1], "'wav'"), "the loader's own pins are shown, and a wired one without its column is named");
    Check(Has(saved.rows[2].use_note, "no pin reads it"), "a column the saved pins do not read says how to get one");
    const ColumnsView none = BuildColumnsView({});
    Check(none.rows.empty() && none.summary == "0 of 0 columns in use, 2 pins", "a set without columns: " + none.summary);
}

// The design's rule: a type only a plugin knows takes part everywhere.
void TestTypeFromOutside() {
    TypeOfData cloud;
    cloud.id = "point_cloud";
    cloud.word = "Point cloud";
    cloud.how_found = "the cells name point files";
    cloud.recognise = [](const ColumnSample& s) { return GuessByExtension(s, [](std::string_view e) { return e == ".ply"; }, "point files"); };
    cloud.describe = [](const ColumnSample& s) { return DescribeFiles(s, "point files"); };
    cloud.join = TypeOfData::Join::Fill;
    cloud.axes = {"points", "coordinates"};
    cloud.stored_as = {DataType::Float32};
    cloud.shorter_rows = {{"zero", "filled up with points at 0"}};
    cloud.cut_unit = "points";
    cloud.provider = "com.example.points";
    std::string error;
    Check(TypesOfData::Instance().Register(cloud, &error), "a type from outside is taken");

    const auto columns = std::vector<std::pair<std::string, Column>>{{"scan", Texts({"a.ply", "b.ply", "c.ply"})}, {"kind", Texts({"car", "tree", "car"})}, {"h", Reals({1, 2.5, 3})}};
    ColumnsFacts facts = FactsOf(columns, "kind");
    const ColumnsView view = BuildColumnsView(facts);
    const ColumnRow& scan = Row(view, "scan");
    Check(scan.type.word == "Point cloud" && scan.in_the_file == "a.ply: point files" && scan.pin == "scan" && scan.type.place == 6, "it is recognised, shown and gets a pin");
    Check(view.how_found.back().second == "the cells name point files", "and a line in the help");
    std::vector<DataPin> pins = view.pins;
    pins[0].cut_after = 2048;
    pins[0].shorter_rows = "zero";
    const std::string text = PinsText(pins);
    std::vector<DataPin> back;
    Check(ParsePins(text, back, error) && back == pins && PinsProblem(back).empty(), "it is saved and read back: " + text);
    SetColumns other = SetOf(facts);
    other[0].name = "points";
    Check(MatchPins(pins, other, {true, true, true}).pins[0].columns == std::vector<std::string>{"points"}, "its pin finds the column of its type in another set");
    Check(PinsForSet(FolderColumns("point_cloud", true)).size() == 2, "a folder of its files is Data and Labels");

    TypesOfData::Instance().RemoveByProvider("com.example.points");
    Check(Row(BuildColumnsView(facts), "scan").type.word == "Text", "without its plugin the column is a text again");
    Check(ParsePins(text, back, error) && back == pins && Has(PinsProblem(back), "point_cloud"), "and its saved pin is kept and named");
}

void TestCost() {
    std::vector<std::pair<std::string, Column>> columns;
    const auto recordings = Recordings();
    for (int c = 0; c < 200; ++c) columns.emplace_back("c" + std::to_string(c), recordings[static_cast<size_t>(c % 4)].second);
    const ColumnsFacts facts = FactsOf(columns);
    const auto start = std::chrono::steady_clock::now();
    const ColumnsView view = BuildColumnsView(facts);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    std::printf("the page of 200 columns: %.1f ms\n", ms);
    Check(view.rows.size() == 200 && view.pins.size() == 200, "200 columns of four types");
}

}  // namespace

int main() {
    try {
        TestTheDrawing();
        TestUse();
        TestType();
        TestCounts();
        TestWarnings();
        TestTypeFromOutside();
        TestCost();
    } catch (const std::exception& e) {
        Check(false, std::string("stopped by: ") + e.what());
    }
    std::printf(failures == 0 ? "All tests passed\n" : "%d tests failed\n", failures);
    return failures == 0 ? 0 : 1;
}
