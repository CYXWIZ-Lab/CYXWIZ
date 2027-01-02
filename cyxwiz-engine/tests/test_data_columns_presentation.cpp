// The Data Input's Columns page as data (core/data_columns_presentation.h):
// what each row says of its column, what a click writes to the node, the
// settings of each type and what Apply found in the cells, that a
// node nothing was changed on keeps its parameters to the byte, and that a type
// registered only here gets its row, its pin and its place in the saved list
// without another file knowing it.

#include "data_column_test_util.h"

#include "core/column_role_exclusions.h"
#include "core/data_columns_presentation.h"
#include "core/dataset_profiler.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <tuple>

using namespace cyxwiz;
using namespace cyxwiz::data_columns_view;
using namespace data_columns_test;

namespace {

using Parameters = std::map<std::string, std::string>;

ColumnsFacts FactsOf(const std::vector<std::pair<std::string, Column>>& columns, const std::string& label = "") {
    ColumnsFacts facts;
    facts.looks = LookAtColumns(*TableOf(columns));
    facts.saved.label = label;
    return facts;
}

const ColumnRow& Row(const ColumnsView& view, const std::string& name) {
    for (const ColumnRow& row : view.rows)
        if (row.name == name) return row;
    throw std::runtime_error("no row " + name);
}

ColumnRow RowOf(const ColumnsFacts& facts, const std::string& name) { return Row(BuildColumnsView(facts), name); }

const TypeChoiceRow& Choice(const std::vector<TypeChoiceRow>& choices, const std::string& id) {
    for (const TypeChoiceRow& choice : choices)
        if (choice.id == id) return choice;
    throw std::runtime_error("no type " + id);
}

std::string First(const std::vector<std::string>& texts) { return texts.empty() ? std::string("(none)") : texts.front(); }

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
    const ColumnsFacts facts = FactsOf(Recordings());
    const ColumnsView view = BuildColumnsView(facts);
    Check(view.rows.size() == 4 && view.warnings.empty(), "a row a column, and nothing to warn about");
    Check(Row(view, "file").type.word == "Sound" && Row(view, "text").type.word == "Text" && Row(view, "speaker").type.word == "Category" &&
              Row(view, "durations").type.word == "Number list",
          "Sound, Text, Category and Number list");
    Check(Row(view, "speaker").in_the_file == "high, low, mid" && Row(view, "file").in_the_file == "wavs/u0.wav: sound files", "each says what its cells hold");
    Check(Row(view, "speaker").pin == "speaker" && Row(view, "speaker").in_use && Row(view, "speaker").can_turn, "its pin, and that it can be turned off");
    Check(Row(view, "speaker").distinct == "3" && Row(view, "speaker").missing == "0", "its different and missing values");
    Check(Row(view, "speaker").type.best && Has(Row(view, "speaker").type.reason, "3 different values in 360 rows"), "and why it is what it is: " + Row(view, "speaker").type.reason);
    Check(view.summary == "4 of 4 columns in use, 4 pins", view.summary);
    Check(PinsText(view.pins) == "file: sound(file); text: text(text); speaker: category(speaker); durations: number_list(durations)", PinsText(view.pins));

    const auto choices = TypeChoicesOf(facts, Row(view, "speaker"));
    Check(choices.size() == TypesOfData::Instance().All().size(), "a button for every type there is");
    Check(Choice(choices, kCategoryType).can_read && Choice(choices, kTextType).can_read, "the types that can read the column can be chosen");
    const TypeChoiceRow& sound = Choice(choices, kSoundType);
    Check(!sound.can_read && Has(sound.words, "cannot read this column") && Has(sound.words, "sound files"), "another is shown with the reason: " + sound.words);
    Check(Has(HowFoundText(), "Number list: several numbers in one cell.") && Has(HowFoundText(), "share one pin") && Has(HowFoundText(), "A plugin can add a type."),
          "the help says how each type is found: " + HowFoundText());
}

// The settings as the card draws them: "Sample rate: [100] Hz", "Read as: (Characters) Lower case".
std::string Drawn(const ColumnCard& card) {
    std::string text = card.title;
    for (const CardSetting& setting : card.settings) {
        text += (setting.label.empty() ? " " : " | " + setting.label + ": ") + setting.before;
        if (setting.buttons.empty()) text += "[" + (setting.number ? std::to_string(*setting.number) : std::string()) + "]";
        for (const auto& button : setting.buttons) text += (&button == setting.buttons.data() ? "" : " ") + (button.chosen ? "(" + button.word + ")" : button.word);
        text += (setting.after.empty() ? "" : " ") + setting.after;
    }
    return text;
}

ColumnCard Card(const ColumnsFacts& facts, const std::string& column) {
    const ColumnsView view = BuildColumnsView(facts);
    return CardOf(facts, view, Row(view, column));
}

const CardSetting& Setting(const ColumnCard& card, const std::string& key) {
    for (const CardSetting& setting : card.settings)
        if (setting.key == key) return setting;
    throw std::runtime_error("no setting " + key);
}

std::string Reading(const ColumnsFacts& facts) {
    Parameters parameters;
    WriteSavedColumns({}, facts.saved, parameters);
    return parameters.count(kColumnReadingParameter) ? parameters.at(kColumnReadingParameter) : std::string("(not there)");
}

// What a press of this button does, as the page does it.
void Press(ColumnsFacts& facts, const std::string& column, const std::string& key, const std::string& word) {
    const ColumnCard card = Card(facts, column);
    for (const auto& button : Setting(card, key).buttons)
        if (button.word == word && button.can_press) return SetReading(facts, RowOf(facts, column), key, button.press);
    throw std::runtime_error("no button " + word);
}

void TestSettings() {
    ColumnsFacts facts = FactsOf(Recordings());
    Check(Drawn(Card(facts, "file")) == "Settings of a Sound column | Sample rate: [] Hz, that of most files, one channel; each recording is read whole", Drawn(Card(facts, "file")));
    Check(Drawn(Card(facts, "text")) == "Settings of a Text column | Read as: (Characters) (Lower case)" &&
              Setting(Card(facts, "text"), kLowerCaseReading).note == "\"Yes\" and \"yes\" are the same text",
          Drawn(Card(facts, "text")) + "; " + Setting(Card(facts, "text"), kLowerCaseReading).note);
    Check(Drawn(Card(facts, "durations")) ==
              "Settings of a Number list column | Counted in: (Only numbers) This Mel's frames Other frames Seconds Milliseconds",
          Drawn(Card(facts, "durations")));
    Check(Card(facts, "speaker").settings.empty() && Card(facts, "speaker").title.empty(), "a Category has no settings, and its card no heading for them");
    std::vector<std::optional<std::string>> said;
    for (char c = 'a'; c <= 'z'; ++c) said.push_back(std::string("Mu naf ") + c);
    ColumnsFacts words = FactsOf({{"t", Texts(said)}});
    Check(Setting(Card(words, "t"), kLowerCaseReading).note == "\"Mu Naf\" and \"mu naf\" are the same text", "the example is of the column's own texts: " + Setting(Card(words, "t"), kLowerCaseReading).note);
    for (const char* type : {kPictureType, kNumbersType}) {
        ColumnsFacts other = FactsOf({{"p", type == std::string(kPictureType) ? Texts(Repeat({"a.png", "b.png"}, 20)) : Reals({1.5, 2.5, 3.5})}});
        Check(RowOf(other, "p").type.id == type && Card(other, "p").settings.empty(), std::string("nor has ") + RowOf(other, "p").type.word);
    }
    Check(Reading(facts) == "(not there)", "looking at them writes nothing");

    SetReading(facts, RowOf(facts, "file"), kSampleRateReading, "8000");
    const CardSetting rate = Setting(Card(facts, "file"), kSampleRateReading);
    Check(rate.number == 8000 && rate.after == "Hz, one channel; each recording is read whole" && !rate.clear.empty(), "a rate that is set is shown, with a way back to the files' own");
    Press(facts, "text", kLowerCaseReading, "Lower case");
    Check(Drawn(Card(facts, "text")) == "Settings of a Text column | Read as: (Characters) Lower case" && Has(Setting(Card(facts, "text"), kLowerCaseReading).note, "are two texts"),
          "lower case turned off: " + Drawn(Card(facts, "text")));
    Check(Reading(facts) == "{\"file\":{\"sample_rate\":\"8000\"},\"text\":{\"lower_case\":\"false\"}}", "only what was changed is saved: " + Reading(facts));
    Press(facts, "text", kLowerCaseReading, "Lower case");
    SetReading(facts, RowOf(facts, "file"), kSampleRateReading, "");
    Check(Reading(facts) == "(not there)", "and put back, nothing is: " + Reading(facts));

    Press(facts, "durations", kCountedInReading, "Other frames");
    Check(Reading(facts) == "{\"durations\":{\"counted_in\":\"frames\",\"hop\":\"256\",\"rate\":\"22050\"}}", "other frames begin with a hop and a rate: " + Reading(facts));
    const ColumnCard frames = Card(facts, "durations");
    Check(Has(Drawn(frames), "One frame every[256] samples at [22050] Hz = 11.61 ms a frame"), Drawn(frames));
    Check(Has(Setting(frames, kCountedInReading).note, "a character of 'text' lasts in 'file'") && frames.closing_label == "Not used?",
          "it says what the numbers mean: " + Setting(frames, kCountedInReading).note);
    Press(facts, "durations", kCountedInReading, "Seconds");
    Check(Reading(facts) == "{\"durations\":{\"counted_in\":\"seconds\"}}", "seconds have neither: " + Reading(facts));
    SetType(facts, RowOf(facts, "durations"), kTextType);
    Check(Reading(facts) == "(not there)" && Card(facts, "durations").settings.size() == 1, "a column read as another type has that type's settings, and loses the others");
}

// More than one column of sounds or of texts: the list says which it is about.
void TestCountedAmongSeveral() {
    auto columns = Recordings();
    columns.push_back({"second", columns[0].second});
    ColumnsFacts facts = FactsOf(columns);
    Press(facts, "durations", kCountedInReading, "This Mel's frames");
    ColumnCard card = Card(facts, "durations");
    Check(Has(Drawn(card), "In the sound: file second") && !Has(Drawn(card), "For the text"), "the sounds are offered, the only text is not asked for: " + Drawn(card));
    Check(Setting(card, kCountedInReading).note_warns && Has(Setting(card, kCountedInReading).note, "More than one Sound column"), Setting(card, kCountedInReading).note);
    Press(facts, "durations", kCountedSoundReading, "second");
    card = Card(facts, "durations");
    Check(Has(Drawn(card), "In the sound: file (second)") && Has(Setting(card, kCountedInReading).note, "lasts in 'second'"), Setting(card, kCountedInReading).note);
    Press(facts, "durations", kCountedInReading, "Only numbers");
    Check(Reading(facts) == "(not there)", "numbers that count nothing name no sound: " + Reading(facts));
    Press(facts, "durations", kCountedInReading, "Seconds");
    for (const char* sound : {"file", "second"}) SetUse(facts, RowOf(facts, sound), ColumnUse::Off);
    Check(Has(Setting(Card(facts, "durations"), kCountedInReading).note, "No Sound column is in use"), Setting(Card(facts, "durations"), kCountedInReading).note);
}

void TestReadingSaved() {
    const std::string typed = "{ \"text\": {\"lower_case\": \"false\"}, \"durations\":{\"counted_in\":\"frames\",\"hop\":\"200\",\"rate\":\"16000\"} }";
    const Parameters before = {{"label_column", "speaker"}, {"column_types", "{ \"speaker\": \"category\" }"}, {"column_reading", typed}};
    std::vector<std::string> problems;
    const SavedColumns saved = ReadSavedColumns(before, problems);
    Check(problems.empty() && saved.readings.at("text").at("lower_case") == "false" && saved.readings.at("durations").at("hop") == "200", "what the node says of the readings is read");
    Parameters after = before;
    WriteSavedColumns(saved, saved, after);
    Check(after == before, "an untouched node keeps it to the byte, spaces and all");
    Parameters none;
    WriteSavedColumns({}, {}, none);
    Check(none.empty(), "and a node without it gets none");
    SavedColumns changed = saved;
    changed.readings["file"]["sample_rate"] = "8000";
    WriteSavedColumns(saved, changed, after);
    const SavedColumns again = ReadSavedColumns(after, problems);
    Check(problems.empty() && again == changed && after.at("column_types") == before.at("column_types"), "a change is written and read again, and nothing else is touched: " + after.at("column_reading"));

    SavedColumns elsewhere = saved;
    elsewhere.readings["text"].clear();
    elsewhere.readings.erase("text");
    Check(EditsOn(saved, changed, elsewhere).readings == ColumnReadings{{"durations", saved.readings.at("durations")}, {"file", {{"sample_rate", "8000"}}}},
          "an edit here and one in another window both stay");

    Parameters broken = {{"column_reading", "lower case"}};
    const SavedColumns unread = ReadSavedColumns(broken, problems);
    Check(unread.readings.empty() && problems.size() == 1 && Has(problems.front(), "column_reading"), "one that cannot be read is said: " + First(problems));
    WriteSavedColumns(unread, unread, broken);
    Check(broken.at("column_reading") == "lower case", "and stays until the user changes it");
}

ColumnFact Fact(const std::string& name, const std::string& value, CheckTone tone = CheckTone::Plain, const std::string& example = "") {
    ColumnFact fact;
    fact.name = name;
    fact.value = value;
    fact.tone = tone;
    fact.example = example;
    return fact;
}

void TestWhatApplyFound() {
    ColumnsFacts facts = FactsOf(Recordings());
    facts.rows = 360;
    facts.shares = RowShares{"Data Split", 0.8, 0.1, 0.1, false};
    facts.made_of["file"] = {"Mel Spectrogram: 40 bands, n_fft 256, hop 128", "about 62 frames a second", "", 7};
    Check(BuildColumnsView(facts).check_line == kNotReadYet && BuildColumnsView(facts).usable.empty(), "before Apply the cells are not read yet");
    Check(BuildColumnsView(facts).parts == "Rows: Train 288, Validation 36, Test 36 (Data Split)", "the parts are under the table: " + BuildColumnsView(facts).parts);
    Press(facts, "durations", kCountedInReading, "This Mel's frames");

    CheckedTable check;
    check.read_with = ReadWith(facts);
    check.found.rows = 360;
    check.found.usable = 358;
    check.found.columns["file"] = {360, 358, {Fact("Checked", "358 of 360 files can be read", CheckTone::Warning, "row 12 'wavs/u12.wav': the file is not there"), Fact("", "164.4 seconds in all")}, {}};
    ReadingHint hint;
    hint.settings = {{kCountedInReading, "frames"}, {kCountedHopReading, "200"}, {kCountedRateReading, "16000"}};
    hint.words = "They add up at a hop of 200 samples and 16000 Hz.";
    hint.button = "Use these frames";
    check.found.columns["durations"] = {360, 0, {Fact("Checked", "0 of 358 rows add up to their recording", CheckTone::Error)}, {hint}};
    check.found.columns["speaker"] = {360, 360, {Fact("3 values", "low 120 rows, 67.8 s\nmid 120 rows, 52.0 s\nhigh 120 rows, 44.6 s")}, {}};
    facts.check = std::make_shared<const CheckedTable>(check);

    ColumnsView view = BuildColumnsView(facts);
    Check(view.usable == "358 of 360 rows usable" && !view.all_usable && view.check_line.empty(), "the rows that can be used are counted: " + view.usable);
    Check(Has(view.parts, "Train 286") || Has(view.parts, "Train 287"), "and the parts are of those: " + view.parts);
    const ColumnCard sound = Card(facts, "file");
    Check(sound.lines.size() == 3 && sound.lines[0].label == "Becomes" && sound.lines[0].link == "Show on canvas" && sound.lines[0].show_node == 7, "a Sound column says what it becomes, and shows the node");
    Check(sound.lines[1].label == "Checked" && sound.lines[1].tone == CheckTone::Warning && Has(sound.lines[1].hover, "row 12 'wavs/u12.wav'"), "how many files can be read, the first that cannot on hover");
    const ColumnCard speaker = Card(facts, "speaker");
    Check(speaker.title == "Values of a Category column" && speaker.lines.size() == 1 && speaker.lines[0].values.size() == 3 && speaker.lines[0].values[0] == "low 120 rows, 67.8 s",
          "a Category column has its values, each with its rows");
    Check(Card(facts, "text").lines.empty(), "a column nothing was found in says nothing");

    ColumnCard card = Card(facts, "durations");
    Check(card.hints.size() == 1 && !card.hints[0].taken && card.hints[0].hint.button == "Use these frames", "lengths that do not add up offer the frames that do");
    TakeHint(facts, RowOf(facts, "durations"), card.hints[0].hint);
    Check(Reading(facts) == "{\"durations\":{\"counted_in\":\"frames\",\"hop\":\"200\",\"rate\":\"16000\"}}", "taken, they are the column's settings: " + Reading(facts));
    Check(Card(facts, "durations").hints[0].taken && BuildColumnsView(facts).check_line == kReadAgain && BuildColumnsView(facts).check_warns, "and the rows are to be read again with them");

    facts.checking = true;
    Check(BuildColumnsView(facts).check_line == kReadingRows && !BuildColumnsView(facts).check_warns, "while Apply reads them the page says so");
    facts.checking = false;
    check.found.stopped = true;
    facts.check = std::make_shared<const CheckedTable>(check);
    Check(BuildColumnsView(facts).check_line == kReadingStopped && BuildColumnsView(facts).usable.empty(), "a reading that was stopped counts nothing");
    check.problem = "The folder cannot be read.";
    facts.check = std::make_shared<const CheckedTable>(check);
    Check(BuildColumnsView(facts).check_line == check.problem && BuildColumnsView(facts).check_warns, "one that failed says why");

    facts.made_of["file"] = {"", "", "No node makes frames of it.", -1};
    Check(Card(facts, "file").lines[0].link == "Add a Mel Spectrogram" && Card(facts, "file").lines[0].tone == CheckTone::Warning, "sounds nothing makes frames of offer the node that does");

    // Without a sound or a counted list in use nothing is read, and nothing said.
    SetUse(facts, RowOf(facts, "file"), ColumnUse::Off);
    SetReading(facts, RowOf(facts, "durations"), kCountedInReading, "");
    view = BuildColumnsView(facts);
    Check(!NeedsCheck(SetOf(facts), facts.saved.readings) && view.check_line.empty() && view.usable.empty() && Card(facts, "speaker").lines.empty(),
          "a table with neither pays for no reading and shows none: " + view.check_line);
}

void TestUse() {
    ColumnsFacts facts = FactsOf({{"a", Reals({1.5, 2.5, 3.5})}, {"b", Reals({4, 5, 6})}, {"t", Texts({"1", "2", "3"})}, {"day", Cells<arrow::Date32Builder, int32_t>({1, 2, 3})},
                                  {"y", Whole({0, 1, 0})}, {"__partition__", Whole({0, 0, 1})}},
                                 "y");
    ColumnsView view = BuildColumnsView(facts);
    Check(view.rows.size() == 5, "the run's own columns have no row");
    Check(Row(view, "a").pin == "Data" && Row(view, "b").pin == "Data" && Row(view, "y").pin == "Labels", "one input and an answer are Data and Labels");
    Check(!Row(view, "y").can_turn && Has(Row(view, "y").use_note, "label") && Row(view, "y").use_word == "Label", "the label is named, and turned off by choosing another one");
    const ColumnRow text = Row(view, "t");
    Check(!text.in_use && text.pin == "not used" && text.type.word == "Numbers" && Has(text.use_note, "stored as text"), "numbers stored as text are off, and say why: " + text.use_note);
    Check(!Row(view, "day").in_use && Row(view, "day").type.id.empty() && !Row(view, "day").can_turn && Has(Row(view, "day").use_note, "date32"), "a column no type reads says so: " + Row(view, "day").use_note);
    const std::string before = PinsText(view.pins);

    SetUse(facts, text, ColumnUse::Input);
    Check(facts.saved.types.at("t") == kNumbersType, "turned on, its type is chosen");
    Check(RowOf(facts, "t").in_use && RowOf(facts, "t").chosen && RowOf(facts, "t").pin == "Data", "and it is one of Data's columns");
    SetUse(facts, RowOf(facts, "t"), ColumnUse::Off);
    SetUse(facts, RowOf(facts, "b"), ColumnUse::Off);
    Check(!RowOf(facts, "t").in_use && !RowOf(facts, "b").in_use && facts.saved.roles == Parameters{{"b", "ignore"}, {"t", "ignore"}}, "turned off is the role ignore");
    SetUse(facts, RowOf(facts, "b"), ColumnUse::Input);
    SetUse(facts, RowOf(facts, "t"), ColumnUse::Input);
    view = BuildColumnsView(facts);
    Check(Row(view, "b").in_use && Row(view, "t").in_use && facts.saved.roles.empty(), "and on again");
    Check(PinsText(view.pins) == before, "the pins are the same list all along");

    for (const auto& [use, role, word] : std::vector<std::tuple<ColumnUse, std::string, std::string>>{
             {ColumnUse::Id, "id", "ID"}, {ColumnUse::Group, "group", "Group"}, {ColumnUse::Weight, "weight", "Weight"}}) {
        SetUse(facts, RowOf(facts, "a"), use);
        const ColumnRow row = RowOf(facts, "a");
        Check(facts.saved.roles.at("a") == role && !row.in_use && row.use == use && row.use_word == word && Has(row.use_note, word), word + " is a role that keeps the column out: " + row.use_note);
    }
    SetUse(facts, RowOf(facts, "a"), ColumnUse::Input);
    Check(facts.saved.roles.empty() && RowOf(facts, "a").in_use, "and Input takes it away");

    facts.saved.roles = {{"a", "numeric"}};
    SetUse(facts, RowOf(facts, "a"), ColumnUse::Input);
    Check(RowOf(facts, "a").in_use && facts.saved.roles.size() == 1, "a role that keeps nothing out stays as Data Studio saved it");
    facts.weight_column = "a";
    Check(!RowOf(facts, "a").in_use && !RowOf(facts, "a").can_turn && Has(RowOf(facts, "a").use_note, "Weight column"), "the Data Loader's weight column is no input, and says where that is set");
}

// pandas writes the index of a table as a column without a name.
void TestNoName() {
    ColumnsFacts facts = FactsOf({{"", Whole({0, 1, 2})}, {"a", Reals({1.5, 2.5, 3.5})}, {"y", Whole({0, 1, 0})}});
    ColumnRow row = RowOf(facts, "");
    Check(row.in_use && row.can_turn && row.use_note.empty(), "a column without a name is an input that can be turned off: " + row.use_note);
    for (const UseChoice& choice : UseChoicesOf(facts, row)) {
        const bool by_name = choice.use == ColumnUse::Label || choice.use == ColumnUse::Event;
        Check(Has(choice.problem, "no name") == by_name, choice.word + (by_name ? " asks for a name" : " needs none") + ": " + choice.problem);
    }
    SetUse(facts, row, ColumnUse::Off);
    row = RowOf(facts, "");
    Check(!row.in_use && row.can_turn && facts.saved.roles == Parameters{{"", "ignore"}}, "turned off it stays off: " + row.use_note);
    gui::MLNode node;
    WriteSavedColumns({}, facts.saved, node.parameters);
    Check(RoleKeptOutColumns(node, "", nullptr).size() == 1 && RoleKeptOutColumns(node, "y", nullptr).size() == 1,
          "and training leaves it out, with a label and without one");
}

// The label and the event as they were set on the Source tab.
void TestLabel() {
    ColumnsFacts facts = FactsOf({{"time", Reals({1.5, 2.5, 3.5, 9})}, {"event", Whole({0, 1, 0, 1})}, {"kind", Texts({"x", "y", "x", "y"})}, {"a", Reals({1, 2, 3, 4})}});
    facts.has_loader = true;
    Check(!UseChoicesOf(facts, RowOf(facts, "event"))[2].problem.empty(), "without a label no column is read with it: " + UseChoicesOf(facts, RowOf(facts, "event"))[2].problem);
    SetUse(facts, RowOf(facts, "time"), ColumnUse::Label);
    SetUse(facts, RowOf(facts, "event"), ColumnUse::Event);
    Check(facts.saved.label == "time" && facts.saved.event == "event", "the label and the event are the node's own parameters");
    ColumnRow event = RowOf(facts, "event");
    Check(event.pin == "Labels" && !event.can_turn && event.use_word == "Event" && Has(event.use_note, "with the label"), "the event comes with the label, and is no input: " + event.use_note);
    facts.more_targets.emplace();
    event = RowOf(facts, "event");
    Check(event.in_use && event.can_turn && event.pin == "Data" && Has(event.use_note, "reads no event"), "a loss that reads none leaves it an input, and the page says so: " + event.use_note);
    facts.more_targets.reset();
    SetUse(facts, RowOf(facts, "kind"), ColumnUse::Label);
    Check(facts.saved.label == "kind" && RowOf(facts, "time").in_use && RowOf(facts, "time").pin == "Data", "another label gives the former one back as an input");
    SetUse(facts, RowOf(facts, "kind"), ColumnUse::Off);
    Check(facts.saved.label.empty() && facts.saved.event.empty() && facts.saved.roles == Parameters{{"kind", "ignore"}}, "without a label there is no event");
    facts.saved.label = "gone";
    Check(Has(First(BuildColumnsView(facts).warnings), "'gone' is not a column"), "a label the file lacks is named: " + First(BuildColumnsView(facts).warnings));

    ColumnsFacts none = FactsOf({{"a", Reals({1, 2, 3})}, {"target", Whole({0, 1, 0})}});
    ColumnsView offer = BuildColumnsView(none);
    Check(offer.label_offer == 1u && Has(offer.label_line, "No column is the label"), "a column named like a label is offered, and nothing is chosen: " + offer.label_line);
    none.split_label = "target";
    offer = BuildColumnsView(none);
    Check(!offer.label_offer && Has(offer.label_line, "The Data Split of the graph takes 'target'"), "not when the Data Split names one: " + offer.label_line);

    // Numbers stored as text: classes as the label, numbers as an input.
    ColumnsFacts former = FactsOf({{"code", Texts(Repeat({"1", "2", "3"}, 60))}}, "code");
    const std::string as_label = RowOf(former, "code").type.id, as_input = former.looks[0].options.front().id;
    SetUse(former, RowOf(former, "code"), ColumnUse::Input);
    Check(as_label != as_input && RowOf(former, "code").in_use && RowOf(former, "code").type.id == as_input,
          "a former label turned on has the type of an input: " + RowOf(former, "code").type.id + ", not " + as_label);

    // As stored: text, whole, decimal; and what the graph's loss makes of it.
    for (const auto& [label, type] : std::vector<std::pair<Column, std::string>>{{Texts(Repeat({"cat", "dog"}, 40)), "Category"},
                                                                                {Whole(std::vector<std::optional<int64_t>>(40, 1)), "Category"},
                                                                                {Reals({0.25, 1.5, 7.125, 3.5}), "Numbers"},
                                                                                {Texts({"0.25", "1.5", "7.125", "3.5"}), "Numbers"}}) {
        const ColumnRow row = RowOf(FactsOf({{"y", label}}, "y"), "y");
        Check(row.in_use && row.type.word == type && row.pin == "Labels" && row.type_note.empty(), "a label stored as " + label->type()->ToString() + " is " + row.type.word + ": " + row.in_the_file);
    }
    ColumnsFacts read = FactsOf({{"y", Whole({0, 1, 0, 1})}, {"a", Reals({1, 2.5, 3, 4})}}, "y");
    read.label_type = kNumbersType;
    Check(RowOf(read, "y").type.word == "Numbers" && Has(RowOf(read, "y").type_note, "The loss"), "a loss for numbers reads whole numbers as numbers: " + RowOf(read, "y").type_note);
    read.label_type = kCategoryType;
    Check(RowOf(read, "y").type.word == "Category" && read.saved.types.empty(), "and one for classes as classes; nothing is saved for it");
}

// Between the Data Input and the Data Loader a step makes other columns.
void TestSteps() {
    ColumnsFacts facts = FactsOf({{"a", Reals({1, 2.5})}, {"t", Texts({"x", "y"})}});
    facts.has_loader = facts.steps_between = true;
    SetUse(facts, RowOf(facts, "t"), ColumnUse::Off);
    const ColumnsView view = BuildColumnsView(facts);
    Check(Row(view, "a").pin == kNextStep && Row(view, "a").use_note.empty() && Row(view, "t").pin == kNotUsed && view.warnings.empty() && view.summary == "1 of 2 columns in use",
          "the columns go to the step, and no pin is said to read them: " + view.summary);
}

void TestType() {
    ColumnsFacts facts = FactsOf({{"code", Whole({3, 5, 3, 5})}, {"a", Reals({1, 2.5, 3, 4})}});
    Check(RowOf(facts, "code").type.word == "Numbers" && !RowOf(facts, "code").chosen, "whole numbers are Numbers first");
    SetType(facts, RowOf(facts, "code"), kCategoryType);
    ColumnsView view = BuildColumnsView(facts);
    Check(Row(view, "code").type.word == "Category" && Row(view, "code").chosen && Row(view, "code").pin == "code" && Row(view, "a").pin == "a", "read as Category it has a pin of its own");
    facts.has_loader = true;
    Check(PinsText(BuildColumnsView(facts).pins) == "Data: numbers(*); Labels: category(*label)" && Has(RowOf(facts, "code").use_note, "no pin reads it"),
          "a Data Loader without a list keeps Data and Labels, and the page says which column has no pin");
    Check(BuildColumnsView(facts).summary == "1 of 2 columns in use, 2 pins", "and does not count it: " + BuildColumnsView(facts).summary);
    facts.has_loader = false;
    SetType(facts, RowOf(facts, "code"), kNumbersType);
    Check(facts.saved.types.empty(), "the type its cells say takes the choice away");
    SetType(facts, RowOf(facts, "code"), kSoundType);
    view = BuildColumnsView(facts);
    Check(Row(view, "code").type.word == "Sound" && !Row(view, "code").warnings.empty(), "a type its cells do not look like is kept, with a warning: " + First(Row(view, "code").warnings));
    facts.saved.types["code"] = "gone_type";
    view = BuildColumnsView(facts);
    Check(Has(Row(view, "code").type.warning, "plugin") && Row(view, "code").type.word == "gone_type", "a type whose plugin is gone is named");
    Check(Has(First(view.warnings), "gone_type"), "and so on the page: " + First(view.warnings));

    ColumnsFacts text = FactsOf({{"n", Texts({"1", "2"})}, {"a", Whole({1, 2})}});
    SetUse(text, RowOf(text, "n"), ColumnUse::Input);
    SetType(text, RowOf(text, "n"), kNumbersType);
    Check(RowOf(text, "n").in_use, "choosing the same type again does not turn a column off");
}

// "Which columns are read from the file at all": selected_columns.
// A column of a CSV file may be read as numbers or as it is written.
void TestBothReadings() {
    std::printf("A file read both ways\n");
    const auto ids = [](const std::vector<TypeOption>& options) {
        std::string text;
        for (const TypeOption& option : options) text += (text.empty() ? "" : " ") + option.id + (option.best ? "*" : "");
        return text;
    };
    const std::vector<std::pair<std::string, Column>> typed = {{"code", Whole({7, 12, 7, 42})}, {"word", Texts({"one", std::nullopt, "two", "two"})}};
    const std::vector<std::pair<std::string, Column>> plain = {{"code", Texts({"007", "012", "007", "042"})}, {"word", Texts({"one", "nan", "two", "two"})}};
    FileLooks read;
    read.found = LookAtColumns(*TableOf(typed));
    read.written = LookAtColumns(*TableOf(plain));
    const auto as_found = LooksOf(read, {});
    Check(as_found.size() == 2 && as_found[0].example == "7" && ids(read.found[0].options).find("text") == std::string::npos, "the cells are those of the load: " + as_found[0].example);
    Check(ids(as_found[0].options).rfind(ids(read.found[0].options) + " text", 0) == 0, "numbers can be texts too, and are still taken for what they were: " + ids(as_found[0].options));
    Check(ids(as_found[1].options) == ids(read.found[1].options) && as_found[1].missing == read.found[1].missing, "a text has the types it had: " + ids(as_found[1].options));

    const auto as_texts = LooksOf(read, {"code", "word"});
    Check(as_texts[0].example == "007" && as_texts[1].missing == "0", "chosen as Text, the cells are as they are written: " + as_texts[0].example + ", missing " + as_texts[1].missing);
    Check(ids(as_texts[0].options) == ids(as_found[0].options), "and the way back to numbers stays: " + ids(as_texts[0].options));

    // The loaded table is known from more rows than the start of its file.
    read.loaded = LookAtColumns(*TableOf({{"code", Whole({7, 12, 7, 42, 99})}, {"word", Texts({"one", std::nullopt, "two", "two", "six"})}}));
    Check(LooksOf(read, {})[0].distinct == read.loaded[0].distinct && LooksOf(read, {})[1].distinct == read.loaded[1].distinct, "a loaded column is what the whole table says");
    Check(LooksOf(read, {"code"})[0].example == "007", "one that is to be read again as text shows the file's cells until then");
    read.loaded = LookAtColumns(*TableOf({{"code", Texts({"007", "012", "007", "042", "099"})}}));
    read.part = true;
    const auto part = LooksOf(read, {"code"});
    Check(part.size() == 2 && part[0].example == "007" && part[0].distinct == read.loaded[0].distinct && ids(part[0].options) == ids(as_found[0].options),
          "loaded as text, it says what the whole table holds, and the numbers it would be: " + ids(part[0].options));
    Check(LooksOf(read, {})[0].example == "7", "and it is numbers again when the choice goes, before it is loaded so");

    // Two columns of one name keep their places.
    read = {};
    read.found = LookAtColumns(*TableOf({{"a", Whole({1, 2})}, {"a", Whole({30, 40})}}));
    read.written = LookAtColumns(*TableOf({{"a", Texts({"01", "02"})}, {"a", Texts({"30", "40"})}}));
    Check(LooksOf(read, {}).size() == 2 && LooksOf(read, {})[1].example == "30", "a second column of a name stays as it is");
    read.found.clear();
    Check(LooksOf(read, {}).empty(), "nothing read, no columns");

    ColumnsFacts facts;
    read = {};
    read.found = LookAtColumns(*TableOf(typed));
    read.written = LookAtColumns(*TableOf(plain));
    facts.looks = LooksOf(read, {});
    Check(Choice(TypeChoicesOf(facts, RowOf(facts, "code")), "text").can_read, "Text can be chosen for a column of digits");
    SetType(facts, RowOf(facts, "code"), "text");
    Check(facts.saved.types == Parameters{{"code", "text"}}, "and is saved");
    facts.looks = LooksOf(read, ColumnsReadAsWritten(facts.saved.types));
    Check(RowOf(facts, "code").type.id == "text", "the row says so");
    SetType(facts, RowOf(facts, "code"), "numbers");
    Check(facts.saved.types.empty(), "Numbers, what it is found to be, leaves nothing saved");
}

void TestLoaded() {
    ColumnsFacts facts = FactsOf({{"a", Reals({1, 2})}, {"b", Reals({1, 2})}, {"c", Reals({1, 2})}, {"y", Whole({0, 1})}}, "y");
    SetLoaded(facts, RowOf(facts, "b"), false);
    Check(facts.saved.loaded == std::vector<std::string>{"a", "c", "y"}, "a column left in the file: the others are read, in the file's order");
    Check(!RowOf(facts, "b").in_use && Has(RowOf(facts, "b").use_note, "not read from the file") && RowOf(facts, "b").can_turn, "its row stays and says so");
    Check(!WhyLoaded(facts, RowOf(facts, "y")).empty() && WhyLoaded(facts, RowOf(facts, "a")).empty(), "the label is always read: " + WhyLoaded(facts, RowOf(facts, "y")));
    SetLoaded(facts, RowOf(facts, "a"), false);
    SetUse(facts, RowOf(facts, "a"), ColumnUse::Label);
    Check(facts.saved.loaded == std::vector<std::string>{"a", "c", "y"} && facts.saved.label == "a", "a column made the label is read again");
    SetUse(facts, RowOf(facts, "b"), ColumnUse::Input);
    Check(facts.saved.loaded.empty() && RowOf(facts, "b").in_use, "turned on again, every column is read, and the list is empty as before");
    facts.time_column = "c";
    facts.saved.loaded = {"a", "b"};
    Check(RowOf(facts, "c").in_use && !WhyLoaded(facts, RowOf(facts, "c")).empty(), "the column the rows are sorted by is always read: " + WhyLoaded(facts, RowOf(facts, "c")));
    ColumnsFacts one = FactsOf({{"a", Reals({1, 2})}});
    Check(!WhyLoaded(one, RowOf(one, "a")).empty(), "the only column cannot be left out: " + WhyLoaded(one, RowOf(one, "a")));
    SetLoaded(one, RowOf(one, "a"), false);
    Check(one.saved.loaded.empty(), "and is not");

    // The list names a column: of two of one name it reads the first, once.
    ColumnsFacts twice = FactsOf({{"a", Whole({1, 2})}, {"a", Reals({3, 4})}, {"b", Reals({1, 2})}, {"y", Whole({0, 1})}}, "y");
    SetLoaded(twice, RowOf(twice, "b"), false);
    Check(twice.saved.loaded == std::vector<std::string>{"a", "y"}, "a name is listed once");
    SetLoaded(twice, RowOf(twice, "b"), true);
    Check(twice.saved.loaded.empty(), "and every column is every column");
    SavedColumns listed;
    listed.loaded = {"a", "y"};
    Check(KeepColumnsThere(listed, {"a", "a", "b", "y"}) && listed.loaded == std::vector<std::string>{"a", "y"}, "also when the names of the data come twice");
    // Written by hand in another order, which is the one the load takes them in.
    listed.loaded = {"y", "b", "a"};
    Check(KeepColumnsThere(listed, {"a", "b", "c", "y"}) && listed.loaded == std::vector<std::string>{"y", "b", "a"}, "a list that fits the data stays as it is");
    // Only the loaded part could be looked at.
    ColumnsFacts part = FactsOf({{"a", Reals({1, 2})}, {"b", Reals({1, 2})}});
    part.looks_whole = false;
    part.saved.loaded = {"a", "b"};
    SetLoaded(part, RowOf(part, "b"), false);
    SetLoaded(part, RowOf(part, "b"), true);
    Check(part.saved.loaded == std::vector<std::string>{"a", "b"}, "a column taken back does not read the ones that are not shown");
}

// Another file, or the same one with other columns, under the choices saved.
void TestAnotherFile() {
    SavedColumns saved;
    saved.label = "y";
    saved.event = "e";
    saved.loaded = {"gone", "b"};
    Check(KeepColumnsThere(saved, {"y", "b", "e", "c"}) && saved.loaded == std::vector<std::string>{"y", "b", "e"}, "the label and the event are read whatever the list says, in the file's order");
    SavedColumns other = saved;
    Check(!KeepColumnsThere(other, {"p", "q"}) && other.label.empty() && other.loaded == saved.loaded, "a file with none of them is said, not read whole");
    Check(KeepColumnsThere(saved, {"y", "b", "e", "day"}, {"day"}) && saved.loaded == std::vector<std::string>{"y", "b", "e", "day"}, "so is a column another setting needs");
    SavedColumns all;
    all.label = "y";
    all.types = {{"gone", kTextType}};
    Check(KeepColumnsThere(all, {"y"}) && all.label == "y" && all.loaded.empty() && all.types.size() == 1, "without a list every column is read, and a type for a column that may come back stays");

    ColumnsFacts facts = FactsOf({{"label", Whole({0, 1})}, {"a", Reals({1, 2})}}, "label");
    facts.label_note = "The label is chosen on Source.";
    bool locked = true;
    for (const UseChoice& choice : UseChoicesOf(facts, RowOf(facts, "label"))) locked = locked && choice.problem == facts.label_note;
    const auto of_input = UseChoicesOf(facts, RowOf(facts, "a"));
    Check(locked && of_input[1].problem == facts.label_note && of_input[0].problem.empty(), "a label chosen elsewhere is not chosen here");
}

void TestCounts() {
    ColumnsFacts facts = FactsOf({{"t", Texts({"a", "b", "", std::nullopt, "a"})}, {"x", Reals({1, 1, 1, 1, std::nan("")})}});
    Check(RowOf(facts, "t").distinct == "2" && RowOf(facts, "t").missing == "2 (40.0%)", "of a short table every cell is counted: " + RowOf(facts, "t").missing);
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
    const ColumnRow counted = RowOf(facts, "t");
    Check(counted.distinct == "54,321 (about)" && counted.missing == "123 (under 0.1%)", "the profile's counts are of every row: " + counted.distinct + ", " + counted.missing);
    profile.error = "stopped";
    Check(RowOf(facts, "t").distinct == "2", "a profile that failed is not shown");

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
    Check(view.warnings.size() == 1 && Has(view.warnings[0], "2 columns are named 'note'"), "and are named: " + First(view.warnings));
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
    const ColumnsView no_rows = BuildColumnsView(FactsOf({{"a", Reals({})}, {"t", Texts({})}}));
    Check(no_rows.rows.size() == 2 && Row(no_rows, "a").in_use, "a table without rows still has its columns");
    Check(BuildColumnsView(FactsOf({{"a", Reals({1})}, {"t", Texts({"x"})}})).rows.size() == 2, "and so has one of one row");
}

// Every way Arrow stores a column gets a row: a type, or the reason for none.
void TestStorage() {
    const auto cast = [](const std::shared_ptr<arrow::DataType>& type) {
        const auto made = arrow::MakeArrayOfNull(type, 2);
        Must(made.status());
        return std::make_shared<arrow::ChunkedArray>(*made);
    };
    std::vector<std::pair<std::string, Column>> columns = {
        {"int8", Cells<arrow::Int8Builder, int8_t>({1, 2})},       {"int16", Cells<arrow::Int16Builder, int16_t>({1, 2})},
        {"int32", Cells<arrow::Int32Builder, int32_t>({1, 2})},    {"int64", Whole({1, 2})},
        {"uint8", Cells<arrow::UInt8Builder, uint8_t>({1, 2})},    {"uint64", Cells<arrow::UInt64Builder, uint64_t>({1, 2})},
        {"float", Cells<arrow::FloatBuilder, float>({1.5f, 2})},   {"double", Reals({1.5, 2})},
        {"bool", Flags({true, false})},                            {"text", Texts({"a b", "c"})},
        {"large_text", Cells<arrow::LargeStringBuilder, std::string>({"a", "b"})}, {"names", Names({"a", "b"})},
        {"list", Lists<arrow::DoubleBuilder, double>({{{1, 2}}, {{3}}})},          {"date", Cells<arrow::Date32Builder, int32_t>({1, 2})},
        {"decimal", cast(arrow::decimal128(10, 2))},               {"time", cast(arrow::timestamp(arrow::TimeUnit::SECOND))},
        {"struct", cast(arrow::struct_({arrow::field("x", arrow::int32())}))},     {"bytes", cast(arrow::binary())},
        {"nothing", cast(arrow::null())}};
    const ColumnsView view = BuildColumnsView(FactsOf(columns));
    std::map<std::string, std::string> words;
    bool explained = view.rows.size() == columns.size();
    for (const ColumnRow& row : view.rows) {
        words[row.name] = row.type.word;
        if (row.type.id.empty()) explained = explained && !row.use_note.empty() && !row.in_use;
    }
    Check(explained, "a column of every storage has a row, and one no type reads says why");
    bool numbers = true;
    for (const char* name : {"int8", "int16", "int32", "int64", "uint8", "uint64", "float", "double"}) numbers = numbers && words[name] == "Numbers";
    Check(numbers && words["bool"] == "Category" && words["names"] == "Category" && words["list"] == "Number list" && words["text"] == "Text",
          "numbers are Numbers, true / false and names Category, lists Number list");
    Check(words["date"].empty() && words["time"].empty() && words["struct"].empty() && words["bytes"].empty() && words["nothing"].empty(), "dates, structs, bytes and nothing at all have no type");
}

void TestFiles() {
    std::vector<std::optional<std::string>> pictures, sounds;
    for (int i = 0; i < 12; ++i) {
        pictures.push_back("scans/p" + std::to_string(i) + ".png");
        sounds.push_back("wavs/s" + std::to_string(i) + ".wav");
    }
    const auto folder = std::filesystem::temp_directory_path() / "cyxwiz_columns_files";
    std::filesystem::create_directories(folder / "wavs");
    for (const auto& name : sounds) std::ofstream(folder / *name) << "x";
    ColumnSampleOptions options;
    options.folder = folder.string();
    ColumnsFacts facts;
    facts.looks = LookAtColumns(*TableOf({{"scan", Texts(pictures)}, {"sound", Texts(sounds)}}), options);
    const ColumnsView view = BuildColumnsView(facts);
    Check(Row(view, "scan").type.word == "Picture" && Row(view, "sound").type.word == "Sound" && Row(view, "scan").pin == "scan", "columns of file names are Picture and Sound, a pin each");
    Check(!Row(view, "scan").warnings.empty() && Row(view, "sound").warnings.empty(), "files that are not there are warned about before training: " + First(Row(view, "scan").warnings));
    Check(TypeChoicesOf(facts, Row(view, "scan")).size() == TypesOfData::Instance().All().size() && Choice(TypeChoicesOf(facts, Row(view, "scan")), kTextType).can_read &&
              !Choice(TypeChoicesOf(facts, Row(view, "scan")), kSoundType).can_read,
          "names of pictures can be read as text, and not as sounds");
    std::filesystem::remove_all(folder);
}

// A folder of files, or another set whose kind says what its columns are.
void TestFixed() {
    ColumnsFacts facts;
    facts.fixed = FolderColumns(kPictureType, true);
    facts.fixed_note = "A folder of files has these two columns.";
    facts.looks.resize(2);
    facts.looks[0].name = kFilesColumn;
    facts.looks[0].example = "cat/1.png: 360 files";
    facts.looks[1].name = kFolderColumn;
    facts.saved.roles = {{"file", "id"}};
    const ColumnsView view = BuildColumnsView(facts);
    Check(Row(view, "file").type.word == "Picture" && Row(view, "file").pin == "Data" && Row(view, "folder").pin == "Labels" && Row(view, "folder").use_word == "Label",
          "a folder of pictures is a column of pictures, and its folders the label");
    Check(!Row(view, "file").can_turn && Row(view, "file").use_note == facts.fixed_note && Row(view, "file").type_note == facts.fixed_note && Row(view, "file").use_word.empty(),
          "nothing of it is chosen on the page, and it says why");
    Check(Row(view, "file").in_the_file == "cat/1.png: 360 files" && Row(view, "file").warnings.empty(), "with what the folder holds");

    // A table of which a use names the columns.
    ColumnsFacts named = FactsOf(Recordings());
    named.fixed = SetColumns{{"text", kTextType, SetColumn::Known::Chosen}, {"speaker", kCategoryType, SetColumn::Known::Chosen, true, true}};
    named.fixed_note = "Text reads two columns.";
    ColumnsView read = BuildColumnsView(named);
    Check(read.rows.size() == 4 && Row(read, "text").in_use && Row(read, "speaker").use == ColumnUse::Label && !Row(read, "file").in_use && !Row(read, "durations").in_use &&
              Row(read, "file").type.word == "Sound" && read.summary == "2 of 4 columns in use, 2 pins",
          "every column has its row, and only the named ones are in use: " + read.summary);
    Check(!WhyLoaded(named, Row(read, "text")).empty() && WhyLoaded(named, Row(read, "file")).empty(), "the others can be left in the file");
    (*named.fixed)[0].name = "words";
    Check(Has(First(BuildColumnsView(named).warnings), "'words' is not a column"), "a name the file lacks is said: " + First(BuildColumnsView(named).warnings));
}

// What a click leaves on the node is what the old screens left there.
void TestSaved() {
    const std::string odd = "Gr\xC3\xB6\xC3\x9F" "e, \"x\"; (*) = a:b\\c\t";
    const Parameters old = {{"label_column", "y"}, {"event_column", "e"}, {"selected_columns", "[ \"a\",\"y\" ]"}, {"column_roles", "{\"b\" : \"id\", \"a\":\"numeric\"}"},
                            {"column_types", "{ \"a\":\"category\"}"}, {"file_path", "x.csv"}};
    std::vector<std::string> problems;
    const SavedColumns read = ReadSavedColumns(old, problems);
    Check(problems.empty() && read.label == "y" && read.event == "e" && read.loaded == std::vector<std::string>{"a", "y"} && read.roles.at("b") == "id" &&
              read.types.at("a") == kCategoryType,
          "a node saved by the old screens is read");
    Parameters now = old;
    WriteSavedColumns(read, read, now);
    Check(now == old, "nothing changed: its parameters are the same to the byte");
    Parameters bare = {{"file_path", "x.csv"}};
    WriteSavedColumns(ReadSavedColumns(bare, problems), ReadSavedColumns(bare, problems), bare);
    Check(bare == Parameters{{"file_path", "x.csv"}}, "and a node without them gets none");

    SavedColumns edited = read;
    edited.roles.erase("b");
    edited.roles.erase("a");
    WriteSavedColumns(read, edited, now);
    Check(!now.count("column_roles") && now.at("column_types") == old.at("column_types"), "only what changed is written, and an empty one is taken off");

    ColumnsFacts facts = FactsOf({{odd, Texts({"1", "2", "3"})}, {"b", Reals({1, 2, 3})}, {"y", Whole({0, 1, 0})}}, "y");
    const SavedColumns first = facts.saved;
    SetUse(facts, RowOf(facts, odd), ColumnUse::Input);
    SetUse(facts, RowOf(facts, "b"), ColumnUse::Off);
    Parameters written = {{"label_column", "y"}};
    WriteSavedColumns(first, facts.saved, written);
    Check(ReadSavedColumns(written, problems) == facts.saved && problems.empty(), "a name with every special character is saved and read back: " + written.at("column_types"));
    gui::MLNode node;
    node.parameters = written;
    bool readable = false;
    const auto kept_out = RoleKeptOutColumns(node, "y", &readable);
    std::map<std::string, std::string> types;
    std::string error;
    Check(readable && kept_out == std::vector<std::pair<std::string, std::string>>{{"b", "ignore"}} && ReadColumnTypes(written.at(kColumnTypesParameter), types, error) &&
              types.at(odd) == kNumbersType,
          "Compile and the Data Loader read the same choices from it");

    facts.saved.types["bad\xFFname"] = kTextType;
    facts.saved.loaded = {"bad\xFFname"};
    WriteSavedColumns(first, facts.saved, written);
    Check(!ReadSavedColumns(written, problems).types.empty(), "a name that is not UTF-8 does not stop the page");

    problems.clear();
    const Parameters broken = {{"column_roles", "[1]"}, {"column_types", "{\"a\":3}"}, {"selected_columns", "a,b"}};
    const SavedColumns none = ReadSavedColumns(broken, problems);
    Check(problems.size() == 3 && none == SavedColumns{}, "what cannot be read is said, one sentence each: " + First(problems));
    now = broken;
    WriteSavedColumns(none, none, now);
    Check(now == broken, "and is not written over until something is chosen");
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
    const ColumnsFacts facts = FactsOf(columns, "kind");
    const ColumnsView view = BuildColumnsView(facts);
    const ColumnRow& scan = Row(view, "scan");
    Check(scan.type.word == "Point cloud" && scan.in_the_file == "a.ply: point files" && scan.pin == "scan" && scan.type.place == 6, "it is recognised, shown and gets a pin");
    Check(Has(HowFoundText(), "Point cloud: the cells name point files.") && Choice(TypeChoicesOf(facts, scan), "point_cloud").can_read &&
              !Choice(TypeChoicesOf(facts, Row(view, "h")), "point_cloud").can_read,
          "a line in the help and a button on every column");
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
    Check(RowOf(FactsOf(columns, "kind"), "scan").type.word == "Text", "without its plugin the column is a text again");
    Check(ParsePins(text, back, error) && back == pins && Has(PinsProblem(back), "point_cloud"), "and its saved pin is kept and named");
}

double Milliseconds(const std::function<void()>& run) {
    const auto start = std::chrono::steady_clock::now();
    run();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

void TestCost() {
    for (const bool numbers : {true, false}) {
        std::vector<std::pair<std::string, Column>> columns;
        const auto recordings = Recordings();
        std::vector<std::optional<double>> values;
        for (int i = 0; i < 360; ++i) values.push_back(i * 0.37);
        const Column real = Reals(values);
        for (int c = 0; c < 2000; ++c) columns.emplace_back("c" + std::to_string(c), numbers ? real : recordings[static_cast<size_t>(c % 4)].second);
        const auto table = TableOf(columns);
        ColumnsFacts facts;
        const double look = Milliseconds([&] { facts.looks = LookAtColumns(*table); });
        ColumnsView view;
        const double build = Milliseconds([&] { view = BuildColumnsView(facts); });
        const double click = Milliseconds([&] {
            SetUse(facts, view.rows[1000], ColumnUse::Off);
            view = BuildColumnsView(facts);
        });
        std::printf("2,000 columns of %s: the look %.1f ms (on a worker), the page %.1f ms, a click %.1f ms\n", numbers ? "numbers" : "four types", look, build, click);
        Check(view.rows.size() == 2000 && view.pins.size() == (numbers ? 2u : 1999u) && !view.rows[1000].in_use, "2,000 columns each have their row");
    }
}

}  // namespace

int main() {
    try {
        TestTheDrawing();
        TestSettings();
        TestCountedAmongSeveral();
        TestReadingSaved();
        TestWhatApplyFound();
        TestUse();
        TestNoName();
        TestLabel();
        TestSteps();
        TestType();
        TestBothReadings();
        TestLoaded();
        TestAnotherFile();
        TestCounts();
        TestWarnings();
        TestStorage();
        TestFiles();
        TestFixed();
        TestSaved();
        TestTypeFromOutside();
        TestCost();
    } catch (const std::exception& e) {
        Check(false, std::string("stopped by: ") + e.what());
    }
    std::printf(failures == 0 ? "All tests passed\n" : "%d tests failed\n", failures);
    return failures == 0 ? 0 : 1;
}
