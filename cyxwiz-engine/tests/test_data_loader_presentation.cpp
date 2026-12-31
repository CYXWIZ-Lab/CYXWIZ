// The Data Loader as Properties and its dialog show it
// (core/data_loader_presentation.h): only what the user changed is written,
// a setting without a meaning for the data says why, and a row a pin tells what
// it reads, how it comes and where it goes, for the types the Engine knows and
// for one it does not.

#include "data_column_test_util.h"

#include "core/data_loader_presentation.h"
#include "core/graph_node_factory.h"

#include <iostream>

using namespace cyxwiz;
using namespace cyxwiz::loader_view;
using namespace data_columns_test;

namespace {

namespace keys = loader_keys;
using Parameters = std::map<std::string, std::string>;

// A table of recordings: a file, its text, who speaks, and a column kept out.
Facts Recordings() {
    Facts facts;
    facts.linked = facts.loaded = facts.table = true;
    facts.source = "Voices";
    facts.rows = 360;
    facts.set = {{"file", kSoundType, SetColumn::Known::Guessed, true, false},
                 {"text", kTextType, SetColumn::Known::Guessed, true, false},
                 {"speaker", kCategoryType, SetColumn::Known::Guessed, true, true},
                 {"seconds", kNumbersType, SetColumn::Known::Stored, true, false},
                 {"note", kTextType, SetColumn::Known::Guessed, false, false}};
    facts.readable_as = {{kSoundType, kTextType}, {kTextType}, {kCategoryType, kTextType}, {kNumbersType, kCategoryType}, {kTextType}};
    facts.number_columns = {"seconds"};
    return facts;
}

Facts Numbers() {
    Facts facts;
    facts.linked = facts.loaded = facts.table = true;
    facts.rows = 100;
    facts.set = {{"a", kNumbersType, SetColumn::Known::Stored, true, false},
                 {"b", kNumbersType, SetColumn::Known::Stored, true, false},
                 {"y", kNumbersType, SetColumn::Known::Stored, true, true}};
    facts.number_columns = {"a", "b", "y"};
    return facts;
}

struct Graph {
    std::vector<gui::MLNode> nodes;
    std::vector<gui::NodeLink> links;
    gui::MLNode& Loader() { return nodes.front(); }
};

// The loader with these pins; pin 0 to a Dense, pin 1 to a loss.
Graph GraphOf(const std::vector<DataPin>& pins) {
    Graph graph;
    gui::MLNode loader;
    loader.id = 1;
    loader.type = gui::NodeType::DataLoader;
    loader.name = "Data Loader";
    loader.parameters[kPinsParameter] = PinsText(pins);
    int id = 100;
    for (const DataPin& pin : pins) {
        gui::NodePin output;
        output.id = id++;
        output.name = pin.name;
        loader.outputs.push_back(output);
    }
    const auto taker = [&](int node_id, gui::NodeType type, const char* name, const char* input, gui::PinType pin_type) {
        gui::MLNode node;
        node.id = node_id;
        node.type = type;
        node.name = name;
        gui::NodePin pin;
        pin.id = node_id * 1000;
        pin.name = input;
        pin.type = pin_type;
        node.inputs.push_back(pin);
        return node;
    };
    graph.nodes = {loader, taker(2, gui::NodeType::Dense, "Dense", "Input", gui::PinType::Tensor),
                   taker(3, gui::NodeType::CrossEntropyLoss, "Loss", "Target", gui::PinType::Labels)};
    const auto wire = [&](int link_id, int from, int to) {
        gui::NodeLink link;
        link.id = link_id;
        link.from_node = 1;
        link.from_pin = from;
        link.to_node = to;
        link.to_pin = to * 1000;
        graph.links.push_back(link);
    };
    if (pins.size() > 0) wire(1, 100, 2);
    if (pins.size() > 1) wire(2, 101, 3);
    return graph;
}

void TestOnlyWhatWasChanged() {
    const Parameters old{{"batch_size", "16"}, {"epochs", "3"}};
    Settings settings(old);
    Check(settings.Int("batch_size") == 16 && settings.Int("epochs") == 3 && settings.On("shuffle"), "the node's values, and what a missing one means");
    Check(!settings.On(keys::kSimilarLengths), "a graph saved before Similar lengths trains without it, and the screen says so");
    Check(settings.Int("num_workers") == 0 && settings.Int("prefetch_factor") == 0, "a missing worker count and prefetch are the 0 the run uses");
    settings.Set("epochs", 3);
    settings.Set(keys::kRowsToUse, "all");
    settings.Set(keys::kViewsPerRow, 1);
    Check(!settings.Changed() && settings.Values() == old, "choosing what is there already changes nothing");
    settings.Set("epochs", 20);
    settings.Set("epochs", 3);
    Check(!settings.Changed(), "a value put back is no change");
    settings.Set("epochs", 20);
    settings.Set(keys::kRowsShare, 0.25);
    Parameters written{{"batch_size", "64"}, {"epochs", "3"}, {"other", "kept"}};
    settings.WriteTo(written);
    Check(written == Parameters{{"batch_size", "64"}, {"epochs", "20"}, {"other", "kept"}, {keys::kRowsShare, "0.25"}},
          "only the two edits are written, over what the node has by then");
    settings.Follow({{"batch_size", "64"}, {"epochs", "3"}});
    Check(settings.Int("batch_size") == 64 && settings.Int("epochs") == 20, "a change made elsewhere shows, under the edits");
    settings.Remove("batch_size");
    settings.WriteTo(written);
    Check(written.count("batch_size") == 0 && settings.Int("batch_size") == 32, "a setting taken away reads as a missing one");
}

void TestOneChoiceHowARunEnds() {
    Settings settings(Parameters{});
    Check(StopAfterOf(settings) == StopAfter::AllEpochs, "a run ends after all its epochs");
    ChooseStopAfter(settings, StopAfter::Minutes);
    Check(settings.Int(keys::kStopAfterMinutes) > 0 && settings.Int(keys::kStopAfterSteps) == 0 && StopAfterOf(settings) == StopAfter::Minutes,
          "or after minutes");
    ChooseStopAfter(settings, StopAfter::Steps);
    Check(settings.Int(keys::kStopAfterMinutes) == 0 && settings.Int(keys::kStopAfterSteps) > 0, "or steps, one of the two");
    ChooseStopAfter(settings, StopAfter::AllEpochs);
    Check(!settings.Changed(), "and back at all epochs the graph is as it was");
    const Settings both(Parameters{{keys::kStopAfterSteps, "500"}, {keys::kStopAfterMinutes, "30"}});
    Check(StopAfterOf(both) == StopAfter::Steps && AlsoStopsAfter(both) == "or after 30 minutes, whichever comes first",
          "a graph that sets both shows both");
}

void TestBalancingIsOneChoice() {
    Settings settings(Parameters{});
    Check(BalanceMode(settings) == "none", "classes are not balanced");
    ChooseBalanceMode(settings, "undersample");
    Check(settings.On("balance_classes") && BalanceMode(settings) == "undersample", "a mode turns it on");
    ChooseBalanceMode(settings, "none");
    Check(!settings.Changed(), "None turns it off, and the graph is as it was");
    const Settings on(Parameters{{"balance_classes", "true"}});
    Check(BalanceMode(on) == "oversample" && DescriptionText(on) == "epochs=10, batch=32, shuffled, balanced=oversample",
          "on without a mode is what the run does: " + DescriptionText(on));
}

void TestBatchesAnEpoch() {
    const Facts facts = Recordings();
    const auto text = [&](const Parameters& parameters) { return BatchesAnEpochText(Settings(parameters), facts); };
    Check(text({}) == "about 9 batches per epoch", "360 rows, 0.8 of them Train, 32 a batch: " + text({}));
    Check(text({{"batch_size", "50"}, {"drop_last", "true"}}) == "about 5 batches per epoch", "without the short one");
    Check(text({{keys::kRowsToUse, "share"}, {keys::kRowsShare, "0.1"}}) == "about 1 batch per epoch", "of a share of the rows");
    Check(text({{keys::kRowsToUse, "one_batch"}}) == "1 batch per epoch" && text({{keys::kBatchesPerEpoch, "40"}}) == "40 batches per epoch",
          "one batch, and a number chosen");
    Check(text({{keys::kRowsToUse, "one_batch"}, {keys::kBatchesPerEpoch, "40"}}) == "40 batches per epoch", "one batch 40 times is 40 batches");
    // 288 Train rows, 32 a batch: with 5 rows a class there are 6 classes in it.
    Check(text({{keys::kRowsPerClass, "5"}, {"drop_last", "true"}}) == "at least 10 batches per epoch",
          "whole classes: 30 rows a batch or fewer, and none is short: " + text({{keys::kRowsPerClass, "5"}, {"drop_last", "true"}}));
    Facts classes = facts;
    classes.no_classes.clear();
    for (const char* mode : {"oversample", "undersample"}) {
        const std::string balanced = BatchesAnEpochText(Settings(Parameters{{"balance_classes", "true"}, {"balance_mode", mode}}), classes);
        Check(!Has(balanced, "about 9"), std::string(mode) + " changes the rows of an epoch: " + balanced);
    }
    Check(BatchesAnEpochText(Settings(Parameters{{"balance_classes", "true"}, {"balance_mode", "weighted_sampler"}}), classes) == "about 9 batches per epoch",
          "the weighted sampler draws as many rows as there are");
    Check(BatchesAnEpochText(Settings(Parameters{}), {}).empty(), "nothing is said of data that is not loaded");
}

void TestWhatASettingMeansHere() {
    const Settings plain(Parameters{});
    const Facts speech = Recordings(), numbers = Numbers();
    Check(MeaningOf(keys::kSimilarLengths, plain, speech).reason.empty(), "sounds and texts have lengths to bring together");
    const Meaning flat = MeaningOf(keys::kSimilarLengths, plain, numbers);
    Check(flat.locked && Has(flat.reason, "one size"), "rows of numbers have one size: " + flat.reason);
    Check(MeaningOf(keys::kSimilarLengths, plain, {}).reason.empty(), "nothing is dimmed before the data is known");
    Facts fixed = speech;
    fixed.one_length = true;
    Check(MeaningOf(keys::kSimilarLengths, plain, fixed).locked, "recordings cut to one length have one size too");
    // The pins decide, not the columns: only the numbers are read.
    const Settings only_numbers(Parameters{{kPinsParameter, "Data: numbers(seconds); Labels: category(*label)"}});
    Check(MeaningOf(keys::kSimilarLengths, only_numbers, speech).locked, "a text no pin reads fills nothing");

    Facts regression = numbers;
    regression.no_classes = "the model learns a number";
    Check(MeaningOf(keys::kRowsPerClass, plain, regression).locked && Has(MeaningOf("balance_classes", plain, regression).reason, "learns a number"),
          "a number to learn has no classes");
    const Settings balanced(Parameters{{"balance_classes", "true"}, {"balance_mode", "oversample"}});
    const Meaning on = MeaningOf("balance_classes", balanced, regression);
    Check(!on.reason.empty() && !on.locked, "one that is on can still be turned off");
    Check(MeaningOf("balance_target", plain, numbers).locked && !MeaningOf("balance_target", balanced, numbers).locked,
          "the target is read when classes are balanced");

    Facts still = numbers;
    Check(MeaningOf(keys::kViewsPerRow, plain, still).reason.empty(), "whether a step is random is not known before Compile");
    still.random = false;
    Check(MeaningOf(keys::kViewsPerRow, plain, still).locked, "views without a random step would be equal");
    still.random = true;
    Check(MeaningOf(keys::kViewsPerRow, plain, still).reason.empty(), "with one they are not");

    Check(MeaningOf(keys::kRowsShare, plain, numbers).locked &&
              !MeaningOf(keys::kRowsShare, Settings(Parameters{{keys::kRowsToUse, "share"}}), numbers).locked,
          "the share is read with A share");
    Facts folder = numbers;
    folder.table = false;
    Check(MeaningOf(keys::kWeightColumn, plain, folder).locked, "a folder has no column to weigh by");
    Settings ahead;
    ahead.Set("prefetch_factor", 2);
    Check(MeaningOf("prefetch_factor", ahead, folder).reason.empty(), "files are made ahead without a worker thread too");
    Facts texts = numbers;
    texts.number_columns.clear();
    Check(MeaningOf(keys::kWeightColumn, plain, texts).locked, "nor has a table without numbers");

    Check(Conflict(plain).empty() && !Conflict(Settings(Parameters{{keys::kBatchBy, "length"}})).empty(), "a batch by length needs a length");
    const Settings twice(Parameters{{"balance_classes", "true"}, {"balance_mode", "oversample"}, {keys::kWeightColumn, "w"}});
    Check(!Conflict(twice).empty(), "two settings that both draw the rows: " + Conflict(twice));
    Check(!Conflict(Settings(Parameters{{keys::kViewsPerRow, "x"}})).empty(), "a value that is not a number is named");
}

void TestARowAPin() {
    const Facts facts = Recordings();
    std::vector<DataPin> pins = PinsForSet(facts.set);
    // text first, then the label, so the wires of GraphOf fit.
    pins = {pins[1], pins.back(), pins[0]};
    Graph graph = GraphOf(pins);
    const PinsView view = BuildPins(pins, {0, 1, 2}, graph.Loader(), graph.nodes, graph.links, facts, 32);
    Check(view.rows.size() == 3 && view.note.empty(), "a row a pin, and nothing to say above them");
    const PinRow& text = view.rows[0];
    Check(text.type == "Text" && text.reads == "column 'text'" && Has(text.in_a_batch, "32") && text.can_cut, "a text: " + text.reads + ", " + text.in_a_batch);
    Check(text.wired_to == "the model" && text.nodes == "Dense" && text.wires == "'Dense' Input", "wired to " + text.wired_to + ": " + text.wires);
    Check(view.rows[1].reads == "the label column 'speaker'" && view.rows[1].wired_to == "the loss" && view.rows[1].shorter_rows == "one value a row",
          "the label: " + view.rows[1].reads + ", " + view.rows[1].shorter_rows);
    Check(!view.rows[2].wired && view.rows[2].wired_to == "nothing yet" && view.rows[2].nodes == "nothing yet", "a pin nothing reads");
    Check(view.unused.size() == 2 && view.unused_line == "2 more columns in the file, not used", view.unused_line);
    Check(view.unused[0].note.empty() && Has(view.unused[1].note, "Turn it on there"), "one can be used at once, the other is off on the Data Input");
    Check(view.rows[0].type_place != view.rows[2].type_place, "types have places of their own");

    Facts gone = facts;
    gone.set.erase(gone.set.begin() + 1);
    const PinsView missing = BuildPins(pins, {0, 1, 2}, graph.Loader(), graph.nodes, graph.links, gone, 32);
    Check(Has(missing.rows[0].problem, "text") && missing.rows[1].problem.empty(), "a wired pin without its column: " + missing.rows[0].problem);
    gone.loaded = false;
    Check(BuildPins(pins, {0, 1, 2}, graph.Loader(), graph.nodes, graph.links, gone, 32).rows[0].problem.empty(), "not said of data that is not loaded");
    Check(Has(BuildPins(pins, {}, graph.Loader(), graph.nodes, graph.links, gone, 32).note, "Voices"), "the way out names the Data Input");
    Check(Has(BuildPins(pins, {}, graph.Loader(), graph.nodes, graph.links, {}, 32).note, "Link a Data Input"), "or says to link one");

    // A list whose type was the plugin's that is not here.
    std::vector<DataPin> foreign = pins;
    foreign[2].type = "acme.scan";
    const PinRow unknown = BuildPins(foreign, {0, 1, 2}, graph.Loader(), graph.nodes, graph.links, facts, 32).rows[2];
    Check(unknown.type == "acme.scan" && unknown.stored_as.empty(), "a type that is not here keeps its name");
}

// What the loss reads after the label, and the column of the weights: never inputs.
void TestTargetsAndWeights() {
    Facts facts = Numbers();
    facts.set[1].target = 1;
    facts.set.push_back({"w", kNumbersType, SetColumn::Known::Stored, false, false});
    facts.set.push_back({"y_2", kNumbersType, SetColumn::Known::Stored, true, false, 2});
    facts.weight_column = "w";
    const std::vector<DataPin> pins = DataAndLabels(facts.set);
    Graph graph = GraphOf(pins);
    const PinsView view = BuildPins(pins, {0, 1}, graph.Loader(), graph.nodes, graph.links, facts, 32);
    Check(view.rows[0].reads == "column 'a'", "Data has the one input left: " + view.rows[0].reads);
    Check(view.rows[1].reads == "the label column 'y', with 'b', 'y_2'" && Has(view.rows[1].in_a_batch, "3"),
          "the label's pin names all it reads: " + view.rows[1].reads + ", " + view.rows[1].in_a_batch);
    Check(view.unused.size() == 1 && Has(view.unused[0].note, "Weight column"), "the weights are not an input to turn on: " + view.unused[0].note);
    const PinsView without = BuildPins({pins[0]}, {0}, graph.Loader(), graph.nodes, graph.links, facts, 32);
    Check(without.unused.size() == 4 && !without.unused[0].note.empty() && without.unused[1].note.empty(),
          "without that pin the label can have one, its further targets not");
    for (int i = 3; i < 12; ++i) facts.set.push_back({"y_" + std::to_string(i), kNumbersType, SetColumn::Known::Stored, true, false, static_cast<size_t>(i)});
    const std::string many = BuildPins(pins, {0, 1}, graph.Loader(), graph.nodes, graph.links, facts, 32).rows[1].reads;
    Check(many == "the label column 'y', with 11 more, 'b' to 'y_11'", "many are counted: " + many);
}

void TestThePinsOfANode() {
    const Facts facts = Recordings();
    gui::MLNode loader;
    loader.type = gui::NodeType::DataLoader;
    Check(PinsOf(loader, facts).pins == DataAndLabels(facts.set) && !PinsOf(loader, facts).saved, "a node without a list has Data and Labels");
    loader.parameters[kPinsParameter] = PinsText(PinsForSet(facts.set));
    Check(PinsOf(loader, facts).saved && PinsOf(loader, facts).pins == PinsForSet(facts.set), "one with a list has the list");
    loader.parameters[kPinsParameter] = "text: ";
    const NodePins broken = PinsOf(loader, facts);
    Check(broken.saved && !broken.pins.empty() && Has(broken.problem, "cannot be read"), "a list that cannot be read says so: " + broken.problem);
    loader.parameters[kPinsParameter] = "text: text(text) pad=3; file: sound(file)";
    const NodePins newer = PinsOf(loader, facts);
    Check(newer.pins.size() == 2 && newer.pins[0].name == "text" && newer.pins[1].columns == std::vector<std::string>{"file"} && Has(newer.problem, "pad=3"),
          "and shows the pins it can read, at their places: " + newer.problem);
}

void TestEditsAsOneChange() {
    const Facts facts = Recordings();
    const std::vector<DataPin> pins = PinsForSet(facts.set);
    Check(pins.size() == 4, "file, text, seconds and the label");
    PinsDraft draft(pins);
    Check(!draft.Changed() && draft.Change().moves.empty(), "nothing changed yet");
    draft.Take(MovePin(draft.Pins(), 3, 0));
    draft.Take(RemovePin(draft.Pins(), 1));
    draft.Take(AddPin(draft.Pins(), PinFor(facts.set[0])));
    DataPin renamed = draft.Pins()[1];
    renamed.name = "words";
    draft.Edit(1, renamed);
    Check(draft.Before() == std::vector<int>{3, 1, 2, -1}, "each pin knows where it was");
    const PinsChange change = draft.Change();
    Check(change.pins[1].name == "words" && change.moves == std::vector<PinMove>{{0, -1}, {3, 0}}, "a move, a removal, an addition and a new name are one change");
    draft.Take(RemovePin(draft.Pins(), 3));
    draft.Take(AddPin(draft.Pins(), PinFor(facts.set[0])));
    Check(draft.Change().moves == change.moves, "a pin added and removed again leaves no trace");

    std::string problem;
    Check(CheckedPinName(pins, 0, "  sound ", problem) == "sound" && problem.empty(), "a name is trimmed");
    CheckedPinName(pins, 0, pins[1].name, problem);
    Check(Has(problem, "Another pin"), "and is the pin's own: " + problem);
    CheckedPinName(pins, 0, " ", problem);
    Check(!problem.empty(), "and not empty");
}

void TestTypesAndColumns() {
    const Facts facts = Recordings();
    DataPin text = PinFor(facts.set[1]);
    text.cut_after = 200;
    text.shorter_rows = "set";
    const DataPin category = WithType(text, kCategoryType);
    Check(category.columns == text.columns && category.cut_after == 0 && category.shorter_rows.empty(), "another type keeps the column, not the old type's settings");
    Check(WithType(text, kTextType) == text, "the same type changes nothing");
    const auto choices = TypeChoices(text, facts);
    Check(choices.front().id == kTextType && !choices.back().problem.empty(), "the types that read the column first, the others with why not: " + choices.back().problem);

    const std::vector<DataPin> pins{text};
    const auto columns = ColumnChoices(pins, 0, facts);
    Check(columns.size() == 6 && columns[0].from == DataPin::From::Label, "the label column, then each column");
    const DataPin from_file = WithColumn(text, columns[1], facts);
    Check(from_file.type == kTextType && from_file.columns == std::vector<std::string>{"file"} && from_file.cut_after == 200,
          "a column the pin's type can read keeps the type");
    const DataPin from_speaker = WithColumn(text, columns[4], facts);
    Check(from_speaker.type == kNumbersType && from_speaker.columns == std::vector<std::string>{"seconds"}, "one it cannot brings its own");
    DataPin waiting = text;
    waiting.columns.clear();
    Check(WithColumn(waiting, columns[3], facts).type == kCategoryType, "a pin that waited for a column takes the type found for it");
    Check(WithColumn(text, columns[0], facts).from == DataPin::From::Label && WithColumn(text, columns[0], facts).type == kCategoryType,
          "the label column brings the label's type");

    // The number columns of one pin: a choice puts one in or out.
    const Facts numbers = Numbers();
    DataPin data = DataAndLabels(numbers.set).front();
    Check(data.from == DataPin::From::Together, "every number column is read together");
    auto of_data = ColumnChoices({data}, 0, numbers);
    data = WithColumn(data, of_data[2], numbers);
    Check(data.columns == std::vector<std::string>{"a"}, "then only one");
    data = WithColumn(data, of_data[3], numbers);
    Check(data.columns == std::vector<std::string>{"a", "b"}, "then two");
    data = WithColumn(data, of_data[2], numbers);
    data = WithColumn(data, of_data[3], numbers);
    Check(data.columns == std::vector<std::string>{"b"}, "and never none");
}

void TestWhatMatchingWouldDo() {
    Facts facts = Recordings();
    const std::vector<DataPin> pins = PinsForSet(facts.set);
    Check(MatchLines(pins, MatchPins(pins, facts.set, {true, true, true, true})).empty(), "pins that fit the data have nothing to change");
    facts.set.erase(facts.set.begin());
    facts.set.back().in_use = true;
    const auto lines = MatchLines(pins, MatchPins(pins, facts.set, {false, true, true, true}));
    std::string all;
    for (const std::string& line : lines) all += line + " | ";
    Check(lines.size() == 2 && Has(all, "'file'") && Has(all, "'note'"), "a pin that goes and one that comes, each once: " + all);
}

}  // namespace

void TestSimilarLengths() {
    std::cout << "What similar lengths come to\n";
    Check(SimilarLengthsText(0.471, 0.07) == "for this data: 47.1 % filler becomes 7.0 % (see the batch)", SimilarLengthsText(0.471, 0.07));
    Check(SimilarLengthsText(0.471, -1).find("without it 47.1 %") == 0 && SimilarLengthsText(-1, 0.07).find("with it 7.0 %") == 0,
          "one of the two is said as what it is");
    Check(SimilarLengthsText(-1, -1).find('%') == std::string::npos, "and no number is made up before the batch was read");
}

int main() {
    try {
        TestOnlyWhatWasChanged();
        TestOneChoiceHowARunEnds();
        TestBalancingIsOneChoice();
        TestBatchesAnEpoch();
        TestWhatASettingMeansHere();
        TestARowAPin();
        TestTargetsAndWeights();
    TestThePinsOfANode();
        TestEditsAsOneChange();
        TestTypesAndColumns();
        TestSimilarLengths();
        TestWhatMatchingWouldDo();
    } catch (const std::exception& e) {
        Check(false, std::string("no exception: ") + e.what());
    }
    std::printf("%s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
