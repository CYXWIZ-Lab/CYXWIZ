// Data Studio > Prepare > Recipe for any type of data: the steps are the
// graph's nodes.
// Checked here: a graph of recordings gives its steps in the order a run does
// them, whatever the canvas order, with what each one does; the rows a filter
// adds, before the steps, with how many it leaves out; every move the page
// makes, done to the graph and undone, and the refused ones with their reason;
// what "+ Add" offers and why it cannot add; what "Fix in Prepare" proposes,
// and that it adds nothing; Leave out and Use it again as edits of the graph;
// the same rows after the graph is saved and opened; the page of pictures with
// a filter before its steps.

#include "audio_graph_test_util.h"
#include "paired_speech_graph_test_util.h"

#include "../src/core/image_recipe_presentation.h"
#include "../src/core/leave_out.h"
#include "../src/core/media_row_filter_index.h"
#include "../src/core/node_metadata_registry.h"
#include "../src/core/project_cache_dir.h"
#include "../src/core/recipe_presentation.h"
#include "../src/core/sound_index.h"
#include "../src/core/sound_recipe_presentation.h"
#include "../src/gui/loaders/data_loader.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

using namespace cyxwiz::test::audio_graph;
namespace recipe = cyxwiz::recipe;
namespace sr = cyxwiz::sound_recipe;
namespace paired = cyxwiz::test::paired_graph;
using recipe::Group;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    std::printf("  %s %s\n", condition ? "ok  " : "FAIL", message.c_str());
    std::fflush(stdout);
    if (!condition) ++failures;
}

const char* const kDataset = "recipe_voices";
constexpr int kInput = 1;  // the Data Input's node

int Named(const Graph& g, const std::string& name) {
    const auto found = std::find_if(g.nodes.begin(), g.nodes.end(), [&](const auto& n) { return n.name == name; });
    return found == g.nodes.end() ? -1 : found->id;
}

// What the canvas does for the page (NodeEditor::RequestStepAfter, RequestRemoveStep, RequestMoveStep):
// a new step takes the links of the one before it.
int AddAfter(Graph& g, int after, T type, const std::string& name, const Params& params = {}) {
    const int added = g.Add(type, name.empty() ? "new step" : name, params);
    for (auto& link : g.links)
        if (link.from_node == after && link.from_pin == g.Node(after).outputs.at(0).id) {
            link.from_node = added;
            link.from_pin = g.Node(added).outputs.at(0).id;
        }
    g.Link(after, added);
    return added;
}
void TakeOut(Graph& g, int id) {
    const int out = g.Node(id).outputs.at(0).id, in = g.Node(id).inputs.at(0).id;
    const auto fed = std::find_if(g.links.begin(), g.links.end(), [&](const auto& l) { return l.to_pin == in; });
    const int from = fed->from_node, from_pin = fed->from_pin;
    for (auto& link : g.links)
        if (link.from_pin == out) link.from_node = from, link.from_pin = from_pin;
    std::erase_if(g.links, [&](const auto& l) { return l.to_pin == in; });
}
void Remove(Graph& g, int id) {
    TakeOut(g, id);
    std::erase_if(g.nodes, [id](const auto& n) { return n.id == id; });
}
void Move(Graph& g, int id, int after) {
    TakeOut(g, id);
    const int out = g.Node(after).outputs.at(0).id;
    for (auto& link : g.links)
        if (link.from_pin == out) link.from_node = id, link.from_pin = g.Node(id).outputs.at(0).id;
    g.Link(after, id);
}

recipe::Recipe PageOf(const Graph& g) {
    const auto config = Compile(g);
    sr::Input in;
    in.config = &config;
    in.nodes = &g.nodes;
    in.links = &g.links;
    in.dataset = kDataset;
    return {kInput, recipe::FiltersOf(kInput, g.nodes, g.links, &config), sr::StepsOf(in)};
}

std::string Names(const recipe::Recipe& page) {
    std::string text;
    for (const recipe::Row& row : page.Rows()) text += (text.empty() ? "" : " > ") + row.name;
    return text;
}
const recipe::Row* RowOf(const recipe::Recipe& page, const std::string& name) {
    for (const recipe::Row& row : page.Rows())
        if (row.name == name) return &row;
    return nullptr;
}
long long At(const recipe::Recipe& page, const std::string& name) {
    const auto* row = RowOf(page, name);
    return row ? row - page.Rows().data() : -1;
}
const recipe::Addition* Offered(const std::vector<recipe::Addition>& all, T type) {
    for (const auto& addition : all)
        if (addition.type == type) return &addition;
    return nullptr;
}

// The page's drag: `name` to just after `after` ("": first).
std::string Drag(Graph& g, const std::string& name, const std::string& after) {
    const auto page = PageOf(g);
    const auto from = static_cast<size_t>(At(page, name));
    const long long target = after.empty() ? -1 : At(page, after);
    if (const std::string refusal = page.MoveRefusal(from, target); !refusal.empty()) return refusal;
    if (page.MoveChangesNothing(from, target)) return "nothing";
    Move(g, page.Rows()[from].node_id, page.NodeBefore(from, target));
    return {};
}

Graph Voices() {
    Graph g = AudioGraph(kDataset, {{T::GlobalAvgPool, {}}, {T::Dense, kScores}}, {}, T::MelSpectrogram, "per_bin");
    AddAfter(g, Named(g, "Loader"), T::AudioAugmentation, "Audio Augmentation",
             {{"freq_mask_probability", "0"}, {"time_mask_probability", "0"}});
    AddAfter(g, Named(g, "Loader"), T::EvenLevel, "Even Out the Level");
    AddAfter(g, Named(g, "Loader"), T::VoiceActivity, "Voice Activity");
    return g;
}

void TestRows() {
    std::cout << "a graph of recordings\n";
    const Graph g = Voices();
    const auto page = PageOf(g);
    Check(page.Type().Reason().empty() && Names(page) == "Voice Activity > Even Out the Level > Audio Augmentation > Features > Scaling",
          "its nodes, in the order a run does them: " + Names(page) + page.Type().Reason());
    const Group groups[] = {Group::Once, Group::Once, Group::PerBatch, Group::Last, Group::Last};
    bool placed = page.Rows().size() == 5;
    for (size_t i = 0; placed && i < 5; ++i) placed = page.Rows()[i].group == groups[i];
    Check(placed, "once, with each training batch, and last");
    Check(RowOf(page, "Even Out the Level")->what == "Every recording to -23 dB, no sample above -1 dB",
          "in words: " + RowOf(page, "Even Out the Level")->what);
    Check(RowOf(page, "Scaling")->what == "Each band, from the training recordings only", RowOf(page, "Scaling")->what);
    Check(page.Type().GroupWords(Group::Once).title == "Once, before training" &&
              page.Type().GroupWords(Group::PerBatch).title == "Each batch, training recordings only" &&
              page.Type().GroupWords(Group::Last).title == "Last" && page.Type().GroupWords(Group::First).title.empty(),
          "three headings");
    Check(page.Type().Subtitle() == std::string(kDataset) + " to the model input. Each step is a node of your graph.", page.Type().Subtitle());

    // Without waveform steps drawn per batch the features are made once.
    Graph once = Voices();
    Remove(once, Named(once, "Audio Augmentation"));
    Check(RowOf(PageOf(once), "Features")->group == Group::Once, "without an augmentation of the sound, the features are made once");
    Graph bare = AudioGraph(kDataset, {{T::GlobalAvgPool, {}}, {T::Dense, kScores}}, {}, T::MelSpectrogram, "");
    Check(Names(PageOf(bare)) == "Features", "a graph with a feature node alone: " + Names(PageOf(bare)));

    // Not compiled yet.
    sr::Input in;
    in.nodes = &g.nodes;
    in.links = &g.links;
    Check(sr::IsSoundGraph(g.nodes, nullptr) && !sr::StepsOf(in)->Reason().empty(), "before the first compile it says so");
}

void TestMoves() {
    std::cout << "moving\n";
    Graph g = Voices();
    const std::string before = Names(PageOf(g));
    Check(Drag(g, "Even Out the Level", "").empty() &&
              Names(PageOf(g)) == "Even Out the Level > Voice Activity > Audio Augmentation > Features > Scaling",
          "the level before the silence: " + Names(PageOf(g)));
    const auto config = Compile(g);
    Check(config.is_valid && !config.audio_preprocessing.level->after_voice_activity, "and the run does it in that order: " + ErrorsOf(config));
    Check(Drag(g, "Even Out the Level", "Voice Activity").empty() && Names(PageOf(g)) == before, "and back");
    Check(Drag(g, "Voice Activity", "Voice Activity") == "nothing" && Drag(g, "Even Out the Level", "Voice Activity") == "nothing",
          "a step dropped where it is changes nothing");
    const std::string late = Drag(g, "Voice Activity", "Features");
    Check(Has(late, "stays before 'Audio Augmentation'") && Names(PageOf(g)) == before, "refused with its reason: " + late);
    for (const char* fixed : {"Audio Augmentation", "Features", "Scaling"}) {
        const std::string why = Drag(g, fixed, "");
        Check(Has(why, std::string("'") + fixed + "'") && why.size() > 40, why);
    }
}

void TestAdditions() {
    std::cout << "adding and removing\n";
    Graph g = AudioGraph(kDataset, {{T::GlobalAvgPool, {}}, {T::Dense, kScores}}, {}, T::MelSpectrogram, "");
    const auto empty = PageOf(g);
    auto offers = empty.Additions(Group::Once);
    const auto* silence = Offered(offers, T::VoiceActivity);
    const auto* level = Offered(offers, T::EvenLevel);
    const auto* filter = Offered(offers, T::FilterRows);
    Check(silence && silence->refusal.empty() && level && level->refusal.empty() && filter && filter->after == kInput,
          "a Voice Activity, an Even Out the Level and filters");
    const auto* mel = Offered(offers, T::MelSpectrogram);
    Check(mel && Has(mel->refusal, "The graph has one"), "one feature node a graph: " + (mel ? mel->refusal : std::string()));
    AddAfter(g, silence->after, silence->type, "Trim", silence->parameters);
    const auto two = PageOf(g);
    offers = two.Additions(Group::Once);
    AddAfter(g, Offered(offers, T::EvenLevel)->after, T::EvenLevel, "Level");
    Check(Names(PageOf(g)) == "Trim > Level > Features", "the level goes after the silence: " + Names(PageOf(g)));
    offers = PageOf(g).Additions(Group::Once);
    Check(Has(Offered(offers, T::EvenLevel)->refusal, "'Level'") && Has(Offered(offers, T::VoiceActivity)->refusal, "'Trim'"),
          "each once: " + Offered(offers, T::EvenLevel)->refusal);
    const auto augment = PageOf(g).Additions(Group::PerBatch);
    AddAfter(g, augment.at(0).after, augment.at(0).type, "Augment", augment.at(0).parameters);
    const auto last = PageOf(g).Additions(Group::Last);
    AddAfter(g, last.at(0).after, last.at(0).type, "Normalize", last.at(0).parameters);
    const auto full = Compile(g);
    Check(full.is_valid && full.audio_preprocessing.has_augmentation && full.preprocessing.norm_statistics == "per_bin",
          "every step the page adds compiles: " + Names(PageOf(g)) + " " + ErrorsOf(full));
    for (const char* name : {"Normalize", "Augment", "Level", "Trim"}) Remove(g, Named(g, name));
    Check(Names(PageOf(g)) == Names(empty) && Compile(g).is_valid, "taken out again the graph is as it was");

    // Every filter the page offers is a condition the index can answer.
    offers = PageOf(g).Additions(Group::Once);
    size_t filters = 0;
    for (const auto& offer : offers) {
        if (offer.type != T::FilterRows) continue;
        const auto answer = cyxwiz::FilterMediaRows(kDataset, {offer.parameters.at("condition")});
        filters += answer.no_index.empty() && answer.steps.at(0).error.empty() ? 1 : 0;
        if (answer.steps.empty() || !answer.steps[0].error.empty()) Check(false, offer.label + ": " + answer.no_index);
    }
    Check(filters >= 5, "every filter it offers runs on the index");
}

void Apply(Graph& g, const cyxwiz::LeaveOutEdit& edit) {
    using What = cyxwiz::LeaveOutEdit::What;
    if (edit.what == What::Add) AddAfter(g, edit.node_id, T::FilterRows, cyxwiz::kLeaveOutName, edit.parameters);
    if (edit.what == What::Set)
        for (const auto& [name, value] : edit.parameters) g.Node(edit.node_id).parameters[name] = value;
    if (edit.what == What::Remove) Remove(g, edit.node_id);
}

void TestFilters() {
    std::cout << "filters\n";
    Graph g = Voices();
    const int level = AddAfter(g, kInput, T::FilterRows, "Loud enough", {{"condition", "\"level_db\" >= -35"}});
    AddAfter(g, level, T::FilterRows, "Leave out", {{"condition", cyxwiz::LeaveOutCondition({"a/c0.wav"})}});
    const auto page = PageOf(g);
    Check(page.Filters() == 2 && page.FilterGroup() == Group::Once && page.Rows()[0].name == "Loud enough" && page.Rows()[1].name == "Leave out",
          "before every other step: " + Names(page));
    Check(Has(page.Rows()[0].what, "level_db") && Has(page.Rows()[0].what, "3 of 24 recordings left out"), page.Rows()[0].what);
    Check(Has(page.Rows()[1].what, "a/c0.wav") && Has(page.Rows()[1].what, "1 of 21 recordings left out"), page.Rows()[1].what);
    Check(Drag(g, "Leave out", "").empty() && Named(g, "Leave out") == PageOf(g).Rows()[0].node_id, "they change places");
    Check(Has(Drag(g, "Loud enough", "Voice Activity"), "used at all"), Drag(g, "Loud enough", "Voice Activity"));

    // A filter on another way out of the Data Input is not one of the run's.
    Graph branched = g;
    const int aside = branched.Add(T::FilterRows, "Aside", {{"condition", cyxwiz::LeaveOutCondition({"a/c3.wav"})}});
    branched.Link(kInput, aside);
    const size_t run = Compile(branched).excluded_files.size();
    Check(PageOf(branched).Filters() == 2 && !RowOf(PageOf(branched), "Aside") && run == Compile(g).excluded_files.size(),
          "a filter that no training reads is not on the page: " + Names(PageOf(branched)));
    const auto more = cyxwiz::PlanLeaveOut({"b/c1.wav"}, true, kInput, branched.nodes, branched.links);
    Apply(branched, more);
    Check(Compile(branched).excluded_files.size() == run + 1, "and Leave out goes to the one the run reads");
    Check(Has(Drag(g, "Voice Activity", ""), "comes after the steps that leave recordings out"), Drag(g, "Voice Activity", ""));
    Check(Drag(g, "Voice Activity", "Loud enough") == "nothing" && Drag(g, "Even Out the Level", "Loud enough").empty(),
          "the other steps move among themselves behind them");
}

void TestLeaveOut() {
    std::cout << "Leave it out, from Explore > Samples\n";
    using What = cyxwiz::LeaveOutEdit::What;
    Graph g = Voices();
    const std::string before = Names(PageOf(g));
    const auto plan = [&](const std::vector<std::string>& names, bool out) {
        return cyxwiz::PlanLeaveOut(names, out, kInput, g.nodes, g.links);
    };
    auto edit = plan({"a/c0.wav", "b/c1.wav"}, true);
    Check(edit.what == What::Add && edit.node_id == kInput, "the first ones add the step");
    Apply(g, edit);
    Check(Compile(g).excluded_files.size() == 2, "both are out: " + ErrorsOf(Compile(g)));
    edit = plan({"b/c1.wav", "c/c2.wav"}, true);
    Check(edit.what == What::Set, "more go into the same step");
    Apply(g, edit);
    Check(Compile(g).excluded_files.size() == 3 && PageOf(g).Filters() == 1, "each once");
    Check(plan({"c/c2.wav"}, true).what == What::Nothing, "one that is out already changes nothing");
    Apply(g, plan({"a/c0.wav"}, false));
    Check(Compile(g).excluded_files.size() == 2, "one is used again");
    const auto refused = plan({"a/c3.wav"}, false);
    Check(refused.what == What::Nothing && Has(refused.refusal, "Prepare"), refused.refusal);
    Apply(g, plan({"b/c1.wav", "c/c2.wav"}, false));
    Check(Names(PageOf(g)) == before && Compile(g).excluded_files.empty(), "with the last one the step goes too");
}

void TestProposals() {
    std::cout << "Fix in Prepare\n";
    Graph g = AudioGraph(kDataset, {{T::GlobalAvgPool, {}}, {T::Dense, kScores}});
    const size_t nodes = g.nodes.size();
    const auto propose = [&](const char* check, size_t count) { return sr::ProposalFor(check, count, PageOf(g), g.nodes); };
    auto fix = propose("quiet", 3);
    Check(Has(fix.why, "3 recordings are quiet") && fix.present < 0 && fix.additions.size() == 2 && fix.additions[0].type == T::EvenLevel &&
              fix.additions[1].type == T::FilterRows,
          "quiet ones: Even Out the Level first, or leave them out");
    Check(g.nodes.size() == nodes, "a proposal adds nothing");
    fix = propose("long_silence", 1);
    Check(Has(fix.why, "1 recording has") && fix.additions.size() == 2 && fix.additions[0].type == T::VoiceActivity, fix.why);
    Check(propose("copy", 2).additions.size() == 1 && propose("clipped", 2).additions.size() == 1 && propose("unreadable", 2).additions.empty(),
          "copies and clipped ones can be left out; nothing helps one that cannot be read");
    AddAfter(g, Named(g, "Loader"), T::EvenLevel, "Level");
    fix = propose("quiet", 3);
    Check(fix.present == Named(g, "Level") && Has(fix.present_text, "'Level'"), "a graph that has the step is shown it: " + fix.present_text);
}

// The graph file keeps nodes with their settings, links and nothing of the page.
void TestSavedGraph() {
    std::cout << "saved and opened\n";
    Graph g = Voices();
    Apply(g, cyxwiz::PlanLeaveOut({"a/c0.wav", "it's.wav"}, true, kInput, g.nodes, g.links));
    Drag(g, "Even Out the Level", "Leave out");
    Graph opened;
    for (const auto& node : g.nodes) {
        // As a file has it: the type, the name and the settings.
        const int id = opened.Add(node.type, node.name);
        opened.Node(id).parameters = node.parameters;
    }
    const auto place = [](const Graph& of, int id) {
        return std::find_if(of.nodes.begin(), of.nodes.end(), [id](const auto& n) { return n.id == id; }) - of.nodes.begin();
    };
    for (const auto& link : g.links) {
        const auto& from = g.Node(link.from_node);
        const auto& to = g.Node(link.to_node);
        const auto pin = [](const auto& pins, int id) {
            return static_cast<size_t>(std::find_if(pins.begin(), pins.end(), [id](const auto& p) { return p.id == id; }) - pins.begin());
        };
        opened.Link(opened.nodes[place(g, from.id)].id, opened.nodes[place(g, to.id)].id, pin(from.outputs, link.from_pin), pin(to.inputs, link.to_pin));
    }
    const auto a = PageOf(g), b = PageOf(opened);
    bool same = a.Rows().size() == b.Rows().size();
    for (size_t i = 0; same && i < a.Rows().size(); ++i)
        same = a.Rows()[i].name == b.Rows()[i].name && a.Rows()[i].what == b.Rows()[i].what && a.Rows()[i].group == b.Rows()[i].group;
    Check(same && Compile(opened).excluded_files == Compile(g).excluded_files, "the same page and the same rows left out: " + Names(b));
}

void TestPictures() {
    std::cout << "pictures\n";
    cyxwiz::TrainingConfiguration config;
    config.image_preprocessing.resize_mode = cyxwiz::ResizeMode::Exact;
    config.image_preprocessing.target_width = config.image_preprocessing.target_height = 32;
    cyxwiz::image::ImageOp crop;
    crop.kind = cyxwiz::image::ImageOpKind::CenterCrop;
    crop.height = crop.width = 24;
    config.image_augmentation.ops = {crop};
    config.image_op_node_ids = {3};
    cyxwiz::image_recipe::Input in;
    in.config = &config;
    in.resize_node_id = 2;
    in.dataset = "pets";
    in.name_of = [](int id) { return id == 2 ? std::string("Resize") : std::string("Center Crop"); };
    const recipe::Filter filter{9, "Large enough", "width >= 10", 20, 6};
    const recipe::Recipe page(1, {filter}, cyxwiz::image_recipe::StepsOf(cyxwiz::image_recipe::Build(in), 2));
    Check(Names(page) == "Large enough > Resize > Center Crop" && page.FilterGroup() == Group::First, Names(page));
    Check(Has(page.Rows()[0].what, "6 of 20 images left out"), page.Rows()[0].what);
    Check(page.NodeBefore(0, -1) == 1 && !page.MoveRefusal(0, 1).empty() && !page.MoveRefusal(1, 2).empty(),
          "the filter stays before the Resize, and that before the steps");
    const auto offers = page.Additions(Group::First);
    Check(!offers.empty() && offers[0].type == T::FilterRows && offers[0].after == 9, "another filter goes after the first");

    // Resize, an OpenCV step, a random one: dropped on itself, on either half,
    // each says nothing and changes nothing.
    cyxwiz::image_recipe::View view;
    view.known = true;
    const auto step = [&view](int id, const char* name, cyxwiz::image_recipe::Group group, bool opencv, bool random) {
        cyxwiz::image_recipe::Row row;
        row.node_id = id;
        row.name = name;
        row.group = group;
        row.opencv = opencv;
        row.random = random;
        view.rows.push_back(row);
    };
    step(2, "Resize", cyxwiz::image_recipe::Group::Resize, false, false);
    step(3, "Contrast", cyxwiz::image_recipe::Group::Once, true, false);
    step(4, "Flip", cyxwiz::image_recipe::Group::PerBatch, false, true);
    const recipe::Recipe three(1, {filter}, cyxwiz::image_recipe::StepsOf(view, 2));
    std::string said;
    bool still = three.Rows().size() == 4;
    for (size_t row = 0; row < three.Rows().size(); ++row)
        for (const long long after : {static_cast<long long>(row) - 1, static_cast<long long>(row)}) {
            said += three.MoveRefusal(row, after);
            still = still && three.MoveChangesNothing(row, after);
        }
    Check(still && said.empty(), "a step dropped on itself stays, without a reason: " + said);
    Check(Has(three.MoveRefusal(3, 1), "Contrast"), "a real move is still refused: " + three.MoveRefusal(3, 1));
}

// Recordings with their text leave the Data Loader by a pin of their own, after
// the text's: a step goes on that one, added or moved.
void TestRecordingsWithText() {
    std::cout << "recordings with their text\n";
    paired::InstallPairedSpeechSet("recipe", 8, true);
    const auto page_of = [](const paired::Graph& g, const cyxwiz::TrainingConfiguration& config) {
        sr::Input in;
        in.config = &config;
        in.nodes = &g.nodes;
        in.links = &g.links;
        if (!config.loader_pins.sounds.empty()) in.pin = config.loader_pins.sounds.begin()->first;
        return sr::StepsOf(in);
    };
    const auto put = [](paired::Graph& g, int step, int after, int output) {
        if (output < 0) output = g.Node(after).outputs.at(0).id;
        for (auto& link : g.links)
            if (link.from_pin == output) link.from_node = step, link.from_pin = g.Node(step).outputs.at(0).id;
        g.LinkPins(after, output, step, g.Node(step).inputs.at(0).id);
    };
    paired::Graph g = paired::AcceptanceGraph().g;
    const auto before = paired::Compile(g);
    Check(!before.HasErrors(), "it compiles " + paired::ErrorsOf(before));
    for (const T type : {T::EvenLevel, T::VoiceActivity}) {
        const auto steps = page_of(g, paired::Compile(g));
        const auto offers = steps->Additions(Group::Once);
        const auto* offer = Offered(offers, type);
        if (!offer || !offer->refusal.empty()) return Check(false, "a step can be added");
        paired::Graph on_text = g;
        put(on_text, on_text.Add(type, "Step"), on_text.loader, -1);
        const std::string said = paired::ErrorsOf(paired::Compile(on_text));
        Check(Has(said, "'Step' works on sounds, and the pin 'text'") && Has(said, "set the pin's type to Sound"), "on the text it is refused: " + said);
        put(g, g.Add(type, type == T::EvenLevel ? "Level" : "Silence"), offer->after, steps->OutputOf(offer->after));
        const auto config = paired::Compile(g);
        Check(!config.HasErrors() && (type == T::EvenLevel ? config.audio_preprocessing.level.has_value() : config.audio_preprocessing.voice_activity.has_value()),
              "added on the recordings: " + paired::ErrorsOf(config));
    }
    // The level to before the silence, as the page moves it.
    const auto config = paired::Compile(g);
    const auto steps = page_of(g, config);
    const auto& rows = steps->Rows();
    const bool two = rows.size() >= 2 && rows[0].name == "Silence" && rows[1].name == "Level";
    Check(two && steps->MoveRefusal(1, -1).empty(), "the silence first, then the level");
    Check(steps->Filters().empty(), "no filter on the index: rows of a table are left out by its own columns");
    auto two_pins = config;
    two_pins.loader_pins.sounds["other"];
    sr::Input of_other;
    of_other.config = &two_pins;
    of_other.nodes = &g.nodes;
    of_other.links = &g.links;
    of_other.pin = "other";
    Check(sr::StepsOf(of_other)->Rows().empty(), "another pin of sounds has none of these steps");
    if (!two) return;
    const int level = rows[1].node_id, after = steps->NodeBefore(-1), output = steps->OutputOf(after);
    const int in = g.Node(level).inputs.at(0).id, out = g.Node(level).outputs.at(0).id;
    const auto fed = *std::find_if(g.links.begin(), g.links.end(), [&](const auto& l) { return l.to_pin == in; });
    std::erase_if(g.links, [&](const auto& l) { return l.to_pin == in; });
    for (auto& link : g.links)
        if (link.from_pin == out) link.from_node = fed.from_node, link.from_pin = fed.from_pin;
    put(g, level, after, output);
    const auto moved = paired::Compile(g);
    Check(!moved.HasErrors() && moved.audio_preprocessing.level && !moved.audio_preprocessing.level->after_voice_activity,
          "they change places on the recordings: " + paired::ErrorsOf(moved));
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_recipe_presentation")) return 1;
    const fs::path root = fs::temp_directory_path() /
                          ("cyxwiz_recipe_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    (void)cyxwiz::loaders::All();  // the loaders install the compiler's dataset hooks
    if (!cyxwiz::NodeMetadataRegistry::Instance().IsInitialized()) cyxwiz::NodeMetadataRegistry::Instance().Initialize();
    try {
        cyxwiz::SetProjectCacheRoot(root / "project");
        // The clips of the audio graphs' tests, three of them made very quiet.
        Entry entry = WriteClips(root / "clips");
        for (const size_t i : {size_t{4}, size_t{8}, size_t{12}})
            cyxwiz::test::WriteAudio(root / "clips" / std::string(1, static_cast<char>('a' + i % kClasses)) / ("c" + std::to_string(i) + ".wav"),
                                     cyxwiz::test::kWav, kRate, cyxwiz::test::Tone(1500 + 30 * i, 700.0, kRate, 0.004));
        cyxwiz::LoadAudioManifest(entry);
        auto& registry = cyxwiz::DataRegistry::Instance();
        registry.RegisterAudioDataset(kDataset, entry);
        registry.RegisterArrowTable(cyxwiz::SoundIndexTable(*cyxwiz::BuildSoundIndex(entry)), cyxwiz::DataRegistry::ImageIndexName(kDataset));
        TestRows();
        TestMoves();
        TestAdditions();
        TestFilters();
        TestLeaveOut();
        TestProposals();
        TestSavedGraph();
        TestPictures();
        TestRecordingsWithText();  // the last: its set answers for every name
        registry.UnregisterAudioDataset(kDataset);
        registry.UnregisterTabularDataset(cyxwiz::DataRegistry::ImageIndexName(kDataset));
    } catch (const std::exception& e) {
        Check(false, std::string("threw: ") + e.what());
    }
    cyxwiz::SetProjectCacheRoot("");
    std::error_code ignored;
    fs::remove_all(root, ignored);
    std::printf(failures == 0 ? "[PASS] the recipe\n" : "[FAIL] %d check(s)\n", failures);
    return failures == 0 ? 0 : 1;
}
