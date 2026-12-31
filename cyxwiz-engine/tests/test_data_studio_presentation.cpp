// Data Studio's shell model (TOFIX148 step 3): jobs, rail, node strip and the
// last run, on the Berean tier1 graph as it runs in the Engine (Data Input ->
// recipe tier1_paragraphs [SQL step + 4 Check nodes] -> Export Parquet).

#include "../src/core/data_studio_presentation.h"
#include "../src/core/preparation_recipe.h"
#include "../src/core/prepare_drafts.h"
#include "../src/core/subgraph_order.h"

#include <cstdlib>
#include <iostream>
#include <string>

using namespace cyxwiz::studio;
using gui::NodeType;

namespace {
void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}

GraphNode Node(int id, NodeType type, std::string name) {
    GraphNode n;
    n.id = id;
    n.type = type;
    n.name = std::move(name);
    return n;
}

GraphNode Ran(GraphNode n, int64_t rows, int64_t cols, double seconds, std::string at, std::string dataset,
              std::string outcome = "") {
    n.ran = true;
    n.rows = rows;
    n.columns = cols;
    n.seconds = seconds;
    n.finished_at = std::move(at);
    n.output_dataset = std::move(dataset);
    n.outcome = std::move(outcome);
    return n;
}

const JobView& JobOfView(const View& v, Job job) { return v.jobs[static_cast<size_t>(job)]; }

void CheckPrepareDrafts() {
    GraphNode wrapper = Node(2, NodeType::Subgraph, "A");
    wrapper.recipe = true;
    wrapper.recipe_steps = {12};
    GraphSnapshot graph({wrapper, Node(12, NodeType::SQLQuery, "Alpha"), Node(4, NodeType::SQLQuery, "Loose")});
    gui::MLNode alpha{};
    alpha.id = 12;
    alpha.type = NodeType::SQLQuery;
    alpha.parameters["query"] = "SELECT * FROM input WHERE f0 >= 32";
    const auto original = StepSource::Read(alpha);
    PrepareDrafts drafts;
    drafts.Put(12, {original, {"SELECT * FROM input WHERE f0 >= 3", ""}, 1});
    drafts.Put(4, {{"SELECT 1", ""}, {"SELECT 2", ""}, 1});
    drafts.Refresh(graph, false);
    Check(drafts.HasAny(wrapper.recipe_steps) && drafts.HasAny({4}) && !drafts.HasAny({13}),
          "recipe and loose drafts are separate across refreshes");
    Check(!drafts.Take(13), "a new selection cannot inherit a draft from another step");
    auto draft = drafts.Take(12);
    Check(draft && draft->original.Matches(&alpha) && draft->edited.query.ends_with(">= 3") && draft->mode == 1 &&
              !drafts.Has(12) && drafts.Has(4), "switch back restores only Alpha and consumes its parked draft");
    alpha.parameters["guided_ops"] = "external";
    Check(!draft->original.Matches(&alpha), "same SQL with changed operations conflicts");
    alpha.parameters.erase("guided_ops");
    alpha.parameters["query"] = "SELECT 3";
    Check(!draft->original.Matches(&alpha) && !draft->original.Matches(nullptr), "edited and deleted steps conflict");
    drafts.Put(12, std::move(*draft));
    drafts.Refresh(GraphSnapshot({Node(4, NodeType::FilterRows, "Reused")}), false);
    Check(!drafts.Has(4) && !drafts.Has(12), "type changes and deleted steps drop drafts");
    drafts.Put(4, {{"SELECT 1", ""}, {"SELECT 2", ""}, 1});
    drafts.Refresh(graph, true);
    Check(!drafts.Has(4), "a graph replacement never inherits drafts for reused IDs");
}

void CheckRecipeSnapshot() {
    auto step = [](int id, NodeType type) {
        gui::MLNode node{};
        node.id = id;
        node.type = type;
        node.inputs.resize(1);
        node.inputs.front().id = id * 10;
        node.outputs.resize(1);
        node.outputs.front().id = id * 10 + 1;
        return node;
    };
    auto wrapper = step(6, NodeType::Subgraph);
    wrapper.parameters["recipe_role"] = "preparation_recipe";
    wrapper.parameters["recipe_contract_version"] = "2";
    gui::SubgraphData data{};
    data.subgraph_node_id = wrapper.id;
    data.internal_nodes = {step(3, NodeType::RowCountCheck), step(2, NodeType::SQLQuery)};
    data.internal_links = {{1, 2, 21, 3, 30}};
    data.input_pin_mappings = {20};
    data.output_pin_mappings = {31};
    std::vector<gui::MLNode> live;
    std::vector<gui::NodeLink> links;
    const auto output = [&] {
        return cyxwiz::PreparationRecipeOutput(wrapper, data, cyxwiz::SubgraphIndex(live, links).Order(data));
    };
    const auto order = cyxwiz::SubgraphIndex(live, links).Order(data);
    Check(order.steps.size() == 2 && order.steps[0] == &data.internal_nodes[1] &&
              order.steps[1] == &data.internal_nodes[0] && output() == 3, "collapsed steps follow links and bound output");

    Input graph;
    auto recipe = Node(6, NodeType::Subgraph, "Recipe");
    recipe.recipe = true;
    recipe.recipe_steps = {2, 3};
    recipe.recipe_output = output();
    graph.nodes = {recipe, Node(2, NodeType::SQLQuery, "SQL"),
                   Ran(Node(3, NodeType::RowCountCheck, "Check"), 7, 2, 0.1, "now", "checked"),
                   Node(7, NodeType::DataSplit, "Split"), Node(8, NodeType::DataLoader, "Loader")};
    graph.datasets = {{"checked", "Check", 7, 2}};
    auto split = step(7, NodeType::DataSplit);
    split.inputs.resize(3);
    split.inputs[1].id = 71;
    split.inputs[2].id = 72;
    const auto connect = [&] {
        ConnectInputs(graph.nodes, {wrapper, split, step(8, NodeType::DataLoader)},
                      {{2, 6, 61, 7, 70}, {3, 6, 61, 7, 71}, {4, 6, 61, 7, 72}, {5, 6, 61, 8, 80}});
    };
    connect();
    Check(graph.nodes[3].input_from == std::vector<int>({3, 3, 3}) && graph.nodes[4].input_from[0] == 3 &&
              Build(graph).training.dataset == "checked", "all training pins read the bound recipe step");
    GraphSnapshot snapshot(graph.nodes);
    const auto retained = snapshot;
    Check(snapshot.RecipeOf(2) == 6 && snapshot.RecipeOf(3) == 6 && snapshot.RecipeOf(7) < 0 &&
              snapshot.Find(2) == &retained.Nodes()[1], "views share indexed recipe steps without copying rows");
    wrapper.parameters.erase("recipe_role");
    graph.nodes[0].recipe = false;
    connect();
    Check(output() < 0 && Build(graph).training.node_id < 0 && graph.nodes[3].input_from[2] < 0,
          "visual groups never expose the last step as training data");
    graph.nodes.erase(graph.nodes.begin());
    snapshot = GraphSnapshot(std::move(graph.nodes));
    Check(snapshot.RecipeOf(2) < 0 && !snapshot.Find(6) && snapshot.Find(2) == &snapshot.Nodes().front() &&
              retained.RecipeOf(2) == 6 && retained.Find(6)->recipe,
          "a new graph drops stale membership while previous views retain a consistent snapshot");

    wrapper.parameters["recipe_role"] = "preparation_recipe";
    wrapper.parameters["recipe_contract_version"] = "3";
    Check(output() < 0, "unknown contract cannot supply training evidence");
    wrapper.parameters["recipe_contract_version"] = "1";
    Check(output() == 3, "legacy single-input recipe");
    auto& sql = data.internal_nodes[1];
    sql.parameters["input_aliases"] = "items, labels";
    Check(output() < 0, "missing alias input cannot supply a result");
    sql.inputs.resize(2);
    sql.inputs.back().id = 22;
    data.input_pin_mappings.push_back(22);
    wrapper.inputs.resize(2);
    wrapper.inputs.back().id = 62;
    Check(output() < 0, "version one rejects a second input");
    wrapper.parameters["recipe_contract_version"] = "2";
    Check(output() == 3, "version two accepts both SQL inputs");
    sql.parameters.clear();
    sql.inputs.resize(1);
    data.input_pin_mappings.pop_back();
    wrapper.inputs.resize(1);
    data.internal_nodes.front().outputs.resize(2);
    data.internal_nodes.front().outputs.back().id = 32;
    data.output_pin_mappings = {32};
    Check(output() < 0, "the secondary result is not the step's primary training table");
    data.output_pin_mappings = {21};
    Check(output() < 0, "binding an upstream step does not make the sink an output");
    data.output_pin_mappings = {31};
    data.internal_links.push_back(data.internal_links.front());
    Check(output() < 0, "double-bound input is not a training source");
    data.internal_links.pop_back();
    data.expanded = true;
    live = data.internal_nodes;
    links = data.internal_links;
    live[0].name = "edited";
    const auto expanded = cyxwiz::SubgraphIndex(live, links).Order(data);
    Check(expanded.steps.back() == &live.front() && expanded.steps.back()->name == "edited" && output() == 3,
          "expanded recipe borrows edited canvas nodes");
    links.clear();
    Check(output() < 0, "disconnected live steps override stored links");
    live.pop_back();
    Check(cyxwiz::SubgraphIndex(live, links).Order(data).steps.size() == 1 && output() < 0,
          "do not resurrect deleted expanded steps");

    data.expanded = false;
    data.internal_nodes.push_back(step(4, NodeType::FilterRows));
    auto tied = cyxwiz::SubgraphIndex(live, links).Order(data);
    Check(tied.steps.size() == 3 && tied.steps[0]->id == 2 && tied.steps[1]->id == 3 &&
              tied.steps[2]->id == 4 && tied.primary_sink < 0, "newly ready earlier slot wins, multiple sinks rejected");
    data.internal_links.push_back({2, 3, 31, 2, 20});
    auto cyclic = cyxwiz::SubgraphIndex(live, links).Order(data);
    Check(cyclic.steps.size() == 3 && cyclic.steps[0]->id == 4 && cyclic.steps[1]->id == 3 &&
              cyclic.steps[2]->id == 2 && cyclic.primary_sink < 0, "cycle remains inspectable in stable order");
}
}  // namespace

int main() {
    CheckPrepareDrafts();
    CheckRecipeSnapshot();
    {
        Input graph;
        auto input = Node(10, NodeType::DataInput, "Shared");
        input.dataset_name = "loaded";
        auto split = Node(20, NodeType::DataSplit, "Partitions");
        split.input_from = {10};
        graph.nodes = {input, split};
        graph.datasets = {{"loaded", "Shared", 100, 3}};
        graph.nodes[0].error = "file no longer available";
        const auto failed = Build(graph);
        Check(failed.sources[0].state == "failed" && failed.rail[0].items[0].tone == Tone::Error &&
                  failed.rail[0].items[0].dataset.empty() && failed.training.dataset.empty() &&
                  failed.split_sets[0].parts.empty() && failed.split_sets[0].note.find("failed") != std::string::npos,
              "a failed input cannot promote an old catalog table to training or readiness");
        graph.nodes[0].error.clear();
        graph.nodes[0].dataset_name = "unloaded";
        Check(Build(graph).training.dataset.empty(), "a label cannot replace an absent registry entry");
        graph.nodes[0].dataset_name.clear();
        Check(Build(graph).training.dataset == "loaded", "unique label fallback still works");
        graph.nodes[0].dataset_name = "loaded";
        graph.nodes.push_back(Node(11, NodeType::DataInput, "Shared"));
        graph.nodes[1].input_from = {11};
        const auto shared = Build(graph);
        Check(shared.sources[0].dataset == "loaded" && shared.sources[1].dataset.empty() &&
                  shared.training.dataset.empty() && shared.split_sets[0].parts.empty(),
              "a second input cannot borrow the only loaded table by a shared label");
        graph.nodes[2].dataset_name = "loaded";
        Check(Build(graph).training.dataset == "loaded", "explicit registry identity wins over label ambiguity");
        graph.nodes[2] = Ran(Node(11, NodeType::SQLQuery, "Query"), 1, 1, 0.1, "12:00", "loaded");
        graph.nodes[2].stale = true;
        graph.nodes[2].pin_tables.emplace_back("extra", "older");
        graph.datasets.push_back({"older", "Previous", 8, 2});
        const auto stale = Build(graph);
        const auto& item = stale.rail[1].items.at(0);
        Check(item.tone == Tone::Warn && item.meta == "Rerun" && !item.training && item.dataset.empty() &&
                  stale.training.dataset.empty() && stale.last_run.empty() && stale.split_sets[0].parts.empty(),
              "stale output is not the training table or a current result");
        Check(StepRowOf(graph.nodes[2]).meta == "Rerun" && stale.rail[1].items.size() == 1,
              "stale step and its extra output do not expose old previews");
        for (const auto& section : stale.rail)
            for (const auto& row : section.items)
                Check(row.dataset != "older", "a stale pin stays out of Other datasets");
        graph.nodes[2].stale = false;
        graph.nodes[2].error = "query failed";
        const auto broken = Build(graph);
        Check(broken.rail[1].items[0].dataset.empty() && broken.training.dataset.empty() &&
                  broken.rail[1].items[0].tip == "query failed", "failed step has no clickable stale output");
    }
    {
        Input history;
        auto earlier = Ran(Node(1, NodeType::SQLQuery, "Old"), 1, 1, 0.1, "23:59:59", "rows");
        auto newer = Ran(Node(2, NodeType::SQLQuery, "New"), 2, 1, 0.1, "23:59:59", "rows");
        earlier.completion_id = 17;
        newer.completion_id = 18;
        Check(earlier.ResultStamp() != newer.ResultStamp(), "two results in one second have distinct preview keys");
        history.nodes = {newer, earlier};
        Check(Build(history).last_run.starts_with("New"), "completion order wins over node order on a clock tie");
        history.nodes[0].finished_at = "00:00:00";
        history.nodes[1].error = "old failure";
        Check(Build(history).last_run.starts_with("New"), "an earlier error does not hide a result after midnight");
        history.nodes[1].completion_id = 19;
        Check(Build(history).last_run_tone == Tone::Error, "a new error is still shown");
    }
    {
        // Pin IDs are local, sparse and independent of the presentation order.
        std::vector<gui::MLNode> nodes(3);
        nodes[0].id = 7;
        nodes[0].outputs.resize(2);
        nodes[0].outputs[0].id = 31;
        nodes[0].outputs[1].id = 43;
        nodes[1].id = 42;
        nodes[1].inputs.resize(3);
        nodes[1].inputs[0].id = 5;
        nodes[1].inputs[1].id = 9;
        nodes[1].inputs[2].id = 20;
        nodes[2].id = 88;
        nodes[2].inputs = nodes[1].inputs;
        Input graph;
        graph.nodes = {Node(42, NodeType::DataSplit, "Split"), Node(66, NodeType::SQLQuery, "Stored"),
                       Node(7, NodeType::DataInput, "Source"), Node(88, NodeType::DataLoader, "Loader")};
        graph.datasets = {{"raw", "Source", 12, 2}};
        ConnectInputs(graph.nodes, nodes, {{1, 7, 31, 42, 20}, {2, 7, 43, 42, 5}, {3, 7, 31, 88, 5},
                                           {4, 7, 31, 42, 404}, {5, 7, 31, 123, 5}});
        Check(graph.nodes[0].input_from == std::vector<int>({-1, -1, 7}) &&
                  graph.nodes[1].input_from.empty() && graph.nodes[3].input_from[0] == 7,
              "connect by node and pin ID, excluding secondary tables from primary training evidence");
        const auto linked = Build(graph);
        Check(!linked.training.split && linked.training.dataset == "raw" &&
                  linked.split_sets[0].parts.size() == 1 && linked.split_sets[0].parts.front().split == "test",
              "only the wired primary output is used for training and split evidence");
        ConnectInputs(graph.nodes, nodes, {});
        Check(Build(graph).training.node_id == -1, "removing links clears the training source");
    }
    Input in;
    in.graph_name = "berean_v3_tier1_paragraphs";

    GraphNode input = Node(157, NodeType::DataInput, "Tier 1 books (ZIP text)");
    input.file_path = "datasets/staging/base_expansion_v3/archives/tier1_books.zip";
    GraphNode recipe = Node(119, NodeType::Subgraph, "tier1_paragraphs");
    recipe.recipe = true;
    recipe.recipe_steps = {162, 347, 348, 349, 350};
    GraphNode out = Node(198, NodeType::ExportParquet, "Export tier1_paragraphs.parquet");
    out.file_path = "datasets/staging/base_expansion_v3/tier1_paragraphs.parquet";

    // Before any run: nothing loaded, checks not run.
    {
        Input fresh = in;
        fresh.nodes = {input, recipe, Node(162, NodeType::SQLQuery, "tier1_paragraphs"),
                       Node(347, NodeType::RowCountCheck, "Check: paragraphs"), out};
        const View v = Build(fresh);
        Check(v.graph_label == "berean_v3_tier1_paragraphs \xC2\xB7 recipe tier1_paragraphs", "graph line: " + v.graph_label);
        Check(JobOfView(v, Job::Validate).state == "1 check, not run", "checks not run: " + JobOfView(v, Job::Validate).state);
        Check(v.rail[0].items.size() == 1 && v.rail[0].items[0].meta == "not loaded" && v.rail[0].items[0].tone == Tone::Warn,
              "a Data Input not loaded says so");
        Check(v.rail[2].items[0].label == "tier1_paragraphs.parquet" && v.rail[2].items[0].meta == "not written",
              "an export not written yet");
        Check(v.last_run.empty(), "no last run yet");
        Check(v.sources.size() == 1 && v.sources[0].state == "not loaded" && v.sources[0].size.empty() &&
                  v.sources[0].file == "datasets/staging/base_expansion_v3/archives/tier1_books.zip",
              "Bring in: a Data Input not loaded");
    }

    // An image folder with a labels CSV (cats vs dogs, 2026-10-29): the folder
    // and where the labels come from, and the image count, not "N x 0".
    {
        Input images;
        GraphNode cats = Node(1, NodeType::DataInput, "Cats_Dogs Data");
        cats.folder_path = "D:/data/Cats_Dogs/cat_dog";
        cats.labels_csv = "D:/data/Cats_Dogs/cat_dog.csv";
        cats.dataset_name = "cat_dog";
        images.nodes = {cats};
        const View before = Build(images);
        Check(before.sources[0].file == cats.folder_path && before.sources[0].state == "not loaded" &&
                  before.sources[0].source_note == "image folder, labels from cat_dog.csv",
              "Bring in: an image folder before loading");
        Dataset loaded{"cat_dog", "", 25000, 0, false};
        loaded.images = true;
        images.datasets = {loaded};
        const View after = Build(images);
        Check(after.sources[0].size == "25,000 images" && after.sources[0].state == "loaded",
              "Bring in: an image folder counts images: " + after.sources[0].size);
        images.nodes[0].labels_csv.clear();
        Check(Build(images).sources[0].source_note == "image folder, class folders", "Bring in: class folders");

        // Audio is never shown as a table: a folder of clips, a paired speech file.
        Input audio;
        GraphNode digits = Node(2, NodeType::DataInput, "Spoken digits");
        digits.folder_path = "D:/data/spoken_digits";
        digits.dataset_name = "digits";
        GraphNode speech = Node(3, NodeType::DataInput, "Speech");
        speech.file_path = "D:/data/speech/metadata.csv";
        speech.dataset_name = "speech";
        audio.nodes = {digits, speech};
        Dataset clips{"digits", "", 400, 1, false};
        clips.unit = "clips";
        Dataset recordings{"speech", "", 398, 1, false};
        recordings.unit = "recordings with text";
        audio.datasets = {clips, recordings};
        const View heard = Build(audio);
        Check(heard.sources.size() == 2 && heard.sources[0].size == "400 clips" &&
                  heard.sources[0].source_note == "audio folder" && heard.sources[1].size == "398 recordings with text" &&
                  heard.sources[1].source_note == "paired speech file" && heard.sources[1].file == speech.file_path,
              "Bring in: an audio folder and a paired speech file, by what their rows are: " + heard.sources[1].size);

        // Recordings have an index table too.
        audio.image_index_progress["digits"] = "120 of 400";
        audio.datasets.push_back({"speech_index", "", 398, 15, true});
        const View listed = Build(audio);
        const auto& rows = listed.rail[0].items;
        Check(rows.size() == 4 && rows[1].kind == RailItem::Kind::ImageIndex && rows[1].label == "digits_index" &&
                  rows[1].meta == "indexing" && rows[1].tip.find("One row per recording") == 0 &&
                  rows[3].dataset == "speech_index" && rows[3].meta == "398 \xC3\x97 15",
              "rail: the index of recordings under their Data Input");

        // The index table: "indexing" while it builds, then a row under its Data Input.
        images.image_index_progress["cat_dog"] = "12,480 of 25,000";
        const View building = Build(images);
        Check(building.rail[0].items.size() == 2 && building.rail[0].items[1].kind == RailItem::Kind::ImageIndex &&
                  building.rail[0].items[1].meta == "indexing" && building.rail[0].items[1].dataset.empty(),
              "rail: the index while it builds");
        images.image_index_progress.clear();
        Check(Build(images).rail[0].items.size() == 1, "rail: no index row before it exists");
        images.datasets.push_back({"cat_dog_index", "", 25000, 9, true});
        const View indexed = Build(images);
        Check(indexed.rail[0].items.size() == 2 && indexed.rail[0].items[1].label == "cat_dog_index" &&
                  indexed.rail[0].items[1].dataset == "cat_dog_index" &&
                  indexed.rail[0].items[1].meta == "25,000 \xC3\x97 9",
              "rail: the index under its Data Input");

        // Prepare on an image graph (TOFIX178 1.6): its image steps, Resize
        // not counted as a step, all of them in one chip with Show on canvas.
        Input recipe_graph = images;
        recipe_graph.nodes = {cats, Node(4, NodeType::Resize, "Resize 64x64"), Node(5, NodeType::ImageContrast, "CLAHE"),
                              Node(6, NodeType::CenterCrop, "Center Crop 64"), Node(7, NodeType::HorizontalFlip, "Flip"),
                              Node(8, NodeType::Normalize, "Normalize")};
        const View recipe_view = Build(recipe_graph);
        const JobView& prepare = JobOfView(recipe_view, Job::Prepare);
        Check(prepare.state == "3 image steps", "Prepare caption on an image graph: " + prepare.state);
        Check(prepare.chips.size() == 1 && prepare.chips[0].name == "image steps" &&
                  prepare.chips[0].note == "Resize 64x64, CLAHE, Center Crop 64, \xE2\x80\xA6" &&
                  prepare.chips[0].ids == std::vector<int>({4, 5, 6, 7}) && prepare.node_ids == prepare.chips[0].ids,
              "Prepare chip on an image graph: " + (prepare.chips.empty() ? std::string() : prepare.chips[0].note));
        // A Row Filter over the pictures is one of those steps, and the split
        // still reads the Data Input's files.
        Input filtered = recipe_graph;
        GraphNode keep = Node(9, NodeType::FilterRows, "Large enough"), parts = Node(10, NodeType::DataSplit, "Split");
        keep.input_from = {cats.id};
        parts.input_from = {9};
        filtered.nodes.push_back(keep);
        filtered.nodes.push_back(parts);
        const View filtered_view = Build(filtered);
        const JobView& with_filter = JobOfView(filtered_view, Job::Prepare);
        Check(with_filter.state == "4 image steps" && with_filter.chips.size() == 1 && with_filter.chips[0].ids.size() == 5,
              "a filter over pictures is an image step: " + with_filter.state);
        Check(filtered_view.split_sets.size() == 1 && filtered_view.split_sets[0].parts.size() == 1 &&
                  filtered_view.split_sets[0].parts[0].label == cats.name + ", after Large enough",
              "the split reads the pictures after the filter");
        // The steps of recordings, the same way.
        Input sounds = recipe_graph;
        sounds.nodes = {cats, Node(4, NodeType::VoiceActivity, "Voice Activity"), Node(5, NodeType::EvenLevel, "Level"),
                        Node(6, NodeType::MelSpectrogram, "Mel")};
        const View sound_view = Build(sounds);
        const JobView& sound_steps = JobOfView(sound_view, Job::Prepare);
        Check(sound_steps.state == "3 sound steps" && sound_steps.chips.size() == 1 && sound_steps.chips[0].name == "sound steps" &&
                  sound_steps.chips[0].note == "Voice Activity, Level, Mel",
              "Prepare on a graph of recordings: " + sound_steps.state);
        for (const auto& section : indexed.rail)
            for (const auto& item : section.items)
                Check(section.title == "Data Inputs" || item.dataset != "cat_dog_index", "the index is not listed twice");
    }

    // After the run (the Engine's numbers, 2026-10-14).
    in.nodes = {
        Ran(input, 7, 6, 0.7, "12:39:01", "ds_datainput_157"),
        recipe,
        Ran(Node(162, NodeType::SQLQuery, "tier1_paragraphs"), 15349, 13, 3.1, "12:39:04", "ds_sql_162"),
        Ran(Node(347, NodeType::RowCountCheck, "Check: paragraphs"), 15349, 13, 0.1, "12:39:05", "ds_check_347", "passed: 15349 rows"),
        Ran(Node(348, NodeType::RowCountCheck, "Check: Baxter Part 1"), 15349, 13, 0.1, "12:39:05", "ds_check_348", "passed: 3712 rows"),
        Ran(Node(349, NodeType::RowCountCheck, "Check: Law"), 15349, 13, 0.1, "12:39:05", "ds_check_349", "passed: 1942 rows"),
        Ran(Node(350, NodeType::RowCountCheck, "Check: nothing admitted"), 15349, 13, 0.1, "12:39:05", "ds_check_350", "passed: 0 rows"),
        Ran(out, 15349, 13, 0.4, "12:39:06", ""),
        Node(400, NodeType::Dense, "a layer no job shows"),
    };
    in.datasets = {{"ds_datainput_157", "Tier 1 books (ZIP text)", 7, 6, true},
                   {"ds_sql_162", "", 15349, 13, true},
                   {"query_result", "", 4, 3, true},
                   {"images_1", "", 10, 0, false}};
    const View v = Build(in);

    Check(JobOfView(v, Job::BringIn).state == "1 Data Input", "Bring in: " + JobOfView(v, Job::BringIn).state);
    Check(v.sources.size() == 1 && v.sources[0].state == "loaded" && v.sources[0].size == "7 \xC3\x97 6" &&
              v.sources[0].dataset == "ds_datainput_157" && v.sources[0].tone == Tone::Ok,
          "Bring in: loaded, 7 x 6");
    Check(JobOfView(v, Job::Prepare).state == "1 recipe", "Prepare: " + JobOfView(v, Job::Prepare).state);
    Check(JobOfView(v, Job::Validate).state == "4 of 4 pass", "Validate: " + JobOfView(v, Job::Validate).state);
    Check(JobOfView(v, Job::Ready).state == "no split", "ML readiness: " + JobOfView(v, Job::Ready).state);
    Check(JobOfView(v, Job::Publish).state == "1 output", "Publish: " + JobOfView(v, Job::Publish).state);
    Check(JobOfView(v, Job::Results).state == "nothing yet", "Results: " + JobOfView(v, Job::Results).state);
    {
        // Preview runs and a test run count without an evaluation node (TOFIX157 B2).
        Input with_results = in;
        with_results.preview_runs = 2;
        with_results.test_rows = 1507;
        const std::string state = JobOfView(Build(with_results), Job::Results).state;
        Check(state == "test: 1,507 rows \xC2\xB7 2 preview runs", "Results with runs: " + state);
    }

    const auto& prep = JobOfView(v, Job::Prepare).chips;
    Check(prep.size() == 2 && prep[0].name == "Preparation Recipe" && prep[0].note == "tier1_paragraphs" &&
              prep[1].name == "SQL Query" && prep[1].note == "tier1_paragraphs",
          "Prepare chips: the recipe and its SQL step");
    const auto& val = JobOfView(v, Job::Validate);
    Check(val.chips.size() == 1 && val.chips[0].name == "Check" && val.chips[0].note == "\xC3\x97 4" &&
              val.node_ids.size() == 4,
          "Validate chip: Check x 4");
    Check(JobOfView(v, Job::Explore).chips.empty(), "Explore: no kept views yet");

    Check(v.rail.size() == 4 && v.rail[0].title == "Data Inputs" && v.rail[1].title == "Node results" &&
              v.rail[2].title == "Published" && v.rail[3].title == "Other datasets",
          "rail sections");
    Check(v.rail[0].items[0].dataset == "ds_datainput_157" && v.rail[0].items[0].meta == "7", "a loaded Data Input");
    Check(v.rail[1].items.size() == 5 && v.rail[1].items[0].meta == "15,349" && v.rail[1].items[0].dataset == "ds_sql_162",
          "node results: the step and its checks");
    Check(v.rail[1].items[1].meta == "pass" && v.rail[1].items[1].tone == Tone::Ok, "a passing check");
    Check(v.rail[2].items[0].meta == "15,349" && v.rail[2].items[0].tone == Tone::Ok, "a written export");
    Check(v.rail[3].items.size() == 1 && v.rail[3].items[0].dataset == "query_result", "other tabular datasets only");

    Check(v.last_run == "tier1_paragraphs \xC2\xB7 15,349 rows \xC2\xB7 4/4 checks \xC2\xB7 3.1 s \xC2\xB7 at 12:39:04",
          "last run: " + v.last_run);
    Check(v.last_run_tone == Tone::Ok, "last run fine");
    {
        // A cross-validation finished in Data Studio: the Results stage names
        // it and, finished after the last node run, it is the last run; one
        // finished before stays in the stage only. Ordered by when they
        // finished, not by the clock text: the node runs finished at 12:39:04
        // or before (1,000,000 s plus their second of the day).
        Input cv = in;
        const auto at = [](int h, int m, int s) { return (1000000LL + h * 3600 + m * 60 + s) * 1000; };
        for (auto& n : cv.nodes)
            if (!n.finished_at.empty())
                n.finished_unix_ms = at(std::stoi(n.finished_at.substr(0, 2)), std::stoi(n.finished_at.substr(3, 2)),
                                        std::stoi(n.finished_at.substr(6, 2)));
        cv.evaluations.push_back({"cross-validation: 5 folds \xC3\x97 3 repeats",
                                  "Cross-validation \xC2\xB7 C-index 0.725 over 5 folds \xC2\xB7 2 min 41 s", "12:40:10", false,
                                  false, at(12, 40, 10)});
        const View later = Build(cv);
        Check(JobOfView(later, Job::Results).state == "cross-validation: 5 folds \xC3\x97 3 repeats",
              "Results after a cross-validation: " + JobOfView(later, Job::Results).state);
        Check(later.last_run == "Cross-validation \xC2\xB7 C-index 0.725 over 5 folds \xC2\xB7 2 min 41 s \xC2\xB7 at 12:40:10" &&
                  later.last_run_tone == Tone::Ok,
              "the cross-validation is the last run: " + later.last_run);
        cv.evaluations[0].finished_at = "12:30:00";
        cv.evaluations[0].finished_unix_ms = at(12, 30, 0);
        Check(Build(cv).last_run.starts_with("tier1_paragraphs"), "an earlier cross-validation does not hide a later node run");
        // Across midnight: a run at 00:05 the next day is later than the
        // nodes' 12:39, though "00:05:00" sorts first as text.
        cv.evaluations[0].finished_at = "00:05:00";
        cv.evaluations[0].finished_unix_ms = at(24, 5, 0);
        Check(Build(cv).last_run.starts_with("Cross-validation") && Build(cv).last_run.ends_with("at 00:05:00"),
              "a cross-validation after midnight is the last run: " + Build(cv).last_run);
        // And one from late yesterday stays behind today's node runs.
        Input night = cv;
        for (auto& n : night.nodes)
            if (n.finished_unix_ms) n.finished_unix_ms += 24LL * 3600 * 1000;
        night.evaluations[0].finished_at = "23:59:00";
        night.evaluations[0].finished_unix_ms = at(23, 59, 0);
        Check(Build(night).last_run.starts_with("tier1_paragraphs"),
              "yesterday's cross-validation does not hide today's node run: " + Build(night).last_run);
        cv.evaluations[0] = {"", "Cross-validation failed: no graph", "12:41:00", true, false, at(12, 41, 0)};
        const View failed = Build(cv);
        Check(failed.last_run_tone == Tone::Error && JobOfView(failed, Job::Results).state == "nothing yet",
              "a failed cross-validation is a failed last run, not a result");
    }

    {
        // A fitting node's summary on hover, and its other output tables
        // listed under it (a Cox Model's Coefficients), not under Other.
        Input fitted = in;
        auto cox = Ran(Node(500, NodeType::CoxModel, "Cox Model"), 1500, 9, 0.2, "12:40:00", "ds_operator_cox",
                       "Train C-index 0.732 (1,050 rows) \xC2\xB7 validation 0.735 (225 rows)");
        cox.pin_tables = {{"Coefficients", "ds_operator_cox_pin2"}, {"Gone", "not_in_the_registry"}};
        fitted.nodes.push_back(cox);
        fitted.datasets.push_back({"ds_operator_cox", "", 1500, 9, true});
        fitted.datasets.push_back({"ds_operator_cox_pin2", "", 3, 6, true});
        const View fv = Build(fitted);
        const auto& items = fv.rail[1].items;
        Check(items.size() == 7 && items[5].label == "Cox Model" &&
                  items[5].tip.rfind("Train C-index 0.732", 0) == 0 && items[6].label == "Cox Model \xC2\xB7 Coefficients" &&
                  items[6].dataset == "ds_operator_cox_pin2" && items[6].meta == "3" && items[6].node_id == 500,
              "a fitting node: its summary on hover, its Coefficients table under it");
        for (const auto& item : fv.rail.back().items)
            Check(item.dataset != "ds_operator_cox_pin2", "the Coefficients table is not listed again under Other");
        gui::MLNode editor_node{};
        editor_node.outputs.resize(3);
        editor_node.outputs[2].name = "Coefficients";
        Check(cyxwiz::studio::PinTableName(editor_node, 2) == "Coefficients" &&
                  cyxwiz::studio::PinTableName(editor_node, 1) == "output 2" &&
                  cyxwiz::studio::PinTableName(editor_node, 7) == "output 8",
              "a pin table's name: the pin's, else output N");
    }

    // A failing check and a failing step.
    in.nodes[3].outcome = "";
    in.nodes[3].error = "expected 15,349 rows, found 15,348";
    const View failed = Build(in);
    Check(JobOfView(failed, Job::Validate).state == "3 of 4 pass", "a failed check counts");
    Check(failed.rail[1].items[1].meta == "failed" && failed.rail[1].items[1].tone == Tone::Error, "a failed check is red");
    Check(failed.last_run_tone == Tone::Warn, "the last run warns when a check failed");
    in.nodes[2].error = "Binder Error: column \"txt\" not found";
    const View broken = Build(in);
    Check(broken.last_run == "tier1_paragraphs failed: Binder Error: column \"txt\" not found" &&
              broken.last_run_tone == Tone::Error,
          "a failed step: " + broken.last_run);

    in.nodes[0].error = "cannot open tier1_books.zip";
    const View input_failed = Build(in);
    Check(input_failed.sources[0].state == "failed" && input_failed.sources[0].detail == "cannot open tier1_books.zip" &&
              input_failed.sources[0].tone == Tone::Error,
          "Bring in: a Data Input that failed");

    // ML readiness: the Berean base-corpus training graph (two Data Inputs into
    // the Data Split's train and validation pins, a Data Loader without balance).
    {
        Input t;
        GraphNode train = Node(1, NodeType::DataInput, "Base corpus v2 train: 100,235 windows");
        GraphNode validation = Node(15, NodeType::DataInput, "Base corpus v2 validation: 2,310 windows");
        GraphNode split = Node(2, NodeType::DataSplit, "Frozen train and validation families");
        split.input_from = {1, 15, -1};
        GraphNode loader = Node(3, NodeType::DataLoader, "3 passes over the schedule");
        loader.balance = "none";
        t.nodes = {train, validation, split, loader};
        t.datasets = {{"train_schedule_windows_v2", "Base corpus v2 train: 100,235 windows", 100235, 19, true},
                      {"validation_windows_v2", "Base corpus v2 validation: 2,310 windows", 2310, 17, true}};
        const View rv = Build(t);
        Check(rv.split_sets.size() == 1 && rv.split_sets[0].node_id == 2 && rv.split_sets[0].parts.size() == 2 &&
                  rv.split_sets[0].parts[0].split == "train" && rv.split_sets[0].parts[0].dataset == "train_schedule_windows_v2" &&
                  rv.split_sets[0].parts[1].split == "validation" && rv.split_sets[0].note.empty(),
              "the Data Split's inputs are the splits");
        Check(JobOfView(rv, Job::Ready).state == "2 splits" && rv.balance == "none", "ready state: " + JobOfView(rv, Job::Ready).state);

        // Validation not loaded: named in the note.
        t.datasets.pop_back();
        const View half = Build(t);
        Check(half.split_sets[0].parts.size() == 1 &&
                  half.split_sets[0].note == "validation: \"Base corpus v2 validation: 2,310 windows\" is not loaded",
              "a split not loaded: " + half.split_sets[0].note);

        // The flow back from a split input (TOFIX178 1.8h). The 1.8 graph: Data
        // Input (25,000 images) -> Quality Analyzer -> Data Split; the analyzer
        // only leaves files of its source out, so the split reads the Data Input.
        Input q;
        GraphNode images = Node(1, NodeType::DataInput, "Cats_Dogs Data");
        images.dataset_name = "cat_dog";
        GraphNode quality = Node(2, NodeType::QualityAnalyzer, "Quality Analyzer");
        quality.input_from = {1};
        GraphNode image_split = Node(3, NodeType::DataSplit, "Split 80/10/10");
        image_split.input_from = {2, -1, -1};
        q.nodes = {images, quality, image_split};
        q.datasets = {{"cat_dog", "Cats_Dogs Data", 25000, 0, false, true}};
        const View qv = Build(q);
        Check(qv.split_sets.size() == 1 && qv.split_sets[0].parts.size() == 1 &&
                  qv.split_sets[0].parts[0].dataset == "cat_dog" &&
                  qv.split_sets[0].parts[0].label == "Cats_Dogs Data, after Quality Analyzer" &&
                  qv.split_sets[0].note.empty(),
              "a Quality Analyzer before the split reads its Data Input: " + qv.split_sets[0].note);
        q.datasets.clear();
        Check(Build(q).split_sets[0].note == "train: \"Cats_Dogs Data\" is not loaded",
              "through the analyzer, the Data Input not loaded is named");

        // A table step before the split (SQL): training reads its run result.
        Input r;
        GraphNode table = Node(1, NodeType::DataInput, "Reviews");
        table.dataset_name = "reviews";
        GraphNode sql = Node(2, NodeType::SQLQuery, "Keep English rows");
        sql.input_from = {1};
        GraphNode table_split = Node(3, NodeType::DataSplit, "Split");
        table_split.input_from = {2, -1, -1};
        r.nodes = {table, sql, table_split};
        r.datasets = {{"reviews", "Reviews", 5000, 3, true}};
        Check(Build(r).split_sets[0].note ==
                  "train: \"Keep English rows\" has not run yet: run the graph, and the split reads its result",
              "a step that has not run: " + Build(r).split_sets[0].note);
        r.nodes[1].ran = true;
        r.nodes[1].output_dataset = "ds_sql_2";
        r.datasets.push_back({"ds_sql_2", "Keep English rows", 4100, 3, true});
        const View ran = Build(r);
        Check(ran.split_sets[0].parts.size() == 1 && ran.split_sets[0].parts[0].dataset == "ds_sql_2" &&
                  ran.split_sets[0].parts[0].label == "Keep English rows",
              "a step that ran: the split reads its result");
        r.nodes[1].error = "Binder Error: column \"lang\" not found";
        Check(Build(r).split_sets[0].note == "train: \"Keep English rows\" failed in its last run",
              "a step that failed is named");

        // Two analyzers feeding each other: the walk stops.
        q.nodes[1].input_from = {4};
        GraphNode loop = Node(4, NodeType::QualityAnalyzer, "Second analyzer");
        loop.input_from = {2};
        q.nodes.push_back(loop);
        Check(Build(q).split_sets[0].note == "train: the inputs loop back on themselves", "a loop stops the walk");

        // No Data Split: kjv80_base_v1's files, grouped by name.
        Input k;
        k.datasets = {{"documents_test", "", 66, 20, true},
                      {"documents_train", "", 1228, 20, true},
                      {"documents_validation", "", 68, 20, true},
                      {"interval_val", "", 3, 1, true},
                      {"query_result", "", 3, 2, true}};
        const View kv = Build(k);
        Check(kv.split_sets.size() == 1 && kv.split_sets[0].name == "documents" && kv.split_sets[0].node_id == -1 &&
                  kv.split_sets[0].parts.size() == 3 && kv.split_sets[0].parts[0].dataset == "documents_train" &&
                  kv.split_sets[0].parts[2].split == "test",
              "catalog names make a split set (train first; a set needs train)");
        Check(JobOfView(kv, Job::Ready).state == "3 splits", "kjv80 ready state");

        // Three Data Inputs all named "Data Input" (added from the Asset Browser): each finds its own
        // dataset by dataset_name, not the shared name.
        k.datasets = {{"documents_train", "Data Input #106", 1228, 20, true},
                      {"documents_validation", "Data Input #107", 68, 20, true},
                      {"documents_test", "Data Input #108", 66, 20, true}};
        for (int id : {106, 107, 108}) k.nodes.push_back(Node(id, NodeType::DataInput, "Data Input"));
        k.nodes[0].dataset_name = "documents_train";
        k.nodes[1].dataset_name = "documents_validation";
        k.nodes[2].dataset_name = "documents_test";
        const View same = Build(k);
        Check(same.rail[0].items.size() == 3 && same.rail[0].items[0].meta == "1,228" && same.rail[0].items[1].meta == "68" &&
                  same.rail[0].items[2].meta == "66" && same.rail.size() == 3,
              "same-named Data Inputs show their own rows, none in Other datasets");
        k.nodes[0].dataset_name.clear();
        k.datasets[0].label = "Data Input";
        k.datasets[1].label = "Data Input";
        Check(Build(k).rail[0].items[0].meta == "not loaded", "a shared label matches no node");

        // A pipeline run reads a loaded Data Input again as ds_datainput_<id>, labelled with the node's
        // name: one row under Data Inputs, not a second "Sentiment CSV" under Other datasets.
        Input copies;
        copies.datasets = {{"sentiment_mental_health", "Sentiment CSV", 53043, 3, true},
                           {"ds_datainput_1", "Sentiment CSV", 53043, 3, true}};
        copies.nodes.push_back(Node(1, NodeType::DataInput, "Sentiment CSV"));
        copies.nodes[0].dataset_name = "sentiment_mental_health";
        const View copied = Build(copies);
        Check(copied.rail[0].items.size() == 1 && copied.rail[0].items[0].dataset == "sentiment_mental_health" &&
                  copied.rail.size() == 3,
              "a run's copy of a Data Input is not listed again under Other datasets");
        std::string stem;
        Check(SplitOfName("documents_train", &stem) == "train" && stem == "documents" && SplitOfName("x-dev") == "validation" &&
                  SplitOfName("interval").empty() && SplitOfName("train").empty(),
              "split names");
    }

    // Prepare's step list: the tier1 recipe after its run.
    {
        const auto rows = StepRows({in.nodes[2], in.nodes[3], Node(500, NodeType::FilterRows, "Keep admitted")});
        Check(rows.size() == 3 && rows[0].sql && rows[0].kind == "SQL Query" && rows[0].meta == "failed" &&
                  rows[0].tone == Tone::Error && rows[0].tip.find("Binder Error") != std::string::npos,
              "a failed SQL step");
        Check(rows[1].kind == "Check" && rows[1].meta == "failed" && !rows[1].sql, "a failed check");
        Check(rows[2].kind == "step node" && rows[2].meta == "not run", "a step node not run");
        const auto ran = StepRows({Ran(Node(162, NodeType::SQLQuery, "tier1_paragraphs"), 15349, 13, 3.1, "12:39:04", "ds_sql_162"),
                                   Ran(Node(347, NodeType::RowCountCheck, "Check: paragraphs"), 15349, 13, 0.1, "12:39:05",
                                       "ds_check_347", "passed: 15349 rows")});
        Check(ran[0].meta == "15,349 rows \xC2\xB7 3.1 s" && ran[1].meta == "pass" && ran[1].tone == Tone::Ok &&
                  ran[1].tip == "passed: 15349 rows",
              "a run step and a passing check: " + ran[0].meta);
    }

    // What training reads (TOFIX129 D7a): the node on the Data Split's first pin
    // (the Data Loader's without a Split), its table once it ran, and the line
    // Explore shows above any table.
    {
        Input g;
        GraphNode raw = Node(1, NodeType::DataInput, "Spotify tracks");
        raw.dataset_name = "spotify";
        GraphNode scale = Ran(Node(2, NodeType::StandardScaler, "Scale numbers"), 8582, 20, 0.4, "12:00:01", "ds_scaler_2");
        GraphNode split = Node(3, NodeType::DataSplit, "Split");
        split.input_from = {2, -1, -1};
        GraphNode plot = Node(4, NodeType::Plot, "Plot: popularity");
        g.nodes = {raw, scale, split, plot};
        g.datasets = {{"spotify", "Spotify tracks", 8582, 20, true}, {"ds_scaler_2", "", 8582, 20, true},
                      {"ds_datainput_1__split", "", 8582, 21, true}};  // the run's partition-marked copy
        const View gv = Build(g);
        Check(gv.rail.size() == 3, "the run's __split copy is not listed under Other datasets");
        Check(gv.training.node_id == 2 && gv.training.name == "Scale numbers" && gv.training.dataset == "ds_scaler_2" && gv.training.split,
              "the scaler feeds the Split, so training reads its table");
        Check(!gv.rail[0].items[0].training && gv.rail[1].items.size() == 1 && gv.rail[1].items[0].training &&
                  gv.rail[1].items[0].tip.find("Training reads this table") != std::string::npos,
              "the rail marks the scaler's result, not the raw input");
        const ReadsNote this_one = TrainingReads(gv, "ds_scaler_2");
        Check(this_one.kind == ReadsNote::Kind::This && this_one.text == "Training reads this table through the Data Split." &&
                  this_one.link.empty(),
              "the scaled table: " + this_one.text);
        const ReadsNote other = TrainingReads(gv, "spotify");
        Check(other.kind == ReadsNote::Kind::Other && other.text == "Training reads \"Scale numbers\", not this table." &&
                  other.link == "Show what training reads",
              "the raw input: " + other.text);

        // Before the scaler ran: training reads it once it runs.
        Input before = g;
        before.nodes[1] = Node(2, NodeType::StandardScaler, "Scale numbers");
        before.datasets.pop_back();
        const View bv = Build(before);
        Check(bv.training.node_id == 2 && bv.training.dataset.empty(), "not run: no table yet");
        const ReadsNote not_run = TrainingReads(bv, "spotify");
        Check(not_run.kind == ReadsNote::Kind::NotRun && not_run.text.find("has no table yet") != std::string::npos &&
                  not_run.link == "Show the node",
              "not run: " + not_run.text);

        // A Data Input straight into a Data Loader (no Split): training reads it as loaded.
        Input loader_only = g;
        loader_only.nodes = {raw, Node(5, NodeType::DataLoader, "Loader")};
        loader_only.nodes[1].input_from = {1};
        const View lv = Build(loader_only);
        Check(lv.training.node_id == 1 && lv.training.dataset == "spotify" && !lv.training.split &&
                  lv.rail[0].items[0].training && lv.rail[0].items[0].tip.find("as it is loaded") != std::string::npos,
              "a Data Input feeding the Loader is what training reads");
        Check(TrainingReads(lv, "spotify").text == "Training reads this table through the Data Loader.", "loader wording");

        // Nothing feeds training: say so, no link.
        Input none = g;
        none.nodes = {raw, scale};
        const ReadsNote nothing = TrainingReads(Build(none), "spotify");
        Check(nothing.kind == ReadsNote::Kind::None && nothing.link.empty() && nothing.text.find("reads no table") != std::string::npos,
              "no training input: " + nothing.text);

        // An unwired Split is skipped for a wired one (the launcher's rule); a
        // Loader fed by an unwired Split feeds nothing; an unloaded Data Input
        // "is not loaded yet", a step "has no table yet".
        Input two = g;
        GraphNode unwired = Node(6, NodeType::DataSplit, "Split (unwired)");
        unwired.input_from = {-1, -1, -1};
        two.nodes = {raw, scale, unwired, split};
        Check(Build(two).training.node_id == 2, "the wired Split decides, not the unwired one in front of it");
        Input loader_after_split = g;
        GraphNode loader = Node(7, NodeType::DataLoader, "Loader");
        loader.input_from = {6};
        loader_after_split.nodes = {raw, unwired, loader};
        Check(Build(loader_after_split).training.node_id == -1, "a Loader fed by an unwired Split feeds nothing");
        Input unloaded = g;
        unloaded.nodes = {Node(1, NodeType::DataInput, "Spotify tracks"), Node(5, NodeType::DataLoader, "Loader")};
        unloaded.nodes[1].input_from = {1};
        unloaded.datasets.clear();
        const View uv = Build(unloaded);
        Check(uv.training.node_id == 1 && uv.training.data_input && uv.training.dataset.empty(), "an unloaded Data Input feeds training");
        Check(TrainingReads(uv, "other").text.find("is not loaded yet (open its dialog and Apply)") != std::string::npos,
              "unloaded wording: " + TrainingReads(uv, "other").text);
    }

    Check(Thousands(15349) == "15,349" && Thousands(7) == "7" && Thousands(1234567) == "1,234,567", "thousands");
    std::cout << "data studio presentation: jobs, chips, rail, last run, failures (tier1 graph), split sets (Data Split inputs, catalog names), "
                 "what training reads. OK\n";
    return 0;
}
