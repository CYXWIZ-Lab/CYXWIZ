// The Properties panel's view model (TOFIX129 A7) on the nodes of the A7 test
// graph: Dense (128), the Data Loader with dialog-owned truths, the Data Input
// (dialog-only) and the MSE loss, plus the empty state and the cache key.
#include "../src/core/graph_node_factory.h"
#include "../src/core/node_metadata_registry.h"
#include "../src/core/properties_presentation.h"
#include "../src/core/rl_graph_compile.h"

#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}

gui::MLNode MakeNode(int id, gui::NodeType type, std::string name) {
    gui::MLNode node;
    node.id = id;
    node.type = type;
    node.name = std::move(name);
    return node;
}

cyxwiz::ParameterDefinition Param(const char* name, const char* type, const char* def, const char* display,
                                  const char* group, bool required = false, bool advanced = false,
                                  const char* validation = "") {
    return cyxwiz::ParameterDefinition(name, type, def, "", {}, validation, display, group, required, advanced);
}

const cyxwiz::properties_view::Setting* FindRow(const cyxwiz::properties_view::View& v, const std::string& key) {
    for (const auto& g : v.groups) {
        for (const auto& r : g.rows) {
            if (r.key == key) return &r;
        }
    }
    return nullptr;
}

}  // namespace

int main() {
    using namespace cyxwiz;
    using namespace cyxwiz::properties_view;

    // ---- The header's name field across graphs with the same node ids -------
    {
        const NameField shown{4, "MFCC"};
        const auto spectrogram = MakeNode(4, gui::NodeType::Spectrogram, "Spectrogram");
        const auto mfcc = MakeNode(4, gui::NodeType::MFCC, "MFCC");
        const auto other = MakeNode(5, gui::NodeType::MFCC, "MFCC");
        Check(NameFieldStale(shown, spectrogram), "name field: another graph's node #4 is shown by its own name");
        Check(!NameFieldStale(shown, mfcc), "name field: the same node keeps what is typed in it");
        Check(NameFieldStale(shown, other), "name field: another node id is copied again");
    }

    // ---- Mel to Audio: whether Speak can use it, and that no training reads its settings
    {
        const auto sound = MakeNode(4, gui::NodeType::MelToAudio, "Speech");
        const std::vector<gui::MLNode> nodes{sound};
        TrainingConfiguration config;
        config.mel_to_audio.push_back({});
        config.mel_to_audio.back().node_id = 4;
        CompiledNodeInputs compiled;
        compiled.config = &config;
        Inputs in;
        NodeMetadata metadata(gui::NodeType::MelToAudio, gui::NodeCategory::Audio, "Mel to Audio", "M");
        metadata.parameters = {Param("griffin_lim_steps", "int", "32", "Griffin-Lim steps", "Sound", true, false, ">=0")};
        in.node = &nodes[0];
        in.metadata = &metadata;
        in.nodes = &nodes;
        Check(Build(in).header.state.empty(), "Mel to Audio: nothing is said before a compile");
        in.compiled = &compiled;
        const View ready = Build(in);
        Check(ready.header.state == "Ready for Speak" && ready.header.state_ok, "Mel to Audio: ready for Speak");
        Check(ready.settings_note == "Speak starts from these. Changing them never needs training again.",
              "Mel to Audio: its settings' note: " + ready.settings_note);
        config.mel_to_audio.back().problem = "x";
        const View broken = Build(in);
        Check(broken.header.state == "Needs a fix" && !broken.header.state_ok, "Mel to Audio: a compile error needs a fix");
    }

    // ---- Data Split: Stratified goes where the Data Input keeps rows together
    {
        NodeMetadata metadata(gui::NodeType::DataSplit, gui::NodeCategory::DataSources, "Data Split", "D");
        metadata.parameters = {Param("stratified", "bool", "true", "Stratified", "Split", true, false, ""),
                               Param("group_column", "column", "", "Keep together", "Split")};
        const std::vector<gui::MLNode> nodes{MakeNode(3, gui::NodeType::DataSplit, "Data Split")};
        TrainingConfiguration config;
        config.data_split_node_id = 3;
        CompiledNodeInputs compiled;
        compiled.config = &config;
        Inputs in;
        in.node = &nodes[0];
        in.metadata = &metadata;
        in.nodes = &nodes;
        in.compiled = &compiled;
        const auto note = [](const View& view) {
            for (const auto& group : view.groups)
                if (!group.notes.empty()) return group.notes.front().text;
            return std::string();
        };
        const View rows = Build(in);
        Check(FindRow(rows, "stratified") && note(rows).empty(), "Data Split: Stratified shows while each row is divided on its own");
        config.dataset_roles.policy.group_column = "speaker";
        const View together = Build(in);
        Check(!FindRow(together, "stratified") && FindRow(together, "group_column") &&
                  note(together) == "The Data Input keeps the rows of each 'speaker' together, so Stratified does not apply.",
              "Data Split: with a column of use Group it goes, and the page says why: " + note(together));
        config.data_split_node_id = 9;
        Check(FindRow(Build(in), "stratified"), "Data Split: another split's groups change nothing here");
    }

    // ---- Dense (128): one row, its truth attached, nothing written ---------
    {
        NodeMetadata dense_meta(gui::NodeType::Dense, gui::NodeCategory::Layers, "Dense", "L");
        dense_meta.parameters = {Param("units", "int", "64", "Output Units", "Layer", true, false, "1-1048576")};
        auto dense = MakeNode(4, gui::NodeType::Dense, "Dense (128)");
        dense.parameters["units"] = "128";
        dense.inputs.push_back({});
        dense.outputs.push_back({});
        std::vector<gui::MLNode> nodes{dense};
        std::vector<gui::NodeLink> links{{1, 3, 0, 4, 0}, {2, 4, 0, 5, 0}};

        Inputs in;
        in.node = &nodes[0];
        in.metadata = &dense_meta;
        in.nodes = &nodes;
        in.links = &links;
        gui::properties_truth::PropertyTruth units;
        units.label = "Output units";
        units.canonical_key = "units";
        units.source_key = "units";
        units.effective_value = "128";
        units.owner = gui::properties_truth::TruthOwner::Compiler;
        units.quick_editable = true;
        units.statuses = {gui::properties_truth::TruthStatus::OK};
        units.message = "GraphCompiler and ModelBuilder use units as the linear output width.";
        in.truth.properties.push_back(units);
        gui::properties_truth::RawParameterTruth raw;
        raw.key = "units";
        raw.value = "128";
        raw.maps_to = "Output units";
        in.truth.raw_parameters.push_back(raw);

        const View v = Build(in);
        Check(v.header.name == "Dense (128)" && v.header.id == 4, "header: name and id");
        Check(v.header.type_name == "Dense" && v.header.category == "ML Layers", "header: type and category");
        Check(v.header.implementation == "Implemented" && v.header.implementation_kind == ChipKind::Ok,
              "header: implementation");
        Check(v.header.primary_label.empty(), "Dense has no dialog: no primary button");
        Check(v.route == SettingsRoute::Metadata && v.groups.size() == 1 && v.groups[0].name == "Layer",
              "one Layer group");
        const auto* row = FindRow(v, "units");
        Check(row && row->value == "128" && row->stored && row->required && row->differs_from_default,
              "units row: value 128, stored, required, differs from the default 64");
        Check(row->label == "Output Units", "label from display_name");
        Check(row->truth && row->truth->chips.size() == 1 && row->truth->chips[0].kind == ChipKind::Ok,
              "the truth is attached to the row with an OK chip");
        Check(row->truth->provenance == "Source: units \xC2\xB7 Owner: Compiler", "provenance line");
        Check(v.loose_truths.empty(), "no loose truth: the row consumed it");
        Check(v.links_in == 1 && v.links_out == 1, "connections counted from the links");
        Check(v.raw.size() == 1 && v.raw[0].maps_to == "Output units", "raw rows: the truth's mapping");
        Check(!v.has_compiled && !v.fusion.applies && !v.data, "no compile facts, no fusion, no data");
        Check(nodes[0].parameters.size() == 1, "building the view did not write into the node");
    }

    // ---- Data Loader: groups, advanced, short labels, a default row --------
    {
        NodeMetadata meta(gui::NodeType::DataLoader, gui::NodeCategory::DataPipeline, "Data Loader", "D");
        meta.parameters = {
            Param("epochs", "int", "10", "Epochs", "Training", false, false, "1-10000"),
            Param("batch_size", "int", "32", "Batch Size", "Training"),
            Param("generation_preview_max_new_tokens", "int", "64", "Generation Preview Max New Tokens",
                  "Generation previews"),
            Param("model_seed", "int", "-1", "Model Seed", "Training", false, true),
            Param("balance_classes", "bool", "false", "Balance Classes", "Balancing", false, true),
        };
        auto loader = MakeNode(3, gui::NodeType::DataLoader, "Loader");
        loader.parameters["batch_size"] = "64";
        std::vector<gui::MLNode> nodes{loader};
        std::vector<gui::NodeLink> links;

        Inputs in;
        in.node = &nodes[0];
        in.metadata = &meta;
        in.nodes = &nodes;
        in.links = &links;
        in.has_dialog = true;
        gui::properties_truth::PropertyTruth seed;
        seed.label = "Model RNG seed";
        seed.canonical_key = "model_seed";
        seed.source_key = "model_seed";
        seed.effective_value = "-1";
        seed.owner = gui::properties_truth::TruthOwner::Runtime;
        seed.statuses = {gui::properties_truth::TruthStatus::OK, gui::properties_truth::TruthStatus::RequiresDialog};
        in.truth.properties.push_back(seed);
        gui::properties_truth::PropertyTruth label;
        label.label = "Label column";
        label.canonical_key = "label_column";
        label.effective_value = "track_popularity";
        label.owner = gui::properties_truth::TruthOwner::Loader;
        label.statuses = {gui::properties_truth::TruthStatus::OK};
        in.truth.properties.push_back(label);

        const View v = Build(in);
        Check(v.header.primary_label == "Open Dialog...", "a node with a dialog gets the primary button");
        Check(v.groups.size() == 3, "Training, Generation previews, Advanced settings");
        Check(v.groups[0].name == "Training" && !v.groups[0].advanced, "named groups first");
        Check(v.groups[2].name == "Advanced settings" && v.groups[2].advanced && v.groups[2].rows.size() == 2,
              "advanced parameters in one group at the end");
        const auto* epochs = FindRow(v, "epochs");
        Check(epochs && epochs->value == "10" && !epochs->stored && !epochs->differs_from_default,
              "a missing parameter shows its default and is not stored");
        Check(nodes[0].parameters.size() == 1, "displaying defaults wrote nothing into the node");
        const auto* batch = FindRow(v, "batch_size");
        Check(batch && batch->differs_from_default, "64 differs from the default 32");
        const auto* every = FindRow(v, "generation_preview_max_new_tokens");
        Check(every && every->label == "Max New Tokens", "the group's words are dropped from the label: " + every->label);
        const auto* model_seed = FindRow(v, "model_seed");
        Check(model_seed && model_seed->truth && model_seed->truth->chips.size() == 2 &&
                  model_seed->truth->chips[1].kind == ChipKind::Dialog && model_seed->truth->chips[1].text == "dialog",
              "the dialog-owned truth sits on its row as a dialog chip");
        Check(v.loose_truths.size() == 1 && v.loose_truths[0]->label == "Label column",
              "a truth without a row is listed loose");
        Check(v.settings_note.empty(), "a Data Loader that keeps pins of its own has no note: " + v.settings_note);
    }

    // ---- Data Loader: what its pins say without data ------------------------
    {
        NodeMetadata meta(gui::NodeType::DataLoader, gui::NodeCategory::DataPipeline, "Data Loader", "D");
        meta.parameters = {Param("batch_size", "int", "32", "Batch Size", "Training")};
        std::vector<gui::MLNode> nodes{MakeNode(1, gui::NodeType::DataInput, "Table"), MakeNode(2, gui::NodeType::DataSplit, "Split"),
                                       MakeNode(3, gui::NodeType::DataLoader, "Loader")};
        nodes[2].parameters[cyxwiz::kPinsParameter] = "text: text(text); speaker: category(speaker); audio: sound(file); durations: number_list(durations) as=int32";
        nodes[2].inputs.push_back({});
        nodes[2].inputs.back().id = 30;
        nodes[2].inputs.back().type = gui::PinType::Dataset;
        std::vector<gui::NodeLink> links{{1, 1, 10, 2, 20}, {2, 2, 25, 3, 30}};
        Inputs in;
        in.node = &nodes[2];
        in.metadata = &meta;
        in.nodes = &nodes;
        in.links = &links;
        in.has_dialog = true;
        Check(Build(in).settings_note == cyxwiz::loader_view::kPinsNote && !Build(in).settings_note_warns, "with a list: what pins are");
        links.clear();
        Check(!Build(in).settings_note_warns && Build(in).loader_pins && Build(in).loader_pins->node.pins.size() == 4 &&
                  Build(in).loader_pins->view.note.find("Link a Data Input") != std::string::npos,
              "a Data Loader with no source upstream: the pins say what to link");
        // A Data Loader that gives Data and Labels, and one that nothing reaches.
        nodes[2].parameters.erase(cyxwiz::kPinsParameter);
        links = {{1, 1, 10, 2, 20}, {2, 2, 25, 3, 30}};
        Check(Build(in).settings_note == cyxwiz::loader_view::kPinsNote && !Build(in).settings_note_warns,
              "Data and Labels under a table: what pins are: " + Build(in).settings_note);
        const View plain = Build(in);
        Check(plain.loader_pins && plain.loader_pins->view.rows.size() == 2 && plain.loader_pins->view.rows[0].name == "Data",
              "and a row for each of the two");
        links.clear();
        Check(Build(in).loader_pins->view.note.find("Link a Data Input") != std::string::npos,
              "a new Data Loader, not linked: the pins say what to link: " + Build(in).loader_pins->view.note);
    }

    // ---- Data Loader: its pins, and what its settings come to ---------------
    {
        namespace keys = cyxwiz::loader_keys;
        const auto advanced = [](const char* key, const char* type, const char* value, const char* label, const char* group) {
            auto param = Param(key, type, value, label, group);
            param.advanced = true;
            return param;
        };
        NodeMetadata meta(gui::NodeType::DataLoader, gui::NodeCategory::DataPipeline, "Data Loader", "D");
        meta.parameters = {Param("batch_size", "int", "32", "Batch Size", "Training"),
                           advanced(keys::kStopAfterSteps, "int", "0", "Stop after steps", "Training"),
                           advanced(keys::kStopAfterMinutes, "int", "0", "Stop after minutes", "Training"),
                           advanced(keys::kViewsPerRow, "int", "1", "Views of a row", "Training"),
                           advanced(keys::kSimilarLengths, "bool", "false", "Similar lengths together", "Training"),
                           advanced(keys::kWeightColumn, "column", "", "Weight column", "Balancing")};
        std::vector<gui::MLNode> nodes{MakeNode(1, gui::NodeType::DataLoader, "Loader"), MakeNode(2, gui::NodeType::Dense, "Dense")};
        nodes[0].parameters[cyxwiz::kPinsParameter] = "text: text(words); Labels: category(*label)";
        int next_pin = 100;
        nodes[0].inputs.push_back({10, gui::PinType::Dataset, "Partitions", true});
        gui::BuildDataLoaderOutputs(nodes[0], next_pin);
        nodes[1].inputs.push_back({});
        nodes[1].inputs.back().id = 20;
        std::vector<gui::NodeLink> links{{1, 1, nodes[0].outputs[0].id, 2, 20}};
        cyxwiz::loader_view::Facts data;
        data.linked = data.loaded = data.table = true;
        data.random = false;
        data.number_columns = {"weight"};
        data.set = {{"words", cyxwiz::kTextType, cyxwiz::SetColumn::Known::Stored, true, false},
                    {"weight", cyxwiz::kNumbersType, cyxwiz::SetColumn::Known::Stored, true, false},
                    {"kind", cyxwiz::kCategoryType, cyxwiz::SetColumn::Known::Stored, true, true}};
        Inputs in;
        in.node = &nodes[0];
        in.metadata = &meta;
        in.nodes = &nodes;
        in.links = &links;
        in.loader_data = &data;
        const auto before = nodes[0].parameters;
        const View v = Build(in);
        Check(v.loader_pins && v.loader_pins->node.saved && v.loader_pins->view.rows.size() == 2 &&
                  v.loader_pins->view.rows[0].wired_to == "the model" && v.loader_pins->view.rows[1].wired_to == "nothing yet",
              "a saved list: a row a pin, with where it goes");
        Check(v.loader_pins->view.unused_line == "1 more column in the file, not used", v.loader_pins->view.unused_line);
        const auto facts = cyxwiz::loader_view::PinFacts(v.loader_pins->view);
        Check(facts.size() == 2 && facts[0].first == "text" && facts[0].second == "Text, wired to the model", "what it does, a line a pin: " + facts[0].second);
        const auto* views = FindRow(v, keys::kViewsPerRow);
        Check(views && views->locked && views->meaningless.find("random") != std::string::npos,
              "a setting with no meaning here stays, dimmed with the reason: " + views->meaningless);
        const auto* similar = FindRow(v, keys::kSimilarLengths);
        Check(similar && !similar->locked && similar->part == "Training" && FindRow(v, keys::kWeightColumn)->part == "Balancing",
              "texts have lengths, and the long list has its parts");
        Check(FindRow(v, keys::kWeightColumn)->columns == std::vector<std::string>{"weight"}, "a weight is picked from the number columns");
        Check(FindRow(v, keys::kStopAfterSteps)->label == "Stop after" && !FindRow(v, keys::kStopAfterMinutes), "how a run ends is one row");
        Check(nodes[0].parameters == before, "showing a node writes nothing into it");
        nodes[0].parameters[keys::kBatchBy] = "length";
        Check(Build(in).settings_note_warns && !Build(in).settings_note.empty(), "two settings that do not fit are said: " + Build(in).settings_note);
        in.loader_data = nullptr;
        Check(!FindRow(Build(in), keys::kViewsPerRow)->locked, "nothing is dimmed when nothing is known of the data");
    }

    // ---- Data Input: dialog-only, data fact ---------------------------------
    {
        NodeMetadata meta(gui::NodeType::DataInput, gui::NodeCategory::DataSources, "Data Input", "I");
        meta.properties_editor = NodePropertiesEditor::Dialog;
        auto input = MakeNode(1, gui::NodeType::DataInput, "Spotify");
        input.parameters["file_path"] = "D:/data/spotify_data clean.csv";
        input.parameters["dataset_name"] = "spotify";
        std::vector<gui::MLNode> nodes{input};
        std::vector<gui::NodeLink> links;
        gui::properties_truth::DatasetTruthFact fact;
        fact.dataset_name = "spotify";

        Inputs in;
        in.node = &nodes[0];
        in.metadata = &meta;
        in.nodes = &nodes;
        in.links = &links;
        in.has_dialog = true;
        in.dialog_only = true;
        in.dataset = &fact;

        View v = Build(in);
        Check(v.route == SettingsRoute::DialogOnly && v.groups.empty(), "dialog-only: no rows");
        Check(v.data && v.data->label == "spotify_data clean.csv" && !v.data->loaded, "data row: file, not loaded");
        Check(v.data->note.rfind("Not loaded", 0) == 0, "not-loaded note: " + v.data->note);

        fact.found = true;
        fact.backing_store = "Arrow";
        fact.rows = 32833;
        fact.columns = std::vector<std::string>(23, "c");
        v = Build(in);
        Check(v.data && v.data->loaded && v.data->detail == "32,833 rows \xC3\x97 23 columns",
              "data row when loaded: " + v.data->detail);
        Check(v.settings_note == "Everything else about this node is set in its dialog.", "dialog-only note");

        // An image folder not loaded yet names its folder (it said "No file chosen").
        nodes[0].parameters.erase("file_path");
        nodes[0].parameters["folder_path"] = "D:/data/Cats_Dogs/cat_dog/";
        fact = {};
        v = Build(in);
        Check(v.data && v.data->label == "cat_dog" && !v.data->loaded &&
                  v.data->note.rfind("Not loaded", 0) == 0,
              "data row: the image folder, not loaded: " + (v.data ? v.data->label : std::string("none")));

        // A CyxCloud file is chosen too, also when an older local choice is still kept.
        nodes[0].parameters["source_type"] = "cloud";
        nodes[0].parameters.erase("dataset_name");  // "Use for training" gives none
        nodes[0].parameters["cloud_file_name"] = "readings.parquet";
        v = Build(in);
        Check(v.data && v.data->label == "readings.parquet" && v.data->note.find("press Apply") != std::string::npos,
              "data row: a CyxCloud file before Apply: " + (v.data ? v.data->note : std::string("none")));
        nodes[0].parameters["cloud_file_name"] = "\xE6\xB8\xAC\xE5\xAE\x9A a/b.parquet";  // as somebody wrote it
        v = Build(in);
        Check(v.data && v.data->label == nodes[0].parameters["cloud_file_name"], "data row: a CyxCloud name is text, no path");
        nodes[0].parameters["cloud_file_name"] = "readings.parquet";
        nodes[0].parameters["dataset_name"] = "readings";
        v = Build(in);
        Check(v.data && v.data->label == "readings.parquet" && !v.data->loaded &&
                  v.data->note.rfind("In CyxCloud", 0) == 0,
              "data row: the CyxCloud file: " + (v.data ? v.data->label + ", " + v.data->note : std::string("none")));
        nodes[0].parameters.erase("cloud_file_name");
        v = Build(in);
        Check(v.data && v.data->label == "No file chosen" && v.data->note.rfind("Open the dialog", 0) == 0,
              "data row: CyxCloud without a file: " + (v.data ? v.data->label : std::string("none")));
    }

    // ---- MSE: custom editor route keeps truths available by key ------------
    {
        NodeMetadata meta(gui::NodeType::MSELoss, gui::NodeCategory::Training, "MSE Loss", "M");
        meta.properties_editor = NodePropertiesEditor::Custom;
        auto mse = MakeNode(8, gui::NodeType::MSELoss, "MSE");
        mse.parameters["reduction"] = "mean";
        std::vector<gui::MLNode> nodes{mse};
        std::vector<gui::NodeLink> links;
        Inputs in;
        in.node = &nodes[0];
        in.metadata = &meta;
        in.nodes = &nodes;
        in.links = &links;
        in.custom_editor = true;
        gui::properties_truth::PropertyTruth red;
        red.label = "Reduction";
        red.canonical_key = "reduction";
        red.source_key = "reduction";
        red.effective_value = "mean";
        red.statuses = {gui::properties_truth::TruthStatus::OK};
        in.truth.properties.push_back(red);
        const View v = Build(in);
        Check(v.route == SettingsRoute::Custom && v.groups.empty(), "custom route: no metadata rows");
        Check(FindTruth(v.truths, "reduction") != nullptr, "the custom editor finds the truth by key");
        Check(v.loose_truths.size() == 1, "until a row claims it, the truth counts as loose");
        Check(v.raw.size() == 1 && v.raw[0].key == "reduction" && v.raw[0].maps_to.empty(),
              "a stored parameter without a truth mapping is still listed raw");
    }

    // ---- Long raw values (an SQL query) ----------------------------------------
    {
        const auto short_row = MakeRawRow("units", "128");
        Check(short_row.value == "128" && short_row.value_note.empty() && short_row.value_full.empty(),
              "a short value is shown as it is");
        const std::string query = "\n-- base_corpus_v3, Tier 1\nWITH meta AS (VALUES 1)\nSELECT * FROM meta";
        const auto long_row = MakeRawRow("query", query);
        Check(long_row.value == "-- base_corpus_v3, Tier 1...", "a multi-line value shows its first line: " + long_row.value);
        Check(long_row.value_note == "4 lines, " + std::to_string(query.size()) + " characters", "the note: " + long_row.value_note);
        Check(long_row.value_full == query, "the full value is kept for Copy");
        const auto wide_row = MakeRawRow("path", std::string(200, 'a'));
        Check(wide_row.value.size() == 80 + 3 && wide_row.value_note == "200 characters", "a long single line is cut");
    }

    // ---- Short labels ---------------------------------------------------------
    Check(ShortLabel("Generation Preview Max New Tokens", "Generation previews") == "Max New Tokens",
          "short label drops the group words");
    Check(ShortLabel("Epochs", "Training") == "Epochs", "a label with nothing in common stays");
    Check(ShortLabel("Training", "Training") == "Training", "never strip the whole label");
    Check(ShortLabel("Units", "") == "Units", "no group, no change");

    // ---- Squeeze-Excitation: the steps inside, and the row of the chosen width mode ----
    {
        NodeMetadata meta(gui::NodeType::SqueezeExcitation, gui::NodeCategory::Normalization, "Squeeze-Excitation", "S");
        meta.parameters = {ParameterDefinition("width_mode", "enum", "reduction", "", {"reduction", "exact"}, "", "Hidden width"),
                           Param("reduction", "int", "16", "Reduction", ""),
                           Param("squeeze_channels", "int", "8", "Width", "")};
        auto se = MakeNode(22, gui::NodeType::SqueezeExcitation, "SE 32");
        se.parameters["reduction"] = "4";
        std::vector<gui::MLNode> nodes{se};
        std::vector<gui::NodeLink> links;
        TrainingConfiguration config;
        CompiledLayer layer;
        layer.type = gui::NodeType::SqueezeExcitation;
        layer.node_id = 22;
        layer.input_shape = {32, 32, 32};
        layer.output_shape = {32, 32, 32};
        config.layers.push_back(layer);
        CompiledNodeInputs compiled;
        compiled.state = LiveCompileState::Compiled;
        compiled.config = &config;
        Inputs in;
        in.node = &nodes[0];
        in.metadata = &meta;
        in.nodes = &nodes;
        in.links = &links;
        in.compiled = &compiled;

        View v = Build(in);
        Check(v.inside.applies && v.inside.steps.size() == 6, "SE: six steps inside");
        Check(v.inside.steps[0].name == "Mean over the map" && v.inside.steps[0].output == "[32]" &&
                  v.inside.steps[0].weights.empty(), "SE step 1: the mean, no weights");
        Check(v.inside.steps[1].name == "Dense 32 to 8" && v.inside.steps[1].output == "[8]" &&
                  v.inside.steps[1].weights == "264", "SE step 2: Dense 32 to 8, 264 weights: " + v.inside.steps[1].weights);
        Check(v.inside.steps[2].name == "ReLU" && v.inside.steps[4].name == "Sigmoid", "SE: the default activation and gate");
        Check(v.inside.steps[3].name == "Dense 8 to 32" && v.inside.steps[3].weights == "288", "SE step 4: 288 weights");
        Check(v.inside.steps[5].output == "[32, 32, 32]" && v.inside.total == "552", "SE: the map's shape and 552 in all");
        Check(v.inside.note == "Hidden width 8 = 32 channels / reduction 4. Shapes are for one sample.", "SE note: " + v.inside.note);
        Check(FindRow(v, "reduction") && !FindRow(v, "squeeze_channels"), "reduction mode shows Reduction, not Width");

        nodes[0].parameters["width_mode"] = "exact";
        nodes[0].parameters["squeeze_channels"] = "12";
        nodes[0].parameters["inner_activation"] = "hardswish";
        nodes[0].parameters["gate"] = "hardsigmoid";
        nodes[0].parameters["use_bias"] = "false";
        v = Build(in);
        Check(v.inside.steps[1].name == "Dense 32 to 12" && v.inside.steps[1].weights == "384" &&
                  v.inside.steps[2].name == "Hardswish" && v.inside.steps[4].name == "Hardsigmoid" && v.inside.total == "768",
              "SE exact width 12, no bias: 384 + 384");
        Check(v.inside.note == "Hidden width 12, typed. No biases. Shapes are for one sample.", "SE exact note: " + v.inside.note);
        Check(!FindRow(v, "reduction") && FindRow(v, "squeeze_channels"), "exact mode shows Width, not Reduction");

        nodes[0].parameters["reduction"] = "many";
        v = Build(in);
        Check(v.inside.total == "768", "a typed width does not read the hidden Reduction");

        nodes[0].parameters["gate"] = "tanh";
        v = Build(in);
        Check(v.inside.applies && v.inside.total.empty() &&
                  v.inside.note == "These settings do not compile: gate must be sigmoid or hardsigmoid.",
              "SE refused gate: " + v.inside.note);

        nodes[0].parameters.clear();
        in.compiled = nullptr;
        v = Build(in);
        Check(v.inside.applies && v.inside.steps.size() == 6 && v.inside.steps[1].output.empty() && v.inside.total.empty() &&
                  v.inside.note == "Sizes appear when the graph compiles.", "SE before a compile: names only");

        auto dense = MakeNode(4, gui::NodeType::Dense, "Dense");
        std::vector<gui::MLNode> other{dense};
        in.node = &other[0];
        in.nodes = &other;
        Check(!Build(in).inside.applies, "a plain layer has no steps inside");
    }

    // ---- Empty state ----------------------------------------------------------
    {
        TrainingConfiguration config;
        ValidationIssue issue;
        issue.level = IssueLevel::Error;
        issue.node_id = 8;
        issue.message = "Required input pin 'Targets' on node 'MSE' has no incoming connection";
        config.issues.push_back(issue);
        std::vector<gui::MLNode> nodes{MakeNode(8, gui::NodeType::MSELoss, "MSE")};
        const EmptyView e = BuildEmpty("", 10, 9, LiveCompileState::Failed, &config, &nodes);
        Check(e.graph_name == "Untitled graph" && e.nodes == 10 && e.links == 9, "empty: name and counts");
        Check(e.status == "Compile failed" && e.kind == CompiledStatusKind::Failed, "empty: status");
        Check(e.first_error == "1 error on MSE", "empty: first error: " + e.first_error);
        const EmptyView named = BuildEmpty("D:/x/cyxgraph/a7_props.cyxgraph", 0, 0, LiveCompileState::NotCompiled, nullptr, nullptr);
        Check(named.graph_name == "a7_props" && named.status.empty(), "empty: file stem, no status for an empty graph");
    }

    // ---- Policy Head: its log std at start is PPO's; under SAC it is hidden,
    //      and with nothing left no dialog is promised (TOFIX216) ------------
    {
        NodeMetadata head_meta(gui::NodeType::PolicyHead, gui::NodeCategory::RL, "Policy Head", "P");
        head_meta.parameters = {Param("log_std_init", "float", "0.0", "Log std at start", "Gaussian")};
        std::vector<gui::MLNode> nodes{MakeNode(6, gui::NodeType::PolicyHead, "Policy Head"),
                                       MakeNode(7, gui::NodeType::PPO, "PPO")};
        std::vector<gui::NodeLink> links{{1, 6, 0, 7, 0}};
        Inputs in;
        in.node = &nodes[0];
        in.metadata = &head_meta;
        in.nodes = &nodes;
        in.links = &links;
        View v = Build(in);
        Check(FindRow(v, "log_std_init") != nullptr, "a Policy Head feeding PPO offers its log std at start");
        nodes[1].type = gui::NodeType::SAC;
        v = Build(in);
        Check(FindRow(v, "log_std_init") == nullptr && v.groups.empty() && v.settings_note.empty(),
              "under SAC the log std at start is hidden and no dialog is promised: " + v.settings_note);
        nodes[1].type = gui::NodeType::TD3;
        v = Build(in);
        Check(FindRow(v, "log_std_init") == nullptr, "under TD3 (a deterministic action) the log std is hidden too");
    }

    // ---- A learner's Checkpoints settings: the starts row shows only while
    //      best and last are compared, and once the graph compiles the node
    //      says under them what the run's checkpoints take on disk
    //      (TOFIX262 RL-3) -------------------------------------------------------
    {
        NodeMetadata sac_meta(gui::NodeType::SAC, gui::NodeCategory::RL, "SAC", "S");
        sac_meta.parameters = {Param("total_timesteps", "int", "1000000", "Total steps", "Run"),
                               Param("save_every_minutes", "int", "5", "Save every (minutes)", "Checkpoints"),
                               Param("keep_resume_checkpoints", "int", "2", "Keep resume checkpoints", "Checkpoints"),
                               Param("compare_best_last", "bool", "true", "Compare best and last", "Checkpoints"),
                               Param("compare_starts", "int", "100", "Compared on (starts)", "Checkpoints")};
        std::vector<gui::MLNode> nodes{MakeNode(9, gui::NodeType::SAC, "SAC")};
        std::vector<gui::NodeLink> links;
        Inputs in;
        in.node = &nodes[0];
        in.metadata = &sac_meta;
        in.nodes = &nodes;
        in.links = &links;
        View v = Build(in);
        const auto checkpoints = [&v]() -> const SettingGroup* {
            for (const auto& g : v.groups)
                if (g.name == "Checkpoints") return &g;
            return nullptr;
        };
        Check(checkpoints() && checkpoints()->rows.size() == 4 && checkpoints()->notes.empty() &&
                  checkpoints()->rows[0].label == "Save every (minutes)" &&
                  checkpoints()->rows[3].label == "Compared on (starts)",
              "a learner's Checkpoints settings are four rows, with no word on the disk before the graph compiles");
        // ... on each of the four learners
        for (const gui::NodeType learner :
             {gui::NodeType::PPO, gui::NodeType::SAC, gui::NodeType::TD3, gui::NodeType::DQN}) {
            nodes[0].type = learner;
            nodes[0].parameters["compare_best_last"] = "false";
            v = Build(in);
            Check(checkpoints() && checkpoints()->rows.size() == 3 && FindRow(v, "compare_starts") == nullptr,
                  "the starts row is hidden while best and last are not compared");
            nodes[0].parameters["compare_best_last"] = "true";
            v = Build(in);
            Check(checkpoints() && checkpoints()->rows.size() == 4 && FindRow(v, "compare_starts") != nullptr,
                  "and shown again when they are");
        }
        nodes[0].type = gui::NodeType::SAC;

        // The graph compiled: HalfCheetah's 17 values and 6 actions, a buffer of 1M steps in a run of 3M
        auto rl = std::make_shared<RLTrainingConfiguration>();
        rl->algorithm = RLAlgorithm::SAC;
        rl->learner_node_id = 9;
        rl->environment.observation = {{"State", 17}};
        rl->environment.actions.assign(6, {.low = -1.0f, .high = 1.0f});
        rl->observation_size = 17;
        rl->policy_outputs = 6;
        rl->sac.buffer_size = 1000000;
        rl->sac.total_timesteps = 3000000;
        TrainingConfiguration config;
        config.rl = rl;
        CompiledNodeInputs compiled;
        compiled.state = LiveCompileState::Compiled;
        compiled.config = &config;
        in.compiled = &compiled;
        v = Build(in);
        const SettingGroup* group = checkpoints();
        Check(group && group->rows.size() == 4 && group->notes.size() == 1 && group->notes[0].before_row == 4 &&
                  group->notes[0].tone == GroupNote::Tone::Muted &&
                  group->notes[0].text == "About 343 MB on disk for this run: the replay buffer is saved too, 168 MB "
                                          "each time. Only its new part is written after the first.",
              "under its rows a compiled SAC says what its checkpoints take on disk: " +
                  (group && !group->notes.empty() ? group->notes[0].text : std::string("no note")));
        rl->keeping.keep = 0;
        v = Build(in);
        group = checkpoints();
        Check(group && group->notes.size() == 1 &&
                  group->notes[0].text == "No checkpoint is written: a run that is cut off cannot go on.",
              "with none kept it says that none is written");
        // Another learner node of the canvas is not the one that was compiled
        rl->learner_node_id = 8;
        v = Build(in);
        Check(checkpoints() && checkpoints()->notes.empty(), "a learner the compile does not train says nothing of the disk");
    }

    // ---- Gradient Boosting: the rows follow the objective, and a required
    //      field the objective does not read is not missing (TOFIX274 274.2b2)
    {
        std::vector<gui::MLNode> nodes{MakeNode(8, gui::NodeType::GradientBoostingClassifier, "Gradient Boosting")};
        nodes[0].parameters["target_col"] = "days";
        auto& registry = NodeMetadataRegistry::Instance();
        registry.Initialize();
        Inputs in;
        in.node = &nodes[0];
        in.metadata = registry.GetMetadata(gui::NodeType::GradientBoostingClassifier);
        in.nodes = &nodes;
        Check(in.metadata != nullptr, "Gradient Boosting is registered");
        for (const char* objective : {"classes", "numbers"}) {
            nodes[0].parameters["objective"] = objective;
            const View v = Build(in);
            const Setting* target = FindRow(v, "target_col");
            Check(target && target->full_label == "Target column" && target->validation_error.empty(),
                  std::string(objective) + ": the target column by its own name");
            Check(!FindRow(v, "event_column") && !FindRow(v, "min_child_weight"),
                  std::string(objective) + ": no Event column to fill and no Min leaf weight");
        }
        nodes[0].parameters["objective"] = "time_to_event";
        View v = Build(in);
        const Setting* time = FindRow(v, "target_col");
        const Setting* event = FindRow(v, "event_column");
        const Setting* risk = FindRow(v, "prediction_col");
        const Setting* weight = FindRow(v, "min_child_weight");
        Check(time && time->full_label == "Time column" && risk && risk->full_label == "Risk column",
              "time to event: the Time column and the Risk column");
        Check(event && event->full_label == "Event column" && event->required && !event->validation_error.empty(),
              "time to event: an empty Event column is missing");
        Check(weight && weight->value == "1" && !weight->differs_from_default && weight->validation_error.empty(),
              "time to event: Min leaf weight shows its default, 1");
        nodes[0].parameters["event_column"] = "event";
        v = Build(in);
        event = FindRow(v, "event_column");
        Check(event && event->validation_error.empty(), "time to event: a chosen Event column is not missing");
    }

    // ---- Cache key --------------------------------------------------------------
    {
        Key a{4, 10, 2, 0, 1};
        Key b = a;
        Check(a == b, "equal keys");
        b.edit_serial = 1;
        Check(!(a == b), "an edit changes the key");
    }

    std::cout << "properties presentation checks passed\n";
    return 0;
}
