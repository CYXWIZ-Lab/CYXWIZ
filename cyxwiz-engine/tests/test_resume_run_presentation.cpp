// Train > Resume a run (TOFIX242 2.6h): the presentation model lists the
// runs of a graph's checkpoint folder that kept a resume checkpoint, one row
// a run (its newest), with where it continues and whether it is exact; a
// graph that changed since, or a Data Loader that changed the batch size or
// does not train past the checkpoint, shows CheckResumePlan's refusal. The
// graph identity ignores positions, the data a node loaded (and what a Data
// Input's Apply writes with it) and the Data Loader's run controls; an older
// checkpoint is matched by its own graph. A resumed run's restored epochs go back onto the
// Dashboard with validation on the epochs that validated.

#include "computation_truth/test_device_selection.h"
#include "../src/core/data_input_parameters.h"
#include "../src/core/executable_model.h"
#include "../src/core/graph_run_identity.h"
#include "../src/core/model_builder.h"
#include "../src/core/resume_run_presentation.h"
#include "../src/core/validated_epochs.h"
#include "../src/core/sound_gain.h"
#include "../src/core/training_checkpoint.h"
#include "../src/gui/panels/resume_run_dialog.h"
#include <imgui.h>
#include <imgui_internal.h>

#include <cyxwiz/optimizers/sgd.h>
#include <nlohmann/json.hpp>

#include <chrono>
#include <cmath>
#include <map>
#include <filesystem>
#include <iostream>
#include <limits>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_failures = 0;

void Check(bool condition, const std::string& what) {
    if (!condition) {
        ++g_failures;
        std::cout << "FAIL: " << what << std::endl;
    }
}

bool Contains(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

gui::MLNode Node(int id, gui::NodeType type, const std::string& name, std::map<std::string, std::string> parameters) {
    gui::MLNode node{};
    node.id = id;
    node.type = type;
    node.name = name;
    node.parameters = std::move(parameters);
    return node;
}

// Data Input -> Data Loader -> Dense: the graph of the checkpoints below.
std::vector<gui::MLNode> Graph(const std::string& units, const std::string& epochs, const std::string& batch) {
    return {Node(1, gui::NodeType::DataInput, "Data Input", {{"file_path", "missing.csv"}, {"dataset_name", "rows"}}),
            Node(2, gui::NodeType::DataLoader, "DataLoader", {{"epochs", epochs}, {"batch_size", batch}}),
            Node(3, gui::NodeType::Dense, "Dense", {{"units", units}})};
}

std::vector<gui::NodeLink> Links() {
    gui::NodeLink a{}, b{};
    a.id = 1, a.from_node = 1, a.from_pin = 10, a.to_node = 2, a.to_pin = 20;
    b.id = 2, b.from_node = 2, b.from_pin = 21, b.to_node = 3, b.to_pin = 30;
    return {a, b};
}

// A checkpoint of a run trained on the graph with `fingerprint`: 4 epochs
// planned, batch 8, SGD, seeded and order-exact.
void Save(const fs::path& folder, cyxwiz::CheckpointKind kind, int completed_epoch, int next_batch,
          const std::string& fingerprint, std::vector<cyxwiz::TrainingRunPlan::Loss> losses = {},
          const std::string& graph_json = {}, const std::string& measure = {}, int optimizer_steps = 0) {
    auto layers = std::make_shared<cyxwiz::SequentialModel>();
    layers->Add<cyxwiz::LinearModule>(4, 3);
    cyxwiz::SequentialExecutableModel model(layers);
    cyxwiz::SGDOptimizer optimizer(0.1, 0.9);
    cyxwiz::TrainingCheckpointState state;
    state.identity.run_id = folder.parent_path().filename().string();
    state.identity.graph_fingerprint = fingerprint;
    state.identity.graph_json = graph_json;
    auto& runtime = state.runtime;
    runtime.plan.epochs = 4;
    runtime.plan.batch_size = 8;
    runtime.plan.optimizer = "SGD";
    runtime.plan.learning_rate = 0.1;
    runtime.plan.execution_device = "arrayfire_cpu:0";
    runtime.plan.losses = std::move(losses);
    runtime.completed_epoch = completed_epoch;
    runtime.optimizer_step_count = optimizer_steps;
    runtime.model_seed = 7;
    runtime.dataloader_seed = 42;
    runtime.data_order_exact = true;
    for (int e = 0; e < completed_epoch; ++e) {
        runtime.loss_history.push_back(1.0f - 0.1f * e);
        runtime.val_loss_history.push_back(1.1f - 0.1f * e);
    }
    if (!measure.empty()) {
        runtime.measure = measure;
        for (int e = 0; e < completed_epoch; ++e) runtime.val_measure_history.push_back(6.0f + 0.5f * e);
        runtime.measure_history = runtime.val_measure_history;
        runtime.best_val_measure = 7.5f;
    }
    // A resume checkpoint names the run's best (a resume adopts it).
    if (kind == cyxwiz::CheckpointKind::Resume) runtime.best = cyxwiz::TrainingBestRecord{"best-0002", "id", "", 2, 0.9f};
    if (next_batch > 0) {
        cyxwiz::TrainingEpochProgress progress;
        progress.epoch = completed_epoch + 1;
        progress.next_batch = next_batch;
        runtime.in_epoch = progress;
    }
    std::string error;
    Check(cyxwiz::SaveTrainingCheckpoint(folder, kind, model, optimizer, state, error),
          folder.filename().string() + " saves: " + error);
}

// A JSON Lines SFT graph as its file holds it: Data Input -> Text Tokenizer
// -> Data Split -> Data Loader.
std::vector<gui::MLNode> JsonLinesGraph() {
    return {Node(1, gui::NodeType::DataInput, "SFT rows (JSON Lines)",
                 {{"configured", "true"},
                  {"dataset_name", "scout-sft-v2"},
                  {"file_category", "tabular"},
                  {"file_path", "/data/sft/mix_v2.jsonl"},
                  {"file_type", "json"},
                  {"json_lines", "true"},
                  {"json_path", ""},
                  {"source_type", "file"},
                  {"archive_member", ""},
                  {"text_column", "prompt_text"},
                  {"label_column", ""},
                  {"sentence_id_column", "document_id"},
                  {"token_column", "token_ids"}}),
            Node(3, gui::NodeType::TextTokenizer, "Byte BPE", {{"tokenizer_type", "3"}, {"max_length", "1536"}}),
            Node(4, gui::NodeType::DataSplit, "Split 90/5/5", {{"seed", "42"}, {"train_ratio", "0.9"}}),
            Node(5, gui::NodeType::DataLoader, "Causal LM loader",
                 {{"epochs", "2"}, {"batch_size", "1"}, {"max_sequence_length", "1536"}})};
}

// The same graph after the Engine opened it and Train loaded its data: what
// the checkpoint of the run kept (graph.cyxgraph), key for key.
std::vector<gui::MLNode> JsonLinesGraphAfterLoad() {
    auto nodes = JsonLinesGraph();
    auto& input = nodes[0].parameters;
    for (const auto& [key, value] : std::map<std::string, std::string>{{"audio_filename_col", ""},
                                                                       {"audio_group_col", ""},
                                                                       {"audio_label_col", ""},
                                                                       {"audio_labels_csv", ""},
                                                                       {"audio_layout", "0"},
                                                                       {"audit_errors", "0"},
                                                                       {"audit_warnings", "1"},
                                                                       {"data_boundary_pin_contract", "dataset.v2"},
                                                                       {"data_loaded", "true"},
                                                                       {"dataset_name", "mix_v2"},
                                                                       {"decimal_point", "."},
                                                                       {"delimiter", ","},
                                                                       {"folder_path", ""},
                                                                       {"force_disk_backed", "false"},
                                                                       {"has_header", "true"},
                                                                       {"json_lines", "false"},
                                                                       {"loaded_cols", "6"},
                                                                       {"loaded_rows", "6597"},
                                                                       {"max_rows", "0"},
                                                                       {"memory_bytes", "5189997"},
                                                                       {"missing_value_tokens", "na"},
                                                                       {"quote_char", "\""},
                                                                       {"selected_columns", "[]"},
                                                                       {"skip_rows", "0"}})
        input[key] = value;
    input.erase("text_column");
    nodes[2].parameters["data_boundary_pin_contract"] = "dataset.v2";
    nodes[3].parameters["data_boundary_pin_contract"] = "dataset.v2";
    return nodes;
}

// A graph.cyxgraph of `nodes` and `links`, as the Engine writes one.
std::string GraphJson(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links) {
    nlohmann::json document = {{"version", "1.0"}, {"nodes", nlohmann::json::array()}, {"links", nlohmann::json::array()}};
    for (const auto& node : nodes)
        document["nodes"].push_back({{"id", node.id}, {"type", static_cast<int>(node.type)}, {"name", node.name},
                                     {"description", ""}, {"parameters", node.parameters}, {"pos_x", 0.0},
                                     {"pos_y", 0.0}});
    for (const auto& link : links)
        document["links"].push_back({{"id", link.id}, {"from_node", link.from_node}, {"from_pin", link.from_pin},
                                     {"to_node", link.to_node}, {"to_pin", link.to_pin},
                                     {"link_type", static_cast<int>(link.type)}});
    return document.dump(4);
}

// Exercise a real ImGui frame without a display. Both rows have the
// same run label. Their paths, details and eligibility differ.
void CheckDialogSelection() {
    ImGui::CreateContext();
    auto& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.DisplaySize = ImVec2(1100, 720);
    io.DeltaTime = 1.0f / 60.0f;
    unsigned char* pixels = nullptr;
    int width = 0, height = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);

    cyxwiz::ResumeRunDialog dialog;
    cyxwiz::ResumeRunList runs;
    runs.heading = "Checkpoints";
    for (int i = 0; i < 2; ++i) {
        auto& row = runs.rows.emplace_back();
        row.run = "same-run";
        row.path = i ? "second" : "first";
        row.can_resume = i == 0;
        row.line = i ? "SECOND DETAILS" : "FIRST DETAILS";
        if (i) row.status_tooltip = "Changed graph";
    }
    dialog.Open(std::move(runs));
    fs::path resumed;
    dialog.SetOnResume([&](const fs::path& path) { resumed = path; });
    auto frame = [&] {
        ImGui::NewFrame();
        ImGui::LogToBuffer();
        dialog.Render();
        std::string log = ImGui::GetCurrentContext()->LogBuffer.c_str();
        ImGui::LogFinish();
        ImGui::Render();
        return log;
    };
    frame();
    Check(Contains(frame(), "FIRST DETAILS"), "the first resumable checkpoint is selected");
    auto& tables = ImGui::GetCurrentContext()->Tables;
    if (tables.GetAliveCount() == 1) {
        const ImGuiTable& table = *tables.GetByIndex(0);
        const ImVec2 point(table.InnerRect.Min.x + 25.0f, table.RowPosY2 - ImGui::GetTextLineHeight() / 2);
        io.AddMousePosEvent(point.x, point.y);
        frame();
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
        frame();
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
        const auto click = frame();
        Check(Contains(click, "SECOND DETAILS") && !Contains(click, "FIRST DETAILS"),
              "the click frame displays the newly selected checkpoint");
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
        frame();
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
        Check(Contains(frame(), "SECOND DETAILS") && resumed.empty(), "double-click cannot resume a blocked row");
    } else {
        Check(false, "expected the resume table");
    }
    ImGui::DestroyContext();
}

}  // namespace

int main() {
    if (!cyxwiz::test::SelectTestDeviceFromEnvironment()) return 1;  // CYXWIZ_TEST_ARRAYFIRE_BACKEND, else the default device
    const fs::path work = fs::temp_directory_path() / "cyxwiz_resume_run_presentation";
    fs::remove_all(work);
    fs::create_directories(work);

    const auto links = Links();
    const std::string graph_a = cyxwiz::TrainingGraphFingerprint(Graph("3", "4", "8"), links);
    const std::string graph_b = cyxwiz::TrainingGraphFingerprint(Graph("5", "4", "8"), links);

    // The graph identity.
    {
        Check(!graph_a.empty() && graph_a != graph_b, "another layer width is another graph");
        Check(cyxwiz::TrainingGraphFingerprint(Graph("3", "9", "32"), links) == graph_a,
              "the Data Loader's epochs and batch size are not the graph (the plan check names them)");
        auto loaded = Graph("3", "4", "8");
        loaded[0].parameters["data_loaded"] = "true";
        loaded[0].parameters["loaded_rows"] = "1000";
        loaded[1].parameters["keep_resume_checkpoints"] = "3";
        loaded[1].parameters["resume_checkpoint_every_minutes"] = "5";
        loaded[2].description = "units=3";
        Check(cyxwiz::TrainingGraphFingerprint(loaded, links) == graph_a,
              "the data a node loaded, a description and the checkpoint settings are not the graph");
        auto downloaded = Graph("3", "4", "8"), other_file = downloaded, elsewhere = downloaded;
        for (const char* key : cyxwiz::data_input_origin::kKeys) {
            downloaded[0].parameters[key] = "example";
            elsewhere[1].parameters[key] = "example";
        }
        other_file[0].parameters = downloaded[0].parameters;
        other_file[0].parameters["file_path"] = "other.csv";
        Check(cyxwiz::TrainingGraphFingerprint(downloaded, links) == graph_a &&
                  cyxwiz::TrainingGraphFingerprint(other_file, links) != graph_a &&
                  cyxwiz::TrainingGraphFingerprint(elsewhere, links) != graph_a,
              "where a Data Input's file was downloaded from is not the graph; another file is, and so is another "
              "node's setting of that name");
        const auto kept = cyxwiz::WithoutSessionState(nlohmann::json::parse(GraphJson(downloaded, links)));
        Check(Contains(kept.dump(), cyxwiz::data_input_origin::kProviderKey), "it is saved with the graph all the same");
        auto head = Graph("3", "4", "8"), whole = head;
        head[0].parameters["audio_clip_mode"] = "head";
        whole[0].parameters["audio_clip_mode"] = "whole";
        Check(cyxwiz::TrainingGraphFingerprint(head, links) == graph_a &&
                  cyxwiz::TrainingGraphFingerprint(whole, links) != graph_a,
              "an audio clip mode at its default is the graph without it; another clip mode is another graph");
        auto ungrouped = Graph("3", "4", "8"), grouped = ungrouped;
        ungrouped[0].parameters["audio_group_col"] = "";
        grouped[0].parameters["audio_group_col"] = "speaker";
        Check(cyxwiz::TrainingGraphFingerprint(ungrouped, links) == graph_a &&
                  cyxwiz::TrainingGraphFingerprint(grouped, links) != graph_a,
              "no group column is the graph saved before the setting; a group column is another graph");
        auto mel_counted = Graph("3", "4", "8"), other_counted = mel_counted, ms_counted = mel_counted;
        mel_counted[0].parameters["audio_durations_unit"] = "mel_frames";
        mel_counted[0].parameters["audio_durations_hop"] = "";
        mel_counted[0].parameters["audio_durations_rate"] = "";
        other_counted[0].parameters = mel_counted[0].parameters;
        other_counted[0].parameters["audio_durations_unit"] = "frames";
        other_counted[0].parameters["audio_durations_hop"] = "256";
        other_counted[0].parameters["audio_durations_rate"] = "22050";
        auto other_hop = other_counted;
        other_hop[0].parameters["audio_durations_hop"] = "300";
        ms_counted[0].parameters["audio_durations_unit"] = "milliseconds";
        Check(cyxwiz::TrainingGraphFingerprint(mel_counted, links) == graph_a &&
                  cyxwiz::TrainingGraphFingerprint(other_counted, links) != graph_a &&
                  cyxwiz::TrainingGraphFingerprint(ms_counted, links) != graph_a &&
                  cyxwiz::TrainingGraphFingerprint(other_hop, links) != cyxwiz::TrainingGraphFingerprint(other_counted, links),
              "durations in Mel frames are the graph saved before the setting; another unit or hop is another graph");
        auto speaking = Graph("3", "4", "8");
        gui::MLNode sound;
        sound.id = 900;
        sound.type = gui::NodeType::MelToAudio;
        sound.name = "Speech";
        sound.parameters["momentum"] = "0.99";
        speaking.push_back(sound);
        auto to_sound = links;
        to_sound.push_back({900, links.back().from_node, links.back().from_pin, sound.id, 9000});
        const std::string with_sound = cyxwiz::TrainingGraphFingerprint(speaking, to_sound);
        speaking.back().parameters["momentum"] = "0.5";
        speaking.back().name = "Another name";
        Check(with_sound == graph_a && cyxwiz::TrainingGraphFingerprint(speaking, to_sound) == graph_a,
              "a Mel to Audio node, its wire and its settings are not the graph a run trains");
        auto reordered = Graph("3", "4", "8");
        std::swap(reordered[0], reordered[2]);
        auto reversed_links = links;
        std::swap(reversed_links[0], reversed_links[1]);
        Check(cyxwiz::TrainingGraphFingerprint(reordered, reversed_links) == graph_a,
              "the order nodes and links are held in is not the graph");
        // A JSON Lines graph as opened from its file and after Train loaded
        // its data: one graph. A real change is still another graph.
        std::vector<gui::NodeLink> sft_links(3);
        for (int i = 0; i < 3; ++i) {
            const int from[] = {1, 3, 4}, to[] = {3, 4, 5};
            sft_links[i].id = i + 1, sft_links[i].from_node = from[i], sft_links[i].from_pin = 100 + i;
            sft_links[i].to_node = to[i], sft_links[i].to_pin = 200 + i;
        }
        const std::string sft = cyxwiz::TrainingGraphFingerprint(JsonLinesGraph(), sft_links);
        Check(cyxwiz::TrainingGraphFingerprint(JsonLinesGraphAfterLoad(), sft_links) == sft,
              "a Data Input's loaded data (registry name, defaults filled in, another kind's text column, "
              "json_lines on a .jsonl file, the boundary contract) is not the graph");
        Check(cyxwiz::EarlierTrainingGraphFingerprint(JsonLinesGraphAfterLoad(), sft_links) !=
                  cyxwiz::EarlierTrainingGraphFingerprint(JsonLinesGraph(), sft_links),
              "the earlier rule counted them (the checkpoints it made are matched by their own graph)");
        const auto differs = [&](const char* what, auto change) {
            auto changed = JsonLinesGraphAfterLoad();
            change(changed);
            Check(cyxwiz::TrainingGraphFingerprint(changed, sft_links) != sft, what);
        };
        differs("another data file is another graph",
                [](auto& g) { g[0].parameters["file_path"] = "/data/sft/mix_v3.jsonl"; });
        differs("another tokenizer setting is another graph",
                [](auto& g) { g[1].parameters["max_length"] = "1024"; });
        differs("another token column is another graph",
                [](auto& g) { g[0].parameters["token_column"] = "ids"; });
        differs("another sequence length is another graph",
                [](auto& g) { g[3].parameters["max_sequence_length"] = "2048"; });
        differs("a label column is another graph", [](auto& g) { g[0].parameters["label_column"] = "split"; });
        differs("a type chosen for a column is another graph",
                [](auto& g) { g[0].parameters["column_types"] = "{\"split\":\"category\"}"; });
        auto no_types = JsonLinesGraph();
        no_types[0].parameters["column_types"] = "";
        Check(cyxwiz::TrainingGraphFingerprint(no_types, sft_links) == sft, "no type chosen is the graph of before");
        differs("rows skipped in a CSV file are another graph", [](auto& g) {
            g[0].parameters["file_type"] = "csv";
            g[0].parameters["file_path"] = "/data/sft/mix_v2.csv";
            g[0].parameters["skip_rows"] = "2";
        });
        differs("json_lines on a .json file is another graph", [](auto& g) {
            g[0].parameters["file_path"] = "/data/sft/mix_v2.json";
            g[0].parameters["json_lines"] = "true";
        });
        differs("a text column on a text Data Input is another graph", [](auto& g) {
            g[0].parameters["file_category"] = "text";
            g[0].parameters["text_column"] = "response_text";
        });
        const auto identity = cyxwiz::GraphRunIdentity("{}", Graph("3", "4", "8"), links, work.string());
        Check(identity.graph_fingerprint == graph_a && Contains(identity.dataset_manifest_json, "missing.csv") &&
                  Contains(identity.dataset_manifest_json, "\"rows\""),
              "the run's identity names the graph and each Data Input's file under the project");
    }

    // The Data Loader's own settings: at rest, and those that only say how
    // long a run trains or how it is judged, leave the graph what it was.
    {
        const auto with = [&](std::map<std::string, std::string> settings) {
            auto nodes = Graph("3", "4", "8");
            nodes[1].parameters.merge(settings);
            return cyxwiz::TrainingGraphFingerprint(nodes, links);
        };
        Check(with({{"rows_to_use", "all"}, {"rows_share", "0.3"}, {"similar_lengths", "false"}, {"views_per_row", "1"}, {"batches_per_epoch", "0"},
                    {"stop_after_steps", "0"}, {"weight_column", ""}}) == graph_a,
              "settings at rest leave a graph saved without them the same");
        Check(with({{"stop_after_steps", "500"}, {"stop_after_minutes", "30"}, {"validation_batch_size", "64"}}) == graph_a,
              "limits and the validation batch size are not the graph's");
        for (const auto& [key, value] : std::map<std::string, std::string>{{"views_per_row", "2"},
                                                                           {"weight_column", "w"},
                                                                           {"rows_per_class", "4"},
                                                                           {"similar_lengths", "true"},
                                                                           {"batches_per_epoch", "10"}})
            Check(with({{key, value}}) != graph_a, key + " changes what the run learns");
    }

    const fs::path folder = work / "checkpoints";
    // A run that kept its best at epoch 2 and a resume checkpoint after
    // epoch 3.
    Save(folder / "train-1" / "best-0002", cyxwiz::CheckpointKind::Best, 2, 0, graph_a);
    Save(folder / "train-1" / cyxwiz::TrainingResumeCheckpointName(4, 0), cyxwiz::CheckpointKind::Resume, 3, 0, graph_a);

    cyxwiz::ResumeRunRequest now;
    now.graph_fingerprint = graph_a;
    now.epochs = 6;
    now.batch_size = 8;
    {
        const auto list = cyxwiz::BuildResumeRunList(folder, now);
        Check(list.rows.size() == 1, "a run folder with best-0002 and resume-0004-0000000 lists one row (got " +
                                         std::to_string(list.rows.size()) + ")");
        if (!list.rows.empty()) {
            const auto& row = list.rows.front();
            Check(row.run == "train-1" && row.checkpoint == "resume-0004-0000000",
                  "the row is the run's resume checkpoint (" + row.run + " " + row.checkpoint + ")");
            Check(row.completed_epoch == 3 && row.continues_at == "start of epoch 4",
                  "the row continues at the start of epoch 4 (" + row.continues_at + ")");
            Check(row.can_resume && row.refusal.empty(), "the same graph resumes it (" + row.refusal + ")");
            Check(row.exact && row.status == "Exact", "a seeded, order-exact run resumes exactly (" + row.status + ")");
            Check(Contains(row.note, "6 epochs") && Contains(row.line, "trains to epoch 6"),
                  "more epochs continue with a note (" + row.line + ")");
            Check(!row.saved.empty(), "the row says when it was saved");
            bool best_named = false;
            for (const auto& [label, value] : row.details) best_named = best_named || Contains(value, "best-0002");
            Check(best_named, "Details name the run's best so far");
        }
    }

    for (const std::string bad : {"8rows", "-8", "0", "4294967304", "8.5"}) {
        const auto request = cyxwiz::ResumeRequestFromGraph(Graph("3", "6", bad), links);
        const auto list = cyxwiz::BuildResumeRunList(folder, request);
        Check(list.rows.size() == 1 && !list.rows.front().can_resume && Contains(list.rows.front().refusal, "batch_size"),
              "refuse invalid Data Loader batch size " + bad);
    }
    CheckDialogSelection();

    // A run judged by its own measure says how good its best was by it.
    {
        const fs::path judged = work / "judged";
        Save(judged / "train-1" / cyxwiz::TrainingResumeCheckpointName(4, 0), cyxwiz::CheckpointKind::Resume, 3, 0, graph_a,
             {}, {}, cyxwiz::kSiSdrGainKey);
        const auto list = cyxwiz::BuildResumeRunList(judged, now);
        std::string best, last_gain, last_loss;
        if (!list.rows.empty())
            for (const auto& [label, value] : list.rows.front().details) {
                if (label == "Best so far") best = value;
                if (label == "Last validation SI-SDR gain") last_gain = value;
                if (label == "Last validation loss") last_loss = value;
            }
        Check(best == "best-0002 (validation SI-SDR gain +7.5 dB)",
              "the best is judged by the run's measure (" + best + ")");
        Check(last_gain == "+7.0 dB" && !last_loss.empty(),
              "the last epoch has both its measure and its loss (" + last_gain + ", " + last_loss + ")");
    }

    // The graph changed since: the refusal is the executor's own words.
    {
        cyxwiz::ResumeRunRequest changed = now;
        changed.graph_fingerprint = graph_b;
        const auto list = cyxwiz::BuildResumeRunList(folder, changed);
        Check(list.rows.size() == 1 && !list.rows.front().can_resume &&
                  list.rows.front().refusal == "the checkpoint belongs to a different graph" &&
                  list.rows.front().status == "Can't resume" &&
                  Contains(list.rows.front().line, "the checkpoint belongs to a different graph") &&
                  Contains(list.rows.front().status_tooltip, "The checkpoint belongs to a different graph."),
              "Resume of a changed graph shows the refusal text (" +
                  (list.rows.empty() ? std::string("no row") : list.rows.front().refusal) + ")");
    }
    // A run with two losses, and the graph's second loss weighted 0.2 since
    // (251.15): the weight is named, not "a different graph".
    {
        const fs::path two = work / "two_losses";
        auto saved_graph = Graph("3", "4", "8");
        saved_graph.push_back(Node(9, gui::NodeType::MSELoss, "MSE", {{"loss_weight", "1"}}));
        saved_graph.push_back(Node(12, gui::NodeType::L1Loss, "L1", {{"loss_weight", "0.1"}}));
        const auto saved_request = cyxwiz::ResumeRequestFromGraph(saved_graph, links);
        Check(saved_request.loss_weights.size() == 2 && saved_request.loss_weights.at(12) == 0.1f &&
                  saved_request.loss_weights.at(9) == 1.0f,
              "the request holds every loss's weight by its node");
        Save(two / "train-1" / cyxwiz::TrainingResumeCheckpointName(4, 0), cyxwiz::CheckpointKind::Resume, 3, 0,
             saved_request.graph_fingerprint,
             {{9, "MSE", "MSELoss", {{"loss_weight", "1"}}, 1.0},
              {12, "L1", "L1Loss", {{"loss_weight", "0.1"}}, static_cast<double>(0.1f)}});
        Save(two / "train-1" / "best-0002", cyxwiz::CheckpointKind::Best, 2, 0, saved_request.graph_fingerprint);
        Check(cyxwiz::BuildResumeRunList(two, saved_request).rows.size() == 1 &&
                  cyxwiz::BuildResumeRunList(two, saved_request).rows.front().refusal.empty(),
              "the same two losses resume");
        auto heavier = saved_graph;
        heavier.back().parameters["loss_weight"] = "0.2";
        const auto list = cyxwiz::BuildResumeRunList(two, cyxwiz::ResumeRequestFromGraph(heavier, links));
        Check(list.rows.size() == 1 && !list.rows.front().can_resume &&
                  list.rows.front().refusal == "the loss 'L1' has weight 0.2; the checkpoint's run trained with 0.1",
              "a changed weight is named (" + (list.rows.empty() ? std::string("no row") : list.rows.front().refusal) +
                  ")");
    }
    // A checkpoint saved before Apply's settings stopped counting: its
    // manifest holds the earlier fingerprint of the graph after its data
    // loaded. The graph opened from its file resumes it; another graph does
    // not, nor a manifest fingerprint that is not its own graph's.
    {
        std::vector<gui::NodeLink> sft_links(1);
        sft_links[0].id = 1, sft_links[0].from_node = 1, sft_links[0].from_pin = 100, sft_links[0].to_node = 5,
        sft_links[0].to_pin = 200;
        const auto trained = JsonLinesGraphAfterLoad();
        const fs::path older = work / "older";
        Save(older / "train-1" / cyxwiz::TrainingResumeCheckpointName(1, 0), cyxwiz::CheckpointKind::Resume, 0, 0,
             cyxwiz::EarlierTrainingGraphFingerprint(trained, sft_links), {}, GraphJson(trained, sft_links));
        auto opened = cyxwiz::ResumeRequestFromGraph(JsonLinesGraph(), sft_links);
        opened.batch_size = 8;  // the checkpoints' (Save)
        const auto list = cyxwiz::BuildResumeRunList(older, opened);
        Check(list.rows.size() == 1 && list.rows.front().can_resume,
              "an older checkpoint resumes from the unchanged graph file (" +
                  (list.rows.empty() ? std::string("no row") : list.rows.front().refusal) + ")");
        std::string error;
        const auto view = cyxwiz::OpenCheckpoint(older / "train-1" / cyxwiz::TrainingResumeCheckpointName(1, 0), error);
        Check(view && view->Identity().graph_fingerprint == opened.graph_fingerprint,
              "the executor's check compares the same fingerprint (" + error + ")");
        auto other = JsonLinesGraph();
        other[0].parameters["file_path"] = "/data/sft/mix_v3.jsonl";
        auto other_request = cyxwiz::ResumeRequestFromGraph(other, sft_links);
        other_request.batch_size = 8;
        const auto changed = cyxwiz::BuildResumeRunList(older, other_request);
        Check(changed.rows.size() == 1 && changed.rows.front().refusal == "the checkpoint belongs to a different graph",
              "an older checkpoint still refuses another data file");
        const fs::path forged = work / "forged";
        Save(forged / "train-1" / cyxwiz::TrainingResumeCheckpointName(1, 0), cyxwiz::CheckpointKind::Resume, 0, 0,
             cyxwiz::EarlierTrainingGraphFingerprint(other, sft_links), {}, GraphJson(trained, sft_links));
        const auto mismatched = cyxwiz::BuildResumeRunList(forged, opened);
        Check(mismatched.rows.size() == 1 && !mismatched.rows.front().can_resume,
              "a manifest fingerprint that is not its own graph's is compared as recorded");
    }
    // A checkpoint saved before a node type gained inputs (an Audio
    // Augmentation's Noise and Rooms): every pin id after them moved. The
    // unchanged graph resumes it; one with a link at another input does not.
    {
        const auto graph = [](std::vector<int> inputs, int first_after) {
            std::vector<gui::MLNode> nodes(3);
            const gui::NodeType types[] = {gui::NodeType::DataInput, gui::NodeType::AudioAugmentation,
                                           gui::NodeType::Dense};
            for (int i = 0; i < 3; ++i) nodes[i].id = i + 1, nodes[i].type = types[i], nodes[i].name = "n" + std::to_string(i);
            nodes[0].parameters["dataset_name"] = "voices";  // counted by the oldest rule only
            const auto pin = [](int id) { gui::NodePin p; p.id = id; return p; };
            nodes[0].outputs = {pin(1)};
            for (const int id : inputs) nodes[1].inputs.push_back(pin(id));
            nodes[1].outputs = {pin(first_after)};
            nodes[2].inputs = {pin(first_after + 1)};
            return nodes;
        };
        const auto wires = [](int into, int out) {
            std::vector<gui::NodeLink> links(2);
            links[0].id = 1, links[0].from_node = 1, links[0].from_pin = 1, links[0].to_node = 2, links[0].to_pin = into;
            links[1].id = 2, links[1].from_node = 2, links[1].from_pin = out, links[1].to_node = 3, links[1].to_pin = out + 1;
            return links;
        };
        const auto trained = graph({2}, 3);
        auto without_pins = trained;  // counts the ids, as the rule before did
        for (auto& node : without_pins) node.inputs.clear(), node.outputs.clear();
        auto document = nlohmann::json::parse(GraphJson(trained, wires(2, 3)));
        for (auto& link : document["links"]) link["from_pin_index"] = 0, link["to_pin_index"] = 0;
        int run = 0;
        for (const std::string& recorded :
             {cyxwiz::TrainingGraphFingerprint(without_pins, wires(2, 3)),
              cyxwiz::EarlierTrainingGraphFingerprint(trained, wires(2, 3))}) {
            const fs::path before = work / ("fewer-inputs-" + std::to_string(run++));
            Save(before / "train-1" / cyxwiz::TrainingResumeCheckpointName(1, 0), cyxwiz::CheckpointKind::Resume, 0, 0,
                 recorded, {}, document.dump(4));
            auto opened = cyxwiz::ResumeRequestFromGraph(graph({2, 3, 4}, 5), wires(2, 5));
            opened.batch_size = 8;  // the checkpoints' (Save)
            Check(opened.graph_fingerprint != recorded, "the ids moved, so the recorded fingerprint is another");
            const auto list = cyxwiz::BuildResumeRunList(before, opened);
            Check(list.rows.size() == 1 && list.rows.front().can_resume,
                  "a graph whose node type gained inputs resumes its older checkpoint (" +
                      (list.rows.empty() ? std::string("no row") : list.rows.front().refusal) + ")");
            auto rewired = cyxwiz::ResumeRequestFromGraph(graph({2, 3, 4}, 5), wires(3, 5));
            rewired.batch_size = 8;
            const auto other = cyxwiz::BuildResumeRunList(before, rewired);
            Check(other.rows.size() == 1 && other.rows.front().refusal == "the checkpoint belongs to a different graph",
                  "a link at another input is another graph");
        }
    }
    // Another batch size; fewer epochs than the checkpoint's.
    {
        cyxwiz::ResumeRunRequest batch = now;
        batch.batch_size = 16;
        const auto list = cyxwiz::BuildResumeRunList(folder, batch);
        Check(list.rows.size() == 1 && Contains(list.rows.front().refusal, "the batch size is 16"),
              "another batch size refuses it, naming it");
        cyxwiz::ResumeRunRequest done = now;
        done.epochs = 3;
        const auto finished = cyxwiz::BuildResumeRunList(folder, done);
        Check(finished.rows.size() == 1 && Contains(finished.rows.front().refusal, "raise Epochs"),
              "a Data Loader that does not train past the checkpoint refuses it");
    }
    // The Data Loader's Stop after: a run past the limit is complete, a
    // larger limit goes on.
    {
        cyxwiz::ResumeRunRequest limited = now;
        limited.loader.stop_after_steps = 20;
        const fs::path stopped = work / "stopped_by_steps";
        Save(stopped / "train-1" / cyxwiz::TrainingResumeCheckpointName(4, 0), cyxwiz::CheckpointKind::Resume, 3, 0,
             graph_a, {}, {}, {}, 20);
        const auto same = cyxwiz::BuildResumeRunList(stopped, limited);
        Check(same.rows.size() == 1 && !same.rows.front().can_resume &&
                  Contains(same.rows.front().refusal, "the run is complete") &&
                  Contains(same.rows.front().refusal, "raise it to continue the run"),
              "the same Stop after steps says the run is complete (" +
                  (same.rows.empty() ? std::string("no row") : same.rows.front().refusal) + ")");
        limited.loader.stop_after_steps = 21;
        const auto more = cyxwiz::BuildResumeRunList(stopped, limited);
        Check(more.rows.size() == 1 && more.rows.front().can_resume,
              "one step more goes on (" + (more.rows.empty() ? std::string("no row") : more.rows.front().refusal) + ")");
        limited.loader.stop_after_steps = 0;
        limited.loader.stop_after_minutes = 1;
        const auto minutes = cyxwiz::BuildResumeRunList(stopped, limited);
        Check(minutes.rows.size() == 1 && minutes.rows.front().can_resume,
              "a checkpoint that holds no minutes counts them from the resume");
    }
    // A second run stopped inside epoch 3: listed first (newest).
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        Save(folder / "train-2" / cyxwiz::TrainingResumeCheckpointName(3, 412), cyxwiz::CheckpointKind::Resume, 2, 412,
             graph_a);
        const auto list = cyxwiz::BuildResumeRunList(folder, now);
        Check(list.rows.size() == 2 && list.rows.front().run == "train-2" &&
                  list.rows.front().continues_at == "epoch 3, after batch 412",
              "a checkpoint inside an epoch continues after its batch, newest first");
    }
    // Keep resume checkpoints 2: a run's older kept checkpoint is a row of
    // its own, after its newest.
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        Save(folder / "train-3" / cyxwiz::TrainingResumeCheckpointName(2, 0), cyxwiz::CheckpointKind::Resume, 1, 0,
             graph_a);
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        Save(folder / "train-3" / cyxwiz::TrainingResumeCheckpointName(3, 0), cyxwiz::CheckpointKind::Resume, 2, 0,
             graph_a);
        const auto list = cyxwiz::BuildResumeRunList(folder, now);
        std::vector<std::string> kept;
        for (const auto& row : list.rows)
            if (row.run == "train-3") kept.push_back(row.checkpoint);
        Check(list.rows.size() == 4 && kept.size() == 2 && kept[0] == "resume-0003-0000000" &&
                  kept[1] == "resume-0002-0000000" && list.rows.front().checkpoint == "resume-0003-0000000",
              "a run that keeps two resume checkpoints lists both, newest first (" + std::to_string(list.rows.size()) +
                  " rows)");
    }
    // No checkpoint folder.
    {
        const auto list = cyxwiz::BuildResumeRunList(work / "none", now);
        Check(list.rows.empty() && Contains(list.empty_text, "Keep resume checkpoints"),
              "an empty folder lists no row and says how a run keeps one");
        // Resume's reason: no run, not "Pick a run first."
        Check(cyxwiz::ResumeRunBlockedReason(list, nullptr, "") == "No run to resume.",
              "with no run, Resume says there is none to resume");
    }
    // Resume (button and double-click) is refused while anything trains, and
    // for a row this graph cannot continue.
    {
        const auto list = cyxwiz::BuildResumeRunList(folder, now);
        const cyxwiz::ResumeRunRow* resumable = nullptr;
        for (const auto& row : list.rows)
            if (row.can_resume && !resumable) resumable = &row;
        Check(resumable && cyxwiz::ResumeRunBlockedReason(list, resumable, "").empty(),
              "a resumable row resumes when nothing trains");
        Check(resumable && cyxwiz::ResumeRunBlockedReason(list, resumable, "A PPO run is training. Stop it first.") ==
                               "A PPO run is training. Stop it first.",
              "a busy Engine refuses Resume with its reason");
        Check(cyxwiz::ResumeRunBlockedReason(list, nullptr, "") == "Pick a run first.",
              "rows but none picked: pick one first");
        cyxwiz::ResumeRunRow refused;
        refused.can_resume = false;
        refused.status_tooltip = "the batch size is 16";
        Check(cyxwiz::ResumeRunBlockedReason(list, &refused, "") == "the batch size is 16",
              "a row this graph cannot continue gives its own reason");
    }
    // The epochs of a validation series, and what an older checkpoint's were:
    // every third one and the last.
    {
        using Epochs = std::vector<int>;
        const Epochs kept{3, 6, 10, 12};
        Check(cyxwiz::ValidatedEpochOf(kept, 4, 0) == 3 && cyxwiz::ValidatedEpochOf(kept, 4, 3) == 12, "a value per validation");
        Check(cyxwiz::ValidatedEpochOf(kept, 2, 0) == 10 && cyxwiz::ValidatedEpochOf(kept, 2, 1) == 12,
              "a shorter series holds the latest");
        Check(cyxwiz::ValidatedEpochOf(kept, 5, 4) == 0 && cyxwiz::ValidatedEpochOf(kept, 4, 4) == 0 &&
                  cyxwiz::ValidatedEpochOf({}, 1, 0) == 0,
              "not known");
        Check(cyxwiz::GuessValidatedEpochs(4, 3, 10) == Epochs{3, 6, 9, 10}, "a run of 10 epochs");
        Check(cyxwiz::GuessValidatedEpochs(3, 3, 10) == Epochs{3, 6, 9}, "one that was stopped at 10 of more");
        Check(cyxwiz::GuessValidatedEpochs(4, 3, 4) == Epochs{1, 2, 3, 4}, "a value for every epoch, whatever the setting");
        Check(cyxwiz::GuessValidatedEpochs(2, 1, 4) == Epochs{3, 4}, "validated only later");
        Check(cyxwiz::GuessValidatedEpochs(2, 0, 2) == Epochs{1, 2} && cyxwiz::GuessValidatedEpochs(0, 1, 0).empty(),
              "every epoch, and none");
    }
    // The Dashboard's restored epochs: validation every 2nd epoch.
    {
        cyxwiz::TrainingResumeRuntime restored;
        restored.completed_epoch = 4;
        restored.validated_epochs = {2, 4};
        restored.loss_history = {1.0f, 0.8f, 0.6f, 0.5f};
        restored.accuracy_history = {0.5f, 0.6f, 0.7f, 0.8f};
        restored.val_loss_history = {0.9f, 0.55f};
        restored.val_accuracy_history = {0.65f, 0.75f};
        const auto epochs = cyxwiz::ResumedEpochs(restored);
        Check(epochs.size() == 4 && !epochs[0].val_loss && epochs[1].val_loss &&
                  std::abs(*epochs[1].val_loss - 0.9) < 1e-6 && !epochs[2].val_loss && epochs[3].val_loss &&
                  std::abs(*epochs[3].val_loss - 0.55) < 1e-6 &&
                  std::abs(epochs[3].train_accuracy - 0.8) < 1e-6,
              "the restored epochs draw validation on the epochs that validated");
        cyxwiz::TrainingResumeRuntime ended = restored;
        ended.validated_epochs = {3, 4};
        const auto last = cyxwiz::ResumedEpochs(ended);
        Check(last.size() == 4 && last[2].val_loss && last[3].val_loss && std::abs(*last[3].val_loss - 0.55) < 1e-6 &&
                  !last[1].val_loss,
              "and on the last one of a run that ended between two of them");
        // Resumed with another Validate every, twice: no setting gives these.
        ended.validated_epochs = {1, 4};
        const auto uneven = cyxwiz::ResumedEpochs(ended);
        Check(uneven[0].val_loss && !uneven[1].val_loss && !uneven[2].val_loss && uneven[3].val_loss, "and on any other");
        restored.validated_epochs = {1, 2, 3, 4};
        restored.val_loss_history = {0.9f, 0.7f, 0.6f, 0.55f};
        const auto every = cyxwiz::ResumedEpochs(restored);
        Check(every.size() == 4 && every[0].val_loss && std::abs(*every[0].val_loss - 0.9) < 1e-6,
              "every epoch validated: one each");
        Check(!every[0].train_measure && !every[0].val_measure, "no measure for a run without one");
        {
            // A run with its own measure (SI-SDR gain, below 0 as well): the
            // values of the epochs that had one, a loss below 0 included.
            cyxwiz::TrainingResumeRuntime measured = restored;
            const float none = std::numeric_limits<float>::quiet_NaN();
            measured.validated_epochs = {2, 4};
            measured.val_loss_history = {-4.0f, -8.0f};
            measured.measure = "si_sdr_gain";
            measured.measure_history = {-1.5f, none, 3.0f, 4.5f};
            measured.val_measure_history = {-0.5f, 4.0f};
            const auto rows = cyxwiz::ResumedEpochs(measured);
            Check(rows.size() == 4 && rows[1].val_loss && *rows[1].val_loss == -4.0 && rows[0].train_measure &&
                      *rows[0].train_measure == -1.5 && !rows[1].train_measure && rows[1].val_measure &&
                      *rows[1].val_measure == -0.5 && !rows[2].val_measure && *rows[3].val_measure == 4.0,
                  "the restored epochs draw the measure on the epochs that had one, below 0 included");
        }
        Check(every[0].train_losses.empty() && every[0].val_losses.empty(), "one loss: no values per loss");
        // A graph with two losses (TOFIX251 251.15): each loss's earlier
        // epochs go back onto the Dashboard, validation where it ran.
        restored.validated_epochs = {2, 4};
        restored.val_loss_history = {0.9f, 0.55f};
        restored.loss_histories = {{{0.7f, 0.6f, 0.5f, 0.4f}, {0.65f, 0.45f}}, {{3.0f, 2.0f, 1.0f, 1.0f}, {2.5f, 1.0f}}};
        const auto parts = cyxwiz::ResumedEpochs(restored);
        Check(parts.size() == 4 && parts[2].train_losses == std::vector<float>{0.5f, 1.0f} &&
                  parts[2].val_losses.empty() && parts[3].val_losses == std::vector<float>{0.45f, 1.0f},
              "two losses: each loss's training per epoch, its validation on the epochs that validated");
        Check(!every[0].has_margin && !every[0].has_val_margin, "no margin for a run without the preference loss");
        // A preference (DPO) run's margin and reward accuracy, a margin below 0 included
        restored.margin_history = {0.0f, -0.5f, 0.25f, 1.0f};
        restored.reward_accuracy_history = {0.0f, 0.25f, 0.5f, 0.75f};
        restored.val_margin_history = {-0.25f, 1.5f};
        restored.val_reward_accuracy_history = {0.5f, 1.0f};
        const auto pairs = cyxwiz::ResumedEpochs(restored);
        Check(pairs.size() == 4 && pairs[1].has_margin && pairs[1].train_margin == -0.5 &&
                  pairs[1].has_val_margin && pairs[1].val_margin == -0.25 && !pairs[2].has_val_margin &&
                  pairs[3].val_reward_accuracy == 1.0 && pairs[3].train_reward_accuracy == 0.75,
              "the restored epochs draw the margin and reward accuracy on the epochs that measured them");
        // Two epochs predate preference metrics. Only the last validation had them.
        restored.margin_history = {-1.0f, 0.25f};
        restored.reward_accuracy_history = {0.25f, 0.75f};
        restored.val_margin_history = {-0.5f};
        restored.val_reward_accuracy_history = {0.5f};
        const auto continued = cyxwiz::ResumedEpochs(restored);
        Check(continued.size() == 4 && !continued[0].has_margin && !continued[1].has_margin &&
                  !continued[1].has_val_margin && continued[2].has_margin && continued[2].train_margin == -1.0 &&
                  continued[3].train_reward_accuracy == 0.75 && continued[3].has_val_margin &&
                  continued[3].val_margin == -0.5 && continued[3].val_reward_accuracy == 0.5,
              "short preference histories cover the latest training and validation epochs");
        restored.val_reward_accuracy_history.clear();
        const auto incomplete = cyxwiz::ResumedEpochs(restored);
        Check(incomplete.size() == 4 && incomplete[3].has_margin && !incomplete[3].has_val_margin,
              "an incomplete validation pair cannot plot a missing reward as negative accuracy");
    }

    fs::remove_all(work);
    if (g_failures > 0) {
        std::cout << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "Resume a run: presentation passed\n";
    return 0;
}
