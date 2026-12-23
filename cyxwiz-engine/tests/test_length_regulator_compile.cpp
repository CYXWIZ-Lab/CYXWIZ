// The Length Regulator at Compile (TOFIX251 251.16, design tofix251_s16
// sections 3, 5, 7 and 17): the node with three inputs runs on the graph
// runtime, the part whose frames it makes is found from the losses after it,
// its output is [frames, D], and each refusal comes in its words on the node.
#include "paired_speech_graph_test_util.h"

#include "../src/core/audio_manifest.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/graph_compiler_dataset_hooks.h"
#include "../src/core/sequence_pool_layers.h"

#include <algorithm>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

using namespace cyxwiz::test::paired_graph;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    if (!condition) {
        ++failures;
        std::cout << "  FAIL: " << message << "\n";
    }
}

bool Has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

const char* const kTexts[8] = {"the cat sat", "a dog ran", "we sing", "hello there",
                               "red sky",     "blue sea",  "old tree", "my hat"};

// A loaded paired set of 8 rows (the longest text 11 characters), whole clips.
void Install() {
    auto manifest = std::make_shared<cyxwiz::AudioManifest>();
    manifest->paired = true;
    manifest->fingerprint = "length regulator";
    for (size_t i = 0; i < 8; ++i) {
        cyxwiz::AudioManifestRow row;
        row.path = "clip" + std::to_string(i) + ".wav";
        row.sample_rate = 8000;
        row.channels = 1;
        row.frames = 1500 + 30 * static_cast<int64_t>(i);
        row.rms = 0.1;
        row.text = kTexts[i];
        row.line = i + 2;
        manifest->rows.push_back(row);
    }
    cyxwiz::GraphCompilerDatasetHooks hooks;
    hooks.is_dataset_registered = [](const std::string&) { return true; };
    hooks.labels_from_structure = [](const std::string& category) -> std::optional<bool> {
        return category == "paired_speech";
    };
    hooks.preprocessing_domain = [](const std::string& category) -> std::optional<cyxwiz::PreprocessingDomain> {
        if (category == "paired_speech") return cyxwiz::PreprocessingDomain::Audio;
        return std::nullopt;
    };
    cyxwiz::SetGraphCompilerDatasetHooks(hooks);
    cyxwiz::GraphDatasetCatalog catalog;
    catalog.is_kind = [](const std::string&, cyxwiz::GraphDatasetKind kind) {
        return kind == cyxwiz::GraphDatasetKind::Audio;
    };
    std::shared_ptr<const cyxwiz::AudioManifest> shared = manifest;
    catalog.audio_clips = [shared](const std::string&) -> std::optional<cyxwiz::GraphAudioClips> {
        return cyxwiz::GraphAudioClips{8000, 1710, cyxwiz::AudioClipMode::Whole, 1500, shared};
    };
    cyxwiz::SetGraphDatasetCatalog(catalog);
}

std::string IssueNode(const cyxwiz::TrainingConfiguration& config, cyxwiz::IssueLevel level, const std::string& words) {
    for (const auto& issue : config.issues)
        if (issue.level == level && Has(issue.message, words)) return issue.node_name;
    return {};
}

std::string ErrorNode(const cyxwiz::TrainingConfiguration& config, const std::string& words) {
    return IssueNode(config, cyxwiz::IssueLevel::Error, words);
}

std::string ShapeText(const std::vector<size_t>& shape) {
    std::string text = "[";
    for (size_t i = 0; i < shape.size(); ++i) text += (i ? ", " : "") + std::to_string(shape[i]);
    return text + "]";
}

const cyxwiz::CompiledLayer* LayerOf(const cyxwiz::TrainingConfiguration& config, int node_id) {
    const auto found = std::find_if(config.layers.begin(), config.layers.end(),
                                    [node_id](const cyxwiz::CompiledLayer& l) { return l.node_id == node_id; });
    return found == config.layers.end() ? nullptr : &*found;
}

// The whole graph compiles: the regulator on the graph runtime, its frames
// the audio's, its output [frames, D] with the Mel's frames.
void CheckGraphCompiles() {
    std::cout << "the speech graph\n";
    const SpeechFrames s = SpeechFramesGraph();
    const auto config = Compile(s.g);
    Check(!config.HasErrors(), "it compiles: " + ErrorsOf(config));
    Check(std::find(config.multi_input_layer_node_ids.begin(), config.multi_input_layer_node_ids.end(), s.regulator) !=
              config.multi_input_layer_node_ids.end(),
          "the regulator is a layer with several inputs (the graph runtime runs it)");
    const auto* regulator = LayerOf(config, s.regulator);
    Check(regulator && regulator->frames_part == "audio", "its frames are the audio's (the L1 loss after it)");
    Check(config.input_shape.size() == 2 && config.input_shape[1] == 12, "the Mel gives [frames, 12]");
    Check(regulator && config.input_shape.size() == 2 &&
              regulator->output_shape == std::vector<size_t>{config.input_shape[0], 8},
          "its output is [the Mel's frames, the Encodings' 8] (" +
              (regulator ? ShapeText(regulator->output_shape) : std::string("no regulator")) + " against " +
              ShapeText(config.input_shape) + ")");
    Check(regulator && regulator->input_shape.size() == 2 && regulator->input_shape[1] == 8,
          "it reads [characters, 8]");
    Check(IssueNode(config, cyxwiz::IssueLevel::Warning, "has no Predicted durations").empty(),
          "a wired duration head gives no warning");
    const auto rule = cyxwiz::SequenceStepRuleOf(T::LengthRegulator, {});
    Check(rule.starts && !rule.keeps && !rule.rows_apart,
          "it gives steps of its own, and the characters' lengths stop there");
}

void CheckRefusals() {
    std::cout << "each refusal by its words\n";
    {
        SpeechFrames s = SpeechFramesGraph();
        auto& links = s.g.links;
        const int durations_pin = s.g.Node(s.regulator).inputs.at(1).id;
        links.erase(std::remove_if(links.begin(), links.end(),
                                   [&](const ::gui::NodeLink& l) { return l.to_pin == durations_pin; }),
                    links.end());
        Check(ErrorNode(Compile(s.g), "Length Regulator 'Regulator' has nothing on its Durations pin: wire the Data "
                                      "Loader's durations pin (durations From a column), or a Monotonic Alignment "
                                      "node's Durations output.") == "Regulator",
              "R1: Durations unwired");
    }
    {
        // The frames lead only into a loss on the speaker, which is not padded.
        SpeechFrames s = SpeechFramesGraph();
        auto& g = s.g;
        g.links.erase(std::remove_if(g.links.begin(), g.links.end(),
                                     [&](const ::gui::NodeLink& l) { return l.to_node == g.loss; }),
                      g.links.end());
        g.Node(g.loss).type = T::CrossEntropyLoss;
        const int pool = g.Add(T::GlobalAvgPool, "Pool");
        const int scores = g.Add(T::Dense, "Scores", {{"units", "3"}});
        g.Link(s.frames_head, pool);
        g.Link(pool, scores);
        g.Link(scores, g.loss, 0, 0);
        g.Field("speaker", g.loss, 1);
        Check(ErrorNode(Compile(g), "Length Regulator 'Regulator' makes frames that no loss compares with the "
                                    "recordings: lead its output, through the layers after it, into a loss whose "
                                    "Targets come from the Data Loader's audio pin.") == "Regulator",
              "R2: no loss after it reads a padded part");
    }
    {
        SpeechFrames s = SpeechFramesGraph();
        auto& g = s.g;
        const int other = g.Add(T::TimeDistributed, "Other head", {{"units", "1"}});
        const int second = g.Add(T::MSELoss, "Second loss");
        g.Link(s.regulator, other);
        g.Link(other, second, 0, 0);
        g.Field("durations", second, 1);
        g.Link(second, s.adam);
        Check(ErrorNode(Compile(g), "Length Regulator 'Regulator' leads into losses that read different parts "
                                    "('audio' and 'durations'); its frames can match only one: keep the losses "
                                    "after it on one part.") == "Regulator",
              "R3: two parts after it");
    }
    {
        SpeechFrames s = SpeechFramesGraph(8, 12, false);
        auto& g = s.g;
        g.links.erase(std::remove_if(g.links.begin(), g.links.end(),
                                     [&](const ::gui::NodeLink& l) { return l.to_node == s.regulator && l.from_node == s.embedding; }),
                      g.links.end());
        const int pool = g.Add(T::GlobalAvgPool, "Text pool");
        g.Link(s.embedding, pool);
        g.Link(pool, s.regulator, 0, 0);
        Check(ErrorNode(Compile(g), "Length Regulator 'Regulator' needs Encodings of one vector per character, "
                                    "[batch, characters, features]; it gets [8]: wire it after a layer that keeps "
                                    "the characters, such as a Transformer Encoder.") == "Regulator",
              "R4: Encodings of one vector per row");
    }
    {
        SpeechFrames s = SpeechFramesGraph(8, 12, false);
        auto& g = s.g;
        const int durations_pin = g.Node(s.regulator).inputs.at(1).id;
        g.links.erase(std::remove_if(g.links.begin(), g.links.end(),
                                     [&](const ::gui::NodeLink& l) { return l.to_pin == durations_pin; }),
                      g.links.end());
        g.Field("speaker", s.regulator, 1);
        Check(ErrorNode(Compile(g), "Length Regulator 'Regulator': its Durations and its Encodings come from "
                                    "different texts: both must come from the Data Loader's text pin.") ==
                  "Regulator",
              "R5: Durations not from the durations pin");
    }
    {
        SpeechFrames s = SpeechFramesGraph();
        s.g.Node(s.duration_head).parameters["units"] = "2";
        Check(ErrorNode(Compile(s.g), "Length Regulator 'Regulator' needs Predicted durations of one value per "
                                      "character, [batch, characters] or [batch, characters, 1]; it gets [11, 2]: "
                                      "use a Time Distributed head with 1 unit.") == "Regulator",
              "R6: Predicted of two values per character");
    }
    {
        SpeechFrames s = SpeechFramesGraph();
        s.g.Node(s.regulator).parameters["predicted_form"] = "frames";
        Check(ErrorNode(Compile(s.g), "Length Regulator 'Regulator' reads Predicted durations as frames, and "
                                      "'Duration loss' trains that head on log(1 + frames): set the same form on "
                                      "both.") == "Regulator",
              "R7: the form against the head's loss");
        s.g.Node(s.duration_loss).parameters["targets"] = "as_is";
        Check(!Has(ErrorsOf(Compile(s.g)), "set the same form on both"), "the same form on both compiles");
    }
    {
        const SpeechFrames s = SpeechFramesGraph(8, 12, false);
        const auto config = Compile(s.g);
        Check(!config.HasErrors(), "without a duration head it compiles: " + ErrorsOf(config));
        Check(IssueNode(config, cyxwiz::IssueLevel::Warning,
                        "Length Regulator 'Regulator' has no Predicted durations: the model trains, and Speak "
                        "cannot run it. Wire a duration head to Predicted durations to make it speak.") ==
                  "Regulator",
              "W1: Predicted unwired warns");
    }
    {
        SpeechFrames s = SpeechFramesGraph();
        s.g.Node(s.regulator).parameters["duration_scale"] = "5";
        Check(ErrorNode(Compile(s.g), "Length Regulator 'Regulator': Duration Scale must be a number from 0.25 to "
                                      "4, got '5'.") == "Regulator",
              "a duration scale above 4 is refused");
    }
    // A Conv1D on the text (its longest row 11 characters) before the
    // regulator, or before the duration head's loss: it must keep every one.
    for (const bool same : {true, false}) {
        for (const bool on_head : {false, true}) {
            SpeechFrames s = SpeechFramesGraph(8, 12, on_head);
            auto& g = s.g;
            const int reader = on_head ? s.duration_head : s.regulator;
            g.links.erase(std::remove_if(g.links.begin(), g.links.end(),
                                         [&](const ::gui::NodeLink& l) { return l.to_node == reader && l.from_node == s.embedding; }),
                          g.links.end());
            const int conv = g.Add(T::Conv1D, "Text conv", {{"filters", "8"}, {"kernel_size", "3"},
                                                            {"padding", same ? "same" : "valid"}});
            g.Link(s.embedding, conv);
            g.Link(conv, reader, 0, 0);
            const auto config = Compile(g);
            if (same) {
                Check(!config.HasErrors(), "a Conv1D that keeps the characters compiles: " + ErrorsOf(config));
                continue;
            }
            const std::string change = "but 'Text conv' changes the number of steps (11 to 9). Use padding 'same' and "
                                       "stride 1";
            Check(on_head ? ErrorNode(config, "'Duration head' needs one prediction per character, " + change) ==
                                "Duration loss"
                          : ErrorNode(config, "'Regulator' needs every character and frame of its inputs, " + change) ==
                                "Regulator",
                  "a Conv1D that drops characters is refused by name: " + ErrorsOf(config));
        }
    }
}

}  // namespace

int main() {
    std::cout << "test_length_regulator_compile\n";
    Install();
    CheckGraphCompiles();
    CheckRefusals();
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " (" << failures << " failures)\n";
    return failures == 0 ? 0 : 1;
}
