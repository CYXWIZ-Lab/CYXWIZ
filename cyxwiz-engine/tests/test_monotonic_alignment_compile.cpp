// Monotonic Alignment at Compile (TOFIX251 251.16a, design tofix251_s16
// sections 12, 15, 16 and 17): the aligner graph trains in Align mode, the
// duration loss reads the aligner's Durations as its target (made by the
// model, log(1 + target) allowed), the copy rule lets the recordings reach the
// aligner's Frames pin and nothing else on a prediction's side, the made
// target is padded (0 after each row's characters) and goes only into a loss
// that reads each row's length, and each refusal comes in its words on its
// node.
#include "paired_speech_graph_test_util.h"

#include "../src/core/audio_manifest.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/graph_compiler_dataset_hooks.h"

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

// A loaded paired set of 8 rows (the longest text 11 characters), whole
// clips, no durations column.
void Install() {
    auto manifest = std::make_shared<cyxwiz::AudioManifest>();
    manifest->paired = true;
    manifest->fingerprint = "monotonic alignment";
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

const cyxwiz::CompiledLayer* LayerOf(const cyxwiz::TrainingConfiguration& config, int node_id) {
    const auto found = std::find_if(config.layers.begin(), config.layers.end(),
                                    [node_id](const cyxwiz::CompiledLayer& l) { return l.node_id == node_id; });
    return found == config.layers.end() ? nullptr : &*found;
}

const cyxwiz::CompiledLoss* LossOf(const cyxwiz::TrainingConfiguration& config, int node_id) {
    const auto found = std::find_if(config.losses.begin(), config.losses.end(),
                                    [node_id](const cyxwiz::CompiledLoss& l) { return l.node_id == node_id; });
    return found == config.losses.end() ? nullptr : &*found;
}

void Unlink(Graph& g, int to_pin) {
    g.links.erase(std::remove_if(g.links.begin(), g.links.end(),
                                 [&](const ::gui::NodeLink& l) { return l.to_pin == to_pin; }),
                  g.links.end());
}

const std::string kCopy = "learns to copy it";

// The section 15 graph compiles in Align mode.
void CheckGraphCompiles() {
    std::cout << "the aligner graph\n";
    Aligner a = AlignerGraph();
    const auto config = Compile(a.g);
    Check(!config.HasErrors(), "it compiles: " + ErrorsOf(config));
    Check(std::find(config.multi_input_layer_node_ids.begin(), config.multi_input_layer_node_ids.end(), a.aligner) !=
              config.multi_input_layer_node_ids.end(),
          "the aligner is a layer with several inputs (the graph runtime runs it)");
    const auto* aligner = LayerOf(config, a.aligner);
    const auto* means = LayerOf(config, a.means_head);
    Check(means && means->output_shape.size() == 2 && means->output_shape[1] == 12,
          "the Means head gives [characters, 12]");
    Check(aligner && means && !means->output_shape.empty() &&
              aligner->output_shape == std::vector<size_t>{means->output_shape[0]},
          "its Durations are [characters], one count per character of the Means");
    const auto* duration_loss = LossOf(config, a.duration_loss);
    Check(duration_loss && duration_loss->target_made_by.node_id == a.aligner &&
              duration_loss->target_made_by.pin_id == a.g.Node(a.aligner).outputs.at(0).id &&
              duration_loss->target_part.empty(),
          "the duration loss's target is made by the aligner, not a batch part");
    Check(duration_loss && duration_loss->target_padded && duration_loss->label == "Duration loss \xC2\xB7 durations",
          "the made target is padded after each row's characters, and the loss is labelled by the durations");
    const auto* prior_loss = LossOf(config, a.prior_loss);
    Check(prior_loss && !prior_loss->target_made_by && prior_loss->target_part == "audio",
          "the prior loss reads the audio part");
    Check(!Has(ErrorsOf(config), "takes log(1 + target)"), "log(1 + target) of the aligner's durations is allowed");
    Check(!Has(ErrorsOf(config), kCopy), "the recordings reaching the aligner's Frames are no copy");
    const auto* prior = LayerOf(config, a.prior);
    const auto* decoder = LayerOf(config, a.decoder);
    Check(prior && prior->frames_part == "audio" && decoder && decoder->frames_part == "audio",
          "both Length Regulators make the audio's frames");
    Check(IssueNode(config, cyxwiz::IssueLevel::Warning, "finds durations that nothing reads").empty(),
          "read Durations give no warning");
    // The prior regulator trains the aligner and is never spoken: no Speak
    // warning for its unwired Predicted durations while the decoder has them.
    Check(IssueNode(config, cyxwiz::IssueLevel::Warning, "has no Predicted durations").empty(),
          "the prior regulator gives no Speak warning");
    {
        Aligner unwired = AlignerGraph();
        const int predicted_pin = unwired.g.Node(unwired.decoder).inputs.at(2).id;
        std::erase_if(unwired.g.links, [&](const gui::NodeLink& link) { return link.to_pin == predicted_pin; });
        // No regulator can speak now: the prior warns too.
        std::vector<std::string> warned;
        for (const auto& issue : Compile(unwired.g).issues)
            if (issue.level == cyxwiz::IssueLevel::Warning && Has(issue.message, "has no Predicted durations"))
                warned.push_back(issue.node_name);
        std::sort(warned.begin(), warned.end());
        Check(warned == std::vector<std::string>{"Decoder", "Prior"},
              "with no regulator that can speak, the decoder and the prior both warn");
    }
}

void CheckRefusals() {
    std::cout << "each refusal by its words\n";
    {
        // A1: the durations pin wired in Align mode.
        Aligner a = AlignerGraph();
        Unlink(a.g, a.g.Node(a.duration_loss).inputs.at(1).id);
        a.g.Field("durations", a.duration_loss, 1);
        Check(ErrorNode(Compile(a.g), "In Align mode the durations come from a Monotonic Alignment node, not from "
                                      "'Speech': wire the Monotonic Alignment node's Durations output where the "
                                      "durations pin goes, or choose From a column on 'Speech'.") == "Speech",
              "A1: the durations pin wired in Align mode");
    }
    {
        // A2: an aligner with the durations from a column.
        const Aligner a = AlignerGraph(12, {{"audio_durations", "column"}});
        Check(ErrorNode(Compile(a.g), "Monotonic Alignment 'Aligner' finds the durations, and 'Speech' reads them "
                                      "from the column 'durations': choose Align on 'Speech', or remove the Monotonic "
                                      "Alignment node.") == "Aligner",
              "A2: column mode with an aligner");
    }
    {
        // A3: Frames straight from the audio pin, no Mel node.
        Aligner a = AlignerGraph();
        Unlink(a.g, a.g.Node(a.aligner).inputs.at(1).id);
        a.g.Field("audio", a.aligner, 1);
        Check(ErrorNode(Compile(a.g), "Monotonic Alignment 'Aligner' aligns to the recordings' Mel frames: wire its "
                                      "Frames pin from the Data Loader's audio pin, through the Mel node.") ==
                  "Aligner",
              "A3: Frames not through the Mel node");
    }
    {
        // A4: Means 10 wide against 12 Mel bins.
        Aligner a = AlignerGraph();
        a.g.Node(a.means_head).parameters["units"] = "10";
        Check(ErrorNode(Compile(a.g), "Monotonic Alignment 'Aligner': Means has 10 values per character and Frames "
                                      "has 12 Mel bins: give the layer before Means 12 units.") == "Aligner",
              "A4: Means width against the Mel bins");
    }
    {
        // A5: no prior loss.
        Aligner a = AlignerGraph();
        auto& g = a.g;
        g.links.erase(std::remove_if(g.links.begin(), g.links.end(),
                                     [&](const ::gui::NodeLink& l) {
                                         return l.to_node == a.prior || l.from_node == a.prior ||
                                                l.to_node == a.prior_loss || l.from_node == a.prior_loss;
                                     }),
                      g.links.end());
        g.nodes.erase(std::remove_if(g.nodes.begin(), g.nodes.end(),
                                     [&](const ::gui::MLNode& n) { return n.id == a.prior || n.id == a.prior_loss; }),
                      g.nodes.end());
        Check(ErrorNode(Compile(g), "Monotonic Alignment 'Aligner' learns from its Means, and no loss trains them: add "
                                    "a Length Regulator from the same Means and these Durations into an MSE Loss "
                                    "whose Targets are the Data Loader's audio pin.") == "Aligner",
              "A5: Means trained by no loss");
    }
    {
        // A6: nothing reads the Durations (a warning).
        Aligner a = AlignerGraph();
        a.g.links.erase(std::remove_if(a.g.links.begin(), a.g.links.end(),
                                       [&](const ::gui::NodeLink& l) { return l.from_node == a.aligner; }),
                        a.g.links.end());
        Check(IssueNode(Compile(a.g), cyxwiz::IssueLevel::Warning,
                        "Monotonic Alignment 'Aligner' finds durations that nothing reads: wire its Durations output "
                        "to a Length Regulator.") == "Aligner",
              "A6: Durations unread warns");
    }
    {
        // A made target into a loss that reads every position: the
        // durations are 0 after each row's characters.
        Aligner a = AlignerGraph();
        auto& g = a.g;
        g.links.erase(std::remove_if(g.links.begin(), g.links.end(),
                                     [&](const ::gui::NodeLink& l) {
                                         return l.to_node == a.duration_loss || l.from_node == a.duration_loss;
                                     }),
                      g.links.end());
        g.nodes.erase(std::remove_if(g.nodes.begin(), g.nodes.end(),
                                     [&](const ::gui::MLNode& n) { return n.id == a.duration_loss; }),
                      g.nodes.end());
        const int bce = g.Add(T::BCELoss, "Duration BCE");
        g.Link(a.duration_head, bce, 0, 0);
        g.Link(a.aligner, bce, 0, 1);
        g.Link(bce, a.adam);
        Check(ErrorNode(Compile(g), "'Duration BCE' reads every position of its targets, and the durations target is "
                                    "padded after each row's text. Losses that read each row's length: MSE, L1, "
                                    "Smooth L1 and Huber Loss") == "Duration BCE",
              "a made target into a loss that reads every position is refused");
    }
    {
        // Reduction none on the made target's loss: one number is needed.
        Aligner a = AlignerGraph();
        a.g.Node(a.duration_loss).parameters["reduction"] = "none";
        Check(ErrorNode(Compile(a.g), "Reduction none gives a value per step; training needs one number: choose mean "
                                      "or sum") == "Duration loss",
              "reduction none on the made target's loss is refused");
    }
    {
        // The Length Regulator's form check (R7) reads the duration loss on
        // the aligner's Durations as it reads one on the durations part.
        Aligner a = AlignerGraph();
        a.g.Node(a.decoder).parameters["predicted_form"] = "frames";
        Check(ErrorNode(Compile(a.g), "Length Regulator 'Decoder' reads Predicted durations as frames, and 'Duration "
                                      "loss' trains that head on log(1 + frames): set the same form on both.") ==
                  "Decoder",
              "R7: the head's form against the loss on the aligner's Durations");
    }
}

// The copy rule's one exception is the aligner's Frames pin.
void CheckCopyRule() {
    std::cout << "the copy rule and the aligner\n";
    const std::string audio_copy = "'Loss \xC2\xB7 audio' reads the audio as its target, and its prediction is made "
                                   "from the audio: a model that reads its own target learns to copy it";
    {
        // The audio into the aligner's Means pin: a reader, refused.
        Aligner a = AlignerGraph();
        Unlink(a.g, a.g.Node(a.aligner).inputs.at(0).id);
        a.g.Link(a.mel, a.aligner, 0, 0);
        Check(ErrorNode(Compile(a.g), audio_copy) == "Loss", "the audio into the aligner's Means is refused");
    }
    {
        // The audio into another layer on the decoder's side, refused.
        Aligner a = AlignerGraph();
        const int peek = a.g.Add(T::TimeDistributed, "Audio peek", {{"units", "8"}});
        Unlink(a.g, a.g.Node(a.decoder).inputs.at(0).id);
        a.g.Link(a.mel, peek);
        a.g.Link(peek, a.decoder, 0, 0);
        Check(ErrorNode(Compile(a.g), audio_copy) == "Loss", "the audio into another layer before the decoder is refused");
    }
    {
        // A prediction made from the aligner, its target the aligner's
        // Durations: refused.
        Aligner a = AlignerGraph();
        Unlink(a.g, a.g.Node(a.duration_loss).inputs.at(0).id);
        a.g.Link(a.aligner, a.duration_loss, 0, 0);
        Check(ErrorNode(Compile(a.g), "'Duration loss \xC2\xB7 durations' reads the durations as its target, and its "
                                      "prediction is made from the durations: a model that reads its own target "
                                      "learns to copy it") == "Duration loss",
              "a prediction made from the aligner, on its Durations, is refused");
    }
}

}  // namespace

int main() {
    std::cout << "test_monotonic_alignment_compile\n";
    Install();
    CheckGraphCompiles();
    CheckRefusals();
    CheckCopyRule();
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " (" << failures << " failures)\n";
    return failures == 0 ? 0 : 1;
}
