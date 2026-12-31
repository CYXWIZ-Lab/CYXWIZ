// The recordings' pitch at Compile (TOFIX251 251.20b, design tofix251_s20b
// sections 7 and 9): the pitch graph compiles, its two parts leave by the Pitch
// node's own pins, the pitch loss reads the Duration Average as its target and
// its own part name everywhere, the layers after the average read the text's
// lengths, and each graph a run or Speak could not use is refused in its words
// on its node.
#include "paired_speech_graph_test_util.h"

#include "../src/core/audio_manifest.h"
#include "../src/core/code_export.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/graph_compiler_dataset_hooks.h"
#include "../src/core/node_metadata_registry.h"
#include "../src/core/sequence_length_readers.h"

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

// A loaded paired set of 8 recordings at 8,000 Hz (the longest text 11
// characters), of two speakers in turn, or of none.
void Install(bool speakers = true) {
    auto manifest = std::make_shared<cyxwiz::AudioManifest>();
    manifest->paired = true;
    manifest->fingerprint = speakers ? "speech pitch, two speakers" : "speech pitch";
    manifest->columns = {"file", "text", speakers ? "speaker" : "", "durations"};
    for (size_t i = 0; i < 8; ++i) {
        cyxwiz::AudioManifestRow row;
        row.path = "clip" + std::to_string(i) + ".wav";
        row.sample_rate = 8000;
        row.channels = 1;
        row.frames = 1500 + 30 * static_cast<int64_t>(i);
        row.rms = 0.1;
        row.text = kTexts[i];
        if (speakers) row.speaker = i % 2 == 0 ? "A" : "B";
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

struct Built {
    Aligner a;
    PitchParts p;
};

Built PitchGraph(const Params& settings = {}, bool head = true) {
    Built b{AlignerGraph(), {}};
    AddSpeaker(b.a.g, b.a.embedding);
    b.p = AddPitch(b.a.g, b.a.decoder, 8, settings, head);
    return b;
}

bool Says(const cyxwiz::TrainingConfiguration& config, cyxwiz::IssueLevel level, const std::string& node,
          const std::string& words) {
    return std::any_of(config.issues.begin(), config.issues.end(), [&](const auto& issue) {
        return issue.level == level && issue.node_name == node && issue.message == words;
    });
}

std::string IssuesOf(const cyxwiz::TrainingConfiguration& config) {
    std::string text;
    for (const auto& issue : config.issues)
        if (issue.level != cyxwiz::IssueLevel::Info) text += "\n      [" + issue.node_name + "] " + issue.message;
    return text;
}

void Refuses(const Graph& g, const std::string& node, const std::string& words) {
    const auto config = Compile(g);
    Check(Says(config, cyxwiz::IssueLevel::Error, node, words), "refused on '" + node + "': " + words + IssuesOf(config));
}

void Unlink(Graph& g, int node, size_t input) {
    const int pin = g.Node(node).inputs.at(input).id;
    std::erase_if(g.links, [pin](const ::gui::NodeLink& link) { return link.to_pin == pin; });
}

const cyxwiz::CompiledLoss* LossOf(const cyxwiz::TrainingConfiguration& config, int node_id) {
    const auto found = std::find_if(config.losses.begin(), config.losses.end(),
                                    [node_id](const cyxwiz::CompiledLoss& l) { return l.node_id == node_id; });
    return found == config.losses.end() ? nullptr : &*found;
}

void CheckGraphCompiles() {
    std::cout << "the pitch graph\n";
    Built b = PitchGraph();
    const auto config = Compile(b.a.g);
    Check(!config.HasErrors(), "it compiles:" + IssuesOf(config));
    const auto& pitch = config.audio_preprocessing.pitch;
    Check(pitch && pitch->spec.f_min == 65.0f && pitch->spec.f_max == 600.0f && pitch->spec.threshold == 0.3f &&
              pitch->per_speaker,
          "the run measures pitch with the node's settings");
    for (const auto& [part, output] : {std::pair<const char*, size_t>{"pitch", 0}, {"voiced", 1}}) {
        const auto* field = config.FieldNamed(part);
        Check(field && field->node_id == b.p.pitch && field->pin_id == b.a.g.Node(b.p.pitch).outputs.at(output).id &&
                  field->role == cyxwiz::FieldRole::Input && field->lengths_padded &&
                  config.graph_plan.NodeOf(*field) == b.p.pitch,
              std::string("the ") + part + " part leaves by the Pitch node's own pin");
    }
    Check(config.graph_plan.CarriesFields(b.p.pitch) && config.graph_plan.CarriesFields(b.a.g.loader) &&
              !config.graph_plan.CarriesFields(b.a.mel),
          "the Pitch node and the Data Loader carry parts, the Mel does not");
    const auto layer = std::find_if(config.layers.begin(), config.layers.end(),
                                    [&](const cyxwiz::CompiledLayer& l) { return l.node_id == b.p.average; });
    Check(layer != config.layers.end() && layer->output_shape == std::vector<size_t>{11, 1},
          "the average gives one value per character");

    const auto* pitch_loss = LossOf(config, b.p.loss);
    const auto* duration_loss = LossOf(config, b.a.duration_loss);
    Check(pitch_loss && pitch_loss->target_made_by.node_id == b.p.average && pitch_loss->TargetPart() == "pitch" &&
              pitch_loss->target_padded && pitch_loss->label == "Pitch loss \xC2\xB7 pitch" && pitch_loss->weight == 0.1f,
          "the pitch loss reads the average, under its own name");
    Check(duration_loss && duration_loss->TargetPart() == "durations" &&
              duration_loss->label == "Duration loss \xC2\xB7 durations",
          "the duration loss still reads the aligner's durations");
    // The regulator reads log(1 + frames) and the pitch loss trains as they
    // are: no clash, the pitch is no duration.
    Check(LossOf(config, b.a.g.loss) && LossOf(config, b.a.g.loss)->target_part == "audio",
          "the Mel loss reads the audio, and the average is no copy of it");

    // The text's lengths go on after the average.
    const auto input = cyxwiz::LayersSequenceLengthsInput(config);
    for (size_t i = 0; i < config.layers.size(); ++i)
        if (config.layers[i].node_id == b.p.conv)
            Check(input[i] && config.fields[*input[i]].name == "text", "the Conv1D after the average reads the text's lengths");
}

void CheckNothingWithoutPitch() {
    std::cout << "a graph without pitch\n";
    const auto config = Compile(AlignerGraph().g);
    Check(!config.HasErrors() && !config.audio_preprocessing.pitch && config.fields.size() == 4 &&
              !config.FieldNamed("pitch"),
          "has the Data Loader's four parts and measures nothing" + IssuesOf(config));
}

void CheckPitchRefusals() {
    std::cout << "the Pitch node's words\n";
    {
        Built b = PitchGraph();
        Unlink(b.a.g, b.p.pitch, 0);
        b.a.g.Link(b.a.mel, b.p.pitch);
        Refuses(b.a.g, "Pitch", "Pitch 'Pitch' measures the recordings: wire it from the Data Loader's audio pin.");
    }
    {
        Built b = PitchGraph();
        const int second = b.a.g.Add(T::Pitch, "Melody");
        b.a.g.Field("audio", second);
        // Nothing reads it, first or last in the graph's order: that is all it is told.
        for (int i = 0; i < 2; ++i) {
            const auto config = Compile(b.a.g);
            const std::string issues = IssuesOf(config);
            Check(Has(issues, "on node 'Melody' has no outgoing connection") && !Has(issues, "both measure pitch") &&
                      config.FieldNamed("pitch") && config.FieldNamed("pitch")->node_id == b.p.pitch,
                  "a Pitch nothing reads is not the second one" + issues);
            std::swap(b.a.g.nodes.front(), b.a.g.nodes.back());
        }
        Unlink(b.a.g, b.p.average, 1);
        b.a.g.Link(second, b.p.average, 1, 1);
        Refuses(b.a.g, "Melody", "'Pitch' and 'Melody' both measure pitch: keep one.");
    }
    {
        Built b = PitchGraph();
        Unlink(b.a.g, b.a.mel, 0);
        Refuses(b.a.g, "Pitch",
                "Pitch 'Pitch' needs a Mel Spectrogram on the same audio pin: it measures one pitch per Mel frame.");
    }
    const std::string range = "Pitch 'Pitch': the lowest pitch must be at least 1 Hz and below the highest, and the "
                              "highest at most 2000 Hz for recordings at 8000 Hz.";
    Refuses(PitchGraph({{"fmin", "600"}, {"fmax", "600"}}).a.g, "Pitch", range);
    Refuses(PitchGraph({{"fmin", "0"}}).a.g, "Pitch", range);
    Refuses(PitchGraph({{"fmax", "2001"}}).a.g, "Pitch", range);
    Check(!Compile(PitchGraph({{"fmax", "2000"}}).a.g).HasErrors(), "a quarter of the sample rate is allowed");
    Refuses(PitchGraph({{"voicing_threshold", "1"}}).a.g, "Pitch",
            "Pitch 'Pitch': voicing_threshold must be above 0 and below 1, not '1'");
    Refuses(PitchGraph({{"normalization", "none"}}).a.g, "Pitch",
            "Pitch 'Pitch': normalization must be per_speaker or whole_set, not 'none'");

    // The recordings' pitch frame by frame, past the average: a layer, a
    // loss's targets, a data step.
    const std::string frames = " reads the recordings' pitch frame by frame, and Speak has no recording: average it per "
                               "character with a Duration Average first.";
    for (const size_t output : {size_t{0}, size_t{1}}) {
        Built b = PitchGraph();
        const int layer = b.a.g.Add(T::TimeDistributed, "Straight in", {{"units", "8"}});
        const int sum = b.a.g.Add(T::Add, "Into the frames");
        InsertAfter(b.a.g, b.a.decoder, sum);
        b.a.g.Link(b.p.pitch, layer, output);
        b.a.g.Link(layer, sum, 0, 1);
        Refuses(b.a.g, "Straight in", "'Straight in'" + frames);
    }
    {
        Built b = PitchGraph();
        Unlink(b.a.g, b.p.loss, 1);
        b.a.g.Link(b.p.pitch, b.p.loss, 0, 1);
        Refuses(b.a.g, "Pitch loss", "'Pitch loss'" + frames);
    }
    const auto* metadata = cyxwiz::NodeMetadataRegistry::Instance().GetMetadata(::gui::NodeType::Pitch);
    const auto scale = std::find_if(metadata->parameters.begin(), metadata->parameters.end(),
                                    [](const auto& p) { return p.name == "normalization"; });
    Check(scale != metadata->parameters.end() && scale->enum_labels.size() == scale->enum_values.size(),
          "Normalization's choices are words, not saved names");
}

void CheckAverageRefusals() {
    std::cout << "the Duration Average's words\n";
    {
        Built b = PitchGraph();
        Unlink(b.a.g, b.p.average, 0);
        b.a.g.Link(b.p.head, b.p.average, 0, 0);
        Refuses(b.a.g, "Pitch average",
                "Duration Average 'Pitch average' passes no gradient: wire Values from the Pitch node.");
    }
    {
        Built b = PitchGraph();  // Voiced averaged as if it were the pitch
        Unlink(b.a.g, b.p.average, 0);
        b.a.g.Link(b.p.pitch, b.p.average, 1, 0);
        Refuses(b.a.g, "Pitch average",
                "Duration Average 'Pitch average' passes no gradient: wire Values from the Pitch node.");
    }
    {
        Built b = PitchGraph();
        Unlink(b.a.g, b.p.average, 1);
        b.a.g.Link(b.p.pitch, b.p.average, 0, 1);
        Refuses(b.a.g, "Pitch average",
                "Duration Average 'Pitch average': Weights says how much each frame counts: wire it from the Pitch "
                "node's Voiced output.");
    }
    {
        Built b = PitchGraph();
        Unlink(b.a.g, b.p.average, 1);
        const auto config = Compile(b.a.g);
        Check(!config.HasErrors() &&
                  Says(config, cyxwiz::IssueLevel::Warning, "Pitch average",
                       "Duration Average 'Pitch average' counts unvoiced frames as average pitch: wire Voiced to "
                       "Weights."),
              "without Weights it trains, with a warning:" + IssuesOf(config));
    }
    {
        Built b = PitchGraph();
        Unlink(b.a.g, b.p.average, 2);
        b.a.g.Link(b.a.duration_head, b.p.average, 0, 2);
        Refuses(b.a.g, "Pitch average",
                "Duration Average 'Pitch average' needs Durations of one whole number of frames per character: wire the "
                "Data Loader's durations pin (durations From a column), or a Monotonic Alignment node's Durations "
                "output.");
    }
    {
        Built b = PitchGraph();
        const int wide = b.a.g.Add(T::TimeDistributed, "Wide head", {{"units", "2"}});
        b.a.g.Link(b.a.embedding, wide);
        Unlink(b.a.g, b.p.average, 3);
        b.a.g.Link(wide, b.p.average, 0, 3);
        Refuses(b.a.g, "Pitch average",
                "Duration Average 'Pitch average' needs Predicted of one value per character, [batch, characters] or "
                "[batch, characters, 1]; it gets [11, 2]: use a Time Distributed head with 1 unit.");
    }
    const std::string untrained =
        "Duration Average 'Pitch average': nothing trains its Predicted pitch. Add an MSE Loss whose Targets are "
        "this node's output.";
    {
        Built b = PitchGraph();
        std::erase_if(b.a.g.links, [&](const ::gui::NodeLink& l) { return l.to_node == b.p.loss || l.from_node == b.p.loss; });
        std::erase_if(b.a.g.nodes, [&](const ::gui::MLNode& n) { return n.id == b.p.loss; });
        Refuses(b.a.g, "Pitch average", untrained);
    }
    {
        // The average teaches another head than the one Speak plays.
        Built b = PitchGraph();
        const int other = b.a.g.Add(T::TimeDistributed, "Other head", {{"units", "1"}});
        b.a.g.Link(b.a.embedding, other);
        Unlink(b.a.g, b.p.loss, 0);
        b.a.g.Link(other, b.p.loss, 0, 0);
        Refuses(b.a.g, "Pitch average", untrained);
    }
    {
        // The head Speak plays learns something else than the average: the durations.
        Built b = PitchGraph();
        Unlink(b.a.g, b.p.average, 3);
        b.a.g.Link(b.a.duration_head, b.p.average, 0, 3);
        Refuses(b.a.g, "Pitch average", untrained);
    }
    {
        const auto config = Compile(PitchGraph({}, false).a.g);
        Check(!config.HasErrors() &&
                  Says(config, cyxwiz::IssueLevel::Warning, "Pitch average",
                       "Duration Average 'Pitch average' has no Predicted: the model trains, and Speak cannot run it. "
                       "Wire a pitch head to Predicted to make it speak."),
              "without a pitch head it trains, with a warning:" + IssuesOf(config));
    }
}

void CheckMadeTarget() {
    std::cout << "the pitch as a loss's target\n";
    {
        // Normalized pitch goes below -1, where log(1 + target) is no number.
        Built b = PitchGraph();
        b.a.g.Node(b.p.loss).parameters["targets"] = "log1p";
        Refuses(b.a.g, "Pitch loss",
                "'Pitch loss' takes log(1 + target) of a paired speech set's durations only, and its target is the pitch "
                "per character: set Targets to as they are");
    }
    {
        // The head after the Add reads its own target.
        Built b = PitchGraph();
        Unlink(b.a.g, b.p.head, 0);
        b.a.g.Link(b.p.sum, b.p.head);
        Unlink(b.a.g, b.p.average, 3);
        Refuses(b.a.g, "Pitch loss",
                "'Pitch loss \xC2\xB7 pitch' reads the pitch as its target, and its prediction is made from the pitch: a "
                "model that reads its own target learns to copy it");
    }
    {
        Built b = PitchGraph();
        b.a.g.Node(b.p.loss).type = T::SmoothL1Loss;
        Check(!Compile(b.a.g).HasErrors(), "Smooth L1 reads each row's length too");
        b.a.g.Node(b.p.loss).type = T::BCEWithLogits;
        Refuses(b.a.g, "Pitch loss",
                "'Pitch loss' reads every position of its targets, and the pitch target is padded after each row's text. "
                "Losses that read each row's length: MSE, L1, Smooth L1 and Huber Loss");
    }
}

void CheckSpeakers() {
    std::cout << "speakers\n";
    const std::string warning = "Pitch 'Pitch' is normalized per speaker, and the model cannot tell a high voice from a low "
                                "one: wire the speaker pin, or choose Whole set.";
    const auto graph = [](const Params& settings) {
        Aligner a = AlignerGraph();
        AddPitch(a.g, a.decoder, 8, settings);
        return Compile(a.g);
    };
    Check(Says(graph({}), cyxwiz::IssueLevel::Warning, "Pitch", warning), "two speakers, the pin not wired: warned");
    Check(!Says(graph({{"normalization", "whole_set"}}), cyxwiz::IssueLevel::Warning, "Pitch", warning),
          "Whole set: no warning");
    Check(!Says(Compile(PitchGraph().a.g), cyxwiz::IssueLevel::Warning, "Pitch", warning), "the pin wired: no warning");
    Install(false);
    Check(!Says(graph({}), cyxwiz::IssueLevel::Warning, "Pitch", warning), "a set without speakers: no warning");
    Install();
}

// The compile's two parts are two arguments of the PyTorch export's forward
// (AddSequenceLengthsToExport), after the Data Loader's own, and the average
// reads the text's lengths; the other frameworks refuse the pitch by name: a
// script without it would train another model. The text itself: test_code_export.
void CheckExport() {
    std::cout << "code export\n";
    const Built b = PitchGraph();
    const auto config = Compile(b.a.g);
    cyxwiz::CodeExportOptions options;
    options.timestamp = false;
    options.output_activation_left_out_node_id = config.output_activation_left_out_node_id;
    cyxwiz::AddSequenceLengthsToExport(config, options);
    std::string parts;
    for (const auto& input : options.named_inputs) parts += (parts.empty() ? "" : ", ") + input.name;
    Check(parts == "text, speaker, audio, pitch, voiced", "the export's parts: " + parts);
    for (const auto& input : options.named_inputs) {
        const auto reads = [](const std::vector<int>& nodes, int id) {
            return std::find(nodes.begin(), nodes.end(), id) != nodes.end();
        };
        Check(reads(input.slot_reader_nodes, b.p.average) == (input.name == "text") &&
                  reads(input.packed_layer_nodes, b.p.conv) == (input.name == "text"),
              "the average and the Conv1D after it read the text's lengths, not '" + input.name + "'s");
    }
    const auto code = [&](cyxwiz::CodeFramework framework) {
        return cyxwiz::ExportGraphCode(b.a.g.nodes, b.a.g.links, framework, options).code;
    };
    Check(Has(code(cyxwiz::CodeFramework::PyTorch),
              "    def forward(self, text, speaker, audio, pitch, voiced, audio_lengths=None):\n"),
          "PyTorch: pitch and voiced are arguments of the forward");
    for (const auto framework : {cyxwiz::CodeFramework::TensorFlow, cyxwiz::CodeFramework::Keras,
                                 cyxwiz::CodeFramework::PyCyxWiz}) {
        const std::string refused = code(framework);
        Check(Has(refused, "Pitch: ") && Has(refused, " export does not support the recordings") &&
                  Has(refused, "pitch; export to PyTorch, or train it in Studio") && !Has(refused, "class "),
              "refused by name in framework " + std::to_string(static_cast<int>(framework)));
    }
}

}  // namespace

int main() {
    std::cout << "test_speech_pitch_compile\n";
    Install();
    CheckGraphCompiles();
    CheckNothingWithoutPitch();
    CheckPitchRefusals();
    CheckAverageRefusals();
    CheckMadeTarget();
    CheckSpeakers();
    CheckExport();
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " (" << failures << " failures)\n";
    return failures == 0 ? 0 : 1;
}
