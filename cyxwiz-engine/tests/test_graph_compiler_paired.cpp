// A paired speech set's parts bound at Compile (TOFIX251 251.13 commit 2; on
// its Data Loader's pins since 251.13b): its text, speaker, audio and
// durations pins each an input of the model,
// the loss's target or unwired (TrainingConfiguration::fields and the graph
// plan's field_pins, in pin order), the model forced onto the graph runtime,
// the plan's data pin left unset, each input pin's sample shape (the text
// [tokens], the speaker one id) reaching its layer.
//
// The acceptance graph (the design's Q4 (b), with the audio pooled straight
// from the Mel Spectrogram): text -> Embedding -> Global Avg Pool, audio ->
// Mel Spectrogram -> Global Avg Pool, Concatenate -> Dense -> Cross Entropy
// on the speaker pin; the Data Split gives the split, the Data Loader the
// batch settings and the parts (paired_speech_graph_test_util.h).
// It compiles; ResolveRun takes the host's media recipe for it (the Engine's
// speech recipe), and with none names the set, never reading a table in its
// place.
//
// What a run cannot read is refused at Compile, each by its words, in a case
// of its own: the speaker pin wired while the set has no speakers; the
// durations pin wired in Align mode; a padded target into a loss that reads
// every position (durations into Cross Entropy, an extension loss); a pin both
// input and target; a Data Loader whose pins do not fit its source (Data and
// Labels for paired speech, the parts for a table or for no source, the parts
// of one set read from two Data Loaders); a wired Validation Dataset; a wired speaker with speakers
// that have no Train rows; an Embedding smaller than the text's vocabulary or
// the speaker count; a second loss (today's words); no feature node on the
// audio, and an Audio Augmentation (the recordings batcher's own words); metric
// learning (a Pair or Triplet Dataset Builder).
//
// Each padded part's lengths reach the layers its pin feeds, and only those
// (commit 3): the text's an LSTM and a pool after its Embedding, the audio's
// a pool after its Mel Spectrogram; the speaker (no padding) starts no walk,
// and a branch of one step broadcast over another's steps passes none on; a
// layer that reads lengths and that two parts reach is refused, naming both.
//
// A padded target into the four regression losses (TOFIX251 251.14): the
// durations and the audio compile, the durations with log(1 + target) too;
// refused by name: a prediction with other values a step than the target, a
// none reduction, log(1 + target) of the audio, the text as numbers.
//
// A model that does not read the audio (TOFIX251 251.14, Q15 R1): the
// feature node linked straight from the audio pin, its output unlinked, gives
// the frames and joins neither the plan nor the layers, with an Info issue
// on it; two such nodes are refused by name; none keeps the refusal; one the
// model reads is used, and an unread one beside it named as not read.
//
// The set's facts (longest text, speakers, the Train rows' fits, unseen
// counts) are kept between compiles by the manifest's fingerprint, its
// usable rows, the split and lowercase: a second compile does not work them
// out again, a changed split, lowercase, manifest or usable rows (the same
// fingerprint) does, and a manifest without a fingerprint is worked out on
// each compile.
//
// No dataset files: the compile reads the set through the dataset catalog
// (graph_compiler_dataset_hooks.h), here a manifest of 16 rows made in the
// test. Links only cyxwiz-training-core, as the Server Node does.

#include "paired_speech_graph_test_util.h"

#include "../src/core/data_parts.h"
#include "../src/core/audio_manifest.h"
#include "../src/core/extension_node_contract.h"
#include "../src/core/extension_node_registry.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/graph_compiler_dataset_hooks.h"
#include "../src/core/graph_node_factory.h"
#include "../src/core/loss_node_types.h"
#include "../src/core/paired_speech_text.h"
#include "../src/core/run_resolver.h"
#include "../src/core/sequence_length_readers.h"

#include <algorithm>
#include <cctype>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace {

using cyxwiz::test::paired_graph::Acceptance;
using cyxwiz::test::paired_graph::AcceptanceGraph;
using cyxwiz::test::paired_graph::Compile;
using cyxwiz::test::paired_graph::DurationsGraph;
using cyxwiz::test::paired_graph::ErrorsOf;
using cyxwiz::test::paired_graph::Graph;
using cyxwiz::test::paired_graph::PairedBase;
using cyxwiz::test::paired_graph::Params;
using cyxwiz::test::paired_graph::T;
int failures = 0;

void Check(bool condition, const std::string& message) {
    std::cout << "  " << (condition ? "ok  " : "FAIL") << " " << message << "\n";
    if (!condition) ++failures;
}

bool Has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

// Rows 0-7 are Train, 8-11 Validation and 12-15 Test: the Data Split below
// takes 50 / 25 / 25 in file order (Shuffle off).
const char* const kTexts[16] = {"the cat sat",    "a dog ran",      "we sing",     "hello there",
                                "red sky",        "blue sea",       "old tree",    "my hat",
                                "the dog sat",    "a cat ran",      "we ran",      "hello sky",
                                "red sea",        "blue tree",      "old hat",     "my cat"};

// The speakers row by row: A, B, C in turn, so every speaker has Train rows;
// `unseen_last` gives the last `unseen_last` rows a speaker D (Test rows only).
// Its fingerprint names both, as the loader's covers the speakers.

std::shared_ptr<const cyxwiz::AudioManifest> Manifest(bool speakers = true, size_t unseen_last = 0) {
    auto manifest = std::make_shared<cyxwiz::AudioManifest>();
    manifest->paired = true;
    manifest->fingerprint = "speakers " + std::to_string(speakers) + ", unseen " + std::to_string(unseen_last);
    manifest->columns = {"file", "text", speakers ? "speaker" : "", "durations"};
    for (size_t i = 0; i < 16; ++i) {
        cyxwiz::AudioManifestRow row;
        row.path = "clip" + std::to_string(i) + ".wav";
        row.sample_rate = 8000;
        row.channels = 1;
        row.frames = 1500 + 30 * static_cast<int64_t>(i);
        row.rms = 0.1;
        row.text = kTexts[i];
        if (speakers) row.speaker = i + unseen_last >= 16 ? "D" : std::string(1, static_cast<char>('A' + i % 3));
        row.line = i + 2;
        manifest->rows.push_back(row);
    }
    return manifest;
}

// The catalog and hooks of a host where `name` is loaded paired speech (and
// every other name a loaded audio set), all read through `manifest`.
void Install(std::shared_ptr<const cyxwiz::AudioManifest> manifest) {
    cyxwiz::GraphCompilerDatasetHooks hooks;
    hooks.is_dataset_registered = [](const std::string&) { return true; };
    hooks.labels_from_structure = [](const std::string& category) -> std::optional<bool> {
        return category == "audio" || category == "paired_speech";
    };
    hooks.preprocessing_domain = [](const std::string& category) -> std::optional<cyxwiz::PreprocessingDomain> {
        if (category == "audio" || category == "paired_speech") return cyxwiz::PreprocessingDomain::Audio;
        return std::nullopt;
    };
    cyxwiz::SetGraphCompilerDatasetHooks(hooks);
    cyxwiz::GraphDatasetCatalog catalog;
    catalog.is_kind = [](const std::string&, cyxwiz::GraphDatasetKind kind) {
        return kind == cyxwiz::GraphDatasetKind::Audio;
    };
    catalog.audio_clips = [manifest](const std::string&) -> std::optional<cyxwiz::GraphAudioClips> {
        int64_t longest = 0, shortest = 0;
        for (const auto& row : manifest->rows) {
            longest = std::max(longest, row.frames);
            shortest = shortest == 0 ? row.frames : std::min(shortest, row.frames);
        }
        return cyxwiz::GraphAudioClips{8000, longest, cyxwiz::AudioClipMode::Whole, shortest, manifest};
    };
    cyxwiz::SetGraphDatasetCatalog(catalog);
}

// A host where nothing is loaded yet: no dataset is registered and no
// recordings are read.
void InstallNotLoaded() {
    cyxwiz::GraphCompilerDatasetHooks hooks;
    hooks.is_dataset_registered = [](const std::string&) { return false; };
    hooks.labels_from_structure = [](const std::string& category) -> std::optional<bool> {
        return category == "audio" || category == "paired_speech";
    };
    hooks.preprocessing_domain = [](const std::string& category) -> std::optional<cyxwiz::PreprocessingDomain> {
        if (category == "audio" || category == "paired_speech") return cyxwiz::PreprocessingDomain::Audio;
        return std::nullopt;
    };
    cyxwiz::SetGraphCompilerDatasetHooks(hooks);
    cyxwiz::GraphDatasetCatalog catalog;
    catalog.is_kind = [](const std::string&, cyxwiz::GraphDatasetKind kind) {
        return kind == cyxwiz::GraphDatasetKind::Audio;
    };
    catalog.audio_clips = [](const std::string&) -> std::optional<cyxwiz::GraphAudioClips> { return std::nullopt; };
    cyxwiz::SetGraphDatasetCatalog(catalog);
}

// The node an Error with these words is on ("" when there is none).
std::string ErrorNode(const cyxwiz::TrainingConfiguration& config, const std::string& words) {
    for (const auto& issue : config.issues)
        if (issue.level == cyxwiz::IssueLevel::Error && Has(issue.message, words)) return issue.node_name;
    return {};
}

const char* RoleWord(cyxwiz::FieldRole role) {
    switch (role) {
        case cyxwiz::FieldRole::Input: return "input";
        case cyxwiz::FieldRole::Target: return "target";
        default: return "unwired";
    }
}

std::string Roles(const std::vector<cyxwiz::CompiledFieldPin>& fields) {
    std::string text;
    for (const auto& field : fields) text += (text.empty() ? "" : ", ") + field.name + " " + RoleWord(field.role);
    return text;
}

// The acceptance graph compiles; its parts are bound in pin order, the
// target is the speaker (not the first part), the plan carries the same
// binding and no data pin, the model runs on the graph runtime, and the
// text's Embedding reads [tokens] (the longest text, 11 characters).
// ResolveRun takes the host's media recipe for it; a host with none (the
// headless job) gets a recipe that names the set, not a table read instead.
void CheckAcceptanceGraphCompiles() {
    std::cout << "the acceptance graph\n";
    Install(Manifest());
    const Acceptance a = AcceptanceGraph();
    const auto config = Compile(a.g);
    Check(!config.HasErrors(), "it compiles: " + ErrorsOf(config));
    Check(Roles(config.fields) == "text input, speaker target, audio input, durations unwired",
          "each part bound by its pin, in pin order: " + Roles(config.fields));
    Check(config.HasFields() && config.losses.size() == 1 && config.losses.front().target_part == "speaker",
          "the target is the speaker pin, not the first part");
    bool kinds = config.fields.size() == 4;
    for (const auto& field : config.fields) {
        const bool padded = field.name != "speaker";
        const auto dtype = field.name == "audio"       ? cyxwiz::DataType::Float32
                           : field.name == "durations" ? cyxwiz::DataType::Int32
                                                       : cyxwiz::DataType::Int64;
        kinds = kinds && field.lengths_padded == padded && field.dtype == dtype &&
                field.pin_id == a.g.PinId(a.g.loader, field.name, false);
    }
    Check(config.field_node_id == a.g.loader && config.graph_plan.field_node_id == a.g.loader,
          "the parts are on the Data Loader the run batches by");
    Check(kinds, "each part's pin, padding and type: text Int64 padded, speaker Int64, audio Float32 padded, "
                 "durations Int32 padded");
    Check(config.graph_plan.field_pins == config.fields, "the graph plan carries the same binding");
    Check(config.graph_plan.data_pin_id == -1, "the plan has no data pin (not the text pin by default)");
    Check(config.RunsOnGraphRuntime(), "the model runs on the graph runtime");
    Check(config.audio_preprocessing.has_feature_node, "the audio's Mel Spectrogram is read as its features");
    const auto embedding = std::find_if(config.layers.begin(), config.layers.end(), [&](const cyxwiz::CompiledLayer& l) {
        return l.node_id == a.text_embedding;
    });
    Check(embedding != config.layers.end() && embedding->input_shape == std::vector<size_t>{11},
          "the text's Embedding reads [tokens], the longest text's 11 characters");
    cyxwiz::RunDatasets host;
    host.media = [](const cyxwiz::TrainingConfiguration&, const std::string& name) -> std::optional<cyxwiz::TrainingRecipe> {
        if (name != "speech") return std::nullopt;
        return cyxwiz::MakeTrainingRecipe("the host's speech recipe", "",
                                          [](cyxwiz::TrainingConfiguration, int, std::string&) { return nullptr; });
    };
    const auto recipe = cyxwiz::ResolveRun(config, host);
    Check(recipe && recipe.task_name == "the host's speech recipe", "Train and Run Test take the host's recipe for it");
    // Without one (the headless job), the set is named, not looked up as a table.
    host.media = {};
    const auto none = cyxwiz::ResolveRun(config, host);
    Check(!none && none.error == "the paired speech set 'speech' is not loaded; Apply its Data Input first",
          "a host without a speech recipe names the set: " + none.error);
}

// (a) The speaker pin wired while the set has no speakers.
void CheckSpeakerWithoutSpeakers() {
    std::cout << "a speaker pin without speakers\n";
    Install(Manifest(/*speakers=*/false));
    const auto config = Compile(AcceptanceGraph().g);
    Check(ErrorNode(config, "The speaker pin is wired, but the set has no speaker column: pick its speaker column on "
                            "'Speech', or unwire the pin") == "Speech",
          "refused on the Data Input: " + ErrorsOf(config));
}

// (b) The durations pin wired in Align mode (the default); (c) a padded
// target: the durations from a column as the loss's target.
void CheckDurationsAndPaddedTarget() {
    std::cout << "durations in Align mode, and a padded target\n";
    Install(Manifest());
    const auto align = Compile(AcceptanceGraph("durations").g);
    Check(ErrorNode(align, "In Align mode the durations come from a Monotonic Alignment node, not from 'Speech': "
                           "wire the Monotonic Alignment node's Durations output where the durations pin goes, or "
                           "choose From a column on 'Speech'.") == "Speech",
          "durations in Align mode refused on the Data Input: " + ErrorsOf(align));
    const auto column = Compile(AcceptanceGraph("durations", {{"audio_durations", "column"}}).g);
    Check(!Has(ErrorsOf(column), "In Align mode"), "from a column, durations are read");
    Check(ErrorNode(column, "'Loss' reads every position of its targets, and the durations target is padded after "
                            "each row's text. Losses that read each row's length: MSE, L1, Smooth L1 and Huber "
                            "Loss") == "Loss",
          "a padded target into Cross Entropy refused on the loss: " + ErrorsOf(column));
}

// text -> Embedding -> TimeDistributed `units` ('Head') -> the loss
// (`loss_type`, "Loss"), and `target` to its Targets: the durations from a
// column straight from their pin (with a Mel the model does not read, whose
// frames they are counted in), the audio through a Mel Spectrogram of 12
// bins (the batcher's features).
Graph PaddedTargetGraph(const std::string& target, size_t units, T loss_type, const Params& loss_params = {}) {
    Graph g = PairedBase({{"audio_durations", "column"}}, "speech", {}, {}, loss_type);
    for (const auto& [key, value] : loss_params) g.Node(g.loss).parameters[key] = value;
    const int embedding = g.Add(T::Embedding, "Text embedding", {{"num_embeddings", "64"}, {"embedding_dim", "8"}});
    const int head = g.Add(T::TimeDistributed, "Head", {{"units", std::to_string(units)}});
    g.Field("text", embedding);
    g.Link(embedding, head);
    g.Link(head, g.loss, 0, 0);
    if (target == "audio") {
        const int mel = g.Add(T::MelSpectrogram, "Mel", {{"n_fft", "256"}, {"hop_length", "128"}, {"n_mels", "12"}});
        g.Field("audio", mel);
        g.Link(mel, g.loss, 0, 1);
    } else {
        g.Field(target, g.loss, 1);
        if (target == "durations")
            g.Field("audio", g.Add(T::MelSpectrogram, "Mel", {{"n_fft", "256"}, {"hop_length", "128"}, {"n_mels", "12"}}));
    }
    return g;
}

class NoLossFactory final : public cyxwiz::ITensorLossFactory {
public:
    std::unique_ptr<cyxwiz::Loss> CreateLoss(const std::map<std::string, std::string>&,
                                             std::string& error) const override {
        error = "not built in this test";
        return nullptr;
    }
};

// A padded target into a loss that reads each row's length (TOFIX251 251.14).
void CheckPaddedTargetIntoRegression() {
    std::cout << "a padded target into a loss that reads each row's length\n";
    Install(Manifest());
    const auto durations = Compile(PaddedTargetGraph("durations", 1, T::MSELoss));
    Check(!durations.HasErrors(), "durations into MSE Loss, a [tokens, 1] prediction: " + ErrorsOf(durations));
    Check(durations.losses.size() == 1 && durations.losses.front().target_part == "durations" &&
              durations.losses.front().target_padded,
          "the target is the padded durations part");
    const auto logged = Compile(PaddedTargetGraph("durations", 1, T::HuberLoss, {{"targets", "log1p"}}));
    Check(!logged.HasErrors() && cyxwiz::LossTargetsLog1p(logged.loss_params),
          "durations as log(1 + target) into Huber Loss: " + ErrorsOf(logged));
    const auto audio = Compile(PaddedTargetGraph("audio", 12, T::L1Loss, {{"reduction", "sum"}}));
    Check(!audio.HasErrors(), "the audio's 12 bins into L1 Loss, summed: " + ErrorsOf(audio));

    const auto wide = Compile(PaddedTargetGraph("audio", 80, T::MSELoss));
    Check(ErrorNode(wide, "'Head' gives 80 values a step, and the audio target has 12 bins") == "Loss",
          "80 values a step against 12 bins refused: " + ErrorsOf(wide));
    const auto three = Compile(PaddedTargetGraph("durations", 3, T::SmoothL1Loss));
    Check(ErrorNode(three, "'Head' gives 3 values a step, and the durations target has 1 value a step") == "Loss",
          "3 values a step against the durations refused: " + ErrorsOf(three));
    const auto none = Compile(PaddedTargetGraph("durations", 1, T::MSELoss, {{"reduction", "none"}}));
    Check(ErrorNode(none, "Reduction none gives a value per step; training needs one number: choose mean or sum") ==
              "Loss",
          "reduction none on a padded target refused: " + ErrorsOf(none));
    const auto audio_log = Compile(PaddedTargetGraph("audio", 12, T::MSELoss, {{"targets", "log1p"}}));
    Check(ErrorNode(audio_log, "'Loss' takes log(1 + target) of a paired speech set's durations only, and its target "
                               "is the audio part: set Targets to as they are") == "Loss",
          "log(1 + target) of the audio refused: " + ErrorsOf(audio_log));
    const auto text = Compile(AcceptanceGraph("text", {}, "64", PairedBase({}, "speech", {}, {}, T::MSELoss)).g);
    Check(ErrorNode(text, "The text target holds token ids, which are classes, and 'Loss' would learn them as "
                          "numbers") == "Loss",
          "the text into MSE Loss refused: " + ErrorsOf(text));

    // An extension loss reads every position of its targets.
    std::string error;
    auto registration = cyxwiz::ExtensionNodeRegistry::Registration{};
    registration.descriptor.provider_id = "test.paired";
    registration.descriptor.type_name = "Masked";
    registration.descriptor.kind = cyxwiz::ExtensionNodeKind::Loss;
    registration.descriptor.loss_target = cyxwiz::ExtensionLossTarget::Continuous;
    registration.descriptor.metadata.name = "Masked";
    cyxwiz::SetExtensionLossPorts(registration.descriptor.metadata);
    registration.descriptor.source_path = "test://test.paired";
    registration.loss_factory = std::make_shared<NoLossFactory>();
    Check(cyxwiz::ExtensionNodeRegistry::Instance().Register(std::move(registration), error),
          "the extension loss registers: " + error);
    Graph g = PaddedTargetGraph("durations", 1, T::MSELoss);
    ::gui::MLNode extension = ::gui::CreateExtensionGraphNode("test.paired:Masked", g.next_node, g.next_pin);
    extension.name = "Masked";
    for (auto& link : g.links) {
        if (link.to_node == g.loss) {
            const size_t index = link.to_pin == g.Node(g.loss).inputs.at(0).id ? 0 : 1;
            link.to_node = extension.id;
            link.to_pin = extension.inputs.at(index).id;
        }
        if (link.from_node == g.loss) {
            link.from_node = extension.id;
            link.from_pin = extension.outputs.at(0).id;
        }
    }
    g.nodes.erase(std::remove_if(g.nodes.begin(), g.nodes.end(), [&](const ::gui::MLNode& n) { return n.id == g.loss; }),
                  g.nodes.end());
    g.loss = extension.id;
    g.nodes.push_back(std::move(extension));
    const auto masked = Compile(g);
    Check(ErrorNode(masked, "'Masked' reads every position of its targets, and the durations target is padded after "
                            "each row's text") == "Masked",
          "a padded target into an extension loss refused: " + ErrorsOf(masked));
    cyxwiz::ExtensionNodeRegistry::Instance().RemoveByProvider("test.paired");
}

// (d) A pin both input and target: the speaker through an Embedding into the
// model and to the loss's targets. With 2 Embedding rows for 3 speakers it is
// also too small (g, the speaker).
void CheckBothInputAndTarget() {
    std::cout << "a pin both input and target; the speaker's Embedding size\n";
    Install(Manifest());
    for (const std::string rows : {"16", "2"}) {
        Acceptance a = AcceptanceGraph();
        const int speaker_embedding =
            a.g.Add(T::Embedding, "Speaker embedding", {{"num_embeddings", rows}, {"embedding_dim", "4"}});
        a.g.Field("speaker", speaker_embedding);
        // Join -> Join speaker (with the speaker's vector) -> Scores.
        a.g.links.erase(std::remove_if(a.g.links.begin(), a.g.links.end(), [&](const gui::NodeLink& link) {
                            return link.from_node == a.concat && link.to_node == a.scores;
                        }),
                        a.g.links.end());
        const int join_speaker = a.g.Add(T::Concatenate, "Join speaker", {{"dim", "1"}});
        a.g.Link(a.concat, join_speaker, 0, 0);
        a.g.Link(speaker_embedding, join_speaker, 0, 1);
        a.g.Link(join_speaker, a.scores);
        const auto config = Compile(a.g);
        Check(ErrorNode(config, "'Loss \xC2\xB7 speaker' reads the speaker as its target, and its prediction is made "
                                "from the speaker: a model that reads its own target learns to copy it") == "Loss",
              "both input and target refused on the loss (" + rows + " rows): " + ErrorsOf(config));
        const std::string small = "'Speaker embedding' has 2 rows (num_embeddings), and the Train rows have 3 "
                                  "speakers: set num_embeddings to at least 3";
        Check(Has(ErrorsOf(config), small) == (rows == "2"),
              rows == "2" ? "a speaker Embedding of 2 rows for 3 speakers refused" : "16 rows for 3 speakers pass");
    }
}

// A Data Loader whose pins do not fit its source (TOFIX251 251.13b, design
// 4.1), refused by its words on the node to change: C1 Data and Labels from a
// paired speech set; C2 the parts from a table; C3 the parts, wired, with no
// Data Input upstream; C4 the parts of one set read from a second Data
// Loader. The acceptance graph compiles through a Data Split and with its
// Data Input linked straight to the Data Loader, the parts on that Data
// Loader either way.
void CheckLoaderParts() {
    std::cout << "a Data Loader's pins and its source\n";
    Install(Manifest());

    // C1: Data into the model and Labels as the target, from a paired set.
    Graph data = PairedBase();
    auto& loader = data.Node(data.loader);
    loader.parameters.erase(cyxwiz::kPinsParameter);
    gui::BuildDataLoaderOutputs(loader, data.next_pin);
    const int mel = data.Add(T::MelSpectrogram, "Mel", {{"n_fft", "256"}, {"hop_length", "128"}, {"n_mels", "12"}});
    const int pool = data.Add(T::GlobalAvgPool, "Audio pool");
    const int scores = data.Add(T::Dense, "Scores", {{"units", "3"}});
    data.Link(data.loader, mel);
    data.Link(mel, pool);
    data.Link(pool, scores);
    data.Link(scores, data.loss, 0, 0);
    data.Link(data.loader, data.loss, 1, 1);
    const auto c1 = Compile(data);
    Check(ErrorNode(c1, "'Loader' gives Data and Labels, and 'Speech' holds recordings with their texts, which "
                        "leave the Data Loader by a pin each: choose Match to the data again in its Properties, then "
                        "wire the pins") == "Loader",
          "C1: Data and Labels from a paired set refused on the Data Loader: " + ErrorsOf(c1));
    Check(!c1.HasFields() && c1.field_node_id == -1, "C1: no part is bound");

    // C2: the parts wired, and the source a table.
    Acceptance table = AcceptanceGraph();
    table.g.Node(table.g.speech).parameters["file_category"] = "tabular";
    const auto c2 = Compile(table.g);
    Check(ErrorNode(c2, "'Mel' reads the pin 'audio' of 'Loader', and a pin with a name goes straight to the model, to "
                        "a loss or to a Normalize: remove it, or put it before the Data Split.") == "Mel",
          "C2: a table's sound through a Mel after the Data Loader refused on the Mel: " + ErrorsOf(c2));

    // C3: the parts wired, and no Data Input upstream.
    Acceptance lone = AcceptanceGraph();
    lone.g.links.erase(std::remove_if(lone.g.links.begin(), lone.g.links.end(),
                                      [&](const gui::NodeLink& link) { return link.from_node == lone.g.speech; }),
                       lone.g.links.end());
    const auto c3 = Compile(lone.g);
    Check(ErrorNode(c3, "'Speech' is paired speech, and no Data Loader reaches it: its parts leave by a Data Loader. "
                        "Link it to a Data Split and then a Data Loader, or straight to a Data Loader") == "Speech",
          "C3: the parts with no source refused on the Data Input: " + ErrorsOf(c3));

    // A recording is read whole: a cut of its steps would not be made. A text's is.
    const auto cut = [](const char* type) {
        std::vector<cyxwiz::DataPin> pins = cyxwiz::RecordingPins(cyxwiz::test::paired_graph::kColumns);
        for (cyxwiz::DataPin& of : pins)
            if (of.type == type) of.cut_after = 5;
        Acceptance graph = AcceptanceGraph();
        graph.g.Node(graph.g.loader).parameters[cyxwiz::kPinsParameter] = cyxwiz::PinsText(pins);
        return Compile(graph.g);
    };
    const auto sound = cut(cyxwiz::kSoundType), words = cut(cyxwiz::kTextType);
    Check(ErrorNode(sound, "The pin 'audio' is cut after 5 steps, and recordings are read whole: set its Cut after to never.") == "Loader",
          "a cut of the sound's pin is refused on the Data Loader: " + ErrorsOf(sound));
    Check(!words.HasErrors(), "and a cut of the text's is not: " + ErrorsOf(words));

    // C4: a second Data Loader gives the same set's parts, one of them wired.
    Acceptance two = AcceptanceGraph();
    const int second = two.g.Add(T::DataLoader, "Loader 2",
                                 {{"batch_size", "4"}, {cyxwiz::kPinsParameter, cyxwiz::PinsText(cyxwiz::RecordingPins(cyxwiz::test::paired_graph::kColumns))}});
    two.g.Link(two.g.split, second);
    const int extra = two.g.Add(T::Dense, "Extra", {{"units", "3"}});
    two.g.LinkPins(second, two.g.PinId(second, "speaker", false), extra, two.g.Node(extra).inputs.at(0).id);
    const auto c4 = Compile(two.g);
    Check(ErrorNode(c4, "'Loader 2' gives the parts of 'Speech' too, and the run batches by 'Loader': read the "
                        "parts from one Data Loader") == "Loader 2",
          "C4: the parts read from a second Data Loader refused on it: " + ErrorsOf(c4));
    Check(c4.field_node_id == two.g.loader, "C4: the run's parts stay on the first Data Loader reached");

    // Straight: Data Input -> Data Loader, no Data Split.
    Acceptance straight = AcceptanceGraph();
    straight.g.links.erase(std::remove_if(straight.g.links.begin(), straight.g.links.end(),
                                          [&](const gui::NodeLink& link) {
                                              return link.from_node == straight.g.speech ||
                                                     link.from_node == straight.g.split;
                                          }),
                           straight.g.links.end());
    straight.g.nodes.erase(std::remove_if(straight.g.nodes.begin(), straight.g.nodes.end(),
                                          [&](const gui::MLNode& node) { return node.id == straight.g.split; }),
                           straight.g.nodes.end());
    straight.g.Link(straight.g.speech, straight.g.loader);
    const auto direct = Compile(straight.g);
    Check(!direct.HasErrors(), "the acceptance graph compiles with no Data Split: " + ErrorsOf(direct));
    Check(direct.field_node_id == straight.g.loader && direct.fields.size() == 4 &&
              direct.fields.front().pin_id == straight.g.PinId(straight.g.loader, "text", false),
          "and its parts are on the Data Loader's pins");
}

// C5: a paired speech Data Input that no Data Loader reaches is refused by
// name, on the Data Input, through a Data Split or with nothing after it.
void CheckNoDataLoader() {
    std::cout << "a paired speech Data Input that no Data Loader reaches\n";
    Install(Manifest());
    const std::string words = "'Speech' is paired speech, and no Data Loader reaches it: its parts leave by a Data "
                              "Loader. Link it to a Data Split and then a Data Loader, or straight to a Data Loader";
    Graph split_only = PairedBase();
    split_only.links.erase(std::remove_if(split_only.links.begin(), split_only.links.end(),
                                          [&](const gui::NodeLink& link) { return link.to_node == split_only.loader; }),
                           split_only.links.end());
    split_only.nodes.erase(std::remove_if(split_only.nodes.begin(), split_only.nodes.end(),
                                          [&](const gui::MLNode& node) { return node.id == split_only.loader; }),
                           split_only.nodes.end());
    const auto through_split = Compile(split_only);
    Check(ErrorNode(through_split, words) == "Speech",
          "C5: a Data Split and no Data Loader, refused on the Data Input: " + ErrorsOf(through_split));
    Graph alone = split_only;
    alone.links.erase(std::remove_if(alone.links.begin(), alone.links.end(),
                                     [&](const gui::NodeLink& link) { return link.from_node == alone.speech; }),
                      alone.links.end());
    const auto nothing_after = Compile(alone);
    Check(ErrorNode(nothing_after, words) == "Speech",
          "C5: nothing after the Data Input, refused on it: " + ErrorsOf(nothing_after));
    const auto with_loader = Compile(AcceptanceGraph().g);
    Check(ErrorNode(with_loader, "no Data Loader reaches it").empty(), "a Data Loader reached: no such refusal");
}

// Before the recordings are loaded the audio's frames (and the text's
// length) are unknown: Compile says on the Data Input, in the words every
// kind of data has, that it is not loaded, and reports no shape error that
// follows from it (the Join of the text and audio branches). The canvas's
// compile, which allows data not loaded, reports nothing.
void CheckNotLoaded() {
    std::cout << "the recordings not loaded yet\n";
    InstallNotLoaded();
    const auto never_applied = Compile(AcceptanceGraph("speaker", {{"data_loaded", "false"}}).g);
    Check(ErrorNode(never_applied, "Data is not loaded - open the node and click Apply") == "Speech",
          "not loaded: the Data Input's words, on it: " + ErrorsOf(never_applied));
    for (const auto& issue : never_applied.issues)
        Check(issue.level != cyxwiz::IssueLevel::Error || issue.node_name == "Speech",
              "not loaded: no follow-on error elsewhere: [" + issue.node_name + "] " + issue.message);
    const auto wiped = Compile(AcceptanceGraph().g);
    Check(ErrorNode(wiped, "is marked loaded but missing from registry") == "Speech" &&
              ErrorNode(wiped, "Concatenate").empty(),
          "marked loaded, gone from the registry: the Data Input's words, no Concatenate error: " + ErrorsOf(wiped));
    const auto canvas = cyxwiz::GraphCompiler{}.Compile(AcceptanceGraph().g.nodes, AcceptanceGraph().g.links, true);
    Check(!canvas.HasErrors(), "the canvas's compile with the data not loaded: no error: " + ErrorsOf(canvas));
    Install(Manifest());
    const auto loaded = Compile(AcceptanceGraph().g);
    Check(!loaded.HasErrors(), "loaded again: it compiles: " + ErrorsOf(loaded));
}

// (h) A Validation Dataset wired to the Data Split.
void CheckWiredValidationSet() {
    std::cout << "a wired Validation Dataset\n";
    Install(Manifest());
    Acceptance a = AcceptanceGraph();
    const int other = a.g.Add(T::DataInput, "More speech", {{"file_category", "paired_speech"},
                                                            {"dataset_name", "more"},
                                                            {"data_loaded", "true"},
                                                            {"configured", "true"}});
    a.g.LinkPins(other, a.g.Node(other).outputs.at(0).id, a.g.split,
                 a.g.PinId(a.g.split, "Validation Dataset", true));
    const auto config = Compile(a.g);
    Check(ErrorNode(config, "'Speech' is paired speech, and a Validation or Test Dataset wired to the Data Split is "
                            "not read for it yet: unwire it, and let the Data Split's ratios give the Validation and "
                            "Test rows") == "Split",
          "refused on the Data Split: " + ErrorsOf(config));
}

// (f) A wired speaker with speakers that have no Train rows: the last 4 rows
// (Test) are speaker D.
void CheckUnseenSpeakers() {
    std::cout << "speakers with no Train rows\n";
    Install(Manifest(/*speakers=*/true, /*unseen_last=*/4));
    const auto config = Compile(AcceptanceGraph().g);
    Check(ErrorNode(config, "4 Test recordings have speakers with no Train rows (id -1). The speaker pin needs every "
                            "speaker in Train: split by another column than the speaker, or leave the speaker pin "
                            "unwired.") == "Speech",
          "refused on the Data Input, with the count: " + ErrorsOf(config));
    Install(Manifest(/*speakers=*/true, /*unseen_last=*/4));
    const auto unwired = Compile(AcceptanceGraph(/*target=*/"").g);
    Check(!Has(ErrorsOf(unwired), "with no Train rows"), "the speaker pin unwired, unseen speakers are not refused");
}

// (g) The text's Embedding smaller than the vocabulary: the Train rows'
// characters (rows 0-7, lower case) and the 4 special tokens.
void CheckTextEmbeddingSize() {
    std::cout << "the text's Embedding size\n";
    Install(Manifest());
    std::set<char> characters;
    for (size_t i = 0; i < 8; ++i)
        for (const char c : std::string(kTexts[i])) characters.insert(static_cast<char>(std::tolower(c)));
    const std::string tokens = std::to_string(characters.size() + 4);
    const auto small = Compile(AcceptanceGraph("speaker", {}, "3").g);
    Check(ErrorNode(small, "'Text embedding' has 3 rows (num_embeddings), and the text has " + tokens +
                               " tokens (the Train rows' characters and 4 special ones): set num_embeddings to at "
                               "least " + tokens) == "Text embedding",
          "refused on the Embedding, naming " + tokens + ": " + ErrorsOf(small));
    const auto enough = Compile(AcceptanceGraph("speaker", {}, tokens).g);
    Check(!Has(ErrorsOf(enough), "rows (num_embeddings)"), "exactly " + tokens + " rows pass");
}

// The audio straight into the model (no feature node), or through an Audio
// Augmentation before the Mel Spectrogram: the recordings batcher refuses both,
// and Compile refuses them first, in the same words.
void CheckFeaturesAsTheBatcherReads() {
    std::cout << "the audio's features as the batcher reads them\n";
    Install(Manifest());
    Acceptance raw = AcceptanceGraph();
    int mel = -1, audio_pool = -1;
    for (const auto& node : raw.g.nodes) {
        if (node.type == T::MelSpectrogram) mel = node.id;
        if (node.name == "Audio pool") audio_pool = node.id;
    }
    raw.g.links.erase(std::remove_if(raw.g.links.begin(), raw.g.links.end(), [&](const gui::NodeLink& link) {
                          return link.to_node == mel || link.from_node == mel;
                      }),
                      raw.g.links.end());
    raw.g.nodes.erase(std::remove_if(raw.g.nodes.begin(), raw.g.nodes.end(),
                                     [&](const gui::MLNode& node) { return node.id == mel; }),
                      raw.g.nodes.end());
    raw.g.Field("audio", audio_pool);
    const auto without = Compile(raw.g);
    Check(ErrorNode(without, "'Speech': " + cyxwiz::PairedSpeechFeaturesRefusal(false, false)) == "Speech",
          "no feature node refused on the Data Input, in the batcher's words: " + ErrorsOf(without));
    Check(Has(cyxwiz::PairedSpeechFeaturesRefusal(false, false),
              "link the Data Loader's audio pin to a Mel Spectrogram (or another feature node), whose frames count "
              "the durations. When the model does not read the audio, its output can stay unlinked"),
          "the words name the feature node to link, and that its output can stay unlinked");

    Acceptance augmented = AcceptanceGraph();
    for (const auto& node : augmented.g.nodes)
        if (node.type == T::MelSpectrogram) mel = node.id;
    augmented.g.links.erase(std::remove_if(augmented.g.links.begin(), augmented.g.links.end(),
                                           [&](const gui::NodeLink& link) { return link.to_node == mel; }),
                            augmented.g.links.end());
    const int augmentation = augmented.g.Add(T::AudioAugmentation, "Augment");
    augmented.g.Field("audio", augmentation);
    augmented.g.Link(augmentation, mel);
    const auto with = Compile(augmented.g);
    Check(ErrorNode(with, "'Augment': " + cyxwiz::PairedSpeechFeaturesRefusal(true, true)) == "Augment",
          "an Audio Augmentation refused on its node, in the batcher's words: " + ErrorsOf(with));
}

// The node an issue of `level` with these words is on ("" when there is none).
std::string IssueNode(const cyxwiz::TrainingConfiguration& config, cyxwiz::IssueLevel level, const std::string& words) {
    for (const auto& issue : config.issues)
        if (issue.level == level && Has(issue.message, words)) return issue.node_name;
    return {};
}

// A model that does not read the audio (TOFIX251 251.14, Q15 R1): the
// feature node linked straight from the audio pin, its output unlinked, gives
// the frames the durations are counted in. It is read as a path node's, joins
// neither the path nor the model, and is named in an Info issue. Two such
// nodes are refused by name; none keeps the refusal, in words that say what
// to link; a feature node the model reads is used, and an unread one beside
// it named as not read. A Normalize after the unread node is not applied.
void CheckUnreadFeatureNode() {
    std::cout << "a feature node the model does not read\n";
    Install(Manifest());
    Graph one = DurationsGraph({{T::MelSpectrogram, "Mel"}});
    const int mel = one.nodes.back().id;
    const auto config = Compile(one);
    Check(!config.HasErrors(), "a durations model with an unread Mel compiles: " + ErrorsOf(config));
    const auto& sound = config.audio_preprocessing;
    Check(sound.has_feature_node && sound.feature_node_id == mel &&
              sound.feature_type == cyxwiz::AudioFeatureType::MelSpectrogram && sound.spec.n_mels == 12,
          "the Mel's settings give the frames");
    Check(config.input_shape.size() == 2 && config.input_shape[1] == 12,
          "the run's features are the Mel's 12 bins a frame");
    const bool in_plan = std::any_of(config.graph_plan.nodes.begin(), config.graph_plan.nodes.end(),
                                     [&](const cyxwiz::CompiledGraphNode& n) { return n.node_id == mel; });
    const bool in_layers = std::any_of(config.layers.begin(), config.layers.end(),
                                       [&](const cyxwiz::CompiledLayer& l) { return l.node_id == mel; });
    Check(!in_plan && !in_layers, "the Mel joins neither the plan nor the layers");
    Check(Roles(config.fields) == "text input, speaker unwired, audio unwired, durations target",
          "the audio stays unwired: " + Roles(config.fields));
    Check(IssueNode(config, cyxwiz::IssueLevel::Info,
                    "The model does not read 'Mel': its settings give each recording's frames, which durations are "
                    "counted in. Its output can stay unlinked") == "Mel",
          "an Info issue on the Mel says so");

    const auto two = Compile(DurationsGraph({{T::MelSpectrogram, "Mel"}, {T::Spectrogram, "Spectrogram"}}));
    Check(ErrorNode(two, "'Mel' and 'Spectrogram' are linked from the audio pin of 'Loader', and the model reads "
                         "neither: which one gives the frames durations are counted in is not clear. Keep one") ==
              "Loader",
          "two unread feature nodes refused on the Data Loader, by name: " + ErrorsOf(two));
    Check(!Has(ErrorsOf(two), cyxwiz::PairedSpeechFeaturesRefusal(false, false)),
          "and not also as a graph without a feature node");

    const auto none = Compile(DurationsGraph({}));
    Check(ErrorNode(none, "'Speech': " + cyxwiz::PairedSpeechFeaturesRefusal(false, false)) == "Speech",
          "no feature node at all is still refused, in words that say what to link: " + ErrorsOf(none));

    Acceptance read = AcceptanceGraph();
    read.g.Field("audio", read.g.Add(T::MelSpectrogram, "Spare mel",
                                     {{"n_fft", "512"}, {"hop_length", "256"}, {"n_mels", "20"}}));
    int path_mel = -1;
    for (const auto& node : read.g.nodes)
        if (node.name == "Mel") path_mel = node.id;
    const auto beside = Compile(read.g);
    Check(!beside.HasErrors() && beside.audio_preprocessing.feature_node_id == path_mel &&
              beside.audio_preprocessing.spec.n_mels == 12,
          "the Mel the model reads gives the frames: " + ErrorsOf(beside));
    Check(IssueNode(beside, cyxwiz::IssueLevel::Warning,
                    "'Spare mel' is not read: the frames come from 'Mel', which the model reads. Remove it") ==
              "Spare mel",
          "the unread one beside it is named as not read");

    // The model's first layer reads the text, not the features: a Dense on
    // the text ids is not told to put a Flatten before it.
    Graph dense = PairedBase();
    const int scores = dense.Add(T::Dense, "Scores", {{"units", "3"}});
    dense.Field("text", scores);
    dense.Link(scores, dense.loss, 0, 0);
    dense.Field("speaker", dense.loss, 1);
    dense.Field("audio", dense.Add(T::MelSpectrogram, "Mel", {{"n_fft", "256"}, {"hop_length", "128"}, {"n_mels", "12"}}));
    const auto text_first = Compile(dense);
    Check(text_first.audio_preprocessing.has_feature_node && !Has(ErrorsOf(text_first), "reads one row of values per"),
          "a layer on the text is not checked as one on the features: " + ErrorsOf(text_first));

    Graph normalized = DurationsGraph({{T::MelSpectrogram, "Mel"}});
    const int unread = normalized.nodes.back().id;
    normalized.Link(unread, normalized.Add(T::Normalize, "Scale"));
    const auto after = Compile(normalized);
    Check(after.audio_preprocessing.has_feature_node && !after.preprocessing.has_normalization,
          "a Normalize after the unread Mel is not applied");
}

// A paired speech batch is as long as its longest recording, and a paired
// set has no clip mode: a Flatten on the Mel frames is refused, and a Global
// Avg Pool that does not read the lengths warned about, in words that name no
// clip mode to choose.
void CheckWholeRecordingWords() {
    std::cout << "a layer that needs one number of frames\n";
    Install(Manifest());
    Acceptance a = AcceptanceGraph();
    int audio_pool = -1;
    for (const auto& node : a.g.nodes)
        if (node.name == "Audio pool") audio_pool = node.id;
    // Mel -> Flatten -> Join, in place of the audio's pool.
    const int flatten = a.g.Add(T::Flatten, "Audio flatten");
    for (auto& link : a.g.links) {
        if (link.to_node == audio_pool) {
            link.to_node = flatten;
            link.to_pin = a.g.Node(flatten).inputs.at(0).id;
        } else if (link.from_node == audio_pool) {
            link.from_node = flatten;
            link.from_pin = a.g.Node(flatten).outputs.at(0).id;
        }
    }
    const auto config = Compile(a.g);
    Check(ErrorNode(config, "'Audio flatten' needs every recording to have the same number of frames, and a paired "
                            "speech batch is as long as its longest recording: end the frames first with an LSTM, "
                            "GRU or RNN (return sequences off), a Global Avg / Max Pool or an Attentive Pool") ==
              "Audio flatten",
          "a Flatten on the frames refused, naming no clip mode: " + ErrorsOf(config));
    std::string all;
    for (const auto& issue : config.issues) all += issue.message + "; ";
    Check(!Has(all, "Head, Centre or Random") && !Has(all, "Whole clip"),
          "no message tells a paired set to choose a clip mode: " + all);
}

// The set's facts are kept between compiles: the graph compiles after each
// edit, and a set's split and fits are not worked out again until the
// manifest, the split or lowercase changes.
void CheckSetFactsKept() {
    std::cout << "the set's facts kept between compiles\n";
    const auto manifest = Manifest();
    Install(manifest);
    Acceptance a = AcceptanceGraph("speaker", {}, "3");
    const auto first = Compile(a.g);
    const size_t worked = cyxwiz::PairedSpeechSetFactsWorkedOut();
    const auto second = Compile(a.g);
    Check(cyxwiz::PairedSpeechSetFactsWorkedOut() == worked, "a second compile does not work the facts out again");
    Check(ErrorsOf(second) == ErrorsOf(first) && Has(ErrorsOf(second), "rows (num_embeddings)"),
          "and gives the same refusals: " + ErrorsOf(second));

    // Train is rows 0-3 now, without the 'b', 'k', 'm', 'u' and 'y' of rows 4-7.
    a.g.Node(a.g.split).parameters["train_ratio"] = "0.25";
    a.g.Node(a.g.split).parameters["val_ratio"] = "0.375";
    a.g.Node(a.g.split).parameters["test_ratio"] = "0.375";
    const auto split = Compile(a.g);
    Check(cyxwiz::PairedSpeechSetFactsWorkedOut() == worked + 1, "a changed split works them out again");
    Check(ErrorsOf(split) != ErrorsOf(first), "and its Train rows give another vocabulary: " + ErrorsOf(split));

    a.g.Node(a.g.speech).parameters["audio_lowercase"] = "false";
    Compile(a.g);
    Check(cyxwiz::PairedSpeechSetFactsWorkedOut() == worked + 2, "a changed lowercase works them out again");

    Install(Manifest(/*speakers=*/true, /*unseen_last=*/4));
    Compile(a.g);
    Check(cyxwiz::PairedSpeechSetFactsWorkedOut() == worked + 3, "a changed manifest works them out again");

    Install(manifest);
    a.g.Node(a.g.speech).parameters["audio_lowercase"] = "true";
    Compile(a.g);
    Check(cyxwiz::PairedSpeechSetFactsWorkedOut() == worked + 3, "the first manifest's facts with this split are kept");

    // The same files loaded at another rate: the fingerprint is the same, a
    // row the loader cannot resample is left out.
    auto fewer = std::make_shared<cyxwiz::AudioManifest>(*manifest);
    fewer->rows[1].unusable = "its rate cannot be resampled";
    Install(fewer);
    Compile(a.g);
    Check(cyxwiz::PairedSpeechSetFactsWorkedOut() == worked + 4,
          "the same fingerprint with a row left out works them out again");
    Compile(a.g);
    Check(cyxwiz::PairedSpeechSetFactsWorkedOut() == worked + 4, "and keeps them for its next compile");

    auto unmarked = std::make_shared<cyxwiz::AudioManifest>(*manifest);
    unmarked->fingerprint.clear();
    Install(unmarked);
    Compile(a.g);
    Compile(a.g);
    Check(cyxwiz::PairedSpeechSetFactsWorkedOut() == worked + 6,
          "a manifest without a fingerprint is worked out on each compile");
}

// The part whose lengths each layer reads, by layer name ("none" where it
// reads none).
std::string LengthsOf(const cyxwiz::TrainingConfiguration& config, const std::string& layer_name) {
    const auto input = cyxwiz::LayersSequenceLengthsInput(config);
    for (size_t i = 0; i < config.layers.size(); ++i)
        if (config.layers[i].name == layer_name)
            return input[i] && *input[i] < config.fields.size() ? config.fields[*input[i]].name : "none";
    return "no such layer";
}

// The acceptance graph with an LSTM (return sequences) between the text's
// Embedding and its pool: the LSTM and the text's pool read the text's
// lengths, the audio's pool the audio's; the Embeddings and the Dense none.
void CheckLengthsPerPart() {
    std::cout << "each part's lengths reach the layers its pin feeds\n";
    Install(Manifest());
    Acceptance a = AcceptanceGraph();
    int text_pool = -1;
    for (const auto& node : a.g.nodes)
        if (node.name == "Text pool") text_pool = node.id;
    a.g.links.erase(std::remove_if(a.g.links.begin(), a.g.links.end(), [&](const gui::NodeLink& link) {
                        return link.from_node == a.text_embedding && link.to_node == text_pool;
                    }),
                    a.g.links.end());
    const int lstm = a.g.Add(T::LSTM, "Text LSTM", {{"hidden_size", "8"}, {"num_layers", "1"}, {"return_sequences", "true"}});
    a.g.Link(a.text_embedding, lstm);
    a.g.Link(lstm, text_pool);
    const auto config = Compile(a.g);
    Check(!Has(ErrorsOf(config), "lengths: a layer masks by one"), "no layer is reached by two parts: " + ErrorsOf(config));
    Check(cyxwiz::RunHasSequenceLengths(config), "the run has lengths: the text and the audio are padded inputs");
    Check(LengthsOf(config, "Text LSTM") == "text", "the LSTM reads the text's lengths: " + LengthsOf(config, "Text LSTM"));
    Check(LengthsOf(config, "Text pool") == "text", "the text's pool reads the text's: " + LengthsOf(config, "Text pool"));
    Check(LengthsOf(config, "Audio pool") == "audio",
          "the audio's pool, after the Mel Spectrogram, reads the audio's: " + LengthsOf(config, "Audio pool"));
    Check(LengthsOf(config, "Text embedding") == "none" && LengthsOf(config, "Scores") == "none",
          "an Embedding and a Dense read none");
}

// The text and the audio added frame by frame into one LSTM: both parts'
// padded rows reach it, and a layer masks by one: refused on the LSTM in these
// words (the Mel's hop gives the 11 characters' 11 frames, so the shapes meet).
void CheckLayerReachedByTwoParts() {
    std::cout << "a layer reached by two parts' lengths\n";
    Install(Manifest());
    Graph g = PairedBase();
    const int embedding = g.Add(T::Embedding, "Text embedding", {{"num_embeddings", "64"}, {"embedding_dim", "8"}});
    const int mel = g.Add(T::MelSpectrogram, "Mel", {{"n_fft", "256"}, {"hop_length", "195"}, {"n_mels", "8"}});
    const int mix = g.Add(T::Add, "Mix");
    const int lstm = g.Add(T::LSTM, "Mixed LSTM", {{"hidden_size", "8"}, {"num_layers", "1"}, {"return_sequences", "true"}});
    const int pool = g.Add(T::GlobalAvgPool, "Pool");
    const int scores = g.Add(T::Dense, "Scores", {{"units", "3"}});
    g.Field("text", embedding);
    g.Field("audio", mel);
    g.Link(embedding, mix, 0, 0);
    g.Link(mel, mix, 0, 1);
    g.Link(mix, lstm);
    g.Link(lstm, pool);
    g.Link(pool, scores);
    g.Link(scores, g.loss, 0, 0);
    g.Field("speaker", g.loss, 1);
    const auto config = Compile(g);
    Check(ErrorNode(config, "'Mixed LSTM' is reached by the text and the audio lengths: a layer masks by one.") ==
              "Mixed LSTM",
          "refused on the LSTM, naming both pins: " + ErrorsOf(config));
}

// The walk on a compiled form written out (no compile): the plan, the
// layers' output shapes and the parts. The Data Input (1) gives text (pin
// 12), speaker (13), audio (14), durations (15, unwired). text -> Text
// embedding [11, 8]; speaker -> Speaker embedding [1, 8]; Join speaker (Add,
// [11, 8]) -> Text LSTM; audio -> Mel (a data step) -> Audio pool, and ->
// Audio frame (a Layer Norm giving [1, 8]); Audio into text (Add of the text
// embedding and the audio frame) -> Text and frame LSTM; Mix (Add of the
// text embedding and the Mel) -> Mixed LSTM.
cyxwiz::TrainingConfiguration WalkConfig() {
    cyxwiz::TrainingConfiguration config;
    config.preprocessing_domain = cyxwiz::PreprocessingDomain::Audio;
    config.input_shape = {11, 8};
    const auto part = [](const char* name, int pin, cyxwiz::FieldRole role, bool padded) {
        cyxwiz::CompiledFieldPin field;
        field.name = name;
        for (const auto& pin_of : cyxwiz::RecordingPins({}))
            if (pin_of.name == name) field.type = pin_of.type;
        field.pin_id = pin;
        field.role = role;
        field.lengths_padded = padded;
        return field;
    };
    config.fields = {part("text", 12, cyxwiz::FieldRole::Input, true),
                     part("speaker", 13, cyxwiz::FieldRole::Input, false),
                     part("audio", 14, cyxwiz::FieldRole::Input, true),
                     part("durations", 15, cyxwiz::FieldRole::Unwired, true)};
    auto& plan = config.graph_plan;
    plan.available = true;
    plan.data_node_id = 1;
    plan.field_pins = config.fields;
    // Node n: inputs n*10+1, n*10+2, output n*10+5 (the Data Input's are 11-15).
    const auto node = [&](int id, T type, const char* name, int inputs) {
        cyxwiz::CompiledGraphNode compiled;
        compiled.node_id = id;
        compiled.type = type;
        compiled.name = name;
        for (int k = 0; k < inputs; ++k) compiled.input_pin_ids.push_back(id * 10 + 1 + k);
        compiled.output_pin_ids = id == 1 ? std::vector<int>{11, 12, 13, 14, 15} : std::vector<int>{id * 10 + 5};
        plan.nodes.push_back(std::move(compiled));
    };
    const auto layer = [&](int id, T type, const char* name, std::vector<size_t> output, Params parameters = {}) {
        node(id, type, name, 1);
        plan.nodes.back().parameters = parameters;
        cyxwiz::CompiledLayer compiled;
        compiled.node_id = id;
        compiled.type = type;
        compiled.name = name;
        compiled.output_shape = std::move(output);
        compiled.parameters = std::move(parameters);
        config.layers.push_back(std::move(compiled));
    };
    const auto merge = [&](int id, const char* name) {
        node(id, T::Add, name, 2);
        config.graph_op_node_ids.push_back(id);
        config.graph_op_output_shapes[id] = {{11, 8}};
    };
    const auto edge = [&](int from, int from_pin, int to, int input) {
        plan.edges.push_back({from, from_pin, to, to * 10 + 1 + input});
    };
    const Params steps = {{"return_sequences", "true"}};
    node(1, T::DataInput, "Speech", 0);
    layer(2, T::Embedding, "Text embedding", {11, 8});
    layer(3, T::Embedding, "Speaker embedding", {1, 8});
    merge(4, "Join speaker");
    layer(5, T::LSTM, "Text LSTM", {11, 8}, steps);
    node(6, T::MelSpectrogram, "Mel", 1);
    layer(7, T::GlobalAvgPool, "Audio pool", {8});
    layer(8, T::LayerNorm, "Audio frame", {1, 8});
    merge(9, "Audio into text");
    layer(10, T::LSTM, "Text and frame LSTM", {11, 8}, steps);
    merge(11, "Mix");
    layer(12, T::LSTM, "Mixed LSTM", {11, 8}, steps);
    edge(1, 12, 2, 0);
    edge(1, 13, 3, 0);
    edge(2, 25, 4, 0);
    edge(3, 35, 4, 1);
    edge(4, 45, 5, 0);
    edge(1, 14, 6, 0);
    edge(6, 65, 7, 0);
    edge(6, 65, 8, 0);
    edge(2, 25, 9, 0);
    edge(8, 85, 9, 1);
    edge(9, 95, 10, 0);
    edge(2, 25, 11, 0);
    edge(6, 65, 11, 1);
    edge(11, 115, 12, 0);
    return config;
}

// Each padded part's walk starts on its own pin only: the speaker starts
// none, a branch of one step (the speaker's, the audio frame's) broadcast
// over the text's steps passes none of its lengths on, each reader module
// gets its part's index, and the one layer both the text and the audio
// reach is the one refused.
void CheckLengthsWalkPerPart() {
    std::cout << "the lengths walk, one per padded part\n";
    auto config = WalkConfig();
    const auto reaching = cyxwiz::FieldsReachingLayers(config);
    const auto at = [&](const std::string& name) {
        for (size_t i = 0; i < config.layers.size(); ++i)
            if (config.layers[i].name == name) return i;
        return config.layers.size();
    };
    const auto parts = [&](const std::string& name) {
        std::string text;
        for (const size_t f : reaching.at(at(name))) text += (text.empty() ? "" : ", ") + config.fields[f].name;
        return text.empty() ? std::string("none") : text;
    };
    Check(parts("Speaker embedding") == "none", "the speaker (no padding) starts no walk: " + parts("Speaker embedding"));
    Check(parts("Text embedding") == "text", "the text's walk starts on its pin: " + parts("Text embedding"));
    Check(parts("Audio pool") == "audio" && LengthsOf(config, "Audio pool") == "audio",
          "the audio's pool is reached by the audio only, not by the other pins of the Data Input: " +
              parts("Audio pool"));
    Check(LengthsOf(config, "Text LSTM") == "text" && parts("Text LSTM") == "text",
          "the speaker added to every token carries no lengths: " + parts("Text LSTM"));
    Check(parts("Text and frame LSTM") == "text",
          "an audio frame of one step broadcast over the text's steps passes none of the audio's lengths on: " +
              parts("Text and frame LSTM"));
    Check(parts("Mixed LSTM") == "text, audio", "the text and the Mel added reach one LSTM with both: " +
                                                   parts("Mixed LSTM"));
    const auto clashes = cyxwiz::SequenceLengthsClashes(config);
    Check(clashes.size() == 1 && clashes[0].layer == at("Mixed LSTM") && clashes[0].first == 0 &&
              clashes[0].second == 2,
          "that LSTM, and it alone, is the clash, with the text and the audio: " + std::to_string(clashes.size()));
    const auto inputs = cyxwiz::SequenceLengthReaderInputs(config);
    std::string routed;
    for (const auto& input : inputs) routed += (routed.empty() ? "" : ", ") + (input ? config.fields[*input].name : "none");
    Check(routed == "text, audio, text, text",
          "each reader module gets its part, in layer order (Text LSTM, Audio pool, Text and frame LSTM, Mixed "
          "LSTM): " + routed);
    Check(cyxwiz::SequenceLengthReaderFlags(config) == std::vector<bool>(4, true), "the saved flags: all four read");
    config.token_padding = cyxwiz::TokenPadding{0};
    Check(!cyxwiz::SequenceLengthsPadId(config),
          "no pad id, even beside a token padding: each part's lengths come with the batch");
    config.token_padding.reset();
    Check(cyxwiz::RunHasSequenceLengths(config), "padded input parts: the run has lengths");
    config.fields[0].role = cyxwiz::FieldRole::Unwired;
    config.fields[2].role = cyxwiz::FieldRole::Target;
    Check(!cyxwiz::RunHasSequenceLengths(config) && cyxwiz::SequenceLengthsClashes(config).empty() &&
              LengthsOf(config, "Text LSTM") == "none",
          "with the speaker the only input the run has no lengths");
}

// Which pools pool steps, one walk per part (commit 7): the speaker's one id
// through an Embedding is one vector per row ([8]), not steps, so a Global
// Avg Pool on that branch pools no steps and gets no "pools every step"
// warning (SequenceLengthsStop is what Compile warns with; a graph
// reading the speaker as an input has no accepted target until a padded
// target is read, so the form is written out); the text's branch keeps its
// pool over the text's steps; and only the audio's features are steps from
// their pin (a pool straight on the speaker's ids pools none). The Data
// Input (1) gives text (pin 12) and speaker (13): text -> Text embedding (2,
// [11, 8]) -> Text pool (3); speaker -> Speaker embedding (4, [8]) ->
// Speaker pool (5); speaker -> Speaker id pool (6).
void CheckSpeakerBranchPoolsNoSteps() {
    std::cout << "a pool on the speaker's branch pools no steps\n";
    cyxwiz::TrainingConfiguration config;
    config.preprocessing_domain = cyxwiz::PreprocessingDomain::Audio;
    config.input_shape = {11, 8};
    const auto part = [](const char* name, int pin, bool padded) {
        cyxwiz::CompiledFieldPin field;
        field.name = name;
        for (const auto& pin_of : cyxwiz::RecordingPins({}))
            if (pin_of.name == name) field.type = pin_of.type;
        field.pin_id = pin;
        field.role = cyxwiz::FieldRole::Input;
        field.lengths_padded = padded;
        return field;
    };
    config.fields = {part("text", 12, true), part("speaker", 13, false)};
    auto& plan = config.graph_plan;
    plan.available = true;
    plan.data_node_id = 1;
    plan.field_pins = config.fields;
    const auto node = [&](int id, T type, const char* name, std::vector<size_t> output) {
        cyxwiz::CompiledGraphNode compiled;
        compiled.node_id = id;
        compiled.type = type;
        compiled.name = name;
        compiled.input_pin_ids = {id * 10 + 1};
        compiled.output_pin_ids = {id * 10 + 5};
        plan.nodes.push_back(std::move(compiled));
        cyxwiz::CompiledLayer layer;
        layer.node_id = id;
        layer.type = type;
        layer.name = name;
        layer.output_shape = std::move(output);
        config.layers.push_back(std::move(layer));
    };
    cyxwiz::CompiledGraphNode source;
    source.node_id = 1;
    source.type = T::DataInput;
    source.output_pin_ids = {11, 12, 13};
    plan.nodes.push_back(source);
    node(2, T::Embedding, "Text embedding", {11, 8});
    node(3, T::GlobalAvgPool, "Text pool", {8});
    node(4, T::Embedding, "Speaker embedding", {8});
    node(5, T::GlobalAvgPool, "Speaker pool", {8});
    node(6, T::GlobalAvgPool, "Speaker id pool", {1});
    plan.edges = {{1, 12, 2, 21}, {2, 25, 3, 31}, {1, 13, 4, 41}, {4, 45, 5, 51}, {1, 13, 6, 61}};
    Check(cyxwiz::PoolsSequenceSteps(config, 1) && LengthsOf(config, "Text pool") == "text",
          "the text's pool pools the text's steps and reads its lengths: " + LengthsOf(config, "Text pool"));
    Check(!cyxwiz::PoolsSequenceSteps(config, 3), "the speaker's pool pools no steps");
    Check(!cyxwiz::SequenceLengthsStop(config, 3), "so no warning that it pools every step, the padding included");
    Check(!cyxwiz::PoolsSequenceSteps(config, 4), "a pool straight on the speaker's ids pools no steps either");
    Check(cyxwiz::SequenceLengthReaderFlags(config) == std::vector<bool>{true},
          "one module takes lengths, the text's pool; the speaker's is no sequence pool");
}

// Metric learning: a Triplet Dataset Builder between the text pin and its
// Embedding. The sampler stacks one input's rows by their class, which a set
// of named parts has not: refused on the builder, in these words, not the
// builder's own words about its loss.
void CheckMetricLearningRefused() {
    std::cout << "metric learning on a paired set\n";
    Install(Manifest());
    Acceptance a = AcceptanceGraph();
    a.g.links.erase(std::remove_if(a.g.links.begin(), a.g.links.end(), [&](const gui::NodeLink& link) {
                        return link.from_node == a.g.loader && link.to_node == a.text_embedding;
                    }),
                    a.g.links.end());
    const int triplets = a.g.Add(T::TripletDatasetBuilder, "Triplets");
    a.g.Field("text", triplets);
    a.g.Link(triplets, a.text_embedding);
    const auto config = Compile(a.g);
    Check(ErrorNode(config, "'Triplets' is metric learning, which pairs one input's rows by their class; a paired "
                            "speech set gives its parts on named pins, which metric learning does not read: remove "
                            "it") == "Triplets",
          "refused on the builder: " + ErrorsOf(config));
    Check(!Has(ErrorsOf(config), "only a Triplet Loss scores"), "and not with the builder's words about its loss");
    Check(config.metric_sampling == cyxwiz::MetricSampling::None, "the run samples no triplets");
}

// A second loss: today's words.
void CheckSecondLoss() {
    std::cout << "a second loss\n";
    Install(Manifest());
    Acceptance a = AcceptanceGraph();
    const int second = a.g.Add(T::CrossEntropyLoss, "Second loss");
    a.g.Link(a.scores, second, 0, 0);
    a.g.Field("speaker", second, 1);
    const auto config = Compile(a.g);
    Check(ErrorNode(config, "'Loss' and 'Second loss' read the same prediction ('Scores' Output): give each loss "
                            "its own prediction pin") == "Second loss",
          "a second loss on the same prediction refused: " + ErrorsOf(config));
}

// --- Mel to Audio (TOFIX251 251.18) ---------------------------------------

// The speech graph of 24 bins ('Frames head' trained against 'Mel') and a Mel
// to Audio node 'Speech' (the last node), wired from `from` unless it is empty.
int NamedNode(const Graph& g, const std::string& name) {
    for (const auto& node : g.nodes)
        if (node.name == name) return node.id;
    return -1;
}

Graph Speaking(const std::string& from, Graph g = cyxwiz::test::paired_graph::SpeechFramesGraph(16, 24).g) {
    const int sound = g.Add(T::MelToAudio, "Speech");
    if (!from.empty()) g.Link(NamedNode(g, from), sound);
    return g;
}

void CheckMelToAudio() {
    std::cout << "Mel to Audio\n";
    using Aligner = cyxwiz::test::paired_graph::Aligner;
    Install(Manifest());
    const std::string wire = " Wire the layer trained against the Mel: 'Frames head'.";
    const auto refused = [&](const std::string& what, const Graph& g, const std::string& expected) {
        const auto config = Compile(g);
        std::vector<std::string> errors;
        for (const auto& issue : config.issues)
            if (issue.level == cyxwiz::IssueLevel::Error) errors.push_back(issue.message);
        Check(!config.is_valid && errors == std::vector{expected} && config.mel_to_audio.back().problem == expected,
              what + " refused: " + ErrorsOf(config));
    };

    const Graph good = Speaking("Frames head");
    const auto config = Compile(good);
    const auto plain = Compile(cyxwiz::test::paired_graph::SpeechFramesGraph(16, 24).g);
    Check(config.is_valid && config.mel_to_audio.size() == 1 && config.mel_to_audio[0].problem.empty() &&
              config.mel_to_audio[0].from_name == "Frames head" && config.mel_to_audio[0].values == 24,
          "wired from the frames head it compiles " + ErrorsOf(config));
    std::string said;
    for (const auto& issue : config.issues)
        if (issue.node_id == good.nodes.back().id && issue.level == cyxwiz::IssueLevel::Info) said = issue.message;
    Check(said == "Speak can use this model: it runs the text through the graph to 'Frames head', and 'Speech' makes "
                  "the sound.",
          "and says so: " + said);
    Check(plain.is_valid && config.layers.size() == plain.layers.size() &&
              config.graph_plan.nodes.size() == plain.graph_plan.nodes.size() &&
              config.graph_plan.edges.size() == plain.graph_plan.edges.size() && plain.mel_to_audio.empty(),
          "the trained plan holds nothing of it");
    refused("nothing on its pin", Speaking(""),
            "Mel to Audio 'Speech' has nothing on its Mel pin: wire the layer trained against the Mel, 'Frames head', "
            "or delete the node.");
    refused("another width", Speaking("Regulator"),
            "Mel to Audio 'Speech' reads 'Regulator', which gives 16 values a frame, and 'Mel' makes 24." + wire);
    refused("the recording's own Mel", Speaking("Mel"),
            "Mel to Audio 'Speech' reads the recording's own Mel from 'Mel'. Speak has only a text, no recording: wire "
            "the layer that makes the Mel, 'Frames head'.");
    {
        Graph g = Speaking("");
        g.Link(g.loader, g.nodes.back().id);
        refused("the text", g,
                "Mel to Audio 'Speech' reads 'Loader', which the model does not make: wire the layer that makes the "
                "Mel, 'Frames head'.");
    }
    {
        // As wide as the Mel, and read by no loss.
        Graph g = cyxwiz::test::paired_graph::SpeechFramesGraph(24, 24).g;
        refused("an output no loss trains", Speaking("Regulator", g),
                "Mel to Audio 'Speech' reads 'Regulator', which no loss trains against the recordings." + wire);
    }
    {
        Graph g = Speaking("Frames head");
        const int second = g.Add(T::MelToAudio, "Again");
        g.Link(NamedNode(g, "Frames head"), second);
        refused("a second one", g,
                "Mel to Audio 'Again' is a second one, and a model has one sound: 'Speech' is already there. Delete one "
                "of them.");
    }
    {
        const Aligner a = cyxwiz::test::paired_graph::AlignerGraph(24);
        refused("the aligner's prior", Speaking("Prior", a.g),
                "Mel to Audio 'Speech' reads 'Prior', which only trains the Monotonic Alignment and is never spoken." +
                    wire);
        Check(Compile(Speaking("Frames head", a.g)).is_valid, "beside a prior the frames head is spoken");
    }
    {
        Graph g = Speaking("Frames head");
        g.Node(NamedNode(g, "Mel")).type = T::MFCC;
        const auto mfcc = Compile(g);
        Check(Has(ErrorsOf(mfcc), "Mel to Audio 'Speech' reads its settings from a Mel Spectrogram node, and the "
                                  "recordings go through 'Mel', which is none. Put a Mel Spectrogram on the Data "
                                  "Loader's audio pin."),
              "a graph with another feature refused: " + ErrorsOf(mfcc));
        Graph bare = Speaking("Frames head");
        const int mel = NamedNode(bare, "Mel");
        std::erase_if(bare.links, [&](const auto& l) { return l.from_node == mel || l.to_node == mel; });
        std::erase_if(bare.nodes, [&](const auto& n) { return n.id == mel; });
        const auto no_mel = Compile(bare);
        Check(Has(ErrorsOf(no_mel), "and the recordings go through none. Put a Mel Spectrogram on the Data Loader's "
                                    "audio pin."),
              "a graph with no Mel Spectrogram refused: " + ErrorsOf(no_mel));
        Graph deltas = Speaking("Frames head");
        deltas.Node(NamedNode(deltas, "Mel")).parameters["deltas"] = "delta";
        const auto with_deltas = Compile(deltas);
        Check(Has(ErrorsOf(with_deltas), "Mel to Audio 'Speech' needs the plain Mel, and 'Mel' adds deltas, which are "
                                         "no sound. Set its Deltas to none."),
              "deltas refused: " + ErrorsOf(with_deltas));
    }
    {
        Graph g = Speaking("Frames head");
        g.Node(g.speech).parameters["file_category"] = "audio";
        const auto other = Compile(g);
        Check(Has(ErrorsOf(other), "Mel to Audio 'Speech' needs a model trained on recordings with their text, and "
                                   "'Speech' is not paired speech. Delete the node, or load a table of recordings and "
                                   "their text."),
              "a graph that is not paired speech refused: " + ErrorsOf(other));
    }
    for (const auto& [key, value, words] :
         {std::tuple{"momentum", "1", "0 or more and below 1"}, std::tuple{"griffin_lim_steps", "-1", "griffin_lim_steps"},
          std::tuple{"refine_steps", "2.5", "refine_steps"}}) {
        Graph g = Speaking("Frames head");
        g.nodes.back().parameters[key] = value;
        const auto bad = Compile(g);
        Check(!bad.is_valid && Has(ErrorsOf(bad), "Mel to Audio 'Speech': " + std::string(key)) &&
                  Has(ErrorsOf(bad), words),
              "a setting it cannot use: " + ErrorsOf(bad));
    }
    {
        // An Output node hands its input on: before or after it, it is the
        // same output. A layer in between makes another one.
        Graph g = cyxwiz::test::paired_graph::SpeechFramesGraph(16, 24).g;
        const int head = NamedNode(g, "Frames head"), loss = g.loss;
        const auto between = [&](Graph graph, T type, const std::string& name) {
            const int added = graph.Add(type, name);
            for (auto& link : graph.links)
                if (link.from_node == head && link.to_node == loss) {
                    link.from_node = added;
                    link.from_pin = graph.Node(added).outputs.at(0).id;
                }
            graph.Link(head, added);
            return graph;
        };
        const Graph relay = between(g, T::Output, "Mel out"), shaped = between(g, T::Tanh, "Squash");
        const auto before = Compile(Speaking("Frames head", relay));
        Check(before.is_valid, "the layer before an Output node is what the loss reads " + ErrorsOf(before));
        const auto after = Compile(Speaking("Mel out", relay));
        Check(after.is_valid && after.mel_to_audio[0].from_name == "Frames head",
              "and so is the Output node " + ErrorsOf(after));
        Check(Compile(Speaking("Squash", shaped)).is_valid, "an activation before the loss is heard past it");
        refused("the layer before that activation", Speaking("Frames head", shaped),
                "Mel to Audio 'Speech' reads 'Frames head', which no loss trains against the recordings. Wire the layer "
                "trained against the Mel: 'Squash'.");
    }
    {
        InstallNotLoaded();
        const auto unloaded = cyxwiz::GraphCompiler{}.Compile(good.nodes, good.links, true);
        std::string about;
        for (const auto& issue : unloaded.issues)
            if (issue.node_id == good.nodes.back().id && issue.level == cyxwiz::IssueLevel::Error) about += issue.message;
        Check(about.empty(), "with no recordings loaded, nothing false is said " + about);
        Graph empty;
        empty.Add(T::DataInput, "Data");
        const auto no_data = cyxwiz::GraphCompiler{}.Compile(Speaking("", empty).nodes, {}, true);
        Check(!Has(ErrorsOf(no_data), "paired speech"), "a Data Input not set yet is not called wrong");
        Install(Manifest());
    }
}

}  // namespace

int main() {
    std::cout << "test_graph_compiler_paired\n";
    CheckMelToAudio();
    CheckAcceptanceGraphCompiles();
    CheckSpeakerWithoutSpeakers();
    CheckDurationsAndPaddedTarget();
    CheckPaddedTargetIntoRegression();
    CheckBothInputAndTarget();
    CheckLoaderParts();
    CheckNoDataLoader();
    CheckNotLoaded();
    CheckWiredValidationSet();
    CheckUnseenSpeakers();
    CheckTextEmbeddingSize();
    CheckSecondLoss();
    CheckMetricLearningRefused();
    CheckFeaturesAsTheBatcherReads();
    CheckUnreadFeatureNode();
    CheckSetFactsKept();
    CheckWholeRecordingWords();
    CheckLengthsPerPart();
    CheckLayerReachedByTwoParts();
    CheckLengthsWalkPerPart();
    CheckSpeakerBranchPoolsNoSteps();
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " (" << failures << " failures)\n";
    return failures == 0 ? 0 : 1;
}
