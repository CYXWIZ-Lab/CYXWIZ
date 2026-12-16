// A paired speech Data Input's parts bound at Compile (TOFIX251 251.13 commit
// 2): its text, speaker, audio and durations pins each an input of the model,
// the loss's target or unwired (TrainingConfiguration::fields and the graph
// plan's field_pins, in pin order), the model forced onto the graph runtime,
// the plan's data pin left unset, each input pin's sample shape (the text
// [tokens], the speaker one id) reaching its layer.
//
// The acceptance graph (the design's Q4 (b), with the audio pooled straight
// from the Mel Spectrogram): text -> Embedding -> Global Avg Pool, audio ->
// Mel Spectrogram -> Global Avg Pool, Concatenate -> Dense -> Cross Entropy
// on the speaker pin; the Data Split and Data Loader give the split and the
// batch settings, their Data and Labels unwired. It compiles; Train and Run
// Test (ResolveRun, every host) still refuse it, by name.
//
// What a run cannot read is refused at Compile, each by its words, in a case
// of its own: the speaker pin wired while the set has no speakers; the
// durations pin wired in Align mode; a padded target (durations); a pin both
// input and target; the Data Loader's Labels, or its Data, wired from the
// paired source; a wired Validation Dataset; a wired speaker with speakers
// that have no Train rows; an Embedding smaller than the text's vocabulary or
// the speaker count; a second loss (today's words); no feature node on the
// audio, and an Audio Augmentation (the speech batcher's own words).
//
// Each padded part's lengths reach the layers its pin feeds, and only those
// (commit 3): the text's an LSTM and a pool after its Embedding, the audio's
// a pool after its Mel Spectrogram; the speaker (no padding) starts no walk,
// and a branch of one step broadcast over another's steps passes none on; a
// layer that reads lengths and that two parts reach is refused, naming both.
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

#include "../src/core/audio_manifest.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/graph_compiler_dataset_hooks.h"
#include "../src/core/graph_node_factory.h"
#include "../src/core/paired_speech_text.h"
#include "../src/core/run_resolver.h"
#include "../src/core/sequence_length_readers.h"

#include <algorithm>
#include <cctype>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace {

using T = gui::NodeType;
using Params = std::map<std::string, std::string>;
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

struct Graph {
    std::vector<gui::MLNode> nodes;
    std::vector<gui::NodeLink> links;
    int next_node = 1, next_pin = 1, next_link = 1;
    int speech = -1, split = -1, loader = -1, loss = -1;

    int Add(T type, const std::string& name, const Params& params = {}) {
        gui::MLNode node = gui::CreateGraphNode(type, name, next_node, next_pin);
        for (const auto& [key, value] : params) node.parameters[key] = value;
        if (type == T::DataInput) gui::SyncDataInputFieldPins(node, next_pin);
        nodes.push_back(std::move(node));
        return nodes.back().id;
    }
    gui::MLNode& Node(int id) {
        return *std::find_if(nodes.begin(), nodes.end(), [id](const gui::MLNode& n) { return n.id == id; });
    }
    int PinId(int node, const std::string& name, bool input) const {
        for (const auto& n : nodes) {
            if (n.id != node) continue;
            for (const auto& pin : input ? n.inputs : n.outputs)
                if (pin.name == name) return pin.id;
        }
        return -1;
    }
    void Link(int from, int to, size_t from_pin = 0, size_t to_pin = 0) {
        LinkPins(from, Node(from).outputs.at(from_pin).id, to, Node(to).inputs.at(to_pin).id);
    }
    void LinkPins(int from, int from_pin, int to, int to_pin) {
        links.push_back({next_link++, from, from_pin, to, to_pin});
    }
    // A part of the paired Data Input to an input of `to`.
    void Field(const std::string& part, int to, size_t to_pin = 0) {
        LinkPins(speech, PinId(speech, part, false), to, Node(to).inputs.at(to_pin).id);
    }
};

// The paired Data Input -> Data Split (50 / 25 / 25, file order) -> Data
// Loader, its Data and Labels unwired; a Cross Entropy and Adam.
Graph PairedBase(const Params& speech_params = {}) {
    Graph g;
    Params params = {{"file_category", "paired_speech"}, {"dataset_name", "speech"},
                     {"data_loaded", "true"},            {"configured", "true"}};
    for (const auto& [key, value] : speech_params) params[key] = value;
    g.speech = g.Add(T::DataInput, "Speech", params);
    g.split = g.Add(T::DataSplit, "Split",
                    {{"train_ratio", "0.5"}, {"val_ratio", "0.25"}, {"test_ratio", "0.25"},
                     {"shuffle", "false"}, {"stratified", "false"}});
    g.loader = g.Add(T::DataLoader, "Loader", {{"batch_size", "4"}, {"epochs", "2"}});
    g.Link(g.speech, g.split);
    g.Link(g.split, g.loader);
    g.loss = g.Add(T::CrossEntropyLoss, "Loss");
    const int adam = g.Add(T::Adam, "Adam");
    g.Link(g.loss, adam);
    return g;
}

struct Acceptance {
    Graph g;
    int text_embedding = -1, concat = -1, scores = -1;
};

// The acceptance graph: text -> Embedding -> pool, audio -> Mel -> pool,
// Concatenate -> Dense (3 speakers) -> Cross Entropy; `target` (a part's
// name, or empty) to the loss's Targets.
Acceptance AcceptanceGraph(const std::string& target = "speaker", const Params& speech_params = {},
                           const std::string& text_rows = "64") {
    Acceptance a{PairedBase(speech_params)};
    Graph& g = a.g;
    a.text_embedding = g.Add(T::Embedding, "Text embedding", {{"num_embeddings", text_rows}, {"embedding_dim", "8"}});
    const int text_pool = g.Add(T::GlobalAvgPool, "Text pool");
    const int mel = g.Add(T::MelSpectrogram, "Mel", {{"n_fft", "256"}, {"hop_length", "128"}, {"n_mels", "12"}});
    const int audio_pool = g.Add(T::GlobalAvgPool, "Audio pool");
    a.concat = g.Add(T::Concatenate, "Join", {{"dim", "1"}});
    a.scores = g.Add(T::Dense, "Scores", {{"units", "3"}});
    g.Field("text", a.text_embedding);
    g.Link(a.text_embedding, text_pool);
    g.Field("audio", mel);
    g.Link(mel, audio_pool);
    g.Link(text_pool, a.concat, 0, 0);
    g.Link(audio_pool, a.concat, 0, 1);
    g.Link(a.concat, a.scores);
    g.Link(a.scores, g.loss, 0, 0);
    if (!target.empty()) g.Field(target, g.loss, 1);
    return a;
}

cyxwiz::TrainingConfiguration Compile(const Graph& g) { return cyxwiz::GraphCompiler{}.Compile(g.nodes, g.links, false); }

std::string ErrorsOf(const cyxwiz::TrainingConfiguration& config) {
    std::string text;
    for (const auto& issue : config.issues)
        if (issue.level == cyxwiz::IssueLevel::Error) text += "[" + issue.node_name + "] " + issue.message + "; ";
    return text;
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
// text's Embedding reads [tokens] (the longest text, 11 characters). Train
// and Run Test still refuse it.
void CheckAcceptanceGraphCompiles() {
    std::cout << "the acceptance graph\n";
    Install(Manifest());
    const Acceptance a = AcceptanceGraph();
    const auto config = Compile(a.g);
    Check(!config.HasErrors(), "it compiles: " + ErrorsOf(config));
    Check(Roles(config.fields) == "text input, speaker target, audio input, durations unwired",
          "each part bound by its pin, in pin order: " + Roles(config.fields));
    Check(config.HasFields() && config.TargetField() && config.TargetField()->name == "speaker",
          "the target is the speaker pin, not the first part");
    bool kinds = config.fields.size() == 4;
    for (const auto& field : config.fields) {
        const bool padded = field.name != "speaker";
        const auto dtype = field.name == "audio"       ? cyxwiz::DataType::Float32
                           : field.name == "durations" ? cyxwiz::DataType::Int32
                                                       : cyxwiz::DataType::Int64;
        kinds = kinds && field.lengths_padded == padded && field.dtype == dtype &&
                field.pin_id == a.g.PinId(a.g.speech, field.name, false);
    }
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
    const auto recipe = cyxwiz::ResolveRun(config, {});
    Check(!recipe && Has(recipe.error, cyxwiz::kPairedSpeechCannotTrain),
          "Train and Run Test refuse it by name: " + recipe.error);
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
    Check(ErrorNode(align, "Durations in Align mode come from the aligner, which this build does not have: choose "
                           "From a column on 'Speech', or unwire the durations pin") == "Speech",
          "durations in Align mode refused on the Data Input: " + ErrorsOf(align));
    const auto column = Compile(AcceptanceGraph("durations", {{"audio_durations", "column"}}).g);
    Check(!Has(ErrorsOf(column), "Durations in Align mode"), "from a column, durations are read");
    Check(ErrorNode(column, "The durations target is padded after each row's text, and 'Loss' averages over the "
                            "padding too: use a part without padding (the speaker) as the target") == "Loss",
          "a padded target refused on the loss: " + ErrorsOf(column));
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
        Check(ErrorNode(config, "The speaker pin feeds both the model and the loss's targets: a model that reads its "
                                "own target learns to copy it.") == "Speech",
              "both input and target refused (" + rows + " rows): " + ErrorsOf(config));
        const std::string small = "'Speaker embedding' has 2 rows (num_embeddings), and the Train rows have 3 "
                                  "speakers: set num_embeddings to at least 3";
        Check(Has(ErrorsOf(config), small) == (rows == "2"),
              rows == "2" ? "a speaker Embedding of 2 rows for 3 speakers refused" : "16 rows for 3 speakers pass");
    }
}

// (e) The Data Loader's Labels wired to the loss's targets, or its Data into
// the model, from the paired source.
void CheckLoaderWired() {
    std::cout << "the Data Loader's Data or Labels wired\n";
    Install(Manifest());
    const std::string words =
        "A paired speech set leaves by the Data Input's named pins; unwire the Data Loader's Data and Labels";
    Acceptance labels = AcceptanceGraph(/*target=*/"");
    labels.g.Link(labels.g.loader, labels.g.loss, 1, 1);
    const auto by_labels = Compile(labels.g);
    Check(ErrorNode(by_labels, words) == "Loader", "the Loader's Labels as the target refused: " + ErrorsOf(by_labels));
    Check(!by_labels.TargetField(), "the Loader's Labels bind no part as the target");

    Graph data = PairedBase();
    const int mel = data.Add(T::MelSpectrogram, "Mel", {{"n_fft", "256"}, {"hop_length", "128"}, {"n_mels", "12"}});
    const int pool = data.Add(T::GlobalAvgPool, "Audio pool");
    const int scores = data.Add(T::Dense, "Scores", {{"units", "3"}});
    data.Link(data.loader, mel);
    data.Link(mel, pool);
    data.Link(pool, scores);
    data.Link(scores, data.loss, 0, 0);
    data.Field("speaker", data.loss, 1);
    const auto by_data = Compile(data);
    Check(ErrorNode(by_data, words) == "Loader", "the Loader's Data into the model refused: " + ErrorsOf(by_data));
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
// Augmentation before the Mel Spectrogram: the speech batcher refuses both,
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
    Check(Has(cyxwiz::PairedSpeechFeaturesRefusal(false, false), "put a Mel Spectrogram"),
          "the words name the feature node to add");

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
                            "GRU or RNN (return sequences off) or a Global Avg / Max Pool") == "Audio flatten",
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

// A second loss: today's words.
void CheckSecondLoss() {
    std::cout << "a second loss\n";
    Install(Manifest());
    Acceptance a = AcceptanceGraph();
    const int second = a.g.Add(T::CrossEntropyLoss, "Second loss");
    a.g.Link(a.scores, second, 0, 0);
    a.g.Field("speaker", second, 1);
    const auto config = Compile(a.g);
    Check(Has(ErrorsOf(config), "exactly one dataset-reachable loss node"), "refused: " + ErrorsOf(config));
}

}  // namespace

int main() {
    std::cout << "test_graph_compiler_paired\n";
    CheckAcceptanceGraphCompiles();
    CheckSpeakerWithoutSpeakers();
    CheckDurationsAndPaddedTarget();
    CheckBothInputAndTarget();
    CheckLoaderWired();
    CheckWiredValidationSet();
    CheckUnseenSpeakers();
    CheckTextEmbeddingSize();
    CheckSecondLoss();
    CheckFeaturesAsTheBatcherReads();
    CheckSetFactsKept();
    CheckWholeRecordingWords();
    CheckLengthsPerPart();
    CheckLayerReachedByTwoParts();
    CheckLengthsWalkPerPart();
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " (" << failures << " failures)\n";
    return failures == 0 ? 0 : 1;
}
