#pragma once

// Graphs on a paired speech set's named pins (TOFIX251 251.13; on its Data
// Loader since 251.13b), for the tests that compile, train and resume them:
// the paired Data Input, its Data Split and Data Loader, and the acceptance
// graph (the design's Q4 (b)): text
// -> Embedding -> Global Avg Pool, audio -> Mel Spectrogram -> Global Avg
// Pool, Concatenate -> Dense -> Cross Entropy on the speaker pin; and a
// durations model (TOFIX251 251.14); a Length Regulator graph (251.16) and
// the aligner graph (251.16a). Training core only: a test that links
// nothing else can use it.

#include "../src/core/audio_manifest.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/graph_compiler_dataset_hooks.h"
#include "../src/core/graph_node_factory.h"

#include <algorithm>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz::test::paired_graph {

using T = ::gui::NodeType;
using Params = std::map<std::string, std::string>;

struct Graph {
    std::vector<::gui::MLNode> nodes;
    std::vector<::gui::NodeLink> links;
    int next_node = 1, next_pin = 1, next_link = 1;
    int speech = -1, split = -1, loader = -1, loss = -1;

    int Add(T type, const std::string& name, const Params& params = {}) {
        ::gui::MLNode node = ::gui::CreateGraphNode(type, name, next_node, next_pin);
        for (const auto& [key, value] : params) node.parameters[key] = value;
        // A Data Loader's outputs follow its batch_parts, as a load builds them.
        if (type == T::DataLoader) ::gui::BuildDataLoaderOutputs(node, next_pin);
        nodes.push_back(std::move(node));
        return nodes.back().id;
    }
    ::gui::MLNode& Node(int id) {
        return *std::find_if(nodes.begin(), nodes.end(), [id](const ::gui::MLNode& n) { return n.id == id; });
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
    void LinkPins(int from, int from_pin, int to, int to_pin) { links.push_back({next_link++, from, from_pin, to, to_pin}); }
    // A part of the paired set (a pin of its Data Loader) to an input of `to`.
    void Field(const std::string& part, int to, size_t to_pin = 0) {
        LinkPins(loader, PinId(loader, part, false), to, Node(to).inputs.at(to_pin).id);
    }
};

// The paired Data Input of `dataset` -> Data Split (50 / 25 / 25, file
// order) -> Data Loader (batches of 4, 2 epochs) that gives the set's parts
// (text, speaker, audio, durations); a loss named "Loss" (Cross Entropy
// unless `loss_type` says) and Adam. `speech_params` and `split_params` add to or replace the nodes'
// parameters.
inline Graph PairedBase(const Params& speech_params = {}, const std::string& dataset = "speech",
                        const Params& split_params = {}, const Params& loader_params = {},
                        T loss_type = T::CrossEntropyLoss) {
    Graph g;
    Params params = {{"file_category", "paired_speech"}, {"dataset_name", dataset},
                     {"data_loaded", "true"},            {"configured", "true"}};
    for (const auto& [key, value] : speech_params) params[key] = value;
    Params split = {{"train_ratio", "0.5"}, {"val_ratio", "0.25"}, {"test_ratio", "0.25"},
                    {"shuffle", "false"},   {"stratified", "false"}};
    for (const auto& [key, value] : split_params) split[key] = value;
    Params loader = {{"batch_size", "4"}, {"epochs", "2"}, {::gui::kBatchPartsParameter, ::gui::kPairedSpeechBatchParts}};
    for (const auto& [key, value] : loader_params) loader[key] = value;
    g.speech = g.Add(T::DataInput, "Speech", params);
    g.split = g.Add(T::DataSplit, "Split", split);
    g.loader = g.Add(T::DataLoader, "Loader", loader);
    g.Link(g.speech, g.split);
    g.Link(g.split, g.loader);
    g.loss = g.Add(loss_type, "Loss");
    const int adam = g.Add(T::Adam, "Adam");
    g.Link(g.loss, adam);
    return g;
}

struct Acceptance {
    Graph g;
    int text_embedding = -1, concat = -1, scores = -1, adam = -1;
};

// The acceptance graph: text -> Embedding -> pool, audio -> Mel -> pool,
// Concatenate -> Dense (3 speakers) -> Cross Entropy; `target` (a part's
// name, or empty) to the loss's Targets.
inline Acceptance AcceptanceGraph(const std::string& target = "speaker", const Params& speech_params = {},
                                  const std::string& text_rows = "64", Graph base = PairedBase()) {
    Acceptance a{std::move(base)};
    Graph& g = a.g;
    for (const auto& [key, value] : speech_params) g.Node(g.speech).parameters[key] = value;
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
    for (const auto& node : g.nodes)
        if (node.type == T::Adam) a.adam = node.id;
    return a;
}

// A durations model (TOFIX251 251.14): text -> Embedding (64 rows of 8) ->
// TimeDistributed 1 ('Head') -> the loss of `base` (MSE Loss by default),
// the durations from a column on its Targets. The audio pin is linked to each
// of `features` (a type and a name; n_fft 256, hop 128, a Mel's 12 bands),
// whose output stays unlinked: the model does not read them, and one gives
// the frames the durations are counted in.
inline Graph DurationsGraph(const std::vector<std::pair<T, std::string>>& features,
                            Graph g = PairedBase({{"audio_durations", "column"}}, "speech", {}, {}, T::MSELoss)) {
    const int embedding = g.Add(T::Embedding, "Text embedding", {{"num_embeddings", "64"}, {"embedding_dim", "8"}});
    const int head = g.Add(T::TimeDistributed, "Head", {{"units", "1"}});
    g.Field("text", embedding);
    g.Link(embedding, head);
    g.Link(head, g.loss, 0, 0);
    g.Field("durations", g.loss, 1);
    for (const auto& [type, name] : features) {
        Params params = {{"n_fft", "256"}, {"hop_length", "128"}};
        if (type == T::MelSpectrogram) params["n_mels"] = "12";
        g.Field("audio", g.Add(type, name, params));
    }
    return g;
}

// A Length Regulator graph (TOFIX251 251.16), the durations From a column:
// text -> Embedding (64 rows of `width`, 'Text embedding') -> Length
// Regulator ('Regulator', Durations from the durations pin) -> Time
// Distributed `bins` ('Frames head') -> the base's loss ('Loss', L1 Loss) on
// the audio through a Mel Spectrogram ('Mel', `bins` bands; n_fft 256, hop
// 128); with `duration_head`, Embedding -> Time Distributed 1 ('Duration
// head') -> Predicted durations, and into an MSE Loss ('Duration loss',
// targets log1p) on the durations. Both losses step Adam.
struct SpeechFrames {
    Graph g;
    int embedding = -1, regulator = -1, frames_head = -1, mel = -1, duration_head = -1, duration_loss = -1;
    int adam = -1;
};

inline SpeechFrames SpeechFramesGraph(size_t width = 8, size_t bins = 12, bool duration_head = true) {
    SpeechFrames s{PairedBase({{"audio_durations", "column"}}, "speech", {}, {}, T::L1Loss)};
    Graph& g = s.g;
    for (const auto& node : g.nodes)
        if (node.type == T::Adam) s.adam = node.id;
    s.embedding =
        g.Add(T::Embedding, "Text embedding", {{"num_embeddings", "64"}, {"embedding_dim", std::to_string(width)}});
    s.mel = g.Add(T::MelSpectrogram, "Mel",
                  {{"n_fft", "256"}, {"hop_length", "128"}, {"n_mels", std::to_string(bins)}});
    s.regulator = g.Add(T::LengthRegulator, "Regulator");
    s.frames_head = g.Add(T::TimeDistributed, "Frames head", {{"units", std::to_string(bins)}});
    g.Field("text", s.embedding);
    g.Field("audio", s.mel);
    g.Link(s.embedding, s.regulator, 0, 0);
    g.Field("durations", s.regulator, 1);
    g.Link(s.regulator, s.frames_head);
    g.Link(s.frames_head, g.loss, 0, 0);
    g.Link(s.mel, g.loss, 0, 1);
    if (duration_head) {
        s.duration_head = g.Add(T::TimeDistributed, "Duration head", {{"units", "1"}});
        s.duration_loss = g.Add(T::MSELoss, "Duration loss", {{"targets", "log1p"}});
        g.Link(s.embedding, s.duration_head);
        g.Link(s.duration_head, s.regulator, 0, 2);
        g.Link(s.duration_head, s.duration_loss, 0, 0);
        g.Field("durations", s.duration_loss, 1);
        g.Link(s.duration_loss, s.adam);
    }
    return s;
}

// The aligner graph (TOFIX251 251.16a, design tofix251_s16 section 15), the
// durations in Align mode: text -> Embedding (64 rows of 8, 'Text
// embedding') -> Time Distributed `bins` ('Means head') -> Monotonic
// Alignment ('Aligner', Frames = the audio through 'Mel', `bins` bands; n_fft
// 256, hop 128); the Means -> Length Regulator 'Prior' (the aligner's
// Durations) -> MSE Loss 'Prior loss' on the audio; the Embedding -> Length
// Regulator 'Decoder' (the aligner's Durations, Predicted from 'Duration
// head') -> Time Distributed `bins` ('Frames head') -> the base's L1 Loss
// ('Loss') on the audio; the Embedding -> Time Distributed 1 ('Duration
// head') -> MSE Loss 'Duration loss' (targets log1p) whose Targets are the
// aligner's Durations. Every loss steps Adam.
struct Aligner {
    Graph g;
    int embedding = -1, mel = -1, means_head = -1, aligner = -1, prior = -1, prior_loss = -1, decoder = -1;
    int frames_head = -1, duration_head = -1, duration_loss = -1, adam = -1;
};

inline Aligner AlignerGraph(size_t bins = 12, const Params& speech_params = {}) {
    Aligner a{PairedBase(speech_params, "speech", {}, {}, T::L1Loss)};
    Graph& g = a.g;
    for (const auto& node : g.nodes)
        if (node.type == T::Adam) a.adam = node.id;
    const std::string units = std::to_string(bins);
    a.embedding = g.Add(T::Embedding, "Text embedding", {{"num_embeddings", "64"}, {"embedding_dim", "8"}});
    a.mel = g.Add(T::MelSpectrogram, "Mel", {{"n_fft", "256"}, {"hop_length", "128"}, {"n_mels", units}});
    a.means_head = g.Add(T::TimeDistributed, "Means head", {{"units", units}});
    a.aligner = g.Add(T::MonotonicAlignment, "Aligner");
    a.prior = g.Add(T::LengthRegulator, "Prior");
    a.prior_loss = g.Add(T::MSELoss, "Prior loss");
    a.decoder = g.Add(T::LengthRegulator, "Decoder");
    a.frames_head = g.Add(T::TimeDistributed, "Frames head", {{"units", units}});
    a.duration_head = g.Add(T::TimeDistributed, "Duration head", {{"units", "1"}});
    a.duration_loss = g.Add(T::MSELoss, "Duration loss", {{"targets", "log1p"}});
    g.Field("text", a.embedding);
    g.Field("audio", a.mel);
    g.Link(a.embedding, a.means_head);
    g.Link(a.means_head, a.aligner, 0, 0);
    g.Link(a.mel, a.aligner, 0, 1);
    g.Link(a.means_head, a.prior, 0, 0);
    g.Link(a.aligner, a.prior, 0, 1);
    g.Link(a.prior, a.prior_loss, 0, 0);
    g.Link(a.mel, a.prior_loss, 0, 1);
    g.Link(a.prior_loss, a.adam);
    g.Link(a.embedding, a.decoder, 0, 0);
    g.Link(a.aligner, a.decoder, 0, 1);
    g.Link(a.embedding, a.duration_head);
    g.Link(a.duration_head, a.decoder, 0, 2);
    g.Link(a.decoder, a.frames_head);
    g.Link(a.frames_head, g.loss, 0, 0);
    g.Link(a.mel, g.loss, 0, 1);
    g.Link(a.duration_head, a.duration_loss, 0, 0);
    g.Link(a.aligner, a.duration_loss, 0, 1);
    g.Link(a.duration_loss, a.adam);
    return a;
}

// A loaded paired set of 8 rows (the longest text 11 characters), whole clips,
// no speakers and no durations column, told to the compiler under any name.
inline void InstallPairedSpeechSet(const std::string& fingerprint) {
    auto manifest = std::make_shared<cyxwiz::AudioManifest>();
    manifest->paired = true;
    manifest->fingerprint = fingerprint;
    for (const char* text :
         {"the cat sat", "a dog ran", "we sing", "hello there", "red sky", "blue sea", "old tree", "my hat"}) {
        const size_t i = manifest->rows.size();
        cyxwiz::AudioManifestRow row;
        row.path = "clip" + std::to_string(i) + ".wav";
        row.sample_rate = 8000;
        row.channels = 1;
        row.frames = 1500 + 30 * static_cast<int64_t>(i);
        row.rms = 0.1;
        row.text = text;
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

inline cyxwiz::TrainingConfiguration Compile(const Graph& g) {
    return cyxwiz::GraphCompiler{}.Compile(g.nodes, g.links, false);
}

inline std::string ErrorsOf(const cyxwiz::TrainingConfiguration& config) {
    std::string text;
    for (const auto& issue : config.issues)
        if (issue.level == cyxwiz::IssueLevel::Error) text += "[" + issue.node_name + "] " + issue.message + "; ";
    return text;
}

}  // namespace cyxwiz::test::paired_graph
