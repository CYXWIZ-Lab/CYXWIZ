#pragma once

// Graphs on a table of recordings and what is said in them, a pin of the Data
// Loader for each column (TOFIX251 251.13), for the tests that compile, train
// and resume them: the Data Input, its Data Split and Data Loader, and the
// acceptance graph (the design's Q4 (b)): text
// -> Embedding -> Global Avg Pool, audio -> Mel Spectrogram -> Global Avg
// Pool, Concatenate -> Dense -> Cross Entropy on the speaker pin; and a
// durations model (TOFIX251 251.14); a Length Regulator graph (251.16) and
// the aligner graph (251.16a). Training core only: a test that links
// nothing else can use it, with a table whose sounds are made up (InstallRows).

#include "data_column_test_util.h"

#include "../src/core/arrow_dataset.h"
#include "../src/core/audio_features.h"
#include "../src/core/data_parts.h"
#include "../src/core/data_types.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/graph_compiler_dataset_hooks.h"
#include "../src/core/graph_node_factory.h"
#include "../src/core/part_reader.h"
#include "../src/gui/node_import_guardrails.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz::test::paired_graph {

using T = ::gui::NodeType;
using Params = std::map<std::string, std::string>;

// The pins of these graphs, a column each.
inline constexpr const char* kPins =
    "text: text(text); speaker: category(speaker); audio: sound(file); durations: number_list(durations) as=int32";
// How their columns are read: the sounds at 8000 Hz, and the durations counted
// in frames of the graph's Mel, or in milliseconds.
inline constexpr const char* kCountedInFrames = R"({"file":{"sample_rate":"8000"},"durations":{"counted_in":"mel_frames"}})";
inline constexpr const char* kCountedInMilliseconds = R"({"file":{"sample_rate":"8000"},"durations":{"counted_in":"milliseconds"}})";

struct Graph {
    std::vector<::gui::MLNode> nodes;
    std::vector<::gui::NodeLink> links;
    int next_node = 1, next_pin = 1, next_link = 1;
    int speech = -1, split = -1, loader = -1, loss = -1;

    int Add(T type, const std::string& name, const Params& params = {}) {
        ::gui::MLNode node = ::gui::CreateGraphNode(type, name, next_node, next_pin);
        for (const auto& [key, value] : params) node.parameters[key] = value;
        // A Data Loader's outputs follow its list of pins, as a load builds them.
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
    // A pin of the Data Loader to an input of `to`.
    void Field(const std::string& part, int to, size_t to_pin = 0) {
        LinkPins(loader, PinId(loader, part, false), to, Node(to).inputs.at(to_pin).id);
    }
};

// The Data Input of the table `dataset` -> Data Split (50 / 25 / 25, file
// order) -> Data Loader (batches of 4, 2 epochs) with a pin a column
// (text, speaker, audio, durations); a loss named "Loss" (Cross Entropy
// unless `loss_type` says) and Adam. `speech_params` and `split_params` add to or replace the nodes'
// parameters.
inline Graph PairedBase(const Params& speech_params = {}, const std::string& dataset = "speech",
                        const Params& split_params = {}, const Params& loader_params = {},
                        T loss_type = T::CrossEntropyLoss) {
    Graph g;
    Params params = {{"file_category", "tabular"},
                     {"dataset_name", dataset},
                     {"label_column", ""},
                     {"data_loaded", "true"},
                     {"configured", "true"},
                     {cyxwiz::kColumnTypesParameter, R"({"file":"sound","text":"text","speaker":"category","durations":"number_list"})"},
                     {cyxwiz::kColumnReadingParameter, kCountedInFrames}};
    for (const auto& [key, value] : speech_params) params[key] = value;
    Params split = {{"train_ratio", "0.5"}, {"val_ratio", "0.25"}, {"test_ratio", "0.25"},
                    {"shuffle", "false"},   {"stratified", "false"}};
    for (const auto& [key, value] : split_params) split[key] = value;
    Params loader = {{"batch_size", "4"}, {"epochs", "2"}, {cyxwiz::kPinsParameter, kPins}};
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
// the durations on its Targets. The audio pin is linked to each
// of `features` (a type and a name; n_fft 256, hop 128, a Mel's 12 bands),
// whose output stays unlinked: the model does not read them, and one gives
// the frames the durations are counted in.
inline Graph DurationsGraph(const std::vector<std::pair<T, std::string>>& features,
                            Graph g = PairedBase({}, "speech", {}, {}, T::MSELoss)) {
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

// A Length Regulator graph (TOFIX251 251.16), the durations a column's:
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
    SpeechFrames s{PairedBase({}, "speech", {}, {}, T::L1Loss)};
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

// The aligner graph (TOFIX251 251.16a, design tofix251_s16 section 15), which
// finds the durations: text -> Embedding (64 rows of 8, 'Text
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

// Two encoders that learn matching pairs (TOFIX222): text -> Embedding (64 rows
// of 8, 'Text embedding') -> GRU 8 ('Text GRU', its last step) -> Dense 6 ('Text
// row') -> A; audio -> 'Mel' (12 bands; n_fft 256, hop 128) -> GRU 8 ('Audio
// GRU', its last step) -> Dense 6 ('Audio row') -> B; Paired Embeddings ('Pairs',
// with `settings`) -> the base's Matching Pairs Loss ('Loss'), whose Same item
// is the text.
struct MatchingPairs {
    Graph g;
    int embedding = -1, text_gru = -1, text_row = -1, mel = -1, audio_gru = -1, audio_row = -1, pairs = -1;
    int adam = -1;
};

inline MatchingPairs MatchingPairsGraph(const Params& settings = {}, const Params& loader_params = {},
                                        const Params& split_params = {}, const Params& speech_params = {}) {
    MatchingPairs m{PairedBase(speech_params, "speech", split_params, loader_params, T::MatchingPairsLoss)};
    Graph& g = m.g;
    for (const auto& node : g.nodes)
        if (node.type == T::Adam) m.adam = node.id;
    const Params gru = {{"hidden_size", "8"}, {"return_sequences", "false"}};
    m.embedding = g.Add(T::Embedding, "Text embedding", {{"num_embeddings", "64"}, {"embedding_dim", "8"}});
    m.text_gru = g.Add(T::GRU, "Text GRU", gru);
    m.text_row = g.Add(T::Dense, "Text row", {{"units", "6"}});
    m.mel = g.Add(T::MelSpectrogram, "Mel", {{"n_fft", "256"}, {"hop_length", "128"}, {"n_mels", "12"}});
    m.audio_gru = g.Add(T::GRU, "Audio GRU", gru);
    m.audio_row = g.Add(T::Dense, "Audio row", {{"units", "6"}});
    m.pairs = g.Add(T::PairedEmbeddings, "Pairs", settings);
    g.Field("text", m.embedding);
    g.Link(m.embedding, m.text_gru);
    g.Link(m.text_gru, m.text_row);
    g.Link(m.text_row, m.pairs, 0, 0);
    g.Field("audio", m.mel);
    g.Link(m.mel, m.audio_gru);
    g.Link(m.audio_gru, m.audio_row);
    g.Link(m.audio_row, m.pairs, 0, 1);
    g.Link(m.pairs, g.loss, 0, 0);
    g.Field("text", g.loss, 1);
    return m;
}

// A row of a made-up table: a recording of `samples` at 8000 Hz, and what is
// said in it.
struct MadeUpRow {
    std::string text, speaker;
    int64_t samples = 0;
    std::string durations{};  // "3 4 2", one a character; empty: even ones in the frames of a hop of 128
};

// The reader of the sounds of a made-up table, which are no files: a cell's name
// tells how long its recording is ("clip3_1590.wav", 1590 samples). It gives
// what a graph is compiled by, and no values.
class MadeUpSounds final : public cyxwiz::PartReader {
public:
    explicit MadeUpSounds(const cyxwiz::PartSource& source) : PartReader(source) {
        ++Made();
        if (const auto* steps = source.run ? source.run->loader_pins.SoundsOf(Pin().name) : nullptr) features_ = steps->features;
        if (const std::string refusal = cyxwiz::SoundNodesRefusal(features_); !refusal.empty()) throw std::runtime_error("Pin '" + Pin().name + "': " + refusal);
        format_.steps = true;
        format_.row = {cyxwiz::AudioFeatureBins(features_)};
        format_.multiple = 32, format_.above = 256;
        const auto column = source.table->column(source.columns.front());
        for (int64_t row = 0; row < column->length(); ++row) {
            names_.push_back((*column->GetScalar(row))->ToString());
            samples_.push_back(std::stoll(names_.back().substr(names_.back().rfind('_') + 1)));
            format_.longest = std::max(format_.longest, static_cast<size_t>(Frames(samples_.back())));
        }
    }
    bool Prepare(const cyxwiz::PartPreparation&) override { return true; }
    void Lengths(const cyxwiz::BatchRows& batch, int32_t* lengths) const override {
        for (size_t i = 0; i < batch.rows.size(); ++i) lengths[i] = static_cast<int32_t>(Frames(samples_[batch.rows[i]]));
    }
    void Write(const cyxwiz::BatchRows&, std::span<const int32_t>, size_t, std::byte*, cyxwiz::PartScratch&) const override {
        throw std::logic_error("the sounds of this test are made up");
    }
    std::string FileOfRow(size_t row) const override { return names_[row]; }
    TimeOfRows Time(std::span<const int8_t>) const override {
        const auto [shortest, longest] = std::minmax_element(samples_.begin(), samples_.end());
        if (LengthsUnknown()) return {kRate, cyxwiz::AudioFeatureHop(features_, kRate)};
        return {kRate, cyxwiz::AudioFeatureHop(features_, kRate), *shortest, *longest};
    }

    static constexpr int kRate = 8000;
    // As of a column with a Sample rate of its own whose files nobody has read.
    static bool& LengthsUnknown() {
        static bool unknown = false;
        return unknown;
    }
    // How many were made so far: one each time the rows are looked at.
    static size_t& Made() {
        static size_t made = 0;
        return made;
    }

private:
    int64_t Frames(int64_t samples) const { return cyxwiz::AudioFeatureFrames(features_, kRate, samples); }

    cyxwiz::AudioPreprocessingConfig features_;
    std::vector<std::string> names_;
    std::vector<int64_t> samples_;
};

// The table of `rows`, with a column of speakers and one of durations when asked
// for, told to the compiler as the one that is loaded under any name.
inline std::shared_ptr<arrow::Table> InstallRows(const std::vector<MadeUpRow>& rows, bool speakers = true, bool durations = true) {
    std::vector<std::optional<std::string>> files, texts, who, counts;
    for (size_t i = 0; i < rows.size(); ++i) {
        const MadeUpRow& row = rows[i];
        files.push_back("clip" + std::to_string(i) + "_" + std::to_string(row.samples) + ".wav");
        texts.push_back(row.text);
        who.push_back(row.speaker);
        std::string counted = row.durations;
        const size_t characters = row.text.size(), frames = static_cast<size_t>(row.samples / 128 + 1);
        for (size_t c = 0; row.durations.empty() && c < characters; ++c)
            counted += (c ? " " : "") + std::to_string(frames / characters + (c < frames % characters ? 1 : 0));
        counts.push_back(counted);
    }
    std::vector<std::pair<std::string, data_columns_test::Column>> columns = {{"file", data_columns_test::Texts(files)}, {"text", data_columns_test::Texts(texts)}};
    if (speakers) columns.push_back({"speaker", data_columns_test::Texts(who)});
    if (durations) columns.push_back({"durations", data_columns_test::Texts(counts)});
    const auto table = data_columns_test::TableOf(columns);
    cyxwiz::TypesOfData::Instance().SetReader(cyxwiz::kSoundType, [](const cyxwiz::PartSource& source) -> std::unique_ptr<cyxwiz::PartReader> {
        return std::make_unique<MadeUpSounds>(source);
    });
    cyxwiz::GraphCompilerDatasetHooks hooks;
    hooks.is_dataset_registered = [](const std::string&) { return true; };
    cyxwiz::SetGraphCompilerDatasetHooks(hooks);
    cyxwiz::GraphDatasetCatalog catalog;
    catalog.arrow_dataset = [loaded = std::make_shared<cyxwiz::ArrowDataset>(table, "speech")](const std::string&) { return loaded; };
    cyxwiz::SetGraphDatasetCatalog(catalog);
    return table;
}

// A made-up table of 8 rows, the longest text 11 characters, unless `rows` says
// more, whose texts are one of the 8 and the row's number. Speakers (A and B in
// turn) only when asked for.
inline void InstallPairedSpeechSet(const std::string& /*name*/, size_t rows = 8, bool speakers = false) {
    const char* const texts[] = {"the cat sat", "a dog ran", "we sing",  "hello there",
                                 "red sky",     "blue sea",  "old tree", "my hat"};
    std::vector<MadeUpRow> made;
    for (size_t i = 0; i < rows; ++i)
        made.push_back({i < 8 ? std::string(texts[i]) : texts[i % 8] + (" " + std::to_string(i)), i % 2 == 0 ? "A" : "B",
                        1500 + 30 * static_cast<int64_t>(i)});
    InstallRows(made, speakers);
}

inline int NodeNamed(const Graph& g, const std::string& name) {
    for (const auto& node : g.nodes)
        if (node.name == name) return node.id;
    return -1;
}

// `added` between `node` and everything that read it.
inline void InsertAfter(Graph& g, int node, int added) {
    for (auto& link : g.links)
        if (link.from_node == node) {
            link.from_node = added;
            link.from_pin = g.Node(added).outputs.at(0).id;
        }
    g.Link(node, added);
}

// The speaker's vector added to every character's.
inline void AddSpeaker(Graph& g, int characters) {
    const int speaker = g.Add(T::Embedding, "Speaker embedding", {{"num_embeddings", "3"}, {"embedding_dim", "8"}});
    const int row = g.Add(T::Unsqueeze, "Speaker row", {{"dim", "0"}});
    const int sum = g.Add(T::Add, "With speaker");
    InsertAfter(g, characters, sum);
    g.Field("speaker", speaker);
    g.Link(speaker, row);
    g.Link(row, sum, 0, 1);
}

// The feed-forward part of a speech encoder (TOFIX251 251.20a), between `node`
// and everything that read it: Conv1D `kernel` -> ReLU -> Conv1D `kernel`, both
// 'same', plus the node's own output, -> Layer Norm. Its nodes begin with
// `name`; returns the Layer Norm.
inline int AddConvBlock(Graph& g, int node, const std::string& name, int kernel, size_t width) {
    const Params conv = {{"filters", std::to_string(width)}, {"kernel_size", std::to_string(kernel)}, {"padding", "same"}};
    const int sum = g.Add(T::Add, name + " sum");
    InsertAfter(g, node, sum);
    const int first = g.Add(T::Conv1D, name + " conv 1", conv);
    const int act = g.Add(T::ReLU, name + " act");
    const int second = g.Add(T::Conv1D, name + " conv 2", conv);
    const int norm = g.Add(T::LayerNorm, name + " norm");
    g.Link(node, first);
    g.Link(first, act);
    g.Link(act, second);
    g.Link(second, sum, 0, 1);
    InsertAfter(g, sum, norm);
    return norm;
}

// The aligner graph as a voice model is built, at a small size: the speaker's
// vector on every character; a Transformer Encoder and a Conv1D block (kernel
// 3) on the characters and again (kernel 5) on the frames; a duration head of
// Conv1D 3 -> ReLU -> Layer Norm -> Time Distributed 1. The duration loss
// weighs 0.1.
inline Aligner VoiceGraph(size_t bins = 12) {
    Aligner a = AlignerGraph(bins);
    Graph& g = a.g;
    const Params encoder = {{"d_model", "8"}, {"num_heads", "2"}, {"dim_feedforward", "16"}, {"dropout", "0"},
                            {"ffn_dropout", "0"}};
    AddSpeaker(g, a.embedding);
    const int text = g.Add(T::TransformerEncoder, "Text encoder", encoder);
    InsertAfter(g, NodeNamed(g, "With speaker"), text);
    const int characters = AddConvBlock(g, text, "Text", 3, 8);
    const int frames = g.Add(T::TransformerEncoder, "Frame encoder", encoder);
    InsertAfter(g, a.decoder, frames);
    AddConvBlock(g, frames, "Frame", 5, 8);

    const int conv = g.Add(T::Conv1D, "Duration conv", {{"filters", "6"}, {"kernel_size", "3"}, {"padding", "same"}});
    const int act = g.Add(T::ReLU, "Duration act");
    const int norm = g.Add(T::LayerNorm, "Duration norm");
    std::erase_if(g.links, [&](const ::gui::NodeLink& link) { return link.to_node == a.duration_head; });
    g.Link(characters, conv);
    g.Link(conv, act);
    g.Link(act, norm);
    g.Link(norm, a.duration_head);
    g.Node(a.duration_loss).parameters["loss_weight"] = "0.1";
    return a;
}

// The recordings' pitch in a graph whose `decoder` is a Length Regulator
// (TOFIX251 251.20b, its design section 7): 'Pitch' on the audio pin -> 'Pitch
// average' (Duration Average: Values, Weights = Voiced, Durations = the
// decoder's) -> 'Pitch conv' (Conv1D 3 'same', `width` wide) -> 'With pitch'
// (Add) between what the decoder read and the decoder. With `head`: the same text -> 'Pitch
// head' (Time Distributed 1) -> Predicted and 'Pitch loss' (MSE, weight 0.1)
// whose Targets are the average.
struct PitchParts {
    int pitch = -1, average = -1, conv = -1, sum = -1, head = -1, loss = -1;
};

inline PitchParts AddPitch(Graph& g, int decoder, size_t width = 8, const Params& settings = {}, bool head = true) {
    PitchParts p;
    const auto link_into = [&](size_t input) {
        const int pin = g.Node(decoder).inputs.at(input).id;
        return std::find_if(g.links.begin(), g.links.end(),
                            [pin](const ::gui::NodeLink& link) { return link.to_pin == pin; });
    };
    const int durations_node = link_into(1)->from_node, durations_pin = link_into(1)->from_pin;
    const int text = link_into(0)->from_node;
    g.links.erase(link_into(0));
    p.pitch = g.Add(T::Pitch, "Pitch", settings);
    p.average = g.Add(T::DurationAverage, "Pitch average");
    p.conv = g.Add(T::Conv1D, "Pitch conv",
                   {{"filters", std::to_string(width)}, {"kernel_size", "3"}, {"padding", "same"}});
    p.sum = g.Add(T::Add, "With pitch");
    g.Field("audio", p.pitch);
    g.Link(p.pitch, p.average, 0, 0);
    g.Link(p.pitch, p.average, 1, 1);
    g.LinkPins(durations_node, durations_pin, p.average, g.Node(p.average).inputs.at(2).id);
    g.Link(p.average, p.conv);
    g.Link(text, p.sum, 0, 0);
    g.Link(p.conv, p.sum, 0, 1);
    g.Link(p.sum, decoder, 0, 0);
    if (head) {
        const int adam = std::find_if(g.nodes.begin(), g.nodes.end(), [](const ::gui::MLNode& n) {
                             return n.type == T::Adam;
                         })->id;
        p.head = g.Add(T::TimeDistributed, "Pitch head", {{"units", "1"}});
        p.loss = g.Add(T::MSELoss, "Pitch loss", {{"loss_weight", "0.1"}});
        g.Link(text, p.head);
        g.Link(p.head, p.average, 0, 3);
        g.Link(p.head, p.loss, 0, 0);
        g.Link(p.average, p.loss, 0, 1);
        g.Link(p.loss, adam);
    }
    return p;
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

// The graph as the editor saves it (a run's graph.cyxgraph): each node's id,
// type, name and parameters, each link by its pins' indices.
inline std::string SavedGraphJson(const Graph& g) {
    nlohmann::json document = ::gui::detail::CreateSerializedGraphDocument("1.0");
    document["nodes"] = nlohmann::json::array();
    document["links"] = nlohmann::json::array();
    for (const auto& node : g.nodes)
        document["nodes"].push_back({{"id", node.id},
                                     {"type", static_cast<int>(node.type)},
                                     {"name", node.name},
                                     {"parameters", node.parameters}});
    const auto index_of = [&g](int node, int pin, bool input) {
        for (const auto& n : g.nodes) {
            if (n.id != node) continue;
            const auto& pins = input ? n.inputs : n.outputs;
            for (size_t i = 0; i < pins.size(); ++i)
                if (pins[i].id == pin) return static_cast<int>(i);
        }
        return -1;
    };
    for (const auto& link : g.links)
        document["links"].push_back({{"id", link.id},
                                     {"from_node", link.from_node},
                                     {"from_pin", link.from_pin},
                                     {"from_pin_index", index_of(link.from_node, link.from_pin, false)},
                                     {"to_node", link.to_node},
                                     {"to_pin", link.to_pin},
                                     {"to_pin_index", index_of(link.to_node, link.to_pin, true)}});
    return document.dump(2);
}

}  // namespace cyxwiz::test::paired_graph
