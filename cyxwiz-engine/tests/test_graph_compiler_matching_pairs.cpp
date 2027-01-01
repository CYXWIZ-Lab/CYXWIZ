// Two encoders that learn matching pairs, at Compile (TOFIX222): a text and an
// audio encoder into a Paired Embeddings and a Matching Pairs Loss, whose Same
// item is the text, compile in both forms, though the text is what the model
// reads and is padded token ids, which every other loss is still refused. Each
// graph that could teach nothing is refused, or warned about, on its node in its
// own words, and nothing else is said beside it. Then what the compiled graph
// says to those who build and place it: the loss's form, the model's tensors,
// the cut contract, the N x N tables in the memory estimate, and the export: a
// PyTorch script, and a refusal that says so for every other framework.
#include "paired_speech_graph_test_util.h"

#include "../src/core/code_export.h"
#include "../src/core/execution_placement_plan.h"
#include "../src/core/matching_pairs.h"
#include "../src/core/model_builder.h"
#include "../src/core/model_cut_contract.h"
#include "../src/core/model_memory_estimate.h"

#include <cyxwiz/losses/matching_pairs.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <iostream>
#include <map>
#include <string>
#include <tuple>
#include <vector>

using namespace cyxwiz::test::paired_graph;
using cyxwiz::IssueLevel;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    if (!condition) {
        ++failures;
        std::cout << "  FAIL: " << message << "\n";
    }
}

struct Said {
    IssueLevel level;
    std::string node, words;
};
Said Error(const std::string& node, const std::string& words) { return {IssueLevel::Error, node, words}; }
Said Warning(const std::string& node, const std::string& words) { return {IssueLevel::Warning, node, words}; }

std::string IssuesOf(const cyxwiz::TrainingConfiguration& config) {
    std::string text;
    for (const auto& issue : config.issues)
        if (issue.level != IssueLevel::Info)
            text += std::string("\n      ") + (issue.level == IssueLevel::Error ? "error" : "warning") + " [" +
                    issue.node_name + "] " + issue.message;
    return text;
}

// `node` is told this error and no other; other nodes may have their own fault.
void SaysOn(const std::string& name, const Graph& g, const std::string& node, const std::string& words) {
    const auto config = Compile(g);
    std::vector<std::string> said;
    for (const auto& issue : config.issues)
        if (issue.level == IssueLevel::Error && issue.node_name == node) said.push_back(issue.message);
    Check(said == std::vector<std::string>{words}, name + ": expected on " + node + " only\n      " + words + "\n    and got" +
                                                       IssuesOf(config));
}

// The graph is told these errors and warnings, and no other.
void Says(const std::string& name, const Graph& g, const std::vector<Said>& wanted) {
    const auto config = Compile(g);
    size_t said = 0;
    for (const auto& issue : config.issues) said += issue.level != IssueLevel::Info;
    const bool all = std::all_of(wanted.begin(), wanted.end(), [&](const Said& w) {
        return std::any_of(config.issues.begin(), config.issues.end(), [&](const auto& issue) {
            return issue.level == w.level && issue.node_name == w.node && issue.message == w.words;
        });
    });
    const bool refused = std::any_of(wanted.begin(), wanted.end(), [](const Said& w) { return w.level == IssueLevel::Error; });
    std::string expected;
    for (const Said& w : wanted) expected += "\n      [" + w.node + "] " + w.words;
    Check(all && said == wanted.size() && config.HasErrors() == refused,
          name + ": expected only" + (expected.empty() ? " nothing" : expected) + "\n    and got" + IssuesOf(config));
}

const cyxwiz::CompiledLayer* LayerOf(const cyxwiz::TrainingConfiguration& config, int node_id) {
    const auto found = std::find_if(config.layers.begin(), config.layers.end(),
                                    [node_id](const cyxwiz::CompiledLayer& l) { return l.node_id == node_id; });
    return found == config.layers.end() ? nullptr : &*found;
}

std::string Held(const std::map<std::string, std::string>& parameters, const char* name) {
    const auto found = parameters.find(name);
    return found == parameters.end() ? "(none)" : found->second;
}

void Unlink(Graph& g, int to, size_t input) {
    const int pin = g.Node(to).inputs.at(input).id;
    std::erase_if(g.links, [pin](const ::gui::NodeLink& link) { return link.to_pin == pin; });
}

// `input` of `to` from the first output of `from` instead of what fed it.
void Rewire(Graph& g, int from, int to, size_t input) {
    Unlink(g, to, input);
    g.Link(from, to, 0, input);
}

// Nodes that nothing reads any more, with their links.
void Remove(Graph& g, const std::vector<int>& ids) {
    const auto gone = [&ids](int id) { return std::find(ids.begin(), ids.end(), id) != ids.end(); };
    std::erase_if(g.links, [&](const ::gui::NodeLink& link) { return gone(link.from_node) || gone(link.to_node); });
    std::erase_if(g.nodes, [&](const ::gui::MLNode& node) { return gone(node.id); });
}
std::vector<int> TextSide(const MatchingPairs& m) { return {m.embedding, m.text_gru, m.text_row}; }
// The Mel stays: paired speech counts its frames with it, read by the model or not.
std::vector<int> AudioSide(const MatchingPairs& m) { return {m.audio_gru, m.audio_row}; }

// Every set here, by its rows; each has its own fingerprint, so its facts are its own.
void Install(size_t rows, bool speakers = false) {
    InstallPairedSpeechSet("pairs " + std::to_string(rows) + (speakers ? " with speakers" : ""), rows, speakers);
}
// Train 24 (six batches of 4), Validation 12, Test 12: nothing to warn about.
constexpr size_t kRows = 48;

const std::string kSameItemWords =
    "'Loss' \xC2\xB7 Same item says which rows are the same thing: wire the Data Loader's text to it";
const std::string kAloneWords =
    "'Loss' trains alone in this version: it judges the run by search, which a second loss has no part in";
std::string FedBy(const std::string& node) {
    return "'Loss' needs a Paired Embeddings before it, which takes the two encoders and holds the learned scale; '" +
           node + "' feeds it. Wire the two encoders into a Paired Embeddings, and that into the loss";
}
std::string ReadBy(const std::string& reader) {
    return "'Pairs' gives two rows of numbers per sample for a Matching Pairs Loss, and " + reader + " reads it";
}
std::string Unlinked(const std::string& pin, const std::string& node) {
    return "Required input pin '" + pin + "' on node '" + node + "' has no incoming connection";
}
std::string SharedPart(const std::string& parts, const std::string& alone) {
    return "A and B of 'Pairs' are both made from " + parts + ": a pair would match by " + alone +
           " alone and teach nothing. Give each side its own part";
}

void CheckAccepted() {
    std::cout << "a text and an audio encoder\n";
    for (const char* form : {"softmax", "sigmoid"}) {
        const std::string name = form;
        const bool sigmoid = name == "sigmoid";
        const MatchingPairs m = MatchingPairsGraph({{"form", form}, {"start_scale", "10"}, {"start_bias", "-8"}});
        Says(name + ", the right graph", m.g, {});
        const auto config = Compile(m.g);
        const cyxwiz::CompiledLayer* pairs = LayerOf(config, m.pairs);
        Check(pairs && pairs->input_shape == std::vector<size_t>{6} &&
                  pairs->output_shape == std::vector<size_t>{2, sigmoid ? 7u : 6u},
              name + ": two rows of 6 a sample, and the bias's number in the Sigmoid form");
        Check(pairs && Held(pairs->parameters, "start_scale") == "10" && Held(pairs->parameters, "form") == name,
              name + ": the layer keeps its form and start values");
        Check(config.losses.size() == 1 && config.losses[0].type == T::MatchingPairsLoss &&
                  config.losses[0].target_part == "text" && config.losses[0].target_padded &&
                  Held(config.losses[0].params, "form") == name && Held(config.loss_params, "form") == name,
              name + ": the loss takes the layer's form and compares the texts");
        Check(cyxwiz::UsesPairTargets(config) && cyxwiz::UsesValueTargets(config) && !config.target.required_by_objective,
              name + ": no label is read");
        Check(config.RunsOnGraphRuntime() && config.multi_input_layer_node_ids == std::vector<int>{m.pairs},
              name + ": the graph runtime gives the layer its two inputs");
        const auto* text = config.FieldNamed("text");
        Check(text && text->role == cyxwiz::FieldRole::Input, name + ": the text is an input of the model too");
        Check(config.field_rows == std::array<size_t, 3>{24, 12, 12}, name + ": the set's rows in its three parts");
        const auto sides = cyxwiz::PairSideParts(config.graph_plan, m.pairs);
        Check(sides[0] == std::vector<std::string>{"text"} && sides[1] == std::vector<std::string>{"audio"},
              name + ": A is made from the text and B from the audio");
        Check(cyxwiz::PairSideNames(config.graph_plan) == std::array<std::string, 2>{"text", "audio"} &&
                  cyxwiz::PairSideNames({}) == std::array<std::string, 2>{"A", "B"},
              name + ": and they are called so, or A and B where the graph does not say");

        // What it builds.
        const auto built = cyxwiz::BuildExecutableFromConfig(config);
        Check(built.ok(), name + ": the model is built: " + built.error_message);
        if (!built.ok()) continue;
        std::map<std::string, float> held;
        for (const auto& entry : built.model->GetState())
            for (const char* weight : {".log_scale", ".bias"})
                if (entry.value.NumElements() == 1 && entry.name.ends_with(weight))
                    held[weight] = entry.value.Data<float>()[0];
        Check(held.count(".log_scale") && std::abs(held[".log_scale"] - std::log(10.0f)) < 1e-6f,
              name + ": the scale starts at 10");
        Check(held.count(".bias") == (sigmoid ? 1u : 0u) && (!sigmoid || held[".bias"] == -8.0f),
              name + ": the bias starts at -8, and only the Sigmoid form has one");
        const auto loss = cyxwiz::BuildLossFromConfig(config);
        const auto* matching = dynamic_cast<const cyxwiz::MatchingPairsLoss*>(loss.get());
        Check(matching && (matching->Form() == cyxwiz::MatchingPairsForm::Sigmoid) == sigmoid,
              name + ": the loss is built in the layer's form");

        // Where it is placed.
        cyxwiz::ExecutionDeviceContext context;
        context.requested_backend = context.effective_backend = "cpu";
        const auto plan = cyxwiz::BuildExecutionPlacementPlan(config, context);
        Check(plan.IsExecutable(), name + ": every part of the step is placed: " + plan.FatalBlockerSummary());
    }

    // The two nodes as the palette makes them.
    cyxwiz::PairedEmbeddingsSettings read;
    MatchingPairs fresh = MatchingPairsGraph();
    Check(cyxwiz::ReadPairedEmbeddings(fresh.g.Node(fresh.pairs).parameters, read).empty() && read.form == cyxwiz::MatchingPairsForm::Sigmoid &&
              read.start_scale == 10.0f && read.start_bias == -10.0f,
          "a new Paired Embeddings: Sigmoid, from a scale of 10 and a bias of -10");
    cyxwiz::PairedEmbeddingsSettings unset;
    Check(cyxwiz::ReadPairedEmbeddings({}, unset).empty() && unset.form == read.form && unset.start_scale == read.start_scale &&
              unset.start_bias == read.start_bias,
          "and one without settings is the same");
    Says("a new pair of nodes", fresh.g, {});
}

void CheckPredictions() {
    std::cout << "what feeds the loss, and what reads the pairs\n";
    MatchingPairs dense = MatchingPairsGraph();
    Rewire(dense.g, dense.text_row, dense.g.loss, 0);
    Remove(dense.g, {dense.pairs});
    Remove(dense.g, AudioSide(dense));
    Says("a Dense into the loss", dense.g, {Error("Loss", FedBy("Text row"))});
    // A layer between them hands on another prediction, and is said once.
    MatchingPairs between = MatchingPairsGraph();
    InsertAfter(between.g, between.pairs, between.g.Add(T::Dropout, "Drop"));
    Says("a Dropout between them", between.g, {Error("Loss", FedBy("Drop"))});

    // Another loss on the pairs, whatever it reads as its targets.
    struct Other {
        T type;
        const char* name;
        const char* target;
    };
    for (const Other& other : {Other{T::MSELoss, "MSE Loss", "audio"}, Other{T::MSELoss, "MSE Loss", "text"},
                               Other{T::CrossEntropyLoss, "CrossEntropy / Token CE", "text"},
                               Other{T::BCEWithLogits, "BCE with Logits", "text"}}) {
        MatchingPairs m = MatchingPairsGraph();
        const int loss = m.g.Add(other.type, "Other");
        Remove(m.g, {m.g.loss});
        m.g.Link(m.pairs, loss, 0, 0);
        if (std::string(other.target) == "audio") m.g.Link(m.mel, loss, 0, 1);
        else m.g.Field(other.target, loss, 1);
        m.g.Link(loss, m.adam);
        Says(std::string(other.name) + " on the pairs, the " + other.target + " as targets", m.g,
             {Error("Pairs", ReadBy("'Other' (" + std::string(other.name) + ")"))});
    }

    // An input of the two nodes with nothing linked to it.
    for (const auto& [node, input, pin] : {std::tuple{"Pairs", 0, "A"}, std::tuple{"Pairs", 1, "B"},
                                           std::tuple{"Loss", 0, "Predictions"}, std::tuple{"Loss", 1, "Same item"}}) {
        MatchingPairs m = MatchingPairsGraph();
        Unlink(m.g, NodeNamed(m.g, node), static_cast<size_t>(input));
        SaysOn(std::string(pin) + " not linked", m.g, node, Unlinked(pin, node));
    }
}

void CheckSides() {
    std::cout << "the two sides\n";
    MatchingPairs sizes = MatchingPairsGraph();
    sizes.g.Node(sizes.text_row).parameters["units"] = "128";
    sizes.g.Node(sizes.audio_row).parameters["units"] = "64";
    Says("two sizes", sizes.g,
         {Error("Pairs", "'Pairs' compares A and B number by number, and they have 128 and 64: end both encoders with a "
                         "Dense of the same size")});

    // Steps left in a side: the text's characters.
    MatchingPairs steps = MatchingPairsGraph();
    steps.g.Node(steps.text_gru).parameters["return_sequences"] = "true";
    Rewire(steps.g, steps.text_gru, steps.pairs, 0);
    Remove(steps.g, {steps.text_row});
    Says("steps on A", steps.g,
         {Error("Pairs", "'Pairs' reads one row of numbers per sample on A and gets [14, 8]: end the steps first with a "
                         "GRU, an Attentive Pool or a Global Avg Pool")});
    // The audio's features with no encoder.
    MatchingPairs features = MatchingPairsGraph();
    Rewire(features.g, features.mel, features.pairs, 1);
    Remove(features.g, AudioSide(features));
    const auto shape = Compile(features.g).input_shape;
    Check(shape.size() == 2, "the features have frames and bands");
    Says("features on B", features.g,
         {Error("Pairs", "'Pairs' reads one row of numbers per sample on B and gets [" + std::to_string(shape.at(0)) + ", " +
                             std::to_string(shape.at(1)) + "]: end the steps first with a GRU, an Attentive Pool or a "
                             "Global Avg Pool")});
    // The text's ids with no encoder: a row of numbers, and none to compare.
    MatchingPairs ids = MatchingPairsGraph();
    Remove(ids.g, TextSide(ids));
    ids.g.Field("text", ids.pairs, 0);
    Says("ids on A", ids.g,
         {Error("Pairs", "'Pairs' compares what two encoders make of their parts, and A gets the text itself: put its "
                         "encoder between them, such as an Embedding, a GRU and a Dense")});

    std::cout << "one part on both sides\n";
    MatchingPairs text = MatchingPairsGraph();
    Rewire(text.g, text.text_row, text.pairs, 1);
    Remove(text.g, AudioSide(text));
    Says("the text's one row twice", text.g, {Error("Pairs", SharedPart("the text", "its text"))});
    MatchingPairs audio = MatchingPairsGraph();
    Rewire(audio.g, audio.audio_row, audio.pairs, 0);
    Remove(audio.g, TextSide(audio));
    Says("the audio's one row twice", audio.g, {Error("Pairs", SharedPart("the audio", "its audio"))});
    // Two heads on one shared layer.
    MatchingPairs shared = MatchingPairsGraph();
    const int head = shared.g.Add(T::Dense, "Second head", {{"units", "6"}});
    shared.g.Link(shared.audio_gru, head);
    Rewire(shared.g, head, shared.pairs, 0);
    Remove(shared.g, TextSide(shared));
    Says("two heads on one encoder", shared.g, {Error("Pairs", SharedPart("the audio", "its audio"))});
    // B reads the text beside the audio, and its answer with it.
    MatchingPairs merged = MatchingPairsGraph();
    const int join = merged.g.Add(T::Add, "Join");
    InsertAfter(merged.g, merged.audio_row, join);
    merged.g.Link(merged.text_row, join, 0, 1);
    Says("the text added to the audio", merged.g, {Error("Pairs", SharedPart("the text", "its text"))});
    MatchingPairs both = MatchingPairsGraph();
    Rewire(both.g, both.audio_row, both.pairs, 0);
    const int sum = both.g.Add(T::Add, "Sum");
    both.g.Link(both.text_row, sum, 0, 0);
    both.g.Link(both.audio_row, sum, 0, 1);
    for (const size_t side : {size_t{0}, size_t{1}}) Rewire(both.g, sum, both.pairs, side);
    Says("both parts on both sides", both.g, {Error("Pairs", SharedPart("the text and the audio", "those"))});

    std::cout << "the layer's settings\n";
    for (const auto& [name, value, wanted] :
         {std::tuple{"start_scale", "0", "above 0 and at most 100"}, std::tuple{"start_scale", "-3", "above 0 and at most 100"},
          std::tuple{"start_scale", "101", "above 0 and at most 100"}, std::tuple{"start_scale", "sharp", "a number"},
          std::tuple{"start_scale", "nan", "a number"}, std::tuple{"start_bias", "none", "a number"},
          std::tuple{"start_bias", "inf", "a number"}, std::tuple{"form", "clip", "softmax or sigmoid"}}) {
        Params settings = {{"form", "sigmoid"}};
        settings[name] = value;
        Says(std::string(name) + " " + value, MatchingPairsGraph(settings).g,
             {Error("Pairs", std::string("'Pairs': ") + name + " must be " + wanted + ", not '" + value + "'")});
    }
    // At the edge, and a bias the Softmax form does not read (Properties hides it).
    Says("a scale of 100", MatchingPairsGraph({{"start_scale", "100"}}).g, {});
    Says("a bias in the Softmax form", MatchingPairsGraph({{"form", "softmax"}, {"start_bias", "none"}}).g, {});
}

void CheckSameItem() {
    std::cout << "which rows are the same\n";
    const auto wired = [](const std::string& part, const Params& speech = {}) {
        MatchingPairs m = MatchingPairsGraph({}, {}, {}, speech);
        Unlink(m.g, m.g.loss, 1);
        m.g.Field(part, m.g.loss, 1);
        return m.g;
    };
    Says("the audio", wired("audio"), {Error("Loss", kSameItemWords)});
    Says("the speaker of a set without speakers", wired("speaker"), {Error("Loss", kSameItemWords)});
    Says("the durations, found in the model", wired("durations"), {Error("Loss", kSameItemWords)});
    Says("the durations, from a column", wired("durations", {{"audio_durations", "column"}}), {Error("Loss", kSameItemWords)});
    Install(kRows, true);
    Says("the speaker", wired("speaker"), {Error("Loss", kSameItemWords)});
    Install(kRows);
    // Something the model or a step makes.
    MatchingPairs layer = MatchingPairsGraph();
    Rewire(layer.g, layer.text_row, layer.g.loss, 1);
    Says("a layer's output", layer.g, {Error("Loss", kSameItemWords)});
    MatchingPairs pairs = MatchingPairsGraph();
    Rewire(pairs.g, pairs.pairs, pairs.g.loss, 1);
    Says("the pairs themselves", pairs.g, {Error("Loss", kSameItemWords)});
    MatchingPairs mel = MatchingPairsGraph();
    Rewire(mel.g, mel.mel, mel.g.loss, 1);
    Says("the audio's features", mel.g, {Error("Loss", kSameItemWords)});
    MatchingPairs aligned = MatchingPairsGraph();
    const int means = aligned.g.Add(T::TimeDistributed, "Means", {{"units", "12"}});
    const int aligner = aligned.g.Add(T::MonotonicAlignment, "Aligner");
    aligned.g.Link(aligned.embedding, means);
    aligned.g.Link(means, aligner, 0, 0);
    aligned.g.Link(aligned.mel, aligner, 0, 1);
    Rewire(aligned.g, aligner, aligned.g.loss, 1);
    SaysOn("an aligner's durations", aligned.g, "Loss", kSameItemWords);
}

// The copy rule and the refusal of padded and token targets hold for every other loss.
void CheckOtherLosses() {
    std::cout << "the same targets for other losses\n";
    const auto one_loss = [](T type, const std::string& target, bool from_text) {
        Graph g = PairedBase({}, "speech", {}, {}, type);
        const int embedding = g.Add(T::Embedding, "Text embedding", {{"num_embeddings", "64"}, {"embedding_dim", "12"}});
        const int mel = g.Add(T::MelSpectrogram, "Mel", {{"n_fft", "256"}, {"hop_length", "128"}, {"n_mels", "12"}});
        const int head = g.Add(T::TimeDistributed, "Head", {{"units", "12"}});
        g.Field("text", embedding);
        g.Field("audio", mel);
        g.Link(from_text ? embedding : mel, head);
        g.Link(head, g.loss, 0, 0);
        if (target == "audio") g.Link(mel, g.loss, 0, 1);
        else g.Field(target, g.loss, 1);
        return Compile(g);
    };
    const auto refuses = [](const std::string& name, const cyxwiz::TrainingConfiguration& config, const std::string& words) {
        Check(ErrorsOf(config).find("[Loss] " + words) != std::string::npos, name + " is refused" + IssuesOf(config));
    };
    refuses("an L1 Loss on the audio its prediction is made from", one_loss(T::L1Loss, "audio", false),
            "'Loss \xC2\xB7 audio' reads the audio as its target, and its prediction is made from the audio: a model that "
            "reads its own target learns to copy it");
    refuses("a Cross Entropy on the text its prediction is made from", one_loss(T::CrossEntropyLoss, "text", true),
            "'Loss \xC2\xB7 text' reads the text as its target, and its prediction is made from the text: a model that reads "
            "its own target learns to copy it");
    refuses("a Cross Entropy on the padded text", one_loss(T::CrossEntropyLoss, "text", false),
            "'Loss' reads every position of its targets, and the text target is padded after each row's text. Losses that "
            "read each row's length: MSE, L1, Smooth L1 and Huber Loss");
    refuses("an MSE Loss on the text's ids", one_loss(T::MSELoss, "text", false),
            "The text target holds token ids, which are classes, and 'Loss' would learn them as numbers: a class loss that "
            "reads each row's length is not in this version");
}

void CheckSeveralLosses() {
    std::cout << "a second loss\n";
    const auto beside = [](T type, const std::string& target) {
        MatchingPairs m = MatchingPairsGraph();
        const int head = m.g.Add(T::Dense, "Head", {{"units", "2"}});
        const int loss = m.g.Add(type, "Second");
        m.g.Link(m.audio_gru, head);
        m.g.Link(head, loss, 0, 0);
        m.g.Field(target, loss, 1);
        m.g.Link(loss, m.adam);
        return m;
    };
    Install(kRows, true);
    Says("a Cross Entropy on the speakers", beside(T::CrossEntropyLoss, "speaker").g, {Error("Loss", kAloneWords)});
    // Each of these is refused among several losses for a reason of its own.
    MatchingPairs accumulated = beside(T::CrossEntropyLoss, "speaker");
    accumulated.g.Node(accumulated.g.loader).parameters["grad_accum_steps"] = "4";
    Says("and gradient accumulation", accumulated.g, {Error("Loss", kAloneWords)});
    MatchingPairs softmax = beside(T::CrossEntropyLoss, "speaker");
    InsertAfter(softmax.g, NodeNamed(softmax.g, "Head"), softmax.g.Add(T::Softmax, "Shares"));
    Says("and a Softmax the second loss applies itself", softmax.g, {Error("Loss", kAloneWords)});
    Install(kRows);
    // Two of them on one prediction: the first says it, once.
    MatchingPairs twice = MatchingPairsGraph();
    const int second = twice.g.Add(T::MatchingPairsLoss, "Second");
    twice.g.Link(twice.pairs, second, 0, 0);
    twice.g.Field("text", second, 1);
    twice.g.Link(second, twice.adam);
    Says("two Matching Pairs Losses", twice.g, {Error("Loss", kAloneWords)});
}

void CheckBatches() {
    std::cout << "the rows of a batch\n";
    Says("batches of one row", MatchingPairsGraph({}, {{"batch_size", "1"}}).g,
         {Error("Loss", "'Loss' compares each row with the other rows of its batch, and the batch size is 1: there is "
                        "nothing to compare with. Set the Data Loader's batch size to 2 or more; larger is better")});
    Says("one Train row", MatchingPairsGraph({}, {}, {{"train_ratio", "0.02"}, {"val_ratio", "0.49"}, {"test_ratio", "0.49"}}).g,
         {Error("Loss", "'Loss' compares each row with the other rows of its batch, and Train has 1 row: there is nothing to "
                        "compare with. Give Train more rows")});
    const Said last = Warning("Loader", "The last Train batch has one row, which has no wrong answer to learn from: turn on "
                                        "Drop last on the Data Loader");
    Says("a last batch of one row", MatchingPairsGraph({}, {{"batch_size", "23"}}).g, {last});
    Says("left out by Drop last", MatchingPairsGraph({}, {{"batch_size", "23"}, {"drop_last", "true"}}).g, {});
    Says("a last batch of two rows", MatchingPairsGraph({}, {{"batch_size", "11"}}).g, {});
    Says("one batch of every row", MatchingPairsGraph({}, {{"batch_size", "64"}}).g, {});
    Says("no full batch, with Drop last", MatchingPairsGraph({}, {{"batch_size", "64"}, {"drop_last", "true"}}).g,
         {Error("Loader", "Train has 24 rows and the batch size is 64: with Drop last on, no batch is full and nothing is "
                          "trained. Set the batch size to 24 or less, or turn off Drop last")});

    // A saved model that is opened trains no batch: its rows and batch size stop nothing.
    for (const Params& loader : {Params{{"batch_size", "64"}, {"drop_last", "true"}}, Params{{"batch_size", "1"}}}) {
        const Graph g = MatchingPairsGraph({}, loader).g;
        const auto opened =
            cyxwiz::GraphCompiler{}.Compile(g.nodes, g.links, true, cyxwiz::GraphCompiler::Purpose::ModelImport);
        Check(!opened.HasErrors(), "a saved model with batches of " + loader.at("batch_size") + " opens" + IssuesOf(opened));
    }

    Says("gradient accumulation", MatchingPairsGraph({}, {{"batch_size", "8"}, {"grad_accum_steps", "4"}}).g,
         {Warning("Loader", "Gradient accumulation adds up the batches' gradients, and each row is still compared with its "
                            "own batch of 8 only: it does not make the task of a batch of 32. For that, raise the batch "
                            "size")});

    std::cout << "the rows a search looks through\n";
    const auto few = [](const std::string& part, const std::string& rows) {
        return Warning("Split", part + " has " + rows + ": recall@10 of " + rows + " is always 100 %. Give " + part +
                                    " more rows");
    };
    Install(16);
    Says("4 rows in each", MatchingPairsGraph().g, {few("Validation", "4 rows"), few("Test", "4 rows")});
    Says("one Validation row, no Test", MatchingPairsGraph({}, {}, {{"train_ratio", "0.9375"}, {"val_ratio", "0.0625"}, {"test_ratio", "0"}}).g,
         {few("Validation", "1 row")});
    Install(40);
    Says("10 rows in each", MatchingPairsGraph().g, {few("Validation", "10 rows"), few("Test", "10 rows")});
    Install(44);
    Says("11 rows in each", MatchingPairsGraph().g, {});
    Install(kRows);
}

// A set whose rows are one thing: nothing to match.
void CheckOnePartARow() {
    std::cout << "data with one part a row\n";
    for (const char* category : {"audio", "tabular"}) {
        Graph g;
        const int data = g.Add(T::DataInput, "Rows", {{"file_category", category}, {"dataset_name", "rows"},
                                                      {"data_loaded", "true"}, {"configured", "true"}});
        const int split = g.Add(T::DataSplit, "Split");
        const int loader = g.Add(T::DataLoader, "Loader", {{"batch_size", "4"}});
        g.Link(data, split);
        g.Link(split, loader);
        const int a = g.Add(T::Dense, "First", {{"units", "6"}}), b = g.Add(T::Dense, "Second", {{"units", "6"}});
        const int pairs = g.Add(T::PairedEmbeddings, "Pairs"), loss = g.Add(T::MatchingPairsLoss, "Loss");
        const int adam = g.Add(T::Adam, "Adam");
        g.Link(loader, a, 0, 0);
        g.Link(loader, b, 0, 0);
        g.Link(a, pairs, 0, 0);
        g.Link(b, pairs, 0, 1);
        g.Link(pairs, loss, 0, 0);
        g.Link(loader, loss, 1, 1);
        g.Link(loss, adam);
        const auto config = Compile(g);
        size_t errors = 0;
        for (const auto& issue : config.issues) errors += issue.level == IssueLevel::Error;
        const std::string words =
            "[Loss] 'Loss' learns which two parts of a row belong together, such as a recording and its text, and 'Rows' "
            "gives one part a row: open a table with both, or recordings with their texts as Paired speech, and give each "
            "part its own pin on the Data Loader";
        Check(errors == 1 && ErrorsOf(config).find(words) != std::string::npos,
              std::string(category) + " rows are refused, once" + IssuesOf(config));
    }
}

void CheckContract() {
    std::cout << "the cut contract\n";
    for (const bool sigmoid : {false, true}) {
        const MatchingPairs m = MatchingPairsGraph({{"form", sigmoid ? "sigmoid" : "softmax"}});
        const auto config = Compile(m.g);
        cyxwiz::ModelCutContract contract;
        std::string error;
        Check(cyxwiz::DescribeModelCuts(config, contract, error), "the graph has a contract: " + error);
        if (!error.empty()) return;
        const auto unit = std::find_if(contract.units.begin(), contract.units.end(),
                                       [](const cyxwiz::CutUnit& u) { return u.type == T::PairedEmbeddings; });
        Check(unit != contract.units.end() && unit->state_known && unit->state.size() == (sigmoid ? 2u : 1u) &&
                  std::all_of(unit->state.begin(), unit->state.end(),
                              [](const cyxwiz::CutState& s) { return s.shape == std::vector<size_t>{1}; }),
              "the scale, and the bias with it, a number each");
        Check(contract.losses.size() == 1 && contract.losses[0].type == "MatchingPairs" &&
                  contract.losses[0].needs_whole_batch == true && contract.losses[0].reads_target_lengths &&
                  contract.losses[0].target_part == "text",
              "the loss needs the whole batch, and each text's length");
    }
}

void CheckMemory() {
    std::cout << "the memory estimate\n";
    for (const bool sigmoid : {false, true}) {
        const std::string name = sigmoid ? "sigmoid" : "softmax";
        const auto estimate = [&](size_t batch) {
            const auto config =
                Compile(MatchingPairsGraph({{"form", name}}, {{"batch_size", std::to_string(batch)}}).g);
            const auto made = cyxwiz::EstimateTrainingMemory(config);
            Check(made.available, name + ": an estimate is made: " + made.unavailable_reason);
            return made;
        };
        // From a batch at which its tables outgrow the layers' own backward pass
        // they grow by four when the batch doubles.
        const auto large = estimate(4096), larger = estimate(8192);
        Check(larger.backward_bytes == 4 * large.backward_bytes,
              name + ": the tables of the batch's rows with each other grow by its square (" +
                  std::to_string(large.backward_bytes) + " to " + std::to_string(larger.backward_bytes) + " bytes)");
    }
}

// The node with another type and its settings, as if the user had put that one there.
void Become(Graph& g, int id, T type, const Params& parameters) {
    g.Node(id).type = type;
    g.Node(id).parameters = parameters;
}

// What the PyTorch script holds, and what it says instead for the other
// frameworks. Its numbers are proven beside the Engine's in test_oracle_train.
void CheckExport() {
    std::cout << "code export\n";
    cyxwiz::CodeExportOptions options;
    options.timestamp = false;
    const auto written = [&](const Graph& g, cyxwiz::CodeFramework framework = cyxwiz::CodeFramework::PyTorch) {
        return cyxwiz::ExportGraphCode(g.nodes, g.links, framework, options).code;
    };
    const auto holds = [](const std::string& code, const std::string& line, bool wanted = true) {
        Check((code.find(line) != std::string::npos) == wanted,
              "the script " + std::string(wanted ? "has: " : "does not have: ") + line);
    };
    const auto with_optimizer = [](T type, const Params& parameters, const Params& settings = {}) {
        MatchingPairs m = MatchingPairsGraph(settings);
        Become(m.g, m.adam, type, parameters);
        return m;
    };
    const std::string own_group = "    no_decay = [*model.layer5.parameters()]\n";
    for (const bool sigmoid : {false, true}) {
        const std::string form = sigmoid ? "sigmoid" : "softmax";
        const std::string code =
            written(MatchingPairsGraph({{"form", form}, {"start_scale", "10"}, {"start_bias", "-8.5"}}).g);
        holds(code, "class PairedEmbeddings(nn.Module):");
        holds(code, "class MatchingPairsLoss(nn.Module):");
        holds(code, std::string("self.layer5 = PairedEmbeddings(start_scale=10") + (sigmoid ? ", start_bias=-8.5)" : ")"));
        holds(code, "    criterion = MatchingPairsLoss(form='" + form + "')\n");
        // The text is the encoder's and the loss's: unpacked once.
        holds(code, "for batch_idx, (text, audio, audio_lengths) in enumerate(train_loader):");
        holds(code, "loss = criterion(output, text)\n");
        holds(code, "    #         optimizer.step()\n    #         with torch.no_grad():\n"
                    "    #             model.layer5.log_scale.clamp_(max=math.log(100))");
        // Adam has no weight decay, so nothing to keep out of it.
        holds(code, "optim.Adam(model.parameters()");
        holds(code, "no_decay", false);
    }

    // Weight decay and a Regularization node leave the scale and the bias
    // alone, whatever the optimizer excludes itself.
    for (const auto& [type, name] : {std::pair{T::AdamW, "AdamW"}, std::pair{T::SGD, "SGD"}}) {
        const std::string code = written(with_optimizer(type, {{"weight_decay", "0.05"}}).g);
        holds(code, own_group);
        holds(code, "optim." + std::string(name) +
                        "([{'params': decay, 'weight_decay': 0.05}, {'params': no_decay, 'weight_decay': 0.0}]");
    }
    // An optimizer whose settings the compile resolves writes its groups too.
    const std::string adamax = written(with_optimizer(T::Adamax, {{"weight_decay", "0.0625"}}).g);
    holds(adamax, own_group);
    holds(adamax, "optim.Adamax([{'params': decay, 'weight_decay': 0.0625}, {'params': no_decay, 'weight_decay': 0.0}]");
    holds(written(with_optimizer(T::Adamax, {{"weight_decay", "0"}}).g), "optim.Adamax(model.parameters()");
    holds(written(with_optimizer(T::Rprop, {}).g), "optim.Rprop(model.parameters()");
    holds(written(with_optimizer(T::SGD, {{"weight_decay", "0"}}).g), "optim.SGD(model.parameters()");
    const std::string excluded =
        written(with_optimizer(T::AdamW, {{"weight_decay", "0.05"}, {"weight_decay_exclude", "norms_and_biases"}}).g);
    holds(excluded, "    no_decay = [p for p in model.parameters() if p.ndim < 2]\n");  // the two are 1-D
    holds(excluded, own_group, false);
    MatchingPairs penalised = MatchingPairsGraph();
    const int penalty = penalised.g.Add(T::L2Regularization, "Penalty", {{"lambda", "0.02"}});
    Rewire(penalised.g, penalty, penalised.adam, 0);
    penalised.g.Link(penalised.g.loss, penalty);
    holds(written(penalised.g),
          "loss = loss + 0.02 * sum(p.pow(2).sum() for name, p in model.named_parameters() if not "
          "name.startswith('layer5.'))");

    // A script that only raises the reason.
    const auto refuses = [&](const Graph& g, cyxwiz::CodeFramework framework, const std::string& reason) {
        const std::string code = written(g, framework);
        Check(code.find("raise ValueError('") != std::string::npos && code.find(reason) != std::string::npos &&
                  code.find("class ") == std::string::npos,
              "refused: " + reason + "\n" + code.substr(0, 600));
    };
    MatchingPairs wrong = MatchingPairsGraph({{"start_scale", "200"}});
    refuses(wrong.g, cyxwiz::CodeFramework::PyTorch, "Pairs: ");
    // The loss without the layer that gives it its form.
    MatchingPairs alone = MatchingPairsGraph();
    Rewire(alone.g, alone.text_row, alone.g.loss, 0);
    Remove(alone.g, {alone.pairs});
    Remove(alone.g, AudioSide(alone));
    refuses(alone.g, cyxwiz::CodeFramework::PyTorch,
            "Loss: it reads both encoders and the form of a Paired Embeddings, and code export finds none on its "
            "Predictions; compile the graph to see why");
    for (const auto& [framework, name] :
         {std::pair{cyxwiz::CodeFramework::TensorFlow, "TensorFlow"}, std::pair{cyxwiz::CodeFramework::Keras, "Keras"},
          std::pair{cyxwiz::CodeFramework::PyCyxWiz, "PyCyxWiz"}}) {
        refuses(MatchingPairsGraph().g, framework,
                "Pairs: " + std::string(name) +
                    " export does not support the Paired Embeddings; export to PyTorch, or train it in Studio");
        refuses(alone.g, framework,
                "Loss: " + std::string(name) +
                    " export does not support the Matching Pairs Loss; export to PyTorch, or train it in Studio");
    }
}

}  // namespace

int main() {
    std::cout << "test_graph_compiler_matching_pairs\n";
    Install(kRows);
    const auto run = [](void (*test)()) {
        try {
            test();
        } catch (const std::exception& e) {
            Check(false, std::string("threw: ") + e.what());
        }
    };
    for (void (*test)() : {CheckAccepted, CheckPredictions, CheckSides, CheckSameItem, CheckOtherLosses, CheckSeveralLosses,
                           CheckBatches, CheckOnePartARow, CheckContract, CheckMemory, CheckExport})
        run(test);
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " (" << failures << " failures)\n";
    return failures == 0 ? 0 : 1;
}
