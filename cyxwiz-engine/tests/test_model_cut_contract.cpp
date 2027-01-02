// The model cut contract (model_cut_contract.h): what it says about every
// committed example and about hand-checked graphs of the families that differ
// (a stack, a residual block, padded sequences, statistics, random layers, a
// tied table, several losses, whole-batch losses, several inputs, frozen
// layers, preference training); that its state tables are the built model's;
// its two questions; how many pieces a batch may be cut into, and every reason
// for one; and its JSON, fingerprint and version rules.
#include "cross_attention_graph_test_util.h"
#include "example_graph_test_util.h"
#include "layer_family_graph_test_util.h"
#include "noise_removal_graph_test_util.h"
#include "paired_speech_graph_test_util.h"
#include "preference_model_test_util.h"

#include "../src/core/model_builder.h"
#include "../src/core/model_cut_contract.h"
#include "../src/core/rl_graph_compile.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <filesystem>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace fs = std::filesystem;
using namespace cyxwiz;
using Json = nlohmann::json;
using namespace test::layer_families;

namespace {

int failures = 0;
int checks = 0;

void Check(bool condition, const std::string& message) {
    ++checks;
    if (condition) return;
    ++failures;
    std::cout << "FAIL: " << message << "\n";
}

std::string ShapeText(const std::optional<std::vector<size_t>>& shape) {
    if (!shape) return "[?]";
    std::string text = "[";
    for (size_t i = 0; i < shape->size(); ++i) text += (i ? "," : "") + std::to_string((*shape)[i]);
    return text + "]";
}

const char* RoleText(ModelStateRole role) {
    return role == ModelStateRole::Trainable ? "trainable" : role == ModelStateRole::Statistic ? "statistic" : "frozen";
}

std::string Joined(const std::vector<std::string>& lines) {
    std::string text;
    for (const auto& line : lines) text += (text.empty() ? "" : " | ") + line;
    return text;
}

bool Says(const CutAnswer& answer, CutVerdict verdict, const std::string& words) {
    return answer.verdict == verdict && Joined(answer.reasons).find(words) != std::string::npos;
}

// "activation 'Trunk' [8] gradient -> 'Head A', 'Head B'"
std::string ValueText(const ModelCutContract& contract, const CutValue& value) {
    static const char* const kinds[] = {"input", "activation", "mask", "target", "lengths"};
    std::string text = kinds[static_cast<int>(value.kind)];
    if (value.from_unit) text += " '" + contract.units[*value.from_unit].name + "'";
    if (value.output > 0) text += "#" + std::to_string(value.output);
    if (!value.part.empty()) text += " " + value.part;
    text += " " + ShapeText(value.sample_shape);
    if (value.gradient_returns) text += " gradient";
    text += " ->";
    for (size_t i = 0; i < value.read_by.size(); ++i)
        text += std::string(i ? ", '" : " '") + contract.units[value.read_by[i]].name + "'";
    return text;
}

size_t UnitNamed(const ModelCutContract& contract, const std::string& name) {
    for (size_t u = 0; u < contract.units.size(); ++u)
        if (contract.units[u].name == name) return u;
    throw std::runtime_error("the contract has no unit '" + name + "'");
}

struct Tally {
    std::set<T> types;  // of the units whose tensors were compared
    size_t tensors = 0;
    size_t unknown_shapes = 0;
};

// The contract's tensors, in unit order, against the model the builder makes:
// one list, name by name. What differs, empty when nothing does; no value when
// the builder makes no model, with its reason in `not_built`.
std::optional<std::string> Differences(const TrainingConfiguration& config, const ModelCutContract& contract, Tally& tally,
                                       std::string& not_built) {
    const BuiltExecutableModel built = BuildExecutableFromConfig(config);
    if (!built.ok()) {
        not_built = built.error_message;
        return std::nullopt;
    }
    std::vector<CutState> expected;
    bool all_known = true;
    for (const auto& unit : contract.units) {
        all_known = all_known && unit.state_known;
        expected.insert(expected.end(), unit.state.begin(), unit.state.end());
    }
    for (const auto& unit : contract.units)
        if (unit.state_known && !unit.state.empty()) tally.types.insert(unit.type);
    const std::vector<ModelStateEntry> state = built.model->GetState();
    std::map<std::string, const ModelStateEntry*> by_name;
    std::vector<std::string> wrong;
    for (const auto& entry : state) by_name[entry.name] = &entry;
    if (all_known && expected.size() != state.size())
        wrong.push_back(std::to_string(expected.size()) + " tensors, the model has " + std::to_string(state.size()));
    for (size_t i = 0; i < expected.size(); ++i) {
        const CutState& e = expected[i];
        const auto found = by_name.find(e.name);
        if (found == by_name.end()) {
            wrong.push_back(e.name + " is not in the model");
            continue;
        }
        const ModelStateEntry& entry = *found->second;
        if (all_known && state[i].name != e.name) wrong.push_back(e.name + " where the model has " + state[i].name);
        if (entry.role != e.role) wrong.push_back(e.name + " is " + RoleText(entry.role) + ", not " + RoleText(e.role));
        if (entry.value.GetDataType() != e.dtype) wrong.push_back(e.name + " has another type");
        ++tally.tensors;
        if (!e.shape) {
            ++tally.unknown_shapes;
        } else if (entry.value.Shape() != *e.shape) {
            wrong.push_back(e.name + " is " + ShapeText(entry.value.Shape()) + ", not " + ShapeText(e.shape));
        }
    }
    return Joined(wrong);
}

void CheckAgrees(const std::string& name, const TrainingConfiguration& config, const ModelCutContract& contract,
                 Tally& tally) {
    std::string not_built;
    const auto differences = Differences(config, contract, tally, not_built);
    Check(differences.has_value(), name + ": the model was not built: " + not_built);
    Check(!differences || differences->empty(), name + ": the built model differs: " + differences.value_or(""));
}

// What must hold of every contract, whatever the graph.
void CheckSound(const std::string& name, const ModelCutContract& contract) {
    Check(contract.cuts.size() + 1 == contract.units.size(), name + ": one cut between two units");
    Check(contract.model_fingerprint.size() == 64, name + ": a SHA-256 fingerprint");
    for (const auto& cut : contract.cuts) {
        // A later unit reads something made before it, or the parts are two models.
        Check(!cut.crossing.empty(), name + ": nothing crosses before unit " + std::to_string(cut.before_unit));
        for (const auto& value : cut.crossing) {
            Check(!value.from_unit || *value.from_unit < cut.before_unit, name + ": a crossing value is made before the cut");
            Check(!value.read_by.empty() && value.read_by.front() >= cut.before_unit,
                  name + ": a crossing value is read after the cut");
        }
    }
    for (size_t u = 0; u < contract.units.size(); ++u) {
        const CutAnswer recompute = MayRecomputeUnit(contract, u);
        Check((recompute.verdict == CutVerdict::Yes) == recompute.reasons.empty(), name + ": a reason with every answer but yes");
        if (u == 0) continue;
        const CutAnswer cut = MayCutBetweenMachines(contract, u);
        Check((cut.verdict == CutVerdict::Yes) == cut.reasons.empty(), name + ": a reason with every answer but yes");
    }
    ModelCutContract read;
    std::string error;
    Check(ModelCutContractFromJson(ModelCutContractToJson(contract), read, error) && read == contract,
          name + ": the JSON gives the same contract back: " + error);
}

ModelCutContract Describe(const std::string& name, const TrainingConfiguration& config) {
    ModelCutContract contract;
    std::string error;
    Check(DescribeModelCuts(config, contract, error), name + ": " + error);
    if (!error.empty()) throw std::runtime_error(name + " has no contract: " + error);
    CheckSound(name, contract);
    Tally tally;
    CheckAgrees(name, config, contract, tally);
    return contract;
}

void CheckCrossing(const std::string& name, const ModelCutContract& contract, const std::string& before,
                   const std::vector<std::string>& expected) {
    std::vector<std::string> actual;
    for (const auto& value : contract.cuts[UnitNamed(contract, before) - 1].crossing) actual.push_back(ValueText(contract, value));
    Check(actual == expected, name + ", before '" + before + "': " + Joined(actual) + " -- expected " + Joined(expected));
}

void CheckExamples() {
    std::map<std::string, std::vector<std::string>> outcome;
    Tally tally;
    std::vector<fs::path> files;
    for (const auto& entry : fs::recursive_directory_iterator(test::FindRepoRoot() / "examples"))
        if (entry.is_regular_file() && entry.path().extension() == ".cyxgraph") files.push_back(entry.path());
    std::sort(files.begin(), files.end());
    for (const auto& path : files) {
        const std::string name = fs::relative(path, test::FindRepoRoot() / "examples").generic_string();
        try {
            Example example;
            std::string error;
            if (!test::LoadExampleGraph(path, example.nodes, example.links, error)) {
                outcome["not loaded"].push_back(name + ": " + error);
                continue;
            }
            const auto config = Compile(example.nodes, example.links);
            ModelCutContract contract;
            if (!DescribeModelCuts(config, contract, error)) {
                // The named SQL join and standalone Cox fits are pipeline
                // examples. Only their expected lack of a neural loss is OK.
                if (name == "cyxgraph/sql_inputs/sql_inputs.cyxgraph" && config.HasErrors() &&
                    error.find("Graph must have a loss function") != std::string::npos &&
                    std::any_of(example.nodes.begin(), example.nodes.end(), [](const auto& node) {
                        return node.type == T::SQLQuery;
                    })) {
                    outcome["SQL pipeline"].push_back(name);
                    continue;
                }
                if (config.HasErrors() && error.find("Graph must have a loss function") != std::string::npos &&
                    std::any_of(example.nodes.begin(), example.nodes.end(), [](const auto& node) {
                        return node.type == T::CoxModel;
                    })) {
                    outcome["Cox pipeline"].push_back(name);
                    continue;
                }
                outcome[config.rl ? "reinforcement learning" : config.HasErrors() ? "does not compile" : "refused"]
                    .push_back(name + ": " + error);
                continue;
            }
            CheckSound(name, contract);
            std::string not_built;
            const auto differences = Differences(config, contract, tally, not_built);
            if (!differences) {
                // The same example may also be installed inside a local project.
                // Check the actual missing asset, so duplicate copies do not
                // change coverage or hide an unrelated construction failure.
                if (path.filename() == "sentiment_analysis_lstm_word_vectors.cyxgraph" &&
                    not_built.find("could not open embedding weights file") != std::string::npos &&
                    not_built.find("sentiment_word_vectors.vec") != std::string::npos) {
                    outcome["missing word vectors"].push_back(name);
                    continue;
                }
                Check(name.starts_with("cyxgraph/audio/") &&
                          not_built.find("input rows' length is not known yet") != std::string::npos,
                      name + ": unexpected construction failure: " + not_built);
                outcome["not built"].push_back(name + ": " + not_built);
                continue;
            }
            Check(differences->empty(), name + ": the built model differs: " + *differences);
            outcome["compared"].push_back(name);
        } catch (const std::exception& e) {
            outcome["threw"].push_back(name + ": " + e.what());
        }
    }
    for (const auto& [what, names] : outcome) {
        std::cout << names.size() << " " << what << "\n";
        if (what != "compared")
            for (const auto& name : names) std::cout << "    " << name << "\n";
    }
    // A new example may add to these; one that stops being covered fails.
    Check(outcome["compared"].size() >= 57, "57 examples or more are compared with their models");
    Check(outcome["reinforcement learning"].size() >= 9, "the 9 reinforcement learning examples are refused as such");
    Check(outcome["not loaded"].empty() && outcome["threw"].empty() && outcome["refused"].empty(),
          "every example loads, and one that compiles has a contract");
    // Three need the length of a loaded clip. Keep the other refusal
    // thresholds independent of new, deliberately non-neural examples.
    Check(outcome["not built"].size() <= 3, "at most 3 audio examples need the loaded clip length");
    Check(outcome["Cox pipeline"].size() == 3, "the three Cox pipeline examples have no neural loss");
    Check(outcome["SQL pipeline"].size() == 1, "the named SQL join has no neural loss");
    // Analyses without a loss, graphs that are wrong on purpose, an extension that is not installed,
    // four audio graphs whose clips are not loaded.
    Check(outcome["does not compile"].size() <= 16, "at most 16 examples do not compile without their data");
    std::cout << files.size() << " examples, " << tally.tensors << " tensors compared, " << tally.unknown_shapes
              << " of unknown shape\n";
}


ModelCutContract DescribeExample(const std::string& relative, const std::map<std::string, std::map<std::string, std::string>>& set = {}) {
    Example example = Load(relative);
    for (const auto& [node, parameters] : set)
        for (const auto& [key, value] : parameters) example.Node(node).parameters[key] = value;
    return Describe(relative, Compile(example.nodes, example.links));
}

const CutState& StateNamed(const ModelCutContract& contract, const std::string& unit, const std::string& ending) {
    for (const auto& state : contract.units[UnitNamed(contract, unit)].state)
        if (state.name.size() > ending.size() && state.name.compare(state.name.size() - ending.size(), ending.size(), ending) == 0)
            return state;
    throw std::runtime_error("'" + unit + "' has no " + ending);
}

void CheckConvShapesKnown(const std::string& name, const ModelCutContract& contract) {
    for (const auto& unit : contract.units)
        if (unit.type == T::Conv1D)
            for (const auto& state : unit.state)
                Check(state.shape.has_value(), name + ": the shape of " + state.name + " of '" + unit.name + "' is known");
}

// Every layer type with parameters, with the settings that change them, so
// that no table of the contract is only read.
void CheckEveryLayer() {
    Tally tally;
    for (const auto& [name, config] : LayerFamilies()) {
        ModelCutContract contract;
        std::string error;
        const bool described = DescribeModelCuts(config, contract, error);
        Check(described, name + ": " + error);
        if (!described) continue;
        CheckSound(name, contract);
        CheckAgrees(name, config, contract, tally);
        CheckConvShapesKnown(name, contract);
    }
    CheckConvShapesKnown("text CNN", DescribeExample("branching/text_cnn_word_order.cyxgraph"));
    const auto selected = Describe("last of three steps", Chain("[3, 5]", {
        {T::TensorIndexSelect, {{"dim", "0"}, {"indices", "2"}}},
        {T::Squeeze, {{"dim", "0"}}},
        {T::Dense, {{"units", "2"}}},
    }));
    Check(ShapeText(StateNamed(selected, selected.units.back().name, ".weight").shape) == "[2,5]",
          "the final projection reads five features from the selected step");
    // Two layers open on flat rows cut into steps: a reshaping module or two come first.
    auto rows = Chain("[16]", {{T::LSTM, {{"hidden_size", "5"}, {"return_sequences", "false"}}}, {T::Dense, {{"units", "2"}}}});
    rows.sequence_input_shape = {8, 2};
    const auto opened = Describe("an LSTM on rows of 8 steps", rows);
    Check(!opened.units[0].state.empty() && opened.units[0].state[0].name.rfind("layer2.", 0) == 0,
          "its tensors are named after the two modules before it");
    for (const T type : {T::Dense, T::PReLU, T::LSTM, T::GRU, T::RNN, T::TransformerEncoder, T::TransformerDecoder,
                         T::CyxTransformerDecoder, T::MultiHeadAttention, T::LinearAttention, T::PositionalEncoding,
                         T::BatchNorm, T::LayerNorm, T::GroupNorm, T::InstanceNorm, T::Conv1D, T::Conv2D,
                         T::DepthwiseConv2D, T::ConvTranspose2D, T::SqueezeExcitation, T::AttentivePool,
                         T::CosineDense})
        Check(tally.types.count(type) == 1, "no graph here compares layer type " + std::to_string(static_cast<int>(type)));
    std::cout << tally.tensors << " tensors compared, " << tally.unknown_shapes << " of unknown shape\n";
}

void CheckStack() {
    const auto c = DescribeExample("time_to_event/time_to_event.cyxgraph");
    Check(c.units.size() == 3 && c.units[0].id == "node4" && c.units[0].stable_id && c.units[2].name == "Log risk",
          "a stack: one unit a layer, by its node's id");
    Check(c.units[2].state.size() == 2 && c.units[2].state[0].name == "layer2.bias" &&
              c.units[2].state[1].name == "layer2.weight" && ShapeText(c.units[2].state[1].shape) == "[1,16]",
          "a Dense's bias and [out, in] weight");
    CheckCrossing("a stack", c, "ReLU", {"activation 'Dense 16' [16] gradient -> 'ReLU'", "target labels [2] -> 'Log risk'"});
    // Cox: the risk sets are the batch.
    Check(c.losses.size() == 1 && c.losses[0].type == "Cox" && c.losses[0].unit == 2 && c.losses[0].needs_whole_batch == true,
          "the Cox loss needs the whole batch, with the last unit");
    Check(Says(MayCutBetweenMachines(c, 1), CutVerdict::WithCare, "'Cox Loss' compares the batch's rows"),
          "a cut before a Cox loss: with care");
    Check(MayRecomputeUnit(c, 0).verdict == CutVerdict::Yes, "a Dense may be worked out again");
    Check(MayCutBetweenMachines(c, 0).verdict == CutVerdict::No && MayCutBetweenMachines(c, 3).verdict == CutVerdict::No &&
              MayRecomputeUnit(c, 3).verdict == CutVerdict::No,
          "a unit or a cut the model does not have is refused");

    const auto triplet = DescribeExample("metric_learning/triplet_embeddings.cyxgraph");
    Check(triplet.losses.at(0).type == "Triplet" && triplet.losses[0].needs_whole_batch == true,
          "the Triplet loss needs the whole batch");
    const auto plain = DescribeExample("mnist_mlp.cyxgraph");
    Check(plain.losses.at(0).needs_whole_batch == false && MayCutBetweenMachines(plain, 1).verdict == CutVerdict::Yes,
          "a Dense stack with Cross Entropy may be cut: " + Joined(MayCutBetweenMachines(plain, 1).reasons));
}

void CheckBranches() {
    const auto c = DescribeExample("branching/blobs_multibranch_classifier.cyxgraph");
    // A residual block: both its branches cross the cut before the Add.
    std::vector<std::string> to_add;
    for (const auto& value : c.cuts[UnitNamed(c, "Residual Add") - 1].crossing)
        if (std::count(value.read_by.begin(), value.read_by.end(), UnitNamed(c, "Residual Add")))
            to_add.push_back(ValueText(c, value));
    std::sort(to_add.begin(), to_add.end());
    Check(to_add == std::vector<std::string>{"activation 'Deep: Dense 2' [32] gradient -> 'Residual Add'",
                                             "activation 'Projection (skip)' [32] gradient -> 'Residual Add'"},
          "the residual Add reads two tensors: " + Joined(to_add));
    Check(c.units[UnitNamed(c, "Residual Add")].state.empty(), "a merge has no state");
    Check(Says(MayCutBetweenMachines(c, UnitNamed(c, "Residual Add")), CutVerdict::WithCare, "tensors cross here"),
          "a cut through a residual block: with care");
    Check(Says(MayRecomputeUnit(c, UnitNamed(c, "Dropout")), CutVerdict::WithCare, "draws random numbers"),
          "Dropout is worked out again with the same masks");

    const auto two = DescribeExample("branching/blobs_auxiliary_loss_classifier.cyxgraph");
    Check(two.losses.size() == 2, "two losses");
    for (const auto& loss : two.losses) Check(loss.unit == loss.prediction_unit, "a loss is where its prediction is");
    const size_t shared = UnitNamed(two, "Shared: ReLU");
    const auto& after = two.cuts[shared].crossing;
    Check(std::any_of(after.begin(), after.end(),
                      [&](const CutValue& v) { return v.from_unit == shared && v.read_by.size() == 2 && v.gradient_returns; }),
          "the shared layer's one output is read by both heads");
    bool apart = false;
    for (size_t u = 1; u < two.units.size(); ++u)
        apart = apart || Says(MayCutBetweenMachines(two, u), CutVerdict::WithCare, "both sides have a loss");
    Check(apart, "a cut between the two heads leaves a loss on both sides");
}

void CheckLengths() {
    const std::string lstm = "LSTM 32 (last)";
    const auto c = DescribeExample("text/test_03_sentiment_lstm_mini.cyxgraph");
    Check(c.units[UnitNamed(c, lstm)].reads_lengths, "an LSTM on a tokenizer's padded rows reads their lengths");
    const auto& crossing = c.cuts[UnitNamed(c, lstm) - 1].crossing;
    Check(std::any_of(crossing.begin(), crossing.end(),
                      [&](const CutValue& v) {
                          return v.kind == CutValueKind::Lengths && !v.from_unit && v.part == "input" &&
                                 v.dtype == DataType::Int32 && !v.gradient_returns;
                      }),
          "the lengths cross into it");
    Check(Says(MayCutBetweenMachines(c, UnitNamed(c, lstm)), CutVerdict::WithCare, "lengths are read after the cut") &&
              Says(MayRecomputeUnit(c, UnitNamed(c, lstm)), CutVerdict::WithCare, "reads each row's length"),
          "both answers name the lengths");
    const auto& later = c.cuts[UnitNamed(c, lstm)].crossing;
    Check(std::none_of(later.begin(), later.end(), [](const CutValue& v) { return v.kind == CutValueKind::Lengths; }),
          "nothing after it reads them");
}

void CheckFrozenAndStatistics() {
    const auto scratch = DescribeExample("cats_dogs_resnet_scratch.cyxgraph");
    const auto norm = std::find_if(scratch.units.begin(), scratch.units.end(), [](const CutUnit& u) { return u.type == T::BatchNorm; });
    Check(norm != scratch.units.end(), "the ResNet has a Batch Norm");
    if (norm == scratch.units.end()) return;
    size_t statistics = 0;
    for (const auto& state : norm->state) statistics += state.role == ModelStateRole::Statistic;
    Check(norm->state.size() == 4 && statistics == 2 && norm->updates_statistics == true,
          "a Batch Norm: two trained tensors, two statistics that move");
    Check(Says(MayRecomputeUnit(scratch, static_cast<size_t>(norm - scratch.units.begin())), CutVerdict::WithCare,
               "running statistics"),
          "a Batch Norm is worked out again without moving them");

    const auto fine = DescribeExample("cats_dogs_resnet18_finetune.cyxgraph");
    Check(StateNamed(fine, "conv1", ".weights").role == ModelStateRole::Frozen &&
              StateNamed(fine, "bn1", ".gamma").role == ModelStateRole::Frozen &&
              StateNamed(fine, "bn1", ".running_mean").role == ModelStateRole::Statistic,
          "a frozen layer's weights are frozen, a statistic stays one");
    Check(fine.units[UnitNamed(fine, "bn1")].updates_statistics == false, "a frozen Batch Norm keeps its statistics");
    Check(!fine.cuts[UnitNamed(fine, "bn1") - 1].crossing[0].gradient_returns, "no gradient goes back to frozen layers");
    const auto updating = DescribeExample("cats_dogs_resnet18_finetune.cyxgraph", {{"bn1", {{"frozen_statistics", "update"}}}});
    Check(updating.units[UnitNamed(updating, "bn1")].updates_statistics == true, "unless its setting says to update them");
}

void CheckLanguageModels() {
    const std::string model = "cyx_transformer_enwik8/plain_decoder_3.cyxgraph";
    const std::string head = "Character logits 256", embedding = "Character embedding 256x192";
    const auto plain = DescribeExample(model);
    const size_t block = UnitNamed(plain, "Block 2");
    CheckCrossing("a language model", plain, "Block 2",
                  {"activation 'Block 1' [128,192] gradient -> 'Block 2'", "target labels [?] -> '" + head + "'"});
    const CutAnswer cut = MayCutBetweenMachines(plain, block);
    for (const char* words : {"draws random numbers after the cut", "one norm over every part's gradients", "follows a schedule",
                              "skip weight decay ('norms_biases_embeddings')"})
        Check(Says(cut, CutVerdict::WithCare, words), std::string("a cut language model minds: ") + words);

    const auto tied = DescribeExample(model, {{head, {{"tie_embedding", "true"}}}});
    const CutUnit& projection = tied.units[UnitNamed(tied, head)];
    Check(projection.tied_to == UnitNamed(tied, embedding) && projection.state.empty(),
          "a tied output projection has no table of its own");
    Check(!plain.units[UnitNamed(plain, head)].tied_to && plain.units[UnitNamed(plain, head)].state.size() == 2,
          "an untied one has");
    Check(Says(MayCutBetweenMachines(tied, block), CutVerdict::No, "both must be in one part"),
          "no cut between a tied projection and its Embedding");

    const auto accumulated = DescribeExample(model, {{"Causal LM loader", {{"grad_accum_steps", "4"}}}});
    Check(accumulated.step.grad_accum_steps == 4 &&
              Says(MayCutBetweenMachines(accumulated, block), CutVerdict::WithCare, "gradients add up over 4 batches"),
          "gradient accumulation is in the step's facts");

    Example preference = Load(model);
    preference.Node("Next-character cross entropy").type = T::PreferencePairLoss;
    const auto dpo = Describe("a preference graph", Compile(preference.nodes, preference.links));
    Check(dpo.losses.at(0).needs_reference_model &&
              Says(MayCutBetweenMachines(dpo, block), CutVerdict::No, "a second, frozen model") &&
              Says(MayRecomputeUnit(dpo, block), CutVerdict::WithCare, "several forward passes"),
          "preference training: no split, and worked out again pass by pass");

    // No graph behind it: no stable ids, and the head's width is not said.
    const auto coded = Describe("a preference model made in code", test::PreferenceModelConfig());
    Check(!coded.units[0].stable_id && coded.units[1].id == "position1", "layers without a node have no stable id");
    Check(ShapeText(StateNamed(coded, "", ".weight").shape) == "[6,5]" && !coded.units[1].state[1].shape &&
              !coded.unknown.empty(),
          "a width the configuration does not give is left unknown and named");
}

void CheckCrossAttention() {
    const auto g = test::cross_attention_graph::CrossAttentionGraph({6, 8}, {2, 2}, 8, 2, 3, true);
    const auto c = Describe("cross attention", Compile(g.nodes, g.links));
    CheckCrossing("cross attention", c, "Split K / V",
                  {"activation 'Split'#1 [4,8] -> 'Split K / V'", "activation 'Split' [2,8] -> 'Cross Attention'",
                   "target labels [?] -> 'Head'"});
    CheckCrossing("cross attention", c, "Cross Attention",
                  {"activation 'Split K / V'#1 [2,8] -> 'Cross Attention'", "activation 'Split K / V' [2,8] -> 'Cross Attention'",
                   "activation 'Split' [2,8] -> 'Cross Attention'", "target labels [?] -> 'Head'"});

    auto features = test::cross_attention_graph::CrossAttentionGraph({2, 24}, {8, 8}, 8, 2, 3, true);
    for (auto& node : features.nodes)
        if (node.type == T::Split) node.parameters["dim"] = "2";
    auto padded = Compile(features.nodes, features.links);
    auto& plan = padded.graph_plan;
    padded.field_node_id = plan.field_node_id = plan.data_node_id;
    padded.fields = plan.field_pins = {{"memory", 111, FieldRole::Input, true, DataType::Float32, -1, {2, 24}}};
    const auto masked = Describe("padded cross attention", padded);
    const auto cross = UnitNamed(masked, "Cross Attention");
    const auto& crossing = masked.cuts.at(cross - 1).crossing;
    Check(masked.units[cross].reads_lengths &&
              std::count_if(crossing.begin(), crossing.end(), [cross](const CutValue& value) {
                  return value.kind == CutValueKind::Lengths && value.part == "memory" &&
                         value.read_by == std::vector<size_t>{cross};
              }) == 1, "a cut before Cross Attention sends its shared Key / Value lengths once");
}

void CheckSpeech() {
    using namespace test::paired_graph;
    InstallPairedSpeechSet("model cuts");
    const auto graph = SpeechFramesGraph();
    const auto config = test::paired_graph::Compile(graph.g);
    Check(!config.HasErrors(), "the speech graph compiles: " + ErrorsOf(config));
    const auto c = Describe("speech", config);
    const size_t regulator = UnitNamed(c, "Regulator");
    Check(c.units[regulator].reads_lengths && c.units[regulator].makes_lengths, "the regulator reads lengths and makes them");
    Check(c.losses.size() == 2 && c.losses[0].reads_target_lengths && c.losses[1].reads_target_lengths,
          "both losses read their targets' lengths");
    CheckCrossing("speech", c, "Regulator",
                  {"activation 'Text embedding' [11,8] gradient -> 'Regulator'", "input durations [?] -> 'Regulator'",
                   "activation 'Duration head' [11,1] -> 'Regulator'", "lengths text [] -> 'Regulator'",
                   "lengths audio [] -> 'Regulator', 'Frames head'", "target audio [?] -> 'Frames head'"});
    const auto aligner_config = test::paired_graph::Compile(AlignerGraph().g);
    Check(!aligner_config.HasErrors(), "the aligner graph compiles: " + ErrorsOf(aligner_config));
    const auto a = Describe("aligner", aligner_config);
    const size_t aligner = UnitNamed(a, "Aligner");
    const auto duration = std::find_if(a.losses.begin(), a.losses.end(), [&](const CutLoss& l) { return l.target_unit == aligner; });
    Check(duration != a.losses.end() && duration->target_part.empty() &&
              duration->unit == (std::max)(aligner, duration->prediction_unit),
          "a loss on made targets is where both its sides are");
    Check(Says(MayRecomputeUnit(a, aligner), CutVerdict::WithCare, "makes the targets of 'Duration loss"),
          "the made targets must be kept");

    // Pitch's two parts leave by its own pins, not the Data Loader's; no
    // gradient goes back through the average of them, so what reads it gets
    // values nothing is trained by.
    auto pitch_graph = AlignerGraph();
    AddPitch(pitch_graph.g, pitch_graph.decoder);
    const auto pitch_config = test::paired_graph::Compile(pitch_graph.g);
    Check(!pitch_config.HasErrors(), "the pitch graph compiles: " + ErrorsOf(pitch_config));
    const auto p = Describe("pitch", pitch_config);
    const size_t average = UnitNamed(p, "Pitch average");
    Check(p.units[average].reads_lengths, "the average reads the text's lengths");
    const auto crossing = [&](size_t unit, const std::string& mention) {
        std::vector<std::string> lines;
        for (const auto& value : p.cuts[unit - 1].crossing)
            if (const std::string text = ValueText(p, value); text.find(mention) != std::string::npos) lines.push_back(text);
        return Joined(lines);
    };
    const std::string into = crossing(average, "'Pitch average'");
    Check(into.find("input pitch ") != std::string::npos && into.find("input voiced ") != std::string::npos &&
              into.find("lengths text ") != std::string::npos && into.find("input audio ") == std::string::npos,
          "the average reads the pitch, the voiced frames and the text's lengths: " + into);
    const std::string out = crossing(UnitNamed(p, "Pitch conv"), " 'Pitch average' ");
    Check(!out.empty() && out.find("gradient") == std::string::npos, "nothing before the average is trained by it: " + out);
}

// Apply Mask reads the noisy sound itself, which no layer before it needs: a
// cut anywhere before it takes the sound along, and no gradient goes back to it.
void CheckNoiseRemoval() {
    using namespace test::noise_graph;
    InstallRecordings();
    const NoiseRemoval n = NoiseRemovalGraph();
    const auto config = test::noise_graph::Compile(n.g);
    Check(!config.HasErrors(), "the noise removal graph compiles: " + ErrorsOf(config));
    const auto c = Describe("noise removal", config);
    const auto crosses = [&](const std::string& before, const std::string& line) {
        std::vector<std::string> lines;
        for (const auto& value : c.cuts[UnitNamed(c, before) - 1].crossing) lines.push_back(ValueText(c, value));
        Check(std::find(lines.begin(), lines.end(), line) != lines.end(),
              "before '" + before + "' crosses " + line + ": " + Joined(lines));
    };
    crosses("Cleaned sound", "activation 'Sigmoid' [63,65] gradient -> 'Cleaned sound'");
    crosses("Cleaned sound", "lengths sound [] -> 'Cleaned sound'");
    for (const char* before : {"Bins", "Cleaned sound"}) {
        crosses(before, "input sound [2000,1] -> 'Cleaned sound'");
        crosses(before, "target clean [2000,1] -> 'Cleaned sound'");
    }
    Check(c.units[UnitNamed(c, "Cleaned sound")].reads_lengths && c.losses.size() == 2 && c.losses[0].reads_target_lengths &&
              c.losses[1].reads_target_lengths,
          "the mask and both losses read each clip's own samples");
}

void CheckFingerprint() {
    const std::string mlp = "mnist_mlp.cyxgraph";
    const std::string relu = DescribeExample(mlp).model_fingerprint;
    Check(relu == DescribeExample(mlp).model_fingerprint, "the same graph, the same fingerprint");
    Example gelu = Load(mlp);
    for (auto& node : gelu.nodes)
        if (node.type == T::ReLU) node.type = T::GELU;
    const auto other = Describe("GELU", Compile(gelu.nodes, gelu.links));
    Check(other.units[1].type == T::GELU && other.model_fingerprint != relu, "ReLU and GELU models differ");
    Example renamed = Load(mlp);
    renamed.Node("ReLU").name = "Another name";
    Check(Describe("renamed", Compile(renamed.nodes, renamed.links)).model_fingerprint == relu, "a node's name does not count");
    const std::string language = "cyx_transformer_enwik8/plain_decoder_3.cyxgraph";
    Check(DescribeExample(language).model_fingerprint !=
              DescribeExample(language, {{"Block 2", {{"dropout", "0.2"}}}}).model_fingerprint,
          "a setting that changes no shape counts");
}

void CheckPieces() {
    const auto stack = [](const std::vector<std::pair<T, std::map<std::string, std::string>>>& layers, int batch = 8) {
        auto config = Chain("[8]", layers);
        config.batch_size = batch;
        return config;
    };
    const std::pair<T, std::map<std::string, std::string>> dense{T::Dense, {{"units", "4"}}}, relu{T::ReLU, {}},
        dropout{T::Dropout, {{"rate", "0.5"}}}, norm{T::BatchNorm, {}};
    const auto pieces = [](const TrainingConfiguration& config, const std::vector<size_t>& cuts, size_t asked, size_t expected) {
        const BatchPieces answer = PiecesOfBatch(config, cuts, asked);
        Check(answer.pieces == expected && answer.one_piece_reason.empty(),
              std::to_string(asked) + " pieces asked for of " + std::to_string(config.batch_size) + " rows: " +
                  std::to_string(answer.pieces) + ", expected " + std::to_string(expected) + " " + answer.one_piece_reason);
    };
    const auto one = [](const TrainingConfiguration& config, const std::vector<size_t>& cuts, const std::string& words) {
        const BatchPieces answer = PiecesOfBatch(config, cuts, 4);
        Check(answer.pieces == 1 && answer.one_piece_reason.find(words) != std::string::npos,
              "one piece because '" + words + "' (got " + std::to_string(answer.pieces) + ": '" + answer.one_piece_reason + "')");
    };

    // Dense, ReLU, Dropout, Dense: the last part may draw, a part before it may not
    const auto plain = stack({dense, relu, dropout, dense});
    for (const size_t asked : {size_t{0}, size_t{1}}) pieces(plain, {2}, asked, 1);
    for (const size_t asked : {size_t{2}, size_t{3}, size_t{7}, size_t{8}, size_t{100}}) pieces(plain, {2}, asked, asked);
    Check(RowsPerPiece(8, 3) == 3 && RowsPerPiece(9, 4) == 3 && RowsPerPiece(8, 1) == 8 && RowsPerPiece(2, 5) == 1, "rows a piece");
    for (size_t batch = 2; batch < 40; ++batch)
        for (size_t asked = 2; asked < 45; ++asked) {
            const size_t rows = RowsPerPiece(batch, asked), made = (batch + rows - 1) / rows;
            if (rows == 0 || made < 2 || made > std::min(asked, batch))
                Check(false, std::to_string(batch) + " rows cut by " + std::to_string(asked) + " make " + std::to_string(made) + " pieces");
        }
    pieces(plain, {}, 4, 4);
    pieces(plain, {1, 2}, 4, 4);
    one(plain, {3}, "draws random numbers");
    one(plain, {1, 3}, "draws random numbers");
    one(stack({dense, relu, dense}, 1), {1}, "the batch has one row");

    // Running statistics, wherever they are
    for (const auto& cuts : std::vector<std::vector<size_t>>{{}, {1}, {3}}) one(stack({dense, norm, relu, dense}), cuts, "statistics from the whole batch");
    const auto frozen = stack({dense, {T::BatchNorm, {{"frozen", "true"}}}, relu, dense});
    pieces(frozen, {3}, 4, 4);

    // A loss that compares rows, and one that does not say
    const Example cox = Load("time_to_event/time_to_event.cyxgraph");
    one(Compile(cox.nodes, cox.links), {1}, "compares the batch's rows");
    auto custom = plain;
    custom.losses.at(0).type = T::PluginCustom;
    one(custom, {1}, "does not say whether it needs the whole batch");
    one(test::PreferenceModelConfig(), {}, "runs several forward passes a step");

    // A layer that does not say, in any part
    for (const size_t layer : {size_t{0}, size_t{3}}) {
        auto extension = plain;
        extension.layers[layer].type = T::PluginCustom;
        one(extension, {1}, "does not say whether it draws random numbers");
    }

    // Lengths, kept for the last part's own forward only
    const Example lstm = Load("text/test_03_sentiment_lstm_mini.cyxgraph");
    const auto text = Compile(lstm.nodes, lstm.links);
    size_t reader = 0;
    while (reader < text.layers.size() && text.layers[reader].type != T::LSTM) ++reader;
    Check(reader > 0 && reader + 1 < text.layers.size(), "the text graph has layers around its LSTM");
    one(text, {reader + 1}, "reads each row's length");

    for (const auto& cuts : std::vector<std::vector<size_t>>{{0}, {4}, {9}, {2, 2}, {3, 1}}) one(plain, cuts, "not places between the model's 4 layers");
    const Example rl = Load("rl/ppo_cartpole.cyxgraph");
    one(Compile(rl.nodes, rl.links), {}, "");
}

void CheckRefusals() {
    ModelCutContract contract;
    std::string error;
    const Example rl = Load("rl/ppo_cartpole.cyxgraph");
    Check(!DescribeModelCuts(Compile(rl.nodes, rl.links), contract, error) && contract == ModelCutContract{} &&
              error.find("reinforcement learning graph") != std::string::npos,
          "a reinforcement learning graph is refused by name: " + error);
    Check(!DescribeModelCuts(TrainingConfiguration{}, contract, error) && error == "the model has no layers", error);
    Example twin = Load("mnist_mlp.cyxgraph");
    auto config = Compile(twin.nodes, twin.links);
    config.layers[1].node_id = config.layers[0].node_id;
    Check(!DescribeModelCuts(config, contract, error) && error.find("cannot be told apart") != std::string::npos,
          "two layers of one node are refused");
}

void CheckVersions() {
    const std::string text = ModelCutContractToJson(DescribeExample("mnist_mlp.cyxgraph"));
    const auto reads = [&](const auto& change, const std::string& words) {
        Json document = Json::parse(text);
        change(document);
        ModelCutContract contract;
        std::string error;
        const bool read = ModelCutContractFromJson(document.dump(), contract, error);
        if (words.empty()) return read;
        const bool named = !read && contract == ModelCutContract{} && error.find(words) != std::string::npos;
        if (!named) std::cout << "  (" << error << ")\n";
        return named;
    };
    Check(reads([](Json& d) { d["contract_version"]["major"] = 2; }, "version 2.0"), "another major version is refused");
    Check(reads([](Json& d) { d["contract_version"]["minor"] = 7; }, ""), "a later minor version is read");
    Check(reads([](Json& d) { d["units"][0]["colour"] = "blue"; d["later"] = 1; }, ""), "an unknown optional field is ignored");
    Check(reads([](Json& d) { d["units"][0]["network"] = 1; d["required"].push_back("units.network"); }, "'units.network'"),
          "an unknown required field is refused by name");
    Check(reads([](Json& d) { d["units"][1].erase("draws_random"); }, "'units.draws_random' is missing"),
          "a missing required field is refused by name");
    Check(reads([](Json& d) { d["units"][1].erase("name"); d.erase("unknown"); }, ""), "a missing optional field is not");
    Check(reads([](Json& d) { d["cuts"][0]["crossing"][0]["kind"] = "smell"; }, "'smell'"), "an unknown kind is refused");
    Check(reads([](Json& d) { d["losses"][0]["unit"] = -1; }, "'losses.unit'"), "a negative index is refused");
    Check(reads([](Json& d) { d["losses"][0]["unit"] = 99; }, "names unit 99"), "an index past the end is refused");
    Check(reads([](Json& d) { d["cuts"].erase(0); }, "'cuts'"), "a missing cut is refused");
    ModelCutContract contract;
    std::string error;
    Check(!ModelCutContractFromJson("{", contract, error) && !ModelCutContractFromJson("[]", contract, error), "not a contract");
}

}  // namespace

int main() {
    spdlog::set_level(spdlog::level::err);
    test::InstallUnloadedDatasetHooks();
    // The environments the examples name, without the plugins that provide them.
    SetRLEnvironmentLookup([](const std::string& key, const std::map<std::string, std::string>&,
                              plugin::PluginEnvironmentInfo& info, std::string&) {
        info.id = info.name = key;
        info.observation = {{"State", 4}};
        info.max_episode_steps = 500;
        if (key.find("CartPole") != std::string::npos) info.actions = {{.choices = 2}};
        else info.actions = {{.low = -1.0f, .high = 1.0f}};
        return true;
    });
    const auto run = [](const char* what, void (*check)()) {
        std::cout << what << "\n";
        try {
            check();
        } catch (const std::exception& e) {
            Check(false, std::string(what) + ": " + e.what());
        }
    };
    run("examples", CheckExamples);
    run("every layer", CheckEveryLayer);
    run("stack", CheckStack);
    run("branches", CheckBranches);
    run("lengths", CheckLengths);
    run("frozen layers and statistics", CheckFrozenAndStatistics);
    run("language models", CheckLanguageModels);
    run("cross attention", CheckCrossAttention);
    run("fingerprint", CheckFingerprint);
    run("pieces", CheckPieces);
    run("refusals", CheckRefusals);
    run("versions", CheckVersions);
    // Last: they tell the compiler of a speech set, and of recordings, under every name.
    run("speech", CheckSpeech);
    run("noise removal", CheckNoiseRemoval);
    std::cout << checks << " checks, " << failures << " failed\n";
    return failures == 0 ? 0 : 1;
}
