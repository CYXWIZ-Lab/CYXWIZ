#include "compiled_node_presentation.h"
#include "frozen_layers.h"
#include "graph_topology_utils.h"
#include "input_as_answer.h"
#include "loss_node_types.h"
#include "model_parameter_count.h"
#include "noise_removal.h"
#include "paired_speech_text.h"
#include "rl_graph_compile.h"
#include "rl_graph_task.h"
#include "normalize_statistics.h"

#include "sequence_fusion_presentation.h"

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <limits>
#include <optional>
#include <stdexcept>

namespace cyxwiz {

namespace {

constexpr unsigned long long kBytesPerElement = 4;  // float32 activations and weights

std::string Param(const std::map<std::string, std::string>& params, const char* key) {
    const auto it = params.find(key);
    return it == params.end() ? std::string{} : it->second;
}

size_t ParseCount(const std::string& value) {
    size_t count = 0;
    const char* end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, count);
    return parsed.ec == std::errc{} && parsed.ptr == end ? count : 0;
}

std::optional<uint64_t> EmbeddingCount(size_t vocab, size_t dim) {
    if (!vocab || !dim) return std::nullopt;
    try {
        return CheckedParameterProduct(vocab, dim);
    } catch (const std::overflow_error&) {
        return std::nullopt;
    }
}

std::string OutputMemory(size_t batch, const std::vector<size_t>& shape, uint64_t bytes = kBytesPerElement) {
    if (shape.empty()) return "-";
    if (!batch || std::find(shape.begin(), shape.end(), 0) != shape.end()) return FormatCompiledBytes(0);
    try {
        bytes = CheckedParameterProduct(bytes, batch);
        for (size_t axis : shape) bytes = CheckedParameterProduct(bytes, axis);
    } catch (const std::overflow_error&) {
        return "out of range";
    }
    return FormatCompiledBytes(bytes);
}

std::vector<size_t> WithBatch(size_t batch, std::vector<size_t> shape) {
    shape.insert(shape.begin(), batch);
    return shape;
}

bool IsFusionLayer(const CompiledLayer& layer) {
    return layer.type == gui::NodeType::Concatenate &&
           Param(layer.parameters, "sequence_feature_fusion") == "true";
}

// Fill the shape and parameter rows of the card.
void SetShapes(CompiledNodeCard& card, size_t batch, const std::vector<size_t>& in,
               const std::vector<size_t>& out) {
    card.has_shapes = true;
    card.batch = batch;
    // No shape yet (recordings not loaded): "-", not "[]" and the bytes of one value.
    const auto shape = [](const std::vector<size_t>& sample, const std::vector<size_t>& shown) {
        return sample.empty() ? std::string("-") : FormatCompiledShape(shown);
    };
    card.input_sample = shape(in, in);
    card.output_sample = shape(out, out);
    card.input_batch = shape(in, WithBatch(batch, in));
    card.output_batch = shape(out, WithBatch(batch, out));
    card.output_memory = OutputMemory(batch, out);
}

void SetParameters(CompiledNodeCard& card, const CompiledNodeInputs& inputs, bool known, uint64_t count) {
    if (!known) {
        card.parameters = inputs.parameters_counting ? "counting..." : "not counted";
        card.parameter_memory = "-";
        return;
    }
    card.parameters = FormatParameterCount(count);
    card.parameter_memory = count > (std::numeric_limits<uint64_t>::max)() / kBytesPerElement
                                ? "out of range" : FormatCompiledBytes(count * kBytesPerElement);
}

std::string GroupThousands(std::string digits) {
    const size_t start = digits.front() == '-' ? 1 : 0;
    for (size_t end = digits.size(); end > start + 3; end -= 3) digits.insert(end - 3, 1, ',');
    return digits;
}

// The OpenCV step of node `node_id` with the picture steps it is one of: those of
// the run's images, or of a pin of pictures of the Data Loader.
struct CvStep {
    const CvImageStep* step = nullptr;
    const image::ImageAugmentation* changes = nullptr;
    const std::vector<CvImageStep>* steps = nullptr;
    image::ImageShape decoded;  // what enters the first of them
};
std::optional<CvStep> CvStepAt(const TrainingConfiguration& config, int node_id) {
    const auto among = [node_id](const image::ImageAugmentation& changes, const std::vector<CvImageStep>& steps,
                                 const image::ImageShape& decoded) -> std::optional<CvStep> {
        for (const CvImageStep& step : steps)
            if (step.node_id == node_id) return CvStep{&step, &changes, &steps, decoded};
        return std::nullopt;
    };
    if (auto found = among(config.image_augmentation, config.image_cv_steps, DecodedImageShape(config))) return found;
    for (const auto& [pin, pictures] : config.loader_pins.pictures)
        if (auto found = among(pictures.changes, pictures.cv_steps, DecodedImageShape(pictures.size))) return found;
    return std::nullopt;
}

}  // namespace

std::string FormatCompiledCount(long long value) { return GroupThousands(std::to_string(value)); }

std::string FormatParameterCount(uint64_t value) { return GroupThousands(std::to_string(value)); }

std::string FormatCompiledBytes(unsigned long long bytes) {
    char buffer[32];
    if (bytes < 1024ULL) {
        std::snprintf(buffer, sizeof(buffer), "%llu bytes", bytes);
    } else if (bytes < 1024ULL * 1024ULL) {
        std::snprintf(buffer, sizeof(buffer), "%.1f KB", static_cast<double>(bytes) / 1024.0);
    } else if (bytes < 1024ULL * 1024ULL * 1024ULL) {
        std::snprintf(buffer, sizeof(buffer), "%.2f MB", static_cast<double>(bytes) / (1024.0 * 1024.0));
    } else {
        std::snprintf(buffer, sizeof(buffer), "%.2f GB",
                      static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0));
    }
    return buffer;
}

std::string FormatCompiledShape(const std::vector<size_t>& shape) {
    std::string text = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i) text += ", ";
        text += std::to_string(shape[i]);
    }
    return text + "]";
}

std::map<size_t, long long> CountParametersPerLayer(
    const std::vector<std::pair<std::string, long long>>& named_counts,
    const std::map<size_t, size_t>& layer_of_module) {
    std::map<size_t, long long> per_layer;
    for (const auto& [name, count] : named_counts) {
        if (name.rfind("layer", 0) != 0) continue;
        // Normalization running statistics are saved with the weights but
        // not learned: PyTorch keeps them as buffers, not parameters.
        const std::string leaf = name.substr(name.rfind('.') + 1);
        if (leaf == "running_mean" || leaf == "running_var" || leaf == "num_batches_tracked") continue;
        size_t end = 5;
        while (end < name.size() && name[end] >= '0' && name[end] <= '9') ++end;
        if (end == 5) continue;
        const auto layer = layer_of_module.find(static_cast<size_t>(std::stoull(name.substr(5, end - 5))));
        if (layer == layer_of_module.end()) continue;
        auto& total = per_layer[layer->second];
        if (count < 0 || count > (std::numeric_limits<long long>::max)() - total)
            throw std::overflow_error("Invalid or overflowing parameter count for " + name);
        total += count;
    }
    return per_layer;
}

CompiledNodeCard BuildCompiledNodeCard(const std::vector<gui::MLNode>& nodes,
                                       const std::vector<gui::NodeLink>& links,
                                       int node_id,
                                       const CompiledNodeInputs& inputs) {
    CompiledNodeCard card;
    const gui::MLNode* node = NodeById(nodes, node_id);
    if (inputs.data_pipeline) {
        card.status = "Not compiled for training";
        card.kind = CompiledStatusKind::None;
        card.status_note = "Data Pipeline mode: the graph runs with Execute Pipeline or a Plot node; the training compile does not apply.";
        card.no_shapes_text = node ? "Shapes and parameters belong to training graphs." : "This node no longer exists.";
        return card;
    }
    switch (inputs.state) {
        case LiveCompileState::NotCompiled:
            card.status = "Not compiled yet";
            card.kind = CompiledStatusKind::None;
            card.status_note = "The graph compiles in the background after an edit.";
            break;
        case LiveCompileState::Compiling:
            card.status = "Compiling...";
            card.kind = CompiledStatusKind::Pending;
            card.status_note = "Showing the previous compile until this one finishes.";
            break;
        case LiveCompileState::Compiled:
            card.status = "Compiled";
            card.kind = CompiledStatusKind::Ok;
            break;
        case LiveCompileState::Failed:
            card.status = "Compile failed";
            card.kind = CompiledStatusKind::Failed;
            break;
    }
    const TrainingConfiguration* config = inputs.config;
    if (!node || !config) {
        if (!node) card.no_shapes_text = "This node no longer exists.";
        else card.no_shapes_text = "No compile yet: shapes and parameters appear once the graph compiles.";
        return card;
    }

    if (gui::IsLanguageTrainingNode(node->type)) {
        for (const auto& issue : config->issues)
            if (issue.node_id == node_id && issue.level != IssueLevel::Info)
                card.issues.push_back({issue.level == IssueLevel::Error, issue.message});
        card.role = "Language Training";
        card.no_shapes_text = "The decoder graph defines the model layers. Train checks the files before running.";
        return card;
    }

    // An RL graph (TOFIX195 S4.3): no data and no shapes until Train builds the networks
    if (std::any_of(nodes.begin(), nodes.end(), [](const gui::MLNode& n) { return IsRLGraphNode(n.type); })) {
        for (const auto& issue : config->issues)
            if (issue.node_id == node_id && issue.level != IssueLevel::Info)
                card.issues.push_back({issue.level == IssueLevel::Error, issue.message});
        if (!config->rl) {
            if (inputs.state == LiveCompileState::Compiled || inputs.state == LiveCompileState::Failed) {
                card.status = "Compile failed";
                card.kind = CompiledStatusKind::Failed;
                card.status_note = "The RL graph does not compile yet: the Compile popup lists what it needs.";
            }
            card.no_shapes_text = "Shapes appear once the RL graph compiles.";
            return card;
        }
        const auto& rl = *config->rl;
        const auto in_chain = [node_id](const std::vector<CompiledLayer>& layers) {
            for (size_t i = 0; i < layers.size(); ++i)
                if (layers[i].node_id == node_id) return static_cast<int>(i);
            return -1;
        };
        const int policy_index = in_chain(rl.policy_layers);
        const int value_index = in_chain(rl.value_layers);
        const int q_index = in_chain(rl.q_layers);
        const bool sac = rl.algorithm == RLAlgorithm::SAC;
        const bool td3 = rl.algorithm == RLAlgorithm::TD3;
        const bool dqn = rl.algorithm == RLAlgorithm::DQN;
        const bool twin_q = UsesTwinQ(rl.algorithm);
        const std::string learner = RLAlgorithmName(rl.algorithm);
        // "1 action mean", "6 action means"
        const auto counted = [](size_t count, const char* one, const char* many) {
            return std::to_string(count) + " " + (count == 1 ? one : many);
        };
        const std::string inputs_text = counted(rl.observation_size, "observation value", "observation values");
        if (node_id == rl.environment_node_id) {
            card.role = "The environment " + learner + " trains in: " + rl.environment.id + " x " +
                        std::to_string(rl.copies);
        } else if (node_id == rl.policy_head_node_id) {
            const size_t outputs = rl.policy_outputs;
            card.role = "Ends the policy network: " +
                        (rl.environment.OneChoice() ? counted(outputs, "logit", "logits")
                         : sac ? counted(outputs, "action mean and log standard deviation",
                                         "action means and log standard deviations") +
                                     ", tanh-squashed"
                         : td3 ? counted(outputs, "action", "actions") + ", deterministic through tanh"
                               : counted(outputs, "action mean", "action means"));
        } else if (node_id == rl.value_head_node_id) {
            card.role = "Ends the value network: 1 value";
        } else if (node_id == rl.q_head_node_id) {
            card.role = dqn ? "Ends the Q network: " + std::to_string(rl.policy_outputs) +
                                  " values, one per choice (its target copy built from it)"
                            : "Ends the Q network: 1 value of an action (twin networks and their targets built from it)";
        } else if (node_id == rl.learner_node_id) {
            card.role = sac   ? "Trains the policy and the twin Q networks from a replay buffer"
                        : td3 ? "Trains the deterministic policy and the twin Q networks from a replay buffer"
                        : dqn ? "Trains the Q network from a replay buffer; the policy picks the highest Q value"
                              : "Trains both networks";
        } else if (policy_index >= 0) {
            card.role = "Layer " + std::to_string(policy_index + 1) + " of " + std::to_string(rl.policy_layers.size()) +
                        " of the policy network";
        } else if (value_index >= 0) {
            card.role = "Layer " + std::to_string(value_index + 1) + " of " + std::to_string(rl.value_layers.size()) +
                        " of the value network";
        } else if (q_index >= 0) {
            card.role = "Layer " + std::to_string(q_index + 1) + " of " + std::to_string(rl.q_layers.size()) +
                        " of the Q network";
        } else if (gui::TaskNodeGroup(node->type) >= 0 && rl_graph::FeedsEnvironment(links, *node, rl.environment_node_id) &&
                   !RLTaskSetting(rl.environment_key).empty()) {
            card.role = "Part of the task of the environment " + learner + " trains in";
        } else {
            card.role = "Not part of the RL training";
        }
        card.status_note = "Compiled for " + learner + " on " + rl.environment.id + " x " + std::to_string(rl.copies) +
                           "; the networks are built when Train starts.";
        card.no_shapes_text =
            dqn ? "The Q network takes the " + inputs_text + " of a copy and gives " +
                      std::to_string(rl.policy_outputs) + " values, one per choice of action."
            : twin_q ? "The policy takes the " + inputs_text + " of a copy and gives " +
                      counted(rl.policy_outputs, "action", "actions") + "; each Q network takes them with the " +
                      counted(rl.policy_outputs, "action value", "action values") + " and gives 1 value."
                : "Each network takes the " + inputs_text + " of a copy; the policy gives " +
                      (rl.environment.OneChoice() ? counted(rl.policy_outputs, "logit", "logits")
                                                  : counted(rl.policy_outputs, "action mean", "action means")) +
                      ", the value network 1 value.";
        return card;
    }

    if (inputs.state == LiveCompileState::Compiled || inputs.state == LiveCompileState::Failed) {
        card.status_note = inputs.data_loaded
            ? "Compiled from the graph as it is now, with its data loaded."
            : "Data not loaded: shapes come from the saved data contract.";
        // Compile (F7) reports unloaded data as an error: the chip says it
        // too instead of a plain green "Compiled".
        if (inputs.state == LiveCompileState::Compiled && !inputs.data_loaded) {
            card.status = "Compiled, data not loaded";
            card.kind = CompiledStatusKind::Pending;
        }
    }

    size_t errors = 0;
    for (const auto& issue : config->issues) {
        if (issue.node_id != node_id || issue.level == IssueLevel::Info) continue;
        const bool error = issue.level == IssueLevel::Error;
        errors += error ? 1 : 0;
        card.issues.push_back({error, issue.message});
    }
    // A data-only graph (a data recipe: no model layers, loss or optimizer)
    // has nothing to train; the training compile rejecting it is not a fault.
    // One with a loss is a training graph that was refused before its layers were read.
    const bool no_model = config->layers.empty() && config->loss_node_id < 0 && config->optimizer_node_id < 0 &&
                          std::none_of(nodes.begin(), nodes.end(), [](const gui::MLNode& n) { return IsBuiltInLossNodeType(n.type); });
    if (!config->is_valid && no_model) {
        // Its training-graph complaints (an output nothing consumes, ...)
        // stay in the Compile popup; they are not faults of a data step.
        card.status = "No model to compile";
        card.kind = CompiledStatusKind::None;
        card.status_note = "This graph has no model layers, so there is nothing to train. Data steps run "
                           "with Run step; the Compile popup lists what a training graph would still need.";
        card.issues.clear();
        errors = 0;
    } else if (!config->is_valid) {
        // A failed compile keeps its status on every node; a node without its
        // own error still shows the shapes that compile gave it.
        card.status = "Compile failed";
        card.kind = CompiledStatusKind::Failed;
        card.status_note = errors > 0
            ? std::to_string(errors) + (errors == 1 ? " error" : " errors") +
                  " on this node. Shapes appear once the graph compiles."
            : "The graph has errors on other nodes; this node's shapes are from the same compile.";
    }

    const size_t batch = config->batch_size > 0 ? static_cast<size_t>(config->batch_size) : 1;
    const size_t layer_count = config->layers.size();
    const auto layer_it = std::find_if(config->layers.begin(), config->layers.end(),
                                       [&](const CompiledLayer& layer) { return layer.node_id == node_id; });

    // Word / POS Embedding folded into the fused layer.
    const CompiledLayer* fused = nullptr;
    size_t fused_index = 0;
    for (size_t i = 0; i < layer_count; ++i) {
        if (IsFusionLayer(config->layers[i])) {
            fused = &config->layers[i];
            fused_index = i;
        }
    }
    // Every loss of the graph has a loss card (TOFIX251 251.15).
    const std::vector<CompiledLoss> run_losses = RunLosses(*config);
    std::string fused_role;  // "word" / "POS" for an Embedding inside the fused layer
    if (fused && node->type == gui::NodeType::Embedding) {
        for (const auto& verdict : AnalyzeSequenceFusion(nodes, links, {}, true)) {
            if (verdict.concat_node_id != fused->node_id) continue;
            if (verdict.word_node_id == node_id) fused_role = "word";
            if (verdict.pos_node_id == node_id) fused_role = "POS";
        }
    }

    if (layer_it != config->layers.end()) {
        const size_t index = static_cast<size_t>(layer_it - config->layers.begin());
        const CompiledLayer& layer = *layer_it;
        const std::string position = "Layer " + std::to_string(index + 1) + " of " + std::to_string(layer_count);
        if (IsFusionLayer(layer)) {
            std::string parts;
            for (const auto& verdict : AnalyzeSequenceFusion(nodes, links, {}, true)) {
                if (verdict.concat_node_id != node_id) continue;
                const auto* word = NodeById(nodes, verdict.word_node_id);
                const auto* pos = NodeById(nodes, verdict.pos_node_id);
                if (word && pos) parts = " (with " + word->name + " and " + pos->name + ")";
            }
            card.role = position + ": word + POS fusion" + parts;
            std::vector<size_t> packed = layer.input_shape;
            packed.push_back(2);
            SetShapes(card, batch, packed, layer.output_shape);
            card.input_note = "Input: word and POS ids packed per token.";
            const auto embedding = [&](const char* vocab_key, const char* dim_key) {
                const size_t vocab = ParseCount(Param(layer.parameters, vocab_key));
                const size_t dim = ParseCount(Param(layer.parameters, dim_key));
                const auto count = EmbeddingCount(vocab, dim);
                if (!count) return std::string("not counted");
                return FormatParameterCount(vocab) + " x " + std::to_string(dim) + " (" + FormatParameterCount(*count) + ")";
            };
            card.parameter_note = "Word " + embedding("word_num_embeddings", "word_embedding_dim") +
                                  " + POS " + embedding("pos_num_embeddings", "pos_embedding_dim") +
                                  ". Sizes follow the data at launch.";
            card.details.emplace_back("Compiled layer", "SequenceFeatureFusion");
        } else {
            card.role = position + ": " + (inputs.type_label.empty() ? layer.name : inputs.type_label);
            SetShapes(card, batch, layer.input_shape, layer.output_shape);
            card.details.emplace_back("Compiled layer", inputs.type_label.empty() ? layer.name : inputs.type_label);
        }
        const auto counted = inputs.layer_parameters.find(index);
        const auto count = counted == inputs.layer_parameters.end() ? 0 : counted->second;
        SetParameters(card, inputs, count >= 0 && (counted != inputs.layer_parameters.end() || inputs.parameters_counted),
                      count < 0 ? 0 : static_cast<uint64_t>(count));
        // A frozen layer keeps its weights: they are counted, not learned.
        if (Param(layer.parameters, frozen::kFrozen) == "true" && counted != inputs.layer_parameters.end() &&
            counted->second > 0) {
            card.parameters_label = "Weights";
            card.parameters += " frozen";
            if (frozen::LayerNodeHasFrozenStatistics(layer.type)) {
                card.parameter_note = Param(layer.parameters, frozen::kStatistics) == frozen::kStatisticsUpdate
                    ? "Frozen: the weights stay as they are; the running statistics keep following the data."
                    : "Frozen: the weights and the running statistics stay as they are.";
            } else {
                card.parameter_note = "Frozen: these weights stay as they are while the rest trains.";
            }
        }
        card.details.emplace_back("Layer index", std::to_string(index));
        for (const auto& [key, value] : layer.parameters) {
            if (key == "sequence_feature_fusion" || value.empty()) continue;
            card.details.emplace_back(key, value);
        }
    } else if (!fused_role.empty()) {
        const auto* concat = NodeById(nodes, fused->node_id);
        const std::string prefix = fused_role == "word" ? "word_" : "pos_";
        card.role = "Part of layer " + std::to_string(fused_index + 1) +
                    " (word + POS fusion); the layer is built on " + (concat ? concat->name : "the Concatenate");
        card.select_node_id = fused->node_id;
        card.select_label = "Select " + (concat ? concat->name : std::string("the Concatenate"));
        const size_t vocab = ParseCount(Param(fused->parameters, (prefix + "num_embeddings").c_str()));
        const size_t dim = ParseCount(Param(fused->parameters, (prefix + "embedding_dim").c_str()));
        std::vector<size_t> out = fused->input_shape;
        out.push_back(dim);
        SetShapes(card, batch, fused->input_shape, out);
        card.input_note = fused_role == "word"
            ? "Input: word ids (Concatenate Input 1)."
            : "Input: POS ids (Concatenate Input 2).";
        const auto count = EmbeddingCount(vocab, dim);
        SetParameters(card, inputs, count.has_value(), count.value_or(0));
        if (count) card.parameter_note = "Vocabulary " + FormatParameterCount(vocab) + " x " + std::to_string(dim) +
                                         " (set from the data at launch).";
        card.details.emplace_back("Compiled into", "layer " + std::to_string(fused_index) + " SequenceFeatureFusion");
        card.details.emplace_back("Role", fused_role == "word" ? "word ids (Input 1)" : "POS ids (Input 2)");
    } else if (node_id == config->data_source_node_id) {
        card.role = "Data source for the model";
        if (!config->input_shape.empty()) {
            card.has_shapes = true;
            card.batch = batch;
            card.output_sample = FormatCompiledShape(config->input_shape);
            card.output_batch = FormatCompiledShape(WithBatch(batch, config->input_shape));
            card.output_memory = OutputMemory(batch, config->input_shape);
            card.input_sample = card.input_batch = "-";
            card.input_note = "Output: one model input per sample.";
            SetParameters(card, inputs, true, 0);
        }
    } else if (const auto loss = std::find_if(run_losses.begin(), run_losses.end(),
                                              [node_id](const CompiledLoss& l) { return l.node_id == node_id; });
               loss != run_losses.end()) {
        card.role = "Loss: " + (inputs.type_label.empty() ? node->name : inputs.type_label);
        // Its weight in the total (TOFIX251 251.15): with several losses, or
        // one at another weight than 1 (one loss at 1 shows the card as before).
        const bool several = run_losses.size() > 1;
        if (several || loss->weight != 1.0f) {
            char weight[32];
            std::snprintf(weight, sizeof(weight), "%g", static_cast<double>(loss->weight));
            card.details.emplace_back("Weight", std::string(weight) +
                                                    (several ? " (the total is each loss times its weight)"
                                                             : " (the run trains and reports weight x loss)"));
        }
        // A loss on a pin of the Data Loader (TOFIX251 251.14):
        // what it averages over, and what it compares with. Each loss of the
        // graph has its own card (251.15).
        if (config->HasFields() && loss->target_part == kCleanPart) {
            // The clean clips of a noise removal run (251.21d): what enters
            // the Audio Augmentation.
            const std::string reduction = Param(node->parameters, "reduction");
            card.details.emplace_back("Reduction", IsSoundLossType(node->type)
                                                       ? std::string("mean over the clips, each over its own samples")
                                                       : (reduction.empty() ? std::string("mean") : reduction) +
                                                             " over real samples (each clip's own)");
            const auto maker = std::find_if(nodes.begin(), nodes.end(), [&](const gui::MLNode& n) {
                const CompiledFieldPin* clean = config->FieldNamed(kCleanPart);
                return clean && n.type == gui::NodeType::AudioAugmentation && !n.inputs.empty() &&
                       std::any_of(links.begin(), links.end(), [&](const gui::NodeLink& link) {
                           return link.from_pin == clean->pin_id && link.to_pin == n.inputs.front().id;
                       });
            });
            card.details.emplace_back("Target", "The clean clips: what enters '" +
                                                    (maker == nodes.end() ? std::string("Audio Augmentation") : maker->name) +
                                                    "'");
        } else if (const CompiledFieldPin* target = config->FieldNamed(loss->target_part); target && config->HasFields()) {
            const std::string reduction = Param(node->parameters, "reduction");
            const std::string over =
                !target->lengths_padded || !LossReadsTargetLengths(node->type) ? " over every row" : " over the real steps of each row";
            card.details.emplace_back("Reduction", (reduction.empty() ? std::string("mean") : reduction) + over);
            const gui::MLNode* source = NodeById(nodes, config->field_node_id);
            card.details.emplace_back(LossComparesPairs(node->type) ? "Same item" : "Target",
                                      "'" + target->name + "' of '" +
                                          (source ? source->name : std::string("the Data Loader")) + "'" +
                                          (LossTargetsLog1p(node->parameters) ? ", as log(1 + target)" : ""));
        } else if (!config->HasFields() && LearnsItsInput(*config, *loss)) {
            const gui::MLNode* source = NodeById(nodes, config->data_source_node_id);
            card.details.emplace_back("Target", "The rows the model reads" +
                                                    (source ? " from '" + source->name + "'" : std::string()) +
                                                    ", after their steps and Normalize");
        } else if (loss->target_made_by && config->HasFields()) {
            // Its target made inside the model (TOFIX251 251.16a, 251.20b): a
            // Monotonic Alignment's Durations or a Duration Average's pitch,
            // one per character, over the text's lengths.
            const std::string reduction = Param(node->parameters, "reduction");
            card.details.emplace_back("Reduction", (reduction.empty() ? std::string("mean") : reduction) +
                                                       " over real tokens"
                                                       " (the text lengths)");
            const gui::MLNode* maker = NodeById(nodes, loss->target_made_by.node_id);
            const bool pitch = loss->target_made_by.part == kSpeechPitchField;
            card.details.emplace_back("Target", (pitch ? "Pitch per character of '" : "Durations of '") +
                                                    (maker ? maker->name : std::string(pitch ? "the average" : "the aligner")) +
                                                    "', found while training" +
                                                    (LossTargetsLog1p(node->parameters) ? ", as log(1 + target)" : ""));
        }
        // With several losses: the head whose output it reads, and its shape.
        if (several) {
            const auto in = std::find_if(links.begin(), links.end(), [&](const gui::NodeLink& link) {
                return link.to_node == node_id && link.to_pin == loss->prediction_pin_id;
            });
            const gui::MLNode* head = in != links.end() ? NodeById(nodes, in->from_node) : nullptr;
            if (head) {
                const auto layer = std::find_if(config->layers.begin(), config->layers.end(),
                                                [&](const CompiledLayer& l) { return l.node_id == head->id; });
                card.details.emplace_back(
                    "Prediction", "'" + head->name + "'" +
                                      (layer != config->layers.end() && !layer->output_shape.empty()
                                           ? ", " + FormatCompiledShape(layer->output_shape) + " a sample"
                                           : std::string()));
            }
        }
    } else if (node_id == config->optimizer_node_id) {
        card.role = "Optimizer: " + (inputs.type_label.empty() ? node->name : inputs.type_label);
    } else if (node->type == gui::NodeType::Concatenate &&
               std::any_of(config->issues.begin(), config->issues.end(), [&](const ValidationIssue& issue) {
                   return issue.node_id == node_id && issue.message.rfind("Word + POS fusion:", 0) == 0;
               })) {
        card.role = "Word + POS fusion, rejected by the compiler (see below)";
    } else if (node_id == config->preprocessing.norm_node_id &&
               config->preprocessing_domain == PreprocessingDomain::Image && !config->input_shape.empty()) {
        // Normalize on images (TOFIX178 1.4): each batch, after the image steps.
        const auto& pre = config->preprocessing;
        const bool per_channel = !pre.norm_channel_mean.empty();
        const bool at_run = pre.NormalizeMeasuresAtRunStart();
        char text[64];
        std::snprintf(text, sizeof(text), "(x - %g) / %g", pre.norm_mean, pre.norm_std);
        if (at_run) {
            card.role = pre.norm_per_channel
                            ? "Each batch, on the GPU, after the image steps: every pixel becomes (x - mean[c]) / "
                              "std[c] for its channel c, measured on the training images when the run starts."
                            : "Each batch, on the GPU, after the image steps: every value becomes (x - mean) / std, "
                              "measured on the training images when the run starts.";
        } else {
            card.role = per_channel ? "Each batch, on the GPU, after the image steps: every pixel becomes "
                                      "(x - mean[c]) / std[c] for its channel c."
                                    : std::string("Each batch, on the GPU, after the image steps: every value becomes ") +
                                          text + ".";
        }
        card.has_shapes = true;
        card.batch = batch;
        card.input_sample = card.output_sample = FormatCompiledShape(config->input_shape);
        card.input_batch = card.output_batch = FormatCompiledShape(WithBatch(batch, config->input_shape));
        card.output_memory = OutputMemory(batch, config->input_shape);
        SetParameters(card, inputs, true, 0);
        if (per_channel) {
            std::string mean, std_dev;
            for (size_t c = 0; c < pre.norm_channel_mean.size(); ++c) {
                const std::string name = ChannelName(c, pre.norm_channel_mean.size(), pre.norm_channel_names);
                std::snprintf(text, sizeof(text), "%s%s %.4f", c ? ", " : "", name.c_str(), pre.norm_channel_mean[c]);
                mean += text;
                std::snprintf(text, sizeof(text), "%s%s %.4f", c ? ", " : "", name.c_str(), pre.norm_channel_std[c]);
                std_dev += text;
            }
            card.details.emplace_back("Statistics", pre.norm_statistics == "imagenet" ? "ImageNet" : "per channel");
            card.details.emplace_back("Mean", mean);
            card.details.emplace_back("Std", std_dev);
        } else if (at_run) {
            card.details.emplace_back("Statistics", pre.norm_per_channel ? "from the training rows, each channel"
                                                                         : "from the training rows, one value");
        }
    } else if (const auto cv = CvStepAt(*config, node_id)) {
        // An OpenCV image step (TOFIX178 1.3f): its shapes from the steps before it.
        card.role = "Done once when the images are prepared: OpenCV on the CPU workers, in canvas order. "
                    "Every epoch reads the result.";
        const CvImageStep* const step = cv->step;
        image::ImageShape in = cv->decoded;
        for (const auto& before : MergeImageSteps(*cv->changes, *cv->steps)) {
            const auto* cv_step = std::get_if<CvImageStep>(&before);
            if (cv_step && cv_step->node_id == node_id) break;
            in = cv_step ? CvImageShapeAfter(*cv_step, in) : image::ImageShapeAfter(std::get<image::ImageOp>(before), in);
        }
        const image::ImageShape out = CvImageShapeAfter(*step, in);
        const std::vector<size_t> in_shape{in.height, in.width, in.channels}, out_shape{out.height, out.width, out.channels};
        card.has_shapes = true;
        card.batch = batch;
        card.input_sample = FormatCompiledShape(in_shape);
        card.input_batch = FormatCompiledShape(WithBatch(batch, in_shape));
        card.output_sample = FormatCompiledShape(out_shape);
        card.output_batch = FormatCompiledShape(WithBatch(batch, out_shape));
        card.output_memory = OutputMemory(batch, out_shape, 1);  // uint8 in the prepared set
        card.input_note = "Stored as uint8 in the prepared images; a new setting prepares them again.";
        card.details.emplace_back("Done once", CvImageStepText(*step));
        SetParameters(card, inputs, true, 0);
    } else if (node_id == config->data_split_node_id && config->image_split.known) {
        // The image split as training makes it (TOFIX178 1.5).
        const auto& split = config->image_split;
        card.role = "Splits the " + FormatCompiledCount(static_cast<long long>(split.images)) +
                    " images once, " + (config->stratified ? "by class" : "in one shuffle") +
                    ", the same way every run (seed " + std::to_string(config->split_seed) + ").";
        // Per class up to six classes; more show the totals (Data Studio lists each class).
        const size_t classes = split.shown_names.size();
        const bool by_class = classes > 0 && classes <= 6;
        card.table_columns.push_back("");
        if (by_class) card.table_columns.insert(card.table_columns.end(), split.shown_names.begin(), split.shown_names.end());
        card.table_columns.push_back("images");
        const char* part_names[3] = {"Train", "Validation", "Test"};
        const ImageSplitCounts* wired[3] = {nullptr, config->image_split_dev.known ? &config->image_split_dev : nullptr,
                                            config->image_split_test.known ? &config->image_split_test : nullptr};
        for (size_t part = 0; part < 3; ++part) {
            // A wired dataset is that part whole (its own counts are in part 2).
            const ImageSplitCounts& from = wired[part] ? *wired[part] : split;
            const size_t column = wired[part] ? 2 : part;
            std::vector<std::string> row{part_names[part]};
            if (by_class)
                for (size_t c = 0; c < classes; ++c)
                    row.push_back(c < from.per_class.size()
                                      ? FormatCompiledCount(static_cast<long long>(from.per_class[c][column]))
                                      : "0");
            row.push_back(FormatCompiledCount(static_cast<long long>(from.parts[column])));
            card.table_rows.push_back(std::move(row));
        }
        for (const auto& [part, role] : {std::pair{1, &config->dataset_roles.dev}, std::pair{2, &config->dataset_roles.test}})
            if (wired[part])
                card.notes.push_back(std::string(part_names[part]) + ": all of '" + role->dataset_name +
                                     "', wired to this split.");
        card.notes.push_back("Validation is checked every epoch; the test images are kept out of training and "
                             "scored once at the end, and by Run Test (F8).");
        if (split.unreadable + split.left_out > 0)
            card.notes.push_back("Left out before the split: " +
                                 FormatCompiledCount(static_cast<long long>(split.unreadable)) + " unreadable, " +
                                 FormatCompiledCount(static_cast<long long>(split.left_out)) +
                                 " by the graph's steps.");
        card.show_split_link = true;
    } else {
        const bool on_path = std::any_of(config->graph_plan.nodes.begin(), config->graph_plan.nodes.end(),
                                         [&](const CompiledGraphNode& n) { return n.node_id == node_id; });
        // A feature node behind a pin of sounds that the model does not read
        // (TOFIX251 251.14): Compile reads its settings for the frames all the same.
        const auto makes_frames = [&](const AudioPreprocessingConfig& sound) { return sound.has_feature_node && sound.feature_node_id == node_id; };
        const bool gives_frames = !on_path && (makes_frames(config->audio_preprocessing) ||
                                               std::any_of(config->loader_pins.sounds.begin(), config->loader_pins.sounds.end(),
                                                           [&](const auto& sound) { return makes_frames(sound.second.features); }));
        card.role = on_path        ? "On the training path; not a model layer"
                    : node->type == gui::NodeType::MelToAudio ? "Speak only"
                    : gives_frames ? "Gives each recording's frames, which durations are counted in; the model does "
                                     "not read them"
                                   : "Not on the training path";
        for (const MediaRowFilterResult& filter : config->row_filters)
            if (filter.node_id == node_id)
                card.notes.push_back("Leaves out " + FormatCompiledCount(static_cast<long long>(filter.left_out)) + " of " +
                                     FormatCompiledCount(static_cast<long long>(filter.read)) +
                                     " files before the split: no part has them.");
    }

    if (errors > 0) {
        card.has_shapes = false;
        card.no_shapes_text =
            "No shapes or parameters: the compiler rejected this node. The same reason shows in the Compile "
            "popup and on its links.";
    } else if (!card.has_shapes && card.no_shapes_text.empty() && card.table_rows.empty()) {
        card.no_shapes_text = "This node has no tensor shape of its own in the compiled model.";
    }
    if (inputs.state == LiveCompileState::Compiling && !card.has_shapes && card.no_shapes_text.empty()) {
        card.no_shapes_text = "Compiling...";
    }
    return card;
}

}  // namespace cyxwiz
