#pragma once

#include "model_builder.h"
#include "sequence_classifier_export.h"
#include "sequence_layer_dimensions.h"
#include "sequence_length_readers.h"
#include "transformer_configuration_policy.h"

#include <cyxwiz/attention_dimensions.h>

namespace cyxwiz::sequence_export {

// A prepared batch enters at the loader. The output tap and the loader's
// label wire are the only side edges in either supported classifier.
inline std::string BertSettings(const std::vector<const gui::MLNode*>& order, const std::vector<gui::NodeLink>& links,
                                const TrainingConfiguration& compiled) {
    using T = gui::NodeType;
    using namespace speaker_layer_detail;
    if (!compiled.is_valid) throw std::invalid_argument("BERT: " + compiled.error_message);
    const auto& task = compiled.bert_encoder_graph;
    if (!task.supported || task.input_kind != BertEncoderInputKind::TokenIds ||
        compiled.sequence_batch.create_causal_lm_targets || !compiled.sequence_batch.pos_column.empty() ||
        !compiled.sequence_batch.batch_first)
        throw std::invalid_argument("BERT requires one batch-first token ID tensor and one classification head");
    const bool tokens = task.task == BertEncoderTask::TokenClassification;

    std::vector<const gui::MLNode*> chain;
    const gui::MLNode* output = nullptr;
    for (const auto* node : order) {
        if (node->type != T::Output) chain.push_back(node);
        else if (output) throw std::invalid_argument(node->name + ": BERT supports one output");
        else output = node;
    }
    size_t i = 0;
    const auto next = [&](T type, const char* expected) -> const gui::MLNode& {
        if (i == chain.size() || chain[i]->type != type)
            throw std::invalid_argument((i == chain.size() ? "BERT" : chain[i]->name) +
                                        std::string(": expected ") + expected);
        return *chain[i++];
    };
    const auto& data = next(T::DataInput, "Data Input");
    if (i < chain.size() && chain[i]->type == T::DataSplit) ++i;
    const auto& loader = next(T::DataLoader, "Data Loader with token IDs and labels");
    if (compiled.grad_accum_steps != 1 || compiled.balance_classes)
        throw std::invalid_argument(loader.name + ": BERT needs one Adam update per prepared batch without balancing");
    const auto shape = nlohmann::json::parse(Text(data.parameters, "shape", ""), nullptr, false);
    constexpr size_t limit = (std::numeric_limits<int>::max)();
    if (!shape.is_array() || shape.size() != 1 || !shape[0].is_number_unsigned() ||
        !shape[0].get<uint64_t>() || shape[0].get<uint64_t>() > limit ||
        compiled.input_shape.size() != 1 || compiled.input_shape[0] != shape[0].get<uint64_t>())
        throw std::invalid_argument(data.name + ": expected a fixed token shape [steps] matching the compiled input");
    const size_t steps = compiled.input_shape[0];
    const auto pad_id = SequenceLengthsPadId(compiled);
    if (!pad_id || *pad_id < 0 || *pad_id > (std::numeric_limits<int>::max)())
        throw std::invalid_argument(data.name + ": expected compiled token padding and encoder length routes");

    const auto& table = next(T::Embedding, "Embedding");
    const auto& p = table.parameters;
    const size_t vocab = Whole(p, "num_embeddings", "10000", 2, table.name + " num_embeddings");
    const size_t width = p.count("embedding_dim") ? Whole(p, "embedding_dim", "", 1, table.name + " embedding_dim")
                                                  : kDefaultEmbeddingWidth;
    const int padding = Whole(p, "padding_idx", "-1", -1, table.name + " padding_idx");
    const float max_norm = Number(p, "max_norm", "0", table.name + " max_norm");
    const auto freeze = Text(p, "freeze", "false");
    if (!Text(p, "weights_file", "").empty() || !Text(p, "embedding_weights_file", "").empty() ||
        (freeze != "false" && freeze != "0"))
        throw std::invalid_argument(table.name + ": pretrained or frozen embeddings are unsupported");
    if (*pad_id >= static_cast<int64_t>(vocab) || padding >= static_cast<int>(vocab) || max_norm < 0)
        throw std::invalid_argument(table.name + ": invalid padding ID or max_norm");
    const auto check = [](const gui::MLNode& node, std::initializer_list<size_t> dims) {
        if (attention_dimensions::Elements(dims, node.name.c_str()) > (std::numeric_limits<int>::max)())
            throw std::invalid_argument(node.name + ": tensor size exceeds the device index range");
    };
    check(table, {vocab, width});
    check(table, {steps, width});
    const auto resolve = [&](const gui::MLNode& node) {
        TransformerConfiguration settings;
        if (auto error = ResolveTransformerConfiguration(node.type, node.parameters, settings))
            throw std::invalid_argument(node.name + ": " + *error);
        if (settings.model_width != width)
            throw std::invalid_argument(node.name + ": d_model must match embedding_dim");
        return settings;
    };
    const auto& position = next(T::PositionalEncoding, "Positional Encoding");
    const auto pos = resolve(position);
    if (pos.encoding_type != "sinusoidal" || steps > pos.max_sequence_length)
        throw std::invalid_argument(position.name + ": expected sinusoidal positions covering the complete input");
    check(position, {pos.max_sequence_length, width});
    auto encoders = nlohmann::json::array();
    do {
        const auto& encoder = next(T::TransformerEncoder, "Transformer Encoder");
        const auto cfg = resolve(encoder);
        check(encoder, {width, width});
        check(encoder, {width, cfg.feedforward_width});
        check(encoder, {steps, cfg.feedforward_width});
        check(encoder, {cfg.num_heads, steps, steps});
        encoders.push_back({{"num_heads", cfg.num_heads}, {"dim_feedforward", cfg.feedforward_width},
                            {"dropout", cfg.dropout}, {"ffn_dropout", cfg.ffn_dropout},
                            {"norm_first", int(cfg.norm_first)}});
    } while (i < chain.size() && chain[i]->type == T::TransformerEncoder);

    if (!tokens) {
        const auto& pick = next(T::TensorIndexSelect, "CLS Index Select");
        const auto selection = ResolveTensorIndexSelection(pick.parameters, {steps, width});
        if (!task.has_cls_extraction || selection.dim != 0 || selection.indices.size() != 1 ||
            selection.indices.front() != 0)
            throw std::invalid_argument(pick.name + ": select only the first token along the step axis");
        const auto& squeeze = next(T::Squeeze, "CLS Squeeze");
        int axis = -1;
        if (!sequence_parameter::ParseInteger(Text(squeeze.parameters, "dim", "-1"), axis) ||
            (axis != -2 && axis != -1 && axis != 0))
            throw std::invalid_argument(squeeze.name + ": squeeze the singleton step axis");
    }
    const auto& head = next(tokens ? T::TimeDistributed : T::Dense, tokens ? "TimeDistributed" : "Dense");
    // The compiler also resolves legacy out_features and missing widths.
    const auto projection = std::find_if(compiled.layers.begin(), compiled.layers.end(),
                                         [&](const auto& layer) { return layer.node_id == head.id; });
    if (projection == compiled.layers.end() || projection->output_shape.empty() || projection->output_shape.back() < 2)
        throw std::invalid_argument(head.name + ": expected a compiled projection with at least two classes");
    const size_t units = projection->output_shape.back();
    const auto tie = Text(head.parameters, "tie_embedding", "false");
    const auto bias = Text(head.parameters, "use_bias", "true");
    if ((tie != "0" && tie != "false") || (bias != "1" && bias != "true") ||
        Text(head.parameters, "activation", "linear") != "linear")
        throw std::invalid_argument(head.name + ": expected an untied linear classifier with bias");
    check(head, {units, width});
    if (tokens) check(head, {steps, units});

    const auto& loss = next(T::CrossEntropyLoss, "Cross Entropy");
    const auto& optimizer = next(T::Adam, "Adam");
    if (i != chain.size()) throw std::invalid_argument(chain[i]->name + ": unsupported BERT branch or training step");
    const auto wired = [&](const gui::MLNode& from, size_t out, const gui::MLNode& to, size_t in) {
        return from.outputs.size() > out && to.inputs.size() > in &&
               std::any_of(links.begin(), links.end(), [&](const auto& edge) {
                   return edge.from_node == from.id && edge.from_pin == from.outputs[out].id &&
                          edge.to_node == to.id && edge.to_pin == to.inputs[in].id;
               });
    };
    if (!wired(loader, 1, loss, 1))
        throw std::invalid_argument(loss.name + ": connect the Data Loader labels to the loss targets");
    if (links.size() != chain.size() + size_t(output != nullptr) || !HasPrimaryChain(chain, links) ||
        (output && !wired(head, 0, *output, 0)))
        throw std::invalid_argument("BERT needs a single model chain with its classifier connected to Output");
    if (compiled.optimizer_node_id != optimizer.id || compiled.loss_node_id != loss.id || compiled.scheduler)
        throw std::invalid_argument(optimizer.name + ": expected one unscheduled optimizer for the classifier loss");

    const auto adam = AdamSettings(optimizer, loss, true);
    // Older files can carry class weights under weight or weights with no
    // class_weight mode. Use the same effective settings as the training loss.
    ResolvedLossConfiguration objective;
    try {
        objective = ResolveLossConfiguration(compiled);
    } catch (const std::runtime_error& error) {
        throw std::invalid_argument(loss.name + ": " + error.what());
    }
    if (!objective.class_weights.empty() || objective.label_smoothing != 0 || objective.reduction != Reduction::Mean)
        throw std::invalid_argument(loss.name + ": BERT requires unweighted mean cross entropy without smoothing");
    const nlohmann::json bert = {{"steps", steps}, {"vocab", vocab}, {"maximum", pos.max_sequence_length},
                                 {"padding_idx", padding}, {"pad_id", *pad_id}, {"max_norm", max_norm},
                                 {"encoders", std::move(encoders)}};
    const nlohmann::json config = {{"bert", bert}, {"input_size", width}, {"units", units}, {"tokens", int(tokens)},
                                   {"cell", ""}, {"pool", 0}, {"embedding", 0}, {"objective", "cross_entropy"},
                                   {"ignore_index", objective.ignore_index}, {"adam", adam}};
    return "\nCONFIG = " + config.dump(4) + "\n";
}

}  // namespace cyxwiz::sequence_export
