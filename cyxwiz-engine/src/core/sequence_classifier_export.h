#pragma once

#include "code_export.h"
#include "loss_node_types.h"
#include "recurrent_configuration_policy.h"
#include "speaker_layers.h"

#include <nlohmann/json.hpp>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace cyxwiz::sequence_export {

// One already-framed sequence per row. Targets come from the caller.
// A graph with preprocessing, multiple inputs or branches needs a different reader.
inline std::string Settings(const std::vector<const gui::MLNode*>& nodes, const std::vector<gui::NodeLink>& links,
                            const std::map<int, int>& counted) {
    using T = gui::NodeType;
    using namespace speaker_layer_detail;
    size_t end = nodes.size();
    if (end && nodes.back()->type == T::Output) --end;
    if (end < 5 || nodes.front()->type != T::DataInput || nodes[end - 1]->type != T::Adam) return {};
    const auto& loss = *nodes[end - 2];
    const bool angular = loss.type == T::AngularMarginLoss;
    if (!angular && loss.type != T::CrossEntropyLoss && loss.type != T::MSELoss) return {};
    const auto& head = *nodes[end - 3];
    if (head.type != (angular ? T::CosineDense : T::Dense)) return {};
    size_t i = 1;
    const auto cell = nodes[i]->type;
    const bool recurrent = cell == T::GRU || cell == T::RNN || cell == T::LSTM;
    if (recurrent) ++i;
    const bool pool = nodes[i]->type == T::AttentivePool;
    if (pool) ++i;
    const bool embedding = angular && nodes[i]->type == T::Dense;
    if (embedding) ++i;
    if ((!pool && !recurrent) || i != end - 3) return {};

    // Topological order alone does not imply that the model is a chain.
    if (links.size() != nodes.size() - 1) return {};
    for (size_t j = 1; j < nodes.size(); ++j) {
        const auto& from = *nodes[j - 1];
        const auto& to = *nodes[j];
        if (from.outputs.empty() || to.inputs.empty() ||
            std::none_of(links.begin(), links.end(), [&](const gui::NodeLink& link) {
                return link.from_node == from.id && link.from_pin == from.outputs.front().id &&
                       link.to_node == to.id && link.to_pin == to.inputs.front().id;
            })) return {};
    }
    const auto shape = nlohmann::json::parse(Text(nodes.front()->parameters, "shape", ""), nullptr, false);
    if (!shape.is_array() || shape.size() != 2 || !shape[1].is_number_unsigned()) return {};
    size_t width = shape[1].get<size_t>();
    constexpr size_t limit = std::numeric_limits<int>::max();
    if (!width || width > limit) throw std::invalid_argument("Expected a positive sequence feature width");

    nlohmann::json config = {{"input_size", width}, {"cell", ""}, {"pool", 0}, {"embedding", 0}};
    if (recurrent) {
        const auto& p = nodes[1]->parameters;
        if (auto reason = ResolvePipelineUnsupportedSequentialModelConfigurationReason(cell, p))
            throw std::invalid_argument(*reason);
        const auto flag = [&](const char* key) {
            const auto value = Text(p, key, "false");
            if (value == "true" || value == "1") return true;
            if (value == "false" || value == "0") return false;
            throw std::invalid_argument(std::string(key) + " must be true or false");
        };
        if (flag("return_sequences") != pool) {
            if (!pool) return {};  // Per-step predictions are a different model.
            throw std::invalid_argument("Enable return_sequences before Attentive Pool");
        }
        const bool bidi = flag("bidirectional");
        const auto hidden = Whole(p, "hidden_size", "256", 1, "Hidden size");
        width = static_cast<size_t>(hidden) * (bidi ? 2 : 1);
        if (width > limit) throw std::invalid_argument("Recurrent output is too wide");
        config["cell"] = cell == T::LSTM ? "lstm" : cell == T::GRU ? "gru" : "rnn";
        config["options"] = {{"hidden_size", hidden}, {"num_layers", Whole(p, "num_layers", "1", 1, "Layers")},
                             {"bidirectional", int(bidi)}, {"return_sequences", int(pool)},
                             {"dropout", RecurrentDropout(p)}};
        if (cell == T::RNN) config["options"]["nonlinearity"] = RnnNonlinearity(p);
    }
    if (pool) {
        const auto settings = ResolveAttentivePool(nodes[recurrent ? 2 : 1]->parameters);
        if (width > limit / 2) throw std::invalid_argument("Attentive Pool output is too wide");
        config["pool"] = settings.attention_size;
        config["context"] = int(settings.context);
    }
    if (embedding) {
        config["embedding"] = Whole(nodes[i - 1]->parameters, "units", "64", 1, "Embedding width");
    }
    if (angular) {
        const auto scores = ResolveCosineDense(head.parameters);
        if (scores.counted && !counted.count(head.id))
            throw std::invalid_argument("Load the training classes or set Cosine Dense classes to Typed");
        const auto schedule = ResolveAngularMargin(loss.parameters);
        config["units"] = scores.counted ? counted.at(head.id) : scores.classes;
        config["scale"] = scores.scale;
        config["margin"] = schedule.margin;
        config["grow_epochs"] = schedule.grow_epochs;
    } else {
        config["units"] = Whole(head.parameters, "units", "64", 1, "Dense width");
    }
    config["objective"] = angular ? "angular" : loss.type == T::MSELoss ? "mse" : "cross_entropy";
    const auto& opt = nodes[end - 1]->parameters;
    if (Text(opt, "lr_schedule", "none") != "none" || Number(opt, "weight_decay", "0", "Weight decay") != 0 ||
        Number(opt, "grad_clip_norm", "0", "Gradient clipping") != 0 ||
        Text(loss.parameters, "reduction", "mean") != "mean" || Text(loss.parameters, "class_weight", "none") != "none" ||
        Text(loss.parameters, "ignore_index", "-100") != "-100" || LossTargetsLog1p(loss.parameters) ||
        Number(loss.parameters, "label_smoothing", "0", "Label smoothing") != 0 ||
        LossWeightOf(loss.parameters).value_or(0.0f) != 1.0f)
        throw std::invalid_argument("Sequence batches require constant Adam, no decay or clipping and unweighted mean loss");
    const float lr = Number(opt, "learning_rate", "0.001", "Learning rate");
    const float b1 = Number(opt, "beta1", "0.9", "Beta 1"), b2 = Number(opt, "beta2", "0.999", "Beta 2");
    const float eps = Number(opt, "epsilon", "1e-8", "Epsilon");
    if (lr <= 0 || b1 < 0 || b1 >= 1 || b2 < 0 || b2 >= 1 || eps <= 0)
        throw std::invalid_argument("Check sequence Adam learning rate, betas and epsilon");
    config["adam"] = {lr, b1, b2, eps};
    return "\nCONFIG = " + config.dump(4) + "\n";
}

inline constexpr char kModel[] = R"PY(

class GeneratedModel:
    """Prepared batches of [batch, steps, features]. Lengths count real steps, excluding right padding."""
    def __init__(self):
        _prepare_device()
        self.network = cx.Sequential()
        width = CONFIG["input_size"]
        if CONFIG["cell"]:
            options = CONFIG["options"]
            getattr(self.network, "add_" + CONFIG["cell"])(width, **options)
            width = options["hidden_size"] * (1 + options["bidirectional"])
        if CONFIG["pool"]:
            self.network.add_attentive_pool(width, CONFIG["pool"], CONFIG["context"])
            width *= 2
        if CONFIG["embedding"]:
            self.network.add_linear(width, CONFIG["embedding"])
            width = CONFIG["embedding"]
        if CONFIG["objective"] == "angular":
            self.network.add_cosine_dense(width, CONFIG["units"], CONFIG["scale"])
            self.loss = cx.AngularMarginLoss(CONFIG["scale"], CONFIG["margin"])
        else:
            self.network.add_linear(width, CONFIG["units"])
            self.loss = cx.MSELoss() if CONFIG["objective"] == "mse" else cx.CrossEntropyLoss()
        self.optimizer = cx.Adam(*CONFIG["adam"])

    def forward(self, x, training=False, lengths=None):
        self.network.set_training(training)
        return self.network.forward(x, lengths)

    def predict(self, x, lengths=None):
        return self.network.predict(x, lengths)

    def train_batch(self, x, targets, lengths=None, *, epoch=1):
        """Take cx.Tensor inputs, one target per sequence and a one-based epoch."""
        if epoch < 1:
            raise ValueError("Epochs start at 1")
        if CONFIG["objective"] == "angular":
            grow = CONFIG["grow_epochs"]
            self.loss.margin = CONFIG["margin"] * (1 if grow <= 1 else min(1, (epoch - 1) / (grow - 1)))
        return self.network.train_batch(x, targets, self.loss, self.optimizer, lengths)

    def train(self, batches, epochs=1):
        """batches(epoch) yields (inputs, targets, lengths) for each one-based epoch."""
        for epoch in range(1, epochs + 1):
            for x, targets, lengths in batches(epoch):
                self.train_batch(x, targets, lengths, epoch=epoch)


if __name__ == "__main__":
    model = GeneratedModel()
    print("Model ready. Supply prepared sequence batches to model.train(batches, epochs).")
)PY";

}  // namespace cyxwiz::sequence_export
