#pragma once

#include "audio_training_export.h"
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

// Data Input stores the recording rate and clip policy. Feature settings are
// resolved by the same reader as the compiler before creating Python source.
inline nlohmann::json AudioSettings(const gui::MLNode& source, const gui::MLNode* feature, size_t& width) {
    using namespace speaker_layer_detail;
    using T = gui::NodeType;
    const auto& p = source.parameters;
    const int rate = Whole(p, "sample_rate", "", 1, "Audio sample rate");
    const auto mode = Text(p, "audio_clip_mode", "head");
    AudioClipMode policy;
    if (!ReadAudioClipMode(mode, policy)) throw std::invalid_argument("Unknown audio clip mode: " + mode);
    int64_t cap = 0;
    if (policy != AudioClipMode::Whole) {
        const auto seconds = Number(p, "max_duration", "", "Audio duration");
        if (seconds <= 0 || static_cast<double>(rate * seconds) > std::numeric_limits<int>::max())
            throw std::invalid_argument("Audio duration must give a positive, indexable clip");
        cap = AudioClipSamples(rate, seconds);
    }
    nlohmann::json args = {{"sample_rate", rate}, {"max_samples", cap}, {"clip_mode", mode}, {"feature", "waveform"}};
    width = 1;
    if (!feature) return args;
    if (feature->type != T::Spectrogram && feature->type != T::MelSpectrogram && feature->type != T::MFCC)
        throw std::invalid_argument("Audio export supports Spectrogram, Mel Spectrogram or MFCC");
    AudioPreprocessingConfig read;
    if (const auto error = ReadAudioFeatureNode(*feature, read); !error.empty()) throw std::invalid_argument(error);
    if (read.options.pcen) {
        if (auto reason = audio::ValidatePcen(*read.options.pcen); !reason.empty()) throw std::invalid_argument(reason);
    }
    const auto spec = AudioFeatureSpecOf(read, rate);
    if (const auto error = audio::ValidateSpec(spec); !error.empty()) throw std::invalid_argument(error);
    if (cap && !audio::FrameCount(spec, cap)) throw std::invalid_argument("Audio cap is shorter than one frame");
    width = AudioFeatureBins(read);
    args.update(nlohmann::json{{"feature", feature->type == T::MFCC ? "mfcc" : feature->type == T::Spectrogram ? "spectrogram" : "mel"},
                 {"n_fft", spec.n_fft}, {"win_length", spec.win_length}, {"hop_length", spec.hop_length},
                 {"center", int(spec.center)}, {"pad_mode", kAudioPadWords.at(static_cast<size_t>(spec.pad_mode))},
                 {"window", kAudioWindowWords.at(static_cast<size_t>(spec.window))}, {"power", spec.power},
                 {"scale", kAudioScaleWords.at(static_cast<size_t>(spec.scale))}, {"floor", spec.floor},
                 {"top_db", spec.top_db}});
    args["preemphasis"] = read.options.preemphasis;
    args["deltas"] = kAudioDeltaWords.at(static_cast<size_t>(read.deltas));
    args["delta_win_length"] = read.delta_win_length;
    const auto flags = AudioFrameValueFlags(read.options.frame_values);
    for (size_t i = 0; i < flags.size(); ++i) args[kAudioFrameValueWords[i]] = int(flags[i]);
    args["rolloff_share"] = read.options.frame_values.rolloff_share;
    if (read.options.pcen) {
        const auto& pcen = *read.options.pcen;
        args.update(nlohmann::json{{"scale", "pcen"}, {"pcen_gain", pcen.gain}, {"pcen_bias", pcen.bias},
                     {"pcen_power", pcen.power}, {"pcen_time_constant", pcen.time_constant}, {"pcen_epsilon", pcen.epsilon}});
    }
    if (feature->type != T::Spectrogram) {
        args.update(nlohmann::json{{"n_mels", spec.n_mels}, {"fmin", spec.f_min}, {"fmax", spec.f_max},
                     {"mel_scale", kAudioMelScaleWords.at(static_cast<size_t>(spec.mel_scale))},
                     {"mel_norm", kAudioMelNormWords.at(static_cast<size_t>(spec.mel_norm))}});
    }
    if (feature->type == T::MFCC) args["n_mfcc"] = spec.n_mfcc;
    return args;
}
inline std::string Settings(const std::vector<const gui::MLNode*>& nodes, const std::vector<gui::NodeLink>& links,
                            const std::map<int, int>& counted, bool& audio_batch, AudioSources sources) {
    using T = gui::NodeType;
    using namespace speaker_layer_detail;
    size_t end = nodes.size();
    if (end && nodes.back()->type == T::Output) --end;
    if (end < 5 || nodes.front()->type != T::DataInput || nodes[end - 1]->type != T::Adam) return {};
    const auto& loss = *nodes[end - 2];
    const bool angular = loss.type == T::AngularMarginLoss;
    if (!angular && loss.type != T::CrossEntropyLoss && loss.type != T::MSELoss) return {};
    const auto& head = *nodes[end - 3];
    const bool tokens = head.type == T::TimeDistributed && loss.type == T::CrossEntropyLoss;
    if (!tokens && head.type != (angular ? T::CosineDense : T::Dense)) return {};
    size_t i = 1;
    const bool audio = Text(nodes.front()->parameters, "file_category", "") == "audio" ||
        std::any_of(nodes.begin(), nodes.end(), [](const auto* n) { return IsAudioFeatureNode(n->type); });
    AudioPipeline pipeline;
    if (audio) {
        while (i < end - 3 && pipeline.Take(*nodes[i])) ++i;
        if (i >= end - 3) return {};
    }
    const auto* encoder = nodes[i];
    const auto cell = encoder->type;
    const bool recurrent = cell == T::GRU || cell == T::RNN || cell == T::LSTM;
    if (recurrent) ++i;
    const bool pool = nodes[i]->type == T::AttentivePool;
    if (pool) ++i;
    const bool embedding = angular && nodes[i]->type == T::Dense;
    if (embedding) ++i;
    if ((!pool && !recurrent) || (tokens && pool) || i != end - 3) return {};

    // Topological order alone does not imply that the model is a chain.
    // An optional second edge carries Data Loader labels to the loss.
    if (links.size() == nodes.size() && pipeline.loader) {
        const auto& loader = *pipeline.loader;
        if (loader.outputs.size() < 2 || loss.inputs.size() < 2 ||
            std::none_of(links.begin(), links.end(), [&](const auto& edge) {
                return edge.from_node == loader.id && edge.from_pin == loader.outputs[1].id &&
                       edge.to_node == loss.id && edge.to_pin == loss.inputs[1].id;
            })) throw std::invalid_argument("Connect Data Loader labels to the loss targets");
    } else if (links.size() != nodes.size() - 1) {
        if (audio) throw std::invalid_argument("Audio export requires one input chain and optional loader labels");
        return {};
    }
    for (size_t j = 1; j < nodes.size(); ++j) {
        const auto& from = *nodes[j - 1];
        const auto& to = *nodes[j];
        if (from.outputs.empty() || to.inputs.empty() ||
            std::none_of(links.begin(), links.end(), [&](const gui::NodeLink& link) {
                return link.from_node == from.id && link.from_pin == from.outputs.front().id &&
                       link.to_node == to.id && link.to_pin == to.inputs.front().id;
            })) return {};
    }
    size_t width = 0;
    constexpr size_t limit = std::numeric_limits<int>::max();
    nlohmann::json config = {{"cell", ""}, {"pool", 0}, {"embedding", 0}, {"tokens", int(tokens)}};
    if (audio) {
        if (tokens || loss.type == T::MSELoss)
            throw std::invalid_argument("Audio batches require one class label per recording");
        config["audio"] = AudioSettings(*nodes.front(), pipeline.feature, width);
        pipeline.Write(*nodes.front(), config, sources);
    } else {
        const auto shape = nlohmann::json::parse(Text(nodes.front()->parameters, "shape", ""), nullptr, false);
        if (!shape.is_array() || shape.size() != 2 || !shape[1].is_number_unsigned()) return {};
        width = shape[1].get<size_t>();
    }
    if (!width || width > limit) throw std::invalid_argument("Expected a positive sequence feature width");
    config["input_size"] = width;
    if (tokens) {
        const auto tie = Text(head.parameters, "tie_embedding", "false");
        if (tie != "false" && tie != "0")
            throw std::invalid_argument("A tied Time Distributed head requires an embedding");
        config["ignore_index"] = Whole(loss.parameters, "ignore_index", "-100",
                                       std::numeric_limits<int>::min(), "Ignore index");
    }
    if (recurrent) {
        const auto& p = encoder->parameters;
        if (auto reason = ResolvePipelineUnsupportedSequentialModelConfigurationReason(cell, p))
            throw std::invalid_argument(*reason);
        const auto flag = [&](const char* key) {
            const auto value = Text(p, key, "false");
            if (value == "true" || value == "1") return true;
            if (value == "false" || value == "0") return false;
            throw std::invalid_argument(std::string(key) + " must be true or false");
        };
        if (tokens && !flag("return_sequences"))
            throw std::invalid_argument("Enable return_sequences before Time Distributed");
        if (!tokens && flag("return_sequences") != pool) {
            if (!pool) return {};  // Per-step predictions are a different model.
            throw std::invalid_argument("Enable return_sequences before Attentive Pool");
        }
        const bool bidi = flag("bidirectional");
        const auto hidden = Whole(p, "hidden_size", "256", 1, "Hidden size");
        width = static_cast<size_t>(hidden) * (bidi ? 2 : 1);
        if (width > limit) throw std::invalid_argument("Recurrent output is too wide");
        config["cell"] = cell == T::LSTM ? "lstm" : cell == T::GRU ? "gru" : "rnn";
        config["options"] = {{"hidden_size", hidden}, {"num_layers", Whole(p, "num_layers", "1", 1, "Layers")},
                             {"bidirectional", int(bidi)}, {"return_sequences", int(pool || tokens)},
                             {"dropout", RecurrentDropout(p)}};
        if (cell == T::RNN) config["options"]["nonlinearity"] = RnnNonlinearity(p);
    }
    if (pool) {
        const auto settings = ResolveAttentivePool(nodes[i - 1 - int(embedding)]->parameters);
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
        config["units"] = Whole(head.parameters, "units", tokens ? "128" : "64", 1, "Dense width");
        if (tokens && width > limit / config["units"].get<size_t>())
            throw std::invalid_argument("Time Distributed weight count exceeds the device index range");
    }
    config["objective"] = angular ? "angular" : loss.type == T::MSELoss ? "mse" : "cross_entropy";
    const auto& opt = nodes[end - 1]->parameters;
    if (Text(opt, "lr_schedule", "none") != "none" || Number(opt, "weight_decay", "0", "Weight decay") != 0 ||
        Number(opt, "grad_clip_norm", "0", "Gradient clipping") != 0 ||
        Text(loss.parameters, "reduction", "mean") != "mean" || Text(loss.parameters, "class_weight", "none") != "none" ||
        (!tokens && Text(loss.parameters, "ignore_index", "-100") != "-100") || LossTargetsLog1p(loss.parameters) ||
        Number(loss.parameters, "label_smoothing", "0", "Label smoothing") != 0 ||
        LossWeightOf(loss.parameters).value_or(0.0f) != 1.0f)
        throw std::invalid_argument("Sequence batches require constant Adam, no decay or clipping and unweighted mean loss");
    const float lr = Number(opt, "learning_rate", "0.001", "Learning rate");
    const float b1 = Number(opt, "beta1", "0.9", "Beta 1"), b2 = Number(opt, "beta2", "0.999", "Beta 2");
    const float eps = Number(opt, "epsilon", "1e-8", "Epsilon");
    if (lr <= 0 || b1 < 0 || b1 >= 1 || b2 < 0 || b2 >= 1 || eps <= 0)
        throw std::invalid_argument("Check sequence Adam learning rate, betas and epsilon");
    config["adam"] = {lr, b1, b2, eps};
    audio_batch = audio;
    return "\nCONFIG = " + config.dump(4) + "\n";
}

inline constexpr char kModel[] = R"PY(

class GeneratedModel:
    """Prepared batches of [batch, steps, features]. Lengths count real steps, excluding right padding."""
    def __init__(self):
        _prepare_device()
        self.network = cx.Sequential()
        if "audio" in CONFIG:
            self._recordings = {}
            self._recording_paths = set()
            self.audio_statistics = None
            self.audio_metrics = []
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
        elif CONFIG["tokens"]:
            self.network.add_time_distributed(width, CONFIG["units"])
            self.loss = cx.CrossEntropyLoss(ignore_index=CONFIG["ignore_index"])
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
        """Use Int32 [batch, steps] for token labels or one target per sequence otherwise."""
        if CONFIG["tokens"]:
            if tuple(targets.shape()) != tuple(x.shape()[:2]):
                raise ValueError("Token labels must match the batch and step dimensions")
            if lengths is not None:
                targets = cx.mask_token_targets(targets, lengths, CONFIG["ignore_index"])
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


)PY";

inline constexpr char kMain[] = R"PY(

if __name__ == "__main__":
    model = GeneratedModel()
    if "audio" in CONFIG:
        print("Model ready. Call model.train_audio(paths, labels) or model.predict_audio(paths).")
    else:
        print("Model ready. Supply prepared sequence batches to model.train(batches, epochs).")
)PY";

}  // namespace cyxwiz::sequence_export
