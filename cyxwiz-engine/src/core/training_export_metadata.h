#pragma once

#include "graph_compiler.h"
#include "loss_prediction_form.h"
#include "model_format.h"
#include "normalize_from_training.h"
#include "sequence_length_readers.h"
#include <algorithm>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace cyxwiz {
// Metadata only: no model computation, registry lookup or file I/O at export time.
inline ExportOptions TrainingExportMetadata(const TrainingConfiguration& source) {
    ExportOptions options;
    TrainingConfig config;
    config.optimizer_type = source.GetOptimizerName();
    config.learning_rate = source.learning_rate;
    config.optimizer_options = source.dense_options;
    if (source.optimizer_type == gui::NodeType::Adadelta)
        config.optimizer_options["rho"] = source.adadelta_rho;
    config.momentum = source.momentum;
    config.weight_decay = source.weight_decay;
    config.beta1 = source.beta1; config.beta2 = source.beta2; config.epsilon = source.epsilon;
    config.batch_size = source.batch_size;
    config.epochs = source.epochs;
    config.loss_function = RunLossName(source);
    config.dataset_name = source.dataset_name;
    if (source.output_size > static_cast<size_t>((std::numeric_limits<int>::max)()))
        throw std::invalid_argument("Export output width exceeds metadata range");
    config.num_classes = static_cast<int>(source.output_size);
    for (size_t dim : source.input_shape) {
        if (dim > static_cast<size_t>((std::numeric_limits<int64_t>::max)()))
            throw std::invalid_argument("Export input dimension exceeds metadata range");
        config.input_shape.push_back(static_cast<int64_t>(dim));
    }
    options.trained_config = std::move(config);
    for (const CompiledLayer& layer : source.layers)
        if (layer.type == gui::NodeType::CosineDense) options.counted_classes = static_cast<size_t>(std::max(0, layer.units));
    const auto& sequence = source.sequence_batch;
    options.text_tokenizer_config_json = sequence.tokenizer_config_json;
    options.text_tokenizer_vocab_data = sequence.tokenizer_vocabulary_artifact;
    options.sequence_create_causal_lm_targets = sequence.create_causal_lm_targets;
    options.sequence_max_sequence_length = static_cast<size_t>(std::max(0, sequence.max_sequence_length));
    options.sequence_batch_first = sequence.batch_first;
    // The lengths contract (TOFIX242 2.5i): the run's pad id and which modules
    // read the lengths, so the inference server reads them as training did.
    options.token_pad_id = SequenceLengthsPadId(source);
    if (options.token_pad_id) options.sequence_length_readers = SequenceLengthReaderFlags(source);
    options.sequence_word_pad_id = sequence.word_pad_id;
    options.sequence_pos_pad_id = sequence.pos_pad_id;
    options.sequence_tag_ignore_index = sequence.ignore_index;
    options.sequence_target_ignore_index = sequence.target_ignore_index;
    // Pair Score Output (TOFIX140 A5): the inference server's /v1/pair-score
    // defaults (PairScoreDefaultsFromMetadata).
    if (source.pair_score_output) {
        options.custom_metadata["pair_score_mode"] = source.pair_score_mode;
        std::ostringstream threshold;
        threshold.precision(17);
        threshold << source.pair_score_threshold;
        options.custom_metadata["pair_score_threshold"] = threshold.str();
    }
    // The threshold / calibration kept with the model (TOFIX129 D11); the
    // local inference server applies it.
    if (!source.decision.Empty()) {
        auto decision = source.decision;
        decision.scores = DecisionScoresForModel(source);
        options.custom_metadata["decision"] = ModelDecisionToJson(decision);
    }
    // Normalize's values measured on the Train part (TOFIX253 Part B), kept
    // with the model's other settings. Nothing reads them back from a
    // .cyxmodel yet: the Engine loads a model for Run Test from its
    // checkpoint (whose fitted steps keep them too, TrainingManager restores
    // them) and
    // Open Model File opens only the graph; serving a .cyxmodel with them is
    // TOFIX188's (the local inference server reads only `decision` today).
    if (const std::string normalization = NormalizationJson(source.preprocessing); !normalization.empty())
        options.custom_metadata["normalization"] = normalization;
    return options;
}
} // namespace cyxwiz
