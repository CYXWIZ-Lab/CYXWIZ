#pragma once

// A tiny language model for preference training (DPO), made in code: Embedding
// -> TimeDistributed on windows of token ids, no graph behind it.

#include "../src/core/graph_compiler.h"

#include <cstddef>
#include <string>

namespace cyxwiz::test {

inline constexpr size_t kPreferenceVocabulary = 6;
inline constexpr size_t kPreferenceTokens = 4;

inline TrainingConfiguration PreferenceModelConfig() {
    TrainingConfiguration cfg;
    cfg.sequence_batch.enabled = true;
    cfg.sequence_batch.create_causal_lm_targets = true;
    cfg.input_size = kPreferenceTokens;
    cfg.output_size = kPreferenceVocabulary;
    cfg.loss_type = ::gui::NodeType::PreferencePairLoss;
    cfg.optimizer_type = ::gui::NodeType::SGD;
    cfg.learning_rate = 0.02f;
    CompiledLayer embedding;
    embedding.type = ::gui::NodeType::Embedding;
    embedding.parameters["num_embeddings"] = std::to_string(kPreferenceVocabulary);
    embedding.parameters["embedding_dim"] = "5";
    CompiledLayer head;
    head.type = ::gui::NodeType::TimeDistributed;
    head.units = static_cast<int>(kPreferenceVocabulary);
    head.parameters["units"] = std::to_string(kPreferenceVocabulary);
    cfg.layers = {embedding, head};
    return cfg;
}

}  // namespace cyxwiz::test
