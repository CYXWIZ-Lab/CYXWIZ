#pragma once

// Whether a graph or a built model fuses word and POS embeddings in its first
// layer (sequence feature fusion): its sequence batches then hold both ids
// side by side, [batch, seq, 2] (SequenceBatcherConfig::pack_pos_ids); and a
// served request's input in the same form.

#include "graph_compiler.h"
#include "sequence_batcher.h"

#include <cyxwiz/sequential.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace cyxwiz {

inline bool IsSequenceFeatureFusionLayer(const CompiledLayer& layer) {
    if (layer.type != gui::NodeType::Concatenate) {
        return false;
    }
    const auto it = layer.parameters.find("sequence_feature_fusion");
    return it != layer.parameters.end() &&
           (it->second == "true" || it->second == "1");
}

inline bool UsesSequenceFeatureFusion(const TrainingConfiguration& config) {
    return std::any_of(config.layers.begin(), config.layers.end(), IsSequenceFeatureFusionLayer);
}

inline bool ModelUsesSequenceFeatureFusion(const SequentialModel& model) {
    return dynamic_cast<const SequenceFeatureFusionModule*>(
               model.GetModule(0)) != nullptr;
}

// A served request's model input (the inference server): the word ids
// [batch, seq], or for a model with word and POS fusion both side by side
// [batch, seq, 2], as training's batches hold them (SequenceBatcher). The
// positions the client's attention mask marks 0 read the pad ids. The ids
// are the request's, already on the host.
inline Tensor SequenceRequestInput(std::vector<int64_t> words, std::vector<int64_t> pos,
                                   const std::vector<int64_t>& mask, size_t batch, size_t length,
                                   int64_t word_pad_id, int64_t pos_pad_id, bool fusion) {
    for (size_t i = 0; i < mask.size(); ++i) {
        if (mask[i] != 0) continue;
        words[i] = word_pad_id;
        if (!pos.empty()) pos[i] = pos_pad_id;
    }
    if (!fusion) return Tensor({batch, length}, words.data(), DataType::Int64);
    if (pos.empty()) throw std::runtime_error("sequence feature fusion requires POS ids");
    const std::vector<int64_t> packed = PackWordPosIds(words, pos);
    return Tensor({batch, length, 2}, packed.data(), DataType::Int64);
}

} // namespace cyxwiz
