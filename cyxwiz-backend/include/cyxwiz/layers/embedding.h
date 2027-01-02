// SPDX-License-Identifier: Apache-2.0
// Part of the CyxWiz plugin SDK (see cmake/sdk/NOTICE).
#pragma once

#include "cyxwiz/api_export.h"
#include "cyxwiz/layers/layer_base.h"
#include "cyxwiz/tensor.h"

#include <map>
#include <string>

namespace cyxwiz {

class CYXWIZ_API EmbeddingLayer : public Layer {
public:
    EmbeddingLayer(int num_embeddings, int embedding_dim,
                   int padding_idx = -1, float max_norm = 0.0f);

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;

    std::map<std::string, Tensor> GetParameters() override;
    void SetParameters(const std::map<std::string, Tensor>& params) override;
    std::string GetName() const override { return "Embedding"; }

    std::map<std::string, Tensor> GetGradients();
    // Lets go of the last Backward's gradients (GetGradients then gives them
    // empty) once their owner has used them; the next Backward makes new ones.
    // A gradient a tied output projection left for the next Backward stays.
    void ReleaseGradients() { grad_weight_ = Tensor(); }
    Tensor GetEmbedding(int index) const;
    void SetEmbedding(int index, const Tensor& embedding);
    void LoadPretrainedWeights(const Tensor& weights, bool freeze = false);

    int GetNumEmbeddings() const { return num_embeddings_; }
    int GetEmbeddingDim() const { return embedding_dim_; }
    int GetPaddingIdx() const { return padding_idx_; }
    bool IsFrozen() const { return frozen_; }
    void SetFrozen(bool frozen) {
        if (frozen_ != frozen) InvalidateForward();
        frozen_ = frozen;
    }

    // Tied output projection (weight sharing): a later layer that projects
    // with this table hands its weight gradient here during its backward; the
    // next Backward adds it to the lookup gradient, so the optimizer and the
    // checkpoint see one shared [num_embeddings, embedding_dim] tensor.
    void AddPendingWeightGradient(const Tensor& gradient);
    const Tensor& GetWeight() const { return weight_; }

private:
    // The module validates and converts IDs before entering the layer.
    friend class EmbeddingModule;
    void InvalidateForward() {
        if (!cached_indices_.Shape().empty()) cached_indices_ = Tensor();
        if (!pending_weight_gradient_.Shape().empty()) pending_weight_gradient_ = Tensor();
    }

    int num_embeddings_;
    int embedding_dim_;
    int padding_idx_;
    float max_norm_;
    bool frozen_ = false;

    Tensor weight_;
    Tensor grad_weight_;
    Tensor pending_weight_gradient_;  // from a tied output projection
    Tensor cached_indices_;

    void InitializeWeights();
    void NormalizeEmbeddings();
};

} // namespace cyxwiz
