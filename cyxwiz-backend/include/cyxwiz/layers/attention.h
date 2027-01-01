// SPDX-License-Identifier: Apache-2.0
// Part of the CyxWiz plugin SDK (see cmake/sdk/NOTICE).
#pragma once

#include "cyxwiz/api_export.h"
#include "cyxwiz/layers/layer_base.h"
#include "cyxwiz/sequence_lengths.h"
#include "cyxwiz/tensor.h"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz {

class CYXWIZ_API MultiHeadAttentionLayer : public Layer {
public:
    MultiHeadAttentionLayer(int embed_dim, int num_heads,
                            float dropout = 0.0f, bool use_bias = true);
    // Grouped-query attention (GQA; multi-query when num_kv_heads == 1):
    // W_k/W_v are [num_kv_heads * head_dim, embed_dim] and each key/value head
    // serves num_heads / num_kv_heads consecutive query heads. num_kv_heads
    // must divide num_heads. Fused providers receive the compact K/V heads.
    MultiHeadAttentionLayer(int embed_dim, int num_heads, float dropout,
                            bool use_bias, int num_kv_heads);

    Tensor Forward(const Tensor& input) override;
    // Float32 additive [query_length,key_length] mask. If -infinity entries
    // and padding together exclude every key, context and Q/K/V gradients
    // are zero. Output bias and finite additive score offsets still apply.
    Tensor Forward(const Tensor& query, const Tensor& key, const Tensor& value,
                   const Tensor* attn_mask = nullptr);

    Tensor Backward(const Tensor& grad_output) override;
    std::map<std::string, Tensor> GetParameters() override;
    void SetParameters(const std::map<std::string, Tensor>& params) override;
    std::string GetName() const override { return "MultiHeadAttention"; }

    // The keys' lengths for the next Forward only: each batch row's keys past
    // its length get no attention (PyTorch's key_padding_mask), added to the
    // scores as -infinity by a select, with a causal mask too (PyTorch's
    // is_causal with key_padding_mask); padded queries are computed as
    // torch's standard path does. The fused kernels
    // take the lengths where a provider serves them (CUDA, OpenCL); otherwise
    // such a Forward runs ArrayFire's masked path. Null: every key is real.
    void SetSequenceLengths(std::shared_ptr<const SequenceLengths> lengths) { key_lengths_ = std::move(lengths); }

    Tensor GetAttentionWeights() const { return cached_attn_weights_; }
    // Cross attention's key and value gradients of the last Backward. Empty after
    // self-attention (one tensor as query, key and value): the input gradient
    // Backward returned is the sum of all three.
    Tensor GetLastKeyGradient() const { return cached_grad_key_; }
    Tensor GetLastValueGradient() const { return cached_grad_value_; }
    // Lets go of the last Backward's gradients (GetParameters then gives them
    // empty) once their owner has used them; the next Backward makes new ones.
    void ReleaseGradients();

    // Rotary position embedding (RoFormer, arXiv:2104.09864; LLaMA/GPT-NeoX
    // half-split convention): Q and K of every head are rotated by
    // position * base^(-2i/head_dim) before the scores. Positions start at 0
    // for a full sequence. The incremental path uses absolute positions.
    // Full-width rotation requires an even head_dim.
    // fraction < 1 rotates only the first round_down_even(fraction * head_dim)
    // features of each head (partial RoPE, GPT-NeoX rotary_pct); the
    // frequencies then use that rotary width.
    void SetRotaryEmbedding(bool enabled, float base = 10000.0f, float fraction = 1.0f);
    bool UsesRotaryEmbedding() const { return rope_; }
    float GetRotaryBase() const { return rope_base_; }
    int RotaryDims() const { return rope_dims_; }

    // ALiBi (Press et al. 2022): adds slope_h * (key_pos - query_pos) to the
    // scores; slopes are the paper's geometric sequence (also for head counts
    // that are not a power of two). Intended for causal self-attention.
    void SetAlibi(bool enabled);
    bool UsesAlibi() const { return alibi_; }
    std::vector<float> AlibiSlopes() const;

    // Logit soft-capping (Gemma 2): scores = cap * tanh(scores / cap) before
    // masks and ALiBi. 0 disables.
    void SetLogitSoftcap(float cap);
    float GetLogitSoftcap() const { return logit_softcap_; }
    int GetNumKvHeads() const { return num_kv_heads_; }
    float GetDropout() const { return dropout_; }

    // Fused (FlashAttention-style) provider dispatch (tofix112 phase 5b).
    // Declare the standard causal mask (optionally windowed) or no mask.
    // A null attn_mask then uses this declaration on both execution routes.
    // Clear the declaration before using a custom mask. The fused kernel
    // builds its own mask without materializing scores, so GetAttentionWeights()
    // is empty after a fused pass.
    void DeclareStandardMask(bool causal, int sliding_window = 0);
    void ClearStandardMaskDeclaration() { fused_declared_ = false; }
    bool LastForwardUsedFusedAttention() const { return cached_fused_; }

    // KV-cached causal decoding (inference). Between Begin/EndIncremental,
    // Forward(q, k, v, mask) treats q as self-attention input for positions
    // [position_offset, +seq_len), ignores `mask`, appends this call's keys and
    // values to the cache and attends causally over the whole cache
    // (sliding_window > 0 limits it). position_offset 0 starts a new cache.
    void BeginIncremental(size_t position_offset, int sliding_window = 0);
    void EndIncremental() { incremental_ = false; }
    void ResetKvCache();
    size_t CachedPositions() const { return cache_positions_; }

    // QK normalization (OLMo 2 / Gemma 3 / Qwen3): each head's query and key
    // vectors are RMS-normalized over head_dim and scaled by learned gammas
    // (q_norm_gamma, k_norm_gamma: [head_dim], shared across heads, init 1)
    // after projection and before RoPE on either attention route.
    void SetQKNorm(bool enabled, float eps = 1e-5f);
    bool UsesQKNorm() const { return qk_norm_; }
    float GetQKNormEps() const { return qk_norm_eps_; }
    bool UsesBias() const { return use_bias_; }

    // Borrowed for read-only inspection while the layer is alive and idle.
    // Export never needs to snapshot gradients or copy the projection tables.
    struct Projection {
        const Tensor& weight;
        const Tensor* bias;
    };
    struct ProjectionViews {
        Projection query, key, value, output;
    };
    ProjectionViews Projections() const & {
        return {{W_q_, use_bias_ ? &b_q_ : nullptr}, {W_k_, use_bias_ ? &b_k_ : nullptr},
                {W_v_, use_bias_ ? &b_v_ : nullptr}, {W_o_, use_bias_ ? &b_o_ : nullptr}};
    }
    ProjectionViews Projections() const && = delete;

    int GetEmbedDim() const { return embed_dim_; }
    int GetNumHeads() const { return num_heads_; }
    int GetHeadDim() const { return head_dim_; }

private:
    int embed_dim_;
    int num_heads_;
    int head_dim_;
    float dropout_;
    bool use_bias_;
    float scale_;
    int num_kv_heads_ = 0;
    bool rope_ = false;
    float rope_base_ = 10000.0f;
    int rope_dims_ = 0;
    bool alibi_ = false;
    float logit_softcap_ = 0.0f;
    bool qk_norm_ = false;
    float qk_norm_eps_ = 1e-5f;
    Tensor q_norm_gamma_, k_norm_gamma_;
    Tensor grad_q_norm_gamma_, grad_k_norm_gamma_;

    Tensor W_q_, W_k_, W_v_, W_o_;
    Tensor b_q_, b_k_, b_v_, b_o_;
    Tensor grad_W_q_, grad_W_k_, grad_W_v_, grad_W_o_;
    Tensor grad_b_q_, grad_b_k_, grad_b_v_, grad_b_o_;
    Tensor cached_query_, cached_key_, cached_value_;
    Tensor cached_Q_, cached_K_, cached_V_;
    Tensor cached_attn_weights_;
    Tensor cached_context_;
    Tensor dropout_mask_;
    Tensor cached_grad_key_;
    Tensor cached_grad_value_;
    bool cached_self_attention_ = false;
    bool cached_attention_dropout_ = false;
    // SetSequenceLengths' lengths, and the ones the current Forward uses.
    std::shared_ptr<const SequenceLengths> key_lengths_;
    std::shared_ptr<const SequenceLengths> forward_key_lengths_;

    void InitializeWeights();
    // The module also rejects malformed input lists and incompatible
    // length metadata before it can enter the three-tensor Forward.
    friend class CrossAttentionModule;
    void ClearForwardState();
    Tensor ForwardArrayFire(const Tensor& query, const Tensor& key,
                            const Tensor& value, const Tensor* attn_mask);
    Tensor BackwardArrayFire(const Tensor& grad_output);
    Tensor ForwardIncrementalArrayFire(const Tensor& input);
    // Returns true and fills context_heads ([Sq, head_dim, B, heads]) when the
    // fused provider ran; q/k/v heads are post QK-norm/RoPE, k/v not expanded.
    // key_lengths (null: none) bounds each batch row's keys.
    bool TryFusedAttention(const void* qh, const void* kh, const void* vh, size_t batch, size_t sq,
                           size_t sk, size_t query_offset, bool causal, int window,
                           const SequenceLengths* key_lengths, void* context_heads);
    bool fused_declared_ = false;
    bool fused_causal_ = false;
    int fused_window_ = 0;
    // A provider failure keeps this layer on ArrayFire. Scope: this layer
    // object, from the failure until the object is destroyed (a decline does
    // not set it). A run builds its own model, so a new run starts on the
    // provider again; a model object used again (Run Test on the trained
    // model, training continued on it) keeps the latch. Not read under the
    // Fail provider policy: a Strict run stops at the failure instead.
    bool fused_disabled_ = false;
    bool fused_logged_ = false;
    bool cached_fused_ = false;
    Tensor cached_fused_q_, cached_fused_k_, cached_fused_v_, cached_fused_o_, cached_fused_lse_;
    Tensor cached_fused_lengths_;           // the keys' lengths (Float32 [B]) the fused backward reads
    bool cached_fused_has_lengths_ = false;
    Tensor fused_slopes_;
    uint64_t fused_dropout_seed_ = 0;  // seed of the last fused training forward (backward reuses it)
    bool incremental_ = false;
    size_t incremental_offset_ = 0;
    int incremental_window_ = 0;
    size_t cache_positions_ = 0;
    Tensor cache_k_, cache_v_;  // [positions, head_dim, batch, num_kv_heads], after QK-norm and RoPE
};

} // namespace cyxwiz
