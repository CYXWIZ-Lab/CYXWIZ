// SPDX-License-Identifier: Apache-2.0
// Part of the CyxWiz plugin SDK (see cmake/sdk/NOTICE).
#pragma once

#include "cyxwiz/api_export.h"
#include "cyxwiz/activation.h"
#include "cyxwiz/layers/attention.h"
#include "cyxwiz/layers/dense.h"
#include "cyxwiz/layers/dropout.h"
#include "cyxwiz/layers/layer_base.h"
#include "cyxwiz/layers/normalization.h"
#include "cyxwiz/tensor.h"

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace cyxwiz {

// Encoder/decoder constructors reject invalid dimensions or dropout before
// weight initialization. Width must be divisible by a positive head count.
class CYXWIZ_API TransformerEncoderLayer : public Layer {
public:
    TransformerEncoderLayer(int d_model, int nhead, int dim_feedforward = 2048,
                            float dropout = 0.1f, bool norm_first = false);
    // Explicit FFN hidden dropout; legacy construction keeps this at zero.
    TransformerEncoderLayer(int d_model, int nhead, int dim_feedforward,
                            float dropout, bool norm_first, float ffn_dropout);

    Tensor Forward(const Tensor& input) override;
    Tensor Forward(const Tensor& input, const Tensor* src_mask);
    // The keys' lengths for the next Forward's self-attention only (PyTorch's
    // src_key_padding_mask; TOFIX242 2.5g). Null: every key is real.
    void SetSequenceLengths(std::shared_ptr<const SequenceLengths> lengths) {
        self_attn_->SetSequenceLengths(std::move(lengths));
    }

    Tensor Backward(const Tensor& grad_output) override;
    std::map<std::string, Tensor> GetParameters() override;
    void SetParameters(const std::map<std::string, Tensor>& params) override;
    std::string GetName() const override { return "TransformerEncoderLayer"; }
    // Lets go of the last Backward's gradients (GetParameters then gives them
    // empty) once their owner has used them; the next Backward makes new ones.
    void ReleaseGradients();
    const MultiHeadAttentionLayer& GetSelfAttention() const { return *self_attn_; }
    // Borrow the inference layers without copying training gradients.
    struct BlockViews {
        const LayerNormLayer& norm1;
        const LayerNormLayer& norm2;
        const DenseLayer& linear1;
        const DenseLayer& linear2;
        int hidden_width;
        bool norm_first;
    };
    BlockViews Block() const & {
        return {*norm1_, *norm2_, *linear1_, *linear2_, dim_feedforward_, norm_first_};
    }
    BlockViews Block() const && = delete;
    float GetFeedForwardDropout() const { return ffn_dropout_->GetProbability(); }

    void SetTraining(bool training) override;

private:
    int d_model_;
    int nhead_;
    int dim_feedforward_;
    float dropout_;
    bool norm_first_;

    std::unique_ptr<MultiHeadAttentionLayer> self_attn_;
    std::unique_ptr<LayerNormLayer> norm1_;
    std::unique_ptr<LayerNormLayer> norm2_;
    std::unique_ptr<DenseLayer> linear1_;
    std::unique_ptr<DenseLayer> linear2_;
    std::unique_ptr<DropoutLayer> ffn_dropout_;
    std::unique_ptr<DropoutLayer> dropout1_;
    std::unique_ptr<DropoutLayer> dropout2_;

    Tensor cached_ffn_mid_;
};

// Block choices beyond the classic layout (tofix112). Defaults reproduce the
// original decoder exactly: LayerNorm, Dense -> ReLU -> Dense, biases on.
enum class TransformerNormType { LayerNorm, RMSNorm };
// External: positions come from outside the block (e.g. a PositionalEncoding
// node). Rope: rotary position embedding inside self-attention. Alibi: linear
// distance bias on the self-attention scores (no position input at all).
enum class TransformerPositionEncoding { External, Rope, Alibi };
// Sequential: x + attn, then + ffn. Parallel (GPT-J, PaLM; pre-norm only):
// y = x + attn(norm1(x)) + ffn(norm1(x)); norm2 is unused.
enum class TransformerBlockLayout { Sequential, Parallel };
enum class TransformerFeedForwardType {
    Mlp,    // down(act(up(x)))
    Gated   // down(act(gate(x)) * up(x)): sigmoid=GLU, ReLU=ReGLU, GELU=GEGLU, SiLU=SwiGLU
};
// What tells a repeated block (repeat > 1) which pass it is on (TOFIX124):
// None: x_{k+1} = block(x_k).
// StepEmbedding: a learned [repeat, d_model] table, zero at start; row k is
//   added before pass k.
// InputInjection: the block's own input is added again before passes 2..repeat
//   (no parameters).
enum class TransformerStepSignal { None, StepEmbedding, InputInjection };
// Largest repeat a block accepts.
inline constexpr int kTransformerMaxRepeat = 64;

struct CYXWIZ_API TransformerBlockOptions {
    TransformerNormType norm_type = TransformerNormType::LayerNorm;
    float norm_eps = 1e-5f;
    TransformerFeedForwardType ffn_type = TransformerFeedForwardType::Mlp;
    ActivationType ffn_activation = ActivationType::ReLU;
    bool ffn_bias = true;
    TransformerPositionEncoding position_encoding = TransformerPositionEncoding::External;
    float rope_base = 10000.0f;
    // Bias vectors in the attention Q/K/V/output projections (LLaMA: off).
    bool attention_bias = true;
    // Per-head RMSNorm of queries and keys before the scores (OLMo 2, Gemma 3,
    // Qwen3); uses norm_eps; applies to self-attention.
    bool qk_norm = false;
    // Fraction of each head's features RoPE rotates (partial RoPE, GPT-NeoX).
    float rope_fraction = 1.0f;
    TransformerBlockLayout block_layout = TransformerBlockLayout::Sequential;
    // Sandwich norm (Gemma 2/3; pre-norm only): x + post_norm(sublayer(norm(x))).
    bool sandwich_norm = false;
    // Multiplies the initial weights of the residual output projections
    // (attention W_o, FFN down) - GPT-2 uses 1/sqrt(2 * num_blocks).
    float residual_init_scale = 1.0f;
    // Self-attention logit soft-cap (Gemma 2); 0 disables.
    float attn_logit_softcap = 0.0f;
    // Each position attends to at most this many most recent positions
    // including itself (Mistral); 0 = full causal attention.
    int sliding_window = 0;
    // Key/value heads for grouped-query attention; 0 = num_heads (standard).
    int num_kv_heads = 0;
    // Looped block (Cyx Transformer Decoder, TOFIX124): apply the block this
    // many times with one set of weights; 1 = one pass. Decoder-only path.
    int repeat = 1;
    // Needs repeat > 1.
    TransformerStepSignal step_signal = TransformerStepSignal::None;

    bool IsClassic() const {
        return norm_type == TransformerNormType::LayerNorm && norm_eps == 1e-5f &&
               ffn_type == TransformerFeedForwardType::Mlp &&
               ffn_activation == ActivationType::ReLU && ffn_bias &&
               position_encoding == TransformerPositionEncoding::External &&
               attention_bias && !qk_norm && rope_fraction == 1.0f &&
               block_layout == TransformerBlockLayout::Sequential && !sandwich_norm &&
               residual_init_scale == 1.0f && attn_logit_softcap == 0.0f &&
               sliding_window == 0 && num_kv_heads == 0 &&
               repeat == 1 && step_signal == TransformerStepSignal::None;
    }
};

// Step signal names shared by the Engine, pycyxwiz and exports: none,
// step_embedding, input_injection. FromName returns false for others.
CYXWIZ_API bool TransformerStepSignalFromName(const std::string& name, TransformerStepSignal& out);
CYXWIZ_API const char* TransformerStepSignalName(TransformerStepSignal signal);

// Feed-forward activation names shared by the Engine, pycyxwiz and exports:
// relu, gelu (tanh approximation), gelu_exact (erf), silu, mish, elu, selu,
// leaky_relu, sigmoid, tanh, hardswish, squared_relu. Returns false for others.
CYXWIZ_API bool TransformerFfnActivationFromName(const std::string& name, ActivationType& out);

class CYXWIZ_API TransformerDecoderLayer : public Layer {
public:
    // Decoder-only use (no encoder memory): drop the cross-attention and its
    // norm (TOFIX112). Called after construction, so seeded initialization of
    // the other weights is unchanged. Afterwards they are not parameters, not
    // trained and not saved; loading ignores their keys from older models;
    // Forward with memory throws.
    void DisableCrossAttention();
    bool HasCrossAttention() const { return cross_attn_ != nullptr; }
    TransformerDecoderLayer(int d_model, int nhead, int dim_feedforward = 2048,
                            float dropout = 0.1f, bool norm_first = false);
    // Explicit FFN hidden dropout; legacy construction keeps this at zero.
    TransformerDecoderLayer(int d_model, int nhead, int dim_feedforward,
                            float dropout, bool norm_first, float ffn_dropout);
    // Configurable block: normalization type, FFN type/activation and FFN bias.
    TransformerDecoderLayer(int d_model, int nhead, int dim_feedforward,
                            float dropout, bool norm_first, float ffn_dropout,
                            const TransformerBlockOptions& options);
    const TransformerBlockOptions& GetBlockOptions() const { return options_; }

    Tensor Forward(const Tensor& input) override;
    Tensor Forward(const Tensor& tgt, const Tensor& memory,
                   const Tensor* tgt_mask = nullptr,
                   const Tensor* memory_mask = nullptr);

    Tensor Backward(const Tensor& grad_output) override;
    std::map<std::string, Tensor> GetParameters() override;
    void SetParameters(const std::map<std::string, Tensor>& params) override;
    std::string GetName() const override { return "TransformerDecoderLayer"; }
    // Lets go of the last Backward's gradients (GetParameters then gives them
    // empty) once their owner has used them; the next Backward makes new ones.
    // The zero gradients of a cross attention the last Forward did not run stay:
    // that Forward's Backward does not make them.
    void ReleaseGradients();
    const MultiHeadAttentionLayer& GetSelfAttention() const { return *self_attn_; }
    float GetFeedForwardDropout() const { return ffn_dropout_->GetProbability(); }

    void SetTraining(bool training) override;

    // KV-cached decoding of positions [position_offset, +seq_len) through the
    // self-attention cache (decoder-only path, inference).
    Tensor ForwardIncremental(const Tensor& input, size_t position_offset);
    void ResetIncrementalState();

    static Tensor GenerateCausalMask(int size);
    // Causal mask that also hides keys `window` or more positions back.
    static Tensor GenerateCausalMask(int size, int window);
    Tensor GetLastMemoryGradient() const;

private:
    int d_model_;
    int nhead_;
    int dim_feedforward_;
    float dropout_;
    bool norm_first_;

    TransformerBlockOptions options_;
    std::unique_ptr<MultiHeadAttentionLayer> self_attn_;
    std::unique_ptr<MultiHeadAttentionLayer> cross_attn_;
    std::unique_ptr<Layer> norm1_;
    std::unique_ptr<Layer> norm2_;
    std::unique_ptr<Layer> norm3_;
    std::unique_ptr<Layer> post_attn_norm_;  // sandwich_norm only
    std::unique_ptr<Layer> post_ffn_norm_;   // sandwich_norm only
    std::unique_ptr<DenseLayer> linear1_;   // up projection
    std::unique_ptr<DenseLayer> linear2_;   // down projection
    std::unique_ptr<DenseLayer> ffn_gate_;  // gate projection (gated FFN only)
    std::unique_ptr<Activation> ffn_activation_;  // null: classic ReLU path
    std::unique_ptr<DropoutLayer> ffn_dropout_;
    std::unique_ptr<DropoutLayer> dropout1_;
    std::unique_ptr<DropoutLayer> dropout2_;
    std::unique_ptr<DropoutLayer> dropout3_;

    Tensor cached_ffn_mid_;       // activation input (MLP) / gate pre-activation (gated)
    Tensor cached_ffn_up_;        // gated: up projection output
    Tensor cached_ffn_gate_act_;  // gated: act(gate) output
    bool cached_has_cross_attention_ = false;

    std::unique_ptr<Layer> MakeNorm() const;
    Tensor FeedForward(const Tensor& flat_input);          // [rows, d_model] -> [rows, d_model]
    Tensor FeedForwardBackward(const Tensor& grad_flat);   // inverse of FeedForward
    Tensor SequenceFeedForward(const Tensor& input);       // [B,S,d] -> [B,S,d] incl. dropout3
    Tensor SequenceFeedForwardBackward(const Tensor& grad);
    bool UsesModernPreNormPath() const {
        return norm_first_ && (options_.block_layout == TransformerBlockLayout::Parallel || options_.sandwich_norm);
    }
    Tensor ForwardModernPreNorm(const Tensor& input, const Tensor& mask);
    Tensor BackwardModernPreNorm(const Tensor& grad_output);

    // Looped block (options_.repeat > 1, TOFIX124). Pass 1 runs this object's
    // own sub-layers; passes 2..repeat run replicas built with the same
    // options and repeat 1, each with its own caches, dropout masks and KV
    // cache. Every SetParameters is pushed to the replicas, so all passes use
    // one set of weights; Backward sums the parameter gradients of all passes.
    std::vector<std::unique_ptr<TransformerDecoderLayer>> replicas_;
    Tensor step_embedding_;                          // [repeat, d_model]
    Tensor grad_step_embedding_;
    std::map<std::string, Tensor> loop_gradients_;   // grad_* keys, summed over passes
    void ReleaseBlockGradients();                    // one pass's, once they are in the sum
    bool IsLooped() const { return !replicas_.empty(); }
    Tensor ForwardBlock(const Tensor& input);        // one pass (decoder-only)
    Tensor BackwardBlock(const Tensor& grad_output);
    Tensor ForwardIncrementalBlock(const Tensor& input, size_t position_offset);
    std::map<std::string, Tensor> GetBlockParameters();
    void SetBlockParameters(const std::map<std::string, Tensor>& params);
    void PushToReplicas(const std::map<std::string, Tensor>& params);
    Tensor AddStepSignal(const Tensor& x, const Tensor& block_input, size_t pass);
};

} // namespace cyxwiz
