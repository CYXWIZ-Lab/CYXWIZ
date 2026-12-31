#pragma once
#include "transformer_configuration_policy.h"
#include <cyxwiz/sequential.h>
#include <stdexcept>

namespace cyxwiz {
// Engine policy strings -> backend block options (tofix112). The policy has
// already validated every value; an unknown value here is a programming error.
inline cyxwiz::TransformerBlockOptions ToTransformerBlockOptions(const cyxwiz::TransformerConfiguration& c) {
    cyxwiz::TransformerBlockOptions options;
    options.norm_type = c.norm_type == "rms_norm" ? cyxwiz::TransformerNormType::RMSNorm
                                                  : cyxwiz::TransformerNormType::LayerNorm;
    options.norm_eps = c.norm_eps;
    options.ffn_type = c.ffn_type == "gated" ? cyxwiz::TransformerFeedForwardType::Gated
                                             : cyxwiz::TransformerFeedForwardType::Mlp;
    options.ffn_bias = c.ffn_bias;
    if (!cyxwiz::TransformerFfnActivationFromName(c.ffn_activation, options.ffn_activation)) {
        throw std::runtime_error("TransformerDecoder ffn_activation '" + c.ffn_activation + "' is not mapped");
    }
    options.position_encoding = c.position_encoding == "rope" ? cyxwiz::TransformerPositionEncoding::Rope
                                                              : cyxwiz::TransformerPositionEncoding::External;
    options.rope_base = c.rope_base;
    if (c.position_encoding == "alibi") options.position_encoding = cyxwiz::TransformerPositionEncoding::Alibi;
    options.attention_bias = c.attention_bias;
    options.qk_norm = c.qk_norm;
    options.rope_fraction = c.rope_fraction;
    options.block_layout = c.block_layout == "parallel" ? cyxwiz::TransformerBlockLayout::Parallel
                                                        : cyxwiz::TransformerBlockLayout::Sequential;
    options.sandwich_norm = c.sandwich_norm;
    options.residual_init_scale = c.residual_init_scale;
    options.attn_logit_softcap = c.attn_logit_softcap;
    options.sliding_window = static_cast<int>(c.sliding_window);
    options.num_kv_heads = static_cast<int>(c.num_kv_heads);
    // Cyx Transformer Decoder (TOFIX124); the classic node leaves these at 1 / none.
    options.repeat = static_cast<int>(c.repeat);
    if (!cyxwiz::TransformerStepSignalFromName(c.step_signal, options.step_signal)) {
        throw std::runtime_error("CyxTransformerDecoder step_signal '" + c.step_signal + "' is not mapped");
    }
    return options;
}

// MultiHeadAttention node options (tofix112), validated by the policy.
inline cyxwiz::MultiHeadAttentionOptions ToMultiHeadAttentionOptions(const cyxwiz::TransformerConfiguration& c) {
    cyxwiz::MultiHeadAttentionOptions options;
    options.causal = c.causal;
    options.sliding_window = static_cast<int>(c.sliding_window);
    options.num_kv_heads = static_cast<int>(c.num_kv_heads);
    options.qk_norm = c.qk_norm;
    options.rope = c.position_encoding == "rope";
    options.rope_base = c.rope_base;
    options.rope_fraction = c.rope_fraction;
    options.alibi = c.position_encoding == "alibi";
    options.logit_softcap = c.attn_logit_softcap;
    return options;
}
} // namespace cyxwiz
