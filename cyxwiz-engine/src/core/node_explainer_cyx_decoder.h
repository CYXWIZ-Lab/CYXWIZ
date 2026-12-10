#pragma once

// The Cyx Transformer Decoder's "How it works" (TOFIX249, first upgrade):
// one block run Repeat times with one set of weights W. Training shows each
// pass, the gradients of every pass summed into W and one update; Generating
// shows one key/value cache per pass. A stack of Repeat separate blocks is
// drawn beside it for reference. Mock approved 2026-12-06.

#include "node_explainer.h"

#include <map>
#include <string>
#include <vector>

namespace cyxwiz::node_explainer {

// The settings that change the explanation or the weight count. Missing or
// unreadable values take the node's registry defaults.
struct CyxDecoderSettings {
    int repeat = 1;
    std::string step_signal = "none";  // none | step_embedding | input_injection
    int d_model = 512;
    int num_heads = 8;
    int num_kv_heads = 0;              // 0 = num_heads
    int dim_feedforward = 2048;
    bool rms_norm = false;             // norm_type rms_norm
    bool gated_ffn = false;            // ffn_type gated
    bool ffn_bias = true;
    bool attention_bias = true;
    bool qk_norm = false;
    bool parallel = false;             // block_layout parallel
    bool sandwich_norm = false;
};

CyxDecoderSettings ReadCyxDecoderSettings(const std::map<std::string, std::string>& parameters);

// Learnable weights of one decoder-only block with these settings (what the
// Engine's TransformerDecoderLayer holds without its cross-attention), and
// the step embedding's (Repeat x d_model when step_signal is step_embedding).
long long CyxBlockWeights(const CyxDecoderSettings& settings);
long long CyxStepEmbeddingWeights(const CyxDecoderSettings& settings);

// The step signal that applies: Repeat 1 has none.
std::string EffectiveStepSignal(const CyxDecoderSettings& settings);

struct CyxDecoderExplainer {
    CyxDecoderSettings settings;
    std::string signal;                 // the effective step signal
    bool example = false;               // no node yet: an example's settings
    std::string context;                // the line above the tabs
    std::vector<Step> steps;
    std::vector<Fact> facts;
    long long block_weights = 0;
    long long step_weights = 0;
    long long stack_weights = 0;        // Repeat separate blocks
    std::string credit;
};

// `parameters`: the node's values over its defaults. `example`: a hover in
// the node browser (no node): Repeat 4 with step_embedding over `parameters`.
CyxDecoderExplainer BuildCyxDecoderExplainer(const std::map<std::string, std::string>& parameters,
                                             Mode mode, bool example);

// "442,848"
std::string FormatExplainerCount(long long value);

}  // namespace cyxwiz::node_explainer
