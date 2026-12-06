#include "node_explainer_cyx_decoder.h"

#include <algorithm>
#include <cstdlib>

namespace cyxwiz::node_explainer {

namespace {

const std::string* Find(const std::map<std::string, std::string>& parameters, const char* key) {
    const auto it = parameters.find(key);
    return it == parameters.end() || it->second.empty() ? nullptr : &it->second;
}

int IntOr(const std::map<std::string, std::string>& parameters, const char* key, int fallback) {
    const std::string* text = Find(parameters, key);
    if (!text) return fallback;
    char* end = nullptr;
    const long value = std::strtol(text->c_str(), &end, 10);
    if (end == text->c_str() || *end != '\0') return fallback;
    return static_cast<int>(value);
}

bool BoolOr(const std::map<std::string, std::string>& parameters, const char* key, bool fallback) {
    const std::string* text = Find(parameters, key);
    if (!text) return fallback;
    if (*text == "true" || *text == "1") return true;
    if (*text == "false" || *text == "0") return false;
    return fallback;
}

std::string TextOr(const std::map<std::string, std::string>& parameters, const char* key, const char* fallback) {
    const std::string* text = Find(parameters, key);
    return text ? *text : std::string(fallback);
}

std::string Plural(int n, const char* one, const char* many) {
    return std::to_string(n) + " " + (n == 1 ? one : many);
}

}  // namespace

std::string FormatExplainerCount(long long value) {
    const bool negative = value < 0;
    std::string digits = std::to_string(negative ? -value : value);
    for (int i = static_cast<int>(digits.size()) - 3; i > 0; i -= 3) digits.insert(static_cast<size_t>(i), ",");
    return negative ? "-" + digits : digits;
}

CyxDecoderSettings ReadCyxDecoderSettings(const std::map<std::string, std::string>& parameters) {
    CyxDecoderSettings s;
    s.repeat = std::clamp(IntOr(parameters, "repeat", s.repeat), 1, 64);
    s.step_signal = TextOr(parameters, "step_signal", "none");
    if (s.step_signal != "step_embedding" && s.step_signal != "input_injection") s.step_signal = "none";
    s.d_model = std::max(1, IntOr(parameters, "d_model", s.d_model));
    s.num_heads = std::max(1, IntOr(parameters, "num_heads", s.num_heads));
    s.num_kv_heads = std::max(0, IntOr(parameters, "num_kv_heads", s.num_kv_heads));
    s.dim_feedforward = std::max(1, IntOr(parameters, "dim_feedforward", s.dim_feedforward));
    s.rms_norm = TextOr(parameters, "norm_type", "layer_norm") == "rms_norm";
    s.gated_ffn = TextOr(parameters, "ffn_type", "mlp") == "gated";
    s.ffn_bias = BoolOr(parameters, "ffn_bias", s.ffn_bias);
    s.attention_bias = BoolOr(parameters, "attention_bias", s.attention_bias);
    s.qk_norm = BoolOr(parameters, "qk_norm", s.qk_norm);
    s.parallel = TextOr(parameters, "block_layout", "sequential") == "parallel";
    s.sandwich_norm = BoolOr(parameters, "sandwich_norm", s.sandwich_norm);
    return s;
}

long long CyxBlockWeights(const CyxDecoderSettings& s) {
    const long long d = s.d_model;
    const long long f = s.dim_feedforward;
    const long long head = d / s.num_heads;
    const long long kv = static_cast<long long>(s.num_kv_heads > 0 ? s.num_kv_heads : s.num_heads) * head;
    // Self-attention: queries and output d x d, keys and values d x kv
    // (grouped-query attention shrinks them); per-head RMS scales for queries
    // and keys with QK-norm.
    long long weights = 2 * d * d + 2 * d * kv;
    if (s.attention_bias) weights += 2 * d + 2 * kv;
    if (s.qk_norm) weights += 2 * head;
    // Feed-forward: up and down, plus the gate when gated.
    weights += 2 * d * f + (s.gated_ffn ? d * f : 0);
    if (s.ffn_bias) weights += f + d + (s.gated_ffn ? f : 0);
    // Norms: before attention and before the feed-forward (a parallel block
    // shares one), two more with sandwich norm. LayerNorm has a scale and a
    // shift, RMSNorm a scale.
    const long long norms = (s.parallel ? 1 : 2) + (s.sandwich_norm ? 2 : 0);
    weights += norms * (s.rms_norm ? d : 2 * d);
    return weights;
}

std::string EffectiveStepSignal(const CyxDecoderSettings& settings) {
    return settings.repeat > 1 ? settings.step_signal : std::string("none");
}

long long CyxStepEmbeddingWeights(const CyxDecoderSettings& settings) {
    return EffectiveStepSignal(settings) == "step_embedding"
               ? static_cast<long long>(settings.repeat) * settings.d_model
               : 0;
}

CyxDecoderExplainer BuildCyxDecoderExplainer(const std::map<std::string, std::string>& parameters,
                                             Mode mode, bool example) {
    std::map<std::string, std::string> values = parameters;
    if (example) {
        values["repeat"] = "4";
        values["step_signal"] = "step_embedding";
    }
    CyxDecoderExplainer out;
    out.example = example;
    out.settings = ReadCyxDecoderSettings(values);
    const CyxDecoderSettings& s = out.settings;
    const int n = s.repeat;
    const std::string n_text = std::to_string(n);
    out.signal = EffectiveStepSignal(s);
    out.block_weights = CyxBlockWeights(s);
    out.step_weights = CyxStepEmbeddingWeights(s);
    out.stack_weights = out.block_weights * n;

    if (example) {
        out.context = "Example: Repeat 4, step_embedding. Place the node to see its own settings.";
    } else if (n == 1) {
        out.context = "This node: Repeat 1 (exactly a Transformer Decoder)";
    } else {
        out.context = "This node: Repeat " + n_text + ", Step Signal " + out.signal;
    }

    auto add = [&out](StepKind kind, int pass, std::string title, std::string text) {
        out.steps.push_back(Step{kind, pass, std::move(title), std::move(text)});
    };
    add(StepKind::Input, 0, "Input",
        "x enters the node: [batch, sequence, " + std::to_string(s.d_model) + "].");

    if (mode == Mode::Training) {
        for (int k = 1; k <= n; ++k) {
            const std::string pass = "Pass " + std::to_string(k) + " of " + n_text + ".";
            if (out.signal == "step_embedding") {
                add(StepKind::Signal, k, pass,
                    "The step embedding adds e" + std::to_string(k) + ", a learned vector for pass " +
                        std::to_string(k) + ", so the block knows which pass this is.");
            } else if (out.signal == "input_injection" && k > 1) {
                add(StepKind::Signal, k, pass, "Input injection adds the node's input x again before this pass.");
            }
            if (n == 1) {
                add(StepKind::Pass, k, "One pass.", "With Repeat 1 this is exactly a Transformer Decoder.");
            } else {
                add(StepKind::Pass, k, pass,
                    std::string("The same block runs with the same weights W.") +
                        (out.signal == "none" ? " Nothing tells the passes apart (Step Signal none)." : "") +
                        " In the stack, block " + std::to_string(k) + " uses its own weights W" +
                        std::to_string(k) + ".");
            }
        }
        add(StepKind::Output, 0, "Output",
            "leaves after " + Plural(n, "pass", "passes") + ": the depth of " + Plural(n, "block", "blocks") + ".");
        for (int k = n; k >= 1; --k) {
            if (n == 1) {
                add(StepKind::Gradient, k, "Backward.", "The gradient goes into W, as in a Transformer Decoder.");
            } else {
                add(StepKind::Gradient, k, "Backward, pass " + std::to_string(k) + ".",
                    "Its gradient is added into the one set of weights W (" + std::to_string(n - k + 1) + " of " +
                        n_text + " added). The stack gives block " + std::to_string(k) + " its own gradient.");
            }
        }
        if (n == 1) {
            add(StepKind::Update, 0, "Update.", "The optimizer changes W once.");
        } else {
            add(StepKind::Update, 0, "Update.",
                "The optimizer changes W once, with the sum of all " + n_text +
                    " passes' gradients. The stack updates " + n_text + " separate sets of weights.");
        }
    } else {
        for (int k = 1; k <= n; ++k) {
            const std::string pass = "New token, pass " + std::to_string(k) + " of " + n_text + ".";
            if (out.signal == "step_embedding" || (out.signal == "input_injection" && k > 1)) {
                add(StepKind::Signal, k, pass, "The step signal is added as in training.");
            }
            add(StepKind::Cache, k, pass,
                "Pass " + std::to_string(k) + " reads and extends its own key/value cache (cache " +
                    std::to_string(k) + "): one entry per token so far.");
        }
        if (n == 1) {
            add(StepKind::Output, 0, "Next token", "comes out; one cache, as a Transformer Decoder.");
        } else {
            add(StepKind::Output, 0, "Next token",
                "comes out. " + n_text + " passes keep " + n_text + " caches: the cache memory of a " + n_text +
                    "-block stack, the weights of one block.");
        }
    }

    out.facts.push_back({"Weights", FormatExplainerCount(out.block_weights + out.step_weights)});
    if (out.step_weights > 0) out.facts.push_back({"of which step embedding", FormatExplainerCount(out.step_weights)});
    out.facts.push_back({"Compute", Plural(n, "block pass", "block passes")});
    if (n > 1) {
        out.facts.push_back({"A " + n_text + "-block stack", FormatExplainerCount(out.stack_weights) + " weights"});
    }
    out.facts.push_back({"Generation caches", n_text + (n == 1 ? ", one" : ", one per pass")});
    out.credit = "Looping one block is published work (Universal Transformer, ALBERT); this shows how this node does it.";
    return out;
}

}  // namespace cyxwiz::node_explainer
