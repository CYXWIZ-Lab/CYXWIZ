#pragma once
#include "studio_model_presentation.h"
#include "transformer_configuration_policy.h"
#include "recurrent_configuration_policy.h"

namespace cyxwiz::studio_model {
inline std::string Setting(const Stage& s, const char* key, const char* fallback = "") {
    const auto it = s.params.find(key);
    return it == s.params.end() || it->second.empty() ? fallback : it->second;
}

// Internal vertices describe the configured forward pass. Their local indices
// are meaningful only in this diagram and must never be sent to NodeEditor.
inline void ExplainBlock(Stage& owner) {
    owner.inside.reset();
    owner.help.clear();
    using T = gui::NodeType;
    using std::to_string;
    const auto type = owner.type;
    const bool decoder = gui::IsDecoderBlockNode(type);
    const bool recurrent = type == T::LSTM || type == T::GRU || type == T::RNN;
    if (!decoder && type != T::TransformerEncoder && type != T::MultiHeadAttention &&
        !recurrent && type != T::SqueezeExcitation) return;
    auto d = std::make_shared<Diagram>();
    d->explanation = true;
    auto op = [&](std::string name, std::string detail, std::initializer_list<int> sources,
                  Glyph glyph = Glyph::Activation, std::string help = {}) {
        const int id = static_cast<int>(d->stages.size());
        Stage s{id, glyph, std::move(name), std::move(detail)};
        if (help.empty()) help = "A configured step within this layer. Follow From and To to trace the data.";
        s.help = std::move(help);
        d->stages.push_back(std::move(s));
        for (int src : sources) d->edges.push_back({src, id});
        return id;
    };
    int x = op("Input", "x", {}, Glyph::Input);
    int result = x;
    if (recurrent) {
        const auto bi = Setting(owner, "bidirectional");
        d->description = "One time step / " + Setting(owner, "num_layers", "1") + " layer(s) / " +
            Setting(owner, "hidden_size", "128") + " hidden units" +
            (bi == "true" || bi == "1" ? " / bidirectional" : "");
        int h = op("Previous h", "h(t-1)", {}, Glyph::Input);
        auto gate = [&](const char* name) { return op(name, "sigmoid", {x,h}); };
        if (type == T::LSTM) {
            int c = op("Previous c", "c(t-1)", {}, Glyph::Input);
            int keep = op("Retain", "f * c(t-1)", {gate("Forget gate"),c});
            int write = op("Write", "i * g", {gate("Input gate"),op("Candidate","tanh",{x,h})});
            int cell = op("Cell state", "c(t)", {keep,write}, Glyph::Dense);
            result = op("Hidden state", "o * tanh(c)", {op("Tanh","cell",{cell}),gate("Output gate")});
        } else if (type == T::GRU) {
            int reset = gate("Reset gate"), update = gate("Update gate");
            int candidate = op("Candidate", "tanh", {x,h,reset}, Glyph::Dense);
            result = op("Interpolate", "(1-z)g + zh", {candidate,update,h});
        } else {
            result = op("Hidden state", RnnNonlinearity(owner.params), {x,h});
        }
    } else if (type == T::SqueezeExcitation) {
        const bool exact = Setting(owner,"width_mode") == "exact";
        int a = op("Mean","spatial axes",{x});
        a = op("Reduce", exact ? Setting(owner,"squeeze_channels","8") :
               "C / " + Setting(owner,"reduction","16"), {a}, Glyph::Dense);
        a = op(Setting(owner,"inner_activation","relu"), "activation", {a});
        a = op("Restore", "channels", {a}, Glyph::Dense);
        a = op(Setting(owner,"gate","sigmoid"), "gate", {a});
        result = op("Scale", "x * gate", {x,a});
        d->description = "Reweight features using a gate for each channel.";
    } else {
        TransformerConfiguration c;
        if (auto error = ResolveTransformerConfiguration(type,owner.params,c)) {
            owner.help = *error;
            return;
        }
        const bool block = type != T::MultiHeadAttention;
        const bool causal = decoder || c.causal;
        const bool parallel = c.block_layout == "parallel";
        const auto width = to_string(c.model_width), inner = to_string(c.feedforward_width);
        const auto size = to_string(c.model_width / c.num_heads);
        const auto heads = to_string(c.num_heads), kv = to_string(c.num_kv_heads ? c.num_kv_heads : c.num_heads);
        d->description = std::string(causal ? "Causal self-attention" : "Self-attention") +
            " / " + heads + " heads / " + size + " per head";
        if (c.repeat > 1) {
            d->description += " / one of " + to_string(c.repeat) + " shared passes / " + c.step_signal;
            if (c.step_signal != "none") x = op("Step signal",c.step_signal,{x},Glyph::Transformer);
        }
        auto norm = [&](int input) {
            return op(c.norm_type == "rms_norm" ? "RMSNorm" : "LayerNorm",width,{input},Glyph::Transformer);
        };
        auto dropout = [&](int input,float rate) {
            return rate > 0 ? op("Dropout",to_string(int(std::round(100*rate)))+"% training",{input}) : input;
        };
        const int base = block && c.norm_first ? norm(x) : x;
        auto projection = [&](const char* name, const std::string& count, const char* meaning) {
            return op(name,count+" x "+size,{base},Glyph::Dense,meaning);
        };
        int q = projection("Query",heads,"What each token looks for.");
        int k = projection("Key",kv,"What each token can match.");
        int v = projection("Value",kv,"Information carried by each token.");
        if (c.qk_norm) {
            q = op("Normalize Q","RMSNorm",{q},Glyph::Transformer);
            k = op("Normalize K","RMSNorm",{k},Glyph::Transformer);
        }
        if (c.position_encoding == "rope") {
            q = op("Rotate Q","RoPE",{q},Glyph::Activation,"Rotate query pairs according to token position.");
            k = op("Rotate K","RoPE",{k},Glyph::Activation,"Rotate key pairs so scores reflect relative position.");
        }
        int a = op("Scores","QK^T / sqrt("+size+")",{q,k},Glyph::Activation,"Compare queries with keys and scale by the square root of the head width.");
        if (c.attn_logit_softcap > 0) a = op("Soft cap","scores",{a});
        if (c.position_encoding == "alibi") a = op("ALiBi","position bias",{a});
        if (causal) a = op("Causal mask", c.sliding_window ? "window "+to_string(c.sliding_window) : "past only",
                           {a},Glyph::Transformer,"Exclude future tokens from the attention weights.");
        a = op("Softmax","attention",{a},Glyph::Activation,"Convert allowed scores into weights that sum to one.");
        a = dropout(a,c.dropout);
        a = op("Mix values","weights x V",{a,v});
        a = op("Join heads",heads+" heads",{a},Glyph::Dense);
        a = op("Project","width "+width,{a},Glyph::Dense);
        result = a;
        if (block) {
            auto tail = [&](int id) { return dropout(c.sandwich_norm ? norm(id) : id,c.dropout); };
            auto add = [&](int u,int w) {
                const int sum = op("Add","residual",{u,w});
                return c.norm_first ? sum : norm(sum);
            };
            a = tail(a);
            const int skip = parallel ? x : add(a,x);
            if (!parallel) d->second_row = static_cast<int>(d->stages.size());
            const int start = parallel ? base : c.norm_first ? norm(skip) : skip;
            const auto act = decoder ? c.ffn_activation : "ReLU";
            int b = op(c.ffn_type == "gated" ? "Up projection" : "Dense",width+" > "+inner,{start},Glyph::Dense);
            if (c.ffn_type == "gated") {
                const int gate = op("Gate",act,{start});
                b = op("Multiply","gate x up",{gate,b});
            } else b = op(act,"activation",{b});
            b = dropout(b,c.ffn_dropout);
            b = tail(op("Dense",inner+" > "+width,{b},Glyph::Dense));
            result = parallel ? op("Sum","x + branches",{x,a,b}) : add(b,skip);
        }
    }
    op("Output",recurrent ? "h(t)" : "features",{result},Glyph::Input);
    owner.inside = std::move(d);
}
} // namespace cyxwiz::studio_model
