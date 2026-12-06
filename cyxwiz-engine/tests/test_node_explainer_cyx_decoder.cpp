// The Cyx Transformer Decoder's "How it works" in the Info panel (TOFIX249):
// the steps, captions and facts follow the node's settings, and the weight
// counts equal what the Engine's own decoder layer holds.

#include "../src/core/node_explainer_cyx_decoder.h"

#include <cyxwiz/layers/transformer.h>
#include <cyxwiz/tensor.h>

#include <cstdlib>
#include <exception>
#include <iostream>
#include <map>
#include <string>

namespace {

int failures = 0;

void Check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::cerr << "FAIL: " << what << "\n";
    }
}

using cyxwiz::node_explainer::BuildCyxDecoderExplainer;
using cyxwiz::node_explainer::CyxBlockWeights;
using cyxwiz::node_explainer::CyxDecoderSettings;
using cyxwiz::node_explainer::Mode;
using cyxwiz::node_explainer::ReadCyxDecoderSettings;
using cyxwiz::node_explainer::StepKind;
using Params = std::map<std::string, std::string>;

// The enwik8 example's Cyx node (examples/cyxgraph/cyx_transformer_enwik8).
Params Enwik8Node() {
    return {{"d_model", "192"}, {"num_heads", "4"}, {"dim_feedforward", "512"}, {"norm_type", "rms_norm"},
            {"ffn_type", "gated"}, {"ffn_activation", "silu"}, {"ffn_bias", "false"},
            {"attention_bias", "false"}, {"qk_norm", "true"}, {"norm_first", "true"},
            {"position_encoding", "rope"}, {"repeat", "4"}, {"step_signal", "step_embedding"}};
}

// Learnable weights the Engine's layer holds: gradients are not weights.
long long EngineWeights(cyxwiz::TransformerDecoderLayer& layer) {
    long long total = 0;
    for (const auto& [name, tensor] : layer.GetParameters()) {
        if (name.rfind("grad_", 0) == 0 || name.find(".grad_") != std::string::npos) continue;
        total += static_cast<long long>(tensor.NumElements());
    }
    return total;
}

cyxwiz::TransformerBlockOptions Options(const CyxDecoderSettings& s) {
    cyxwiz::TransformerBlockOptions o;
    o.norm_type = s.rms_norm ? cyxwiz::TransformerNormType::RMSNorm : cyxwiz::TransformerNormType::LayerNorm;
    o.ffn_type = s.gated_ffn ? cyxwiz::TransformerFeedForwardType::Gated : cyxwiz::TransformerFeedForwardType::Mlp;
    o.ffn_bias = s.ffn_bias;
    o.attention_bias = s.attention_bias;
    o.qk_norm = s.qk_norm;
    o.block_layout = s.parallel ? cyxwiz::TransformerBlockLayout::Parallel : cyxwiz::TransformerBlockLayout::Sequential;
    o.sandwich_norm = s.sandwich_norm;
    o.num_kv_heads = s.num_kv_heads;
    return o;
}

// One block's count against the Engine's decoder-only layer.
void CheckBlockAgainstEngine(const Params& params, const std::string& label) {
    const CyxDecoderSettings s = ReadCyxDecoderSettings(params);
    cyxwiz::TransformerDecoderLayer layer(s.d_model, s.num_heads, s.dim_feedforward, 0.0f, true, 0.0f, Options(s));
    layer.DisableCrossAttention();
    const long long engine = EngineWeights(layer);
    const long long ours = CyxBlockWeights(s);
    Check(engine == ours, label + ": block weights " + std::to_string(ours) + " equal the Engine's " +
                              std::to_string(engine));
}

void TestWeightsMatchTheEngine() {
    CheckBlockAgainstEngine(Enwik8Node(), "enwik8 block");
    CheckBlockAgainstEngine({}, "registry defaults (classic block)");
    CheckBlockAgainstEngine({{"d_model", "64"}, {"num_heads", "8"}, {"num_kv_heads", "2"}}, "grouped-query attention");
    CheckBlockAgainstEngine({{"d_model", "64"}, {"num_heads", "4"}, {"block_layout", "parallel"}}, "parallel block");
    CheckBlockAgainstEngine({{"d_model", "64"}, {"num_heads", "4"}, {"sandwich_norm", "true"},
                             {"norm_type", "rms_norm"}}, "sandwich norm");
    CheckBlockAgainstEngine({{"d_model", "48"}, {"num_heads", "3"}, {"ffn_type", "gated"}, {"ffn_bias", "true"},
                             {"qk_norm", "true"}, {"attention_bias", "true"}}, "gated with biases and QK-norm");
    Check(CyxBlockWeights(ReadCyxDecoderSettings(Enwik8Node())) == 442848,
          "the enwik8 block holds 442,848 weights (as the mock and the lesson say)");

    // The looped layer adds only the step embedding: Repeat x d_model.
    Params looped = Enwik8Node();
    const CyxDecoderSettings s = ReadCyxDecoderSettings(looped);
    cyxwiz::TransformerBlockOptions o = Options(s);
    o.repeat = 4;
    o.step_signal = cyxwiz::TransformerStepSignal::StepEmbedding;
    cyxwiz::TransformerDecoderLayer layer(s.d_model, s.num_heads, s.dim_feedforward, 0.0f, true, 0.0f, o);
    try { layer.DisableCrossAttention(); } catch (const std::exception&) {}
    const auto view = BuildCyxDecoderExplainer(looped, Mode::Training, false);
    Check(view.step_weights == 4 * 192, "step embedding is Repeat x d_model");
    Check(EngineWeights(layer) == view.block_weights + view.step_weights,
          "a Repeat 4 step_embedding layer holds the block plus the step embedding, as the panel says");
}

int CountKind(const cyxwiz::node_explainer::CyxDecoderExplainer& view, StepKind kind) {
    int n = 0;
    for (const auto& step : view.steps) n += step.kind == kind ? 1 : 0;
    return n;
}

std::string Fact(const cyxwiz::node_explainer::CyxDecoderExplainer& view, const std::string& label) {
    for (const auto& fact : view.facts)
        if (fact.label == label) return fact.value;
    return "<missing>";
}

void TestTrainingSteps() {
    const auto view = BuildCyxDecoderExplainer(Enwik8Node(), Mode::Training, false);
    Check(view.context == "This node: Repeat 4, Step Signal step_embedding", "context names the node's settings");
    Check(view.steps.front().kind == StepKind::Input && view.steps.front().text.find("[batch, sequence, 192]") !=
                                                            std::string::npos,
          "the input step shows the node's width");
    Check(CountKind(view, StepKind::Signal) == 4, "step_embedding: a signal before every pass");
    Check(CountKind(view, StepKind::Pass) == 4, "four passes");
    Check(CountKind(view, StepKind::Gradient) == 4, "four gradients summed into W");
    Check(CountKind(view, StepKind::Update) == 1, "one update");
    Check(view.steps.back().kind == StepKind::Update, "the update comes last");
    // Gradients run from the last pass back to the first.
    int last = 5;
    bool descending = true;
    for (const auto& step : view.steps) {
        if (step.kind != StepKind::Gradient) continue;
        descending = descending && step.pass == last - 1;
        last = step.pass;
    }
    Check(descending, "backward visits passes 4, 3, 2, 1");
    Check(view.steps[1].title == "Pass 1 of 4." && view.steps[1].text.find("e1") != std::string::npos,
          "pass 1's signal names e1");
    Check(Fact(view, "Weights") == "443,616", "weights = block + step embedding");
    Check(Fact(view, "of which step embedding") == "768", "step embedding row");
    Check(Fact(view, "Compute") == "4 block passes", "compute row");
    Check(Fact(view, "A 4-block stack") == "1,771,392 weights", "the stack's weights");
    Check(Fact(view, "Generation caches") == "4, one per pass", "caches row");
}

void TestStepSignals() {
    Params p = Enwik8Node();
    p["step_signal"] = "input_injection";
    auto view = BuildCyxDecoderExplainer(p, Mode::Training, false);
    Check(CountKind(view, StepKind::Signal) == 3, "input_injection: before passes 2..N only");
    Check(view.step_weights == 0 && Fact(view, "of which step embedding") == "<missing>",
          "input_injection adds no weights");

    p["step_signal"] = "none";
    view = BuildCyxDecoderExplainer(p, Mode::Training, false);
    Check(CountKind(view, StepKind::Signal) == 0, "none: no signal steps");
    Check(view.steps[1].text.find("Nothing tells the passes apart") != std::string::npos, "none is said");

    p["repeat"] = "1";
    p["step_signal"] = "step_embedding";  // ignored at Repeat 1, as the layer refuses it
    view = BuildCyxDecoderExplainer(p, Mode::Training, false);
    Check(view.signal == "none" && view.step_weights == 0, "Repeat 1 has no step signal");
    Check(view.context == "This node: Repeat 1 (exactly a Transformer Decoder)", "Repeat 1 context");
    Check(view.steps.size() == 5, "Repeat 1: input, one pass, output, backward, update");
    Check(Fact(view, "A 1-block stack") == "<missing>", "no stack comparison at Repeat 1");
}

void TestGenerating() {
    const auto view = BuildCyxDecoderExplainer(Enwik8Node(), Mode::Generating, false);
    Check(CountKind(view, StepKind::Cache) == 4, "one cache step per pass");
    Check(CountKind(view, StepKind::Gradient) == 0 && CountKind(view, StepKind::Update) == 0,
          "no training steps when generating");
    Check(view.steps.back().kind == StepKind::Output &&
              view.steps.back().text.find("4 caches") != std::string::npos,
          "the next token comes out; 4 caches");
}

void TestExampleAndRobustness() {
    const auto example = BuildCyxDecoderExplainer({}, Mode::Training, true);
    Check(example.example && example.settings.repeat == 4 && example.signal == "step_embedding",
          "a hover shows the Repeat 4 step_embedding example");
    Check(example.context.rfind("Example:", 0) == 0, "and says it is an example");

    const auto odd = BuildCyxDecoderExplainer({{"repeat", "abc"}, {"d_model", ""}, {"step_signal", "loop"}},
                                              Mode::Training, false);
    Check(odd.settings.repeat == 1 && odd.settings.d_model == 512 && odd.signal == "none",
          "unreadable values fall back to the defaults");
    const auto big = BuildCyxDecoderExplainer({{"repeat", "500"}}, Mode::Training, false);
    Check(big.settings.repeat == 64, "Repeat is held to the node's range 1-64");
    Check(cyxwiz::node_explainer::FormatExplainerCount(0) == "0" &&
              cyxwiz::node_explainer::FormatExplainerCount(1234567) == "1,234,567",
          "counts are grouped by thousands");
}

}  // namespace

int main() {
    try {
        TestWeightsMatchTheEngine();
        TestTrainingSteps();
        TestStepSignals();
        TestGenerating();
        TestExampleAndRobustness();
    } catch (const std::exception& e) {
        std::cerr << "FAIL: exception " << e.what() << "\n";
        return 1;
    }
    if (failures) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "node explainer (Cyx Transformer Decoder): all checks passed\n";
    return 0;
}
