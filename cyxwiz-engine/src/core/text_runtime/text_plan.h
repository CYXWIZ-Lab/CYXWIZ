#pragma once

// What a language model computes for its scores, as a short list of simple
// operations on numbered values.
//
// The plan is made from the built layers of a model (their settings as they
// were built, not the graph's settings a second time), so what the model
// computes is the only truth. It names weights by the model's parameter
// names and holds no weight. A runtime that is not the model's own layers
// runs the plan; a layer or a setting the plan cannot say gives no plan, with
// the layer's name and the reason, never a guess.
//
// A value is one row of `width` numbers for each token of the text.
// Nothing here names a model or a family of models.

#include <cstddef>
#include <string>
#include <vector>

namespace cyxwiz {

class SequentialModel;

// What each activation does to a number x. relu6(x) is x kept between 0 and 6.
enum class TextPlanActivation {
    Relu,         // x above 0, else 0
    Sigmoid,      // 1 / (1 + e^-x)
    Tanh,
    LeakyRelu,    // x above 0, else alpha * x
    Elu,          // x above 0, else alpha * (e^x - 1)
    GeluTanh,     // 0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))
    Gelu,         // 0.5 * x * (1 + erf(x / sqrt(2)))
    Silu,         // x / (1 + e^-x)
    Mish,         // x * tanh(ln(1 + e^x))
    HardSwish,    // x * relu6(x + 3) / 6
    Selu,         // 1.0507009873554805 * (x above 0, else 1.6732632423543772 * (e^x - 1))
    SquaredRelu,  // x^2 above 0, else 0
    HardSigmoid,  // relu6(x + 3) / 6
    Relu6
};

// Attention of each position over itself and the positions before it. Its steps, in this order:
//  1. q, k and v are linear maps of the input (weight [out, width], bias [out] or none). q is `heads` vectors of
//     `head_width` numbers side by side; k and v are `kv_heads` such vectors.
//  2. Gains, when named: each head's q vector and each key head's k vector is divided by sqrt(mean(x^2) + gain_eps)
//     and multiplied, number by number, by its gain [head_width].
//  3. Rotary, when rotary_width is above 0: in each head's q vector and each key head's k vector, with
//     half = rotary_width / 2, for each i below half and angle = position * rotary_base^(-2i / rotary_width):
//     x[i] becomes x[i] * cos(angle) - x[half + i] * sin(angle), and x[half + i] becomes
//     x[half + i] * cos(angle) + x[i] * sin(angle). The numbers from rotary_width on are not turned.
//  4. Query head h reads key and value head h / (heads / kv_heads), rounded down. The score of a query position and
//     a key position is (q . k) * scale.
//  5. Soft cap, when above 0: score = soft_cap * tanh(score / soft_cap).
//  6. Distance slopes, when given: score += slope of head h * (key position - query position).
//  7. A query position sees the key positions up to itself and, with a window, only the last `window` of those.
//     Softmax of the scores over the positions it sees.
//  8. Each head's context is the sum of its v vectors by those shares; the contexts side by side [width] go through
//     the out linear map.
struct TextPlanAttention {
    std::string q_weight, k_weight, v_weight, out_weight;
    std::string q_bias, k_bias, v_bias, out_bias;  // all four or none (empty names)
    size_t heads = 0;
    size_t kv_heads = 0;  // divides heads
    size_t head_width = 0;
    float scale = 0.0f;
    std::string q_gain, k_gain;  // both or none
    float gain_eps = 0.0f;
    size_t rotary_width = 0;  // even, at most head_width; 0: not done
    float rotary_base = 0.0f;
    float soft_cap = 0.0f;  // 0: not done
    std::vector<float> distance_slopes;  // one for each head, or empty: not done
    size_t window = 0;  // 0: every position before it
    // Which of the plan's caches holds this attention's keys and values.
    size_t cache = 0;
};

struct TextPlanOp {
    enum class Kind {
        Tokens,            // out = row `token` of `weight` [rows, width]; zeros for the token `zero_row`
        AddPositionRows,   // out = a + row `position` of `weight` [rows, width]
        AddSinePositions,  // out = a + s, where number i of s is sin(angle) for an even i and cos(angle) for an odd i,
                           // angle = position / 10000^(2 * floor(i / 2) / width); for positions below `rows`
        AddRow,            // out = a + row number `rows` of `weight` [any, width], the same row at every position
        Norm,              // centered: out = (a - mean) / sqrt(mean((a - mean)^2) + eps) * gain + shift, over the width;
                           // not: out = a / sqrt(mean(a^2) + eps) * gain + shift. Without a gain: 1; without a shift: 0
        Linear,            // out = a * weight^T + bias; weight [width, width of a]
        Activation,        // out = activation(a)
        Add,               // out = a + b
        Multiply,          // out = a * b
        Attention          // out = attention(a)
    };
    Kind kind = Kind::Add;
    int out = -1;        // the value this makes: its place in the list
    int a = -1, b = -1;  // the values it reads; -1: none
    size_t width = 0;    // of `out`
    // What an operation does not read means nothing: only names and `zero_row` are checked to be unset there.
    std::string weight;  // Norm: the gain [width], or none
    std::string bias;    // Linear: [width] or none. Norm: the shift [width], or none
    // Tokens, AddPositionRows: the rows of the table. AddSinePositions: the positions it reaches. AddRow: which row.
    size_t rows = 0;
    int zero_row = -1;   // Tokens: the token whose value is zeros whatever its row holds; -1: none
    // Norm. centered: the mean is taken off first (layer norm); not: divided by the root of the mean square.
    bool centered = false;
    float eps = 0.0f;
    TextPlanActivation activation = TextPlanActivation::Relu;
    float alpha = 0.0f;  // LeakyRelu: the slope below 0. Elu: its alpha
    TextPlanAttention attention;
};

struct TextPlanWeight {
    std::string name;
    std::vector<size_t> shape;
};

struct TextPlan {
    static constexpr int kVersion = 1;
    int version = kVersion;
    size_t vocabulary = 0;    // token numbers are below this
    size_t score_width = 0;   // numbers in the scores of one position
    // The positions the plan's tables reach; 0: no limit of its own. A limit, never a size: nothing is sized by it.
    size_t longest_text = 0;
    size_t caches = 0;        // attentions, each with its cache
    int scores = -1;          // the value that is the scores
    std::vector<TextPlanOp> ops;          // op i makes value i
    std::vector<TextPlanWeight> weights;  // every weight the ops name, once, in name order

    // One line for each operation: for the log and for tests.
    std::string Text() const;
};

// What is wrong with a plan, or empty. Everything a runtime relies on: the
// version, every value number, width, weight name and shape, every attention
// number. A plan that passes can be run without a further check of its form.
// Every weight's count of numbers, and every position table's, fits a size_t;
// a runtime that counts in a smaller type checks that for itself.
std::string CheckTextPlan(const TextPlan& plan);

struct TextPlanMade {
    bool made = false;
    TextPlan plan;       // when made
    std::string reason;  // when not: the layer and why
};

// The plan of a model whose layers are a stack that starts with a token
// table. Reads the layers' settings only: no weight is read or copied.
// A model it cannot say is told by `made` and `reason`, not by a throw.
TextPlanMade MakeTextPlan(const SequentialModel& model);

// The activation's name in a plan's text; null for a value that is no activation.
const char* TextPlanActivationName(TextPlanActivation activation);

}  // namespace cyxwiz
