#pragma once

// A text plan as this module holds it: what a language model computes for its
// scores, as a list of simple operations on numbered values, read from the
// plan's text and checked. The meaning of every operation is in the comments
// below; the grammar of the text is in plan.cpp.
//
// A value is one row of `width` numbers for each token of the text.

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace cyxwiz::text_runtime {

// The version of the plan's text this module reads.
inline constexpr uint32_t kPlanVersion = 1;

// Why something is refused, in words for a user. Never leaves the module.
class Refused : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

enum class Activation {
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
    Relu6         // x kept between 0 and 6
};

// A weight is named by its place in Plan::weights; kNoWeight: the operation has none.
inline constexpr int kNoWeight = -1;

// Attention of each position over itself and the positions before it, in this
// order: the linear maps q, k, v; the gains; the rotary turn; the scores
// (q . k) * scale of query head h with key head h / (heads / kv_heads); the
// soft cap; the distance slopes; softmax over the positions a query sees; the
// sum of v; the linear map out.
struct Attention {
    int q_weight = kNoWeight, k_weight = kNoWeight, v_weight = kNoWeight, out_weight = kNoWeight;
    int q_bias = kNoWeight, k_bias = kNoWeight, v_bias = kNoWeight, out_bias = kNoWeight;  // all four or none
    uint64_t heads = 0;
    uint64_t kv_heads = 0;  // divides heads
    uint64_t head_width = 0;
    float scale = 0.0f;
    // Each head's q and k is divided by sqrt(mean(x^2) + gain_eps) and multiplied by its gain [head_width]
    int q_gain = kNoWeight, k_gain = kNoWeight;  // both or none
    float gain_eps = 0.0f;
    // For i below half = rotary_width / 2 and angle = position * rotary_base^(-2i / rotary_width):
    // x[i], x[half + i] become x[i] cos - x[half + i] sin, x[half + i] cos + x[i] sin
    uint64_t rotary_width = 0;  // even, at most head_width; 0: not done
    float rotary_base = 0.0f;
    float soft_cap = 0.0f;               // score = soft_cap * tanh(score / soft_cap); 0: not done
    std::vector<float> distance_slopes;  // score += slope of the head * (key position - query position); or empty
    uint64_t window = 0;                 // only the last `window` positions are seen; 0: all before
    uint64_t cache = 0;
};

struct Op {
    enum class Kind {
        Tokens,            // the row `token` of `weight` [rows, width]; zeros for the token `zero_row`
        AddPositionRows,   // a + row `position` of `weight` [rows, width]
        AddSinePositions,  // a + s; number i of s is sin(angle) for an even i, cos(angle) for an odd one,
                           // angle = position / 10000^(2 * floor(i / 2) / width)
        AddRow,            // a + row `rows` of `weight` [any, width]
        Norm,              // centered: (a - mean) / sqrt(mean((a - mean)^2) + eps) * gain + shift
                           // not: a / sqrt(mean(a^2) + eps) * gain + shift
        Linear,            // a * weight^T + bias; weight [width, width of a]
        Activation,
        Add,       // a + b
        Multiply,  // a * b
        Attention
    };
    Kind kind = Kind::Add;
    int a = -1, b = -1;  // the values it reads
    uint64_t width = 0;  // of the value it makes
    int weight = kNoWeight;  // Norm: the gain
    int bias = kNoWeight;    // Norm: the shift
    uint64_t rows = 0;
    int64_t zero_row = -1;  // -1: none
    bool centered = false;
    float eps = 0.0f;
    Activation activation = Activation::Relu;
    float alpha = 0.0f;
    Attention attention;
};

struct Weight {
    std::string name;
    std::vector<uint64_t> shape;  // one or two numbers, none 0; their product times 4 fits 63 bits
};

struct Plan {
    uint64_t vocabulary = 0;
    uint64_t score_width = 0;
    uint64_t longest_text = 0;  // 0: no limit of its own
    uint64_t caches = 0;
    int scores = -1;              // the value that is the scores
    std::vector<Op> ops;          // operation i makes value i
    std::vector<Weight> weights;  // in the order of their names

    // The place of the weight of this name, or kNoWeight.
    int FindWeight(std::string_view name) const;
};

// Reads and checks a plan's text. Throws Refused, with the line, the operation
// and the reason, for anything that is not exactly a plan of kPlanVersion, or
// that counts further than the library underneath can. Takes memory in
// proportion to the text, never to a number written in it.
Plan ReadPlan(std::string_view text);

// The library underneath holds a dimension, a count of rows and, in some
// operations, a count of numbers in 32 bits with a sign. It goes a little past
// a count where it shares it out to its threads (512 at most) and where it goes
// through it a few registers at a time, so there is room for that.
inline constexpr uint64_t kMostInOneCount = 0x80000000u - 4096;

// "operation 12 (line 14)": how messages name an operation.
std::string OpName(size_t op);

// A shape as the plan's text writes it: "[3, 4]".
std::string ShapeText(const std::vector<uint64_t>& shape);

// A name for a message: quoted, a very long one cut.
std::string Quoted(std::string_view name);

}  // namespace cyxwiz::text_runtime
