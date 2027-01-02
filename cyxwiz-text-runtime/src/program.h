#pragma once

// A plan made ready to be computed: which operations the scores need, which
// of them need every token of a part and which only the last one, and which
// numbers have to be worked out for a part before it is computed.

#include "memory.h"
#include "plan.h"

#include <cstdint>
#include <vector>

namespace cyxwiz::text_runtime {

// What a device asks of the graph made of a plan. As it stands: what the processor asks.
struct GraphRules {
    // Every table starts at a multiple of this many bytes: a power of 2, and kAlignment at least.
    size_t alignment = kAlignment;
    // The keys one token sees are counted in steps of this many, so that the graph of one token serves for as many of them.
    uint64_t key_step = 32;
    // Every part sees a whole number of those steps, and the caches have room for the last one. A card's driver builds
    // a program for each way to read the keys, and has one way then.
    bool whole_key_steps = false;
    // The head widths the library's attention in one piece computes: all of them, or those that are true at their place.
    bool joined_any_head = true;
    std::vector<bool> joined_heads;
    // A table that starts within another one, or has gaps between its rows, is copied before an operation that wants it
    // whole. The library's Vulkan part ends the program at the one, and turns the other into 16-bit floats.
    bool whole_tables = false;
    // A norm that takes the mean off does so in an operation of its own. The library's Vulkan norm works out the spread
    // from the mean of the squares, and few digits are left of it when the mean is far from 0.
    bool mean_first = false;
};

// What a caller chose, with everything left open filled in.
struct Settings {
    uint32_t device = 0;
    uint32_t threads = 0;
    uint64_t positions = 0;     // held at most
    uint64_t longest_part = 0;  // tokens computed as one job at most; not above `positions`
    GraphRules rules;

    // Rows of a cache.
    uint64_t CacheRows() const { return rules.whole_key_steps ? WholeKeySteps(positions) : positions; }
    uint64_t WholeKeySteps(uint64_t keys) const { return (keys + (rules.key_step - 1)) / rules.key_step * rules.key_step; }
};

// Whether the library's attention in one piece computes this one; else its steps are computed one by one. It takes its mask in
// 16-bit floats, too coarse for distance slopes.
bool InOnePiece(const Attention& attention, const GraphRules& rules);

// The cosines and sines of a rotary turn, shared by the attentions that turn alike.
struct RotaryInput {
    uint64_t rotary_width = 0;
    uint64_t head_width = 0;
    float base = 0.0f;
};

// Which key positions each query position sees, shared by the attentions that see alike.
struct MaskInput {
    uint64_t window = 0;
    std::vector<float> slopes;  // empty: seen or not seen; else for each head what is added to the score
    bool all = false;           // a row for every token of the part; else for the last one only
};

struct Step {
    size_t op = 0;     // its place in the plan
    bool all = false;  // its value is made for every token of the part; else for the last one only
    int sine = -1;     // which of Program::sine_widths, rotaries, masks it reads; -1: none
    int rotary = -1;
    int mask = -1;
};

struct Program {
    std::vector<Step> steps;  // in the plan's order
    std::vector<uint64_t> sine_widths;
    std::vector<RotaryInput> rotaries;
    std::vector<MaskInput> masks;
    bool reads_positions = false;
    // No graph of this program has more tensors of its own.
    size_t most_tensors = 0;
};

// Throws Refused for a plan too long for one graph.
Program MakeProgram(const Plan& plan);

// The first steps, as many as it takes until every kind of step has come once after every kind it follows: for many tokens,
// those behind them are the same work again, and what is made for the last token only is the same for a part of one. The keys
// and values of an attention are made for every token.
size_t StepsOfEachKind(const Plan& plan, const Program& program);

// `bytes` and `more`. Throws Refused, naming `what`, when together they are more
// than this module counts in all. Sizes that grow with a plan are added up with
// this: a plan may list a million tables, each as large as one may be, and
// their bytes come round to a small number in 64 bits.
uint64_t Together(uint64_t bytes, uint64_t more, const char* what);

// Everything the library underneath counts in 32 bits, and every size in
// bytes, for these settings. Throws Refused with the operation and the number,
// before anything is taken. After it, no product of the sizes of one tensor
// overflows, and neither does the sum over the weights and the caches, nor
// the one over the tensors of a graph.
void CheckCounts(const Plan& plan, const Program& program, const Settings& settings);

}  // namespace cyxwiz::text_runtime
