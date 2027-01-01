#pragma once

// A plan made ready to be computed: which operations the scores need, which
// of them need every token of a part and which only the last one, and which
// numbers have to be worked out for a part before it is computed.

#include "plan.h"

#include <cstdint>
#include <vector>

namespace cyxwiz::text_runtime {

// What a caller chose, with everything left open filled in.
struct Settings {
    uint32_t threads = 0;
    uint64_t positions = 0;     // held at most
    uint64_t longest_part = 0;  // tokens computed as one job at most; not above `positions`
};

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
