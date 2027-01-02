#pragma once

// The numbers worked out for a part before it is computed: which rows are
// read, the angles of its positions, and what each query position sees.
// Angles are worked out in 64 bits, so that far positions are as exact as
// near ones.

#include "graph.h"
#include "plan.h"
#include "program.h"

#include <cstdint>
#include <vector>

namespace cyxwiz::text_runtime {

// Where the numbers of a bound graph's inputs are written: `numbers` holds what the graph reads at `ground`.
struct InputWindow {
    char* numbers = nullptr;
    const char* ground = nullptr;

    template <typename Number>
    Number* Of(const ggml_tensor* input) const {
        return reinterpret_cast<Number*>(numbers + (static_cast<const char*>(input->data) - ground));
    }
};

class InputNumbers {
public:
    InputNumbers(const Plan& plan, const Program& program);

    // Fills the inputs of a bound graph for the tokens at positions `at`,
    // `at + 1`, ... Takes no memory.
    void Fill(const GraphInputs& inputs, const InputWindow& window, const int64_t* tokens, uint64_t at) const;

    // Of the tables of angles it holds, and of those it will hold for a program.
    uint64_t Bytes() const;
    static uint64_t BytesFor(const Program& program);

private:
    const Program& program_;
    int64_t zero_row_;
    std::vector<std::vector<double>> sine_steps_;  // for each sine width: the angle one position adds, by pair of numbers
    std::vector<std::vector<double>> turn_steps_;  // for each rotary turn: by i below half its width
};

}  // namespace cyxwiz::text_runtime
