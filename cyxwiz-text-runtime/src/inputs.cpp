#include "inputs.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace cyxwiz::text_runtime {

namespace {

constexpr ggml_fp16_t kSeen = 0x0000;     // 0 in 16-bit floats
constexpr ggml_fp16_t kNotSeen = 0xFC00;  // minus infinity

template <typename Number>
Number* Row(const InputWindow& window, const ggml_tensor* tensor, int64_t row, int64_t head = 0) {
    return reinterpret_cast<Number*>(window.Of<char>(tensor) + static_cast<size_t>(row) * tensor->nb[1] +
                                     static_cast<size_t>(head) * tensor->nb[2]);
}

}  // namespace

InputNumbers::InputNumbers(const Plan& plan, const Program& program) : program_(program), zero_row_(plan.ops[0].zero_row) {
    for (const uint64_t width : program.sine_widths) {
        std::vector<double> steps(static_cast<size_t>((width + 1) / 2));
        for (size_t pair = 0; pair < steps.size(); ++pair)
            steps[pair] = std::pow(10000.0, -2.0 * static_cast<double>(pair) / static_cast<double>(width));
        sine_steps_.push_back(std::move(steps));
    }
    for (const RotaryInput& rotary : program.rotaries) {
        std::vector<double> steps(static_cast<size_t>(rotary.rotary_width / 2));
        for (size_t i = 0; i < steps.size(); ++i)
            steps[i] = std::pow(static_cast<double>(rotary.base), -2.0 * static_cast<double>(i) / static_cast<double>(rotary.rotary_width));
        turn_steps_.push_back(std::move(steps));
    }
}

uint64_t InputNumbers::BytesFor(const Program& program) {
    uint64_t steps = 0;
    for (const uint64_t width : program.sine_widths) steps += (width + 1) / 2;
    for (const RotaryInput& rotary : program.rotaries) steps += rotary.rotary_width / 2;
    return steps * sizeof(double);
}

uint64_t InputNumbers::Bytes() const {
    uint64_t bytes = 0;
    for (const auto* tables : {&sine_steps_, &turn_steps_})
        for (const std::vector<double>& steps : *tables) bytes += steps.size() * sizeof(double);
    return bytes;
}

void InputNumbers::Fill(const GraphInputs& inputs, const InputWindow& window, const int64_t* tokens, uint64_t at) const {
    const int64_t count = inputs.tokens->ne[0];
    auto* const which = window.Of<int32_t>(inputs.tokens);
    for (int64_t i = 0; i < count; ++i) which[i] = static_cast<int32_t>(tokens[i]);
    if (inputs.last_token != nullptr) *window.Of<int32_t>(inputs.last_token) = static_cast<int32_t>(tokens[count - 1]);
    if (inputs.keep != nullptr) {
        auto* const keep = window.Of<float>(inputs.keep);
        for (int64_t i = 0; i < count; ++i) keep[i] = tokens[i] == zero_row_ ? 0.0f : 1.0f;
    }
    if (inputs.positions != nullptr) {
        auto* const positions = window.Of<int32_t>(inputs.positions);
        for (int64_t i = 0; i < count; ++i) positions[i] = static_cast<int32_t>(at + static_cast<uint64_t>(i));
        if (inputs.last_position != nullptr) *window.Of<int32_t>(inputs.last_position) = static_cast<int32_t>(at + static_cast<uint64_t>(count - 1));
    }

    for (size_t s = 0; s < sine_steps_.size(); ++s) {
        const std::vector<double>& steps = sine_steps_[s];
        const auto width = static_cast<size_t>(inputs.sines[s]->ne[0]);
        for (int64_t i = 0; i < count; ++i) {
            const auto position = static_cast<double>(at + static_cast<uint64_t>(i));
            float* const row = Row<float>(window, inputs.sines[s], i);
            for (size_t pair = 0; pair < steps.size(); ++pair) {
                const double angle = position * steps[pair];
                row[2 * pair] = static_cast<float>(std::sin(angle));
                if (2 * pair + 1 < width) row[2 * pair + 1] = static_cast<float>(std::cos(angle));
            }
        }
    }

    for (size_t r = 0; r < turn_steps_.size(); ++r) {
        const std::vector<double>& steps = turn_steps_[r];
        const size_t half = steps.size();
        const auto width = static_cast<size_t>(inputs.cosines_of_turn[r]->ne[0]);
        for (int64_t i = 0; i < count; ++i) {
            const auto position = static_cast<double>(at + static_cast<uint64_t>(i));
            float* const cosines = Row<float>(window, inputs.cosines_of_turn[r], 0, i);
            float* const sines = Row<float>(window, inputs.sines_of_turn[r], 0, i);
            for (size_t n = 0; n < half; ++n) {
                const double angle = position * steps[n];
                const auto cosine = static_cast<float>(std::cos(angle));
                const auto sine = static_cast<float>(std::sin(angle));
                // The first half takes the second one times -sin, the second half the first one times sin
                cosines[n] = cosine;
                cosines[half + n] = cosine;
                sines[n] = -sine;
                sines[half + n] = sine;
            }
            std::fill(cosines + 2 * half, cosines + width, 1.0f);
            std::fill(sines + 2 * half, sines + width, 0.0f);
        }
    }

    for (size_t m = 0; m < program_.masks.size(); ++m) {
        const MaskInput& mask = program_.masks[m];
        const ggml_tensor* const tensor = inputs.masks[m];
        const auto keys = static_cast<uint64_t>(tensor->ne[0]);
        const int64_t rows = tensor->ne[1];
        for (int64_t i = 0; i < rows; ++i) {
            // One row alone is the one of the last token
            const uint64_t query = at + static_cast<uint64_t>(count - rows + i);
            const uint64_t end = query + 1;
            const uint64_t start = mask.window > 0 && end > mask.window ? end - mask.window : 0;
            if (mask.slopes.empty()) {
                auto* const row = Row<ggml_fp16_t>(window, tensor, i);
                std::fill(row, row + start, kNotSeen);
                std::fill(row + start, row + end, kSeen);
                std::fill(row + end, row + keys, kNotSeen);
                continue;
            }
            for (size_t head = 0; head < mask.slopes.size(); ++head) {
                float* const row = Row<float>(window, tensor, i, static_cast<int64_t>(head));
                const auto slope = static_cast<double>(mask.slopes[head]);
                std::fill(row, row + start, -std::numeric_limits<float>::infinity());
                for (uint64_t key = start; key < end; ++key) row[key] = static_cast<float>(-slope * static_cast<double>(query - key));
                std::fill(row + end, row + keys, -std::numeric_limits<float>::infinity());
            }
        }
    }
}

}  // namespace cyxwiz::text_runtime
