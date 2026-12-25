#include "layer_recurrent_utils.h"

#include <stdexcept>

#include <arrayfire.h>

namespace cyxwiz::recurrent_detail {

namespace {

void RequireRank3(const Tensor& tensor, const char* operation) {
    if (tensor.Shape().size() != 3) {
        throw std::invalid_argument(std::string(operation) + " expects a rank-3 sequence tensor");
    }
}

}  // namespace

Tensor ReverseTime(const Tensor& sequence, bool batch_first) {
    RequireRank3(sequence, "ReverseTime");
    try {
        return Tensor::FromSemanticArray(af::flip(sequence.GetSemanticArray(), batch_first ? 1 : 0),
                                         sequence.Shape());
    } catch (const af::exception& e) {
        throw std::runtime_error(std::string("Recurrent time reversal failed on the ArrayFire device: ") +
                                 e.what());
    }
}

Tensor JoinFeatures(const Tensor& first, const Tensor& second) {
    RequireRank3(first, "JoinFeatures");
    RequireRank3(second, "JoinFeatures");
    if (first.Shape()[0] != second.Shape()[0] || first.Shape()[1] != second.Shape()[1]) {
        throw std::invalid_argument("JoinFeatures: sequences differ outside the feature axis");
    }
    try {
        return Tensor::FromSemanticArray(
            af::join(2, first.GetSemanticArray(), second.GetSemanticArray()),
            {first.Shape()[0], first.Shape()[1], first.Shape()[2] + second.Shape()[2]});
    } catch (const af::exception& e) {
        throw std::runtime_error(std::string("Recurrent feature join failed on the ArrayFire device: ") +
                                 e.what());
    }
}

Tensor SliceFeatures(const Tensor& sequence, size_t offset, size_t width) {
    RequireRank3(sequence, "SliceFeatures");
    const auto& shape = sequence.Shape();
    if (width == 0 || offset + width > shape[2]) {
        throw std::invalid_argument("SliceFeatures: feature range is outside the sequence");
    }
    try {
        const af::array sliced = sequence.GetSemanticArray()(
            af::span, af::span,
            af::seq(static_cast<double>(offset), static_cast<double>(offset + width - 1)));
        return Tensor::FromSemanticArray(af::moddims(sliced, af::dim4(static_cast<dim_t>(shape[0]),
                                                                     static_cast<dim_t>(shape[1]),
                                                                     static_cast<dim_t>(width))),
                                         {shape[0], shape[1], width});
    } catch (const af::exception& e) {
        throw std::runtime_error(std::string("Recurrent feature slice failed on the ArrayFire device: ") +
                                 e.what());
    }
}

namespace {

// The rows [batch * seq, features] of a batch-first [batch, seq, features]
// array (row b + batch * t, ArrayFire's order).
af::array AsRows(const af::array& values, const std::vector<size_t>& shape) {
    return af::moddims(values, af::dim4(static_cast<dim_t>(shape[0] * shape[1]), static_cast<dim_t>(shape[2])));
}

// Each row's last real step as a row of AsRows: b + batch * (length[b] - 1).
// A row with no step left after the windows (LastIndex -1) names its step 0,
// which the layer holds at 0 and whose gradient it drops, as every step past
// a row's length.
af::array LastStepRows(const SequenceLengths& lengths) {
    const af::array last = lengths.LastIndex().GetSemanticArray();
    return (af::range(af::dim4(static_cast<dim_t>(lengths.Batch())), 0, s32) +
            static_cast<int>(lengths.Batch()) * af::select(last > 0, last, 0.0).as(s32))
        .as(s32);
}

}  // namespace

Tensor FinalStep(const Tensor& sequence, size_t reverse_width, const SequenceLengths* lengths) {
    RequireRank3(sequence, "FinalStep");
    const auto& shape = sequence.Shape();
    if (shape[1] == 0) {
        throw std::invalid_argument("FinalStep: the sequence has no time steps");
    }
    if (reverse_width >= shape[2] && reverse_width > 0) {
        throw std::invalid_argument("FinalStep: the reverse half is not narrower than the features");
    }
    if (lengths) RequireLengthsFit(*lengths, true, shape[0], shape[1], "FinalStep");
    try {
        const af::array values = sequence.GetSemanticArray();
        const dim_t batch = static_cast<dim_t>(shape[0]);
        const dim_t features = static_cast<dim_t>(shape[2]);
        const int last_step = static_cast<int>(shape[1] - 1);
        // [batch, 1, features] at each row's last (real) step
        const af::array last = lengths ? af::moddims(af::lookup(AsRows(values, shape), LastStepRows(*lengths), 0),
                                                     af::dim4(batch, 1, features))
                                       : values(af::span, last_step, af::span);
        af::array final_step = last;
        if (reverse_width > 0) {
            const double forward_width = static_cast<double>(shape[2] - reverse_width);
            final_step = af::join(2, last(af::span, af::span, af::seq(0.0, forward_width - 1.0)),
                                  values(af::span, 0, af::seq(forward_width, static_cast<double>(shape[2] - 1))));
        }
        return Tensor::FromSemanticArray(af::moddims(final_step, af::dim4(batch, features)), {shape[0], shape[2]});
    } catch (const af::exception& e) {
        throw std::runtime_error(std::string("Recurrent final-step slice failed on the ArrayFire device: ") +
                                 e.what());
    }
}

Tensor ExpandFinalStep(const Tensor& final_step_gradient, size_t seq_len, size_t reverse_width,
                       const SequenceLengths* lengths) {
    const auto& shape = final_step_gradient.Shape();
    if (shape.size() != 2 || seq_len == 0 || (reverse_width > 0 && reverse_width >= shape[1])) {
        throw std::invalid_argument("ExpandFinalStep expects a [batch, features] gradient");
    }
    if (lengths) RequireLengthsFit(*lengths, true, shape[0], seq_len, "ExpandFinalStep");
    try {
        const dim_t batch = static_cast<dim_t>(shape[0]);
        const dim_t features = static_cast<dim_t>(shape[1]);
        const af::array gradient = af::moddims(final_step_gradient.GetSemanticArray(), af::dim4(batch, 1, features));
        const int last_step = static_cast<int>(seq_len - 1);
        const double forward_width = static_cast<double>(shape[1] - reverse_width);
        const af::seq forward_half(0.0, forward_width - 1.0);
        af::array expanded = af::constant(0.0f, af::dim4(batch, static_cast<dim_t>(seq_len), features));
        if (lengths) {
            // Scattered to each row's last real step (distinct rows of AsRows)
            af::array rows = AsRows(expanded, {shape[0], seq_len, shape[1]});
            rows(LastStepRows(*lengths), forward_half) =
                af::moddims(gradient(af::span, af::span, forward_half), af::dim4(batch, static_cast<dim_t>(forward_width)));
            expanded = af::moddims(rows, af::dim4(batch, static_cast<dim_t>(seq_len), features));
        } else {
            expanded(af::span, last_step, forward_half) = gradient(af::span, af::span, forward_half);
        }
        if (reverse_width > 0) {
            const af::seq reverse_half(forward_width, static_cast<double>(shape[1] - 1));
            expanded(af::span, 0, reverse_half) = gradient(af::span, af::span, reverse_half);
        }
        expanded.eval();
        return Tensor::FromSemanticArray(expanded, {shape[0], seq_len, shape[1]});
    } catch (const af::exception& e) {
        throw std::runtime_error(
            std::string("Recurrent final-step gradient expansion failed on the ArrayFire device: ") + e.what());
    }
}

void RequireLengthsFit(const SequenceLengths& lengths, bool batch_first, size_t batch, size_t seq,
                       const char* layer) {
    if (!batch_first) {
        throw std::invalid_argument(std::string(layer) + ": sequence lengths need a batch-first input");
    }
    if (lengths.Batch() != batch || lengths.MaxLength() != seq) {
        throw std::invalid_argument(std::string(layer) + ": the sequence lengths are for " +
                                    std::to_string(lengths.Batch()) + " rows of " +
                                    std::to_string(lengths.MaxLength()) + " steps, the input has " +
                                    std::to_string(batch) + " rows of " + std::to_string(seq));
    }
}

Tensor MaskPastLength(const Tensor& sequence, const SequenceLengths& lengths) {
    RequireRank3(sequence, "MaskPastLength");
    const auto& shape = sequence.Shape();
    RequireLengthsFit(lengths, true, shape[0], shape[1], "MaskPastLength");
    try {
        const af::array valid = af::moddims(lengths.Valid().GetSemanticArray(),
                                            af::dim4(static_cast<dim_t>(shape[0]), static_cast<dim_t>(shape[1]), 1)) >
                                0.5f;
        af::array masked =
            af::select(af::tile(valid, 1, 1, static_cast<unsigned>(shape[2])), sequence.GetSemanticArray(), 0.0);
        masked.eval();
        return Tensor::FromSemanticArray(masked, shape);
    } catch (const af::exception& e) {
        throw std::runtime_error(std::string("Recurrent padding mask failed on the ArrayFire device: ") + e.what());
    }
}

Tensor ReverseWithinLength(const Tensor& sequence, const SequenceLengths& lengths) {
    RequireRank3(sequence, "ReverseWithinLength");
    const auto& shape = sequence.Shape();
    RequireLengthsFit(lengths, true, shape[0], shape[1], "ReverseWithinLength");
    try {
        af::array reversed =
            af::moddims(af::lookup(AsRows(sequence.GetSemanticArray(), shape), lengths.ReverseIndex().GetSemanticArray(), 0),
                        af::dim4(static_cast<dim_t>(shape[0]), static_cast<dim_t>(shape[1]),
                                 static_cast<dim_t>(shape[2])));
        reversed.eval();
        return Tensor::FromSemanticArray(reversed, shape);
    } catch (const af::exception& e) {
        throw std::runtime_error(std::string("Recurrent reversal within length failed on the ArrayFire device: ") +
                                 e.what());
    }
}

af::array ValidSteps(const SequenceLengths& lengths) {
    try {
        af::array valid = af::transpose(lengths.Valid().GetSemanticArray()) > 0.5f;  // [seq, batch]
        valid.eval();
        return valid;
    } catch (const af::exception& e) {
        throw std::runtime_error(std::string("Recurrent step mask failed on the ArrayFire device: ") + e.what());
    }
}

af::array StepRows(const af::array& valid_steps, int t, dim_t width) {
    return af::tile(af::moddims(valid_steps(t, af::span), af::dim4(valid_steps.dims(1), 1)), 1,
                    static_cast<unsigned>(width));
}

af::array LevelInput::At(int t) const {
    return af::moddims(steps(t + first, af::span, af::span), af::dim4(steps.dims(1), steps.dims(2)));
}

LevelInput ReadLevelInput(const std::vector<Tensor>& inputs, const std::vector<Tensor>& hidden_states,
                          const std::vector<Tensor>& dropout_masks, int level) {
    const size_t index = static_cast<size_t>(level);
    const bool dropped = level > 0 && index - 1 < dropout_masks.size();
    if (level == 0 || dropped) return {inputs[index].GetSemanticArray(), 0};
    return {hidden_states[index - 1].GetSemanticArray(), 1};
}

Tensor MakeDropoutMask(const std::vector<size_t>& shape, float dropout) {
    if (!(dropout > 0.0f && dropout < 1.0f) || shape.size() != 3) {
        throw std::invalid_argument("MakeDropoutMask expects 0 < dropout < 1 and a rank-3 shape");
    }
    try {
        const af::array keep =
            (af::randu(af::dim4(static_cast<dim_t>(shape[0]), static_cast<dim_t>(shape[1]),
                                static_cast<dim_t>(shape[2])),
                       f32) >= dropout)
                .as(f32);
        return Tensor::FromSemanticArray(keep / (1.0f - dropout), shape);
    } catch (const af::exception& e) {
        throw std::runtime_error(std::string("Recurrent dropout mask failed on the ArrayFire device: ") +
                                 e.what());
    }
}

Tensor StateAt(const Tensor& states, size_t index, const char* what) {
    const auto& shape = states.Shape();
    if (shape.size() != 3 || index >= shape[0]) {
        throw std::invalid_argument(std::string(what) +
                                    " must be [layers * directions, batch, hidden]");
    }
    try {
        const af::array state = states.GetSemanticArray()(static_cast<int>(index), af::span, af::span);
        return Tensor::FromSemanticArray(
            af::moddims(state, af::dim4(1, static_cast<dim_t>(shape[1]), static_cast<dim_t>(shape[2]))),
            {1, shape[1], shape[2]});
    } catch (const af::exception& e) {
        throw std::runtime_error(std::string("Recurrent state slice failed on the ArrayFire device: ") +
                                 e.what());
    }
}

Tensor StackStates(const std::vector<Tensor>& states) {
    if (states.empty()) {
        throw std::invalid_argument("StackStates needs at least one state");
    }
    const auto& shape = states.front().Shape();
    try {
        size_t count = 0;
        af::array stacked;
        for (const Tensor& state : states) {
            if (state.Shape().size() != 3 || state.Shape()[1] != shape[1] ||
                state.Shape()[2] != shape[2]) {
                throw std::invalid_argument("StackStates: states differ in batch or hidden size");
            }
            const af::array values = state.GetSemanticArray();
            stacked = count == 0 ? values : af::join(0, stacked, values);
            count += state.Shape()[0];
        }
        return Tensor::FromSemanticArray(stacked, {count, shape[1], shape[2]});
    } catch (const af::exception& e) {
        throw std::runtime_error(std::string("Recurrent state stacking failed on the ArrayFire device: ") +
                                 e.what());
    }
}

}  // namespace cyxwiz::recurrent_detail
