// The Length Regulator (TOFIX251 251.16): token vectors repeated by their
// durations in frames, as one alignment matrix and one batched matmul on the
// device (FastSpeech's length regulator; design tofix251_s16 section 4).
// Duration Average (TOFIX251 251.20b): one value per frame averaged over each
// token's frames, by the same matrix transposed.
// Monotonic Alignment (TOFIX251 251.16a): monotonic alignment search on the
// device, the durations the Length Regulator reads while training (design
// tofix251_s16 sections 12 and 14).

#include <cyxwiz/sequential.h>

#include "../arrayfire_eval.h"
#include "../arrayfire_launch_limits.h"

#include <arrayfire.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz {

namespace {

constexpr const char* kLengthRegulator = "Length Regulator";
constexpr const char* kDurationAverage = "Duration Average";
constexpr const char* kMonotonicAlignment = "Monotonic Alignment";

[[noreturn]] void ThrowDeviceError(const char* module, const char* what, const af::exception& e) {
    throw std::runtime_error(std::string(module) + ": " + what + " failed on the ArrayFire device: " + e.what());
}

std::string ShapeText(const std::vector<size_t>& shape) {
    std::string text = "[";
    for (size_t i = 0; i < shape.size(); ++i) text += (i ? ", " : "") + std::to_string(shape[i]);
    return text + "]";
}

// An input given this forward: a tensor with a shape and elements. Tensor()
// (no shape) is the graph runtime's "not wired".
bool HasValue(const Tensor& tensor) { return !tensor.Shape().empty() && tensor.NumElements() > 0; }

bool IsFloat(DataType type) { return type == DataType::Float32 || type == DataType::Float64; }

const char* TypeName(DataType type) {
    switch (type) {
        case DataType::Float32: return "float32";
        case DataType::Float64: return "float64";
        case DataType::Int32: return "int32";
        case DataType::Int64: return "int64";
        case DataType::UInt8: return "uint8";
    }
    return "another type";
}

void RequireDurationScale(float duration_scale) {
    if (!(duration_scale >= 0.25f && duration_scale <= 4.0f)) {
        throw std::invalid_argument("The Length Regulator's duration scale must be between 0.25 and 4, got " +
                                    std::to_string(duration_scale));
    }
}

// A [batch, frames, tokens], 1 where frame j falls in token t's span
// [end - d, end), end the inclusive sum of the durations up to t. A padded
// token (d = 0) has an empty span, so its column is 0; a frame past a row's
// sum has an all-zero row. `end` is af::accum(durations, 1), evaluated.
af::array AlignmentMatrix(const af::array& durations, const af::array& end, size_t frames) {
    const dim_t batch = durations.dims(0), tokens = durations.dims(1);
    const af::array first = af::moddims(end - durations, batch, 1, tokens);
    const af::array last = af::moddims(end, batch, 1, tokens);
    const af::array frame = af::range(af::dim4(batch, static_cast<dim_t>(frames), tokens), 1, s32);
    const unsigned repeat = static_cast<unsigned>(frames);
    return (frame >= af::tile(first, 1, repeat)) && (frame < af::tile(last, 1, repeat));
}

}  // namespace

LengthRegulatorModule::LengthRegulatorModule(PredictedForm predicted_form, float duration_scale)
    : predicted_form_(predicted_form), duration_scale_(duration_scale) {
    RequireDurationScale(duration_scale);
}

void LengthRegulatorModule::SetDurationScale(float duration_scale) {
    RequireDurationScale(duration_scale);
    duration_scale_ = duration_scale;
}

Tensor LengthRegulatorModule::Forward(const Tensor& /*input*/) {
    throw std::invalid_argument(
        "The Length Regulator needs its Encodings, Durations and Predicted durations inputs (ForwardInputs)");
}

Tensor LengthRegulatorModule::Backward(const Tensor& /*grad_output*/) {
    throw std::invalid_argument("The Length Regulator returns one gradient per input (BackwardInputs)");
}

void LengthRegulatorModule::SetSequenceLengthsAt(size_t slot, std::shared_ptr<const SequenceLengths> lengths) {
    if (slot == kTokenLengthsSlot) {
        token_lengths_ = std::move(lengths);
    } else if (slot == kFrameLengthsSlot) {
        frame_lengths_ = std::move(lengths);
    } else {
        throw std::out_of_range("The Length Regulator reads 2 lengths (tokens, frames), not slot " +
                                std::to_string(slot));
    }
}

Tensor LengthRegulatorModule::SpeakDurations(const Tensor& predicted, const SequenceLengths* token_lengths,
                                             PredictedForm predicted_form, float duration_scale,
                                             size_t max_frames) {
    const auto& shape = predicted.Shape();
    const bool trailing_one = shape.size() == 3 && shape[2] == 1;
    if ((shape.size() != 2 && !trailing_one) || shape[0] == 0 || shape[1] == 0) {
        throw std::invalid_argument(
            "The Length Regulator's Predicted durations must be [batch, tokens] or [batch, tokens, 1], got " +
            ShapeText(shape));
    }
    if (!IsFloat(predicted.GetDataType())) {
        throw std::invalid_argument(std::string("The Length Regulator's Predicted durations must be floating point (a "
                                                "duration head's output), got ") +
                                    TypeName(predicted.GetDataType()));
    }
    RequireDurationScale(duration_scale);
    const size_t batch = shape[0], tokens = shape[1];
    if (token_lengths && (token_lengths->Batch() != batch || token_lengths->MaxLength() != tokens)) {
        throw std::invalid_argument("The Length Regulator's token lengths are for [" +
                                    std::to_string(token_lengths->Batch()) + " rows, " +
                                    std::to_string(token_lengths->MaxLength()) + " tokens], its Predicted durations " +
                                    ShapeText(shape));
    }
    try {
        const Tensor rows = trailing_one ? predicted.Reshape({batch, tokens}) : predicted;
        const af::array p = rows.GetSemanticArray().as(f32);
        af::array frames = predicted_form == PredictedForm::Log1p ? af::expm1(p) : p;
        // af::round rounds halves away from zero; then at least one frame on
        // every real token (a double bound, never af::max with an int).
        frames = af::round(frames * static_cast<double>(duration_scale));
        frames = af::select(frames < 1.0, 1.0, frames);
        // Neither a NaN nor an infinity is a length. A finite prediction can
        // still be too large for a float (e^p): infinite frames, too many.
        af::array unusable = af::isNaN(p) || af::isInf(p);
        if (token_lengths) {
            const af::array real = token_lengths->Valid().GetSemanticArray() > 0.0;
            frames = af::select(real, frames, 0.0);
            unusable = unusable && real;
        }
        if (af::anyTrue<bool>(unusable)) {
            throw std::domain_error("The Length Regulator's Predicted durations hold values that are not finite "
                                    "numbers (NaN or infinity)");
        }
        // Summed as floats, before the cast to int32 that a large value would
        // overflow.
        const float longest = af::max<float>(af::flat(af::sum(frames, 1)));
        if (!(static_cast<double>(longest) <= static_cast<double>(max_frames))) {
            throw std::length_error("The Length Regulator's Predicted durations add up to " +
                                    (std::isfinite(longest) ? std::to_string(static_cast<long long>(longest))
                                                            : std::string("more than 1e38")) +
                                    " frames; at most " + std::to_string(max_frames) + " are made at once");
        }
        af::array durations = frames.as(s32);
        durations.eval();
        return Tensor::FromSemanticArray(durations, {batch, tokens});
    } catch (const af::exception& e) {
        ThrowDeviceError(kLengthRegulator, "the frames per token from the predicted durations", e);
    }
}

Tensor LengthRegulatorModule::ForwardInputs(const std::vector<Tensor>& inputs) {
    // The lengths serve this forward only.
    const std::shared_ptr<const SequenceLengths> token_lengths = std::move(token_lengths_);
    const std::shared_ptr<const SequenceLengths> frame_lengths = std::move(frame_lengths_);
    token_lengths_.reset();
    frame_lengths_.reset();
    if (inputs.size() != 3) {
        throw std::invalid_argument(
            "The Length Regulator needs 3 inputs (Encodings, Durations, Predicted durations), got " +
            std::to_string(inputs.size()));
    }
    const Tensor& encodings = inputs[0];
    const auto& shape = encodings.Shape();
    if (shape.size() != 3 || shape[0] == 0 || shape[1] == 0 || shape[2] == 0 || !IsFloat(encodings.GetDataType())) {
        throw std::invalid_argument("The Length Regulator's Encodings must be floating point [batch, tokens, "
                                    "features], got " +
                                    ShapeText(shape));
    }
    const size_t batch = shape[0], tokens = shape[1];
    for (const SequenceLengths* lengths : {token_lengths.get(), frame_lengths.get()}) {
        if (lengths && lengths->Batch() != batch) {
            throw std::invalid_argument("The Length Regulator was given lengths for " +
                                        std::to_string(lengths->Batch()) + " rows and a batch of " +
                                        std::to_string(batch));
        }
    }
    if (token_lengths && token_lengths->MaxLength() != tokens) {
        throw std::invalid_argument("The Length Regulator's token lengths are for " +
                                    std::to_string(token_lengths->MaxLength()) + " tokens, its Encodings have " +
                                    std::to_string(tokens));
    }
    const Tensor& given = inputs[1];
    if (HasValue(given)) {
        if (given.Shape() != std::vector<size_t>{batch, tokens}) {
            throw std::invalid_argument("The Length Regulator's Durations must be [batch, tokens] = " +
                                        ShapeText({batch, tokens}) + ", got " + ShapeText(given.Shape()));
        }
        if (given.GetDataType() != DataType::Int32 && given.GetDataType() != DataType::Int64) {
            throw std::invalid_argument(
                std::string("The Length Regulator's Durations must be whole frames (int32 or int64), got ") +
                TypeName(given.GetDataType()));
        }
    } else if (!HasValue(inputs[2])) {
        throw std::invalid_argument("The Length Regulator has neither Durations nor Predicted durations this "
                                    "forward: training reads Durations, Speak reads Predicted durations");
    }
    try {
        // Durations when given (training, Evaluate, Run Test); else Speak's
        // rule on the duration head's prediction.
        af::array durations =
            HasValue(given)
                ? given.GetSemanticArray().as(s32)
                : SpeakDurations(inputs[2], token_lengths.get(), predicted_form_, duration_scale_, max_speak_frames_)
                      .GetSemanticArray();
        durations.eval();
        af::array end = af::accum(durations, 1);
        end.eval();
        const af::array sums = af::flat(end.col(static_cast<int>(tokens - 1)));
        // The batch's frame count: the frames the output must match (no value
        // read back); without them (Speak) the longest row's, read once.
        size_t frames = 0;
        if (frame_lengths) {
            frames = frame_lengths->MaxLength();
        } else {
            const int longest = af::max<int>(sums);
            frames = longest > 0 ? static_cast<size_t>(longest) : 1;
        }
        // A row past the frame count is cut there (af::clamp: double bounds).
        af::array made = af::clamp(sums, 0.0, static_cast<double>(frames)).as(s32);
        made.eval();
        const af::dtype type = encodings.GetDataType() == DataType::Float64 ? f64 : f32;
        af::array alignment = AlignmentMatrix(durations, end, frames).as(type);
        alignment.eval();
        Tensor output = Tensor::FromArrayRowMajor3D(alignment).BatchMatMul(encodings);
        made_lengths_ = std::make_shared<const SequenceLengths>(Tensor::FromSemanticArray(made, {batch}), frames);
        durations_ = Tensor::FromSemanticArray(durations, {batch, tokens});
        frames_ = frames;
        encodings_shape_ = shape;
        return output;
    } catch (const af::exception& e) {
        ThrowDeviceError(kLengthRegulator, "the frames from the durations", e);
    }
}

std::vector<Tensor> LengthRegulatorModule::BackwardInputs(const Tensor& grad_output) {
    if (encodings_shape_.empty()) {
        throw std::runtime_error("The Length Regulator's backward needs a forward first");
    }
    const std::vector<size_t> expected{encodings_shape_[0], frames_, encodings_shape_[2]};
    if (grad_output.Shape() != expected) {
        throw std::invalid_argument("The Length Regulator's output gradient must be " + ShapeText(expected) +
                                    ", got " + ShapeText(grad_output.Shape()));
    }
    try {
        // dEncodings = A^T dFrames, A rebuilt from the forward's durations.
        // Whole frame counts have no gradient: Durations and Predicted get
        // none (empty tensors).
        const af::array durations = durations_.GetSemanticArray();
        af::array end = af::accum(durations, 1);
        end.eval();
        const af::dtype type = grad_output.GetDataType() == DataType::Float64 ? f64 : f32;
        af::array transposed = af::reorder(AlignmentMatrix(durations, end, frames_).as(type), 0, 2, 1);
        transposed.eval();
        return {Tensor::FromArrayRowMajor3D(transposed).BatchMatMul(grad_output), Tensor(), Tensor()};
    } catch (const af::exception& e) {
        ThrowDeviceError(kLengthRegulator, "the encodings' gradient", e);
    }
}

std::string LengthRegulatorModule::GetName() const {
    std::ostringstream name;
    name << "LengthRegulator(predicted=" << (predicted_form_ == PredictedForm::Log1p ? "log1p" : "frames")
         << ", duration_scale=" << duration_scale_ << ")";
    return name.str();
}

// ---------------------------------------------------------------------------
// Duration Average

namespace {

// Floating point [batch, steps] or [batch, steps, 1].
void RequirePerStep(const Tensor& tensor, const char* input, const char* steps) {
    const auto& shape = tensor.Shape();
    if (!(shape.size() == 2 || (shape.size() == 3 && shape[2] == 1)) || !IsFloat(tensor.GetDataType())) {
        throw std::invalid_argument(std::string("The Duration Average's ") + input + " must be floating point [batch, " +
                                    steps + "] or [batch, " + steps + ", 1], got " + TypeName(tensor.GetDataType()) +
                                    " " + ShapeText(shape));
    }
}

}  // namespace

Tensor DurationAverageModule::Forward(const Tensor& /*input*/) {
    throw std::invalid_argument(
        "The Duration Average needs its Values, Weights, Durations and Predicted inputs (ForwardInputs)");
}

Tensor DurationAverageModule::Backward(const Tensor& /*grad_output*/) {
    throw std::invalid_argument("The Duration Average returns one gradient per input (BackwardInputs)");
}

void DurationAverageModule::SetSequenceLengthsAt(size_t slot, std::shared_ptr<const SequenceLengths> lengths) {
    if (slot != kTokenLengthsSlot) {
        throw std::out_of_range("The Duration Average reads 1 lengths (tokens), not slot " + std::to_string(slot));
    }
    token_lengths_ = std::move(lengths);
}

void DurationAverageModule::SetPredictedShift(float shift) {
    if (!std::isfinite(shift)) {
        throw std::invalid_argument("The Duration Average's shift must be a finite number, got " + std::to_string(shift));
    }
    predicted_shift_ = shift;
}

Tensor DurationAverageModule::ForwardInputs(const std::vector<Tensor>& inputs) {
    // The lengths serve this forward only.
    const std::shared_ptr<const SequenceLengths> token_lengths = std::move(token_lengths_);
    token_lengths_.reset();
    if (inputs.size() != 4) {
        throw std::invalid_argument(
            "The Duration Average needs 4 inputs (Values, Weights, Durations, Predicted), got " +
            std::to_string(inputs.size()));
    }
    const Tensor &values = inputs[0], &weights = inputs[1], &durations = inputs[2], &predicted = inputs[3];

    if (!HasValue(values)) {
        if (!HasValue(predicted)) {
            throw std::invalid_argument("The Duration Average has neither Values nor Predicted this forward: "
                                        "training reads Values, Speak reads Predicted");
        }
        RequirePerStep(predicted, "Predicted", "tokens");
        const size_t batch = predicted.Shape()[0], tokens = predicted.Shape()[1];
        if (token_lengths && (token_lengths->Batch() != batch || token_lengths->MaxLength() != tokens)) {
            throw std::invalid_argument("The Duration Average's token lengths are for [" +
                                        std::to_string(token_lengths->Batch()) + " rows, " +
                                        std::to_string(token_lengths->MaxLength()) + " tokens], its Predicted " +
                                        ShapeText(predicted.Shape()));
        }
        try {
            const af::array p = predicted.Reshape({batch, tokens}).GetSemanticArray();
            af::array spoken = p + predicted_shift_;
            af::array unusable = af::isNaN(p) || af::isInf(p);
            if (token_lengths) {
                const af::array real = token_lengths->Valid().GetSemanticArray() > 0.0;
                spoken = af::select(real, spoken, 0.0);
                unusable = unusable && real;
            }
            if (af::anyTrue<bool>(unusable)) {
                throw std::domain_error("The Duration Average's Predicted holds values that are not finite numbers "
                                        "(NaN or infinity)");
            }
            spoken.eval();
            return Tensor::FromSemanticArray(spoken, {batch, tokens, 1});
        } catch (const af::exception& e) {
            ThrowDeviceError(kDurationAverage, "the prediction per token", e);
        }
    }

    RequirePerStep(values, "Values", "frames");
    const size_t batch = values.Shape()[0], frames = values.Shape()[1];
    if (HasValue(weights)) {
        RequirePerStep(weights, "Weights", "frames");
        if (weights.Shape()[0] != batch || weights.Shape()[1] != frames) {
            throw std::invalid_argument("The Duration Average's Weights must be one per frame of its Values " +
                                        ShapeText(values.Shape()) + ", got " + ShapeText(weights.Shape()));
        }
    }
    if (!HasValue(durations)) {
        throw std::invalid_argument("The Duration Average has Values and no Durations this forward");
    }
    if (durations.Shape().size() != 2 || durations.Shape()[0] != batch ||
        (durations.GetDataType() != DataType::Int32 && durations.GetDataType() != DataType::Int64)) {
        throw std::invalid_argument("The Duration Average's Durations must be whole frames (int32 or int64) [batch, "
                                    "tokens] for " +
                                    std::to_string(batch) + " rows, got " + TypeName(durations.GetDataType()) + " " +
                                    ShapeText(durations.Shape()));
    }
    try {
        const size_t tokens = durations.Shape()[1];
        const af::dtype type = values.GetDataType() == DataType::Float64 ? f64 : f32;
        const dim_t rows = static_cast<dim_t>(batch), steps = static_cast<dim_t>(frames);
        af::array counts = durations.GetSemanticArray().as(s32);
        counts.eval();
        af::array end = af::accum(counts, 1);
        end.eval();
        const af::array v = values.Reshape({batch, frames}).GetSemanticArray();
        const af::array w = HasValue(weights) ? weights.Reshape({batch, frames}).GetSemanticArray().as(type)
                                              : af::constant(1.0, rows, steps, type);
        // Selected, not multiplied by 0: a matmul reads every cell, and 0 x NaN
        // is NaN.
        const af::array owned = af::range(af::dim4(rows, steps), 1, s32) <
                                af::tile(end.col(static_cast<int>(tokens - 1)), 1, static_cast<unsigned>(frames));
        const af::array weight = af::select(owned, w, 0.0);
        af::array sums = af::join(2, af::select(weight != 0.0, v * weight, 0.0), weight);
        sums.eval();
        af::array transposed = af::reorder(AlignmentMatrix(counts, end, frames).as(type), 0, 2, 1);
        transposed.eval();
        const af::array totals = Tensor::FromArrayRowMajor3D(transposed)
                                     .BatchMatMul(Tensor::FromArrayRowMajor3D(sums))
                                     .GetSemanticArray();
        const af::array total_weight = totals(af::span, af::span, 1);
        const af::array weighs = total_weight != 0.0;
        af::array average =
            af::select(weighs, totals(af::span, af::span, 0) / af::select(weighs, total_weight, 1.0), 0.0);
        average.eval();
        return Tensor::FromSemanticArray(average, {batch, tokens, 1});
    } catch (const af::exception& e) {
        ThrowDeviceError(kDurationAverage, "the average per token", e);
    }
}

std::vector<Tensor> DurationAverageModule::BackwardInputs(const Tensor& /*grad_output*/) {
    return {Tensor(), Tensor(), Tensor(), Tensor()};
}

std::string DurationAverageModule::GetName() const { return "DurationAverage"; }

// ---------------------------------------------------------------------------
// Monotonic Alignment
//
// The recurrence is VITS's (monotonic_align/core.pyx), cell for cell, on the
// layout [tokens, batch] per frame (ArrayFire's first axis is the tokens), so
// one frame is one element-wise step over every token and row:
//
//   Q(j, t) = S(j, t) + max(Q(j-1, t), Q(j-1, t-1))     on the band 0 <= t <= j
//   Q(j, t) = -1e9                                       off it
//   Q(-1, 0) = 0, Q(-1, t > 0) = -1e9, Q(j-1, -1) = -1e9
//
// The cell t == j reads Q(j-1, j) = -1e9 (off the band at j-1): VITS's
// v_cur = max_neg when x == y; token 0 reads Q(j-1, -1) = -1e9: VITS's v_prev.
// The band's other side (tokens a row cannot finish from) is not masked: a
// cell on the band reads only cells on the band, as in VITS, which leaves
// them raw. Tokens past a row's own count are never read either. Each cell is
// the one float32 add of VITS's value[y, x] += max(v_prev, v_cur), so the same
// score gives the same path. The decision of frame j at token t is "move down
// a token": Q(j-1, t-1) > Q(j-1, t), strict, so a tie stays on the token
// (VITS's value[y-1, x] < value[y-1, x-1]).
//
// Several frames per evaluation. A frame needs its neighbour token from the
// frame before, and ArrayFire's lazy (JIT) kernels are element-wise only, so
// one frame at a time costs a shift kernel and an evaluation each frame. K
// frames are evaluated together instead: one gather gives K + 1 copies of the
// state, copy m holding Q(j-1, t-m); frame j+k's copy m comes element-wise from
// frame j+k-1's copies m and m+1 and the score shifted by m tokens, the cone
// narrowing by one copy a frame to Q(j+K-1, t). The K frames' decisions are
// packed into one float32 word per cell (bit k: frame j+k), and the new state
// and the word are evaluated in one kernel. The adds are the same adds in the
// same order, so every K gives the same durations (the level-1 test holds K =
// 1, 2, 3, 4 and 7 to one reference).
//
// K = 4 (kFramesPerEvaluation). One kernel reads the state, K gathered copies,
// K (K + 1) / 2 shifted score slices and the token index: 16 buffers at K = 4
// (46 at K = 8), each a pointer plus its dims and strides (about 72 to 80
// bytes), plus about 40 scalars and two outputs: about 1.5 KB. That fits with
// room the kernel parameter space of CUDA (4 KB) and of desktop OpenCL
// (NVIDIA 4352 bytes, AMD about 3.5 KB), where K = 8 would be at the limit;
// the JIT tree is about 3 K + 4 deep, far below ArrayFire's height limit (100;
// 50 on macOS OpenCL). A 1 KB argument budget holds K = 2. Bound the
// recurrence before constructing the expression, including explicit K
// overrides. The CPU backend has no kernel argument limit.
// Nothing here is timed: the bound for a faster path (pointer doubling
// or a custom kernel) is measured at 251.20.
//
// The backtrack goes the other way, K frames a chunk: one gather reads the
// chunk's decision words at the K tokens the path can be on (it moves down at
// most one token a frame), the K steps are element-wise over the rows, and
// each frame adds one to its token's count, only on a row's own frames.

namespace {

constexpr double kMaxNegative = -1e9;  // VITS's max_neg; float32 holds it exactly

// Each row's length as float32 [1, batch]; `fallback` for every row when
// there are no lengths.
af::array RowLengths(const SequenceLengths* lengths, size_t fallback, dim_t batch) {
    if (!lengths) return af::constant(static_cast<double>(fallback), 1, batch, f32);
    return af::moddims(lengths->Lengths().GetArray().as(f32), 1, batch);
}

void CheckLengths(const SequenceLengths* lengths, const char* what, size_t batch, size_t steps) {
    if (!lengths) return;
    if (lengths->Batch() != batch || lengths->MaxLength() != steps) {
        throw std::invalid_argument(std::string("Monotonic Alignment's ") + what + " lengths are for [" +
                                    std::to_string(lengths->Batch()) + " rows, " +
                                    std::to_string(lengths->MaxLength()) + " steps], its input has [" +
                                    std::to_string(batch) + " rows, " + std::to_string(steps) + " steps]");
    }
}

}  // namespace

Tensor MonotonicAlignmentModule::Forward(const Tensor& /*input*/) {
    throw std::invalid_argument("Monotonic Alignment needs its Means and Frames inputs (ForwardInputs)");
}

Tensor MonotonicAlignmentModule::Backward(const Tensor& /*grad_output*/) {
    throw std::invalid_argument("Monotonic Alignment returns one gradient per input (BackwardInputs)");
}

void MonotonicAlignmentModule::SetSequenceLengthsAt(size_t slot, std::shared_ptr<const SequenceLengths> lengths) {
    if (slot == kTokenLengthsSlot) {
        token_lengths_ = std::move(lengths);
    } else if (slot == kFrameLengthsSlot) {
        frame_lengths_ = std::move(lengths);
    } else {
        throw std::out_of_range("Monotonic Alignment reads 2 lengths (tokens, frames), not slot " +
                                std::to_string(slot));
    }
}

Tensor MonotonicAlignmentModule::AlignmentScore(const Tensor& means, const Tensor& frames) {
    const auto& mu_shape = means.Shape();
    const auto& y_shape = frames.Shape();
    if (mu_shape.size() != 3 || mu_shape[0] == 0 || mu_shape[1] == 0 || mu_shape[2] == 0 ||
        !IsFloat(means.GetDataType())) {
        throw std::invalid_argument("Monotonic Alignment's Means must be floating point [batch, tokens, features], "
                                    "got " +
                                    ShapeText(mu_shape) + " " + TypeName(means.GetDataType()));
    }
    if (y_shape.size() != 3 || y_shape[0] == 0 || y_shape[1] == 0 || y_shape[2] == 0 ||
        !IsFloat(frames.GetDataType())) {
        throw std::invalid_argument("Monotonic Alignment's Frames must be floating point [batch, frames, features], "
                                    "got " +
                                    ShapeText(y_shape) + " " + TypeName(frames.GetDataType()));
    }
    if (mu_shape[0] != y_shape[0] || mu_shape[2] != y_shape[2]) {
        throw std::invalid_argument("Monotonic Alignment's Means " + ShapeText(mu_shape) + " and Frames " +
                                    ShapeText(y_shape) + " need the same batch and the same features");
    }
    const size_t batch = mu_shape[0], tokens = mu_shape[1], features = mu_shape[2], frame_count = y_shape[1];
    try {
        // Grad-TTS's log prior: y_square - y_mu_double + mu_square + const,
        // y_mu_double = -(y . mu) exactly.
        const af::array mu = means.GetSemanticArray().as(f32);  // [batch, tokens, features]
        const af::array y = frames.GetSemanticArray().as(f32);  // [batch, frames, features]
        af::array mu_transposed = af::reorder(mu, 0, 2, 1);      // [batch, features, tokens]
        mu_transposed.eval();
        const Tensor y_mu = Tensor::FromArrayRowMajor3D(y).BatchMatMul(Tensor::FromArrayRowMajor3D(mu_transposed));
        const af::array y_square = -0.5 * af::sum(y * y, 2);                           // [batch, frames, 1]
        af::array mu_square = af::reorder(-0.5 * af::sum(mu * mu, 2), 0, 2, 1);        // [batch, 1, tokens]
        mu_square.eval();
        const double constant = -0.5 * static_cast<double>(features) * std::log(2.0 * std::acos(-1.0));
        af::array score = af::tile(y_square, 1, 1, static_cast<unsigned>(tokens)) + y_mu.GetSemanticArray() +
                          af::tile(mu_square, 1, static_cast<unsigned>(frame_count), 1) + constant;
        score.eval();
        return Tensor::FromSemanticArray(score, {batch, frame_count, tokens});
    } catch (const af::exception& e) {
        ThrowDeviceError(kMonotonicAlignment, "the score of the frames under the means", e);
    }
}

Tensor MonotonicAlignmentModule::BestPathDurations(const Tensor& score, const SequenceLengths* token_lengths,
                                                   const SequenceLengths* frame_lengths,
                                                   size_t frames_per_evaluation) {
    const auto& shape = score.Shape();
    if (shape.size() != 3 || shape[0] == 0 || shape[1] == 0 || shape[2] == 0 ||
        score.GetDataType() != DataType::Float32) {
        throw std::invalid_argument("Monotonic Alignment's score must be float32 [batch, frames, tokens], got " +
                                    ShapeText(shape) + " " + TypeName(score.GetDataType()));
    }
    if (frames_per_evaluation == 0 || frames_per_evaluation > kMaxFramesPerEvaluation) {
        throw std::invalid_argument("Monotonic Alignment evaluates 1 to " + std::to_string(kMaxFramesPerEvaluation) +
                                    " frames together, not " + std::to_string(frames_per_evaluation));
    }
    const size_t batch = shape[0], frames = shape[1], tokens = shape[2];
    CheckLengths(token_lengths, "token", batch, tokens);
    CheckLengths(frame_lengths, "frame", batch, frames);
    try {
        const dim_t rows = static_cast<dim_t>(batch), steps = static_cast<dim_t>(tokens);
        const auto group = detail::AlignmentFramesPerEvaluation(
            frames_per_evaluation, detail::SelectedKernelParameterBytes());
        const unsigned per = static_cast<unsigned>(group);
        const unsigned copies = static_cast<unsigned>((std::min)(group, frames));

        // The score as [tokens, batch, frames]: frame j is the slice
        // (span, span, j), a scalar index. shifted[m](t, b, j) = S(t - m, b, j)
        // (a circular shift: the tokens t < m are masked where it is read).
        af::array by_frame = af::reorder(score.GetSemanticArray(), 2, 0, 1);
        by_frame.eval();
        std::vector<af::array> shifted(copies);
        shifted[0] = by_frame;
        for (unsigned m = 1; m < copies; ++m) {
            shifted[m] = af::shift(by_frame, static_cast<int>(m));
            shifted[m].eval();
        }
        af::array token = af::range(af::dim4(steps, rows), 0, f32);
        token.eval();
        // Where copy m of the state reads: Q(max(t - m, 0), b), flat.
        af::array gather;
        {
            const af::dim4 dims(steps, rows, static_cast<dim_t>(per) + 1);
            const af::array from = af::range(dims, 0, s32) - af::range(dims, 2, s32);
            gather = af::flat(af::select(from < 0, 0.0, from) + af::range(dims, 1, s32) * static_cast<int>(tokens));
            gather.eval();
        }

        // Forward: Q(-1, t) = 0 at token 0, -1e9 elsewhere.
        af::array state = af::select(token > 0.5, af::constant(kMaxNegative, steps, rows, f32), 0.0);
        state.eval();
        std::vector<af::array> decisions;
        decisions.reserve((frames + per - 1) / per);
        for (size_t first = 0; first < frames; first += per) {
            const size_t count = (std::min)(static_cast<size_t>(per), frames - first);
            const af::array gathered =
                af::moddims(af::lookup(af::flat(state), gather), steps, rows, static_cast<dim_t>(per) + 1);
            // level[m](t) = Q(j-1, t-m), -1e9 for t < m.
            std::vector<af::array> level;
            level.reserve(count + 1);
            level.push_back(state);
            for (size_t m = 1; m <= count; ++m) {
                const af::array copy = gathered(af::span, af::span, static_cast<int>(m));
                level.push_back(af::select(token < static_cast<double>(m), kMaxNegative, copy));
            }
            af::array packed;
            for (size_t k = 0; k < count; ++k) {
                const double frame = static_cast<double>(first + k);
                // Frame j moves down a token where Q(j-1, t-1) > Q(j-1, t).
                const af::array moves = (level[1] > level[0]).as(f32) * std::ldexp(1.0, static_cast<int>(k));
                packed = k == 0 ? moves : packed + moves;
                std::vector<af::array> next;
                next.reserve(count - k);
                for (size_t m = 0; m + k < count; ++m) {
                    const af::array frame_score = shifted[m](af::span, af::span, static_cast<int>(first + k));
                    const af::array value = frame_score + (af::max)(level[m], level[m + 1]);
                    const af::array on_band =
                        token >= static_cast<double>(m) && token <= frame + static_cast<double>(m);
                    next.push_back(af::select(on_band, value, kMaxNegative));
                }
                level = std::move(next);
            }
            state = level.front();  // Q(first + count - 1, t)
            EvalArrays(state, packed);
            decisions.push_back(packed);
        }

        // Backtrack: from each row's last token at its last frame.
        const af::array row_frames = RowLengths(frame_lengths, frames, rows);
        af::array index = RowLengths(token_lengths, tokens, rows) - 1.0;
        index.eval();
        af::array counts = af::constant(0.0, steps, rows, f32);
        const af::array offset = af::range(af::dim4(static_cast<dim_t>(per), rows), 0, f32);
        const af::array row_start =
            af::range(af::dim4(static_cast<dim_t>(per), rows), 1, f32) * static_cast<double>(tokens);
        for (size_t chunk = decisions.size(); chunk-- > 0;) {
            const size_t first = chunk * per;
            const size_t count = (std::min)(static_cast<size_t>(per), frames - first);
            // The chunk's words at tokens index - m (m < K; clamped at token 0).
            af::array at = af::tile(index, per) - offset;
            at = (af::select(at < 0.0, 0.0, at) + row_start).as(s32);
            at.eval();
            const af::array window = af::moddims(af::lookup(af::flat(decisions[chunk]), af::flat(at)),
                                                 static_cast<dim_t>(per), rows);
            af::array moved = af::constant(0.0, 1, rows, f32);
            for (size_t step = 0; step < count; ++step) {
                const size_t k = count - 1 - step;
                const double frame = static_cast<double>(first + k);
                const af::array current = index - moved;
                const af::array active = row_frames > frame;
                counts = counts + (token == af::tile(current, static_cast<unsigned>(tokens)) &&
                                   af::tile(active, static_cast<unsigned>(tokens)))
                                      .as(f32);
                af::array word = window.row(0);
                for (size_t m = 1; m <= step; ++m) {
                    const af::array row_word = window.row(static_cast<int>(m));
                    word = af::select(moved == static_cast<double>(m), row_word, word);
                }
                // Bit k of the word, by exact float steps (a power-of-two
                // scale and floors).
                const af::array high = af::floor(word * std::ldexp(1.0, -static_cast<int>(k)));
                const af::array bit = high - 2.0 * af::floor(high * 0.5);
                moved = moved + (bit > 0.5 && current > 0.5 && active).as(f32);
            }
            index = index - moved;
            counts.eval();
            index.eval();
        }
        af::array durations = af::transpose(counts).as(s32);  // [batch, tokens]
        durations.eval();
        return Tensor::FromSemanticArray(durations, {batch, tokens});
    } catch (const af::exception& e) {
        ThrowDeviceError(kMonotonicAlignment, "the best path of tokens over frames", e);
    }
}

Tensor MonotonicAlignmentModule::ForwardInputs(const std::vector<Tensor>& inputs) {
    // The lengths serve this forward only.
    const std::shared_ptr<const SequenceLengths> token_lengths = std::move(token_lengths_);
    const std::shared_ptr<const SequenceLengths> frame_lengths = std::move(frame_lengths_);
    token_lengths_.reset();
    frame_lengths_.reset();
    if (inputs.size() != 2) {
        throw std::invalid_argument("Monotonic Alignment needs 2 inputs (Means, Frames), got " +
                                    std::to_string(inputs.size()));
    }
    const Tensor score = AlignmentScore(inputs[0], inputs[1]);
    return BestPathDurations(score, token_lengths.get(), frame_lengths.get(), kFramesPerEvaluation);
}

std::vector<Tensor> MonotonicAlignmentModule::BackwardInputs(const Tensor& /*grad_output*/) {
    // An argmax: no gradient reaches the Means or the Frames (Grad-TTS runs it
    // under no_grad). The Means learn through the prior loss.
    return {Tensor(), Tensor()};
}

std::string MonotonicAlignmentModule::GetName() const { return "MonotonicAlignment"; }

}  // namespace cyxwiz
