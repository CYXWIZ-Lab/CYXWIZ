// The Length Regulator (TOFIX251 251.16): token vectors repeated by their
// durations in frames, as one alignment matrix and one batched matmul on the
// device (FastSpeech's length regulator; design tofix251_s16 section 4).

#include <cyxwiz/sequential.h>

#include <arrayfire.h>

#include <cmath>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz {

namespace {

[[noreturn]] void ThrowLengthRegulatorDeviceError(const char* what, const af::exception& e) {
    throw std::runtime_error(std::string("Length Regulator: ") + what + " failed on the ArrayFire device: " +
                             e.what());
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
    if (!(duration_scale >= 0.25f && duration_scale <= 4.0f)) {
        throw std::invalid_argument("The Length Regulator's duration scale must be between 0.25 and 4, got " +
                                    std::to_string(duration_scale));
    }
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
                                             PredictedForm predicted_form, float duration_scale) {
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
    if (!(duration_scale >= 0.25f && duration_scale <= 4.0f)) {
        throw std::invalid_argument("The Length Regulator's duration scale must be between 0.25 and 4, got " +
                                    std::to_string(duration_scale));
    }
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
        if (token_lengths) frames = af::select(token_lengths->Valid().GetSemanticArray() > 0.0, frames, 0.0);
        af::array durations = frames.as(s32);
        durations.eval();
        return Tensor::FromSemanticArray(durations, {batch, tokens});
    } catch (const af::exception& e) {
        ThrowLengthRegulatorDeviceError("the frames per token from the predicted durations", e);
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
                : SpeakDurations(inputs[2], token_lengths.get(), predicted_form_, duration_scale_).GetSemanticArray();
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
        ThrowLengthRegulatorDeviceError("the frames from the durations", e);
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
        ThrowLengthRegulatorDeviceError("the encodings' gradient", e);
    }
}

std::string LengthRegulatorModule::GetName() const {
    std::ostringstream name;
    name << "LengthRegulator(predicted=" << (predicted_form_ == PredictedForm::Log1p ? "log1p" : "frames")
         << ", duration_scale=" << duration_scale_ << ")";
    return name.str();
}

}  // namespace cyxwiz
