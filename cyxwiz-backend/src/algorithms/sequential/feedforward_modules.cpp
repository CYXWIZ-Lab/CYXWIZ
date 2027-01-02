#include <cyxwiz/sequential.h>
#include "../arrayfire_backend_utils.h"
#include "../arrayfire_host_values.h"
#include "../device_random.h"
#include <arrayfire.h>
#include <cmath>
#include <random>
#include <limits>
#include <stdexcept>
#include <utility>
#include "../arrayfire_matmul.h"

#ifdef max
#undef max
#endif

namespace cyxwiz {
// ============================================================================
// LinearModule Implementation
// ============================================================================

LinearModule::LinearModule(size_t in_features, size_t out_features, bool use_bias)
    : in_features_(in_features)
    , out_features_(out_features)
{
    layer_ = std::make_unique<LinearLayer>(in_features, out_features, use_bias);
}

// The layer keeps what its backward needs; the module keeps nothing.
Tensor LinearModule::Forward(const Tensor& input) {
    return layer_->Forward(input);
}

Tensor LinearModule::Backward(const Tensor& grad_output) {
    return layer_->Backward(grad_output);
}

Tensor LinearModule::ForwardSequence(const Tensor& input) {
    return layer_->ForwardSequence(input);
}

Tensor LinearModule::BackwardSequence(const Tensor& grad_output) {
    return layer_->BackwardSequence(grad_output);
}

Tensor LinearModule::ForwardSparseCsr(
    const LinearSparseCsrBatchView& input) {
    return layer_->ForwardSparseCsr(input);
}

void LinearModule::BackwardSparseCsr(
    const LinearSparseCsrBatchView& input,
    const Tensor& grad_output) {
    layer_->BackwardSparseCsr(input, grad_output);
}

std::map<std::string, Tensor> LinearModule::GetParameters() {
    return layer_->GetParameters();
}

void LinearModule::SetParameters(const std::map<std::string, Tensor>& params) {
    layer_->SetParameters(params);
}

std::map<std::string, Tensor> LinearModule::GetGradients() {
    return layer_->GetGradients();
}

void LinearModule::ReleaseGradients() { layer_->ReleaseGradients(); }

void LinearModule::SetGradients(Tensor weight_grad, Tensor bias_grad) {
    layer_->SetGradients(std::move(weight_grad), std::move(bias_grad));
}

std::string LinearModule::GetName() const {
    return "Linear(" + std::to_string(in_features_) + " -> " + std::to_string(out_features_) + ")";
}

// ============================================================================
// CosineDenseModule Implementation
// ============================================================================

CosineDenseModule::CosineDenseModule(size_t in_features, size_t classes, float scale)
    : layer_(std::make_unique<CosineDenseLayer>(in_features, classes, scale)) {}

Tensor CosineDenseModule::Forward(const Tensor& input) {
    return layer_->Forward(input);
}

Tensor CosineDenseModule::Backward(const Tensor& grad_output) {
    return layer_->Backward(grad_output);
}

// ============================================================================
// TimeDistributedDenseModule Implementation
// ============================================================================

TimeDistributedDenseModule::TimeDistributedDenseModule(size_t in_features,
                                                       size_t out_features,
                                                       bool use_bias)
    : linear_(in_features, out_features, use_bias)
    , in_features_(in_features)
    , out_features_(out_features) {}

Tensor TimeDistributedDenseModule::Forward(const Tensor& input) {
    input_shape_ = input.Shape();
    if (input_shape_.size() != 3) {
        throw std::runtime_error(
            "TimeDistributedDenseModule: input must be [batch, seq_len, features]");
    }
    if (input_shape_[2] != in_features_) {
        throw std::runtime_error(
            "TimeDistributedDenseModule: Input features mismatch. Expected " +
            std::to_string(in_features_) + ", got " +
            std::to_string(input_shape_[2]));
    }

    return linear_.ForwardSequence(input);
}

Tensor TimeDistributedDenseModule::Backward(const Tensor& grad_output) {
    if (input_shape_.size() != 3) {
        throw std::runtime_error(
            "TimeDistributedDenseModule: Backward called before Forward");
    }
    const auto& grad_shape = grad_output.Shape();
    if (grad_shape.size() != 3 ||
        grad_shape[0] != input_shape_[0] ||
        grad_shape[1] != input_shape_[1] ||
        grad_shape[2] != out_features_) {
        throw std::runtime_error(
            "TimeDistributedDenseModule: grad_output must be [batch, seq_len, out_features]");
    }

    return linear_.BackwardSequence(grad_output);
}

std::map<std::string, Tensor> TimeDistributedDenseModule::GetParameters() {
    return linear_.GetParameters();
}

void TimeDistributedDenseModule::SetParameters(
    const std::map<std::string, Tensor>& params) {
    linear_.SetParameters(params);
}

std::map<std::string, Tensor> TimeDistributedDenseModule::GetGradients() {
    return linear_.GetGradients();
}

void TimeDistributedDenseModule::ReleaseGradients() { linear_.ReleaseGradients(); }

std::string TimeDistributedDenseModule::GetName() const {
    return "TimeDistributedDense(" + std::to_string(in_features_) +
           " -> " + std::to_string(out_features_) + ")";
}

// ============================================================================
// EmbeddingModule Implementation
// ============================================================================
//
// EmbeddingLayer takes Int32 indices. Accept integer batches and exact
// integer-valued Float32 IDs from table loaders, preserving token order.

EmbeddingModule::EmbeddingModule(size_t num_embeddings, size_t embedding_dim,
                                 int padding_idx, float max_norm)
    : num_embeddings_(num_embeddings)
    , embedding_dim_(embedding_dim)
    , padding_idx_(padding_idx)
    , max_norm_(max_norm)
{
    if (num_embeddings_ < 2 ||
        num_embeddings_ > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(
            "EmbeddingModule: num_embeddings must be in [2, INT_MAX]");
    }
    if (embedding_dim_ < 1 ||
        embedding_dim_ > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(
            "EmbeddingModule: embedding_dim must be in [1, INT_MAX]");
    }
    if (padding_idx_ < -1 ||
        (padding_idx_ >= 0 &&
         static_cast<size_t>(padding_idx_) >= num_embeddings_)) {
        throw std::invalid_argument(
            "EmbeddingModule: padding_idx must be -1 or a valid token id");
    }
    if (!std::isfinite(max_norm_) || max_norm_ < 0.0f) {
        throw std::invalid_argument(
            "EmbeddingModule: max_norm must be finite and >= 0");
    }
    layer_ = std::make_unique<EmbeddingLayer>(
        static_cast<int>(num_embeddings),
        static_cast<int>(embedding_dim),
        padding_idx,
        max_norm);
}

Tensor EmbeddingModule::Forward(const Tensor& input) {
    layer_->InvalidateForward();

    // Convert [batch, seq_len] token IDs to int32. Most production batchers
    // still carry token IDs as float32, while sequence/synthetic paths use
    // integer tensors. Normalize both forms here so the model-facing contract
    // stays narrow.
    const auto& shape = input.Shape();
    if (shape.size() != 1 && shape.size() != 2) {
        throw std::runtime_error(
            "EmbeddingModule: input must be [sequence] or [batch, sequence]");
    }
    size_t total = 1;
    for (size_t d : shape) {
        if (d == 0 || total > std::numeric_limits<size_t>::max() / d) {
            throw std::runtime_error(
                "EmbeddingModule: input dimensions must be nonzero and bounded");
        }
        total *= d;
    }

    if (total > static_cast<size_t>(std::numeric_limits<int>::max()) / embedding_dim_) {
        throw std::invalid_argument("EmbeddingModule: output exceeds the device index range");
    }
    const DataType dtype = input.GetDataType();
    if (dtype != DataType::Float32 && dtype != DataType::Int32 && dtype != DataType::Int64) {
        throw std::runtime_error(
            "EmbeddingModule: input token ids must be Float32, Int32, or Int64");
    }
    const auto bad_id = [this](double value, size_t at) {
        return std::runtime_error(
            "EmbeddingModule: token id " + std::to_string(value) +
            " at position " + std::to_string(at) + " is not an integer in the vocabulary range [0, " +
            std::to_string(num_embeddings_) + ")");
    };
    // Small batcher and NumPy inputs often retain their original Int32
    // data after upload. Validate it without a device reduction or download.
    if (dtype == DataType::Int32 && total <= 4096 && input.HasCurrentHostData()) {
        const auto* ids = input.ReadData<int32_t>();
        for (size_t i = 0; i < total; ++i) {
            if (ids[i] < 0 || static_cast<size_t>(ids[i]) >= num_embeddings_) throw bad_id(ids[i], i);
        }
        return layer_->Forward(input);
    }
    Tensor int_input;
    try {
        // Ids are checked on the device: finite exact integers within the
        // vocabulary. One scalar comes back; the offending id is looked up
        // only when the check fails.
        const af::array ids = input.GetRowMajorFlatArray();
        double vocab_max = static_cast<double>(num_embeddings_) - 1.0;
        if (dtype == DataType::Float32) {
            // AF compares a scalar at the array's precision. Rounding up above
            // 2^24 would otherwise let an out-of-range ID reach the lookup.
            const float bound = static_cast<float>(vocab_max);
            if (bound > vocab_max) vocab_max = std::nextafter(bound, 0.0f);
        }
        af::array invalid = (ids < 0.0) || (ids > vocab_max);
        if (dtype == DataType::Float32) {
            invalid = invalid || af::isNaN(ids) || af::isInf(ids) || (af::trunc(ids) != ids);
        }
        // A scalar reduction suffices for a valid batch. Compiling the
        // scan kernels and building a list of positions is only useful on error.
        if (af::anyTrue<bool>(invalid)) {
            const af::array first_bad = af::where(af::flat(invalid));
            const Tensor position = Tensor::FromRowMajorFlatArray(first_bad(0), {1});
            const unsigned at = static_cast<unsigned>(position.ReadData<int64_t>()[0]);  // af::where: u32 -> Int64
            // Read in the device's precision: .as(f64) throws on devices
            // without float64 and hid this message behind that error.
            const double value = DeviceToHostValues(ids(at), "EmbeddingModule bad token id")[0];
            throw bad_id(value, at);
        }
        int_input = Tensor::FromRowMajorFlatArray(ids.as(s32), shape);
    } catch (const af::exception& e) {
        throw std::runtime_error(std::string("EmbeddingModule::Forward failed on the ArrayFire device: ") + e.what());
    }
    return layer_->Forward(int_input);
}

Tensor EmbeddingModule::Backward(const Tensor& grad_output) {
    // EmbeddingLayer::Backward returns an empty tensor because you
    // can't differentiate w.r.t. integer indices — but it DOES update
    // its own weight gradients internally. Propagating "nothing"
    // upstream is correct: Embedding is almost always the first
    // trainable layer, so there's no upstream tensor gradient anyway.
    return layer_->Backward(grad_output);
}

std::map<std::string, Tensor> EmbeddingModule::GetParameters() {
    return layer_->GetParameters();
}

void EmbeddingModule::SetParameters(const std::map<std::string, Tensor>& params) {
    layer_->SetParameters(params);
}

std::map<std::string, Tensor> EmbeddingModule::GetGradients() {
    return layer_->GetGradients();
}

void EmbeddingModule::ReleaseGradients() { layer_->ReleaseGradients(); }

void EmbeddingModule::LoadPretrainedWeights(const Tensor& weights, bool freeze) {
    layer_->LoadPretrainedWeights(weights, freeze);
    SetTrainable(!freeze);
}

std::string EmbeddingModule::GetName() const {
    return "Embedding(" + std::to_string(num_embeddings_) + " x " +
           std::to_string(embedding_dim_) + ")";
}

// ============================================================================
// SequenceFeatureFusionModule Implementation
// ============================================================================

namespace {

std::map<std::string, Tensor> FilterPrefixedParams(
    const std::map<std::string, Tensor>& params,
    const std::string& prefix) {
    std::map<std::string, Tensor> out;
    for (const auto& [key, tensor] : params) {
        if (key.rfind(prefix, 0) == 0) {
            out[key.substr(prefix.size())] = tensor;
        }
    }
    return out;
}

void AppendPrefixedParams(std::map<std::string, Tensor>& out,
                          std::map<std::string, Tensor> params,
                          const std::string& prefix) {
    for (auto& [key, tensor] : params) {
        out[prefix + key] = std::move(tensor);
    }
}

} // namespace

SequenceFeatureFusionModule::SequenceFeatureFusionModule(
    size_t word_num_embeddings,
    size_t word_embedding_dim,
    size_t pos_num_embeddings,
    size_t pos_embedding_dim,
    int word_padding_idx,
    int pos_padding_idx)
    : word_embedding_(word_num_embeddings, word_embedding_dim, word_padding_idx)
    , pos_embedding_(pos_num_embeddings, pos_embedding_dim, pos_padding_idx)
    , word_embedding_dim_(word_embedding_dim)
    , pos_embedding_dim_(pos_embedding_dim)
    , fused_embedding_dim_(word_embedding_dim + pos_embedding_dim) {
    if (word_num_embeddings < 2 || pos_num_embeddings < 2) {
        throw std::runtime_error(
            "SequenceFeatureFusionModule: vocabularies must have at least two entries");
    }
    if (word_embedding_dim_ < 1 || pos_embedding_dim_ < 1) {
        throw std::runtime_error(
            "SequenceFeatureFusionModule: embedding dimensions must be positive");
    }
}

Tensor SequenceFeatureFusionModule::Forward(const Tensor& input) {
    input_shape_ = input.Shape();
    if (input_shape_.size() != 3 || input_shape_[2] != 2) {
        throw std::runtime_error(
            "SequenceFeatureFusionModule: input must be [batch, seq_len, 2]");
    }

    const size_t batch = input_shape_[0];
    const size_t seq_len = input_shape_[1];
    // Column 0 holds word ids, column 1 POS ids; EmbeddingModule checks them.
    const Tensor word_tensor = input.Slice(2, 0, 1).Reshape({batch, seq_len});
    const Tensor pos_tensor = input.Slice(2, 1, 2).Reshape({batch, seq_len});
    Tensor word_emb = word_embedding_.Forward(word_tensor);
    Tensor pos_emb = pos_embedding_.Forward(pos_tensor);

    const auto& word_shape = word_emb.Shape();
    const auto& pos_shape = pos_emb.Shape();
    if (word_shape.size() != 3 || pos_shape.size() != 3 ||
        word_shape[0] != batch || pos_shape[0] != batch ||
        word_shape[1] != seq_len || pos_shape[1] != seq_len ||
        word_shape[2] != word_embedding_dim_ ||
        pos_shape[2] != pos_embedding_dim_) {
        throw std::runtime_error(
            "SequenceFeatureFusionModule: embedding output shape mismatch");
    }

    return Tensor::Cat({word_emb, pos_emb}, 2);
}

Tensor SequenceFeatureFusionModule::Backward(const Tensor& grad_output) {
    if (input_shape_.size() != 3) {
        throw std::runtime_error(
            "SequenceFeatureFusionModule: Backward called before Forward");
    }
    const auto& grad_shape = grad_output.Shape();
    if (grad_shape.size() != 3 ||
        grad_shape[0] != input_shape_[0] ||
        grad_shape[1] != input_shape_[1] ||
        grad_shape[2] != fused_embedding_dim_) {
        throw std::runtime_error(
            "SequenceFeatureFusionModule: grad_output shape mismatch");
    }

    const int word = static_cast<int>(word_embedding_dim_);
    const int fused = static_cast<int>(fused_embedding_dim_);
    const Tensor word_grad = grad_output.Slice(2, 0, word);
    const Tensor pos_grad = grad_output.Slice(2, word, fused);

    word_embedding_.Backward(word_grad);
    pos_embedding_.Backward(pos_grad);
    return Tensor();
}

std::map<std::string, Tensor> SequenceFeatureFusionModule::GetParameters() {
    std::map<std::string, Tensor> out;
    AppendPrefixedParams(out, word_embedding_.GetParameters(), "word.");
    AppendPrefixedParams(out, pos_embedding_.GetParameters(), "pos.");
    return out;
}

void SequenceFeatureFusionModule::SetParameters(
    const std::map<std::string, Tensor>& params) {
    word_embedding_.SetParameters(FilterPrefixedParams(params, "word."));
    pos_embedding_.SetParameters(FilterPrefixedParams(params, "pos."));
}

std::map<std::string, Tensor> SequenceFeatureFusionModule::GetGradients() {
    std::map<std::string, Tensor> out;
    AppendPrefixedParams(out, word_embedding_.GetGradients(), "word.");
    AppendPrefixedParams(out, pos_embedding_.GetGradients(), "pos.");
    return out;
}

void SequenceFeatureFusionModule::ReleaseGradients() {
    word_embedding_.ReleaseGradients();
    pos_embedding_.ReleaseGradients();
}

std::string SequenceFeatureFusionModule::GetName() const {
    return "SequenceFeatureFusion(word=" +
           std::to_string(word_embedding_dim_) + ", pos=" +
           std::to_string(pos_embedding_dim_) + ")";
}

// ============================================================================
// PositionalEncodingModule Implementation
// ============================================================================

PositionalEncodingModule::PositionalEncodingModule(
    size_t d_model,
    size_t max_sequence_length)
    : d_model_(d_model)
    , max_sequence_length_(max_sequence_length)
{
    if (d_model_ < 1) d_model_ = 1;
    if (max_sequence_length_ < 1) max_sequence_length_ = 1;
}

Tensor PositionalEncodingModule::Forward(const Tensor& input) {
    return ForwardAt(input, 0);
}

Tensor PositionalEncodingModule::ForwardIncremental(const Tensor& input, size_t position_offset) {
    return ForwardAt(input, position_offset);
}

Tensor PositionalEncodingModule::ForwardAt(const Tensor& input, size_t position_offset) {
    const auto& shape = input.Shape();
    if (input.GetDataType() != DataType::Float32 ||
        shape.size() != 3 ||
        shape[0] == 0 || shape[1] == 0 || shape[2] != d_model_) {
        throw std::runtime_error(
            "PositionalEncodingModule: input must be Float32 [batch, seq_len, d_model]");
    }
    if (position_offset > max_sequence_length_ || shape[1] > max_sequence_length_ - position_offset) {
        throw std::runtime_error("PositionalEncodingModule: sequence length " + std::to_string(shape[1]) +
                                 " at offset " + std::to_string(position_offset) +
                                 " exceeds max_sequence_length " + std::to_string(max_sequence_length_));
    }

    try {
        // Compute one sinusoidal table for this sequence on the selected
        // backend, in float64 where the device has it (the native formula's
        // precision) and float32 otherwise (Intel Iris Pro on OpenCL has no
        // float64), then add it to the model activations as Float32.
        const af::dtype precision = DeviceHasDouble() ? f64 : f32;
        const af::dim4 dims(1, static_cast<dim_t>(shape[1]), static_cast<dim_t>(d_model_));
        const af::array position = af::range(dims, 1, precision) + static_cast<double>(position_offset);
        const af::array dimension = af::range(dims, 2, precision);
        const af::array angle = position / af::pow(10000.0, 2.0 * af::floor(dimension / 2.0) /
                                                           static_cast<double>(d_model_));
        const af::array encoding = af::select(af::mod(dimension, 2.0) == 0.0,
                                               af::sin(angle), af::cos(angle)).as(f32);
        const af::array output = input.GetSemanticArray() +
            af::tile(encoding, af::dim4(static_cast<dim_t>(shape[0])));
        output.eval(); // Finish the lazy table/addition inside its fallback boundary.
        return Tensor::FromSemanticArray(output, shape);
    } catch (const af::exception& e) {
        throw std::runtime_error(std::string("PositionalEncodingModule::Forward failed on the ArrayFire device: ") + e.what());
    }
}

Tensor PositionalEncodingModule::Backward(const Tensor& grad_output) {
    return grad_output.Clone();
}

std::string PositionalEncodingModule::GetName() const {
    return "PositionalEncoding(d_model=" + std::to_string(d_model_) + ")";
}

// ============================================================================
// TiedOutputProjectionModule Implementation
// ============================================================================

TiedOutputProjectionModule::TiedOutputProjectionModule(EmbeddingModule& embedding, bool use_bias)
    : embedding_(embedding), use_bias_(use_bias) {
    if (use_bias_) {
        bias_ = Tensor::Zeros({embedding_.NumEmbeddings()});
        grad_bias_ = Tensor::Zeros({embedding_.NumEmbeddings()});
    }
}

Tensor TiedOutputProjectionModule::Forward(const Tensor& input) {
    cached_input_ = Tensor();
    const auto& shape = input.Shape();
    const size_t width = embedding_.EmbeddingDim();
    const size_t vocab = embedding_.NumEmbeddings();
    if (input.GetDataType() != DataType::Float32 || shape.size() != 3 || shape[2] != width) {
        throw std::runtime_error("TiedOutputProjection: input must be Float32 [batch, seq_len, embedding_dim]");
    }
    // Both the activations and the expanded logits must be device-indexable.
    constexpr size_t limit = (std::numeric_limits<int>::max)();
    if (!shape[0] || !shape[1] || shape[0] > limit / shape[1] / width ||
        shape[0] > limit / shape[1] / vocab) {
        throw std::invalid_argument("TiedOutputProjection: expected nonempty, indexable input and output");
    }
    try {
        const af::array x = input.GetSemanticArray();
        const dim_t rows = static_cast<dim_t>(shape[0] * shape[1]);
        af::array logits = cyxwiz::DeviceMatMul(af::moddims(x, rows, static_cast<dim_t>(width)),
                                      embedding_.GetLayer().GetWeight().GetSemanticArray(), AF_MAT_NONE, AF_MAT_TRANS);
        if (use_bias_) {
            logits = logits + af::tile(af::moddims(bias_.GetSemanticArray(), 1, static_cast<dim_t>(vocab)),
                                       af::dim4(rows));
        }
        logits = af::moddims(logits, af::dim4(x.dims(0), x.dims(1), static_cast<dim_t>(vocab)));
        logits.eval();
        auto result = Tensor::FromSemanticArray(logits, {shape[0], shape[1], vocab});
        // Keep the device activation only after a successful projection.
        cached_input_ = Tensor::FromSemanticArray(x, shape);
        return result;
    } catch (const af::exception& e) {
        throw std::runtime_error(std::string("TiedOutputProjectionModule::Forward failed on the ArrayFire device: ") + e.what());
    }
}

Tensor TiedOutputProjectionModule::Backward(const Tensor& grad_output) {
    const auto& shape = cached_input_.Shape();
    const size_t width = embedding_.EmbeddingDim();
    const size_t vocab = embedding_.NumEmbeddings();
    if (shape.size() != 3) {
        throw std::runtime_error("TiedOutputProjection: backward requires a successful forward");
    }
    if (grad_output.GetDataType() != DataType::Float32 ||
        grad_output.Shape() != std::vector<size_t>{shape[0], shape[1], vocab}) {
        throw std::runtime_error("TiedOutputProjection: expected a Float32 gradient matching the forward output");
    }
    try {
        const dim_t rows = static_cast<dim_t>(shape[0] * shape[1]);
        const af::array dy = af::moddims(grad_output.GetSemanticArray(), rows, static_cast<dim_t>(vocab));
        const af::array weight = embedding_.GetLayer().GetWeight().GetSemanticArray();
        const auto dims = af::dim4(static_cast<dim_t>(shape[0]), static_cast<dim_t>(shape[1]), static_cast<dim_t>(width));
        af::array dx = af::moddims(cyxwiz::DeviceMatMul(dy, weight), dims);
        dx.eval();
        auto result = Tensor::FromSemanticArray(dx, shape);
        if (use_bias_) {
            af::array db = af::flat(af::sum(dy, 0));
            db.eval();
            grad_bias_ = Tensor::FromSemanticArray(db, {vocab});
        }
        // A frozen lookup never consumes a pending table gradient. Its
        // hidden-state gradient and the projection bias still train.
        if (!embedding_.GetLayer().IsFrozen()) {
            const af::array x = af::moddims(cached_input_.GetSemanticArray(), rows, static_cast<dim_t>(width));
            af::array dweight = cyxwiz::DeviceMatMul(dy, x, AF_MAT_TRANS);
            dweight.eval();
            embedding_.GetLayer().AddPendingWeightGradient(Tensor::FromSemanticArray(dweight, {vocab, width}));
        }
        return result;
    } catch (const af::exception& e) {
        throw std::runtime_error(std::string("TiedOutputProjectionModule::Backward failed on the ArrayFire device: ") + e.what());
    }
}

std::map<std::string, Tensor> TiedOutputProjectionModule::GetParameters() {
    if (!use_bias_) return {};
    return {{"bias", bias_}};
}

void TiedOutputProjectionModule::SetParameters(const std::map<std::string, Tensor>& params) {
    const auto it = params.find("bias");
    if (use_bias_ && it != params.end()) {
        if (it->second.GetDataType() != DataType::Float32 ||
            it->second.Shape() != std::vector<size_t>{embedding_.NumEmbeddings()}) {
            throw std::invalid_argument("TiedOutputProjection bias must be Float32 [num_embeddings]");
        }
        cached_input_ = Tensor();
        bias_ = it->second;
    }
}

std::map<std::string, Tensor> TiedOutputProjectionModule::GetGradients() {
    if (!use_bias_) return {};
    return {{"bias", grad_bias_}};
}

void TiedOutputProjectionModule::ReleaseGradients() { grad_bias_ = Tensor(); }

std::string TiedOutputProjectionModule::GetName() const {
    return "TiedOutputProjection(" + std::to_string(embedding_.EmbeddingDim()) + " -> " +
           std::to_string(embedding_.NumEmbeddings()) + (use_bias_ ? ", bias" : "") + ")";
}

// ============================================================================
// LearnedPositionalEmbeddingModule Implementation
// ============================================================================

LearnedPositionalEmbeddingModule::LearnedPositionalEmbeddingModule(size_t d_model,
                                                                   size_t max_sequence_length)
    : d_model_(d_model), max_sequence_length_(max_sequence_length) {
    if (d_model_ < 1 || max_sequence_length_ < 1) {
        throw std::invalid_argument("LearnedPositionalEmbedding needs positive d_model and max_sequence_length");
    }
    if (max_sequence_length_ > static_cast<size_t>(std::numeric_limits<int32_t>::max()) / d_model_) {
        throw std::invalid_argument("LearnedPositionalEmbedding: table exceeds the device index range");
    }
    const std::vector<size_t> shape{max_sequence_length_, d_model_};
    try {
        af::array w = cyxwiz::DeviceNormal(af::dim4(static_cast<dim_t>(max_sequence_length_), static_cast<dim_t>(d_model_)), f32) * 0.02f;
        w.eval();
        weight_ = Tensor::FromSemanticArray(w, shape);
        grad_weight_ = Tensor::Zeros(shape);
        return;
    } catch (const af::exception& e) {
        throw std::runtime_error(std::string("LearnedPositionalEmbeddingModule::LearnedPositionalEmbeddingModule failed on the ArrayFire device: ") + e.what());
    }
}

Tensor LearnedPositionalEmbeddingModule::Forward(const Tensor& input) {
    return ForwardAt(input, 0);
}

Tensor LearnedPositionalEmbeddingModule::ForwardIncremental(const Tensor& input, size_t position_offset) {
    return ForwardAt(input, position_offset);
}

Tensor LearnedPositionalEmbeddingModule::ForwardAt(const Tensor& input, size_t position_offset) {
    cached_batch_ = cached_seq_len_ = 0;
    const auto& shape = input.Shape();
    if (input.GetDataType() != DataType::Float32 || shape.size() != 3 ||
        shape[0] == 0 || shape[1] == 0 || shape[2] != d_model_) {
        throw std::runtime_error("LearnedPositionalEmbedding: input must be Float32 [batch, seq_len, d_model]");
    }
    if (shape[0] > static_cast<size_t>(std::numeric_limits<int32_t>::max()) / shape[1] / d_model_) {
        throw std::invalid_argument("LearnedPositionalEmbedding: input exceeds the device index range");
    }
    if (position_offset > max_sequence_length_ || shape[1] > max_sequence_length_ - position_offset) {
        throw std::runtime_error("LearnedPositionalEmbedding: sequence length " + std::to_string(shape[1]) +
                                 " at offset " + std::to_string(position_offset) +
                                 " exceeds max_sequence_length " + std::to_string(max_sequence_length_));
    }
    try {
        const dim_t seq = static_cast<dim_t>(shape[1]);
        const double first = static_cast<double>(position_offset);
        const af::array table = weight_.GetSemanticArray()(af::seq(first, first + static_cast<double>(seq - 1)), af::span);
        const af::array output = input.GetSemanticArray() +
            af::tile(af::moddims(table, af::dim4(1, seq, static_cast<dim_t>(d_model_))),
                     af::dim4(static_cast<dim_t>(shape[0])));
        output.eval();
        auto result = Tensor::FromSemanticArray(output, shape);
        // Backward writes rows starting at zero. Nonzero decoding offsets
        // are inference only and must not train the wrong positions.
        if (position_offset == 0) {
            cached_batch_ = static_cast<int32_t>(shape[0]);
            cached_seq_len_ = static_cast<int32_t>(shape[1]);
        }
        return result;
    } catch (const af::exception& e) {
        throw std::runtime_error(std::string("LearnedPositionalEmbeddingModule::Forward failed on the ArrayFire device: ") + e.what());
    }
}

Tensor LearnedPositionalEmbeddingModule::Backward(const Tensor& grad_output) {
    const auto& shape = grad_output.Shape();
    if (!cached_seq_len_ || grad_output.GetDataType() != DataType::Float32 ||
        shape.size() != 3 || shape[0] != static_cast<size_t>(cached_batch_) ||
        shape[1] != static_cast<size_t>(cached_seq_len_) || shape[2] != d_model_) {
        throw std::runtime_error("LearnedPositionalEmbedding: backward shape does not match forward");
    }
    const std::vector<size_t> weight_shape{max_sequence_length_, d_model_};
    try {
        const dim_t seq = static_cast<dim_t>(shape[1]);
        const af::array used = af::moddims(af::sum(grad_output.GetSemanticArray(), 0),
                                           af::dim4(seq, static_cast<dim_t>(d_model_)));
        af::array grad = af::constant(0.0f, af::dim4(static_cast<dim_t>(max_sequence_length_),
                                                    static_cast<dim_t>(d_model_)));
        grad(af::seq(0, static_cast<double>(seq - 1)), af::span) = used;
        grad.eval();
        grad_weight_ = Tensor::FromSemanticArray(grad, weight_shape);
        return grad_output;
    } catch (const af::exception& e) {
        throw std::runtime_error(std::string("LearnedPositionalEmbeddingModule::Backward failed on the ArrayFire device: ") + e.what());
    }
}

std::map<std::string, Tensor> LearnedPositionalEmbeddingModule::GetParameters() {
    return {{"weight", weight_}};
}

void LearnedPositionalEmbeddingModule::SetParameters(const std::map<std::string, Tensor>& params) {
    const auto it = params.find("weight");
    if (it == params.end()) return;
    if (it->second.GetDataType() != DataType::Float32 ||
        it->second.Shape() != std::vector<size_t>{max_sequence_length_, d_model_}) {
        throw std::invalid_argument("LearnedPositionalEmbedding weight must be Float32 [max_sequence_length, d_model]");
    }
    cached_batch_ = cached_seq_len_ = 0;
    weight_ = it->second;
}

std::map<std::string, Tensor> LearnedPositionalEmbeddingModule::GetGradients() {
    return {{"weight", grad_weight_}};
}

void LearnedPositionalEmbeddingModule::ReleaseGradients() { grad_weight_ = Tensor(); }

std::string LearnedPositionalEmbeddingModule::GetName() const {
    return "LearnedPositionalEmbedding(max_len=" + std::to_string(max_sequence_length_) +
           ", d_model=" + std::to_string(d_model_) + ")";
}

} // namespace cyxwiz
