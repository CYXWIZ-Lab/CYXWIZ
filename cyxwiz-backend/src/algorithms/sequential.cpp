#include <cyxwiz/sequential.h>
#include <cyxwiz/debug_hooks.h>
#include <cyxwiz/device_memory.h>
#include <cyxwiz/layers/linear.h>
#include <cyxwiz/activations/relu.h>
#include <cyxwiz/activations/sigmoid.h>
#include <cyxwiz/activations/tanh.h>
#include <cyxwiz/activation.h>  // For LeakyReLUActivation, ELUActivation, GELUActivation, etc.
#include <spdlog/spdlog.h>
#include <nlohmann/json.hpp>
#include <cmath>
#include <cstdlib>
#include <random>
#include <algorithm>
#include <fstream>
#include <sstream>
#include <atomic>
#include <chrono>
#include <ctime>
#include <filesystem>
#include <utility>

#include <arrayfire.h>

namespace cyxwiz {

namespace {

std::string ShapeToStringForTrace(const std::vector<size_t>& shape) {
    std::ostringstream out;
    out << '[';
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i) {
            out << ',';
        }
        out << shape[i];
    }
    out << ']';
    return out.str();
}

// TOFIX118 P8 profiling: with CYXWIZ_PROFILE_STAGE_SYNC=1 and a trace
// listener, wait for the device before timing each layer so the duration is
// the layer's device work, not its dispatch.
void ProfileLayerFence() {
    static const bool enabled = [] {
        const char* value = std::getenv("CYXWIZ_PROFILE_STAGE_SYNC");
        return value && *value && std::string(value) != "0";
    }();
    if (enabled) af::sync();
}

void EmitModelLayerTrace(const char* stage,
                         size_t layer_index,
                         const std::string& layer_name,
                         const std::vector<size_t>& input_shape,
                         const std::vector<size_t>& output_shape,
                         float duration_ms) {
    std::ostringstream message;
    message << "layer=" << layer_index
            << " name=" << layer_name
            << " input=" << ShapeToStringForTrace(input_shape)
            << " output=" << ShapeToStringForTrace(output_shape)
            << " duration_ms=" << duration_ms;
    BackendDebugHooks::EmitDebugEvent(stage, message.str());
}

} // namespace

// ============================================================================
// SequentialModel Implementation
// ============================================================================

// The input goes to the first module as it is: modules take their input by
// const reference and keep what their backward needs, so a copy here would
// only copy a host batch again (a Tensor copy copies the host buffer).
Tensor SequentialModel::Forward(const Tensor& input) {
    return ForwardModules(input, 0, modules_.size());
}

Tensor SequentialModel::ForwardModules(const Tensor& input, size_t first, size_t end) {
    end = (std::min)(end, modules_.size());
    if (first >= end) return input;

    const bool trace_layers = BackendDebugHooks::HasDebugEventCallback();
    Tensor current;
    for (size_t i = first; i < end; ++i) {
        auto& module = modules_[i];
        const Tensor& layer_input = i == first ? input : current;
        const auto input_shape = trace_layers ? layer_input.Shape() : std::vector<size_t>{};
        const auto layer_start = std::chrono::steady_clock::now();
        current = module->Forward(layer_input);
        if (trace_layers) {
            ProfileLayerFence();
            const auto duration_ms = std::chrono::duration<float, std::milli>(
                std::chrono::steady_clock::now() - layer_start).count();
            EmitModelLayerTrace("ModelForward", i, module->GetName(),
                                input_shape, current.Shape(), duration_ms);
        }
        if (forward_observer_) forward_observer_(i, *module, current);
        BoundKeptDeviceMemory();
    }

    return current;
}

Tensor SequentialModel::TraceModules(bool backward, size_t first, size_t end, const Tensor& input,
                                     const std::function<Tensor()>& work) {
    if (!BackendDebugHooks::HasDebugEventCallback()) return work();
    const auto input_shape = input.Shape();
    const auto start = std::chrono::steady_clock::now();
    Tensor output = work();
    ProfileLayerFence();
    const auto duration_ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - start).count();
    // One name for the span, without spaces (a trace listener reads a field to the next space)
    const std::string name = "FusedModules(" + std::to_string(first) + "-" + std::to_string(end - 1) + ")";
    EmitModelLayerTrace(backward ? "ModelBackward" : "ModelForward", first, name, input_shape, output.Shape(),
                        duration_ms);
    return output;
}

bool SequentialModel::SupportsIncrementalDecoding() const {
    if (modules_.empty()) return false;
    for (const auto& module : modules_) {
        if (module->GetIncrementalDecoding() == Module::IncrementalDecoding::Unsupported) return false;
    }
    return true;
}

Tensor SequentialModel::ForwardIncremental(const Tensor& input, size_t position_offset) {
    if (!SupportsIncrementalDecoding()) {
        throw std::runtime_error("SequentialModel: a module does not support incremental decoding");
    }
    if (position_offset == 0) ResetIncrementalState();
    Tensor current = input;
    for (auto& module : modules_) {
        current = module->GetIncrementalDecoding() == Module::IncrementalDecoding::Stateful
            ? module->ForwardIncremental(current, position_offset)
            : module->Forward(current);
    }
    return current;
}

void SequentialModel::ResetIncrementalState() {
    for (auto& module : modules_) module->ResetIncrementalState();
}

bool SequentialModel::SupportsSparseCsrInput() const {
    return !modules_.empty() &&
           dynamic_cast<const LinearModule*>(modules_.front().get()) != nullptr;
}

Tensor SequentialModel::ForwardSparseCsr(
    const LinearSparseCsrBatchView& input) {
    auto* first = modules_.empty()
        ? nullptr
        : dynamic_cast<LinearModule*>(modules_.front().get());
    if (first == nullptr) {
        throw std::runtime_error(
            "SequentialModel sparse CSR input requires Linear as the first module");
    }

    const bool trace_layers = BackendDebugHooks::HasDebugEventCallback();
    const auto first_start = std::chrono::steady_clock::now();
    Tensor current = first->ForwardSparseCsr(input);
    if (trace_layers) {
        const auto duration_ms = std::chrono::duration<float, std::milli>(
            std::chrono::steady_clock::now() - first_start).count();
        EmitModelLayerTrace(
            "ModelForwardSparseCsr",
            0,
            first->GetName(),
            {input.rows, input.columns},
            current.Shape(),
            duration_ms);
    }

    for (size_t index = 1; index < modules_.size(); ++index) {
        auto& module = modules_[index];
        const auto input_shape = trace_layers
            ? current.Shape()
            : std::vector<size_t>{};
        const auto layer_start = std::chrono::steady_clock::now();
        current = module->Forward(current);
        if (trace_layers) {
            ProfileLayerFence();
            const auto duration_ms = std::chrono::duration<float, std::milli>(
                std::chrono::steady_clock::now() - layer_start).count();
            EmitModelLayerTrace(
                "ModelForward",
                index,
                module->GetName(),
                input_shape,
                current.Shape(),
                duration_ms);
        }
    }
    return current;
}

Tensor SequentialModel::Backward(const Tensor& grad_output) {
    return BackwardModules(grad_output, 0, modules_.size());
}

Tensor SequentialModel::BackwardModules(const Tensor& grad_output, size_t first, size_t end) {
    end = (std::min)(end, modules_.size());
    if (first >= end) return grad_output;

    // Backward through modules in reverse order; the last module reads
    // grad_output as it is (no copy, as in Forward)
    const bool trace_layers = BackendDebugHooks::HasDebugEventCallback();
    Tensor grad;
    for (size_t i = end; i-- > first;) {
        const Tensor& layer_grad = i + 1 == end ? grad_output : grad;
        const auto input_shape = trace_layers ? layer_grad.Shape() : std::vector<size_t>{};
        const auto layer_start = std::chrono::steady_clock::now();
        grad = modules_[i]->Backward(layer_grad);
        if (trace_layers) {
            ProfileLayerFence();
            const auto duration_ms = std::chrono::duration<float, std::milli>(
                std::chrono::steady_clock::now() - layer_start).count();
            EmitModelLayerTrace("ModelBackward", i, modules_[i]->GetName(), input_shape, grad.Shape(), duration_ms);
        }
        BoundKeptDeviceMemory();
    }

    return grad;
}

void SequentialModel::BackwardSparseCsr(
    const LinearSparseCsrBatchView& input,
    const Tensor& grad_output) {
    auto* first = modules_.empty()
        ? nullptr
        : dynamic_cast<LinearModule*>(modules_.front().get());
    if (first == nullptr) {
        throw std::runtime_error(
            "SequentialModel sparse CSR input requires Linear as the first module");
    }

    const bool trace_layers = BackendDebugHooks::HasDebugEventCallback();
    const int last = static_cast<int>(modules_.size()) - 1;
    Tensor grad;
    for (int index = last;
         index >= 1;
         --index) {
        const Tensor& layer_grad = index == last ? grad_output : grad;
        const auto input_shape = trace_layers
            ? layer_grad.Shape()
            : std::vector<size_t>{};
        const auto layer_start = std::chrono::steady_clock::now();
        grad = modules_[static_cast<size_t>(index)]->Backward(layer_grad);
        if (trace_layers) {
            const auto duration_ms = std::chrono::duration<float, std::milli>(
                std::chrono::steady_clock::now() - layer_start).count();
            EmitModelLayerTrace(
                "ModelBackward",
                static_cast<size_t>(index),
                modules_[static_cast<size_t>(index)]->GetName(),
                input_shape,
                grad.Shape(),
                duration_ms);
        }
    }

    const Tensor& first_grad = last == 0 ? grad_output : grad;
    const auto layer_start = std::chrono::steady_clock::now();
    first->BackwardSparseCsr(input, first_grad);
    if (trace_layers) {
        const auto duration_ms = std::chrono::duration<float, std::milli>(
            std::chrono::steady_clock::now() - layer_start).count();
        EmitModelLayerTrace(
            "ModelBackwardSparseCsr",
            0,
            first->GetName(),
            first_grad.Shape(),
            {},
            duration_ms);
    }
}

std::map<std::string, Tensor> SequentialModel::GetParameters() {
    std::map<std::string, Tensor> all_params;

    // Frozen layers are part of the model: a checkpoint, an export or a
    // comparison that left them out would lose their weights.
    for (size_t i = 0; i < modules_.size(); ++i) {
        if (!modules_[i]->HasParameters()) continue;
        auto params = modules_[i]->GetParameters();
        for (auto& [key, tensor] : params) {
            all_params["layer" + std::to_string(i) + "." + key] = tensor;
        }
    }

    return all_params;
}

std::map<std::string, Tensor> SequentialModel::GetTrainableParameters() {
    std::map<std::string, Tensor> trainable;

    for (size_t i = 0; i < modules_.size(); ++i) {
        if (!modules_[i]->HasParameters() || !modules_[i]->IsTrainable()) continue;
        auto params = modules_[i]->GetParameters();
        for (auto& [key, tensor] : params) {
            trainable["layer" + std::to_string(i) + "." + key] = tensor;
        }
    }

    return trainable;
}

std::vector<ModelStateEntry> SequentialModel::GetState() {
    std::vector<ModelStateEntry> state;
    for (size_t i = 0; i < modules_.size(); ++i) {
        Module& module = *modules_[i];
        if (!module.HasParameters()) continue;
        const std::vector<std::string> statistics = module.GetStateNames();
        // A statistic stays one in a frozen layer: a training forward pass
        // still moves it.
        for (auto& [key, tensor] : module.GetParameters()) {
            ModelStateEntry entry;
            entry.name = "layer" + std::to_string(i) + "." + key;
            entry.value = tensor;
            if (std::find(statistics.begin(), statistics.end(), key) != statistics.end()) {
                entry.role = ModelStateRole::Statistic;
            } else if (!module.IsTrainable()) {
                entry.role = ModelStateRole::Frozen;
            }
            state.push_back(std::move(entry));
        }
    }
    return state;
}

void SequentialModel::SetParameters(const std::map<std::string, Tensor>& params) {
    // Group parameters by layer index
    std::map<size_t, std::map<std::string, Tensor>> layer_params;

    for (const auto& [key, tensor] : params) {
        // Parse "layerN.param_name"
        if (key.substr(0, 5) == "layer") {
            size_t dot_pos = key.find('.');
            if (dot_pos != std::string::npos) {
                size_t layer_idx = std::stoul(key.substr(5, dot_pos - 5));
                std::string param_name = key.substr(dot_pos + 1);
                layer_params[layer_idx][param_name] = tensor;
            }
        }
    }

    // Set parameters for each layer
    for (auto& [layer_idx, layer_param_map] : layer_params) {
        if (layer_idx < modules_.size()) {
            modules_[layer_idx]->SetParameters(layer_param_map);
        }
    }
}

std::map<std::string, Tensor> SequentialModel::GetGradients() {
    std::map<std::string, Tensor> all_grads;

    for (size_t i = 0; i < modules_.size(); ++i) {
        // Skip frozen layers - don't need their gradients
        if (modules_[i]->HasParameters() && modules_[i]->IsTrainable()) {
            auto grads = modules_[i]->GetGradients();
            for (auto& [key, tensor] : grads) {
                all_grads["layer" + std::to_string(i) + "." + key] = tensor;
            }
        }
    }

    return all_grads;
}

std::set<std::string> SequentialModel::GetStateParameterNames() const {
    std::set<std::string> names;
    // The same modules GetParameters reports.
    for (size_t i = 0; i < modules_.size(); ++i) {
        if (!modules_[i]->HasParameters()) continue;
        for (const auto& name : modules_[i]->GetStateNames()) names.insert("layer" + std::to_string(i) + "." + name);
    }
    return names;
}

std::set<std::string> SequentialModel::GetFrozenParameterNames() const {
    std::set<std::string> names;
    for (size_t i = 0; i < modules_.size(); ++i) {
        if (!modules_[i]->HasParameters() || modules_[i]->IsTrainable()) continue;
        for (const auto& [key, tensor] : modules_[i]->GetParameters()) {
            names.insert("layer" + std::to_string(i) + "." + key);
        }
    }
    return names;
}

void SequentialModel::UpdateParameters(Optimizer* optimizer) {
    if (!optimizer) {
        spdlog::error("SequentialModel::UpdateParameters: No optimizer provided");
        return;
    }

    // Frozen layers are neither stepped nor written back.
    auto params = GetTrainableParameters();
    auto grads = GetGradients();

    optimizer->Step(params, grads);

    SetParameters(params);
}

void SequentialModel::SetTraining(bool training) {
    for (auto& module : modules_) {
        module->SetTraining(training);
    }
}

void SequentialModel::Summary() const {
    spdlog::info("SequentialModel Summary:");
    spdlog::info("========================");
    for (size_t i = 0; i < modules_.size(); ++i) {
        std::string frozen_marker = modules_[i]->IsTrainable() ? "" : " [FROZEN]";
        spdlog::info("  [{}] {}{}", i, modules_[i]->GetName(), frozen_marker);
    }
    spdlog::info("========================");
}

// ============================================================================
// Transfer Learning Methods
// ============================================================================

void SequentialModel::FreezeLayer(size_t layer_idx) {
    if (layer_idx < modules_.size()) {
        modules_[layer_idx]->Freeze();
        spdlog::debug("SequentialModel: Froze layer {} ({})", layer_idx, modules_[layer_idx]->GetName());
    }
}

void SequentialModel::FreezeUpTo(size_t layer_idx) {
    size_t limit = layer_idx < modules_.size() ? layer_idx : modules_.size();
    for (size_t i = 0; i < limit; ++i) {
        modules_[i]->Freeze();
    }
    if (layer_idx > 0) {
        spdlog::debug("SequentialModel: Froze layers 0 to {}", layer_idx - 1);
    }
}

void SequentialModel::FreezeExceptLast(size_t n) {
    if (modules_.size() > n) {
        FreezeUpTo(modules_.size() - n);
        spdlog::debug("SequentialModel: Froze all except last {} layers", n);
    }
}

void SequentialModel::UnfreezeAll() {
    for (auto& module : modules_) {
        module->Unfreeze();
    }
    spdlog::debug("SequentialModel: Unfroze all layers");
}

bool SequentialModel::IsLayerTrainable(size_t layer_idx) const {
    if (layer_idx < modules_.size()) {
        return modules_[layer_idx]->IsTrainable();
    }
    return false;
}

// ============================================================================
// Factory Function
// ============================================================================

std::unique_ptr<Module> CreateModule(
    ModuleType type,
    const std::map<std::string, std::string>& params)
{
    switch (type) {
        case ModuleType::Linear: {
            size_t in_features = 0;
            size_t out_features = 0;
            bool use_bias = true;

            if (params.count("in_features")) {
                in_features = std::stoul(params.at("in_features"));
            }
            if (params.count("out_features")) {
                out_features = std::stoul(params.at("out_features"));
            }
            if (params.count("units")) {
                out_features = std::stoul(params.at("units"));
            }
            if (params.count("use_bias")) {
                use_bias = params.at("use_bias") == "true";
            }

            if (in_features == 0 || out_features == 0) {
                spdlog::error("CreateModule: Linear requires in_features and out_features");
                return nullptr;
            }

            return std::make_unique<LinearModule>(in_features, out_features, use_bias);
        }

        case ModuleType::ReLU:
            return std::make_unique<ReLUModule>();

        case ModuleType::Sigmoid:
            return std::make_unique<SigmoidModule>();

        case ModuleType::Tanh:
            return std::make_unique<TanhModule>();

        case ModuleType::Softmax: {
            int dim = -1;
            if (params.count("dim")) {
                dim = std::stoi(params.at("dim"));
            }
            return std::make_unique<SoftmaxModule>(dim);
        }

        case ModuleType::Dropout: {
            float p = 0.5f;
            if (params.count("p")) {
                p = std::stof(params.at("p"));
            }
            if (params.count("rate")) {
                p = std::stof(params.at("rate"));
            }
            return std::make_unique<DropoutModule>(p);
        }

        case ModuleType::Flatten: {
            int start_dim = 1;
            if (params.count("start_dim")) {
                start_dim = std::stoi(params.at("start_dim"));
            }
            return std::make_unique<FlattenModule>(start_dim);
        }

        case ModuleType::BatchNorm: {
            size_t num_features = 0;
            float eps = 1e-5f;
            float momentum = 0.1f;

            if (params.count("num_features")) {
                num_features = std::stoul(params.at("num_features"));
            }
            if (params.count("features")) {
                num_features = std::stoul(params.at("features"));
            }
            if (params.count("eps")) {
                eps = std::stof(params.at("eps"));
            }
            if (params.count("momentum")) {
                momentum = std::stof(params.at("momentum"));
            }

            if (num_features == 0) {
                spdlog::error("CreateModule: BatchNorm requires num_features");
                return nullptr;
            }

            return std::make_unique<BatchNormModule>(num_features, eps, momentum);
        }

        case ModuleType::LayerNorm: {
            std::vector<int> normalized_shape;
            float eps = 1e-5f;
            bool elementwise_affine = true;

            if (params.count("normalized_shape")) {
                normalized_shape.push_back(std::stoi(params.at("normalized_shape")));
            }
            if (params.count("features")) {
                normalized_shape = {std::stoi(params.at("features"))};
            }
            if (params.count("eps")) {
                eps = std::stof(params.at("eps"));
            }
            if (params.count("epsilon")) {
                eps = std::stof(params.at("epsilon"));
            }
            if (params.count("elementwise_affine")) {
                elementwise_affine = params.at("elementwise_affine") != "false" &&
                                     params.at("elementwise_affine") != "0";
            }

            if (normalized_shape.empty()) {
                spdlog::error("CreateModule: LayerNorm requires normalized_shape");
                return nullptr;
            }

            return std::make_unique<LayerNormModule>(
                normalized_shape, eps, elementwise_affine);
        }

        case ModuleType::MultiHeadAttention: {
            size_t embed_dim = 0;
            size_t num_heads = 1;
            float dropout = 0.0f;
            bool use_bias = true;

            if (params.count("embed_dim")) {
                embed_dim = std::stoul(params.at("embed_dim"));
            }
            if (params.count("d_model")) {
                embed_dim = std::stoul(params.at("d_model"));
            }
            if (params.count("num_heads")) {
                num_heads = std::stoul(params.at("num_heads"));
            }
            if (params.count("heads")) {
                num_heads = std::stoul(params.at("heads"));
            }
            if (params.count("dropout")) {
                dropout = std::stof(params.at("dropout"));
            }
            if (params.count("use_bias")) {
                use_bias = params.at("use_bias") != "false" &&
                           params.at("use_bias") != "0";
            }

            if (embed_dim == 0) {
                spdlog::error("CreateModule: MultiHeadAttention requires embed_dim");
                return nullptr;
            }

            return std::make_unique<MultiHeadAttentionModule>(
                embed_dim, num_heads, dropout, use_bias);
        }

        case ModuleType::LeakyReLU: {
            float negative_slope = 0.01f;
            if (params.count("negative_slope")) {
                negative_slope = std::stof(params.at("negative_slope"));
            }
            return std::make_unique<LeakyReLUModule>(negative_slope);
        }

        case ModuleType::ELU: {
            float alpha = 1.0f;
            if (params.count("alpha")) {
                alpha = std::stof(params.at("alpha"));
            }
            return std::make_unique<ELUModule>(alpha);
        }

        case ModuleType::GELU:
            return std::make_unique<GELUModule>();

        case ModuleType::Swish:
            return std::make_unique<SwishModule>();

        case ModuleType::Mish:
            return std::make_unique<MishModule>();

        case ModuleType::Hardswish:
            return std::make_unique<HardswishModule>();

        case ModuleType::Hardsigmoid:
            return std::make_unique<HardsigmoidModule>();

        case ModuleType::ReLU6:
            return std::make_unique<ReLU6Module>();

        default:
            spdlog::error("CreateModule: Unknown module type {}", static_cast<int>(type));
            return nullptr;
    }
}

// Memory estimates (CachedElementsPerSample, BackwardWorkingElementsPerSample).
// Sequence modules take a
// [seq_len, features] sample; the counts follow each layer's forward caches.
namespace {

size_t SequenceLength(const std::vector<size_t>& shape) { return shape.size() >= 2 ? shape[0] : 1; }
size_t FeatureCount(const std::vector<size_t>& shape) { return shape.empty() ? 0 : shape.back(); }
size_t ElementCount(const std::vector<size_t>& shape) {
    size_t n = shape.empty() ? 0 : 1;
    for (size_t d : shape) n *= d;
    return n;
}

// A convolution's output length along one axis.
size_t ConvOutput(size_t in, int kernel, int stride, int padding, int dilation = 1) {
    const long long span = static_cast<long long>(dilation) * (kernel - 1) + 1;
    const long long out = (static_cast<long long>(in) + 2LL * padding - span) / (std::max)(1, stride) + 1;
    return out > 0 ? static_cast<size_t>(out) : 0;
}

}  // namespace

size_t Conv1DModule::CachedElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    // Batch first it keeps its input turned: a copy the module before does not hold.
    return layer_->Axis() == SequenceTimeAxis::BatchFirst ? ElementCount(sample_input_shape) : 0;
}

// Convolutions run as matrix products over unfolded input columns; backward
// holds the columns and their gradient together.
size_t Conv1DModule::BackwardWorkingElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    // [length, channels]
    if (sample_input_shape.size() < 2) return 0;
    const size_t out = ConvOutput(sample_input_shape[0], kernel_size_, stride_, padding_, dilation_);
    return 2 * static_cast<size_t>(in_channels_) * kernel_size_ * out;
}

size_t Conv2DModule::BackwardWorkingElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    // [H, W, C]
    if (sample_input_shape.size() < 2) return 0;
    const size_t out_h = ConvOutput(sample_input_shape[0], kernel_size_, stride_, padding_);
    const size_t out_w = ConvOutput(sample_input_shape[1], kernel_size_, stride_, padding_);
    return 2 * static_cast<size_t>(in_channels_) * kernel_size_ * kernel_size_ * out_h * out_w;
}

size_t DepthwiseConv2DModule::BackwardWorkingElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    if (sample_input_shape.size() < 2) return 0;
    const size_t out_h = ConvOutput(sample_input_shape[0], kernel_size_, stride_, padding_);
    const size_t out_w = ConvOutput(sample_input_shape[1], kernel_size_, stride_, padding_);
    return 2 * static_cast<size_t>(channels_) * kernel_size_ * kernel_size_ * out_h * out_w;
}

size_t ConvTranspose2DModule::BackwardWorkingElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    // Each input position's k x k output patch, for every output channel.
    if (sample_input_shape.size() < 2) return 0;
    return 2 * sample_input_shape[0] * sample_input_shape[1] * static_cast<size_t>(kernel_size_) * kernel_size_ *
           static_cast<size_t>(out_channels_);
}

size_t Conv3DModule::BackwardWorkingElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    (void)sample_input_shape;  // the geometry is fixed at construction
    return 2 * column_size_ * patches_;
}

namespace {

// MultiHeadAttentionLayer without the fused provider (the larger case):
// Q, K and V, the context, and the [heads, seq, seq] weights, with their
// dropout mask while attention dropout is on.
size_t AttentionCache(size_t seq, size_t embed, size_t heads, bool dropout) {
    return 4 * seq * embed + heads * seq * seq * (dropout ? 2 : 1);
}

// One transformer block: its attention, the attention output and two
// residual sums, two norms (input and normalized), and the feed-forward
// hidden activation before and after its non-linearity.
size_t TransformerBlockCache(size_t seq, size_t embed, size_t heads, size_t feedforward, bool dropout) {
    return AttentionCache(seq, embed, heads, dropout) + 7 * seq * embed + 2 * seq * feedforward;
}

}  // namespace

size_t LSTMModule::CachedElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    // Per level and direction: its input, the four gates, the cell and the
    // hidden states at every step.
    const size_t seq = SequenceLength(sample_input_shape);
    const size_t dirs = bidirectional_ ? 2 : 1;
    size_t total = 0;
    size_t input = FeatureCount(sample_input_shape);
    for (int level = 0; level < layer_->GetNumLayers(); ++level) {
        total += dirs * seq * (input + 6 * hidden_size_);
        input = hidden_size_ * dirs;
    }
    return total;
}

size_t GRUModule::CachedElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    // Per level and direction: its input, the three gates and the hidden state.
    const size_t seq = SequenceLength(sample_input_shape);
    const size_t dirs = bidirectional_ ? 2 : 1;
    size_t total = 0;
    size_t input = FeatureCount(sample_input_shape);
    for (int level = 0; level < layer_->GetNumLayers(); ++level) {
        total += dirs * seq * (input + 4 * hidden_size_);
        input = hidden_size_ * dirs;
    }
    return total;
}

size_t RNNModule::CachedElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    // Per level and direction: its input and the hidden state.
    const size_t seq = SequenceLength(sample_input_shape);
    const size_t dirs = bidirectional_ ? 2 : 1;
    size_t total = 0;
    size_t input = FeatureCount(sample_input_shape);
    for (int level = 0; level < layer_->GetNumLayers(); ++level) {
        total += dirs * seq * (input + hidden_size_);
        input = hidden_size_ * dirs;
    }
    return total;
}

size_t TransformerEncoderModule::CachedElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    return TransformerBlockCache(SequenceLength(sample_input_shape), d_model_, num_heads_, dim_feedforward_,
                                 dropout_ > 0.0f);
}

size_t TransformerDecoderModule::CachedElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    // A looped block (repeat > 1) keeps one block's caches per pass.
    return static_cast<size_t>(layer_->GetBlockOptions().repeat) *
           TransformerBlockCache(SequenceLength(sample_input_shape), d_model_, num_heads_, dim_feedforward_,
                                 dropout_ > 0.0f);
}

size_t MultiHeadAttentionModule::CachedElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    return AttentionCache(SequenceLength(sample_input_shape), embed_dim_, num_heads_, dropout_ > 0.0f);
}

size_t CrossAttentionModule::CachedElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    // The key/value input is not in the shape; taken as long as the query.
    return AttentionCache(SequenceLength(sample_input_shape), embed_dim_, num_heads_, false);
}

size_t LinearAttentionModule::CachedElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    // Q, K, V and their feature maps, the context, and the per-head
    // [head_dim, head_dim] key-value summary.
    const size_t seq = SequenceLength(sample_input_shape);
    return 6 * seq * embed_dim_ + num_heads_ * head_dim_ * head_dim_;
}

size_t DropoutModule::CachedElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    return p_ > 0.0f ? ElementCount(sample_input_shape) : 0;  // the mask
}

size_t BatchNormModule::CachedElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    return ElementCount(sample_input_shape);  // the normalized input
}

size_t BatchNorm2DModule::CachedElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    return ElementCount(sample_input_shape);
}

size_t SequenceBatchNormModule::CachedElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    return ElementCount(sample_input_shape);  // the normalized input
}

size_t LayerNormModule::CachedElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    return ElementCount(sample_input_shape);
}

size_t GroupNormModule::CachedElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    return ElementCount(sample_input_shape);
}

} // namespace cyxwiz
