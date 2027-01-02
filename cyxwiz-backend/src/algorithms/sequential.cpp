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
#include <initializer_list>
#include <limits>
#include <stdexcept>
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
    const LinearSparseCsrBatchView& input, size_t end) {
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

    for (size_t index = 1; index < (std::min)(end, modules_.size()); ++index) {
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

Tensor SequentialModel::BackwardGivingGradients(const Tensor& grad_output, const GradientReceiver& receive) {
    return RunBackward(grad_output, 0, modules_.size(), &receive);
}

Tensor SequentialModel::BackwardModules(const Tensor& grad_output, size_t first, size_t end) {
    return RunBackward(grad_output, first, end, nullptr);
}

Tensor SequentialModel::RunBackward(const Tensor& grad_output, size_t first, size_t end,
                                    const GradientReceiver* receive) {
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
        if (receive) {
            auto gradients = ModuleGradients(i);
            modules_[i]->ReleaseGradients();
            if (!gradients.empty()) (*receive)(std::move(gradients));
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
            all_params.emplace(ParameterPrefix(i) + key, std::move(tensor));
        }
    }

    return all_params;
}

std::map<std::string, Tensor> SequentialModel::GetTrainableParameters() {
    std::map<std::string, Tensor> trainable;

    for (size_t i = 0; i < modules_.size(); ++i) {
        if (!modules_[i]->HasParameters() || !modules_[i]->IsTrainable()) continue;
        auto params = modules_[i]->GetParameters();
        // A statistic is no parameter: a penalty or a step would move what
        // only the forward pass may.
        for (const auto& name : modules_[i]->GetStateNames()) params.erase(name);
        for (auto& [key, tensor] : params) {
            trainable.emplace(ParameterPrefix(i) + key, std::move(tensor));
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
            entry.name = ParameterPrefix(i) + key;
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

    // Set parameters for each layer (a stage takes its own modules' names
    // and leaves the other stages')
    for (auto& [layer_idx, layer_param_map] : layer_params) {
        if (layer_idx >= first_module_index_ && layer_idx - first_module_index_ < modules_.size()) {
            modules_[layer_idx - first_module_index_]->SetParameters(layer_param_map);
        }
    }
}

std::map<std::string, Tensor> SequentialModel::ModuleGradients(size_t i) {
    std::map<std::string, Tensor> named;
    // Skip frozen layers - don't need their gradients
    if (modules_[i]->HasParameters() && modules_[i]->IsTrainable()) {
        for (auto& [key, tensor] : modules_[i]->GetGradients()) {
            named.emplace(ParameterPrefix(i) + key, std::move(tensor));
        }
    }
    return named;
}

std::map<std::string, Tensor> SequentialModel::GetGradients() {
    std::map<std::string, Tensor> all_grads;
    for (size_t i = 0; i < modules_.size(); ++i) all_grads.merge(ModuleGradients(i));
    return all_grads;
}

std::set<std::string> SequentialModel::GetStateParameterNames() const {
    std::set<std::string> names;
    // The same modules GetParameters reports.
    for (size_t i = 0; i < modules_.size(); ++i) {
        if (!modules_[i]->HasParameters()) continue;
        for (const auto& name : modules_[i]->GetStateNames()) names.insert(ParameterPrefix(i) + name);
    }
    return names;
}

std::set<std::string> SequentialModel::GetFrozenParameterNames() const {
    std::set<std::string> names;
    for (size_t i = 0; i < modules_.size(); ++i) {
        if (!modules_[i]->HasParameters() || modules_[i]->IsTrainable()) continue;
        for (const auto& [key, tensor] : modules_[i]->GetParameters()) {
            names.insert(ParameterPrefix(i) + key);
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
        spdlog::info("  [{}] {}{}", first_module_index_ + i, modules_[i]->GetName(), frozen_marker);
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

// These counts are read by the Engine before it multiplies by batch and
// element size. A wrapped count here would look like a small, valid cache.
constexpr auto kEstimateLimit = (std::numeric_limits<size_t>::max)();
constexpr auto kEstimateError = "Module memory estimate out of range";

size_t Sum(std::initializer_list<size_t> terms) {
    size_t total = 0;
    for (const size_t term : terms) {
        if (term > kEstimateLimit - total) throw std::overflow_error(kEstimateError);
        total += term;
    }
    return total;
}

size_t Product(std::initializer_list<size_t> factors) {
    if (std::find(factors.begin(), factors.end(), 0) != factors.end()) return 0;
    size_t total = 1;
    for (const size_t factor : factors) {
        if (total > kEstimateLimit / factor) throw std::overflow_error(kEstimateError);
        total *= factor;
    }
    return total;
}

size_t ElementCount(const std::vector<size_t>& shape) {
    if (shape.empty() || std::find(shape.begin(), shape.end(), 0) != shape.end()) return 0;
    size_t n = 1;
    for (size_t d : shape) n = Product({n, d});
    return n;
}

// A convolution's output length along one axis.
size_t ConvOutput(size_t in, int kernel, int stride, int padding, int dilation = 1) {
    if (kernel <= 0 || dilation <= 0 || padding < 0) throw std::overflow_error(kEstimateError);
    const auto span = Sum({Product({static_cast<size_t>(dilation), static_cast<size_t>(kernel - 1)}), 1});
    const auto padded = Sum({in, Product({2, static_cast<size_t>(padding)})});
    const auto step = static_cast<size_t>((std::max)(1, stride));
    // Preserve truncation toward zero when the numerator is negative.
    if (padded < span) return span - padded < step ? 1 : 0;
    return (padded - span) / step + 1;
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
    const size_t windows = Product({2, static_cast<size_t>(in_channels_), static_cast<size_t>(kernel_size_), out});
    if (layer_->Axis() == SequenceTimeAxis::TimeFirst) return windows;
    // Batch first it turns the output's gradient, and the input's back.
    return Sum({windows, Product({static_cast<size_t>(out_channels_), out}), ElementCount(sample_input_shape)});
}

size_t Conv2DModule::BackwardWorkingElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    // [H, W, C]
    if (sample_input_shape.size() < 2) return 0;
    const size_t out_h = ConvOutput(sample_input_shape[0], kernel_size_, stride_, padding_);
    const size_t out_w = ConvOutput(sample_input_shape[1], kernel_size_, stride_, padding_);
    const size_t kernel = static_cast<size_t>(kernel_size_);
    return Product({2, static_cast<size_t>(in_channels_), kernel, kernel, out_h, out_w});
}

size_t DepthwiseConv2DModule::BackwardWorkingElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    if (sample_input_shape.size() < 2) return 0;
    const size_t out_h = ConvOutput(sample_input_shape[0], kernel_size_, stride_, padding_);
    const size_t out_w = ConvOutput(sample_input_shape[1], kernel_size_, stride_, padding_);
    const size_t kernel = static_cast<size_t>(kernel_size_);
    return Product({2, static_cast<size_t>(channels_), kernel, kernel, out_h, out_w});
}

size_t ConvTranspose2DModule::BackwardWorkingElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    // Each input position's k x k output patch, for every output channel.
    if (sample_input_shape.size() < 2) return 0;
    const size_t kernel = static_cast<size_t>(kernel_size_);
    return Product({2, sample_input_shape[0], sample_input_shape[1], kernel, kernel, static_cast<size_t>(out_channels_)});
}

size_t Conv3DModule::BackwardWorkingElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    (void)sample_input_shape;  // the geometry is fixed at construction
    return Product({2, column_size_, patches_});
}

namespace {

// Attention on ArrayFire (multi_head_attention_arrayfire.cpp); a provider's
// fused kernels make no [heads, seq, seq] weights. Keys as many as queries.
struct AttentionSizes {
    size_t row = 0;       // seq x embed: Q, the context, the output, ...
    size_t key_row = 0;   // K or V: fewer heads with grouped queries
    size_t scores = 0;    // [heads, seq, seq]
    size_t sums = 0;      // [heads, seq]: one per row of the scores
    size_t key_sums = 0;
    bool dropout = false, bias = false, qk_norm = false, grouped = false;

    AttentionSizes(const MultiHeadAttentionLayer& layer, size_t seq, size_t embed) {
        const size_t heads = static_cast<size_t>(layer.GetNumHeads());
        const size_t kv_heads = static_cast<size_t>(layer.GetNumKvHeads());
        if (!heads) throw std::overflow_error(kEstimateError);
        row = Product({seq, embed});
        key_row = Product({row / heads, kv_heads});
        sums = Product({heads, seq});
        scores = Product({sums, seq});
        key_sums = Product({kv_heads, seq});
        dropout = layer.GetDropout() > 0.0f;
        bias = layer.UsesBias();
        qk_norm = layer.UsesQKNorm();
        grouped = kv_heads != heads;
    }

    // Q, K, V and the context; the weights, which are kept as the division
    // they come from (the exponentials and their row sums), and the dropout
    // mask.
    size_t Kept() const {
        return Sum({Product({2, row}), Product({2, key_row}),
                    Product({dropout ? 2u : 1u, scores}), sums});
    }

    // ClearForwardState releases the previous step before projecting Q/K/V.
    // Kept already includes this step's projections, context, exponentials,
    // denominator and optional mask. Count only the additional split heads,
    // output work, scores, weights and row maximum here.
    size_t Forward() const {
        const size_t rows = bias ? 4 : 3;
        return Sum({Product({rows, row}), Product({2, scores}), sums});
    }

    // The gradient of the context and its split heads, the split Q, K and V,
    // and the gradients of the three (a grouped K's and V's also summed per
    // key head); the gradient of the weights and of the scores and the
    // weights that were used. Exclude the input gradient counted by the caller.
    size_t Backward() const {
        const size_t rows = grouped ? 6 : 7;
        const size_t norms = qk_norm ? Sum({row, key_row, sums, key_sums}) : 0;
        return Sum({Product({rows, row}), grouped ? Product({2, key_row}) : 0, norms, Product({3, scores})});
    }
};

// A Transformer block's feed-forward part, in hidden activations.
struct FeedForwardSizes {
    size_t kept = 1;      // the activation's output, which the second Dense reads
    size_t forward = 2;   // the first Dense's output with and without its bias, beside the last step's
    size_t backward = 2;  // the gradients of the activation's output and input

    FeedForwardSizes(bool gated, bool keeps_activation_input, bool dropout) {
        if (gated) {
            // The gate, the activated gate, the up projection and their product
            kept = 4;
            forward = 3;
            backward = 4;
        } else if (keeps_activation_input) {
            kept = 2;
        }
        if (dropout) {
            // Its input, its mask and its output; the forward pass makes the
            // last two and the random numbers beside the last step's
            forward = gated || keeps_activation_input ? 4 : 3;
            kept = gated ? 5 : 3;
        }
    }
};

// What the recurrent layers have in common: `gates` values a step from the
// input projection, `states` kept a step and level (gates, hidden, cell),
// `finals` a level (the state before the first step and the one after the last),
// `one_step` made by a step of the backward pass and dropped by the next.
struct RecurrentSizes {
    size_t seq = 0, input = 0, hidden = 0, levels = 1;
    size_t gates = 1, states = 1, finals = 2, one_step = 6;
    bool bidirectional = false, dropout = false, return_sequences = false;

    size_t Kept() const {
        size_t total = 0;
        for (size_t level = 0; level < levels; ++level) {
            const size_t in = level == 0 ? Product({seq, input}) : Product({seq, bidirectional ? 2u : 1u, hidden});
            const bool dropped = dropout && level > 0;
            if (bidirectional) {
                // Each direction its input in time order (the reverse one also
                // as it got it, reversed), and above the first level the joined
                // output of the level below. The final states are kept by the
                // directions and by the layer.
                total = Sum({total, Product({2, seq, states, hidden}), Product({level == 0 ? 3u : 4u, in}),
                             Product({finals + finals / 2, 2, hidden})});
            } else {
                // Above the first level the input is a view of the states
                // below, unless dropout made a new one.
                total = Sum({total, Product({seq, states, hidden}), level == 0 || dropped ? in : 0,
                             Product({finals, hidden})});
            }
            if (dropped) total = Sum({total, in});  // the mask
        }
        return total;
    }

    // The larger pass, beyond Kept() and the two gradients (or the output and
    // the input).
    size_t Working() const {
        if (seq == 0) return 0;  // no step and no input width to recover from x / seq
        const size_t steps = Product({seq, hidden}), in = Product({seq, input});
        // A step's values, with its input
        const auto step = [&](size_t width) { return Sum({Product({one_step, hidden}), width}); };
        const size_t dirs = bidirectional ? 2 : 1;
        const size_t output = Product({dirs, return_sequences ? steps : hidden});
        // Forward: the input projection of every step while a level's states
        // are filled, or the input in time order beside the last step's caches.
        size_t forward = (std::max)(Product({gates, steps}), in);
        size_t backward = 0;
        if (bidirectional) {
            // The other direction's output beside it; or both, joined; with
            // dropout the joined output, the random numbers and the product.
            forward = dropout && levels > 1 ? Product({6, steps})
                                             : (std::max)(Sum({forward, steps}), Product({4, steps}));
            for (size_t level = 0; level < levels; ++level) {
                // The reverse direction's pass: the level's gradient (the
                // caller's at the top), its half reversed, the forward
                // direction's input gradient, its own, and the larger of its
                // half in time order with a step's values and its input
                // gradient in batch order.
                const size_t x = level == 0 ? in : Product({2, steps});
                const size_t above = level + 1 == levels ? 0 : Product({2, steps});
                const size_t peak = (std::max)(Sum({steps, step(x / seq)}), x);
                backward = (std::max)(backward, Sum({above, steps, Product({2, x}), peak}));
            }
        } else {
            // The gradient of the output and of the input in time order, and a
            // step's values; at the end the latter also in batch order.
            backward = (std::max)(Sum({steps, in, step(input)}), Product({2, in}));
            // Above the first level the input is as wide as the output;
            // dropout makes its gradient again.
            if (levels > 1)
                backward = (std::max)(backward, Sum({Product({2, steps}), dropout ? steps : step(hidden)}));
        }
        if (!return_sequences) backward = Sum({backward, Product({dirs, steps})});  // the last step's gradient among zeros
        if (backward < in) throw std::overflow_error(kEstimateError);
        backward -= in;
        const size_t shared = Sum({in, output});
        return (std::max)(backward, forward > shared ? forward - shared : 0);
    }
};

template <typename LayerT>
RecurrentSizes RecurrentSizesOf(const LayerT& layer, const std::vector<size_t>& sample_input_shape,
                                bool return_sequences, size_t gates, size_t states, size_t finals, size_t one_step) {
    RecurrentSizes sizes;
    sizes.seq = SequenceLength(sample_input_shape);
    sizes.input = FeatureCount(sample_input_shape);
    sizes.hidden = static_cast<size_t>(layer.GetHiddenSize());
    sizes.levels = static_cast<size_t>(layer.GetNumLayers());
    sizes.gates = gates;
    sizes.states = states;
    sizes.finals = finals;
    sizes.one_step = one_step;
    sizes.bidirectional = layer.IsBidirectional();
    sizes.dropout = layer.GetDropout() > 0.0f;
    sizes.return_sequences = return_sequences;
    return sizes;
}

// The four gates before their non-linearity, the hidden and the cell state. A
// backward step reads the gates (4), the three states and the gradient of its
// output, makes the gates' gradients one by one and joined (8), and hands on two.
RecurrentSizes LstmSizes(const LSTMLayer& layer, const std::vector<size_t>& shape, bool return_sequences) {
    return RecurrentSizesOf(layer, shape, return_sequences, 4, 6, 4, 18);
}
// Two gates, the new state and its hidden-side projection, and the hidden state.
// A backward step reads the four, the state and the gradient of its output,
// makes three gradients and one more product, joins them for the input's and the
// state's side (6), and makes the gradient it hands on beside the last one.
RecurrentSizes GruSizes(const GRULayer& layer, const std::vector<size_t>& shape, bool return_sequences) {
    return RecurrentSizesOf(layer, shape, return_sequences, 3, 5, 2, 17);
}
// A backward step reads two states and the gradient of its output, and makes the
// gradient before the non-linearity and the one it hands on beside the last one.
RecurrentSizes RnnSizes(const RNNLayer& layer, const std::vector<size_t>& shape, bool return_sequences) {
    return RecurrentSizesOf(layer, shape, return_sequences, 1, 1, 2, 6);
}

// The sum so far, one step's product and the new sum, for a level's weights and
// biases: `gate_rows` rows a hidden unit. The level with the widest input.
template <typename LayerT>
size_t GradientSums(const LayerT& layer, size_t input, size_t gate_rows) {
    const size_t hidden = static_cast<size_t>(layer.GetHiddenSize());
    const size_t above = layer.GetNumLayers() > 1 ? Product({layer.IsBidirectional() ? 2u : 1u, hidden}) : 0;
    return Product({3, gate_rows, hidden, Sum({(std::max)(input, above), hidden, 2})});
}

}  // namespace

size_t LSTMModule::GradientSumElements() const { return GradientSums(*layer_, input_size_, 4); }
size_t GRUModule::GradientSumElements() const { return GradientSums(*layer_, input_size_, 3); }
size_t RNNModule::GradientSumElements() const { return GradientSums(*layer_, input_size_, 1); }

size_t LSTMModule::CachedElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    return LstmSizes(*layer_, sample_input_shape, return_sequences_).Kept();
}

size_t LSTMModule::BackwardWorkingElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    return LstmSizes(*layer_, sample_input_shape, return_sequences_).Working();
}

size_t GRUModule::CachedElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    return GruSizes(*layer_, sample_input_shape, return_sequences_).Kept();
}

size_t GRUModule::BackwardWorkingElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    return GruSizes(*layer_, sample_input_shape, return_sequences_).Working();
}

size_t RNNModule::CachedElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    return RnnSizes(*layer_, sample_input_shape, return_sequences_).Kept();
}

size_t RNNModule::BackwardWorkingElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    return RnnSizes(*layer_, sample_input_shape, return_sequences_).Working();
}

size_t TransformerEncoderModule::CachedElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    const size_t seq = SequenceLength(sample_input_shape), row = Product({seq, d_model_});
    const FeedForwardSizes ffn(false, false, layer_->GetFeedForwardDropout() > 0.0f);
    // Beside the attention: each norm's normalized input and the first one's
    // output, and the row-major copy the first Dense reads; each norm's scale a
    // step; the two dropouts' masks.
    return Sum({AttentionSizes(layer_->GetSelfAttention(), seq, d_model_).Kept(),
                Product({dropout_ > 0.0f ? 6u : 4u, row}), Product({2, seq}),
                Product({ffn.kept, seq, dim_feedforward_})});
}

size_t TransformerEncoderModule::BackwardWorkingElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    const size_t seq = SequenceLength(sample_input_shape), row = Product({seq, d_model_});
    const AttentionSizes attention(layer_->GetSelfAttention(), seq, d_model_);
    const FeedForwardSizes ffn(false, false, layer_->GetFeedForwardDropout() > 0.0f);
    // The attention's forward pass, or its backward pass beside the gradients
    // on the way to it: the feed-forward's and the residual sum; post-norm also
    // each norm's and the attention output's; pre-norm the block's own in its
    // second layout (a Flatten or Dense hands it back row-major) and the
    // dropped one. Or the feed-forward part, whose few seq x d_model values are
    // left out: it is the larger only when they are small beside it.
    const size_t residuals = norm_first_ ? (dropout_ > 0.0f ? 4 : 3) : 5;
    return (std::max)({attention.Forward(), Sum({attention.Backward(), Product({residuals, row})}),
                       Product({(std::max)(ffn.forward, ffn.backward), seq, dim_feedforward_})});
}

size_t TransformerDecoderModule::CachedElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    const TransformerBlockOptions& options = layer_->GetBlockOptions();
    const size_t seq = SequenceLength(sample_input_shape), row = Product({seq, d_model_});
    const bool gated = options.ffn_type == TransformerFeedForwardType::Gated;
    const bool parallel = options.block_layout == TransformerBlockLayout::Parallel;
    const FeedForwardSizes ffn(gated, options.ffn_activation != ActivationType::ReLU,
                               layer_->GetFeedForwardDropout() > 0.0f);
    // As the encoder's. A parallel block has one norm, a sandwich block two
    // more; a gated feed-forward's two Dense layers read one input in two
    // layouts.
    size_t block = Sum({AttentionSizes(layer_->GetSelfAttention(), seq, d_model_).Kept(),
                        Product({parallel ? 3u : 4u, row}), Product({parallel ? 1u : 2u, seq}),
                        Product({ffn.kept, seq, dim_feedforward_}), dropout_ > 0.0f ? Product({2, row}) : 0});
    if (options.sandwich_norm) block = Sum({block, Product({2, row}), Product({2, seq})});
    if (gated) block = Sum({block, row});
    // A looped block (repeat > 1) keeps one block's caches per pass.
    return Product({static_cast<size_t>(options.repeat), block});
}

size_t TransformerDecoderModule::BackwardWorkingElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    const TransformerBlockOptions& options = layer_->GetBlockOptions();
    const size_t seq = SequenceLength(sample_input_shape), row = Product({seq, d_model_});
    const AttentionSizes attention(layer_->GetSelfAttention(), seq, d_model_);
    const FeedForwardSizes ffn(options.ffn_type == TransformerFeedForwardType::Gated,
                               options.ffn_activation != ActivationType::ReLU, layer_->GetFeedForwardDropout() > 0.0f);
    // As the encoder's. A parallel block runs the attention's backward pass
    // first, a sandwich block's norm makes one gradient more. A looped block
    // holds the gradient between two passes, and the sum for the injected
    // input. The first two take the place of a pre-norm block's gradient in its
    // second layout: only the last pass gets one, and a sandwich block's norm
    // replaces it.
    size_t more = (options.sandwich_norm ? 1 : 0) + (options.repeat > 1 ? 1 : 0);
    if (norm_first_) more = (std::max)(more, size_t{1});
    size_t residuals = (norm_first_ ? (dropout_ > 0.0f ? 3 : 2) : 5) + more;
    if (options.block_layout == TransformerBlockLayout::Parallel) residuals -= 2;
    if (options.step_signal == TransformerStepSignal::InputInjection) ++residuals;
    return (std::max)({attention.Forward(), Sum({attention.Backward(), Product({residuals, row})}),
                       Product({(std::max)(ffn.forward, ffn.backward), seq, dim_feedforward_})});
}

size_t TransformerDecoderModule::PassGradientElements() const {
    const TransformerBlockOptions& options = layer_->GetBlockOptions();
    if (options.repeat <= 1) return 0;
    size_t block = 0;
    for (const auto& [name, value] : layer_->GetParameters())
        if (!name.starts_with("grad_") && name.find(".grad_") == std::string::npos && name != "step_embedding")
            block = Sum({block, value.NumElements()});
    // Each pass releases its gradients as soon as they enter the shared sum.
    // Only the current pass's block overlaps that persistent gradient map.
    return block;
}

size_t MultiHeadAttentionModule::CachedElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    return AttentionSizes(*layer_, SequenceLength(sample_input_shape), embed_dim_).Kept();
}

size_t MultiHeadAttentionModule::BackwardWorkingElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    const AttentionSizes sizes(*layer_, SequenceLength(sample_input_shape), embed_dim_);
    return (std::max)(sizes.Forward(), sizes.Backward());
}

CrossAttentionModule::TrainingMemory CrossAttentionModule::MemoryPerSample(size_t queries, size_t keys,
                                                                           bool fused) const {
    // Q and K are the projection sizes. V and both retained key/value
    // gradients follow K, even when Key and Value share the same source.
    const size_t q = Product({queries, embed_dim_});
    const size_t k = Product({keys, embed_dim_});
    const size_t rows = Product({num_heads_, queries});
    if (fused) {
        // Packed Q/K/V/O, context, row log-sum-exp and dK/dV. Backward
        // holds dContext, its packed copy, dQ/dK/dV heads and a row scratch.
        // No score matrix or dropout mask is materialized on this route.
        return {Sum({Product({3, q}), Product({4, k}), rows}),
                Sum({Product({3, q}), Product({2, k}), rows})};
    }
    const size_t scores = Product({rows, keys});
    const size_t cached = Sum({Product({2, q}), Product({4, k}), rows,
                               Product({layer_->GetDropout() > 0.0f ? 2u : 1u, scores})});
    // Split heads and temporary scores in forward. In backward, exclude
    // input gradients already included by the graph or retained above.
    const size_t forward = Sum({Product({layer_->UsesBias() ? 2u : 1u, q}), Product({2, k}),
                                Product({2, scores}), rows});
    const size_t backward = Sum({Product({3, q}), Product({2, k}), Product({3, scores})});
    return {cached, (std::max)(forward, backward)};
}

size_t CrossAttentionModule::CachedElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    const size_t steps = SequenceLength(sample_input_shape);
    return MemoryPerSample(steps, steps, false).cached;
}

size_t CrossAttentionModule::BackwardWorkingElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    const size_t steps = SequenceLength(sample_input_shape);
    return MemoryPerSample(steps, steps, false).working;
}

size_t LinearAttentionModule::CachedElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    // The input as rows, Q, K, V, the two feature maps, the output's heads and
    // the context; the denominator of each row; the [head_dim, head_dim]
    // key-value summary and the key sum, or the causal [seq, seq] weights.
    const size_t seq = SequenceLength(sample_input_shape);
    const size_t summary = causal_ ? Product({seq, seq}) : Sum({Product({head_dim_, head_dim_}), head_dim_});
    return Sum({Product({8, seq, embed_dim_}), Product({num_heads_, seq}), Product({num_heads_, summary})});
}

size_t LinearAttentionModule::BackwardWorkingElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    // At the end of the backward pass: its rows of gradient, the gradients of
    // the output's heads, the numerator, both feature maps, V, Q and K (8);
    // the terms of the input's gradient, V's as rows and their first sum (4);
    // and the five copies a projection's weight gradient makes of its operands
    // and result. Less the input's gradient. A causal one's weights' gradient
    // is made in three steps, beside the first three of those.
    const size_t seq = SequenceLength(sample_input_shape), row = Product({seq, embed_dim_});
    const size_t causal = causal_ ? Sum({Product({2, row}), Product({3, num_heads_, seq, seq})}) : 0;
    return Sum({(std::max)(Product({16, row}), causal), Product({num_heads_, seq})});
}

size_t AttentivePoolModule::CachedElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    // [length, channels]. The weights, and with the context the centred steps
    // its statistics keep; the input again, which a padded or a time-first batch
    // is copied for; the tanh's output; and the statistics of both.
    const size_t steps = SequenceLength(sample_input_shape), row = ElementCount(sample_input_shape);
    const size_t context = layer_->Context() ? 1 : 0;
    return Sum({Product({2 + context, row}), Product({steps, layer_->AttentionSize()}),
                Product({2 + 3 * context, layer_->Channels()})});
}

size_t AttentivePoolModule::BackwardWorkingElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    // The parts of the input's gradient (through the statistics, through the
    // scores and through the context) and the gradient of the scores; time
    // first also their sum before it is turned. The gradient at the tanh, before
    // and after its slope.
    const size_t steps = SequenceLength(sample_input_shape), row = ElementCount(sample_input_shape);
    const size_t rows = 3 + (layer_->Context() ? 1 : 0) + (layer_->Axis() == SequenceTimeAxis::TimeFirst ? 1 : 0);
    return Sum({Product({rows, row}), Product({2, steps, layer_->AttentionSize()})});
}

size_t CosineDenseModule::BackwardWorkingElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    return Product({2, ElementCount(sample_input_shape)});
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

size_t RMSNormModule::CachedElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    return ElementCount(sample_input_shape);
}

size_t GroupNormModule::CachedElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    return ElementCount(sample_input_shape);
}

} // namespace cyxwiz
