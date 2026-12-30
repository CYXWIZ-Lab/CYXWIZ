#include "model_loader.h"
#include "model_tensors.h"
#include "core/path_text.h"
#include "core/processor.h"
#include <spdlog/spdlog.h>
#include <fmt/ranges.h>  // For fmt::join
#include <algorithm>
#include <cstring>
#include <filesystem>
#include <optional>

#ifdef CYXWIZ_HAS_ONNX
#include <onnxruntime_cxx_api.h>
#endif

#ifdef CYXWIZ_HAS_GGUF
#include <gguf.h>
#include <llama.h>
#endif

#ifdef CYXWIZ_HAS_PYTORCH
#include <torch/script.h>
#include <torch/cuda.h>
#endif

namespace cyxwiz {
namespace servernode {

// ============================================================================
// ModelLoaderFactory Implementation
// ============================================================================

std::unique_ptr<ModelLoader> ModelLoaderFactory::Create(const std::string& format) {
    // Convert format to lowercase
    std::string fmt = format;
    std::transform(fmt.begin(), fmt.end(), fmt.begin(), ::tolower);

    if (fmt == "onnx") {
        return std::make_unique<ONNXLoader>();
    } else if (fmt == "gguf") {
        return std::make_unique<GGUFLoader>();
    } else if (fmt == "pytorch" || fmt == "pt" || fmt == "pth") {
        return std::make_unique<PyTorchLoader>();
    } else if (fmt == "cyxmodel" || fmt == "cyxwiz") {
        return std::make_unique<CyxWizLoader>();
    }

    return nullptr;
}

bool ModelLoaderFactory::IsFormatSupported(const std::string& format) {
    std::string fmt = format;
    std::transform(fmt.begin(), fmt.end(), fmt.begin(), ::tolower);

#ifdef CYXWIZ_HAS_PYTORCH
    if (fmt == "pytorch" || fmt == "pt" || fmt == "pth") return true;
#endif
    return fmt == "onnx" || fmt == "gguf" || fmt == "cyxmodel" || fmt == "cyxwiz";
}

bool ModelLoader::Refuse(std::string problem) {
    problem_ = std::move(problem);
    wrong_request_ = false;
    return false;
}

bool ModelLoader::RefuseRequest(std::string problem) {
    problem_ = std::move(problem);
    wrong_request_ = true;
    return false;
}

size_t RowsFor(uint64_t bytes_per_row) {
    if (bytes_per_row == 0) return kMostRowsAtOnce;
    return static_cast<size_t>(std::clamp<uint64_t>(kRunMemory / bytes_per_row, 1, kMostRowsAtOnce));
}

int ModelThreads() {
    return std::max(1, std::min(core::UsedThreads(), core::ProcessorCores()));
}

// ============================================================================
// ONNXLoader Implementation
// ============================================================================

class ONNXLoader::Impl {
public:
    bool loaded = false;
    std::string model_path;
    std::vector<TensorSpec> input_specs;
    std::vector<TensorSpec> output_specs;
    uint64_t memory_usage = 0;
    size_t rows_at_once = 1;

#ifdef CYXWIZ_HAS_ONNX
    std::unique_ptr<Ort::Env> env;
    std::unique_ptr<Ort::Session> session;
    std::unique_ptr<Ort::SessionOptions> session_options;
    Ort::AllocatorWithDefaultOptions allocator;

    // Cached I/O names for inference
    std::vector<std::string> input_names_str;
    std::vector<std::string> output_names_str;
    std::vector<const char*> input_names;
    std::vector<const char*> output_names;

    // What the session holds, and held at the most; empty: this ONNX Runtime does not say
    struct Held {
        uint64_t now = 0;
        uint64_t most = 0;
    };
    std::optional<Held> Memory(const Ort::MemoryInfo& where) const {
#if ORT_API_VERSION >= 23
        try {
            const auto stats = Ort::Allocator(*session, where).GetStats();
            const char* now = stats.GetValue("InUse");
            const char* most = stats.GetValue("MaxInUse");
            if (now && most) return Held{std::stoull(now), std::stoull(most)};
        } catch (const std::exception& e) {
            spdlog::debug("ONNX Runtime does not say what the model holds: {}", e.what());
        }
#else
        (void)where;
#endif
        return std::nullopt;
    }

    // Helper to convert ONNX element type to string
    static std::string OnnxTypeToString(ONNXTensorElementDataType type) {
        switch (type) {
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: return "float32";
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE: return "float64";
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8: return "int8";
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16: return "int16";
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32: return "int32";
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: return "int64";
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8: return "uint8";
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16: return "uint16";
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32: return "uint32";
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64: return "uint64";
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL: return "bool";
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING: return "string";
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16: return "float16";
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16: return "bfloat16";
            default: return "unknown";
        }
    }

    // Extract tensor specs from session
    void ExtractIOSpecs() {
        if (!session) return;

        input_specs.clear();
        output_specs.clear();
        input_names_str.clear();
        output_names_str.clear();
        input_names.clear();
        output_names.clear();

        // Get input info
        size_t num_inputs = session->GetInputCount();
        for (size_t i = 0; i < num_inputs; ++i) {
            auto name_ptr = session->GetInputNameAllocated(i, allocator);
            std::string name = name_ptr.get();
            input_names_str.push_back(name);

            auto type_info = session->GetInputTypeInfo(i);
            auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
            auto shape = tensor_info.GetShape();
            auto elem_type = tensor_info.GetElementType();

            TensorSpec spec;
            spec.name = name;
            spec.shape = shape;
            spec.dtype = OnnxTypeToString(elem_type);
            spec.example = 1;  // a token's id is one too
            input_specs.push_back(spec);

            spdlog::debug("ONNX input[{}]: {} shape=[{}] dtype={}",
                         i, name,
                         fmt::join(shape, ","),
                         spec.dtype);
        }

        // Get output info
        size_t num_outputs = session->GetOutputCount();
        for (size_t i = 0; i < num_outputs; ++i) {
            auto name_ptr = session->GetOutputNameAllocated(i, allocator);
            std::string name = name_ptr.get();
            output_names_str.push_back(name);

            auto type_info = session->GetOutputTypeInfo(i);
            auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
            auto shape = tensor_info.GetShape();
            auto elem_type = tensor_info.GetElementType();

            TensorSpec spec;
            spec.name = name;
            spec.shape = shape;
            spec.dtype = OnnxTypeToString(elem_type);
            output_specs.push_back(spec);

            spdlog::debug("ONNX output[{}]: {} shape=[{}] dtype={}",
                         i, name,
                         fmt::join(shape, ","),
                         spec.dtype);
        }

        // Cache const char* pointers for Run()
        for (const auto& name : input_names_str) {
            input_names.push_back(name.c_str());
        }
        for (const auto& name : output_names_str) {
            output_names.push_back(name.c_str());
        }
    }
#endif
};

ONNXLoader::ONNXLoader() : impl_(std::make_unique<Impl>()) {
    spdlog::debug("ONNXLoader created");
}

ONNXLoader::~ONNXLoader() {
    Unload();
}

bool ONNXLoader::HasCuda() {
#ifdef CYXWIZ_HAS_ONNX
    const auto providers = Ort::GetAvailableProviders();
    return std::find(providers.begin(), providers.end(), "CUDAExecutionProvider") != providers.end();
#else
    return false;
#endif
}

uint64_t ONNXLoader::MemoryToLoad(const std::string& model_path) {
    // The weights are in the file, or in files beside it named after it. While they are read, they are there twice.
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path file = cyxwiz::PathFromText(model_path);
    const auto name = file.filename().native();
    uint64_t bytes = 0;
    for (const auto& entry : fs::directory_iterator(file.parent_path(), ec)) {
        if (entry.path().filename().native().rfind(name, 0) == 0 && entry.is_regular_file(ec)) bytes += entry.file_size(ec);
    }
    if (bytes == 0) Refuse("Its file cannot be read.");
    return bytes * 2;
}

bool ONNXLoader::Load([[maybe_unused]] const std::string& model_path, [[maybe_unused]] ModelPlace place) {
#ifndef CYXWIZ_HAS_ONNX
    return Refuse("This node was built without ONNX.");
#else
    try {
        impl_->env = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "CyxWiz-ONNX");
        impl_->session_options = std::make_unique<Ort::SessionOptions>();
        impl_->session_options->SetIntraOpNumThreads(ModelThreads());
        impl_->session_options->SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

        std::optional<Ort::MemoryInfo> where;
        if (place.type == cyxwiz::DeviceType::CUDA) {
            // Heuristic: the exhaustive search fails on older cards (GTX 10xx)
            OrtCUDAProviderOptions cuda_options{};
            cuda_options.device_id = place.device_id;
            cuda_options.arena_extend_strategy = 1;  // as much as is asked for
            cuda_options.gpu_mem_limit = SIZE_MAX;
            cuda_options.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchHeuristic;
            cuda_options.do_copy_in_default_stream = 1;
            impl_->session_options->AppendExecutionProvider_CUDA(cuda_options);
            where.emplace("Cuda", OrtArenaAllocator, place.device_id, OrtMemTypeDefault);
        } else {
            where.emplace(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault));
        }

        impl_->session = std::make_unique<Ort::Session>(
            *impl_->env, cyxwiz::PathFromText(model_path).c_str(), *impl_->session_options);
        impl_->ExtractIOSpecs();
        impl_->loaded = true;

        // One request, so that a model that cannot run here says so now, and what it needs is known
        const auto model = impl_->Memory(*where);
        std::unordered_map<std::string, cyxwiz::Tensor> inputs, outputs;
        for (const auto& spec : impl_->input_specs) inputs.emplace(spec.name, ExampleOf(spec));
        if (!Infer(inputs, outputs)) {
            const auto problem = Problem();
            Unload();
            return Refuse("It loads, and then does not run: " + problem);
        }
        const auto run = impl_->Memory(*where);
        if (model && run) {
            const uint64_t took = run->most - std::min(run->most, model->now);
            impl_->rows_at_once = RowsFor(took);
            impl_->memory_usage = model->now + took * impl_->rows_at_once;
            const auto& specs = impl_->input_specs;
            const auto any_rows = [](const TensorSpec& spec) { return !spec.shape.empty() && spec.shape[0] < 0; };
            if (!specs.empty() && std::none_of(specs.begin(), specs.end(), any_rows)) {
                // It takes its one number of rows and no others, and that run had them
                const auto& shape = specs.front().shape;
                impl_->rows_at_once = shape.empty() ? 1 : static_cast<size_t>(shape[0]);
                impl_->memory_usage = model->now + took;
            }
        } else {
            impl_->rows_at_once = kMostRowsAtOnce;
            impl_->memory_usage = MemoryToLoad(model_path) / 2 + kRunMemory;
        }
        spdlog::info("ONNX model loaded: {} inputs, {} outputs, about {} MB, up to {} rows at once",
                     impl_->input_specs.size(), impl_->output_specs.size(), impl_->memory_usage >> 20,
                     impl_->rows_at_once);
        return true;
    } catch (const std::exception& e) {
        impl_->loaded = true;  // so that Unload lets go of what is there
        Unload();
        return Refuse(std::string("ONNX Runtime cannot load it: ") + e.what());
    }
#endif
}

bool ONNXLoader::Infer(
    [[maybe_unused]] const std::unordered_map<std::string, cyxwiz::Tensor>& inputs,
    [[maybe_unused]] std::unordered_map<std::string, cyxwiz::Tensor>& outputs) {

    if (!impl_->loaded) return Refuse("The model is not loaded.");

#ifndef CYXWIZ_HAS_ONNX
    return Refuse("This node was built without ONNX.");
#else
    try {
        const auto host = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

        std::vector<cyxwiz::Tensor> data;  // what had to become the type the model takes, alive until the run is over
        std::vector<Ort::Value> input_tensors;
        data.reserve(impl_->input_specs.size());
        for (const auto& spec : impl_->input_specs) {
            auto given = inputs.find(spec.name);
            // A model with one input takes it under any name
            if (given == inputs.end() && impl_->input_specs.size() == 1 && inputs.size() == 1) given = inputs.begin();
            if (given == inputs.end()) return RefuseRequest("The request has no input named \"" + spec.name + "\".");

            const auto type = TypeNamed(spec.dtype);
            if (!type) return Refuse("Its input \"" + spec.name + "\" is of the type " + spec.dtype + ", which the node cannot give it.");
            std::vector<int64_t> shape;
            for (const auto dim : given->second.Shape()) shape.push_back(static_cast<int64_t>(dim));
            if (auto problem = ShapeProblem(spec, shape, impl_->rows_at_once); !problem.empty()) return RefuseRequest(std::move(problem));
            const auto& tensor = given->second.GetDataType() == *type ? given->second : data.emplace_back(InType(given->second, *type));
            const auto elements = tensor.NumElements();
            // ONNX Runtime asks for values it could write to, and only reads those of an input
            const auto add = [&]<class T>(const T* values) {
                input_tensors.push_back(Ort::Value::CreateTensor<T>(host, const_cast<T*>(values), elements, shape.data(), shape.size()));
            };
            switch (*type) {
                case cyxwiz::DataType::Float64: add(tensor.ReadData<double>()); break;
                case cyxwiz::DataType::Int32: add(tensor.ReadData<int32_t>()); break;
                case cyxwiz::DataType::Int64: add(tensor.ReadData<int64_t>()); break;
                default: add(tensor.ReadData<float>());
            }
        }

        const auto results = impl_->session->Run(
            Ort::RunOptions{nullptr},
            impl_->input_names.data(),
            input_tensors.data(),
            input_tensors.size(),
            impl_->output_names.data(),
            impl_->output_names.size()
        );

        outputs.clear();
        for (size_t i = 0; i < results.size(); ++i) {
            const auto& spec = impl_->output_specs[i];
            const auto type = TypeNamed(spec.dtype);
            if (!type) return Refuse("Its output \"" + spec.name + "\" is of the type " + spec.dtype + ", which the node cannot pass on.");
            std::vector<size_t> shape;
            for (const auto dim : results[i].GetTensorTypeAndShapeInfo().GetShape()) shape.push_back(static_cast<size_t>(dim));
            outputs[spec.name] = cyxwiz::Tensor(shape, results[i].GetTensorRawData(), *type);
        }
        return true;
    } catch (const std::exception& e) {
        return Refuse(e.what());
    }
#endif
}

std::vector<TensorSpec> ONNXLoader::GetInputSpecs() const {
    return impl_->input_specs;
}

std::vector<TensorSpec> ONNXLoader::GetOutputSpecs() const {
    return impl_->output_specs;
}

uint64_t ONNXLoader::GetMemoryUsage() const {
    return impl_->memory_usage;
}

void ONNXLoader::Unload() {
    if (impl_->loaded) {
        spdlog::info("Unloading ONNX model");
#ifdef CYXWIZ_HAS_ONNX
        impl_->session.reset();
        impl_->session_options.reset();
        impl_->env.reset();
        impl_->input_names_str.clear();
        impl_->output_names_str.clear();
        impl_->input_names.clear();
        impl_->output_names.clear();
#endif
        impl_->loaded = false;
        impl_->input_specs.clear();
        impl_->output_specs.clear();
        impl_->memory_usage = 0;
    }
}

bool ONNXLoader::IsLoaded() const {
    return impl_->loaded;
}

size_t ONNXLoader::RowsAtOnce() const {
    return impl_->rows_at_once;
}

// ============================================================================
// GGUFLoader Implementation
// ============================================================================

class GGUFLoader::Impl {
public:
    bool loaded = false;
    std::string model_path;
    std::vector<TensorSpec> input_specs;
    std::vector<TensorSpec> output_specs;
    uint64_t memory_usage = 0;

#ifdef CYXWIZ_HAS_GGUF
    // llama.cpp context
    llama_model* model = nullptr;
    llama_context* ctx = nullptr;
    llama_sampler* sampler = nullptr;

    // Configuration (set before Load)
    int n_ctx = 2048;           // Context window size
    int n_gpu_layers = 0;       // GPU offloading (0 = CPU only)

    // Sampling parameters
    float temperature = 0.8f;
    float sampler_temperature = -1;  // the sampler's now; a request can ask for another
    int max_tokens = 256;
    float top_p = 0.95f;
    int top_k = 40;
    float repeat_penalty = 1.1f;

    // Model info (populated after load)
    int vocab_size = 0;
    int embedding_dim = 0;
    bool is_embedding_model = false;

    std::vector<llama_token> in_context;  // the tokens that the context holds, from the first on

    // Reads the tokens into the context, and keeps the beginning that it already holds: a chat
    // sends all of itself again with each message. False: llama.cpp could not read them.
    bool Read(std::vector<llama_token> tokens) {
        if (tokens.empty()) return false;
        // The last one is always read: its scores say what comes next
        const auto most = std::min(tokens.size() - 1, in_context.size());
        const auto same = static_cast<llama_pos>(std::mismatch(tokens.begin(), tokens.begin() + most, in_context.begin()).first - tokens.begin());
        in_context.clear();
        const auto memory = llama_get_memory(ctx);
        // Some models keep only what they read last, or a sum of it: those begin anew
        const bool kept = same > 0 && llama_memory_seq_pos_min(memory, 0) == 0 && llama_memory_seq_rm(memory, 0, same, -1);
        if (!kept) llama_memory_clear(memory, true);
        const auto from = kept ? same : 0;
        if (llama_decode(ctx, llama_batch_get_one(tokens.data() + from, static_cast<int32_t>(tokens.size()) - from)) != 0) return false;
        in_context = std::move(tokens);
        return true;
    }

    // Detect model type from metadata
    bool DetectModelType() {
        if (!model) return false;

        const llama_vocab* vocab = llama_model_get_vocab(model);
        vocab_size = llama_vocab_n_tokens(vocab);
        embedding_dim = llama_model_n_embd(model);

        // Try to detect embedding model from metadata
        // Embedding models typically have specific architecture names
        char buf[256] = {0};
        int32_t len = llama_model_meta_val_str(model, "general.architecture", buf, sizeof(buf));
        if (len > 0) {
            std::string arch(buf);
            std::transform(arch.begin(), arch.end(), arch.begin(), ::tolower);
            is_embedding_model = (arch.find("bert") != std::string::npos ||
                                  arch.find("nomic") != std::string::npos ||
                                  arch.find("embed") != std::string::npos ||
                                  arch.find("e5") != std::string::npos);
        }

        return true;
    }

    // Setup sampler chain for text generation
    void SetupSampler(float with_temperature) {
        sampler_temperature = with_temperature;
        if (sampler) {
            llama_sampler_free(sampler);
            sampler = nullptr;
        }

        // Create sampler chain
        sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());

        // Add samplers in order: penalties -> top-k -> top-p -> temp -> dist
        llama_sampler_chain_add(sampler, llama_sampler_init_penalties(
            64,                   // penalty_last_n
            repeat_penalty,       // penalty_repeat
            0.0f,                 // penalty_freq
            0.0f                  // penalty_present
        ));
        llama_sampler_chain_add(sampler, llama_sampler_init_top_k(top_k));
        llama_sampler_chain_add(sampler, llama_sampler_init_top_p(top_p, 1));
        llama_sampler_chain_add(sampler, llama_sampler_init_temp(with_temperature));
        llama_sampler_chain_add(sampler, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
    }

#endif
};

GGUFLoader::GGUFLoader() : impl_(std::make_unique<Impl>()) {
    spdlog::debug("GGUFLoader created");
}

GGUFLoader::~GGUFLoader() {
    Unload();
}

bool GGUFLoader::HasGraphics() {
#ifdef CYXWIZ_HAS_GGUF
    return llama_supports_gpu_offload();
#else
    return false;
#endif
}

uint64_t GGUFLoader::MemoryToLoad([[maybe_unused]] const std::string& model_path) {
#ifndef CYXWIZ_HAS_GGUF
    Refuse("This node was built without GGUF.");
    return 0;
#else
    // The weights are the file, and its head says how much the context takes
    const std::unique_ptr<gguf_context, decltype(&gguf_free)> file(
        gguf_init_from_file(model_path.c_str(), {/*no_alloc =*/true, /*ctx =*/nullptr}), &gguf_free);
    std::error_code ec;
    const auto weights = std::filesystem::file_size(cyxwiz::PathFromText(model_path), ec);
    if (!file || ec) {
        Refuse("Its file cannot be read as GGUF.");
        return 0;
    }
    // Asked for as another type than it is, a value ends the program
    const auto of_type = [&](const std::string& name, gguf_type type) {
        const auto id = gguf_find_key(file.get(), name.c_str());
        return id >= 0 && gguf_get_kv_type(file.get(), id) == type ? id : -1;
    };
    const auto key = of_type("general.architecture", GGUF_TYPE_STRING);
    const std::string architecture = key < 0 ? "" : gguf_get_val_str(file.get(), key);
    const auto number = [&](const std::string& name) -> uint64_t {
        const auto id = of_type(architecture + "." + name, GGUF_TYPE_UINT32);
        return id < 0 ? 0 : gguf_get_val_u32(file.get(), id);
    };
    const uint64_t layers = number("block_count"), width = number("embedding_length"), heads = number("attention.head_count");
    const uint64_t shared_heads = number("attention.head_count_kv");  // 0: each head has its own
    // A head usually has its share of the width, and says so when it has not
    const uint64_t share = heads == 0 ? 0 : width / heads, key_width = number("attention.key_length"), value_width = number("attention.value_length");
    const uint64_t kept = ((key_width ? key_width : share) + (value_width ? value_width : share)) * (shared_heads ? shared_heads : heads);
    constexpr uint64_t kBytes = 2;  // of each number of a key or a value
    const auto words = of_type("tokenizer.ggml.tokens", GGUF_TYPE_ARRAY);
    const uint64_t scores = (words < 0 ? 0 : gguf_get_arr_n(file.get(), words)) * llama_context_default_params().n_ubatch * sizeof(float);
    return weights + layers * kept * static_cast<uint64_t>(impl_->n_ctx) * kBytes + scores;
#endif
}

bool GGUFLoader::Load([[maybe_unused]] const std::string& model_path, [[maybe_unused]] ModelPlace place) {
#ifndef CYXWIZ_HAS_GGUF
    return Refuse("This node was built without GGUF.");
#else
    try {
        const auto memory = MemoryToLoad(model_path);
        if (memory == 0) return false;

        // Initialize llama backend (safe to call multiple times)
        llama_backend_init();

        // Configure model loading
        llama_model_params model_params = llama_model_default_params();
        model_params.n_gpu_layers = place.type == cyxwiz::DeviceType::CPU ? 0 : impl_->n_gpu_layers;
        model_params.main_gpu = place.device_id;
        model_params.progress_callback_user_data = &leave_;
        model_params.progress_callback = [](float, void* leave) { return !static_cast<std::atomic<bool>*>(leave)->load(); };

        // Load model
        impl_->model = llama_model_load_from_file(model_path.c_str(), model_params);
        if (!impl_->model) return Refuse("llama.cpp cannot load it. Is it a model of a kind that this node knows?");

        // Detect model type (text generation vs embedding)
        impl_->DetectModelType();

        // Configure context
        llama_context_params ctx_params = llama_context_default_params();
        ctx_params.n_ctx = impl_->n_ctx;
        ctx_params.n_batch = impl_->n_ctx;  // the longest prompt goes in at once
        if (impl_->is_embedding_model) {
            ctx_params.embeddings = true;
            ctx_params.n_ubatch = impl_->n_ctx;  // such a model reads all of a text together
        }
        ctx_params.n_threads = ctx_params.n_threads_batch = ModelThreads();

        // Create context
        impl_->ctx = llama_init_from_model(impl_->model, ctx_params);
        if (!impl_->ctx) {
            llama_model_free(impl_->model);
            impl_->model = nullptr;
            return Refuse("llama.cpp has no memory for a context of " + std::to_string(impl_->n_ctx) + " tokens.");
        }

        // Setup sampler for text generation
        if (!impl_->is_embedding_model) {
            impl_->SetupSampler(impl_->temperature);
        }

        // Setup input/output specs based on model type
        impl_->input_specs.clear();
        impl_->output_specs.clear();

        if (impl_->is_embedding_model) {
            // Embedding model: text in -> embedding vector out
            TensorSpec input_spec;
            input_spec.name = "text";
            input_spec.shape = {-1};  // Variable length string
            input_spec.dtype = "string";
            impl_->input_specs.push_back(input_spec);

            TensorSpec output_spec;
            output_spec.name = "embedding";
            output_spec.shape = {-1, impl_->embedding_dim};
            output_spec.dtype = "float32";
            impl_->output_specs.push_back(output_spec);
        } else {
            // Text generation model: text/tokens in -> text/tokens out
            TensorSpec input_spec;
            input_spec.name = "prompt";
            input_spec.shape = {-1};
            input_spec.dtype = "string";
            impl_->input_specs.push_back(input_spec);

            TensorSpec output_spec;
            output_spec.name = "completion";
            output_spec.shape = {-1};
            output_spec.dtype = "string";
            impl_->output_specs.push_back(output_spec);
        }

        impl_->memory_usage = memory;
        impl_->loaded = true;

        spdlog::info("GGUF model loaded successfully");
        spdlog::info("  Type: {}", impl_->is_embedding_model ? "Embedding" : "Text Generation");
        spdlog::info("  Vocab size: {}", impl_->vocab_size);
        spdlog::info("  Embedding dim: {}", impl_->embedding_dim);
        spdlog::info("  Context size: {}", impl_->n_ctx);
        spdlog::info("  GPU layers: {}", impl_->n_gpu_layers);
        spdlog::info("  Memory: {:.2f} GB", impl_->memory_usage / (1024.0 * 1024.0 * 1024.0));

        return true;

    } catch (const std::exception& e) {
        impl_->loaded = true;  // so that Unload lets go of what is there
        Unload();
        return Refuse(std::string("llama.cpp cannot load it: ") + e.what());
    }
#endif
}

bool GGUFLoader::Infer(
    [[maybe_unused]] const std::unordered_map<std::string, cyxwiz::Tensor>& inputs,
    [[maybe_unused]] std::unordered_map<std::string, cyxwiz::Tensor>& outputs) {

    if (!impl_->loaded) return Refuse("The model is not loaded.");

#ifndef CYXWIZ_HAS_GGUF
    return Refuse("This node was built without GGUF.");
#else
    try {
        // The node's owner can have changed how many it may use
        llama_set_n_threads(impl_->ctx, ModelThreads(), ModelThreads());
        // By the input's name: "prompt" or "text", or "input_ids" for tokens
        if (impl_->is_embedding_model) {
            if (inputs.count("text")) return InferEmbeddings(inputs, outputs);
            return RefuseRequest("It makes embeddings of a text: ask it with /v1/embeddings.");
        } else if (inputs.count("prompt") || inputs.count("text")) {
            return InferTextGeneration(inputs, outputs);
        } else if (inputs.count("input_ids")) {
            return InferTokens(inputs, outputs);
        } else {
            return RefuseRequest("It reads text: ask it with /v1/completions, /v1/chat/completions or /v1/embeddings.");
        }

    } catch (const std::exception& e) {
        return Refuse(e.what());
    }
#endif
}

bool GGUFLoader::Write([[maybe_unused]] const std::vector<int32_t>& prompt, [[maybe_unused]] int most, [[maybe_unused]] float temperature,
                       [[maybe_unused]] std::vector<int32_t>& written, [[maybe_unused]] bool& ended) {
#ifndef CYXWIZ_HAS_GGUF
    return false;
#else
    if (!impl_->Read(prompt)) return Refuse("llama.cpp could not read the text.");
    if (temperature != impl_->sampler_temperature) impl_->SetupSampler(temperature);
    llama_sampler_reset(impl_->sampler);  // it remembers what it wrote for the request before, to repeat less

    const llama_vocab* vocab = llama_model_get_vocab(impl_->model);
    written.clear();
    ended = false;
    while (static_cast<int>(written.size()) < most && !Unwanted()) {
        llama_token token = llama_sampler_sample(impl_->sampler, impl_->ctx, -1);
        ended = llama_vocab_is_eog(vocab, token);
        if (ended) break;
        written.push_back(token);
        if (static_cast<int>(written.size()) == most) break;  // nobody asks what would come after it
        if (llama_decode(impl_->ctx, llama_batch_get_one(&token, 1)) != 0) {
            impl_->in_context.clear();
            return Refuse("llama.cpp could not go on after " + std::to_string(written.size()) + " tokens.");
        }
        impl_->in_context.push_back(token);
    }
    return true;
#endif
}

// Text generation inference
bool GGUFLoader::InferTextGeneration(
    [[maybe_unused]] const std::unordered_map<std::string, cyxwiz::Tensor>& inputs,
    [[maybe_unused]] std::unordered_map<std::string, cyxwiz::Tensor>& outputs) {

#ifndef CYXWIZ_HAS_GGUF
    return false;
#else
    // Get prompt text from input tensor
    std::string prompt;
    if (inputs.count("prompt")) {
        const auto& tensor = inputs.at("prompt");
        const char* data = static_cast<const char*>(tensor.Data());
        prompt = std::string(data, tensor.NumElements());
    } else if (inputs.count("text")) {
        const auto& tensor = inputs.at("text");
        const char* data = static_cast<const char*>(tensor.Data());
        prompt = std::string(data, tensor.NumElements());
    }

    if (prompt.empty()) return RefuseRequest("The prompt is empty.");

    spdlog::debug("GGUF: Generating text for prompt ({} chars)", prompt.length());

    // Get vocab for tokenization
    const llama_vocab* vocab = llama_model_get_vocab(impl_->model);

    // Tokenize input
    std::vector<llama_token> tokens(impl_->n_ctx);
    int n_tokens = llama_tokenize(
        vocab,
        prompt.c_str(),
        static_cast<int32_t>(prompt.length()),
        tokens.data(),
        static_cast<int32_t>(tokens.size()),
        true,  // add_special (BOS)
        false  // parse_special
    );

    if (n_tokens < 0) return RefuseRequest("The prompt is longer than the model's context of " + std::to_string(impl_->n_ctx) + " tokens.");
    tokens.resize(n_tokens);

    spdlog::debug("GGUF: Prompt tokenized to {} tokens", n_tokens);

    // What this request asks for
    const auto asked = [&](const char* setting, float usual) {
        const auto found = inputs.find(setting);
        return found == inputs.end() ? usual : *found->second.ReadData<float>();
    };
    const int most = static_cast<int>(std::min(asked("max_tokens", static_cast<float>(impl_->max_tokens)),
                                               static_cast<float>(impl_->n_ctx - n_tokens)));
    std::vector<llama_token> generated_tokens;
    bool finished = false;
    if (!Write(tokens, most, asked("temperature", impl_->temperature), generated_tokens, finished)) return false;

    spdlog::debug("GGUF: Generated {} tokens", generated_tokens.size());

    // Convert tokens back to text
    std::string completion;
    for (llama_token token : generated_tokens) {
        char buf[256];
        int len = llama_token_to_piece(vocab, token, buf, sizeof(buf), 0, false);
        if (len > 0) {
            completion.append(buf, len);
        }
    }

    outputs["completion"] = cyxwiz::Tensor({completion.length()}, completion.data(), cyxwiz::DataType::UInt8);
    // Read, written, and whether it could have gone on
    const int32_t counts[] = {n_tokens, static_cast<int32_t>(generated_tokens.size()), finished ? 0 : 1};
    outputs["tokens"] = cyxwiz::Tensor({3}, counts, cyxwiz::DataType::Int32);

    spdlog::debug("GGUF: Generated completion ({} chars)", completion.length());
    return true;
#endif
}

// Embeddings inference
bool GGUFLoader::InferEmbeddings(
    [[maybe_unused]] const std::unordered_map<std::string, cyxwiz::Tensor>& inputs,
    [[maybe_unused]] std::unordered_map<std::string, cyxwiz::Tensor>& outputs) {

#ifndef CYXWIZ_HAS_GGUF
    return false;
#else
    // Get text input
    std::string text;
    const auto& tensor = inputs.at("text");
    const char* data = static_cast<const char*>(tensor.Data());
    text = std::string(data, tensor.NumElements());

    if (text.empty()) return RefuseRequest("The text is empty.");

    // Get vocab for tokenization
    const llama_vocab* vocab = llama_model_get_vocab(impl_->model);

    // Tokenize
    std::vector<llama_token> tokens(impl_->n_ctx);
    int n_tokens = llama_tokenize(
        vocab,
        text.c_str(),
        static_cast<int32_t>(text.length()),
        tokens.data(),
        static_cast<int32_t>(tokens.size()),
        true,
        false
    );

    if (n_tokens < 0) return RefuseRequest("The text is longer than the model's context of " + std::to_string(impl_->n_ctx) + " tokens.");
    tokens.resize(n_tokens);

    // Clear memory and decode
    llama_memory_clear(llama_get_memory(impl_->ctx), true);
    impl_->in_context.clear();
    llama_batch batch = llama_batch_get_one(tokens.data(), static_cast<int32_t>(tokens.size()));

    if (llama_decode(impl_->ctx, batch) != 0) {
        return Refuse("llama.cpp could not read the text.");
    }

    // One for the whole text, or that of its last token
    const float* embeddings = llama_pooling_type(impl_->ctx) == LLAMA_POOLING_TYPE_NONE
                                  ? llama_get_embeddings_ith(impl_->ctx, -1)
                                  : llama_get_embeddings_seq(impl_->ctx, 0);
    if (!embeddings) return Refuse("This model makes no embeddings.");

    // Create output tensor
    std::vector<size_t> shape = {1, static_cast<size_t>(impl_->embedding_dim)};
    cyxwiz::Tensor output_tensor(shape, cyxwiz::DataType::Float32);
    std::memcpy(output_tensor.Data(), embeddings, impl_->embedding_dim * sizeof(float));

    outputs["embedding"] = std::move(output_tensor);

    return true;
#endif
}

// Token-based inference (raw token IDs)
bool GGUFLoader::InferTokens(
    [[maybe_unused]] const std::unordered_map<std::string, cyxwiz::Tensor>& inputs,
    [[maybe_unused]] std::unordered_map<std::string, cyxwiz::Tensor>& outputs) {

#ifndef CYXWIZ_HAS_GGUF
    return false;
#else
    const auto ids = InType(inputs.at("input_ids"), cyxwiz::DataType::Int32);
    const auto n_tokens = static_cast<int>(ids.NumElements());
    if (n_tokens == 0 || n_tokens > impl_->n_ctx) {
        return RefuseRequest("The model reads 1 to " + std::to_string(impl_->n_ctx) + " tokens.");
    }
    const std::vector<llama_token> tokens(ids.ReadData<int32_t>(), ids.ReadData<int32_t>() + n_tokens);
    if (std::any_of(tokens.begin(), tokens.end(), [&](llama_token token) { return token < 0 || token >= impl_->vocab_size; })) {
        return RefuseRequest("The tokens of this model are 0 to " + std::to_string(impl_->vocab_size - 1) + ".");
    }

    std::vector<llama_token> generated_tokens;
    bool finished = false;
    if (!Write(tokens, std::min(impl_->max_tokens, impl_->n_ctx - n_tokens), impl_->temperature, generated_tokens, finished)) return false;

    // Create output tensor with token IDs
    std::vector<size_t> shape = {generated_tokens.size()};
    cyxwiz::Tensor output_tensor(shape, cyxwiz::DataType::Int32);
    std::memcpy(output_tensor.Data(), generated_tokens.data(), generated_tokens.size() * sizeof(int32_t));

    outputs["output_ids"] = std::move(output_tensor);

    return true;
#endif
}

std::vector<TensorSpec> GGUFLoader::GetInputSpecs() const {
    return impl_->input_specs;
}

std::vector<TensorSpec> GGUFLoader::GetOutputSpecs() const {
    return impl_->output_specs;
}

uint64_t GGUFLoader::GetMemoryUsage() const {
    return impl_->memory_usage;
}

void GGUFLoader::Unload() {
    if (impl_->loaded) {
        spdlog::info("Unloading GGUF model");
#ifdef CYXWIZ_HAS_GGUF
        if (impl_->sampler) {
            llama_sampler_free(impl_->sampler);
            impl_->sampler = nullptr;
        }
        if (impl_->ctx) {
            llama_free(impl_->ctx);
            impl_->ctx = nullptr;
            impl_->in_context.clear();
        }
        if (impl_->model) {
            llama_model_free(impl_->model);
            impl_->model = nullptr;
        }
        // Note: llama_backend_free() is global, don't call per-model
#endif
        impl_->loaded = false;
        impl_->input_specs.clear();
        impl_->output_specs.clear();
        impl_->memory_usage = 0;
    }
}

bool GGUFLoader::IsLoaded() const {
    return impl_->loaded;
}

// ========== Configuration Methods ==========

void GGUFLoader::SetContextSize([[maybe_unused]] int n_ctx) {
#ifdef CYXWIZ_HAS_GGUF
    impl_->n_ctx = n_ctx;
#endif
}

void GGUFLoader::SetGPULayers([[maybe_unused]] int n_gpu_layers) {
#ifdef CYXWIZ_HAS_GGUF
    impl_->n_gpu_layers = n_gpu_layers;
#endif
}

// ============================================================================
// PyTorchLoader Implementation (LibTorch)
// ============================================================================

class PyTorchLoader::Impl {
public:
    bool loaded = false;
    std::string model_path;
    std::vector<TensorSpec> input_specs;
    std::vector<TensorSpec> output_specs;
    uint64_t memory_usage = 0;

#ifdef CYXWIZ_HAS_PYTORCH
    torch::jit::script::Module module;
    torch::Device device = torch::kCPU;
    bool has_cuda = false;
#endif
};

PyTorchLoader::PyTorchLoader() : impl_(std::make_unique<Impl>()) {
    spdlog::debug("PyTorchLoader created");
}

PyTorchLoader::~PyTorchLoader() {
    Unload();
}

uint64_t PyTorchLoader::MemoryToLoad(const std::string& model_path) {
    std::error_code ec;
    const auto bytes = std::filesystem::file_size(cyxwiz::PathFromText(model_path), ec);
    if (!ec) return bytes + kRunMemory;
    Refuse("Its file cannot be read.");
    return 0;
}

bool PyTorchLoader::Load([[maybe_unused]] const std::string& model_path, [[maybe_unused]] ModelPlace place) {
#ifdef CYXWIZ_HAS_PYTORCH
    try {
        if (place.type == cyxwiz::DeviceType::CUDA && torch::cuda::is_available()) {
            impl_->device = torch::Device(torch::kCUDA, place.device_id);
            impl_->has_cuda = true;
            spdlog::info("PyTorch: Using CUDA device");
        } else {
            impl_->device = torch::kCPU;
            impl_->has_cuda = false;
            spdlog::info("PyTorch: Using CPU device");
        }

        // Load TorchScript model
        impl_->module = torch::jit::load(model_path, impl_->device);
        impl_->module.eval();  // Set to evaluation mode
        impl_->model_path = model_path;
        impl_->loaded = true;

        // TorchScript doesn't have standard input/output metadata
        // Use default specs that can be overridden
        TensorSpec input_spec;
        input_spec.name = "input";
        input_spec.shape = {-1};  // Dynamic batch
        input_spec.dtype = "float32";
        impl_->input_specs.push_back(input_spec);

        TensorSpec output_spec;
        output_spec.name = "output";
        output_spec.shape = {-1};
        output_spec.dtype = "float32";
        impl_->output_specs.push_back(output_spec);

        // Estimate memory usage from model parameters
        impl_->memory_usage = 0;
        for (const auto& param : impl_->module.parameters()) {
            impl_->memory_usage += param.numel() * param.element_size();
        }

        spdlog::info("PyTorch model loaded successfully, estimated memory: {} MB",
                     impl_->memory_usage / (1024 * 1024));
        return true;

    } catch (const c10::Error& e) {
        impl_->loaded = false;
        return Refuse(std::string("LibTorch cannot load it: ") + e.what());
    } catch (const std::exception& e) {
        impl_->loaded = false;
        return Refuse(std::string("LibTorch cannot load it: ") + e.what());
    }
#else
    return Refuse("This node was built without PyTorch. Save the model as ONNX.");
#endif
}

bool PyTorchLoader::Infer(
    [[maybe_unused]] const std::unordered_map<std::string, cyxwiz::Tensor>& inputs,
    [[maybe_unused]] std::unordered_map<std::string, cyxwiz::Tensor>& outputs) {

    if (!impl_->loaded) return Refuse("The model is not loaded.");

#ifdef CYXWIZ_HAS_PYTORCH
    try {
        // Convert inputs to torch::Tensor
        std::vector<torch::jit::IValue> torch_inputs;

        for (const auto& [name, tensor] : inputs) {
            // Get shape as int64_t vector
            std::vector<int64_t> shape;
            for (size_t dim : tensor.Shape()) {
                shape.push_back(static_cast<int64_t>(dim));
            }

            // Create torch tensor from data
            torch::Tensor t;
            switch (tensor.GetDataType()) {
                case cyxwiz::DataType::Float32:
                    t = torch::from_blob(
                        const_cast<void*>(tensor.Data()),
                        shape,
                        torch::kFloat32
                    ).clone().to(impl_->device);
                    break;
                case cyxwiz::DataType::Float64:
                    t = torch::from_blob(
                        const_cast<void*>(tensor.Data()),
                        shape,
                        torch::kFloat64
                    ).clone().to(impl_->device);
                    break;
                case cyxwiz::DataType::Int32:
                    t = torch::from_blob(
                        const_cast<void*>(tensor.Data()),
                        shape,
                        torch::kInt32
                    ).clone().to(impl_->device);
                    break;
                case cyxwiz::DataType::Int64:
                    t = torch::from_blob(
                        const_cast<void*>(tensor.Data()),
                        shape,
                        torch::kInt64
                    ).clone().to(impl_->device);
                    break;
                default:
                    // Default to float32
                    t = torch::from_blob(
                        const_cast<void*>(tensor.Data()),
                        shape,
                        torch::kFloat32
                    ).clone().to(impl_->device);
            }
            torch_inputs.push_back(t);
        }

        // Run inference with no gradient
        torch::NoGradGuard no_grad;
        auto result = impl_->module.forward(torch_inputs);

        // Convert output to cyxwiz::Tensor
        torch::Tensor output_tensor;
        if (result.isTensor()) {
            output_tensor = result.toTensor().to(torch::kCPU).contiguous();
        } else if (result.isTuple()) {
            // Take first element of tuple
            output_tensor = result.toTuple()->elements()[0].toTensor().to(torch::kCPU).contiguous();
        } else {
            return Refuse("Its output is neither a tensor nor a tuple of them.");
        }

        // Build output tensor
        std::vector<size_t> output_shape;
        for (int64_t dim : output_tensor.sizes()) {
            output_shape.push_back(static_cast<size_t>(dim));
        }

        cyxwiz::DataType output_dtype = cyxwiz::DataType::Float32;
        if (output_tensor.scalar_type() == torch::kFloat64) {
            output_dtype = cyxwiz::DataType::Float64;
        } else if (output_tensor.scalar_type() == torch::kInt32) {
            output_dtype = cyxwiz::DataType::Int32;
        } else if (output_tensor.scalar_type() == torch::kInt64) {
            output_dtype = cyxwiz::DataType::Int64;
        }

        cyxwiz::Tensor out_tensor(output_shape, output_dtype);
        std::memcpy(out_tensor.Data(), output_tensor.data_ptr(),
                    output_tensor.numel() * output_tensor.element_size());

        outputs["output"] = std::move(out_tensor);

        spdlog::debug("PyTorch inference completed successfully");
        return true;

    } catch (const c10::Error& e) {
        return Refuse(e.what());
    } catch (const std::exception& e) {
        return Refuse(e.what());
    }
#else
    return Refuse("This node was built without PyTorch. Save the model as ONNX.");
#endif
}

std::vector<TensorSpec> PyTorchLoader::GetInputSpecs() const {
    return impl_->input_specs;
}

std::vector<TensorSpec> PyTorchLoader::GetOutputSpecs() const {
    return impl_->output_specs;
}

uint64_t PyTorchLoader::GetMemoryUsage() const {
    return impl_->memory_usage;
}

void PyTorchLoader::Unload() {
    if (impl_->loaded) {
        spdlog::info("Unloading PyTorch model");
#ifdef CYXWIZ_HAS_PYTORCH
        impl_->module = torch::jit::script::Module();  // Reset module
#endif
        impl_->loaded = false;
        impl_->input_specs.clear();
        impl_->output_specs.clear();
        impl_->memory_usage = 0;
    }
}

bool PyTorchLoader::IsLoaded() const {
    return impl_->loaded;
}

} // namespace servernode
} // namespace cyxwiz
