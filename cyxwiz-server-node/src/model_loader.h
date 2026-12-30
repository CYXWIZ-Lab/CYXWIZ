#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include <unordered_map>
#include <cyxwiz/device_type.h>
#include <cyxwiz/tensor.h>

namespace cyxwiz {
namespace servernode {

// Tensor specification for model inputs/outputs
struct TensorSpec {
    std::string name;
    std::vector<int64_t> shape;  // -1 for dynamic dimensions
    std::string dtype;           // "float32", "int64", etc.
    int example = 0;             // a value the input takes, for a request made up of it alone
};

// Where a model runs: a compute path, as jobs have one
struct ModelPlace {
    cyxwiz::DeviceType type = cyxwiz::DeviceType::CPU;
    int device_id = 0;
    bool operator==(const ModelPlace&) const = default;
};

// Abstract base class for model loaders. One thread uses a loader; only Leave() is for others.
class ModelLoader {
public:
    virtual ~ModelLoader() = default;

    // The memory that Load takes, read from the file alone. 0: it cannot be read, and Problem() says why.
    virtual uint64_t MemoryToLoad(const std::string& model_path) = 0;

    // Load model from file
    virtual bool Load(const std::string& model_path, ModelPlace place = {}) = 0;

    // Run inference
    virtual bool Infer(
        const std::unordered_map<std::string, cyxwiz::Tensor>& inputs,
        std::unordered_map<std::string, cyxwiz::Tensor>& outputs
    ) = 0;

    // Get input tensor specifications
    virtual std::vector<TensorSpec> GetInputSpecs() const = 0;

    // Get output tensor specifications
    virtual std::vector<TensorSpec> GetOutputSpecs() const = 0;

    // In bytes: the model itself, and what a request of RowsAtOnce() rows needs besides
    virtual uint64_t GetMemoryUsage() const = 0;

    // The rows one request may have; 0: rows are not what limits it
    virtual size_t RowsAtOnce() const { return 0; }

    // Unload model and free resources
    virtual void Unload() = 0;

    // Check if model is loaded
    virtual bool IsLoaded() const = 0;

    // Get model format name
    virtual std::string GetFormat() const = 0;

    // Why the last call failed, for the model's owner
    const std::string& Problem() const { return problem_; }
    // Whether it failed because no such request can be answered
    bool WrongRequest() const { return wrong_request_; }

    // The model is not wanted any more: a call that can end early does
    void Leave() { leave_ = true; }

    // The next requests are of a caller who sets this when it leaves; its own thread's
    void AskedBy(std::shared_ptr<const std::atomic<bool>> left) { caller_left_ = std::move(left); }

protected:
    bool Refuse(std::string problem);
    bool RefuseRequest(std::string problem);

    // Whether nobody waits for the answer that is being made
    bool Unwanted() const { return leave_ || (caller_left_ && *caller_left_); }

    std::atomic<bool> leave_{false};

private:
    std::shared_ptr<const std::atomic<bool>> caller_left_;
    std::string problem_;
    bool wrong_request_ = false;
};

// What a request may need beside the model: rows are let in up to this much memory, one always
constexpr uint64_t kRunMemory = 64ull * 1024 * 1024;
constexpr size_t kMostRowsAtOnce = 1024;
size_t RowsFor(uint64_t bytes_per_row);

// The threads one model computes with on the processor: those that the node may use, and at most
// as many as there are cores. A second one on a core waits for the first.
int ModelThreads();

// Factory for creating model loaders
class ModelLoaderFactory {
public:
    // Create a model loader for the specified format
    static std::unique_ptr<ModelLoader> Create(const std::string& format);

    // Check if format is supported
    static bool IsFormatSupported(const std::string& format);
};

// ONNX Runtime loader
class ONNXLoader : public ModelLoader {
public:
    ONNXLoader();
    ~ONNXLoader() override;

    uint64_t MemoryToLoad(const std::string& model_path) override;
    bool Load(const std::string& model_path, ModelPlace place = {}) override;
    bool Infer(
        const std::unordered_map<std::string, cyxwiz::Tensor>& inputs,
        std::unordered_map<std::string, cyxwiz::Tensor>& outputs
    ) override;
    std::vector<TensorSpec> GetInputSpecs() const override;
    std::vector<TensorSpec> GetOutputSpecs() const override;
    uint64_t GetMemoryUsage() const override;
    void Unload() override;
    bool IsLoaded() const override;
    std::string GetFormat() const override { return "onnx"; }
    size_t RowsAtOnce() const override;

    // Whether this build of ONNX Runtime can use an NVIDIA card
    static bool HasCuda();

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

// GGUF loader (for LLMs via llama.cpp)
class GGUFLoader : public ModelLoader {
public:
    GGUFLoader();
    ~GGUFLoader() override;

    uint64_t MemoryToLoad(const std::string& model_path) override;
    bool Load(const std::string& model_path, ModelPlace place = {}) override;
    bool Infer(
        const std::unordered_map<std::string, cyxwiz::Tensor>& inputs,
        std::unordered_map<std::string, cyxwiz::Tensor>& outputs
    ) override;
    std::vector<TensorSpec> GetInputSpecs() const override;
    std::vector<TensorSpec> GetOutputSpecs() const override;
    uint64_t GetMemoryUsage() const override;
    void Unload() override;
    bool IsLoaded() const override;
    std::string GetFormat() const override { return "gguf"; }

    // ========== Configuration (call before Load) ==========

    // Set context window size (default: 2048)
    void SetContextSize(int n_ctx);

    // Whether this build of llama.cpp can use a graphics card
    static bool HasGraphics();

    // Set number of GPU layers to offload (default: 0 = CPU only). They run
    // there only when Load is told a graphics card.
    void SetGPULayers(int n_gpu_layers);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;

    // Goes on with these tokens, by up to `most` more, and says whether the model came to an end
    bool Write(const std::vector<int32_t>& prompt, int most, float temperature, std::vector<int32_t>& written, bool& ended);

    // Helper methods for different inference modes
    bool InferTextGeneration(
        const std::unordered_map<std::string, cyxwiz::Tensor>& inputs,
        std::unordered_map<std::string, cyxwiz::Tensor>& outputs
    );
    bool InferEmbeddings(
        const std::unordered_map<std::string, cyxwiz::Tensor>& inputs,
        std::unordered_map<std::string, cyxwiz::Tensor>& outputs
    );
    bool InferTokens(
        const std::unordered_map<std::string, cyxwiz::Tensor>& inputs,
        std::unordered_map<std::string, cyxwiz::Tensor>& outputs
    );
};

// PyTorch/LibTorch loader
class PyTorchLoader : public ModelLoader {
public:
    PyTorchLoader();
    ~PyTorchLoader() override;

    uint64_t MemoryToLoad(const std::string& model_path) override;
    bool Load(const std::string& model_path, ModelPlace place = {}) override;
    bool Infer(
        const std::unordered_map<std::string, cyxwiz::Tensor>& inputs,
        std::unordered_map<std::string, cyxwiz::Tensor>& outputs
    ) override;
    std::vector<TensorSpec> GetInputSpecs() const override;
    std::vector<TensorSpec> GetOutputSpecs() const override;
    uint64_t GetMemoryUsage() const override;
    void Unload() override;
    bool IsLoaded() const override;
    std::string GetFormat() const override { return "pytorch"; }

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

// Models that the Engine saved (.cyxmodel), read with the Engine's own reader
class CyxWizLoader : public ModelLoader {
public:
    CyxWizLoader();
    ~CyxWizLoader() override;

    uint64_t MemoryToLoad(const std::string& model_path) override;
    bool Load(const std::string& model_path, ModelPlace place = {}) override;
    bool Infer(
        const std::unordered_map<std::string, cyxwiz::Tensor>& inputs,
        std::unordered_map<std::string, cyxwiz::Tensor>& outputs
    ) override;
    std::vector<TensorSpec> GetInputSpecs() const override;
    std::vector<TensorSpec> GetOutputSpecs() const override;
    uint64_t GetMemoryUsage() const override;
    size_t RowsAtOnce() const override;
    void Unload() override;
    bool IsLoaded() const override;
    std::string GetFormat() const override { return "cyxmodel"; }

    // What its author called the model when they exported it; empty: nothing
    static std::string NameIn(const std::string& model_path);

private:
    bool ReadPackage(const std::string& model_path);

    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace servernode
} // namespace cyxwiz
