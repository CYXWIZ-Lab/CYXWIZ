// Models that the Engine saved: the package is read, built and run by the code the Engine uses for it
#include "model_loader.h"
#include "model_tensors.h"

#include "core/audio_features.h"
#include "core/dataset_batcher.h"
#include "core/executable_model.h"
#include "core/formats/cyxmodel_archive.h"
#include "core/model_graph_compile.h"
#include "core/model_importer.h"
#include "core/model_memory_estimate.h"
#include "core/path_text.h"
#include "core/spatial_batch_layout.h"
#include "core/spatial_sequential_head.h"
#include "core/training_pass.h"

#include <arrayfire.h>
#include <spdlog/spdlog.h>

#include <filesystem>

namespace cyxwiz::servernode {

namespace {

constexpr uint64_t kFloat = sizeof(float);

// What the Engine's reader says, for the model's owner
std::string InPlainWords(const std::string& problem) {
    if (problem.find("not installed") != std::string::npos) {
        return "It uses a plugin node that this node does not have. Serve it from the Engine instead.";
    }
    return problem;
}

}  // namespace

class CyxWizLoader::Impl {
public:
    std::string path;  // what the rest was read from; empty: nothing
    cyxwiz::TrainingConfiguration config;
    std::optional<int64_t> pad_id;
    TensorSpec input;
    TensorSpec output;
    uint64_t memory_usage = 0;
    size_t rows_at_once = 0;
    std::shared_ptr<cyxwiz::IExecutableModel> model;
};

CyxWizLoader::CyxWizLoader() : impl_(std::make_unique<Impl>()) {}

CyxWizLoader::~CyxWizLoader() {
    Unload();
}

std::string CyxWizLoader::NameIn(const std::string& model_path) {
    const auto name = cyxwiz::ModelImporter().ProbeFile(model_path).model_name;
    return name == "Untitled Model" ? "" : name;  // what the exporter writes for none
}

// The graph in the package says what the model takes and how large it is; no weights are read for it
bool CyxWizLoader::ReadPackage(const std::string& model_path) {
    if (impl_->path == model_path) return true;
    cyxwiz::ModelImporter reader;
    std::string graph;
    const auto package = reader.ProbeFile(model_path, &graph);
    if (!package.valid) {
        spdlog::warn("{}: {}", model_path, package.error_message);
        return Refuse("Its file cannot be read as a CyxWiz model: it is damaged, or of another kind or version.");
    }
    if (graph.empty() || !cyxwiz::formats::CyxModelArchive::IsV3(cyxwiz::PathFromText(model_path))) {
        return Refuse("It is a package of an older Engine, or one without its graph. Save the model again in the Engine.");
    }

    cyxwiz::TrainingConfiguration config;
    std::string problem;
    if (!cyxwiz::CompileModelGraph(graph, config, problem, package.input_shape)) return Refuse(InPlainWords(problem));
    if (config.HasFields()) return Refuse("It takes several inputs with names of their own. The node serves models with one input.");

    TensorSpec input;
    input.name = "input";
    input.dtype = "float32";
    if (cyxwiz::UsesSpatialSequentialInput(config) || cyxwiz::ReadsFrameSequences(config)) {
        input.shape.assign(config.input_shape.begin(), config.input_shape.end());
    } else {
        input.shape = {static_cast<int64_t>(config.input_size)};
        if (config.preprocessing_domain == cyxwiz::PreprocessingDomain::Text) input.dtype = "int64";
    }
    if (!cyxwiz::KnowsInputShape(config)) return Refuse("It does not say how many values it takes. Save the model again in the Engine.");
    input.shape.insert(input.shape.begin(), -1);
    // A token that is none is no example
    if (package.token_pad_id) input.example = *package.token_pad_id == 0 ? 1 : 0;

    const auto size = cyxwiz::EstimateTrainingMemory(config);
    if (size.available) {
        // As a job is counted, and as much again: ArrayFire keeps buffers for the next
        // request, of which the largest models here had up to 1.6 times what they need
        const uint64_t row = 2 * (size.activation_elements_per_sample + size.backward_elements_per_sample) * kFloat;
        impl_->rows_at_once = RowsFor(row);
        impl_->memory_usage = size.parameter_bytes + size.state_bytes + row * impl_->rows_at_once;
    } else {
        spdlog::warn("{}: what it needs is taken from the size of its file ({})", model_path, size.unavailable_reason);
        impl_->rows_at_once = 1;
        impl_->memory_usage = package.file_size + kRunMemory;
    }
    impl_->config = std::move(config);
    impl_->pad_id = package.token_pad_id;
    impl_->input = std::move(input);
    impl_->path = model_path;
    return true;
}

uint64_t CyxWizLoader::MemoryToLoad(const std::string& model_path) {
    return ReadPackage(model_path) ? impl_->memory_usage : 0;
}

bool CyxWizLoader::Load(const std::string& model_path, ModelPlace /*place*/) {
    if (!ReadPackage(model_path)) return false;
    try {
        cyxwiz::ModelImporter reader;
        const auto read = reader.ImportExecutableModel(model_path, impl_->model, cyxwiz::ImportOptions{});
        if (!read.success || !impl_->model) {
            Unload();
            return Refuse(InPlainWords(read.error_message));
        }
        if (impl_->pad_id) impl_->model->SetTokenPadId(impl_->pad_id);
        impl_->model->SetTraining(false);

        // One request, so that a model that cannot run here says so now
        std::unordered_map<std::string, cyxwiz::Tensor> outputs;
        const TensorSpec input = impl_->input;
        if (!Infer({{input.name, ExampleOf(input)}}, outputs)) {
            const auto problem = Problem();
            Unload();
            return Refuse("It loads, and then does not run: " + problem);
        }
        const auto& shape = outputs.at("output").Shape();
        impl_->output = {"output", {shape.begin(), shape.end()}, "float32"};
        if (!impl_->output.shape.empty()) impl_->output.shape[0] = -1;
        af::deviceGC();  // what only building it took
        return true;
    } catch (const std::exception& e) {
        Unload();
        return Refuse(InPlainWords(e.what()));
    }
}

bool CyxWizLoader::Infer(const std::unordered_map<std::string, cyxwiz::Tensor>& inputs,
                         std::unordered_map<std::string, cyxwiz::Tensor>& outputs) {
    if (!impl_->model) return Refuse("The model is not loaded.");
    if (inputs.size() != 1) return RefuseRequest("The model takes one input.");
    try {
        const auto& given = inputs.begin()->second;
        const std::vector<int64_t> shape(given.Shape().begin(), given.Shape().end());
        if (auto problem = ShapeProblem(impl_->input, shape, impl_->rows_at_once); !problem.empty()) return RefuseRequest(std::move(problem));
        cyxwiz::Batch batch;
        batch.data = InType(given, *TypeNamed(impl_->input.dtype));
        batch.size = given.Shape()[0];
        const auto output = cyxwiz::ForwardRows(*impl_->model, impl_->config, batch);
        outputs.clear();
        // The numbers alone, read here on the thread of the model's device: what stays on the device is this thread's to give back
        outputs.emplace("output", cyxwiz::Tensor(output.Shape(), output.ReadData(), output.GetDataType()));
        return true;
    } catch (const std::exception& e) {
        return Refuse(e.what());
    }
}

std::vector<TensorSpec> CyxWizLoader::GetInputSpecs() const {
    return {impl_->input};
}

std::vector<TensorSpec> CyxWizLoader::GetOutputSpecs() const {
    return {impl_->output};
}

uint64_t CyxWizLoader::GetMemoryUsage() const {
    return impl_->memory_usage;
}

size_t CyxWizLoader::RowsAtOnce() const {
    return impl_->rows_at_once;
}

void CyxWizLoader::Unload() {
    const bool had = impl_->model != nullptr;
    *impl_ = {};
    if (had) af::deviceGC();  // jobs can have it
}

bool CyxWizLoader::IsLoaded() const {
    return impl_->model != nullptr;
}

}  // namespace cyxwiz::servernode
