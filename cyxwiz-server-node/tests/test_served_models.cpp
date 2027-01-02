// Models for the owner's own programs: a model that the Engine saved gives the same
// answers here as in the Engine, takes its memory out of what is lent, comes back after
// a restart, and says why when it cannot be served.
#include "core/lent_devices.h"
#include "core/lent_memory.h"
#include "core/model_words.h"
#include "core/node_memory.h"
#include "core/processor.h"
#include "deployment_manager.h"
#include "inference.grpc.pb.h"
#include "deployment.grpc.pb.h"
#include "model_services.h"
#include "model_tensors.h"

#include "core/formats/cyxmodel_format.h"
#include "core/model_builder.h"
#include "core/model_exporter.h"
#include "core/child_process.h"
#include "core/model_graph_compile.h"
#include "core/model_importer.h"
#include "core/node_executors/tree_model_artifact.h"
#include "core/path_text.h"
#include "core/training_export_metadata.h"
#include "core/training_pass.h"

#ifdef CYXWIZ_HAS_GGUF
#include <gguf.h>
#endif

#include <arrayfire.h>
#include <catch2/catch_test_macros.hpp>
#include <fmt/format.h>
#include <grpcpp/grpcpp.h>
#include <httplib.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iostream>
#include <iterator>
#include <numeric>
#include <random>
#include <thread>

// The exporter asks this of every file it is given; none here is a tree model
std::string cyxwiz::ReadTreeModelArtifactType(const std::string&, std::string*) { return {}; }

using namespace cyxwiz::servernode;
using cyxwiz::DeviceType;
using nlohmann::json;
namespace fs = std::filesystem;

namespace {

constexpr std::uint64_t kMegabyte = core::kMegabyte;
constexpr std::chrono::seconds kLong{120};  // a busy computer

struct TempDir {
    fs::path path = fs::temp_directory_path() / ("cyxwiz-served-models-" + std::to_string(std::random_device{}()));
    TempDir() { fs::create_directories(path); }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

// The processor, whose owner lends `megabytes` of it
struct Lent {
    explicit Lent(std::uint64_t megabytes, std::uint64_t for_models = 0) {
        core::SetNodeDeviceMemory({{DeviceType::CPU, 0, megabytes * kMegabyte, "Processor"}});
        core::SetLentPaths({{DeviceType::CPU, 0, false, 0, 0}});
        core::SetMemoryForModels(for_models);
    }
    ~Lent() {
        core::SetLentPaths({});
        core::SetNodeDeviceMemory({});
        core::SetMemoryForModels(0);
        core::SetHoldJobs({});
    }
};

void Jobs(core::JobsNow jobs) {
    core::SetHoldJobs([jobs](bool, const auto& look) { look(jobs); });
}

// A graph as the editor saves it: Data Input, Dense layers, loss and optimizer. The data
// is a table, so that the graph alone does not say how wide it is.
std::string TableGraph() {
    std::ifstream file(fs::path(CYXWIZ_SOURCE_ROOT) / "examples/cyxgraph/decision_boundary/decision_boundary_mlp.cyxgraph");
    return {std::istreambuf_iterator<char>(file), {}};
}

std::string Example(const std::string& name) {
    std::ifstream file(fs::path(CYXWIZ_SOURCE_ROOT) / "examples/cyxgraph" / name);
    REQUIRE(file);
    return {std::istreambuf_iterator<char>(file), {}};
}

// A model as it is in the Engine at the end of its training, and its file
struct EngineModel {
    cyxwiz::TrainingConfiguration config;
    std::unique_ptr<cyxwiz::IExecutableModel> model;
    fs::path file;

    // `trained_shape`: of the rows its training fed it, which the Engine reads from the data
    EngineModel(const std::string& graph, const std::vector<std::int64_t>& trained_shape, fs::path saved_as,
                const cyxwiz::ExportOptions* other_options = nullptr)
        : file(std::move(saved_as)) {
        std::string problem;
        const bool compiled = cyxwiz::CompileModelGraph(graph, config, problem, trained_shape);
        INFO(problem);
        REQUIRE(compiled);
        auto built = cyxwiz::BuildExecutableFromConfig(config);
        INFO(built.error_message);
        REQUIRE(built.ok());
        model = std::move(built.model);
        model->SetTraining(false);
        const auto options = other_options ? *other_options : cyxwiz::TrainingExportMetadata(config);
        const auto saved = cyxwiz::ModelExporter().ExportCyxModel(*model, nullptr, nullptr, graph, cyxwiz::PathText(file), options);
        INFO(saved.error_message);
        REQUIRE(saved.success);
    }

    std::vector<float> Answers(const cyxwiz::Tensor& rows) {
        cyxwiz::Batch batch;
        batch.data = rows;
        batch.size = rows.Shape()[0];
        return AsFloats(cyxwiz::ForwardRows(*model, config, batch));
    }
};

cyxwiz::Tensor Rows(std::vector<size_t> shape, cyxwiz::DataType type = cyxwiz::DataType::Float32, int most = 0) {
    size_t count = 1;
    for (const auto size : shape) count *= size;
    std::vector<float> values(count);
    for (size_t i = 0; i < count; ++i) {
        values[i] = most > 0 ? static_cast<float>((i * 7 + 3) % static_cast<size_t>(most)) : std::sin(0.37f * static_cast<float>(i));
    }
    return InType(cyxwiz::Tensor(shape, values.data()), type);
}

float Difference(const std::vector<float>& one, const std::vector<float>& other) {
    if (one.size() != other.size() || one.empty()) return INFINITY;
    float most = 0;
    for (size_t i = 0; i < one.size(); ++i) most = std::max(most, std::abs(one[i] - other[i]));
    return most;
}

core::ServedModel Named(const std::string& name, const fs::path& path) {
    core::ServedModel model;
    model.name = name;
    model.path = cyxwiz::PathText(path);
    return model;
}

// The model once it has loaded or failed
ServedModelInfo Settled(const DeploymentManager& models, const std::string& name) {
    const auto end = std::chrono::steady_clock::now() + kLong;
    while (std::chrono::steady_clock::now() < end) {
        for (const auto& info : models.List()) {
            if ((info.model.name == name || info.model.id == name) && info.state != ModelState::Loading) return info;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    FAIL("It still loads: " << name);
    return {};
}

ModelAnswer AskRows(DeploymentManager& models, const std::string& name, const cyxwiz::Tensor& rows) {
    Tensors inputs;
    inputs.emplace("input", rows);
    return models.Run(name, std::move(inputs));
}

// A node's models, and what it remembers of them
struct Node {
    core::NodeMemoryFile memory;
    std::unique_ptr<DeploymentManager> models;
    explicit Node(const fs::path& path) : memory(path) {
        memory.Load("https://one.example", "https://one.example/api");
        models = std::make_unique<DeploymentManager>(memory);
    }
};

}  // namespace

// ---- the Engine's files ---------------------------------------------------

TEST_CASE("A model that the Engine saved gives the same answers here", "[served_models][package]") {
    TempDir dir;
    struct Case {
        const char* what;
        std::string graph;
        std::vector<std::int64_t> trained_shape;
        std::vector<size_t> rows;
        cyxwiz::DataType type;
        int most;
        std::vector<std::int64_t> input;
    };
    const Case cases[] = {
        {"a table", TableGraph(), {2}, {5, 2}, cyxwiz::DataType::Float32, 0, {-1, 2}},
        {"pictures", Example("model_tools/mnist_cnn.cyxgraph"), {28, 28, 1}, {3, 28, 28, 1}, cyxwiz::DataType::Float32, 0, {-1, 28, 28, 1}},
        {"tokens", Example("task50_gpt_generation_controls/causal_lm_decoder_generation_experiment.cyxgraph"), {8}, {2, 8},
         cyxwiz::DataType::Int64, 60, {-1, 8}},
    };
    for (const auto& one : cases) {
        INFO(one.what);
        // A name that is not of this computer's own letters
        EngineModel engine(one.graph, one.trained_shape, dir.path / cyxwiz::PathFromText("Bl\xC3\xBCten " + std::string(one.what) + ".cyxmodel"));
        CyxWizLoader loader;
        const auto path = cyxwiz::PathText(engine.file);
        const auto before = loader.MemoryToLoad(path);
        INFO(loader.Problem());
        REQUIRE(before > 0);
        const bool loaded = loader.Load(path);
        INFO(loader.Problem());
        REQUIRE(loaded);
        CHECK(loader.GetMemoryUsage() == before);
        REQUIRE(loader.GetInputSpecs().size() == 1);
        CHECK(loader.GetInputSpecs()[0].shape == one.input);

        const auto rows = Rows(one.rows, one.type, one.most);
        Tensors outputs;
        const bool answered = loader.Infer({{"input", rows}}, outputs);
        INFO(loader.Problem());
        REQUIRE(answered);
        CHECK(Difference(AsFloats(outputs.at("output")), engine.Answers(rows)) == 0.0f);

        // The answer is the caller's: it keeps nothing on the model's device, which another thread cannot give back
        const auto on_the_device = [] {
            size_t bytes = 0, buffers = 0, locked = 0, locked_buffers = 0;
            af::deviceMemInfo(&bytes, &buffers, &locked, &locked_buffers);
            return locked_buffers;
        };
        const auto with_an_answer = on_the_device();
        outputs.clear();
        CHECK(on_the_device() == with_an_answer);
        REQUIRE(loader.Infer({{"input", rows}}, outputs));

        // The Engine opens it again without the data that it was trained on
        std::shared_ptr<cyxwiz::IExecutableModel> opened;
        const auto imported = cyxwiz::ModelImporter().ImportExecutableModel(path, opened, {});
        INFO(imported.error_message);
        REQUIRE(imported.success);
        opened->SetTraining(false);
        cyxwiz::Batch batch;
        batch.data = rows;
        batch.size = one.rows[0];
        CHECK(Difference(AsFloats(cyxwiz::ForwardRows(*opened, engine.config, batch)), engine.Answers(rows)) == 0.0f);

        // Its example, as the node's window gives it to copy
        REQUIRE(loader.Infer({{"input", ExampleOf(loader.GetInputSpecs()[0])}}, outputs));
    }
}
TEST_CASE("What a model takes is no more than the node says", "[served_models][package]") {
    TempDir dir;
    struct Case {
        std::string graph;
        std::vector<std::int64_t> trained_shape;
        std::vector<size_t> row;
        int most;  // of token ids; 0: numbers
    };
    const Case cases[] = {
        {TableGraph(), {2}, {2}, 0},
        {Example("model_tools/mnist_cnn.cyxgraph"), {28, 28, 1}, {28, 28, 1}, 0},
        {Example("task50_gpt_generation_controls/causal_lm_decoder_generation_experiment.cyxgraph"), {8}, {8}, 60},
        {Example("cyx_transformer_enwik8/cyx_transformer_enwik8.cyxgraph"), {128}, {128}, 250},
    };
    const auto allocated = [] {
        size_t bytes = 0, buffers = 0, locked = 0, locked_buffers = 0;
        af::deviceMemInfo(&bytes, &buffers, &locked, &locked_buffers);
        return bytes;
    };
    for (const auto& one : cases) {
        EngineModel engine(one.graph, one.trained_shape, dir.path / "model.cyxmodel");
        engine.model.reset();
        af::deviceGC();
        const auto before = allocated();
        CyxWizLoader loader;
        REQUIRE(loader.Load(cyxwiz::PathText(engine.file)));
        const auto rows = loader.RowsAtOnce();
        REQUIRE(rows >= 1);
        auto shape = one.row;
        shape.insert(shape.begin(), rows);
        const auto type = one.most > 0 ? cyxwiz::DataType::Int64 : cyxwiz::DataType::Float32;
        Tensors outputs;
        REQUIRE(loader.Infer({{"input", Rows(shape, type, one.most)}}, outputs));
        INFO(rows << " rows, " << allocated() - before << " bytes of " << loader.GetMemoryUsage());
        CHECK(allocated() - before <= loader.GetMemoryUsage());
        CHECK(loader.GetMemoryUsage() >= engine.config.layers.size());

        // More at once are refused, and the number is said
        ++shape[0];
        CHECK_FALSE(loader.Infer({{"input", Rows(shape, type, one.most)}}, outputs));
        CHECK(loader.WrongRequest());
        CHECK(loader.Problem().find(std::to_string(rows) + " rows at once") != std::string::npos);
        outputs.clear();
        loader.Unload();
        CHECK(allocated() == before);
    }
}

TEST_CASE("Models compute with the threads that are lent, at most as many as there are cores", "[served_models][threads]") {
    CHECK(ModelThreads() == std::max(1, std::min(core::UsedThreads(), core::ProcessorCores())));
    if (!core::CanLimitThreads()) return;
    REQUIRE(core::UseThreads(1).empty());
    const auto few = ModelThreads();
    core::UseThreads(0);
    CHECK(few == 1);
}

#ifdef CYXWIZ_HAS_ONNX
namespace {

// The bytes of an ONNX file whose model is y = x * w, for rows of `takes` numbers and
// w = [[1, 2, 3...], [4, 5, 6...]...]. It takes any number of rows, or `only` that many.
// `scaled`: its first input is one number, and y is that many times as much.
std::string OnnxModel(int takes = 2, int gives = 3, int only = 0, bool scaled = false) {
    const auto number = [](int field, std::uint64_t value) {
        std::string bytes(1, static_cast<char>(field << 3));
        for (; value > 127; value >>= 7) bytes += static_cast<char>(value | 128);
        return bytes + static_cast<char>(value);
    };
    const auto part = [&](int field, const std::string& content) {
        auto bytes = number(field, content.size());
        bytes[0] = static_cast<char>(field << 3 | 2);
        return bytes + content;
    };
    const auto rows = [&](const std::string& name, int columns) {
        const auto number_of_rows = only > 0 ? number(1, static_cast<std::uint64_t>(only)) : part(2, "N");
        const auto shape = part(1, number_of_rows) + part(1, number(1, static_cast<std::uint64_t>(columns)));
        return part(1, name) + part(2, part(1, number(1, 1 /*float*/) + part(2, shape)));
    };
    std::vector<float> weights(static_cast<size_t>(takes) * gives);
    std::iota(weights.begin(), weights.end(), 1.0f);
    const auto w = number(1, static_cast<std::uint64_t>(takes)) + number(1, static_cast<std::uint64_t>(gives)) + number(2, 1 /*float*/) +
                   part(8, "w") + part(9, std::string(reinterpret_cast<const char*>(weights.data()), weights.size() * sizeof(float)));
    auto nodes = part(1, part(1, "x") + part(1, "w") + part(2, scaled ? "m" : "y") + part(4, "MatMul"));
    std::string scale;
    if (scaled) {
        nodes += part(1, part(1, "m") + part(1, "s") + part(2, "y") + part(4, "Mul"));
        scale = part(11, part(1, "s") + part(2, part(1, number(1, 1 /*float*/) + part(2, part(1, number(1, 1))))));
    }
    const auto graph = nodes + part(2, "product") + part(5, w) + scale + part(11, rows("x", takes)) + part(12, rows("y", gives));
    return number(1, 8 /*its version*/) + part(7, graph) + part(8, number(2, 13 /*the operators'*/));
}

}  // namespace

TEST_CASE("An ONNX model answers, and says what it needs", "[served_models][onnx]") {
    TempDir dir;
    const auto file = dir.path / cyxwiz::PathFromText("Bl\xC3\xBCten.onnx");
    std::ofstream(file, std::ios::binary) << OnnxModel();
    ONNXLoader loader;
    CHECK(loader.MemoryToLoad(cyxwiz::PathText(file)) > 0);
    const bool loaded = loader.Load(cyxwiz::PathText(file));
    INFO(loader.Problem());
    REQUIRE(loaded);
    CHECK(loader.GetMemoryUsage() > 0);
    CHECK(loader.RowsAtOnce() > 1);
    REQUIRE(loader.GetInputSpecs().size() == 1);
    CHECK(loader.GetInputSpecs()[0].name == "x");
    CHECK(loader.GetInputSpecs()[0].shape == std::vector<std::int64_t>{-1, 2});

    const float values[] = {1, 0, 0, 1, 2, -1};
    Tensors outputs;
    REQUIRE(loader.Infer({{"x", cyxwiz::Tensor({3, 2}, values)}}, outputs));
    CHECK(outputs.at("y").Shape() == std::vector<size_t>{3, 3});
    CHECK(AsFloats(outputs.at("y")) == std::vector<float>{1, 2, 3, 4, 5, 6, -2, -1, 0});
    CHECK(outputs.size() == 1);

    CHECK_FALSE(loader.Infer({{"x", cyxwiz::Tensor({1, 3}, values)}}, outputs));
    CHECK(loader.WrongRequest());
    loader.Unload();
    CHECK_FALSE(loader.IsLoaded());
    CHECK_FALSE(loader.Infer({{"x", cyxwiz::Tensor({3, 2}, values)}}, outputs));

    std::ofstream(file, std::ios::binary) << "no model";
    CHECK_FALSE(loader.Load(cyxwiz::PathText(file)));
    CHECK(loader.Problem().find("ONNX Runtime cannot load it: ") == 0);
    CHECK_FALSE(loader.Load(cyxwiz::PathText(dir.path / "none.onnx")));
}

TEST_CASE("The memory of an ONNX model is its weights and its rows", "[served_models][onnx]") {
    TempDir dir;
    const auto file = dir.path / "wide.onnx";
    std::ofstream(file, std::ios::binary) << OnnxModel(784, 512);
    ONNXLoader loader;
    REQUIRE(loader.Load(cyxwiz::PathText(file)));
    // The weights are 1.5 MB, and a row's answer is 2 KB
    constexpr std::uint64_t kWeights = 784 * 512 * sizeof(float), kRow = 512 * sizeof(float);
    CHECK(loader.RowsAtOnce() == kMostRowsAtOnce);
    CHECK(loader.GetMemoryUsage() >= kWeights + kMostRowsAtOnce * kRow);
    CHECK(loader.GetMemoryUsage() < 2 * (kWeights + kMostRowsAtOnce * kRow));
    Tensors outputs;
    CHECK(loader.Infer({{"x", Rows({kMostRowsAtOnce, 784})}}, outputs));

    // One that takes four rows and no others is never asked for more
    std::ofstream(file, std::ios::binary) << OnnxModel(784, 512, 4);
    REQUIRE(loader.Load(cyxwiz::PathText(file)));
    CHECK(loader.RowsAtOnce() == 4);
    CHECK(loader.GetMemoryUsage() >= kWeights + 4 * kRow);
    CHECK(loader.GetMemoryUsage() < 2 * kWeights);
    CHECK(loader.Infer({{"x", Rows({4, 784})}}, outputs));
    CHECK_FALSE(loader.Infer({{"x", Rows({1, 784})}}, outputs));
    CHECK(loader.WrongRequest());
}

TEST_CASE("An input of one number does not say how many rows a model takes", "[served_models][onnx]") {
    TempDir dir;
    const auto file = dir.path / "scaled.onnx";
    std::ofstream(file, std::ios::binary) << OnnxModel(2, 3, 0, true);
    ONNXLoader loader;
    const bool loaded = loader.Load(cyxwiz::PathText(file));
    INFO(loader.Problem());
    REQUIRE(loaded);
    CHECK(loader.RowsAtOnce() == kMostRowsAtOnce);
    const float twice = 2, values[] = {1, 0, 0, 1};
    Tensors outputs;
    const bool answers = loader.Infer({{"s", cyxwiz::Tensor({1}, &twice)}, {"x", cyxwiz::Tensor({2, 2}, values)}}, outputs);
    INFO(loader.Problem());
    REQUIRE(answers);
    CHECK(AsFloats(outputs.at("y")) == std::vector<float>{2, 4, 6, 8, 10, 12});
}
#endif

#ifdef CYXWIZ_HAS_GGUF
namespace {

// Writes a language model whose weights are random: it reads and writes single bytes, and
// says the same senseless ones each time it is asked the same with the temperature 0
struct SmallLanguageModel {
    std::uint32_t width = 64, layers = 2, heads = 4, head_width = 16;

    std::string Write(const fs::path& path) const {
        constexpr std::uint32_t kWords = 259;  // unknown, begin, end, and each byte
        std::ofstream file(path, std::ios::binary);
        const auto put = [&](auto value) { file.write(reinterpret_cast<const char*>(&value), sizeof(value)); };
        const auto text = [&](const std::string& words) {
            put(static_cast<std::uint64_t>(words.size()));
            file << words;
        };
        const auto number = [&](const std::string& key, auto value, gguf_type type) {
            text(key);
            put(static_cast<std::int32_t>(type));
            put(value);
        };
        const auto name = [&](const std::string& key, const std::string& value) {
            text(key);
            put(std::int32_t{GGUF_TYPE_STRING});
            text(value);
        };
        const auto list = [&](const std::string& key, gguf_type type) {
            text(key);
            put(std::int32_t{GGUF_TYPE_ARRAY});
            put(static_cast<std::int32_t>(type));
            put(std::uint64_t{kWords});
        };

        struct Weights {
            std::string name;
            std::vector<std::int64_t> shape;
        };
        const std::int64_t across = width, inside = heads * head_width, wide = 2 * width;
        std::vector<Weights> all = {{"token_embd.weight", {across, kWords}}, {"output_norm.weight", {across}}, {"output.weight", {across, kWords}}};
        for (std::uint32_t i = 0; i < layers; ++i) {
            const auto layer = "blk." + std::to_string(i) + ".";
            for (const auto& [part, shape] : std::initializer_list<std::pair<const char*, std::vector<std::int64_t>>>{
                     {"attn_norm", {across}}, {"attn_q", {across, inside}}, {"attn_k", {across, inside}}, {"attn_v", {across, inside}},
                     {"attn_output", {inside, across}}, {"ffn_norm", {across}}, {"ffn_gate", {across, wide}}, {"ffn_down", {wide, across}},
                     {"ffn_up", {across, wide}}}) {
                all.push_back({layer + part + ".weight", shape});
            }
        }

        file << "GGUF";
        put(std::uint32_t{3});
        put(static_cast<std::int64_t>(all.size()));
        put(std::int64_t{18});  // values follow
        name("general.architecture", "llama");
        for (const auto& [key, value] : std::initializer_list<std::pair<const char*, std::uint32_t>>{
                 {"context_length", 1u << 20}, {"embedding_length", width}, {"block_count", layers}, {"feed_forward_length", 2 * width},
                 {"attention.head_count", heads}, {"attention.head_count_kv", heads}, {"attention.key_length", head_width},
                 {"attention.value_length", head_width}, {"rope.dimension_count", head_width}}) {
            number(std::string("llama.") + key, value, GGUF_TYPE_UINT32);
        }
        number("llama.attention.layer_norm_rms_epsilon", 1e-5f, GGUF_TYPE_FLOAT32);
        name("tokenizer.ggml.model", "llama");
        list("tokenizer.ggml.tokens", GGUF_TYPE_STRING);
        for (const char* word : {"<unk>", "<s>", "</s>"}) text(word);
        for (int byte = 0; byte < 256; ++byte) text(fmt::format("<0x{:02X}>", byte));
        list("tokenizer.ggml.scores", GGUF_TYPE_FLOAT32);
        for (std::uint32_t i = 0; i < kWords; ++i) put(0.0f);
        list("tokenizer.ggml.token_type", GGUF_TYPE_INT32);
        for (std::int32_t type : {2, 3, 3}) put(type);  // unknown, and two that are no text
        for (int byte = 0; byte < 256; ++byte) put(std::int32_t{6});
        number("tokenizer.ggml.bos_token_id", std::uint32_t{1}, GGUF_TYPE_UINT32);
        number("tokenizer.ggml.eos_token_id", std::uint32_t{2}, GGUF_TYPE_UINT32);
        number("tokenizer.ggml.unknown_token_id", std::uint32_t{0}, GGUF_TYPE_UINT32);

        constexpr std::uint64_t kStep = 32;
        const auto count = [](const Weights& weights) {
            std::uint64_t values = 1;
            for (const auto size : weights.shape) values *= static_cast<std::uint64_t>(size);
            return values;
        };
        std::uint64_t at = 0;
        for (const auto& weights : all) {
            text(weights.name);
            put(static_cast<std::uint32_t>(weights.shape.size()));
            for (const auto size : weights.shape) put(size);
            put(std::int32_t{0});  // float32
            put(at);
            at += (count(weights) * sizeof(float) + kStep - 1) / kStep * kStep;
        }
        const auto fill = [&] {
            while (static_cast<std::uint64_t>(file.tellp()) % kStep != 0) file.put(0);
        };
        std::mt19937 numbers(7);
        for (const auto& weights : all) {
            fill();
            const bool norm = weights.shape.size() == 1;
            // Never its end word: which words it writes differs from processor to processor
            const std::uint64_t end = weights.name == "output.weight" ? 2 : kWords;
            for (std::uint64_t i = 0; i < count(weights); ++i) {
                const float value = norm ? 1.0f : static_cast<float>(numbers()) / 4294967296.0f - 0.5f;
                put(i / width == end ? 0.0f : value);
            }
        }
        fill();
        return cyxwiz::PathText(path);
    }
};

cyxwiz::Tensor TextOf(const std::string& words) { return cyxwiz::Tensor({words.size()}, words.data(), cyxwiz::DataType::UInt8); }

// llama.cpp's threads wait for each other after each step. For so small a model that is most of
// the time, and on a busy computer minutes.
struct OneThread {
    OneThread() { core::UseThreads(1); }
    ~OneThread() { core::UseThreads(0); }
};

// What it writes after `prompt`, up to `most` tokens
std::string Written(GGUFLoader& loader, const std::string& prompt, float most, float temperature = 0) {
    Tensors outputs;
    const bool wrote = loader.Infer({{"prompt", TextOf(prompt)}, {"max_tokens", cyxwiz::Tensor({1}, &most)},
                                     {"temperature", cyxwiz::Tensor({1}, &temperature)}}, outputs);
    INFO(loader.Problem());
    REQUIRE(wrote);
    const auto& text = outputs.at("completion");
    return {static_cast<const char*>(text.ReadData()), text.NumElements()};
}

std::vector<std::int32_t> TokensAfter(GGUFLoader& loader, const std::vector<std::int32_t>& tokens) {
    Tensors outputs;
    const bool wrote = loader.Infer({{"input_ids", cyxwiz::Tensor({tokens.size()}, tokens.data(), cyxwiz::DataType::Int32)}}, outputs);
    INFO(loader.Problem());
    REQUIRE(wrote);
    const auto& ids = outputs.at("output_ids");
    return {ids.ReadData<std::int32_t>(), ids.ReadData<std::int32_t>() + ids.NumElements()};
}

}  // namespace

TEST_CASE("What a language model wrote before does not change what it writes next", "[served_models][gguf]") {
    const OneThread thread;
    TempDir dir;
    const auto file = SmallLanguageModel().Write(dir.path / "small.gguf");
    GGUFLoader loader;
    loader.SetContextSize(256);
    const bool loaded = loader.Load(file);
    INFO(loader.Problem());
    REQUIRE(loaded);
    const auto first = Written(loader, "Once upon a time", 60);
    CHECK(first.size() > 10);
    CHECK(Written(loader, "Once upon a time", 60) == first);
    Written(loader, "Something else", 60);
    CHECK(Written(loader, "Once upon a time", 60) == first);
    // Asked without a temperature it writes with its usual one, by chance, and not with that of the request before
    const std::vector<std::int32_t> tokens = {1, 80, 90, 100};
    CHECK(TokensAfter(loader, tokens) != TokensAfter(loader, tokens));
}

TEST_CASE("A chat that goes on is answered as by a model that reads it for the first time", "[served_models][gguf]") {
    const OneThread thread;
    TempDir dir;
    const auto file = SmallLanguageModel().Write(dir.path / "small.gguf");
    GGUFLoader kept;
    kept.SetContextSize(512);
    REQUIRE(kept.Load(file));
    const auto anew = [&](const std::string& prompt, float most) {
        GGUFLoader loader;
        loader.SetContextSize(512);
        REQUIRE(loader.Load(file));
        return Written(loader, prompt, most);
    };
    const auto same = [&](const std::string& prompt, float most) {
        const auto written = Written(kept, prompt, most);
        CHECK(written == anew(prompt, most));
        return written;
    };
    std::string chat = "Hello, who are you?";
    for (const char* next : {"\nWhat is a tree?", "\nAnd a wood?", "\nThank you."}) chat += same(chat, 30) + next;
    same(chat, 30);
    same(chat, 30);                             // the same again
    same(chat.substr(0, 40), 30);               // a shorter one, which begins alike
    same("J" + chat.substr(1), 30);             // another beginning
    same("Something else altogether", 30);
    same(chat, 1);
    same(chat, 30);
    // The context filled to its last token, and then a chat after it
    const std::string full(505, 'a');
    same(full, 100);
    same(full.substr(0, 300), 30);
    same(chat, 30);
}

TEST_CASE("The size of a language model's context is that of its heads", "[served_models][gguf]") {
    TempDir dir;
    // Heads four times as wide as the model's width shared among them
    const SmallLanguageModel usual{64, 2, 4, 16}, wide{64, 2, 4, 64};
    const auto context = [&](const SmallLanguageModel& model, const std::string& name) {
        const auto file = model.Write(dir.path / name);
        GGUFLoader one, two;
        one.SetContextSize(1000);
        two.SetContextSize(2000);
        const bool runs = one.Load(file);
        INFO(one.Problem());
        CHECK(runs);
        return two.MemoryToLoad(file) - one.MemoryToLoad(file);
    };
    // Keys and values of two bytes a number, for each head of each layer and each token
    CHECK(context(usual, "usual.gguf") == 1000 * 2 * 4 * (16 + 16) * 2);
    CHECK(context(wide, "wide.gguf") == 1000 * 2 * 4 * (64 + 64) * 2);
}

// With a small language model: CYXWIZ_TEST_GGUF names its file
TEST_CASE("A language model writes, and an impossible request does no harm", "[.][served_models][gguf]") {
    const char* file = std::getenv("CYXWIZ_TEST_GGUF");
    REQUIRE(file);
    GGUFLoader loader;
    loader.SetContextSize(512);
    const auto before = loader.MemoryToLoad(file);
    CHECK(before > fs::file_size(file));
    REQUIRE(loader.Load(file));
    const auto text = [](const std::string& words) { return cyxwiz::Tensor({words.size()}, words.data(), cyxwiz::DataType::UInt8); };
    const float five = 5;
    Tensors outputs;
    REQUIRE(loader.Infer({{"prompt", text("Once upon a time")}, {"max_tokens", cyxwiz::Tensor({1}, &five)}}, outputs));
    CHECK(outputs.at("completion").NumElements() > 0);
    CHECK(outputs.at("tokens").ReadData<std::int32_t>()[1] <= 5);

    std::string long_text;
    for (int i = 0; i < 2000; ++i) long_text += "word ";
    CHECK_FALSE(loader.Infer({{"prompt", text(long_text)}}, outputs));
    CHECK(loader.WrongRequest());
    CHECK_FALSE(loader.Infer({{"prompt", text("")}}, outputs));
    const std::vector<float> many(513, 1.0f);
    CHECK_FALSE(loader.Infer({{"input_ids", cyxwiz::Tensor({513}, many.data())}}, outputs));
    CHECK(loader.WrongRequest());
    const float unknown[] = {1, 1e9f};
    CHECK_FALSE(loader.Infer({{"input_ids", cyxwiz::Tensor({2}, unknown)}}, outputs));
    CHECK_FALSE(loader.Infer({{"numbers", cyxwiz::Tensor({2}, unknown)}}, outputs));
    const float ids[] = {1, 100, 200};
    CHECK(loader.Infer({{"input_ids", cyxwiz::Tensor({3}, ids)}}, outputs));
}

TEST_CASE("A language model whose head says nonsense is refused", "[served_models][gguf]") {
    TempDir dir;
    // A GGUF file without weights: what it says of itself, each value with its type
    const auto head = [&](const std::string& name, const std::vector<std::pair<std::string, std::uint32_t>>& numbers) {
        std::ofstream file(dir.path / name, std::ios::binary);
        const auto put = [&](auto value) { file.write(reinterpret_cast<const char*>(&value), sizeof(value)); };
        file << "GGUF";
        put(std::uint32_t{3});
        put(std::int64_t{0});
        put(static_cast<std::int64_t>(numbers.size()));
        for (const auto& [key, number] : numbers) {
            put(static_cast<std::uint64_t>(key.size()));
            file << key;
            put(std::int32_t{GGUF_TYPE_UINT32});
            put(number);
        }
        return cyxwiz::PathText(dir.path / name);
    };
    // A number where a name, and one where the list of its words belongs
    for (const auto& path : {head("name.gguf", {{"general.architecture", 7}}), head("words.gguf", {{"tokenizer.ggml.tokens", 7}})}) {
        GGUFLoader loader;
        CHECK(loader.MemoryToLoad(path) > 0);
        CHECK_FALSE(loader.Load(path));
        CHECK(loader.Problem().find("llama.cpp cannot load it") == 0);
    }
}
#endif

TEST_CASE("A package that cannot be served says why", "[served_models][package]") {
    TempDir dir;
    CyxWizLoader loader;
    const auto refused = [&](const fs::path& file) {
        CHECK(loader.MemoryToLoad(cyxwiz::PathText(file)) == 0);
        const auto why = loader.Problem();
        CHECK_FALSE(loader.Load(cyxwiz::PathText(file)));
        CHECK_FALSE(loader.IsLoaded());
        return why;
    };

    // A node of a plugin that this node does not have
    auto graph = json::parse(TableGraph());
    for (auto& node : graph["nodes"]) {
        if (node["type"] == static_cast<int>(gui::NodeType::Dense)) {
            node["type"] = static_cast<int>(gui::NodeType::PluginCustom);
            node["extension"] = {{"contract", 1}, {"type_id", "test.files:Scale"}, {"version", "1.0.0"}, {"content_hash", ""},
                                 {"inputs", {{{"name", "Input"}, {"type", "Tensor"}}}}, {"outputs", {{{"name", "Output"}, {"type", "Tensor"}}}}};
            break;
        }
    }
    EngineModel good(TableGraph(), {2}, dir.path / "good.cyxmodel");
    const auto options = cyxwiz::TrainingExportMetadata(good.config);
    REQUIRE(cyxwiz::ModelExporter().ExportCyxModel(*good.model, nullptr, nullptr, graph.dump(),
                                                   cyxwiz::PathText(dir.path / "plugin.cyxmodel"), options).success);
    CHECK(refused(dir.path / "plugin.cyxmodel") ==
          "It uses a plugin node that this node does not have. Serve it from the Engine instead.");

    // The folder that older Engines wrote
    fs::create_directories(dir.path / "old.cyxmodel" / "weights");
    std::ofstream(dir.path / "old.cyxmodel" / "manifest.json") << json{{"version", "1.0"}, {"format", "cyxmodel"}, {"has_graph", true}};
    std::ofstream(dir.path / "old.cyxmodel" / "graph.cyxgraph") << TableGraph();
    CHECK(refused(dir.path / "old.cyxmodel").find("older Engine") != std::string::npos);

    std::ofstream(dir.path / "text.cyxmodel") << "no model";
    CHECK(refused(dir.path / "text.cyxmodel").find("cannot be read") != std::string::npos);

    // Half of a file
    std::ifstream whole(good.file, std::ios::binary);
    std::string bytes{std::istreambuf_iterator<char>(whole), {}};
    std::ofstream(dir.path / "half.cyxmodel", std::ios::binary) << bytes.substr(0, bytes.size() / 2);
    CHECK_FALSE(refused(dir.path / "half.cyxmodel").empty());

    // Requests that no answer fits
    REQUIRE(loader.Load(cyxwiz::PathText(good.file)));
    Tensors outputs;
    CHECK_FALSE(loader.Infer({{"input", Rows({1, 3})}}, outputs));
    CHECK(loader.WrongRequest());
    CHECK(loader.Problem().find("[1, 3]") != std::string::npos);
    CHECK_FALSE(loader.Infer({{"a", Rows({1, 2})}, {"b", Rows({1, 2})}}, outputs));
    CHECK(loader.WrongRequest());
    CHECK(loader.Infer({{"input", Rows({1, 2})}}, outputs));
}

// ---- the models of a node ---------------------------------------------------

TEST_CASE("The node serves a model until it is stopped", "[served_models][manager]") {
    TempDir dir;
    Lent lent(4096);
    EngineModel engine(TableGraph(), {2}, dir.path / "blobs.cyxmodel");
    Node node(dir.path / "node.json");
    auto& models = *node.models;
    std::atomic<int> changes{0};
    models.SetOnChange([&] { ++changes; });

    CHECK(models.Serve(Named("Blobs", engine.file)).problem == "Serving models is switched off in this node's settings.");
    models.SetServing(true);
    CHECK(models.Serve(Named("Nothing", dir.path / "none.cyxmodel")).problem.find("There is no file") == 0);
    std::ofstream(dir.path / "notes.txt") << "no model";
    CHECK(models.Serve(Named("Notes", dir.path / "notes.txt")).problem.find(".cyxmodel, .onnx") != std::string::npos);
    CHECK(models.List().size() == 0);

    const auto one = models.Serve(Named("Blobs", engine.file));
    const auto two = models.Serve(Named("Blobs", engine.file));
    const auto three = models.Serve(Named("", engine.file));
    REQUIRE((!one.id.empty() && !two.id.empty() && !three.id.empty()));
    CHECK(models.List()[1].model.name == "Blobs 2");
    CHECK(models.List()[2].model.name == "blobs");
    // The Engine sends no name: a package says what its author called it
    auto called = cyxwiz::TrainingExportMetadata(engine.config);
    called.model_name = "Four heaps of points";
    const EngineModel with_name(TableGraph(), {2}, dir.path / "model.cyxmodel", &called);
    const auto four = models.Serve(Named("", with_name.file));
    CHECK(models.List()[3].model.name == "Four heaps of points");
    CHECK(models.Stop(four.id).found);
    const auto info = Settled(models, "Blobs");
    INFO(info.problem);
    REQUIRE(info.state == ModelState::Answers);
    REQUIRE(Settled(models, "Blobs 2").state == ModelState::Answers);
    REQUIRE(Settled(models, "blobs").state == ModelState::Answers);
    CHECK(info.runs_on == "Processor");
    CHECK(info.since > 0);
    CHECK(info.memory > 0);
    CHECK(info.requests == 0);
    CHECK(core::ModelBytesOn(DeviceType::CPU, 0) == 3 * info.memory);
    CHECK(changes > 0);

    const auto rows = Rows({4, 2});
    for (const auto& name : {std::string("Blobs"), one.id}) {
        const auto answer = AskRows(models, name, rows);
        INFO(answer.problem);
        REQUIRE(answer.Given());
        CHECK(answer.name == "Blobs");
        CHECK(Difference(AsFloats(answer.outputs.at("output")), engine.Answers(rows)) == 0.0f);
    }
    CHECK(AskRows(models, "Blobs", Rows({4, 3})).kind == ModelAnswer::Kind::WrongRequest);
    CHECK(AskRows(models, "Roses", rows).kind == ModelAnswer::Kind::NoSuchModel);
    CHECK(Settled(models, "Blobs").requests == 2);  // that it answered
    CHECK(Settled(models, "Blobs").last_request > 0);
    CHECK(Settled(models, "Blobs").mean_ms > 0);

    const int before = changes;
    const auto stopped = models.Stop("Blobs");
    CHECK(stopped.found);
    CHECK(stopped.name == "Blobs");
    CHECK(stopped.memory == info.memory);
    CHECK(changes > before);
    CHECK(core::ModelBytesOn(DeviceType::CPU, 0) == 2 * info.memory);
    CHECK(AskRows(models, "Blobs", rows).kind == ModelAnswer::Kind::NoSuchModel);
    CHECK_FALSE(models.Stop("Blobs").found);
    models.SetServing(false);
    CHECK(models.List().size() == 0);
    CHECK(core::ModelBytesOn(DeviceType::CPU, 0) == 0);
}

TEST_CASE("Every request gets an answer", "[served_models][manager]") {
    TempDir dir;
    Lent lent(4096);
    EngineModel engine(TableGraph(), {2}, dir.path / "blobs.cyxmodel");
    Node node(dir.path / "node.json");
    auto& models = *node.models;
    models.SetServing(true);
    REQUIRE_FALSE(models.Serve(Named("Blobs", engine.file)).id.empty());
    REQUIRE(Settled(models, "Blobs").state == ModelState::Answers);

    // Each comes as the one before has gone, so many of them just as the queue is empty; and
    // the model is stopped under them
    std::atomic<int> given{0};
    std::vector<std::future<ModelAnswer::Kind>> programs;
    for (int program = 0; program < 6; ++program) {
        programs.push_back(std::async(std::launch::async, [&] {
            while (true) {
                const auto answer = AskRows(models, "Blobs", Rows({1, 2}));
                if (!answer.Given()) return answer.kind;
                ++given;
            }
        }));
    }
    const auto end = std::chrono::steady_clock::now() + kLong;
    while (given < 3000 && std::chrono::steady_clock::now() < end) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    CHECK(given >= 3000);
    models.Stop("Blobs");
    for (auto& program : programs) {
        if (program.wait_for(kLong) != std::future_status::ready) {
            std::cerr << "A request waits for ever\n";
            std::_Exit(1);  // its thread never ends
        }
        const auto kind = program.get();
        CHECK((kind == ModelAnswer::Kind::NotReady || kind == ModelAnswer::Kind::NoSuchModel));
    }
}

TEST_CASE("A model that could not be loaded stays, with the reason", "[served_models][manager]") {
    TempDir dir;
    Lent lent(4096);
    const auto file = dir.path / "blobs.cyxmodel";
    std::ofstream(file) << "no model";
    Node node(dir.path / "node.json");
    auto& models = *node.models;
    models.SetServing(true);
    const auto id = models.Serve(Named("Blobs", file)).id;
    auto info = Settled(models, id);
    REQUIRE(info.state == ModelState::Failed);
    CHECK_FALSE(info.problem.empty());
    CHECK(info.memory == 0);
    CHECK(core::ModelBytesOn(DeviceType::CPU, 0) == 0);
    const auto answer = AskRows(models, "Blobs", Rows({1, 2}));
    CHECK(answer.kind == ModelAnswer::Kind::NotReady);
    CHECK(answer.problem == "This model could not be loaded: " + info.problem);

    // Again, with the file as it is now
    fs::remove(file);
    CHECK(models.TryAgain("Blobs").empty());
    CHECK(Settled(models, id).problem.find("Its file is gone") == 0);
    EngineModel engine(TableGraph(), {2}, file);
    CHECK(models.TryAgain(id).empty());
    info = Settled(models, id);
    INFO(info.problem);
    CHECK(info.state == ModelState::Answers);
    CHECK(info.problem.empty());
    CHECK(models.TryAgain("Roses").find("No model \"Roses\"") == 0);

    // The next deployment of a file that failed takes its place
    models.Stop(id);
    std::ofstream(file) << "no model";
    REQUIRE(Settled(models, models.Serve(Named("Blobs", file)).id).state == ModelState::Failed);
    const auto next = models.Serve(Named("Blobs", file)).id;
    CHECK(models.List().size() == 1);
    CHECK(models.List()[0].model.id == next);
    CHECK(models.List()[0].model.name == "Blobs");
    REQUIRE(Settled(models, next).state == ModelState::Failed);
    CHECK(models.Stop(next).memory == 0);
}

TEST_CASE("Models take their memory out of what is lent", "[served_models][lent_memory]") {
    TempDir dir;
    EngineModel engine(TableGraph(), {2}, dir.path / "blobs.cyxmodel");
    const auto needs = [&] {
        CyxWizLoader loader;
        return loader.MemoryToLoad(cyxwiz::PathText(engine.file));
    }();
    REQUIRE(needs > 0);

    SECTION("on one card, also through a path that is not lent any more") {
        Lent lent(4000, 2000);
        core::SetNodeDeviceMemory({{DeviceType::CUDA, 0, 4000 * kMegabyte, "NVIDIA GeForce GTX 1050 Ti", true},
                                   {DeviceType::OPENCL, 0, 6000 * kMegabyte, "Intel(R) UHD Graphics 630", true},
                                   {DeviceType::OPENCL, 1, 4000 * kMegabyte, "NVIDIA_GeForce_GTX_1050_Ti", true}});
        core::SetLentPaths({{DeviceType::CUDA, 0, true, 4000}, {DeviceType::OPENCL, 1, true, 4000}});
        CHECK(core::TakeForModel({"one", DeviceType::CUDA, 0, 900 * kMegabyte}, 0).empty());
        CHECK(core::RoomOn(DeviceType::OPENCL, 1, 0).Free() == (4000 - 900) * kMegabyte);
        core::SetLentPaths({{DeviceType::OPENCL, 1, true, 4000}});  // CUDA does not work closed in
        CHECK(core::RoomOn(DeviceType::OPENCL, 1, 0).Free() == (4000 - 900) * kMegabyte);
        CHECK(core::RoomOn(DeviceType::OPENCL, 0, 0).Free() == 6000 * kMegabyte);
        core::GiveBackOfModel("one");
    }
    SECTION("all together, no more than their owner allows") {
        const core::ModelClaim one{"one", DeviceType::CPU, 0, 900 * kMegabyte}, two{"two", DeviceType::CPU, 0, 700 * kMegabyte};
        Lent lent(6048);
        CHECK(core::UsualMemoryForModels() == 1500);  // a quarter, in whole hundreds
        CHECK(core::TakeForModel(one, 0).empty());
        CHECK(core::TakeForModel(two, 0) ==
              "It needs about 700 MB, and models may take 1,500 MB together, of which 900 MB are taken. "
              "You can change that in Settings, under Models.");
        core::SetMemoryForModels(1600);
        CHECK(core::TakeForModel(two, 0).empty());
        CHECK(core::RoomOn(DeviceType::CPU, 0, 0).Free() == (6048 - 1600) * kMegabyte);
        core::GiveBackOfModel("one");
        CHECK(core::ModelBytesOn(DeviceType::CPU, 0) == 700 * kMegabyte);
        core::GiveBackOfModel("two");
    }
    SECTION("beside the jobs") {
        Lent lent(1000, 1000);
        Jobs({700 * kMegabyte, 1, 0});
        const core::ModelClaim one{"one", DeviceType::CPU, 0, 200 * kMegabyte}, two{"two", DeviceType::CPU, 0, 200 * kMegabyte};
        CHECK(core::TakeForModel(one, 0).empty());
        CHECK(core::TakeForModel(two, 0) == "It needs about 200 MB, and 100 MB of the 1,000 MB that you lend are free, "
                                            "beside the job that trains and your other models.");
        Jobs({700 * kMegabyte, 2, 0});
        CHECK(core::TakeForModel(two, 0).find("beside the jobs that train and") != std::string::npos);
        Jobs({});
        CHECK(core::TakeForModel(two, 0).empty());
        core::GiveBackOfModel("one");
        core::GiveBackOfModel("two");
    }
    SECTION("and not from what somebody was promised") {
        Lent lent(1000, 1000);
        Jobs({0, 0, 2000000000});
        const core::ModelClaim one{"one", DeviceType::CPU, 0, 100 * kMegabyte};
        CHECK(core::TakeForModel(one, 1999999000).find("This computer is reserved until ") == 0);
        // What it had before counts from the start, and less of it is no question
        core::TakeForModelAgain(one);
        CHECK(core::TakeForModel({"one", DeviceType::CPU, 0, 90 * kMegabyte}, 1999999000).empty());
        CHECK_FALSE(core::TakeForModel({"one", DeviceType::CPU, 0, 110 * kMegabyte}, 1999999000).empty());
        // A device that jobs do not use is no part of the promise
        core::SetNodeDeviceMemory({{DeviceType::CPU, 0, 1000 * kMegabyte, "Processor"},
                                   {DeviceType::CUDA, 0, 1000 * kMegabyte, "Card", true}});
        CHECK(core::TakeForModel({"two", DeviceType::CUDA, 0, 100 * kMegabyte}, 1999999000).empty());
        CHECK(core::TakeForModel(one, 2000000001).empty());  // it is over
        core::GiveBackOfModel("one");
        core::GiveBackOfModel("two");
    }
    SECTION("on each path to a device, and on no other device") {
        core::SetNodeDeviceMemory({{DeviceType::CPU, 0, 1000 * kMegabyte, "A processor"},
                                   {DeviceType::CUDA, 0, 1000 * kMegabyte, "Card", true},
                                   {DeviceType::OPENCL, 0, 1000 * kMegabyte, "Card", true},
                                   {DeviceType::OPENCL, 1, 1000 * kMegabyte, "Another card", true},
                                   {DeviceType::OPENCL, 2, 1000 * kMegabyte, "a processor (OpenCL)"}});
        core::TakeForModelAgain({"one", DeviceType::CPU, 0, 100 * kMegabyte});
        core::TakeForModelAgain({"two", DeviceType::CUDA, 0, 200 * kMegabyte});
        CHECK(core::ModelBytesOn(DeviceType::OPENCL, 2) == 100 * kMegabyte);
        CHECK(core::ModelBytesOn(DeviceType::OPENCL, 0) == 200 * kMegabyte);
        CHECK(core::ModelBytesOn(DeviceType::OPENCL, 1) == 0);
        core::GiveBackOfModel("one");
        core::GiveBackOfModel("two");
        core::SetNodeDeviceMemory({});
    }
    SECTION("so that one too large is refused and leaves nothing behind") {
        Lent lent(4096, 1);  // MB for models
        EngineModel pictures(Example("model_tools/mnist_cnn.cyxgraph"), {28, 28, 1}, dir.path / "pictures.cyxmodel");
        Node node(dir.path / "node.json");
        node.models->SetServing(true);
        const auto id = node.models->Serve(Named("Pictures", pictures.file)).id;
        const auto info = Settled(*node.models, id);
        CHECK(info.state == ModelState::Failed);
        CHECK(info.problem.find("models may take 1 MB together") != std::string::npos);
        CHECK(core::ModelBytesOn(DeviceType::CPU, 0) == 0);
        core::SetMemoryForModels(0);
        CHECK(node.models->TryAgain(id).empty());
        CHECK(Settled(*node.models, id).state == ModelState::Answers);
    }
}

TEST_CASE("Models come back by themselves after a restart", "[served_models][restart]") {
    TempDir dir;
    Lent lent(4096);
    EngineModel engine(TableGraph(), {2}, dir.path / "blobs.cyxmodel");
    const auto other = dir.path / "other.cyxmodel", gone = dir.path / "gone.cyxmodel", changed = dir.path / "changed.cyxmodel";
    for (const auto& copy : {other, gone, changed}) fs::copy_file(engine.file, copy);
    const auto memory_file = dir.path / "node.json";
    std::string id;
    std::uint64_t memory = 0;
    {
        Node node(memory_file);
        node.models->SetServing(true);
        id = node.models->Serve(Named("Blobs", engine.file)).id;
        for (const auto& [name, path] : {std::pair{"Other", other}, {"Gone", gone}, {"Changed", changed}}) {
            REQUIRE(Settled(*node.models, node.models->Serve(Named(name, path)).id).state == ModelState::Answers);
        }
        memory = Settled(*node.models, id).memory;
        node.models->Stop("Other");  // it does not come back
        node.models->SetServing(false);  // the node ends
    }
    CHECK(core::ModelBytesOn(DeviceType::CPU, 0) == 0);
    fs::remove(gone);
    std::ofstream(changed, std::ios::app) << "more";

    SECTION("with their memory before a job can come") {
        // The jobs are held, so that no model gets on: what it had counts at once all the same
        std::promise<void> go;
        const auto wait = go.get_future().share();
        std::atomic<int> load{0};
        core::SetHoldJobs([wait, &load](bool, const auto& look) {
            ++load;
            wait.wait();
            look(core::JobsNow{});
        });
        Node node(memory_file);
        node.models->SetServing(true);
        CHECK(core::ModelBytesOn(DeviceType::CPU, 0) == 3 * memory);
        const auto blobs = node.models->List()[0];
        CHECK(blobs.state == ModelState::Loading);
        CHECK(AskRows(*node.models, "Blobs", Rows({1, 2})).problem == "This model still loads.");
        // One after another, and one that waits for its turn can be stopped at once
        while (load == 0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        CHECK(load == 1);
        CHECK(node.models->Stop("Changed").found);
        go.set_value();

        const auto info = Settled(*node.models, id);
        INFO(info.problem);
        CHECK(info.state == ModelState::Answers);
        CHECK(info.model.name == "Blobs");
        CHECK(AskRows(*node.models, "Blobs", Rows({1, 2})).Given());
        CHECK(Settled(*node.models, "Gone").problem.find("Its file is gone") == 0);
        CHECK(core::ModelBytesOn(DeviceType::CPU, 0) == memory);
    }
    SECTION("but not with another file than before") {
        Node node(memory_file);
        node.models->SetServing(true);
        CHECK(Settled(*node.models, "Changed").problem.find("Its file has changed") == 0);
        // As it is now, on its owner's word
        CHECK(node.models->TryAgain("Changed").empty());
        CHECK(Settled(*node.models, "Changed").problem.find("Its file has changed") == std::string::npos);
        CHECK(node.models->List().size() == 3);
    }
    SECTION("unless their owner does not want it") {
        {
            Node node(memory_file);
            node.models->SetServing(true, true);
            CHECK(node.models->List().size() == 0);
            node.models->SetServing(false);
        }
        Node node(memory_file);
        node.models->SetServing(true);
        CHECK(node.models->List().size() == 0);
    }
    SECTION("and a broken file does not stop the node") {
        std::ofstream(memory_file) << "{\"models\": [";
        Node node(memory_file);
        node.models->SetServing(true);
        CHECK(node.models->List().size() == 0);
        CHECK(Settled(*node.models, node.models->Serve(Named("Blobs", engine.file)).id).state == ModelState::Answers);
    }
}

#ifdef CYXWIZ_HAS_ONNX
TEST_CASE("Models that had room before a restart have it after", "[served_models][restart][onnx]") {
    TempDir dir;
    Lent lent(4096);
    // Loading it takes more than having it
    const auto file = dir.path / "large.onnx";
    std::ofstream(file, std::ios::binary) << OnnxModel(4096, 4096);
    const auto memory_file = dir.path / "node.json";
    const std::vector<std::string> names = {"One", "Two", "Three"};
    std::uint64_t each = 0;
    {
        Node node(memory_file);
        node.models->SetServing(true);
        for (const auto& name : names) {
            const auto info = Settled(*node.models, node.models->Serve(Named(name, file)).id);
            REQUIRE(info.state == ModelState::Answers);
            each = std::max(each, info.memory);
        }
        node.models->SetServing(false);
    }
    REQUIRE(each < ONNXLoader().MemoryToLoad(cyxwiz::PathText(file)));
    Node node(memory_file);

    SECTION("with no more allowed than they have") { core::SetMemoryForModels(3 * each / kMegabyte + 1); }
    SECTION("while somebody has reserved the computer") { Jobs({0, 0, 4000000000}); }
    node.models->SetServing(true);
    for (const auto& name : names) {
        const auto info = Settled(*node.models, name);
        INFO(info.problem);
        CHECK(info.state == ModelState::Answers);
    }
    node.models->SetServing(false);

    // The first of them, when their owner allows less now
    core::SetMemoryForModels(2 * each / kMegabyte + 1);
    node.models->SetServing(true);
    CHECK(Settled(*node.models, "One").state == ModelState::Answers);
    CHECK(Settled(*node.models, "Two").state == ModelState::Answers);
    CHECK(Settled(*node.models, "Three").problem.find("and models may take") != std::string::npos);
    CHECK(core::ModelBytesOn(DeviceType::CPU, 0) <= 2 * each);
}
#endif

TEST_CASE("A model that still loads when the node ends comes back too", "[served_models][restart]") {
    TempDir dir;
    Lent lent(4096);
    EngineModel engine(TableGraph(), {2}, dir.path / "blobs.cyxmodel");
    const auto memory_file = dir.path / "node.json";
    std::string id;
    {
        // It has its weights, and gets no further before the node ends
        std::promise<void> reached, go;
        const auto wait = go.get_future().share();
        std::atomic<int> asked{0};
        core::SetHoldJobs([&](bool, const auto& look) {
            if (++asked == 2) {
                reached.set_value();
                wait.wait();
            }
            look(core::JobsNow{});
        });
        Node node(memory_file);
        node.models->SetServing(true);
        id = node.models->Serve(Named("Blobs", engine.file)).id;
        REQUIRE(reached.get_future().wait_for(kLong) == std::future_status::ready);
        auto ends = std::async(std::launch::async, [&] { node.models->SetServing(false); });
        while (node.models->Serving()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        go.set_value();
        ends.get();
        core::SetHoldJobs({});
    }
    Node node(memory_file);
    node.models->SetServing(true);
    REQUIRE(node.models->List().size() == 1);
    CHECK(Settled(*node.models, id).state == ModelState::Answers);
}

// ---- how programs ask them ---------------------------------------------------

TEST_CASE("Programs on this computer ask the models over HTTP", "[served_models][http]") {
    TempDir dir;
    Lent lent(4096);
    EngineModel engine(TableGraph(), {2}, dir.path / "blobs.cyxmodel");
    Node node(dir.path / "node.json");
    ModelServices services({"127.0.0.1:0", "127.0.0.1:0", "127.0.0.1", 0}, *node.models);
    CHECK(services.OnlyThisMachine());
    REQUIRE(services.Serve(true).empty());
    REQUIRE(services.Serve(true).empty());  // nothing more to do
    const auto address = services.Address();
    const int port = std::stoi(address.substr(address.find_last_of(':') + 1));
    CHECK(address == "http://localhost:" + std::to_string(port) + "/v1/predict");
    REQUIRE(Settled(*node.models, node.models->Serve(Named("Blobs", engine.file)).id).state == ModelState::Answers);

    httplib::Client client("127.0.0.1", port);
    client.set_read_timeout(kLong);
    const auto ask = [&](const std::string& path, const std::string& body) {
        const auto answer = client.Post(path, body, "application/json");
        REQUIRE(answer);
        const auto said = json::parse(answer->body, nullptr, false);
        REQUIRE(said.is_object());
        return std::pair(answer->status, said);
    };
    const auto rows = Rows({2, 2});
    const auto numbers = AsFloats(rows);
    const auto expected = engine.Answers(rows);
    const auto same = [&](const std::string& path, const json& body) {
        const auto [status, answer] = ask(path, body.dump());
        INFO(answer.dump());
        REQUIRE(status == 200);
        CHECK(answer["model"] == "Blobs");
        CHECK(answer["shape"] == json{2, 2});
        CHECK(Difference(answer["output"].get<std::vector<float>>(), expected) == 0.0f);
        // No more digits than a float32 has: "0.1", and not "0.10000000149011612"
        for (const auto& value : answer["output"]) CHECK(value.dump().size() <= 15);
    };
    const json nested = {{numbers[0], numbers[1]}, {numbers[2], numbers[3]}};
    same("/v1/predict", {{"model", "Blobs"}, {"input", nested}});
    same("/v1/predict", {{"deployment_id", node.models->List()[0].model.id}, {"input", nested}});
    same("/v1/predict", {{"model", "Blobs"}, {"input", numbers}, {"shape", {2, 2}}});
    same("/v1/predict", {{"model", "Blobs"}, {"inputs", {{"input", nested}}}});
    same("/v1/predict", {{"model", "Blobs"}, {"inputs", {{"input", {{"values", numbers}, {"shape", {2, 2}}}}}}});

    // What cannot be answered says why, with the status that fits
    const auto refused = [&](const std::string& body, int status, const std::string& code, const std::string& words) {
        const auto [got, answer] = ask("/v1/predict", body);
        INFO(body << "\n" << answer.dump());
        CHECK(got == status);
        CHECK(answer["error"]["code"] == code);
        CHECK(answer["error"]["message"].get<std::string>().find(words) != std::string::npos);
    };
    refused("{", 400, "invalid_request", "not a JSON object");
    refused("[1]", 400, "invalid_request", "not a JSON object");
    refused(R"({"input": [[1, 2]]})", 400, "invalid_request", "which model");
    refused(R"({"model": 7, "input": [[1, 2]]})", 400, "invalid_request", "\"model\" is not a text");
    refused(R"({"model": "Blobs"})", 400, "invalid_request", "has no \"input\"");
    refused(R"({"model": "Blobs", "input": "hello"})", 400, "invalid_request", "not an array of numbers");
    refused(R"({"model": "Blobs", "input": [[1, 2], [3]]})", 400, "invalid_request", "not all of one size");
    refused(R"({"model": "Blobs", "input": [[1, "2"]]})", 400, "invalid_request", "not a number");
    refused(R"({"model": "Blobs", "input": [[]]})", 400, "invalid_request", "empty row");
    refused(R"({"model": "Blobs", "input": [[[[[[[[[1]]]]]]]]]})", 400, "invalid_request", "more than 8 dimensions");
    refused(R"({"model": "Blobs", "input": [1, 2], "shape": [1, 3]})", 400, "invalid_request", "\"shape\" does not fit");
    refused(R"({"model": "Blobs", "input": [1, 2], "shape": [-1, 2]})", 400, "invalid_request", "\"shape\" does not fit");
    refused(R"({"model": "Blobs", "input": [[1, 2, 3]]})", 400, "invalid_input", "[1, 3]");
    refused(R"({"model": "Roses", "input": [[1, 2]]})", 404, "model_not_found", "No model \"Roses\"");
    std::ofstream(dir.path / "bad.cyxmodel") << "no model";
    REQUIRE(Settled(*node.models, node.models->Serve(Named("Bad", dir.path / "bad.cyxmodel")).id).state == ModelState::Failed);
    refused(R"({"model": "Bad", "input": [[1, 2]]})", 503, "model_not_ready", "could not be loaded");
    CHECK(ask("/v1/completions", R"({"model": "Blobs", "prompt": "Hello"})").first == 400);
    CHECK(ask("/v1/completions", R"({"model": "Blobs", "prompt": "Hello", "stream": true})").second["error"]["message"] ==
          "The node answers in one piece: leave out \"stream\".");
    CHECK(ask("/v1/chat/completions", R"({"model": "Blobs", "messages": []})").first == 400);
    CHECK(ask("/v1/embeddings", R"({"model": "Blobs", "input": "Hello"})").first == 400);

    const auto list = json::parse(client.Get("/v1/deployments")->body);
    REQUIRE(list["count"] == 2);
    CHECK(list["deployments"][0]["status"] == "answers");
    CHECK(list["deployments"][0]["requests"] == 5);
    CHECK(list["deployments"][0]["input_specs"][0]["shape"] == json{-1, 2});
    CHECK(list["deployments"][1]["status"] == "failed");
    CHECK_FALSE(list["deployments"][1]["problem"].get<std::string>().empty());
    CHECK(json::parse(client.Get("/v1/models")->body)["data"].size() == 1);
    CHECK(json::parse(client.Get("/v1/deployments/Blobs")->body)["name"] == "Blobs");
    CHECK(client.Get("/v1/deployments/Roses")->status == 404);
    CHECK(json::parse(client.Get("/health")->body)["active_deployments"] == 1);

    // Lists in lists without end
    const auto deep = std::string(200000, '[') + std::string(200000, ']');
    for (const auto& [path, body] : std::vector<std::pair<std::string, std::string>>{
             {"/v1/predict", R"("input": [[1, 2]], "shape": )" + deep},
             {"/v1/predict", R"("input": )" + deep},
             {"/v1/predict", R"("inputs": {"input": {"values": )" + deep + "}}"},
             {"/v1/predict", R"("inputs": {"input": {"values": [[1, 2]], "shape": )" + deep + "}}"},
             {"/v1/embeddings", R"("input": )" + deep}}) {
        CHECK(ask(path, R"({"model": "Blobs", )" + body + "}").first == 400);
    }

    // Websites in this computer's browser are not its owner's programs
    const std::string here = "127.0.0.1:" + std::to_string(port);
    const auto body = R"({"model": "Blobs", "input": [[1, 2]]})";
    const auto status = [&](const httplib::Headers& headers) {
        const auto answer = client.Post("/v1/predict", headers, body, "application/json");
        REQUIRE(answer);
        for (const auto& [name, value] : answer->headers) CHECK(name.find("Access-Control") == std::string::npos);
        return answer->status;
    };
    CHECK(status({}) == 200);
    CHECK(status({{"Host", "localhost:" + std::to_string(port)}}) == 200);
    CHECK(status({{"Host", "[::1]:" + std::to_string(port)}}) == 200);
    CHECK(status({{"Host", here}}) == 200);
    CHECK(status({{"Host", here}, {"Origin", "http://" + here}}) == 403);
    CHECK(status({{"Origin", "https://example.com"}}) == 403);
    CHECK(status({{"Origin", "null"}}) == 403);
    CHECK(status({{"Host", "example.com:" + std::to_string(port)}}) == 403);
    CHECK(status({{"Host", "localhost.example.com"}}) == 403);
    const auto options = client.Options("/v1/predict", {{"Origin", "https://example.com"}, {"Access-Control-Request-Method", "POST"}});
    REQUIRE(options);
    CHECK(options->status == 404);  // no route says what a website may do
    CHECK_FALSE(options->has_header("Access-Control-Allow-Origin"));

    // Off: the port is closed, and the models are remembered
    CHECK(services.Serve(false).empty());
    CHECK_FALSE(httplib::Client("127.0.0.1", port).Get("/health"));
    CHECK(node.models->List().size() == 0);
    CHECK(node.memory.Get().models.size() == 2);
}

// What "Copy an example" gives, pasted into this system's shell
TEST_CASE("The example of each model works as it is", "[served_models][http][example]") {
#ifdef _WIN32
    constexpr bool windows = true;
#else
    constexpr bool windows = false;
    if (cyxwiz::core::RunHidden({"curl", "--version"}) != 0) SKIP("no curl here");
#endif
    TempDir dir;
    Lent lent(4096);
    Node node(dir.path / "node.json");
    ModelServices services({"127.0.0.1:0", "127.0.0.1:0", "127.0.0.1", 0}, *node.models);
    REQUIRE(services.Serve(true).empty());
    const auto works = [&](const std::string& name, EngineModel engine, const std::vector<size_t>& shape) {
        const auto info = Settled(*node.models, node.models->Serve(Named(name, engine.file)).id);
        REQUIRE(info.state == ModelState::Answers);
        cyxwiz::daemon::ServedModel model;
        model.set_name(info.model.name);
        model.set_state(cyxwiz::daemon::MODEL_STATE_ANSWERS);
        auto* input = model.add_inputs();
        input->set_name(info.inputs[0].name);
        input->set_example(info.inputs[0].example);
        for (const auto size : ExampleShape(info.inputs[0])) input->add_shape(static_cast<std::int64_t>(size));

        const auto file = cyxwiz::PathText(dir.path / "example.txt");
        const auto command = core::ExampleCommand(model, services.Address(), windows);
        std::ofstream(dir.path / "example.txt", std::ios::binary) << command;
        const std::vector<std::string> shell =
            windows ? std::vector<std::string>{"powershell", "-NoProfile", "-NonInteractive", "-Command",
                                               "[Console]::OutputEncoding = [Text.Encoding]::UTF8; "
                                               "Invoke-Expression (Get-Content -Raw -Encoding UTF8 '" + file + "') | ConvertTo-Json -Depth 5"}
                    : std::vector<std::string>{"sh", file};
        std::string said;
        CHECK(cyxwiz::core::RunHidden(shell, &said) == 0);
        INFO(command.substr(0, 400) << "\n" << said);
        const auto answer = json::parse(said, nullptr, false);
        REQUIRE(answer.is_object());
        CHECK(answer["model"] == name);
        const std::vector<float> zeros(cyxwiz::Tensor(shape, cyxwiz::DataType::Float32).NumElements(), 0.0f);
        CHECK(Difference(answer["output"].get<std::vector<float>>(), engine.Answers(cyxwiz::Tensor(shape, zeros.data()))) < 1e-6f);
        CHECK(node.models->List().back().requests == 1);
    };
    works("It's \"mine\", Gr\xC3\xB6\xC3\x9F" "e", EngineModel(TableGraph(), {2}, dir.path / "blobs.cyxmodel"), {1, 2});
    works("Pictures", EngineModel(Example("model_tools/mnist_cnn.cyxgraph"), {28, 28, 1}, dir.path / "pictures.cyxmodel"), {1, 28, 28, 1});
    services.Serve(false);
}

TEST_CASE("The Engine deploys a model over gRPC, and programs ask it there too", "[served_models][grpc]") {
    namespace pb = cyxwiz::protocol;
    TempDir dir;
    Lent lent(4096);
    EngineModel engine(TableGraph(), {2}, dir.path / "blobs.cyxmodel");
    Node node(dir.path / "node.json");
    node.models->SetServing(true);
    DeploymentHandler deployment("127.0.0.1:0", *node.models);
    InferenceServer inference("127.0.0.1:0", *node.models);
    REQUIRE(deployment.Start("http://localhost:8082/v1/predict"));
    REQUIRE(inference.Start());
    const auto to = [](int port) {
        return grpc::CreateChannel("127.0.0.1:" + std::to_string(port), grpc::InsecureChannelCredentials());
    };
    const auto deploy = pb::DeploymentService::NewStub(to(deployment.GetPort()));
    const auto ask = pb::InferenceService::NewStub(to(inference.GetPort()));

    pb::CreateDeploymentRequest create;
    create.mutable_config()->mutable_model()->set_name("Blobs");
    create.mutable_config()->mutable_model()->set_local_path(cyxwiz::PathText(engine.file));
    pb::CreateDeploymentResponse created;
    grpc::ClientContext create_context;
    REQUIRE(deploy->CreateDeployment(&create_context, create, &created).ok());
    REQUIRE(created.status() == pb::STATUS_SUCCESS);
    const auto id = created.deployment().deployment_id();
    CHECK(created.deployment().endpoint_url() == "http://localhost:8082/v1/predict");
    REQUIRE(Settled(*node.models, id).state == ModelState::Answers);

    create.mutable_config()->mutable_model()->set_local_path("nowhere.cyxmodel");
    pb::CreateDeploymentResponse not_created;
    grpc::ClientContext not_context;
    REQUIRE(deploy->CreateDeployment(&not_context, create, &not_created).ok());
    CHECK(not_created.status() == pb::STATUS_FAILED);
    CHECK(not_created.error().message().find("There is no file nowhere.cyxmodel") == 0);

    const auto rows = Rows({3, 2});
    pb::InferRequest request;
    request.set_deployment_id(id);
    auto* input = request.add_inputs();
    input->set_name("input");
    input->add_shape(3);
    input->add_shape(2);
    input->set_dtype(pb::DATA_TYPE_FLOAT32);
    input->set_data(rows.ReadData(), rows.NumBytes());
    pb::InferResponse answer;
    grpc::ClientContext ask_context;
    REQUIRE(ask->Infer(&ask_context, request, &answer).ok());
    INFO(answer.error().message());
    REQUIRE(answer.status() == pb::STATUS_SUCCESS);
    REQUIRE(answer.outputs_size() == 1);
    CHECK(answer.outputs(0).name() == "output");
    const auto* values = reinterpret_cast<const float*>(answer.outputs(0).data().data());
    CHECK(Difference({values, values + answer.outputs(0).data().size() / sizeof(float)}, engine.Answers(rows)) == 0.0f);

    // Fewer bytes than the shape says
    input->set_data(rows.ReadData(), rows.NumBytes() - 4);
    pb::InferResponse refused;
    grpc::ClientContext refused_context;
    REQUIRE(ask->Infer(&refused_context, request, &refused).ok());
    CHECK(refused.status() == pb::STATUS_FAILED);
    CHECK(refused.error().message().find("do not fit its shape") != std::string::npos);

    pb::ListDeploymentsResponse list;
    grpc::ClientContext list_context;
    REQUIRE(deploy->ListDeployments(&list_context, {}, &list).ok());
    REQUIRE(list.deployments_size() == 1);
    CHECK(list.deployments(0).config().model().name() == "Blobs");
    CHECK(list.deployments(0).status() == pb::DEPLOYMENT_STATUS_RUNNING);
    CHECK(list.deployments(0).total_requests() == 1);

    pb::StopDeploymentRequest stop;
    stop.set_deployment_id(id);
    pb::StopDeploymentResponse stopped;
    grpc::ClientContext stop_context;
    REQUIRE(deploy->StopDeployment(&stop_context, stop, &stopped).ok());
    CHECK(stopped.status() == pb::STATUS_SUCCESS);
    CHECK(node.models->List().size() == 0);
}

#ifdef CYXWIZ_HAS_ONNX
TEST_CASE("The answer is the model's first output, whatever its name", "[served_models][http][onnx]") {
    TempDir dir;
    Lent lent(4096);
    std::ofstream(dir.path / "sums.onnx", std::ios::binary) << OnnxModel();
    Node node(dir.path / "node.json");
    ModelServices services({"127.0.0.1:0", "127.0.0.1:0", "127.0.0.1", 0}, *node.models);
    REQUIRE(services.Serve(true).empty());
    const auto address = services.Address();
    REQUIRE(Settled(*node.models, node.models->Serve(Named("Sums", dir.path / "sums.onnx")).id).state == ModelState::Answers);
    httplib::Client client("127.0.0.1", std::stoi(address.substr(address.find_last_of(':') + 1)));
    const auto said = client.Post("/v1/predict", R"({"model": "Sums", "input": [[1, 0], [2, -1]]})", "application/json");
    REQUIRE(said);
    const auto answer = json::parse(said->body);
    INFO(said->body);
    CHECK(answer["output"] == json({1, 2, 3, -2, -1, 0}));
    CHECK(answer["shape"] == json({2, 3}));
}
#endif

#ifdef CYXWIZ_HAS_GGUF
TEST_CASE("A text that nobody waits for is not written to its end", "[served_models][http][gguf]") {
    TempDir dir;
    Lent lent(4096);
    Node node(dir.path / "node.json");
    ModelServices services({"127.0.0.1:0", "127.0.0.1:0", "127.0.0.1", 0}, *node.models);
    REQUIRE(services.Serve(true).empty());
    const auto address = services.Address();
    const int port = std::stoi(address.substr(address.find_last_of(':') + 1));
    auto model = Named("Small", cyxwiz::PathFromText(SmallLanguageModel().Write(dir.path / "small.gguf")));
    model.context_size = 32768;
    const auto id = node.models->Serve(model).id;
    REQUIRE(Settled(*node.models, id).state == ModelState::Answers);

    const json much = {{"model", "Small"}, {"prompt", "Once upon a time"}, {"max_tokens", 32000}, {"temperature", 0}};
    httplib::Client hasty("127.0.0.1", port);
    hasty.set_read_timeout(std::chrono::milliseconds(200));
    CHECK_FALSE(hasty.Post("/v1/completions", much.dump(), "application/json"));
    hasty.stop();
    httplib::Client patient("127.0.0.1", port);
    patient.set_read_timeout(kLong);
    const auto answer = patient.Post("/v1/completions", R"({"model": "Small", "prompt": "Hello", "max_tokens": 4})", "application/json");
    REQUIRE(answer);
    CHECK(answer->status == 200);
    // The one that was given up is none that the model answered
    CHECK(Settled(*node.models, id).requests == 1);
}
#endif

TEST_CASE("Programs are told the address that the node listens on", "[served_models][http]") {
    TempDir dir;
    Node node(dir.path / "node.json");
    const auto address = [&](const std::string& listens) {
        return ModelServices({"127.0.0.1:0", "127.0.0.1:0", listens, 8082}, *node.models).Address();
    };
    for (const auto* here : {"127.0.0.1", "localhost", "::1", "0.0.0.0", "::"}) CHECK(address(here) == "http://localhost:8082/v1/predict");
    // On one network alone, nothing answers at "localhost"
    CHECK(address("192.168.1.20") == "http://192.168.1.20:8082/v1/predict");
    CHECK(address("fd00::20") == "http://[fd00::20]:8082/v1/predict");
}

TEST_CASE("A port that is taken is said, and nothing stays half open", "[served_models][http]") {
    TempDir dir;
    Lent lent(4096);
    Node one(dir.path / "one.json"), two(dir.path / "two.json");
    ModelServices first({"127.0.0.1:0", "127.0.0.1:0", "127.0.0.1", 0}, *one.models);
    REQUIRE(first.Serve(true).empty());
    const auto address = first.Address();
    const int port = std::stoi(address.substr(address.find_last_of(':') + 1));
    ModelServices second({"127.0.0.1:0", "127.0.0.1:0", "127.0.0.1", port}, *two.models);
    CHECK(second.Serve(true).find(std::to_string(port) + ", the one programs use (network.http_api_port)") != std::string::npos);
    CHECK_FALSE(two.models->Serving());
    first.Serve(false);
    CHECK(second.Serve(true).empty());
    CHECK(two.models->Serving());

    // "localhost" leads to ::1 as well, and first: another program there would get the requests
    httplib::Server other;
    const int other_port = other.bind_to_any_port("::1");
    if (other_port < 0) return;  // a machine without IPv6
    CHECK(httplib::Client("::1", port).Get("/health"));
    std::thread listens([&] { other.listen_after_bind(); });
    other.wait_until_ready();
    ModelServices third({"127.0.0.1:0", "127.0.0.1:0", "127.0.0.1", other_port}, *one.models);
    CHECK(third.Serve(true).find("network.http_api_port") != std::string::npos);
    CHECK_FALSE(httplib::Client("127.0.0.1", other_port).Get("/health"));
    other.stop();
    listens.join();
    CHECK(third.Serve(true).empty());
}
