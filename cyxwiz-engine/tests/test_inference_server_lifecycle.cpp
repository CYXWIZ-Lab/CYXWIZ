#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#endif

#include "core/formats/cyxmodel_format.h"
#include "gui/panels/serving_model_selection.h"
#include "core/graph_compiler.h"
#include "core/graph_model.h"
#include "core/model_builder.h"
#include "core/model_exporter.h"
#include "core/model_importer.h"
#include "core/sequence_length_readers.h"
#include "core/training_export_metadata.h"
#include "inference/local_inference_server.h"
#include "inference/text_inference_input.h"
#include "serving/inference_server.h"
#include "oracle/oracle_test.h"
#include "core/execution_device_context.h"

#include <cyxwiz/sequential.h>
#include <cyxwiz/tokenizer.h>
#include <cyxwiz/utilities.h>
#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <utility>
#include <vector>
#include <stdexcept>
#include <thread>

namespace cyxwiz {
// Only used with a stopped listener. Exercise the real HTTP dispatch path.
struct LocalInferenceServerTestAccess {
    static void Observe(LocalInferenceServer& server, SequentialModel::ForwardObserver observer) {
        server.model_->SetForwardObserver(std::move(observer));
    }
    static void MakeDeviceUnavailable(LocalInferenceServer& server) {
        auto context = std::make_unique<ExecutionDeviceContext>(*server.model_context_);
        context->effective_device_id = -1;
        server.model_context_ = std::move(context);
    }
};
}  // namespace cyxwiz

namespace {
int checks = 0;
void Check(bool condition, const std::string& message) {
    ++checks;
    if (!condition) throw std::runtime_error(message);
}

// Reserve the same IPv4 wildcard address used by both production listeners.
// Readiness requests below still use loopback.
class OccupiedPort {
public:
    OccupiedPort() {
        // Override httplib's default SO_REUSEPORT/ADDR on every platform so a
        // second listener cannot intentionally share this fixture's port.
        server_.set_socket_options([](auto socket) {
#ifdef _WIN32
            const int exclusive = 1;
            if (::setsockopt(socket, SOL_SOCKET, SO_EXCLUSIVEADDRUSE,
                             reinterpret_cast<const char*>(&exclusive), sizeof(exclusive)) != 0) {
                throw std::runtime_error("Could not reserve exclusive fixture port");
            }
#else
            (void)socket;
#endif
        });
        port = server_.bind_to_any_port("0.0.0.0");
        Check(port > 0, "reserve fixture port on the listener's bind address");
        worker_ = std::thread([this] { server_.listen_after_bind(); });
        server_.wait_until_ready();
        Check(server_.is_running(), "fixture port is listening");
    }
    ~OccupiedPort() {
        server_.stop();
        if (worker_.joinable()) worker_.join();
    }
    int port = 0;
private:
    httplib::Server server_;
    std::thread worker_;
};

void CheckHealth(int port) {
    httplib::Client client("127.0.0.1", port);
    client.set_connection_timeout(2);
    client.set_read_timeout(2);
    const auto response = client.Get("/health");
    Check(response && response->status == 200, "Start returns only after health endpoint is ready");
}

struct ModelFixture {
    std::filesystem::path root;
    std::filesystem::path path;
    explicit ModelFixture(bool tagger = false, bool batch_first = true) {
        root = std::filesystem::temp_directory_path() /
            ("cyxwiz-serving-lifecycle-" + cyxwiz::Utilities::GenerateUUIDs(1).front());
        std::filesystem::create_directory(root);
        path = root / "model.cyxmodel";
        using json = nlohmann::json;
        const auto node = [](int id, gui::NodeType type, const json& parameters) {
            return json{{"id", id}, {"name", "Fixture " + std::to_string(id)},
                        {"type", static_cast<int>(type)}, {"parameters", parameters}};
        };
        json graph = {
            {"nodes", json::array({
                node(1, gui::NodeType::DataInput, {{"shape", "[2]"}, {"dataset_name", "lifecycle_fixture"}}),
                node(2, gui::NodeType::Dense, {{"units", "2"}}),
                node(3, gui::NodeType::Output, {{"num_classes", "2"}}),
                node(4, gui::NodeType::MSELoss, json::object()),
                node(5, gui::NodeType::Adam, {{"learning_rate", "0.001"}})})},
            {"links", json::array({
                json{{"id", 1}, {"from_node", 1}, {"to_node", 2}},
                json{{"id", 2}, {"from_node", 2}, {"to_node", 3}},
                json{{"id", 3}, {"from_node", 2}, {"to_node", 4}},
                json{{"id", 4}, {"from_node", 5}, {"to_node", 4}}})}};
        cyxwiz::SequentialModel model;
        if (tagger) {
            graph["nodes"][0]["parameters"]["shape"] = "[5]";
            graph["nodes"][1] = node(2, gui::NodeType::Embedding,
                                    {{"num_embeddings", "6"}, {"embedding_dim", "3"}});
            graph["nodes"][2]["parameters"]["num_classes"] = "3";
            model.Add<cyxwiz::EmbeddingModule>(6, 3, -1);
        } else {
            model.Add<cyxwiz::LinearModule>(2, 2, true);
        }
        auto parameters = model.GetModule(0)->GetParameters();
        for (auto& [name, parameter] : parameters) {
            float* values = parameter.MutableData<float>();
            if (tagger) {
                Check(parameter.NumElements() == 18, "tagger embedding shape");
                for (size_t i = 0; i < 18; ++i)
                    values[i] = i / 3 % 3 == i % 3 ? static_cast<float>(i / 3 + 1) : -1.0f;
            } else {
                std::fill_n(values, parameter.NumElements(), name == "weight" ? 1.0f : 0.0f);
            }
        }
        model.GetModule(0)->SetParameters(parameters);
        cyxwiz::ExportOptions options;
        options.format = cyxwiz::ModelFormat::CyxModel;
        options.include_graph = true;
        options.include_training_history = false;
        options.include_optimizer_state = false;
        if (tagger) {
            const auto tags = root / "tags.txt";
            std::ofstream(tags) << "O\nB\nI\n";
            options.sequence_tag_vocabulary_path = tags.string();
            options.sequence_batch_first = batch_first;
        }
        cyxwiz::ModelExporter exporter;
        const auto exported = exporter.ExportCyxModel(
            model, nullptr, nullptr, graph.dump(), path.string(), options);
        Check(exported.success, "export lifecycle fixture: " + exported.error_message);
    }
    ~ModelFixture() {
        std::error_code error;
        std::filesystem::remove(path, error);
        std::filesystem::remove(root / "tags.txt", error);
        std::filesystem::remove(root, error);
    }
};

void TestServingAssetsSnapshot() {
    using cyxwiz::formats::CyxModelArchive;
    ModelFixture tagger(true, false);
    auto files = CyxModelArchive::Read(tagger.path);
    const auto& tags = files.at("sequence/tag_vocab.txt");
    files["tokenizer/model.spm.fb"] = {'a', 0, 'b'};
    CyxModelArchive::WriteBinary(tagger.path, files);

    cyxwiz::ModelImporter importer;
    cyxwiz::SequentialModel model;
    cyxwiz::formats::CyxModelServingAssets assets;
    const auto loaded = importer.ImportCyxModel(tagger.path.string(), model, {},
        [&](int step, int, const std::string&) {
            // Extraction is complete. Loading the model must no longer need the source file.
            if (step == 1) std::filesystem::remove(tagger.path);
        }, &assets);
    Check(loaded.success && !std::filesystem::exists(tagger.path), "import captured package: " + loaded.error_message);
    Check(assets.metadata.valid && assets.metadata.has_sequence_tag_vocabulary &&
              !assets.metadata.sequence_batch_first && assets.tag_vocab == std::string(tags.begin(), tags.end()),
          "the captured tagger retains its own layout and tag vocabulary");
    Check(assets.tokenizer_model == std::string("a\0b", 3), "capture fallback tokenizer bytes including NUL");

    ModelFixture plain;
    cyxwiz::SequentialModel replacement;
    const auto next = importer.ImportCyxModel(plain.path.string(), replacement, {}, nullptr, &assets);
    Check(next.success && !assets.metadata.has_sequence_tag_vocabulary &&
              assets.tag_vocab.empty() && assets.tokenizer_model.empty(),
          "a later model does not inherit deployment assets");
}

void TestSequenceRequests(bool batch_first) {
    using json = nlohmann::json;
    ModelFixture tagger(true, batch_first);
    cyxwiz::LocalInferenceServer server;
    const bool loaded = server.LoadModel(tagger.path.string());
    Check(loaded, "load exported tagger: " + server.GetLastError());
    const auto text = server.GetTextRuntime();
    Check(!text.runtime && text.reason.empty(), "a model that writes no text has no text runtime, and no reason is given: " + text.reason);
    Check(server.Start(0), "start tagger");
    httplib::Client client("127.0.0.1", server.GetPort());
    client.set_read_timeout(30);
    const json words = {{1, 2, 3, 4, 5}, {5, 4, 3, 2, 1}};
    json input = {{"word_ids", words}, {"sequence_lengths", {2, 5}}};
    auto predict = [&] { return client.Post("/v1/predict", json{{"input", input}}.dump(), "application/json"); };
    const auto response = predict();
    Check(response && response->status == 200,
          "one length per request row: " + (response ? response->body : "no response"));
    const auto result = json::parse(response->body);
    Check(result.at("shape") == json::array({2, 5, 3}), "preserve actual batch-first output shape");
    const auto& decoded = result.at("sequence");
    Check(decoded.at("batch_first") == true && decoded.at("effective_lengths") == json::array({2, 5}),
          "report actual output axes and clip by request row");
    Check(decoded.at("tag_ids") == json::array({{1, 2}, {2, 1, 0, 2, 1}}) &&
              decoded.at("tag_labels") == json::array({{"B", "I"}, {"I", "B", "O", "I", "B"}}),
          "tag winners and labels stay with the original request row");
    size_t index = 0;
    for (const auto& row : words)
        for (const auto& token : row)
            for (int tag = 0; tag < 3; ++tag) {
                const int id = token.get<int>();
                Check(result.at("output").at(index++) == (id % 3 == tag ? id + 1 : -1),
                      "raw embedding scores stay in original order");
            }
    input.erase("sequence_lengths");
    const auto full = predict();
    Check(full && full->status == 200 &&
              json::parse(full->body).at("sequence").at("effective_lengths") == json::array({5, 5}),
          "without lengths each row has five tags");
    input["sequence_lengths"] = {1, 2, 3, 4, 5};
    const auto wrong = predict();
    Check(wrong && wrong->status == 400, "one length per timestep is rejected");
    server.Stop();
}

void TestLegacy(int occupied_port) {
    cyxwiz::InferenceServer server;
    const auto owner = std::this_thread::get_id();
    int ready_callbacks = 0;
    server.SetStatusCallback([&](bool running, const std::string&) {
        Check(std::this_thread::get_id() == owner, "status callback runs on owner thread");
        if (running) {
            ++ready_callbacks;
            Check(server.IsRunning(), "ready callback observes running server");
        }
    });
    for (int attempt = 0; attempt < 2; ++attempt) {
        Check(!server.Start(occupied_port), "legacy occupied port returns false");
        Check(!server.IsRunning(), "legacy bind failure leaves stopped state");
    }
    for (int cycle = 0; cycle < 3; ++cycle) {
        Check(server.Start(0), "legacy restart succeeds after bind failure or stop");
        CheckHealth(server.GetPort());
        server.Stop();
        server.Stop();
        Check(!server.IsRunning(), "legacy Stop is idempotent");
    }
    Check(ready_callbacks == 3, "no ready notification on failed bind");
    Check(!server.Start(-1), "legacy invalid port rejected");
    { cyxwiz::InferenceServer failed; Check(!failed.Start(occupied_port), "legacy failure before destruction"); }
    { cyxwiz::InferenceServer active; Check(active.Start(0), "legacy active destruction fixture"); }
}

void TestLocal(int occupied_port, const std::filesystem::path& model) {
    cyxwiz::LocalInferenceServer server;
    Check(!server.Start(0), "local start requires a model");
    Check(server.LoadModel(model.string()), "local fixture model loads: " + server.GetLastError());
    for (int attempt = 0; attempt < 2; ++attempt) {
        Check(!server.Start(occupied_port), "local occupied port returns false");
        Check(!server.IsRunning(), "local bind failure leaves stopped state");
        Check(!server.GetLastError().empty(), "local bind failure is actionable");
    }
    for (int cycle = 0; cycle < 3; ++cycle) {
        Check(server.Start(0), "local restart succeeds after bind failure or stop");
        Check(server.GetLastError().empty(), "successful local retry clears error");
        CheckHealth(server.GetPort());
        server.Stop();
        server.Stop();
        Check(!server.IsRunning(), "local Stop is idempotent");
    }
    Check(!server.Start(65536), "local invalid port rejected");
    {
        cyxwiz::LocalInferenceServer failed;
        Check(failed.LoadModel(model.string()), "load failed-destruction fixture");
        Check(!failed.Start(occupied_port), "local failure before destruction");
    }
    {
        cyxwiz::LocalInferenceServer active;
        Check(active.LoadModel(model.string()), "load active-destruction fixture");
        Check(active.Start(0), "local active destruction fixture");
    }
}

using json = nlohmann::json;

std::vector<float> HostValues(const cyxwiz::Tensor& tensor) {
    const float* data = tensor.ReadData<float>();
    return std::vector<float>(data, data + tensor.NumElements());
}

// The saved model's lengths contract (the exporter writes it, the server
// pairs it with the model it rebuilds from the saved graph). Graphs in the
// importer's saved form: nodes by id, links by node.
json TokenGraph() {
    const auto node = [](int id, gui::NodeType type, const json& parameters) {
        return json{{"id", id}, {"name", "Tokens " + std::to_string(id)},
                    {"type", static_cast<int>(type)}, {"parameters", parameters}};
    };
    const json nodes = json::array({
        node(1, gui::NodeType::DataInput, {{"shape", "[8]"}, {"dataset_name", "lifecycle_tokens"}}),
        node(2, gui::NodeType::Embedding, {{"num_embeddings", "20"}, {"embedding_dim", "6"}}),
        node(3, gui::NodeType::Conv1D, {{"filters", "4"}, {"kernel_size", "3"}, {"padding", "same"}}),
        node(4, gui::NodeType::ReLU, json::object()),
        node(5, gui::NodeType::GlobalMaxPool, json::object()),
        node(6, gui::NodeType::Dense, {{"units", "3"}}),
        node(7, gui::NodeType::Output, {{"num_classes", "3"}}),
        node(8, gui::NodeType::CrossEntropyLoss, json::object()),
        node(9, gui::NodeType::Adam, {{"learning_rate", "0.001"}})});
    const std::vector<std::pair<int, int>> edges = {{1, 2}, {2, 3}, {3, 4}, {4, 5}, {5, 6}, {6, 7}, {6, 8}, {9, 8}};
    json links = json::array();
    for (size_t i = 0; i < edges.size(); ++i)
        links.push_back(json{{"id", static_cast<int>(i + 1)}, {"from_node", edges[i].first}, {"to_node", edges[i].second}});
    return json{{"nodes", nodes}, {"links", links}};
}

// The graph as the importer compiles it, for a run on padded token rows
// (pad id 0, as a Text Tokenizer's table gives them).
cyxwiz::TrainingConfiguration CompiledTokenRun(const json& graph) {
    std::vector<gui::MLNode> nodes;
    for (const auto& n : graph["nodes"]) {
        gui::MLNode node;
        node.id = n["id"];
        node.name = n["name"];
        node.type = static_cast<gui::NodeType>(n["type"].get<int>());
        node.parameters = n["parameters"].get<std::map<std::string, std::string>>();
        nodes.push_back(node);
    }
    std::vector<gui::NodeLink> links;
    for (const auto& l : graph["links"]) {
        gui::NodeLink link;
        link.id = l["id"];
        link.from_node = l["from_node"];
        link.to_node = l["to_node"];
        links.push_back(link);
    }
    cyxwiz::TrainingConfiguration config =
        cyxwiz::GraphCompiler{}.Compile(nodes, links, true, cyxwiz::GraphCompiler::Purpose::ModelImport);
    Check(config.is_valid, "the token graph compiles: " + config.error_message);
    config.token_padding = cyxwiz::TokenPadding{0};
    return config;
}

// A package of `model` with the given lengths contract (none: an older file).
std::filesystem::path SaveTokenPackage(const std::filesystem::path& root, const std::string& name,
                                       cyxwiz::SequentialModel& model, const json& graph,
                                       cyxwiz::ExportOptions options) {
    const auto path = root / (name + ".cyxmodel");
    options.format = cyxwiz::ModelFormat::CyxModel;
    options.include_graph = true;
    options.include_training_history = false;
    options.include_optimizer_state = false;
    cyxwiz::ModelExporter exporter;
    const auto exported = exporter.ExportCyxModel(model, nullptr, nullptr, graph.dump(), path.string(), options);
    Check(exported.success, "export " + name + ": " + exported.error_message);
    return path;
}

json Post(int port, const json& body) {
    httplib::Client client("127.0.0.1", port);
    client.set_connection_timeout(5);
    client.set_read_timeout(30);
    const auto response = client.Post("/v1/predict", body.dump(), "application/json");
    Check(response != nullptr, "the predict request reaches the server");
    Check(response->status == 200, "predict answers 200: " + response->body);
    return json::parse(response->body);
}

void TestLengthsContract() {
    const auto root = std::filesystem::temp_directory_path() /
        ("cyxwiz-serving-lengths-" + cyxwiz::Utilities::GenerateUUIDs(1).front());
    std::filesystem::create_directory(root);

    // Padded token rows: lengths 8, 5, 2, 1, the pad id 0 after them.
    const std::vector<int32_t> lengths = {8, 5, 2, 1};
    std::vector<float> ids(4 * 8, 0.0f);
    json rows = json::array();
    for (size_t r = 0; r < lengths.size(); ++r) {
        json row = json::array();
        for (size_t t = 0; t < 8; ++t) {
            if (static_cast<int64_t>(t) < lengths[r]) ids[r * 8 + t] = static_cast<float>(1 + (r * 7 + t * 3) % 19);
            row.push_back(ids[r * 8 + t]);
        }
        rows.push_back(row);
    }
    const cyxwiz::Tensor batch({4, 8}, ids.data());

    // A text CNN on padded token rows: Conv1D and the closing max read each
    // row's own steps. Its scores as the Engine's Run Test gives them (the
    // batch's lengths), and as the same layers give them without the lengths.
    const json cnn = TokenGraph();
    const auto cnn_run = CompiledTokenRun(cnn);
    auto built = cyxwiz::BuildExecutableFromConfig(cnn_run);
    Check(built.ok(), "the text CNN builds: " + built.error_message);
    built.model->SetTraining(false);
    built.model->SetSequenceLengths(std::make_shared<const cyxwiz::SequenceLengths>(
        cyxwiz::Tensor({lengths.size()}, lengths.data(), cyxwiz::DataType::Int32), 8));
    const auto run_test = HostValues(built.model->Forward(batch));
    cyxwiz::SequentialModel& cnn_model = *built.model->AsSequentialModel();
    const auto unmasked = HostValues(cnn_model.Forward(batch));
    double padding_effect = 0.0;
    for (size_t i = 0; i < run_test.size(); ++i)
        padding_effect = (std::max)(padding_effect, std::abs(static_cast<double>(run_test[i]) - unmasked[i]));
    Check(padding_effect > 1e-4, "the padding changes the text CNN's scores (else the check proves nothing): " +
                                     std::to_string(padding_effect));

    // Saved through the export the Studio writes: the contract is in the
    // package and the server serves the rows as Run Test scored them.
    const auto options = cyxwiz::TrainingExportMetadata(cnn_run);
    const auto flags = cyxwiz::SequenceLengthReaderFlags(cnn_run);
    Check(options.token_pad_id == std::optional<int64_t>{0} && flags == std::vector<bool>({true, true}),
          "the run's contract: pad id 0, Conv1D and the closing max read the lengths");
    const auto saved = SaveTokenPackage(root, "text_cnn", cnn_model, cnn, options);
    const auto probe = cyxwiz::formats::CyxModelFormat{}.Probe(saved.string());
    Check(probe.token_pad_id == std::optional<int64_t>{0} && probe.sequence_length_readers == flags,
          "the saved package carries the lengths contract the run had");
    {
        cyxwiz::LocalInferenceServer server;
        Check(server.LoadModel(saved.string()), "the text CNN package loads: " + server.GetLastError());
        Check(server.Start(0), "the server starts: " + server.GetLastError());
        const json answer = Post(server.GetPort(), json{{"input", rows}});
        const auto served = answer.at("output").get<std::vector<float>>();
        double worst = served.size() == run_test.size() ? 0.0 : 1e30;
        for (size_t i = 0; i < served.size() && i < run_test.size(); ++i)
            worst = (std::max)(worst, std::abs(static_cast<double>(served[i]) - run_test[i]));
        std::cout << "served text CNN vs Run Test on padded rows: worst " << worst << " (the padding moves them by "
                  << padding_effect << ")\n";
        Check(worst <= 1e-6, "the served text CNN scores the padded rows as Run Test does: worst " +
                                 std::to_string(worst));
        httplib::Client client("127.0.0.1", server.GetPort());
        const auto info = client.Get("/v1/model");
        Check(info && info->status == 200, "the model info answers");
        const json model_info = json::parse(info->body);
        Check(model_info.dump().find("\"reads_token_lengths\":true") != std::string::npos,
              "the model info says the model reads each row's length");
        server.Stop();
    }

    // A package without the contract (every package saved before the
    // exporter wrote it): it loads and is served without lengths.
    {
        const auto older = SaveTokenPackage(root, "text_cnn_older", cnn_model, cnn, cyxwiz::ExportOptions{});
        cyxwiz::LocalInferenceServer server;
        Check(server.LoadModel(older.string()), "a package without the contract loads: " + server.GetLastError());
        Check(server.Start(0), "the server starts: " + server.GetLastError());
        const auto served = Post(server.GetPort(), json{{"input", rows}}).at("output").get<std::vector<float>>();
        double worst = served.size() == unmasked.size() ? 0.0 : 1e30;
        for (size_t i = 0; i < served.size() && i < unmasked.size(); ++i)
            worst = (std::max)(worst, std::abs(static_cast<double>(served[i]) - unmasked[i]));
        Check(worst <= 1e-6, "a package without the contract is served without lengths, as before: worst " +
                                 std::to_string(worst));
        server.Stop();
    }

    // Contracts of another Engine that built this graph with fewer or more
    // layers taking lengths than today's two: refused with the counts, and a
    // server that held a model keeps it.
    for (const auto& earlier : std::vector<std::vector<bool>>{{true}, {true, true, true}}) {
        cyxwiz::ExportOptions written;
        written.token_pad_id = 0;
        written.sequence_length_readers = earlier;
        const auto path = SaveTokenPackage(root, "text_cnn_" + std::to_string(earlier.size()) + "_readers", cnn_model,
                                           cnn, written);
        cyxwiz::LocalInferenceServer server;
        Check(server.LoadModel(saved.string()), "a current package loads first");
        Check(!server.LoadModel(path.string()), "a contract written for the graph built otherwise is refused");
        const std::string error = server.GetLastError();
        Check(error.find("names " + std::to_string(earlier.size()) + " layer(s)") != std::string::npos &&
                  error.find("builds 2") != std::string::npos &&
                  error.find("Save the model again from its project") != std::string::npos,
              "the refusal names both counts and what to do: " + error);
        Check(server.HasModel() && server.GetModelPath() == saved.string(),
              "the refused package leaves the server with the model it held");
    }

    std::error_code ignored;
    std::filesystem::remove_all(root, ignored);
}

void TestServingModel(const std::filesystem::path& model) {
    using namespace std::chrono_literals;
    using namespace cyxwiz;
    NeuralDeviceTarget expected;
    std::string error;
    Check(QueryArrayFireNeuralTarget(expected, error), "read test device");
    const auto owner = std::this_thread::get_id();
    std::atomic<int> forwards{0};
    std::promise<void> entered, release;
    auto first = entered.get_future();
    auto ready = release.get_future();
    LocalInferenceServer server;
    Check(server.LoadModel(model.string()), "load worker device fixture");
    LocalInferenceServerTestAccess::Observe(server, [&](size_t layer, const Module&, const Tensor&) {
        if (layer != 0) return;
        NeuralDeviceTarget bound, actual;
        std::string reason;
        const auto* context = CurrentExecutionDeviceContext();
        if (std::this_thread::get_id() == owner || !context || !context->valid ||
            !SameNeuralDeviceTarget(NeuralTargetOfExecutionContext(*context), expected) ||
            !BoundNeuralRunTarget(bound) || !SameNeuralDeviceTarget(bound, expected) ||
            !QueryArrayFireNeuralTarget(actual, reason) || !SameNeuralDeviceTarget(actual, expected)) {
            throw std::runtime_error("HTTP worker did not run on the model device: " + reason);
        }
        if (++forwards == 1) {
            entered.set_value();
            if (ready.wait_for(5s) != std::future_status::ready)
                throw std::runtime_error("owner did not release the inference fixture");
        }
    });
    Check(server.Start(0) && HasActiveExecutionDeviceContext(), "serving holds the device guard");
    const auto predict = [port = server.GetPort()] {
        httplib::Client client("127.0.0.1", port);
        client.set_connection_timeout(2);
        client.set_read_timeout(20);
        return client.Post("/v1/predict", R"({"input":[[2,3]]})", "application/json");
    };
    auto a = std::async(std::launch::async, predict);
    Check(first.wait_for(20s) == std::future_status::ready, "first request reached forward");
    auto b = std::async(std::launch::async, predict);
    const bool reloaded = server.LoadModel(model.string());
    server.UnloadModel();
    release.set_value();
    Check(!reloaded && !server.GetLastError().empty() && server.HasModel() &&
          server.GetModelPath() == model.string(), "refuse model changes during a request");
    for (auto* request : {&a, &b}) {
        const auto result = request->get();
        Check(result && result->status == 200, "prediction completes on the original model");
        const auto body = json::parse(result->body);
        Check(body.at("shape") == json::array({1, 2}) && body.at("output") == json::array({5, 5}),
              "both requests use the fixture weights");
    }
    Check(forwards == 2 && server.GetRequestCount() == 2, "two verified worker forwards");
    server.Stop();
    Check(!HasActiveExecutionDeviceContext(), "listener releases the device guard");

    LocalInferenceServerTestAccess::MakeDeviceUnavailable(server);
    Check(server.Start(0), "start with a simulated unavailable model device");
    httplib::Client client("127.0.0.1", server.GetPort());
    client.set_connection_timeout(2);
    client.set_read_timeout(5);
    for (const auto* path : {"/v1/predict", "/v1/embeddings", "/v1/pair-score", "/v1/generate"}) {
        const auto response = client.Post(path, "{}", "application/json");
        Check(response && response->status == 503 &&
              json::parse(response->body).at("error").at("code") == "model_device_unavailable",
              std::string(path) + " refuses unavailable device before parsing tensor inputs");
    }
    Check(forwards == 2 && server.GetRequestCount() == 2, "failed activation skips model work");
    server.Stop();
    server.UnloadModel();
    Check(!server.HasModel() && server.GetModelPath().empty(), "unload after stop");
    Check(server.LoadModel(model.string()) && server.GetLastError().empty(), "reload after stop");
}
}  // namespace

// A language model can write a byte token that is only part of a character
// (0xA2, the end of a cent sign). JSON text cannot hold it: the reply has
// U+FFFD in its place and the token IDs as generated. Before, the request
// failed with a 500 and the whole answer was lost.
static void TestGeneratedPartOfACharacter() {
    const auto root = std::filesystem::temp_directory_path() /
        ("cyxwiz-serving-bytes-" + cyxwiz::Utilities::GenerateUUIDs(1).front());
    std::filesystem::create_directory(root);
    cyxwiz::Tokenizer tokenizer(cyxwiz::TokenizerType::ByteBPE);
    tokenizer.SetBPEFitPiecePolicy(cyxwiz::ByteBPEPiecePolicy::LeadingSpaceV2);
    tokenizer.SetLowercase(false);
    tokenizer.SetPadding(false);
    tokenizer.Train({"In the beginning", "And God said"}, 1, 280);
    const size_t width = tokenizer.GetVocabulary().Size();
    const int64_t half = static_cast<int64_t>(tokenizer.Encode("\xC2\xA2").back());
    Check(cyxwiz::DecodeGeneratedTokenIds(tokenizer, {half}) == "\xA2", "the token is one byte of a character");

    const auto node = [](int id, gui::NodeType type, const json& parameters) {
        return json{{"id", id}, {"name", "Bytes " + std::to_string(id)},
                    {"type", static_cast<int>(type)}, {"parameters", parameters}};
    };
    const std::string words = std::to_string(width);
    const json nodes = json::array({
        node(1, gui::NodeType::DataInput, {{"shape", "[32]"}, {"dataset_name", "lifecycle_bytes"},
                                           {"create_causal_lm_targets", "true"}, {"max_sequence_length", "32"}}),
        node(2, gui::NodeType::Embedding, {{"num_embeddings", words}, {"embedding_dim", "4"}, {"padding_idx", "0"}}),
        node(3, gui::NodeType::TransformerDecoder, {{"d_model", "4"}, {"num_heads", "2"}, {"dim_feedforward", "8"},
                                                    {"dropout", "0"}, {"norm_first", "false"}}),
        node(4, gui::NodeType::TimeDistributed, {{"units", words}}),
        node(5, gui::NodeType::Output, {{"num_classes", words}}),
        node(6, gui::NodeType::CrossEntropyLoss, json::object()),
        node(7, gui::NodeType::Adam, {{"learning_rate", "0.001"}})});
    const std::vector<std::pair<int, int>> edges = {{1, 2}, {2, 3}, {3, 4}, {4, 5}, {4, 6}, {1, 6}, {7, 6}};
    json links = json::array();
    for (size_t i = 0; i < edges.size(); ++i)
        links.push_back(json{{"id", static_cast<int>(i + 1)}, {"from_node", edges[i].first}, {"to_node", edges[i].second}});

    // Whatever it reads, this model writes that one byte
    cyxwiz::SequentialModel model;
    model.Add<cyxwiz::EmbeddingModule>(width, 4, 0);
    model.Add<cyxwiz::TransformerDecoderModule>(4, 2, 8, 0.0f, false);
    model.Add<cyxwiz::TimeDistributedDenseModule>(4, width, true);
    auto head = model.GetModule(2)->GetParameters();
    for (auto& [name, parameter] : head) {
        float* values = parameter.MutableData<float>();
        std::fill_n(values, parameter.NumElements(), 0.0f);
        if (parameter.NumElements() == width) values[half] = 1.0f;
    }
    model.GetModule(2)->SetParameters(head);
    model.SetTraining(false);

    std::ostringstream vocabulary;
    Check(tokenizer.GetVocabulary().SaveToStream(vocabulary), "the vocabulary is written");
    cyxwiz::TrainingConfiguration config;
    config.batch_size = 1;
    config.input_shape = {32};
    config.output_size = width;
    config.sequence_batch.enabled = true;
    config.sequence_batch.create_causal_lm_targets = true;
    config.sequence_batch.max_sequence_length = 32;
    config.sequence_batch.tokenizer_config_json =
        R"({"effective":{"tokenizer_type":"3","lowercase":"false","max_length":32}})";
    config.sequence_batch.tokenizer_vocabulary_artifact = vocabulary.str();
    const auto saved = SaveTokenPackage(root, "bytes", model, json{{"nodes", nodes}, {"links", links}},
                                        cyxwiz::TrainingExportMetadata(config));
    {
        cyxwiz::LocalInferenceServer server;
        Check(server.LoadModel(saved.string()), "the byte model loads: " + server.GetLastError());
        Check(server.Start(0), "the server starts: " + server.GetLastError());
        httplib::Client client("127.0.0.1", server.GetPort());
        client.set_read_timeout(30);
        const json request = {{"input", "In the"}, {"max_new_tokens", 2}, {"eos_token_id", -1}};
        const auto response = client.Post("/v1/generate", request.dump(), "application/json");
        Check(response && response->status == 200,
              "a generated part of a character is answered: " + (response ? response->body : "no response"));
        const json answer = json::parse(response->body);
        Check(answer.at("new_token_ids") == json::array({half, half}), "the token IDs are the generated ones");
        Check(answer.at("new_text") == "\xEF\xBF\xBD\xEF\xBF\xBD", "each lone byte reads as U+FFFD");
        server.Stop();
    }
    std::error_code ignored;
    std::filesystem::remove_all(root, ignored);
}

static void TestServingSelection(const std::filesystem::path& root) {
    namespace fs = std::filesystem;
    using namespace std::chrono_literals;
    const auto a = root / "first" / "exports";
    const auto b = root / "second" / "exports";
    fs::create_directories(a);
    fs::create_directories(b);
    const auto first = a / "a.cyxmodel";
    const auto second = b / cyxwiz::PathFromText("b-\xe2\x9c\x93.cyxmodel");
    std::ofstream(first) << "1";
    std::ofstream(second) << "22";
    cyxwiz::ServingModelSelection selection;
    const auto now = std::chrono::steady_clock::now();
    selection.Suggest(cyxwiz::PathText(a.parent_path()), true);
    Check(selection.path == cyxwiz::PathText(first) && selection.Inspect(now).bytes == 1,
          "the first project suggests its own package");
    selection.Suggest(cyxwiz::PathText(b.parent_path()));
    Check(selection.path == cyxwiz::PathText(second) && selection.Inspect(now).bytes == 2,
          "a project switch refreshes the suggested package and its size immediately");
    const auto newest = b / "new.cyxmodel";
    std::ofstream(newest) << "333";
    fs::last_write_time(second, fs::last_write_time(newest) - 1h);
    selection.Suggest(cyxwiz::PathText(b.parent_path()), true);
    Check(selection.path == cyxwiz::PathText(newest), "reopening finds the newest export");
    selection.Suggest("");
    Check(selection.path.empty() && !selection.Inspect(now).valid, "closing the project clears a suggestion");
    selection.Select(cyxwiz::PathText(a));
    selection.Suggest(cyxwiz::PathText(b.parent_path()), true);
    Check(selection.path == cyxwiz::PathText(a) && selection.Inspect(now).folder && selection.Inspect(now).files == 1,
          "an explicit folder selection is retained");
    std::ofstream(a / "added") << "4";
    Check(selection.Inspect(now + 100ms).files == 1 && selection.Inspect(now + 2s).files == 2,
          "a folder is counted at most once per second");
    selection.path = cyxwiz::PathText(first);
    selection.Edited();
    Check(selection.Inspect(now + 2s).bytes == 1, "editing invalidates the cached folder details immediately");
    selection.Select(std::string(600, 'a'));
    Check(selection.path.size() == 600, "explicit paths are not silently truncated");
}

int main() {
    try {
        if (!cyxwiz::test::BeginOracleTest("test_inference_server_lifecycle")) return 1;
        OccupiedPort occupied;
        TestLegacy(occupied.port);
        ModelFixture model;
        TestServingSelection(model.root);
        TestLocal(occupied.port, model.path);
        TestServingModel(model.path);
        TestLengthsContract();
        TestGeneratedPartOfACharacter();
        TestServingAssetsSnapshot();
        TestSequenceRequests(true);
        TestSequenceRequests(false);
        std::cout << "Inference server lifecycle: " << checks << " checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
