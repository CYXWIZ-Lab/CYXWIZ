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
#include "core/path_text.h"
#include "core/sequence_length_readers.h"
#include "core/training_export_metadata.h"
#include "core/training_pass.h"
#include "inference/local_http.h"
#include "inference/local_inference_server.h"
#include "inference/text_inference_input.h"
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

// Another program that already listens on a port.
class OccupiedPort {
public:
    explicit OccupiedPort(const char* address = "127.0.0.1") {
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
        port = server_.bind_to_any_port(address);
        Check(port > 0, std::string("reserve a fixture port on ") + address);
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

void CheckHealth(int port, const char* address = "127.0.0.1") {
    httplib::Client client(address, port);
    client.set_connection_timeout(2);
    client.set_read_timeout(2);
    const auto response = client.Get("/health");
    Check(response && response->status == 200, "Start returns only after health endpoint is ready");
}

struct ModelFixture {
    std::filesystem::path root;
    std::filesystem::path path;
    explicit ModelFixture(bool tagger = false, bool batch_first = true, bool classifier = false) {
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
            if (classifier) graph["nodes"][3] = node(4, gui::NodeType::CrossEntropyLoss, json::object());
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
                std::fill_n(values, parameter.NumElements(), name == "weight" && !classifier ? 1.0f : 0.0f);
                if (classifier && name == "bias") {
                    values[0] = 0.2f;
                    values[1] = 0.8f;
                }
            }
        }
        model.GetModule(0)->SetParameters(parameters);
        cyxwiz::ExportOptions options;
        options.format = cyxwiz::ModelFormat::CyxModel;
        options.include_graph = true;
        options.include_training_history = false;
        options.include_optimizer_state = false;
        if (classifier) {
            cyxwiz::TrainingConfiguration trained;
            trained.loss_type = gui::NodeType::CrossEntropyLoss;
            trained.layers.emplace_back().type = gui::NodeType::Dense;
            trained.decision.has_threshold = true;
            trained.decision.threshold = 0.7;
            options.custom_metadata = cyxwiz::TrainingExportMetadata(trained).custom_metadata;
        }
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

void TestSavedScoreForm() {
    ModelFixture classifier(false, true, true);
    cyxwiz::LocalInferenceServer server;
    Check(server.LoadModel(classifier.path.string()), "load classifier with threshold");
    Check(server.Start(0), "start classifier");
    httplib::Client client("127.0.0.1", server.GetPort());
    client.set_read_timeout(30);
    const auto response = client.Post("/v1/predict", R"({"input":[[1,2],[3,4]]})", "application/json");
    Check(response && response->status == 200, "serve saved logits");
    const auto result = nlohmann::json::parse(response->body);
    Check(result.at("predicted") == nlohmann::json::array({0, 0}), "threshold applies to normalized logits");
    for (const auto& row : result.at("probabilities"))
        Check(std::abs(row.at(1).get<double>() - 0.6456563) < 1e-6, "served probability matches PyTorch");
    server.Stop();
}

void TestSequenceRequests(bool batch_first) {
    using json = nlohmann::json;
    ModelFixture tagger(true, batch_first);
    cyxwiz::LocalInferenceServer server;
    const bool loaded = server.LoadModel(tagger.path.string());
    Check(loaded, "load exported tagger: " + server.GetLastError());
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

    const auto invalid = [&](const char* field, const json& value) {
        input = {{"word_ids", words}};
        input[field] = value;
        const auto rejected = predict();
        Check(rejected && rejected->status == 400,
              std::string("expected HTTP 400 for ") + field + ", got " +
                  (rejected ? std::to_string(rejected->status) + " " + rejected->body : "no response"));
        const auto error = json::parse(rejected->body).at("error");
        Check(error.at("code") == "invalid_input" &&
                  error.at("message").get<std::string>().find(field) != std::string::npos,
              std::string("invalid sequence response identifies ") + field);
    };
    invalid("word_ids", {1, 6});  // first ID outside the six-row table
    invalid("word_ids", {-1, 2});
    invalid("word_ids", {1, 2.5});
    invalid("word_ids", {"1x", 2});
    invalid("word_ids", json::array({json::array(), json{1, 2}}));
    invalid("pos_ids", json::array({json::array(), words[1]}));
    invalid("attention_mask", {{1, 1, 0, 0, 0}, {1, 1, 2, 1, 1}});
    invalid("sequence_lengths", {-1, 5});
    invalid("sequence_lengths", {2, 6});
    input = {{"word_ids", {{1, 2, 3, 4, 99}, {5, 4, 3, 2, 1}}},
             {"attention_mask", {{1, 1, 1, 1, 0}, {1, 1, 1, 1, 1}}}};
    const auto masked = predict();
    Check(masked && masked->status == 200, "padding replaces a masked ID outside the vocabulary");
    input = {{"word_ids", words}, {"sequence_lengths", {2, 5}}};
    const auto retry = predict();
    Check(retry && retry->status == 200 && json::parse(retry->body).at("sequence") == decoded,
          "a rejected sequence does not change the next valid prediction");
    server.Stop();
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

// "localhost" is two addresses, and a program may hold a port on every network
void TestPortOfAnotherProgram(const std::filesystem::path& model) {
    std::vector<const char*> addresses;
    if (cyxwiz::local_http::HasIPv6()) addresses.push_back("::1");
#ifndef __APPLE__  // macOS lets a program listen on one address of a port that another holds on all
    addresses.push_back("0.0.0.0");
#endif
    for (const auto* address : addresses) {
        cyxwiz::LocalInferenceServer server;
        Check(server.LoadModel(model.string()), "load the fixture of a taken port");
        int port = 0;
        {
            OccupiedPort other(address);
            port = other.port;
            Check(!server.Start(port), std::string("a port that is taken on ") + address + " is refused");
            Check(!server.IsRunning() && server.GetEndpointUrl().empty(), "and nothing is left listening");
            Check(server.GetLastError().find(std::to_string(port)) != std::string::npos, "the reason names the port");
        }
        Check(server.Start(port), std::string("the port is free again on ") + address + ": " + server.GetLastError());
        CheckHealth(port);
    }
}

// This computer's own address in its network, empty without one. Nothing is sent.
std::string NetworkAddress() {
    const socket_t probe = ::socket(AF_INET, SOCK_DGRAM, 0);
    if (probe == INVALID_SOCKET) return {};
    sockaddr_in far_away{};
    far_away.sin_family = AF_INET;
    far_away.sin_port = htons(9);
    ::inet_pton(AF_INET, "192.0.2.1", &far_away.sin_addr);
    sockaddr_in own{};
    socklen_t size = sizeof(own);
    char text[INET_ADDRSTRLEN] = {};
    if (::connect(probe, reinterpret_cast<const sockaddr*>(&far_away), sizeof(far_away)) == 0 &&
        ::getsockname(probe, reinterpret_cast<sockaddr*>(&own), &size) == 0) {
        ::inet_ntop(AF_INET, &own.sin_addr, text, sizeof(text));
    }
    httplib::detail::close_socket(probe);
    return text;
}

void TestOnlyThisComputer(const std::filesystem::path& model) {
    cyxwiz::LocalInferenceServer server;
    Check(server.LoadModel(model.string()) && server.Start(0), "serve on this computer");
    const int port = server.GetPort();
    CheckHealth(port, "127.0.0.1");
    CheckHealth(port, "localhost");
    if (cyxwiz::local_http::HasIPv6()) CheckHealth(port, "::1");

    const auto network = NetworkAddress();
    if (network.empty()) {
        std::cout << "No network here: whether another computer can ask is not tested\n";
    } else {
        httplib::Client other(network, port);
        other.set_connection_timeout(3);
        Check(!other.Get("/health"), "the server is not reachable from the network");
    }

    // Websites in this computer's browser are not its user's programs
    httplib::Client client("127.0.0.1", port);
    client.set_connection_timeout(2);
    client.set_read_timeout(20);
    const auto here = "127.0.0.1:" + std::to_string(port);
    const auto ask = [&](const httplib::Headers& headers) {
        const auto answer = client.Post("/v1/predict", headers, R"({"input":[[2,3]]})", "application/json");
        Check(answer != nullptr, "each request gets an answer");
        for (const auto& [name, value] : answer->headers)
            Check(name.find("Access-Control") == std::string::npos, "no page is allowed to read an answer");
        if (answer->status == 403)
            Check(nlohmann::json::parse(answer->body).at("error").at("code") == "not_a_program", "a refusal says why");
        return answer->status;
    };
    for (const auto& host : {std::string("localhost:") + std::to_string(port), "[::1]:" + std::to_string(port), here})
        Check(ask({{"Host", host}}) == 200, "a program reaches the model as " + host);
    Check(server.GetRequestCount() == 3, "three programs asked the model");
    for (const auto& headers : std::vector<httplib::Headers>{{{"Origin", "https://example.com"}},
                                                             {{"Origin", "null"}},
                                                             {{"Host", here}, {"Origin", "http://" + here}},
                                                             {{"Host", "example.com:" + std::to_string(port)}},
                                                             {{"Host", "localhost.example.com"}}})
        Check(ask(headers) == 403, "a website is refused");
    Check(client.Get("/health", {{"Origin", "https://example.com"}})->status == 403, "also what is no model question");
    const auto options = client.Options("/v1/predict", {{"Origin", "https://example.com"}});
    Check(options && options->status != 204 && !options->has_header("Access-Control-Allow-Origin"),
          "no page is told that it may ask");
    Check(server.GetRequestCount() == 3, "no website reached the model");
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

cyxwiz::TrainingConfiguration Compiled(const json& graph) {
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
    Check(config.is_valid, "the graph compiles: " + config.error_message);
    return config;
}

// The graph as the importer compiles it, for a run on padded token rows
// (pad id 0, as a Text Tokenizer's table gives them).
cyxwiz::TrainingConfiguration CompiledTokenRun(const json& graph) {
    auto config = Compiled(graph);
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

json Post(int port, const json& body, const char* route = "/v1/predict", int status = 200) {
    httplib::Client client("127.0.0.1", port);
    client.set_connection_timeout(5);
    client.set_read_timeout(30);
    const auto response = client.Post(route, body.dump(), "application/json");
    Check(response != nullptr, std::string("a request reaches ") + route);
    Check(response->status == status, std::string(route) + " answers " + std::to_string(status) + ": " + response->body);
    return json::parse(response->body);
}

struct TempFolder {
    std::filesystem::path path = std::filesystem::temp_directory_path() /
        ("cyxwiz-serving-" + cyxwiz::Utilities::GenerateUUIDs(1).front());
    TempFolder() { std::filesystem::create_directory(path); }
    ~TempFolder() {
        std::error_code ignored;
        std::filesystem::remove_all(path, ignored);
    }
};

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

// Graphs in the importer's saved form, from their layers in order; a loss of the
// last layer and an optimizer close them.
json ChainGraph(const std::vector<std::pair<gui::NodeType, json>>& layers) {
    json nodes = json::array(), links = json::array();
    const auto node = [&](gui::NodeType type, const json& parameters) {
        nodes.push_back({{"id", static_cast<int>(nodes.size() + 1)}, {"name", "Layer " + std::to_string(nodes.size() + 1)},
                         {"type", static_cast<int>(type)}, {"parameters", parameters}});
        return static_cast<int>(nodes.size());
    };
    const auto link = [&](int from, int to) {
        links.push_back({{"id", static_cast<int>(links.size() + 1)}, {"from_node", from}, {"to_node", to}});
    };
    for (const auto& [type, parameters] : layers) {
        const int id = node(type, parameters);
        if (id > 1) link(id - 1, id);
    }
    const int last = static_cast<int>(nodes.size());
    const int loss = node(gui::NodeType::CrossEntropyLoss, json::object());
    link(last - 1, loss);  // the last is the Output node
    link(node(gui::NodeType::Adam, {{"learning_rate", "0.001"}}), loss);
    return {{"nodes", nodes}, {"links", links}};
}

// X and Z have different scales. Swapping them or normalizing twice changes the answer.
void TestTableInputs() {
    TempFolder folder;
    const json graph = ChainGraph({{gui::NodeType::DataInput, {{"shape", "[2]"}, {"dataset_name", "table_inputs"}}},
                                   {gui::NodeType::Dense, {{"units", "2"}}},
                                   {gui::NodeType::Output, {{"num_classes", "2"}}}});
    cyxwiz::SequentialModel model;
    model.Add<cyxwiz::LinearModule>(2, 2, true);
    auto parameters = model.GetModule(0)->GetParameters();
    const float weights[] = {2, 1, 1, -1};
    std::copy_n(weights, 4, parameters.at("weight").MutableData<float>());
    std::fill_n(parameters.at("bias").MutableData<float>(), 2, 0.0f);
    model.GetModule(0)->SetParameters(parameters);

    auto run = Compiled(graph);
    auto& pre = run.preprocessing;
    pre.has_normalization = pre.norm_measured = pre.norm_per_column = true;
    pre.norm_statistics = "training";
    pre.norm_channel_names = {"x", "z"};
    pre.norm_channel_mean = {10, 100};
    pre.norm_channel_std = {2, 4};
    pre.norm_measured_samples = 2;
    pre.norm_measured_total = 5;
    pre.norm_measured_unit = "rows";
    auto options = cyxwiz::TrainingExportMetadata(run);
    cyxwiz::LocalInferenceServer server;
    const auto serve = [&](const char* name, const cyxwiz::ExportOptions& metadata) {
        server.Stop();
        const auto path = SaveTokenPackage(folder.path, name, model, graph, metadata);
        Check(server.LoadModel(path.string()), "load " + path.string() + ": " + server.GetLastError());
        Check(server.Start(0), "serve " + path.string() + ": " + server.GetLastError());
        return server.GetPort();
    };
    int port = serve("by_column", options);
    const json ready = {{"input", {{2, 3}, {-1, -1}, {0, 0}}}};
    const json raw = {{"input_mode", "raw"}, {"feature_names", {"z", "x"}},
                      {"input", {{112, 14}, {96, 8}, {100, 10}}}};
    const json expected = {7, -1, -3, 0, 0, 0};  // torch.nn.functional.linear on scaled rows
    Check(Post(port, ready).at("output") == expected, "existing model-ready clients use no scaling");
    const auto actual = Post(port, raw).at("output");
    Check(actual == expected, "raw table scores after alignment and scaling: " + actual.dump());
    const auto info = json::parse(httplib::Client("127.0.0.1", port).Get("/v1/model")->body);
    Check(info.at("table_input").at("feature_names") == json::array({"x", "z"}) &&
              info.at("table_input").at("width") == 2 && info.at("table_input").at("raw_supported") == true,
          "GET model publishes the trained order");
    auto explicit_ready = ready;
    explicit_ready["input_mode"] = "model_ready";
    Check(Post(port, explicit_ready).at("output") == expected, "explicit ready bypasses normalization");
    const json ordered = {{"input_mode", "raw"}, {"feature_names", {"x", "z"}}, {"input", {14, 112}}};
    Check(Post(port, ordered).at("output") == json::array({7, -1}), "ordered singleton input");
    const auto embed = Post(port, raw, "/v1/embeddings").at("records");
    Check(embed == Post(port, ready, "/v1/embeddings").at("records"), "embedding uses the saved scaling");
    auto pair = raw;
    pair["input_a"] = pair.at("input");
    pair.erase("input");
    pair["input_b"] = {{100, 10}, {100, 10}, {112, 14}};
    const json paired = {{"input_a", ready.at("input")}, {"input_b", {{0, 0}, {0, 0}, {2, 3}}}};
    Check(Post(port, pair, "/v1/pair-score").at("records") == Post(port, paired, "/v1/pair-score").at("records"),
          "both branches share the saved order and normalization");
    const auto reject = [&](const json& body, const char* route = "/v1/predict") {
        Check(Post(port, body, route, 400).at("error").at("code") == "invalid_input",
              "bad table request must give invalid_input");
    };
    for (const auto& change : {json{{"feature_names", {"x", "x"}}}, json{{"feature_names", {"x", "id"}}},
                               json{{"feature_names", {"x"}}}, json{{"feature_names", {"x", 3}}},
                               json{{"input", {1, 2, 3}}}, json{{"input", {{{1, 2}}}}}, json{{"shape", {3, 2}}},
                               json{{"input_mode", "unknown"}}, json{{"input_mode", false}},
                               json{{"input_mode", "model_ready"}}, json{{"input", "not a table"}}}) {
        auto invalid = raw;
        invalid.update(change);
        reject(invalid);
    }
    auto unnamed = raw;
    unnamed.erase("feature_names");
    reject(unnamed);
    reject(unnamed, "/v1/embeddings");
    pair["feature_names"] = {"x", "unknown"};
    reject(pair, "/v1/pair-score");
    Check(Post(port, raw).at("output") == expected, "a failed request does not affect the next prediction");

    auto legacy = options;
    legacy.custom_metadata.erase("table_input");
    port = serve("legacy_columns", legacy);
    Check(Post(port, raw).at("output") == expected, "legacy measured feature names are authoritative");
    options.custom_metadata["normalization"] = "bad metadata";
    port = serve("corrupt", options);
    reject(raw);
    Check(Post(port, ready).at("output") == expected, "invalid raw metadata cannot change the ready path");
    port = serve("older", {});
    reject(raw);
    Check(Post(port, ready).at("output") == expected, "replacement drops the old preprocessing");

    pre = {};
    pre.has_normalization = true;
    pre.norm_mean = 10;
    pre.norm_std = 2;
    port = serve("typed", cyxwiz::TrainingExportMetadata(run));
    Check(Post(port, {{"input_mode", "raw"}, {"input", {14, 16}}}).at("output") == json::array({7, -1}),
          "positional input applies the manual scale exactly once");
    reject(ordered);  // No saved column names to align against.
    server.Stop();
}

// Pictures go to the model as its training gave them, whatever way the request holds them.
void TestPictures() {
    TempFolder folder;
    const json graph = ChainGraph({{gui::NodeType::DataInput, {{"shape", "[6,5,2]"}, {"dataset_name", "lifecycle_pictures"}}},
                                   {gui::NodeType::Conv2D, {{"filters", "4"}, {"kernel_size", "3"}, {"padding", "valid"}}},
                                   {gui::NodeType::ReLU, json::object()},
                                   {gui::NodeType::Flatten, json::object()},
                                   {gui::NodeType::Dense, {{"units", "3"}}},
                                   {gui::NodeType::Output, {{"num_classes", "3"}}}});
    const auto run = Compiled(graph);
    auto built = cyxwiz::BuildExecutableFromConfig(run);
    Check(built.ok(), "the picture model builds: " + built.error_message);
    built.model->SetTraining(false);
    constexpr size_t kPixels = 6 * 5 * 2;
    std::vector<float> pixels(2 * kPixels);
    for (size_t i = 0; i < pixels.size(); ++i) pixels[i] = std::sin(0.7f * static_cast<float>(i));
    cyxwiz::Batch batch;
    batch.data = cyxwiz::Tensor({2, kPixels}, pixels.data());
    batch.size = 2;
    const auto expected = HostValues(cyxwiz::ForwardRows(*built.model, run, batch));
    const auto package = SaveTokenPackage(folder.path, "pictures", *built.model->AsSequentialModel(), graph,
                                          cyxwiz::TrainingExportMetadata(run));

    cyxwiz::LocalInferenceServer server;
    Check(server.LoadModel(package.string()), "the picture package loads: " + server.GetLastError());
    Check(server.Start(0), "the server starts: " + server.GetLastError());
    const auto same = [&](const json& answer, size_t rows, const std::string& what) {
        Check(answer.at("shape") == json::array({rows, 3}), what + ": a row of scores for each picture");
        const auto scores = answer.at("output").get<std::vector<float>>();
        for (size_t i = 0; i < rows * 3; ++i)
            Check(std::abs(scores[i] - expected[i]) <= 1e-5f, what + ": the scores of Run Test");
    };
    json nested = json::array();
    for (size_t picture = 0, at = 0; picture < 2; ++picture) {
        json lines = json::array();
        for (int y = 0; y < 6; ++y) {
            json line = json::array();
            for (int x = 0; x < 5; ++x, at += 2) line.push_back({pixels[at], pixels[at + 1]});
            lines.push_back(line);
        }
        nested.push_back(lines);
    }
    const std::vector<float> first(pixels.begin(), pixels.begin() + kPixels), second(pixels.begin() + kPixels, pixels.end());
    const int port = server.GetPort();
    same(Post(port, {{"input", nested}}), 2, "nested as height, width and channels");
    same(Post(port, {{"input", pixels}, {"shape", {2, 6, 5, 2}}}), 2, "flat with the shape beside it");
    same(Post(port, {{"input", nested}, {"shape", {2, kPixels}}}), 2, "nested with another shape");
    same(Post(port, {{"input", {first, second}}}), 2, "a row for each picture");
    same(Post(port, {{"input", first}}), 1, "one picture as one row");
    for (const json& wrong : {json{{"input", first}, {"shape", {1, 5, 6, 3}}}, json{{"input", first}, {"shape", "[1,6,5,2]"}},
                              json{{"input", first}, {"shape", {1, 2, 5, 6}}}, json{{"input", std::vector<float>(7, 1.0f)}},
                              json{{"input", {{1, 2}, {3}}}}}) {
        Check(Post(port, wrong, "/v1/predict", 400).at("error").at("code") == "invalid_input",
              "numbers that are no picture of the model: " + wrong.dump());
    }

    // The routes for embeddings take pictures as well
    const auto embeddings = Post(port, {{"input", {first, second}}}, "/v1/embeddings").at("records");
    Check(embeddings.size() == 2 && embeddings[1].at("embedding").size() == 3, "an embedding for each picture");
    const auto pair = Post(port, {{"input_a", first}, {"input_b", second}}, "/v1/pair-score").at("records");
    Check(pair.size() == 1, "a score for the pair of pictures");
    Check(Post(port, {{"input", {{1, 2, 3}}}}, "/v1/embeddings", 400).at("error").at("code") == "invalid_input",
          "numbers that are no picture get no embedding");
    server.Stop();
}

// A small language model over a vocabulary of words w0, w1...; its tokenizer holds `context` tokens.
struct LanguageModelPackage {
    TempFolder folder;
    std::filesystem::path path;
    static constexpr int kWords = 40;

    // `scores`: how many the model gives for each token; the vocabulary has kWords + 4
    explicit LanguageModelPackage(int context, int scores = kWords + 4) {
        const auto text = [](int number) { return std::to_string(number); };
        json graph = ChainGraph({{gui::NodeType::DataInput, {{"shape", "[4]"}, {"dataset_name", "lifecycle_language_model"},
                                                             {"create_causal_lm_targets", "true"}, {"max_sequence_length", "4"}}},
                                 {gui::NodeType::Embedding, {{"num_embeddings", text(kWords + 4)}, {"embedding_dim", "16"},
                                                             {"padding_idx", "0"}}},
                                 {gui::NodeType::TransformerDecoder, {{"d_model", "16"}, {"num_heads", "2"}, {"dim_feedforward", "32"},
                                                                      {"dropout", "0"}, {"norm_first", "false"}}},
                                 {gui::NodeType::TimeDistributed, {{"units", text(scores)}}},
                                 {gui::NodeType::Output, {{"num_classes", text(scores)}}}});
        // The next tokens are what it learns from
        auto& links = graph["links"];
        links.push_back({{"id", static_cast<int>(links.size() + 1)}, {"from_node", 1}, {"to_node", 6}});
        cyxwiz::SequentialModel model;
        model.Add<cyxwiz::EmbeddingModule>(kWords + 4, 16, 0);
        model.Add<cyxwiz::TransformerDecoderModule>(16, 2, 32, 0.0f, false);
        model.Add<cyxwiz::TimeDistributedDenseModule>(16, scores, true);

        const auto words = folder.path / "words.txt";
        {
            std::ofstream file(words, std::ios::binary);
            file << "[PAD]\n[UNK]\n";
            for (int word = 0; word < kWords; ++word) file << 'w' << word << '\n';
        }
        cyxwiz::ExportOptions options;
        options.include_tokenizer_assets = true;
        options.text_tokenizer_config_json =
            json{{"method", "word"}, {"lowercase", true}, {"max_length", context}}.dump();
        options.text_tokenizer_vocab_path = words.string();
        options.include_sequence_assets = true;
        options.sequence_create_causal_lm_targets = true;
        options.sequence_max_sequence_length = 4;
        path = SaveTokenPackage(folder.path, "language_model", model, graph, options);
    }

    static std::string Words(int count, int first = 0) {
        std::string text;
        for (int word = 0; word < count; ++word) text += (word ? " w" : "w") + std::to_string((first + 7 * word) % kWords);
        return text;
    }
};

json Generate(int port, const std::string& input, int most, int status = 200) {
    return Post(port, {{"input", input}, {"max_new_tokens", most}, {"eos_token_id", -1}}, "/v1/generate", status);
}

// The model learned no longer texts than its context
void TestGenerationKeepsToTheContext() {
    LanguageModelPackage small(12);
    cyxwiz::LocalInferenceServer server;
    Check(server.LoadModel(small.path.string()) && server.Start(0), "serve a language model: " + server.GetLastError());
    const auto info = json::parse(httplib::Client("127.0.0.1", server.GetPort()).Get("/v1/model")->body);
    Check(info.at("language_model_contract").at("compatible") == true, "it can write: " + info.dump());
    const auto answer = Generate(server.GetPort(), LanguageModelPackage::Words(5), 50);
    Check(answer.at("prompt_token_ids").size() == 5 && answer.at("new_token_ids").size() == 7 &&
              answer.at("stop_reason") == "max_tokens",
          "the text ends where the context does: " + answer.dump());
    const auto refused = Generate(server.GetPort(), LanguageModelPackage::Words(12), 1, 400);
    Check(refused.at("error").at("code") == "invalid_prompt" &&
              refused.at("error").at("message").get<std::string>().find("room") != std::string::npos,
          "a prompt that fills the context is refused with what to do: " + refused.dump());
    Check(Generate(server.GetPort(), LanguageModelPackage::Words(11), 50).at("new_token_ids").size() == 1, "one token has room");
}

// A chat that goes on, another one, and a shorter beginning: each as from a server that never answered before
void TestGenerationForgetsNothingAndMixesNothing() {
    LanguageModelPackage package(400);
    cyxwiz::LocalInferenceServer kept;
    Check(kept.LoadModel(package.path.string()) && kept.Start(0), "serve a language model that remembers: " + kept.GetLastError());
    const auto same = [&](const std::string& input, int most) {
        cyxwiz::LocalInferenceServer anew;
        Check(anew.LoadModel(package.path.string()) && anew.Start(0), "serve the model anew: " + anew.GetLastError());
        const auto expected = Generate(anew.GetPort(), input, most);
        const auto answer = Generate(kept.GetPort(), input, most);
        Check(answer.at("new_token_ids") == expected.at("new_token_ids") && answer.at("stop_reason") == expected.at("stop_reason") &&
                  answer.at("text") == expected.at("text"),
              "the answer does not depend on earlier requests: " + answer.dump() + " and not " + expected.dump());
        return answer.at("text").get<std::string>();
    };
    std::string chat = LanguageModelPackage::Words(6);
    for (int turn = 1; turn < 4; ++turn) {
        chat = same(chat, 12) + " " + LanguageModelPackage::Words(4, turn);
        (void)Post(kept.GetPort(), {{"input", LanguageModelPackage::Words(5, 20)}});  // somebody else, between two messages
    }
    const auto last = same(chat, 12);
    same(chat, 12);                            // again
    same(LanguageModelPackage::Words(3), 12);  // shorter than what it read
    same("w39 " + last, 12);                   // another beginning
    same(LanguageModelPackage::Words(6, 3), 12);
    same(last, 12);
}

void TestCallerThatLeaves() {
    LanguageModelPackage package(400);
    cyxwiz::LocalInferenceServer server;
    Check(server.LoadModel(package.path.string()) && server.Start(0), "serve a language model: " + server.GetLastError());
    const int port = server.GetPort();
    httplib::Client impatient("127.0.0.1", port);
    impatient.set_read_timeout(0, 20000);
    const json body = {{"input", LanguageModelPackage::Words(8, 5)}, {"max_new_tokens", 256}, {"eos_token_id", -1}};
    Check(!impatient.Post("/v1/generate", body.dump(), "application/json"), "the caller does not wait for its text");
    impatient.stop();
    Check(Generate(port, LanguageModelPackage::Words(4), 2).at("new_token_ids").size() == 2, "the next one is answered");
    Check(server.GetRequestCount() == 1, "a text that nobody waits for is not written to its end");
}

// It gives scores for other tokens than its tokenizer has: found when it loads, and said at each request
void TestLanguageModelOfAnotherTokenizer() {
    LanguageModelPackage package(400, LanguageModelPackage::kWords);
    cyxwiz::LocalInferenceServer server;
    Check(server.LoadModel(package.path.string()) && server.Start(0), "the package itself loads: " + server.GetLastError());
    const auto info = json::parse(httplib::Client("127.0.0.1", server.GetPort()).Get("/v1/model")->body);
    Check(info.at("language_model_contract").at("compatible") == false, "it cannot write");
    const auto refused = Generate(server.GetPort(), "w1 w2", 3, 400);
    Check(refused.at("error").at("code") == "generation_contract_error", "and says why: " + refused.dump());
}

// The name of a file in any language
void TestFileNames(const std::filesystem::path& model) {
    TempFolder folder;
    const std::string name = "Bl\xC3\xBCten \xE2\x9C\x93.cyxmodel";
    const auto file = folder.path / cyxwiz::PathFromText(name);
    std::filesystem::copy_file(model, file);
    cyxwiz::LocalInferenceServer server;
    Check(server.LoadModel(cyxwiz::PathText(file)), "a file name of another language: " + server.GetLastError());
    Check(server.GetModelName() == name, "and its name: " + server.GetModelName());
    Check(server.Start(0), "serve it");
    Check(json::parse(httplib::Client("127.0.0.1", server.GetPort()).Get("/health")->body).at("model_name") == name,
          "the name in the answers");
}

// Each request of a program that keeps its connection is answered at once: an answer in two parts
// must not wait until the caller has confirmed the first.
void TestNoWaitForTheSecondPart(const std::filesystem::path& model) {
    cyxwiz::LocalInferenceServer server;
    Check(server.LoadModel(model.string()) && server.Start(0), "serve for a program that asks often");
    httplib::Client client("127.0.0.1", server.GetPort());
    client.set_keep_alive(true);
    std::vector<double> times;
    for (int request = 0; request < 21; ++request) {
        const auto start = std::chrono::steady_clock::now();
        Check(static_cast<bool>(client.Get("/health")), "the server answers");
        times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    }
    std::nth_element(times.begin(), times.begin() + 10, times.end());
    std::cout << "a request on a kept connection: " << times[10] << " ms\n";
    Check(times[10] < 20, "an answer does not wait for the network: " + std::to_string(times[10]) + " ms");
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
    // Whoever asks how the server is does not wait for the model
    for (const auto* path : {"/health", "/v1/model"}) {
        httplib::Client asks("127.0.0.1", server.GetPort());
        asks.set_read_timeout(2);
        const auto answer = asks.Get(path);
        Check(answer && answer->status == 200, std::string(path) + " answers while the model works");
    }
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
        ModelFixture model;
        TestServingSelection(model.root);
        TestLocal(occupied.port, model.path);
        TestPortOfAnotherProgram(model.path);
        TestOnlyThisComputer(model.path);
        TestFileNames(model.path);
        TestNoWaitForTheSecondPart(model.path);
        TestServingModel(model.path);
        TestPictures();
        TestGenerationKeepsToTheContext();
        TestGenerationForgetsNothingAndMixesNothing();
        TestCallerThatLeaves();
        TestLanguageModelOfAnotherTokenizer();
        TestLengthsContract();
        TestGeneratedPartOfACharacter();
        TestServingAssetsSnapshot();
        TestSavedScoreForm();
        TestTableInputs();
        TestSequenceRequests(true);
        TestSequenceRequests(false);
        std::cout << "Inference server lifecycle: " << checks << " checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
