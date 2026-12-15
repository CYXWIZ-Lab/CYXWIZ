#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#endif

#include "core/graph_model.h"
#include "core/model_exporter.h"
#include "inference/local_inference_server.h"
#include "serving/inference_server.h"
#include "oracle/oracle_test.h"
#include "core/execution_device_context.h"

#include <cyxwiz/sequential.h>
#include <cyxwiz/utilities.h>
#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <future>
#include <iostream>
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
    ModelFixture() {
        root = std::filesystem::temp_directory_path() /
            ("cyxwiz-serving-lifecycle-" + cyxwiz::Utilities::GenerateUUIDs(1).front());
        std::filesystem::create_directory(root);
        path = root / "model.cyxmodel";
        using json = nlohmann::json;
        const auto node = [](int id, gui::NodeType type, const json& parameters) {
            return json{{"id", id}, {"name", "Fixture " + std::to_string(id)},
                        {"type", static_cast<int>(type)}, {"parameters", parameters}};
        };
        const json graph = {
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
        model.Add<cyxwiz::LinearModule>(2, 2, true);
        auto parameters = model.GetModule(0)->GetParameters();
        for (auto& [name, parameter] : parameters) {
            std::fill_n(parameter.MutableData<float>(), parameter.NumElements(),
                        name == "weight" ? 1.0f : 0.0f);
        }
        model.GetModule(0)->SetParameters(parameters);
        cyxwiz::ExportOptions options;
        options.format = cyxwiz::ModelFormat::CyxModel;
        options.include_graph = true;
        options.include_training_history = false;
        options.include_optimizer_state = false;
        cyxwiz::ModelExporter exporter;
        const auto exported = exporter.ExportCyxModel(
            model, nullptr, nullptr, graph.dump(), path.string(), options);
        Check(exported.success, "export lifecycle fixture: " + exported.error_message);
    }
    ~ModelFixture() {
        std::error_code error;
        std::filesystem::remove(path, error);
        std::filesystem::remove(root, error);
    }
};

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

void TestServingModel(const std::filesystem::path& model) {
    using namespace std::chrono_literals;
    using namespace cyxwiz;
    using json = nlohmann::json;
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

int main() {
    try {
        if (!cyxwiz::test::BeginOracleTest("test_inference_server_lifecycle")) return 1;
        OccupiedPort occupied;
        TestLegacy(occupied.port);
        ModelFixture model;
        TestLocal(occupied.port, model.path);
        TestServingModel(model.path);
        std::cout << "Inference server lifecycle: " << checks << " checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
