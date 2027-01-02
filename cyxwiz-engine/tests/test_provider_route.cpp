// Provider routes under Strict and Compatibility (TOFIX232): the placement
// asks the bound device's providers with the layer's own requests, Strict
// accepts a provider on that device, the trace records every dispatch, and a
// provider failure stops a Strict run instead of changing its route.
//
// Stub providers serve the CPU platform (no real provider does), so the test
// runs on ArrayFire CPU and never meets a real provider.

#include "../../cyxwiz-backend/src/core/device_enumeration_count.h"
#include "../src/core/arrayfire_backend_discovery_isolation.h"
#include "../src/core/compute_path_evidence.h"
#include "../src/core/compute_path_record.h"
#include "../src/core/execution_device_preferences.h"
#include "../src/core/execution_placement_plan.h"
#include "../src/core/provider_placement.h"
#include "../src/core/route_recommendation.h"
#include "../src/gui/compute_device_inventory.h"
#include "../src/core/rl_graph_compile.h"
#include "../src/core/rl_placement_plan.h"
#include "../src/core/rl/learner_networks.h"
#include "../src/core/rl/rl_common.h"
#include "../src/core/training_trace_collector.h"
#include "../src/gui/loaders/data_loader.h"
#include "oracle/oracle_test.h"
#include "route_qualification_test_fixture.h"

#include <cyxwiz/layers/recurrent.h>
#include <cyxwiz/neural_provider.h>
#include <cyxwiz/neural_provider_dispatch.h>

#include <arrayfire.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace cyxwiz::loaders {
DataLoader* GetByCategory(FileCategory) { return nullptr; }
DataLoader* GetByRegisteredDataset(const std::string&) { return nullptr; }
FileCategory FileCategoryFromString(const std::string&) { return FileCategory::Tabular; }
}  // namespace cyxwiz::loaders

namespace {

int g_failures = 0;

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        ++g_failures;
    }
}

constexpr size_t kHidden = 5;
constexpr size_t kInput = 3;
constexpr size_t kSeq = 4;
constexpr size_t kBatch = 2;

enum class StubMode { Serve, DeclineBackward, Fail };

// Serves the CPU platform for the LSTM tuple above; Execute fails in Fail mode
// (Serve is only asked about capability, never executed).
class StubCpuProvider final : public cyxwiz::INeuralNetworkProvider {
public:
    explicit StubCpuProvider(StubMode mode) : mode_(mode) {}
    const char* ProviderId() const override { return "cyxwiz.test-cpu-stub"; }
    cyxwiz::DeviceType Platform() const override { return cyxwiz::DeviceType::CPU; }
    std::string Version() const override { return "cyxwiz.test-cpu-stub 0.0.1"; }
    cyxwiz::NeuralCapability QueryCapability(const cyxwiz::NeuralOpRequest& request) const override {
        cyxwiz::NeuralCapability capability;
        const bool tuple = request.hidden == kHidden && request.input == kInput && request.layers == 1;
        const bool op = request.op == cyxwiz::NeuralOp::LstmForward ||
                        (request.op == cyxwiz::NeuralOp::LstmBackward && mode_ != StubMode::DeclineBackward);
        // and the joint Adam step, whatever its shape (TestAdamPartLatched)
        capability.supported = (tuple && op) || request.op == cyxwiz::NeuralOp::AdamStep;
        if (!capability.supported) capability.detail = "the stub serves one LSTM tuple";
        return capability;
    }
    cyxwiz::NeuralResourceEstimate EstimateResources(const cyxwiz::NeuralOpRequest&) const override { return {}; }
    cyxwiz::NeuralOpStatus Execute(const cyxwiz::NeuralOpRequest&, cyxwiz::NeuralOpBuffers&) override {
        ++executions;
        cyxwiz::NeuralOpStatus status;
        status.ok = false;
        status.reason = cyxwiz::BackendFallbackReason::NvidiaProviderExecutionFailed;
        status.detail = "the stub failed on purpose";
        return status;
    }
    int executions = 0;

private:
    StubMode mode_;
};

std::vector<cyxwiz::NeuralDispatchEvent> g_events;
void CollectEvent(const cyxwiz::NeuralDispatchEvent& event) { g_events.push_back(event); }

std::shared_ptr<StubCpuProvider> RegisterStub(StubMode mode) {
    auto& registry = cyxwiz::NeuralProviderRegistry::Instance();
    registry.UnregisterForTesting("cyxwiz.test-cpu-stub");
    auto stub = std::make_shared<StubCpuProvider>(mode);
    registry.Register(stub);
    return stub;
}

// One LSTM layer as the compiler writes it, with its compiler placement.
cyxwiz::TrainingConfiguration LstmConfig() {
    cyxwiz::TrainingConfiguration config;
    config.batch_size = static_cast<int>(kBatch);
    cyxwiz::CompiledLayer layer;
    layer.node_id = 40;
    layer.name = "LSTM";
    layer.type = gui::NodeType::LSTM;
    layer.input_shape = {kSeq, kInput};
    layer.output_shape = {kHidden};
    layer.parameters["hidden_size"] = std::to_string(kHidden);
    layer.parameters["num_layers"] = "1";
    config.layers.push_back(layer);
    cyxwiz::BackendPlacementEntry placement;
    placement.node_id = layer.node_id;
    placement.node_name = layer.name;
    placement.node_type = "LSTM";
    placement.status = cyxwiz::BackendPlacementStatus::Gpu;
    placement.reason_code = cyxwiz::BackendPlacementReason::ArrayFireTensorOpCapable;
    config.backend_placements.push_back(placement);
    return config;
}

cyxwiz::ExecutionDeviceContext CpuContext() {
    cyxwiz::ExecutionDeviceContext context;
    context.requested_backend = "arrayfire_cpu";
    context.effective_backend = "arrayfire_cpu";
    context.device_name = "Contract CPU";
    context.valid = true;
    context.execution_policy = cyxwiz::ExecutionPolicy::Strict;
    return context;
}

const cyxwiz::BackendPlacementEntry* LstmEntry(const cyxwiz::ExecutionPlacementPlan& plan) {
    for (const auto& entry : plan.entries)
        if (entry.node_id == 40) return &entry;
    return nullptr;
}

void TestRequestsMatchTheLayer() {
    const auto config = LstmConfig();
    const cyxwiz::NeuralDeviceTarget cpu{cyxwiz::DeviceType::CPU, 0};
    const auto requests = cyxwiz::ProviderRequestsForLayer(config, 0, cpu);
    Check(requests.size() == 2, "an LSTM asks for its forward and its backward");
    if (requests.size() == 2) {
        Check(requests[0].op == cyxwiz::NeuralOp::LstmForward && !requests[0].training,
              "the forward request is the layer's (training=false: the forward math is the same)");
        Check(requests[1].op == cyxwiz::NeuralOp::LstmBackward && requests[1].training,
              "the backward request is a training request");
        Check(requests[0].batch == kBatch && requests[0].seq == kSeq && requests[0].input == kInput &&
                  requests[0].hidden == kHidden && requests[0].layers == 1,
              "the request carries the compiled shapes");
    }
    auto bidirectional = config;
    bidirectional.layers[0].parameters["bidirectional"] = "true";
    bidirectional.layers[0].parameters["num_layers"] = "2";
    const auto bi = cyxwiz::ProviderRequestsForLayer(bidirectional, 0, cpu);
    Check(bi.size() == 4 && bi[0].layers == 1 && bi[2].input == 2 * kHidden,
          "a bidirectional layer asks for each direction's single-layer child, level 2 reads 2 x hidden");
    const cyxwiz::ExecutionDeviceContext context = CpuContext();
    Check(cyxwiz::NeuralTargetOfExecutionContext(context).platform == cyxwiz::DeviceType::CPU,
          "an ArrayFire CPU run targets the CPU platform");
}

void TestPlacement() {
    const auto config = LstmConfig();
    const auto context = CpuContext();

    RegisterStub(StubMode::Serve);
    auto plan = cyxwiz::BuildExecutionPlacementPlan(config, context);
    const auto* entry = LstmEntry(plan);
    Check(entry && entry->status == cyxwiz::ExecutionPlacementStatus::Provider &&
              entry->expected_backend == "cyxwiz.test-cpu-stub",
          "a provider serving the bound device for both ops places the layer on it");
    Check(plan.IsStrictlyExecutable(), "Strict accepts a provider on the bound device: " + plan.StrictBlockerSummary());

    RegisterStub(StubMode::DeclineBackward);
    plan = cyxwiz::BuildExecutionPlacementPlan(config, context);
    entry = LstmEntry(plan);
    Check(entry && entry->status == cyxwiz::ExecutionPlacementStatus::ArrayFire &&
              entry->explanation.find("declined lstm_backward") != std::string::npos,
          "a provider that declines the backward leaves the layer on ArrayFire and says why");
    Check(plan.IsStrictlyExecutable(), "an ArrayFire layer passes Strict");

    // A compiler entry naming a provider (the device active at compile time)
    // does not count: the bound device's answer does.
    auto compiled_on_gpu = config;
    compiled_on_gpu.backend_placements[0].reason_code = cyxwiz::BackendPlacementReason::NativeProviderSelected;
    compiled_on_gpu.backend_placements[0].expected_backend = "native provider cyxwiz.nvidia-cublas-cell";
    plan = cyxwiz::BuildExecutionPlacementPlan(compiled_on_gpu, context);
    entry = LstmEntry(plan);
    Check(entry && entry->status == cyxwiz::ExecutionPlacementStatus::ArrayFire &&
              entry->expected_backend == "arrayfire_cpu",
          "the compile-time provider verdict is replaced by the bound device's");
    Check(plan.IsStrictlyExecutable(), "and passes Strict: " + plan.StrictBlockerSummary());
    cyxwiz::NeuralProviderRegistry::Instance().UnregisterForTesting("cyxwiz.test-cpu-stub");
}

void TestDispatch() {
    const cyxwiz::ScopedNeuralDispatchObserver observer(&CollectEvent);
    const cyxwiz::NeuralDeviceTarget cpu{cyxwiz::DeviceType::CPU, 0};
    const auto request = cyxwiz::RecurrentProviderRequest(cyxwiz::NeuralOp::LstmForward, cpu,
                                                          {kBatch, kSeq, kInput, kHidden, 1});
    const auto run = [&](cyxwiz::INeuralNetworkProvider& provider) {
        cyxwiz::NeuralOpBuffers buffers;
        return provider.Execute(request, buffers);
    };

    // No provider serves the device: nothing runs, and the observer hears it
    // once for the op, however often it is asked for
    g_events.clear();
    bool ran = false;
    for (int call = 0; call < 3; ++call) ran = ran || cyxwiz::DispatchNeuralProviderOp(request, "LSTM", run);
    Check(!ran && g_events.size() == 1 && g_events[0].outcome == cyxwiz::NeuralDispatchOutcome::NotServed &&
              g_events[0].provider_id.empty() && g_events[0].op == "lstm_forward" && g_events[0].layer == "LSTM" &&
              g_events[0].device == "cpu",
          "no provider serves the device: nothing runs, and it is reported once in three calls");
    Check(!g_events.empty() &&
              g_events[0].reason == cyxwiz::BackendFallbackReasonName(cyxwiz::BackendFallbackReason::ProviderNotOffered),
          "the CPU has no provider by design: " + (g_events.empty() ? std::string("no event") : g_events[0].reason));

    auto stub = RegisterStub(StubMode::DeclineBackward);
    auto declined = cyxwiz::RecurrentProviderRequest(cyxwiz::NeuralOp::LstmBackward, cpu,
                                                     {kBatch, kSeq, kInput, kHidden, 1});
    g_events.clear();
    Check(!cyxwiz::DispatchNeuralProviderOp(declined, "LSTM", run) && g_events.size() == 1 &&
              g_events[0].outcome == cyxwiz::NeuralDispatchOutcome::Declined && stub->executions == 0,
          "a serving provider that declines is reported as declined, not run");

    stub = RegisterStub(StubMode::Fail);
    g_events.clear();
    Check(!cyxwiz::DispatchNeuralProviderOp(request, "LSTM", run) && g_events.size() == 1 &&
              g_events[0].outcome == cyxwiz::NeuralDispatchOutcome::Failed &&
              g_events[0].provider_id == "cyxwiz.test-cpu-stub" && g_events[0].op == "lstm_forward",
          "Compatibility: a failure is reported and the caller falls back");
    {
        const cyxwiz::ScopedNeuralProviderFailurePolicy strict(cyxwiz::NeuralProviderFailurePolicy::Fail);
        bool threw = false;
        try {
            cyxwiz::DispatchNeuralProviderOp(request, "LSTM", run);
        } catch (const cyxwiz::NeuralProviderRouteError& error) {
            threw = std::string(error.what()).find("cyxwiz.test-cpu-stub lstm_forward failed in LSTM") !=
                    std::string::npos;
        }
        Check(threw, "Strict: a failure stops the run, naming the provider, the op and the layer");
    }
    Check(cyxwiz::CurrentNeuralProviderFailurePolicy() == cyxwiz::NeuralProviderFailurePolicy::FallBack,
          "the scoped policy is restored");
    cyxwiz::NeuralProviderRegistry::Instance().UnregisterForTesting("cyxwiz.test-cpu-stub");
}

// The layer itself: a failing provider under Compatibility gives the same
// output as the ArrayFire path; under Strict its Forward throws.
void TestLayer() {
    // The stub provider serves the CPU only: on another device the layer never asks it.
    if (cyxwiz::CaptureCurrentNeuralDeviceTarget().platform != cyxwiz::DeviceType::CPU) {
        std::cout << "SKIP: the layer checks need the CPU device, the platform the stub provider serves\n";
        return;
    }
    cyxwiz::LSTMLayer reference(static_cast<int>(kInput), static_cast<int>(kHidden));
    cyxwiz::LSTMLayer layer(static_cast<int>(kInput), static_cast<int>(kHidden));
    layer.SetParameters(reference.GetParameters());
    std::vector<float> values(kBatch * kSeq * kInput);
    for (size_t i = 0; i < values.size(); ++i) values[i] = 0.1f * static_cast<float>(i % 7) - 0.3f;
    const cyxwiz::Tensor input({kBatch, kSeq, kInput}, values.data());
    const cyxwiz::Tensor expected = reference.Forward(input);

    auto stub = RegisterStub(StubMode::Fail);
    const cyxwiz::ScopedNeuralDispatchObserver observer(&CollectEvent);
    g_events.clear();
    const cyxwiz::Tensor fallback = layer.Forward(input);
    const float* a = expected.ReadData<float>();
    const float* b = fallback.ReadData<float>();
    float worst = 0.0f;
    for (size_t i = 0; i < expected.NumElements(); ++i) worst = std::max(worst, std::abs(a[i] - b[i]));
    Check(stub->executions == 1 && worst == 0.0f,
          "Compatibility: the failed provider's batch runs on ArrayFire with the same numbers");
    Check(g_events.size() == 1 && g_events[0].outcome == cyxwiz::NeuralDispatchOutcome::Failed,
          "and the failure is reported");

    cyxwiz::LSTMLayer strict_layer(static_cast<int>(kInput), static_cast<int>(kHidden));
    bool threw = false;
    {
        const cyxwiz::ScopedNeuralProviderFailurePolicy strict(cyxwiz::NeuralProviderFailurePolicy::Fail);
        try {
            strict_layer.Forward(input);
        } catch (const cyxwiz::NeuralProviderRouteError&) {
            threw = true;
        }
    }
    Check(threw, "Strict: the layer's Forward stops on the provider failure");

    // A provider that runs the forward but declines the backward is not asked
    // for a training forward: the batch would otherwise be recomputed on
    // ArrayFire for its backward, a route the placement did not declare.
    stub = RegisterStub(StubMode::DeclineBackward);
    cyxwiz::LSTMLayer training_layer(static_cast<int>(kInput), static_cast<int>(kHidden));
    training_layer.SetTraining(true);
    (void)training_layer.Forward(input);
    Check(stub->executions == 0, "a training forward stays on ArrayFire when the backward is not served");
    cyxwiz::NeuralProviderRegistry::Instance().UnregisterForTesting("cyxwiz.test-cpu-stub");
}

// An op no provider serves: one event per (layer, op, device family) and
// observer scope, with the reason and what to do, and nothing unobserved.
void TestNotServed() {
    using cyxwiz::BackendFallbackReason;
    using cyxwiz::BackendFallbackReasonName;
    using cyxwiz::NeuralDispatchOutcome;
    const cyxwiz::NeuralDeviceTarget cpu{cyxwiz::DeviceType::CPU, 0};
    const cyxwiz::NeuralDeviceTarget cuda{cyxwiz::DeviceType::CUDA, 0};
    const cyxwiz::RecurrentProviderShape shape{kBatch, kSeq, kInput, kHidden, 1};
    const auto forward = cyxwiz::RecurrentProviderRequest(cyxwiz::NeuralOp::LstmForward, cpu, shape);
    const auto backward = cyxwiz::RecurrentProviderRequest(cyxwiz::NeuralOp::LstmBackward, cpu, shape);
    int executions = 0;
    const auto run = [&](cyxwiz::INeuralNetworkProvider&) {
        ++executions;
        return cyxwiz::NeuralOpStatus{};
    };
    const auto count = [](NeuralDispatchOutcome outcome, const std::string& op) {
        size_t n = 0;
        for (const auto& e : g_events) n += e.outcome == outcome && e.op == op ? 1 : 0;
        return n;
    };

    // Unobserved: nothing is reported (and nothing built)
    g_events.clear();
    cyxwiz::DispatchNeuralProviderOp(forward, "LSTM", run);
    Check(g_events.empty() && executions == 0, "without an observer an unserved op reports nothing");

    {
        const cyxwiz::ScopedNeuralDispatchObserver first_run(&CollectEvent);
        for (int call = 0; call < 5; ++call) {
            cyxwiz::DispatchNeuralProviderOp(forward, "LSTM", run);
            cyxwiz::DispatchNeuralProviderOp(backward, "LSTM", run);
        }
        Check(count(NeuralDispatchOutcome::NotServed, "lstm_forward") == 1 &&
                  count(NeuralDispatchOutcome::NotServed, "lstm_backward") == 1 && g_events.size() == 2,
              "once per op in a run: two ops, ten calls, two events");
        // The same op from another layer family is another line of the path
        cyxwiz::DispatchNeuralProviderOp(forward, "Bidirectional LSTM", run);
        Check(g_events.size() == 3, "another layer asking for the same op is reported once too");
    }
    {
        // The next run hears it again: "once" is per run, not per process
        g_events.clear();
        const cyxwiz::ScopedNeuralDispatchObserver second_run(&CollectEvent);
        cyxwiz::DispatchNeuralProviderOp(forward, "LSTM", run);
        cyxwiz::DispatchNeuralProviderOp(forward, "LSTM", run);
        Check(g_events.size() == 1, "the next run is told once again");

        // A tally inside the run is a scope of its own, and passes on what it hears
        g_events.clear();
        {
            const cyxwiz::NeuralDispatchTally tally;
            cyxwiz::DispatchNeuralProviderOp(forward, "LSTM", run);
            cyxwiz::DispatchNeuralProviderOp(forward, "LSTM", run);
            const auto* entry = tally.Find("LSTM", cyxwiz::NeuralOp::LstmForward, cyxwiz::DeviceType::CPU);
            Check(entry && entry->not_served == 1 && entry->ran == 0 && entry->provider_id.empty() &&
                      entry->reason == BackendFallbackReasonName(BackendFallbackReason::ProviderNotOffered),
                  "a tally counts the unserved op once, with its reason");
            Check(tally.Find("LSTM", cyxwiz::NeuralOp::LstmBackward, cyxwiz::DeviceType::CPU) == nullptr,
                  "and knows nothing of an op never asked");
            // The same op of the same layer on another device family is another entry
            cyxwiz::SetNeuralProvidersDisabledForTesting(true);
            const auto on_cuda = cyxwiz::RecurrentProviderRequest(cyxwiz::NeuralOp::LstmForward, cuda, shape);
            cyxwiz::DispatchNeuralProviderOp(on_cuda, "LSTM", run);
            cyxwiz::SetNeuralProvidersDisabledForTesting(false);
            const auto* on_cpu = tally.Find("LSTM", cyxwiz::NeuralOp::LstmForward, cyxwiz::DeviceType::CPU);
            const auto* on_gpu = tally.Find("LSTM", cyxwiz::NeuralOp::LstmForward, cyxwiz::DeviceType::CUDA);
            Check(on_cpu && on_gpu && on_cpu != on_gpu && on_cpu->device == "cpu" && on_gpu->device == "cuda" &&
                      on_cpu->reason == BackendFallbackReasonName(BackendFallbackReason::ProviderNotOffered) &&
                      on_gpu->reason == BackendFallbackReasonName(BackendFallbackReason::ProviderDisabled),
                  "a tally keeps one entry per device family and finds each by its device");
            Check(tally.Find("LSTM", cyxwiz::NeuralOp::LstmForward, cyxwiz::DeviceType::OPENCL) == nullptr,
                  "and none for a device the op was never asked on");
        }
        Check(g_events.size() == 2 && g_events[0].outcome == NeuralDispatchOutcome::NotServed &&
                  g_events[1].device == "cuda",
              "the tally passes the events on to the run's observer");
        // The run's own scope is as it was: it has heard of this op already
        cyxwiz::DispatchNeuralProviderOp(forward, "LSTM", run);
        Check(g_events.size() == 2, "after the tally the run's scope still knows what it heard");
    }
    {
        // A provider that is missing and can be supplied: the reason and what to do
        g_events.clear();
        const cyxwiz::ScopedNeuralDispatchObserver third_run(&CollectEvent);
        cyxwiz::SetNeuralProvidersDisabledForTesting(true);
        const auto on_cuda = cyxwiz::RecurrentProviderRequest(cyxwiz::NeuralOp::LstmForward, cuda, shape);
        cyxwiz::DispatchNeuralProviderOp(on_cuda, "LSTM", run);
        cyxwiz::DispatchNeuralProviderOp(on_cuda, "LSTM", run);
        cyxwiz::SetNeuralProvidersDisabledForTesting(false);
        Check(g_events.size() == 1 && g_events[0].outcome == NeuralDispatchOutcome::NotServed &&
                  g_events[0].device == "cuda" &&
                  g_events[0].reason == BackendFallbackReasonName(BackendFallbackReason::ProviderDisabled) &&
                  g_events[0].detail == "Neural providers turned off. Unset CYXWIZ_DISABLE_NEURAL_PROVIDERS and start "
                                        "again to use them.",
              "providers turned off: " + (g_events.empty() ? std::string("no event") : g_events[0].detail));

        // A probe that will never dispatch reports the same way, and once
        g_events.clear();
        cyxwiz::SetNeuralProvidersDisabledForTesting(true);
        auto probe = on_cuda;
        probe.op = cyxwiz::NeuralOp::MlpForward;
        cyxwiz::ReportNeuralProviderProbe(probe, "fused MLP");
        cyxwiz::ReportNeuralProviderProbe(probe, "fused MLP");
        cyxwiz::SetNeuralProvidersDisabledForTesting(false);
        Check(g_events.size() == 1 && g_events[0].layer == "fused MLP" && g_events[0].op == "mlp_forward",
              "a probe that finds no provider is reported once");
    }
    {
        // A not-served report never hides a later target mismatch of the same op
        g_events.clear();
        const cyxwiz::ScopedNeuralDispatchObserver fourth_run(&CollectEvent);
        cyxwiz::DispatchNeuralProviderOp(forward, "LSTM", run);  // the CPU: no provider is offered
        {
            const cyxwiz::ScopedNeuralRunTarget bound(cuda);  // the request and the thread are on the CPU
            cyxwiz::DispatchNeuralProviderOp(forward, "LSTM", run);
            cyxwiz::DispatchNeuralProviderOp(forward, "LSTM", run);
        }
        Check(g_events.size() == 2 &&
                  g_events[0].reason == BackendFallbackReasonName(BackendFallbackReason::ProviderNotOffered) &&
                  g_events[1].reason == BackendFallbackReasonName(BackendFallbackReason::TargetMismatch),
              "not served, then a target mismatch of the same op: both are reported once (" +
                  std::to_string(g_events.size()) + " events)");
    }
    Check(executions == 0, "nothing ran on a provider");
}

cyxwiz::DeviceInfo InventoryDevice(cyxwiz::DeviceType type, int device_id, const std::string& fingerprint) {
    cyxwiz::DeviceInfo device;
    device.type = type;
    device.device_id = device_id;
    device.name = "Test GPU " + std::to_string(device_id);
    device.physical_fingerprint = fingerprint;
    device.physical_fingerprint_known = true;
    return device;
}

void TestDeviceInventoryForDisplay() {
    using namespace cyxwiz;
    const auto first = InventoryDevice(DeviceType::CUDA, 0, "gpu0");
    const auto second = InventoryDevice(DeviceType::CUDA, 1, "gpu1");
    const std::vector<DeviceInfo> previous{first, second};
    const auto before = detail::DeviceEnumerationCount();
    RefreshExecutionRouteResolution(previous);
    const auto display = DeviceInventoryForDisplay(false);
    Check(display.size() == 2 && display[0].physical_fingerprint == "gpu0" &&
              detail::DeviceEnumerationCount() == before,
          "first display uses the existing inventory without probing again");
    Check(RefreshedDeviceCandidate(previous, 1, {second, first}) == 0,
          "the same candidate follows its new list position");
    auto replacement = InventoryDevice(DeviceType::CUDA, 1, "other");
    Check(RefreshedDeviceCandidate(previous, 1, {first, replacement}) == -1 &&
              RefreshedDeviceCandidate(previous, 1, {first}) == -1 &&
              RefreshedDeviceCandidate(previous, -1, previous) == -1 &&
              RefreshedDeviceCandidate(previous, 2, previous) == -1,
          "missing, replaced and invalid candidate selections are cleared");
    replacement = second;
    replacement.physical_fingerprint_known = false;
    Check(RefreshedDeviceCandidate(previous, 1, {replacement}) == -1,
          "an unconfirmed identity never inherits a pending selection");
    auto snapshot = test::MakeQualifiedRouteSnapshot(previous);
    for (auto& record : snapshot.routes) {
        record.benchmark_id = kRoutePerformanceBenchmarkId;
        record.benchmark_sample_count = 1;
        record.benchmark_iterations_per_sample = 1;
        record.benchmark_median_iteration_ms = 1.0 + record.device_id;
    }
    const auto fastest = RecommendFastestVerifiedRoute(snapshot);
    const auto eligible = RecommendFastestVerifiedRoute(snapshot, [&](DeviceType type, int id) {
        return type == second.type && id == second.device_id;
    });
    Check(fastest && fastest->device_id == 0 && eligible && eligible->device_id == 1 &&
              !RecommendFastestVerifiedRoute(snapshot, [](DeviceType, int) { return false; }),
          "exclude unavailable or unverified routes before ranking remaining benchmarks");
    // Selection follows an unambiguous physical device. An earlier run
    // and the Verify action belong to their original index as well.
    auto moved = InventoryDevice(DeviceType::CUDA, 1, "GPU0");
    auto other = InventoryDevice(DeviceType::CUDA, 0, "gpu1");
    std::vector<DeviceInfo> reordered{other, moved};
    const PendingExecutionDeviceSelection saved{DeviceType::CUDA, 0, "gpu0"};
    Check(DeviceCardForSelection(reordered, saved) == 1 &&
              DeviceCardForSelection(reordered, std::nullopt) == -1,
          "saved device follows its case-insensitive fingerprint, absent selection has no badge");
    Check(DeviceCardForSelection(reordered, PendingExecutionDeviceSelection{DeviceType::CUDA, 0, {}}) == 0,
          "legacy saved device follows the backend index");
    Check(!MatchesRecordedDevice(other, saved.type, saved.device_id, saved.physical_fingerprint) &&
              !MatchesRecordedDevice(moved, saved.type, saved.device_id, saved.physical_fingerprint) &&
              MatchesRecordedDevice(first, saved.type, saved.device_id, "GPU0"),
          "the last run cannot borrow a replacement card's metadata or move between ordinals");
    Check(VerificationDeviceIndex(previous, 0, reordered) == -1 &&
              VerificationDeviceIndex(previous, 1, {second, first}) == 0 &&
              VerificationDeviceIndex(previous, 0, {}) == -1 &&
              VerificationDeviceIndex(previous, -1, reordered) == -1 &&
              VerificationDeviceIndex(previous, 1, {second, second}) == -1,
          "Verify targets only the exact displayed route and never redirects an unresolved click");
    moved.type = DeviceType::OPENCL;
    reordered = {other, moved};
    Check(DeviceCardForSelection(reordered, saved) == -1,
          "same fingerprint from another backend must not inherit a CUDA badge");
    moved.type = DeviceType::CUDA;
    reordered = {first, moved};
    Check(DeviceCardForSelection(reordered, saved) == -1, "ambiguous saved fingerprints give no badge");
    auto anonymous = first;
    anonymous.physical_fingerprint_known = false;
    Check(DeviceCardForSelection(std::vector<DeviceInfo>{anonymous}, saved) == -1 &&
              VerificationDeviceIndex(std::vector<DeviceInfo>{anonymous}, 0, {anonymous}) == 0,
          "a device with no identity can be probed explicitly but cannot claim an identified selection");
    const auto fresh = DeviceInventoryForDisplay(true);
    const auto again = DeviceInventoryForDisplay(false);
    Check(detail::DeviceEnumerationCount() == before + 1 && fresh.size() == again.size(),
          "manual refresh enumerates once and republishes the current inventory");
}

void TestCpuRecoveryNeedsItsOwnQualification() {
    using namespace cyxwiz;
    const auto before = detail::DeviceEnumerationCount();
    const auto gpu = InventoryDevice(DeviceType::CUDA, 0, "test-gpu");
    const auto cpu = InventoryDevice(DeviceType::CPU, 0, "test-cpu");
    const std::optional<RouteQualificationSnapshot> snapshot =
        test::MakeQualifiedRouteSnapshot({gpu, cpu});

    // A qualified GPU can still fail to activate. Even an earlier CPU pass
    // cannot make a CPU missing from today's inventory a recovery target.
    auto decision = EvaluateRouteQualification(gpu, snapshot);
    Check(decision.qualified, "the requested GPU had passed verification before activation failed");
    auto recovery = ResolveQualifiedCpuRecovery({gpu}, snapshot, decision);
    Check(!recovery && !decision.qualified && !decision.evidence_available &&
              decision.message.find("CPU recovery route is not present") != std::string::npos,
          "missing CPU cannot inherit the GPU verdict or use an absent device");

    recovery = ResolveQualifiedCpuRecovery({gpu, cpu}, snapshot, decision);
    Check(recovery && *recovery == 0 && decision.qualified && decision.matrix_id == snapshot->matrix_id,
          "CPU device zero recovers with its own evidence in the same matrix");
    const auto replacement = InventoryDevice(DeviceType::CPU, 0, "replacement-cpu");
    recovery = ResolveQualifiedCpuRecovery({gpu, replacement}, snapshot, decision);
    Check(!recovery && !decision.qualified, "another CPU at the same index needs its own verification");
    recovery = ResolveQualifiedCpuRecovery({gpu, cpu}, std::nullopt, decision);
    Check(!recovery && !decision.qualified && !decision.evidence_available,
          "an unverified CPU is never a recovery target");
    Check(before == detail::DeviceEnumerationCount(), "recovery uses the preflight inventory without probing again");
}

void TestStartupDeviceReorder() {
    using namespace cyxwiz;
    const auto original = Device::GetProcessDevice();
    const auto before = detail::DeviceEnumerationCount();
    const PendingExecutionDeviceSelection saved{DeviceType::OPENCL, 0, "pci:0000:01:00.0|selected"};
    auto other = InventoryDevice(DeviceType::OPENCL, 0, "pci:0000:02:00.0|other");
    auto moved = InventoryDevice(DeviceType::OPENCL, 1, saved.physical_fingerprint);
    other.device_selectable = moved.device_selectable = true;
    const auto process_is = [](DeviceType type, int id) {
        const auto selected = Device::GetProcessDevice();
        return selected && selected->type == type && selected->device_id == id;
    };

    CommitExecutionDeviceSelectionState(saved);
    RefreshExecutionRouteResolution({other, moved});
    Check(process_is(DeviceType::OPENCL, 0), "previewing a reorder leaves the process device alone");
    ResolveSavedDeviceAtStartup({other});
    auto duplicate = moved;
    duplicate.device_id = 2;
    ResolveSavedDeviceAtStartup({moved, duplicate});
    moved.device_selectable = false;
    ResolveSavedDeviceAtStartup({other, moved});
    Check(process_is(DeviceType::OPENCL, 0), "missing, ambiguous and unselectable identities cannot redirect workers");

    moved.device_selectable = true;
    ResolveSavedDeviceAtStartup({other, moved});
    const auto route = CachedExecutionRouteResolution();
    Check(route && route->resolved && route->device_id == 1 && process_is(DeviceType::OPENCL, 1),
          "startup resolves the same physical GPU for compilation and worker threads");
    const auto selection = GetSavedExecutionDeviceSelection();
    Check(selection && SameExecutionDeviceSelection(*selection, saved),
          "resolving a device leaves the user's saved index hint and identity intact");
    Device::RecordProcessDevice(DeviceType::CPU, 0);
    ResolveSavedDeviceAtStartup({other, moved});
    Check(process_is(DeviceType::CPU, 0), "a later explicit process device wins over the saved hint");
    CommitExecutionDeviceSelectionState(saved);
    SetPendingExecutionDeviceSelection(DeviceType::CUDA, 2);
    ResolveSavedDeviceAtStartup({other, moved});
    Check(process_is(DeviceType::OPENCL, 0), "an uncommitted pending route cannot redirect workers");
    Check(detail::DeviceEnumerationCount() == before, "startup must reuse its existing device inventory");
    ClearPendingExecutionDeviceSelection();
    ClearSavedExecutionDeviceSelection();
    if (original) Device::RecordProcessDevice(original->type, original->device_id);
}

// Compile's provider target never enumerates devices (Device::GetAvailableDevices
// probes every ArrayFire backend; one of them crashes on activation on some
// machines), and inside a run it is the run's bound device. The GUI Compile
// resolves the selected route once per selection (EnsureExecutionRouteResolution)
// before the compiler asks the providers, so the compiler and the readiness
// preview read one answer, the first Compile after start included.
void TestCompileTargetNeverEnumerates() {
    using cyxwiz::DeviceType;
    const cyxwiz::NeuralDeviceTarget opencl1{DeviceType::OPENCL, 1};
    const cyxwiz::NeuralDeviceTarget opencl2{DeviceType::OPENCL, 2};
    const cyxwiz::NeuralDeviceTarget cuda{DeviceType::CUDA, 0};
    // A saved selection with a physical identity: the case that used to read the inventory
    const std::string fingerprint = "pci:0000:01:00.0|test-gpu";
    const cyxwiz::PendingExecutionDeviceSelection saved{DeviceType::OPENCL, 1, fingerprint};
    const auto set_saved = [](const cyxwiz::PendingExecutionDeviceSelection& selection) {
        // The slot itself: a commit would also record the process device for the tests after this one
        std::lock_guard<std::mutex> lock(cyxwiz::PendingExecutionDeviceSelectionMutex());
        cyxwiz::SavedExecutionDeviceSelectionSlot() = selection;
    };
    cyxwiz::ClearPendingExecutionDeviceSelection();
    set_saved(saved);
    const uint64_t before = cyxwiz::detail::DeviceEnumerationCount();
    Check(cyxwiz::SameNeuralDeviceTarget(cyxwiz::RequestedRouteNeuralTarget(), opencl1),
          "a saved identity not resolved yet gives its stored backend and index");

    // The Engine's start read the devices: the GPUs were reordered, the saved
    // one is now OpenCL device 2
    cyxwiz::RefreshExecutionRouteResolution({InventoryDevice(DeviceType::OPENCL, 1, "pci:0000:02:00.0|other-gpu"),
                                             InventoryDevice(DeviceType::OPENCL, 2, fingerprint)});
    // The GUI Compile, twice: the route first, then the compiler's target and the preview
    std::vector<cyxwiz::NeuralDeviceTarget> compiled;
    std::vector<cyxwiz::NeuralDeviceTarget> previewed;
    for (int compile = 0; compile < 2; ++compile) {
        (void)cyxwiz::EnsureExecutionRouteResolution();
        compiled.push_back(cyxwiz::RequestedRouteNeuralTarget());
        const auto preview = cyxwiz::PreviewRequestedRouteTrainingReadiness();
        previewed.push_back({preview.type, preview.device_id});
    }
    Check(cyxwiz::SameNeuralDeviceTarget(compiled[0], opencl2) && cyxwiz::SameNeuralDeviceTarget(compiled[1], opencl2),
          "the first and the second Compile after start report the same device, the one the identity resolved to");
    Check(cyxwiz::SameNeuralDeviceTarget(previewed[0], opencl2) && cyxwiz::SameNeuralDeviceTarget(previewed[1], opencl2),
          "and the readiness preview judges that device too");
    {
        const cyxwiz::ScopedNeuralRunTarget run(cuda);
        Check(cyxwiz::SameNeuralDeviceTarget(cyxwiz::RequestedRouteNeuralTarget(), cuda),
              "inside a run the bound target wins over the selection");
    }
    {
        // The device is unplugged: an inventory without it clears the cached
        // target, so Compile never keeps asking about the old device
        cyxwiz::DeviceType type = DeviceType::CPU;
        int device_id = 0;
        std::string error;
        cyxwiz::ResolveRequestedExecutionRoute({InventoryDevice(DeviceType::OPENCL, 1, "pci:0000:02:00.0|other-gpu")},
                                               type, device_id, error);
        const auto cached = cyxwiz::CachedExecutionRouteResolution();
        Check(!error.empty() && cached && !cached->resolved && cached->device_id == 1,
              "a resolution failure clears the cached target");
        Check(cyxwiz::SameNeuralDeviceTarget(cyxwiz::RequestedRouteNeuralTarget(), opencl1),
              "after it, the stored backend and index again, not the unplugged device");
        // Said once, with what to do; the GUI Compile reports it too
        Check(!cyxwiz::TakeUnresolvedExecutionRouteWarning(saved), "Compile warned about it once already");
        const auto preview = cyxwiz::PreviewRequestedRouteTrainingReadiness();
        Check(preview.route_unresolved && !preview.authorized &&
                  preview.message.find("is not among this machine's devices") != std::string::npos &&
                  preview.message.find("Open Preferences > Devices and choose the device again") != std::string::npos,
              "the unresolved route is a warning that says what to do: " + preview.message);
    }
    Check(cyxwiz::detail::DeviceEnumerationCount() == before,
          "Compile's provider target and the preview enumerated the devices " +
              std::to_string(cyxwiz::detail::DeviceEnumerationCount() - before) + " times");

    // Another selection never reads the first one's resolution (keyed by the
    // selection); with no inventory read for it, the GUI Compile enumerates
    // once, and the Compiles after it never
    set_saved({DeviceType::OPENCL, 1, "pci:0000:03:00.0|third-gpu"});
    Check(!cyxwiz::CachedExecutionRouteResolution() &&
              cyxwiz::SameNeuralDeviceTarget(cyxwiz::RequestedRouteNeuralTarget(), opencl1),
          "another selection never reads the old one's resolution");
    const uint64_t lazy_before = cyxwiz::detail::DeviceEnumerationCount();
    std::vector<cyxwiz::NeuralDeviceTarget> lazy;
    for (int compile = 0; compile < 3; ++compile) {
        (void)cyxwiz::EnsureExecutionRouteResolution();
        lazy.push_back(cyxwiz::RequestedRouteNeuralTarget());
        (void)cyxwiz::PreviewRequestedRouteTrainingReadiness();
    }
    Check(cyxwiz::detail::DeviceEnumerationCount() - lazy_before == 1,
          "three Compiles after a selection change enumerated the devices " +
              std::to_string(cyxwiz::detail::DeviceEnumerationCount() - lazy_before) + " times, not once");
    Check(cyxwiz::SameNeuralDeviceTarget(lazy[0], lazy[1]) && cyxwiz::SameNeuralDeviceTarget(lazy[1], lazy[2]),
          "and they all report the same device");
    cyxwiz::ClearPendingExecutionDeviceSelection();
    cyxwiz::ClearSavedExecutionDeviceSelection();
}

// Code on the run's thread (a plugin environment's Step) moves the thread's
// ArrayFire device after a request was already found on the run's device:
// the next check reads the thread again and refuses, target_mismatch. Called
// inside a scope bound to the CPU, where `request` was served. The move is a
// real backend switch (CUDA, else OpenCL; never oneAPI, which crashes on
// activation on some machines); a machine with neither cannot move the thread.
void CheckThreadMovedInsideScope(const cyxwiz::NeuralOpRequest& request) {
    const int available = af::getAvailableBackends();
    const af::Backend other = (available & AF_BACKEND_CUDA) ? AF_BACKEND_CUDA
                              : (available & AF_BACKEND_OPENCL) ? AF_BACKEND_OPENCL
                                                                : AF_BACKEND_DEFAULT;
    if (other == AF_BACKEND_DEFAULT) {
        std::cout << "thread moved inside a run scope: not checked, ArrayFire has no CUDA or OpenCL backend here\n";
        return;
    }
    Check(cyxwiz::CheckNeuralRunTarget(request, "Moved"), "the request is on the run's device before the move");
    g_events.clear();
    bool refused = false;
    try {
        af::setBackend(other);
        refused = !cyxwiz::CheckNeuralRunTarget(request, "Moved");
    } catch (const std::exception& e) {
        std::cout << "thread moved inside a run scope: not checked, the other backend did not start (" << e.what()
                  << ")\n";
        af::setBackend(AF_BACKEND_CPU);
        return;
    }
    af::setBackend(AF_BACKEND_CPU);
    Check(refused && g_events.size() == 1 &&
              g_events[0].reason ==
                  cyxwiz::BackendFallbackReasonName(cyxwiz::BackendFallbackReason::TargetMismatch) &&
              g_events[0].detail.find("the thread's ArrayFire device is") != std::string::npos,
          "a thread moved to another backend inside the scope is refused as target_mismatch: " +
              (g_events.empty() ? std::string("no event") : g_events[0].detail));
    Check(cyxwiz::CheckNeuralRunTarget(request, "Moved"), "and served again once the thread is back");
}

// The run's bound device is the provider target (the done68 rule), and a
// thread or request off it is never served: target_mismatch, once, a trace
// warning. Compile asks about the selected route; playback and the stress
// test open the same scopes as a run.
void TestRunTarget() {
    using cyxwiz::BackendFallbackReason;
    using cyxwiz::BackendFallbackReasonName;
    using cyxwiz::DeviceType;
    using cyxwiz::NeuralDispatchOutcome;
    const cyxwiz::NeuralDeviceTarget cpu{DeviceType::CPU, 0};
    const cyxwiz::NeuralDeviceTarget cuda{DeviceType::CUDA, 0};
    const cyxwiz::RecurrentProviderShape shape{kBatch, kSeq, kInput, kHidden, 1};
    const auto request = cyxwiz::RecurrentProviderRequest(cyxwiz::NeuralOp::LstmForward, cpu, shape);
    int executions = 0;
    const auto run = [&](cyxwiz::INeuralNetworkProvider&) {
        ++executions;
        cyxwiz::NeuralOpStatus status;
        status.ok = true;
        return status;
    };
    RegisterStub(StubMode::Serve);

    // Outside a run: the thread's ArrayFire device (this test runs on the CPU)
    cyxwiz::NeuralDeviceTarget bound;
    Check(!cyxwiz::BoundNeuralRunTarget(bound), "no run target outside a run");
    Check(cyxwiz::SameNeuralDeviceTarget(cyxwiz::CaptureCurrentNeuralDeviceTarget(), cpu),
          "outside a run the target is the thread's ArrayFire device");
    {
        // A run bound to CUDA on a thread whose ArrayFire state is the CPU
        const cyxwiz::ScopedNeuralRunTarget run_target(cuda);
        Check(cyxwiz::SameNeuralDeviceTarget(cyxwiz::CaptureCurrentNeuralDeviceTarget(), cuda),
              "inside a run the target is the bound device, not the thread's ArrayFire state");
        g_events.clear();
        const cyxwiz::ScopedNeuralDispatchObserver observer(&CollectEvent);
        // The request names the CPU, which the stub serves: still not asked
        const bool ran = cyxwiz::DispatchNeuralProviderOp(request, "LSTM", run) ||
                         cyxwiz::DispatchNeuralProviderOp(request, "LSTM", run);
        Check(!ran && executions == 0, "a request off the run's device is never served");
        Check(g_events.size() == 1 && g_events[0].outcome == NeuralDispatchOutcome::NotServed &&
                  g_events[0].reason == BackendFallbackReasonName(BackendFallbackReason::TargetMismatch) &&
                  g_events[0].detail.find("the run is bound to cuda device 0") != std::string::npos &&
                  g_events[0].detail.find("the thread's ArrayFire device is cpu device 0") != std::string::npos,
              "it is reported once as target_mismatch, with both devices: " +
                  (g_events.empty() ? std::string("no event") : g_events[0].detail));
        Check(!cyxwiz::CheckNeuralRunTarget(request, "LSTM"), "CheckNeuralRunTarget says the same");
    }
    {
        // A run bound to the device the thread is on: served as before
        const cyxwiz::ScopedNeuralRunTarget run_target(cpu);
        g_events.clear();
        const cyxwiz::ScopedNeuralDispatchObserver observer(&CollectEvent);
        Check(cyxwiz::DispatchNeuralProviderOp(request, "LSTM", run) && executions == 1,
              "a request on the run's device is served");
        Check(g_events.size() == 1 && g_events[0].outcome == NeuralDispatchOutcome::Ran, "and reported as ran");
        // The thread was found on it; a request off the device is still refused
        const auto off_device = cyxwiz::RecurrentProviderRequest(cyxwiz::NeuralOp::LstmForward, cuda, shape);
        Check(!cyxwiz::CheckNeuralRunTarget(off_device, "LSTM"), "a request off the run's device is refused after the "
                                                               "thread was found on it");
        Check(cyxwiz::CheckNeuralRunTarget(request, "LSTM"), "and a request on it is still served");
        {
            const cyxwiz::ScopedNeuralRunTarget inner(cuda);  // nested: the inner one decides, then the outer is back
            Check(!cyxwiz::CheckNeuralRunTarget(request, "Inner"), "a nested target decides inside its scope");
        }
        Check(cyxwiz::CheckNeuralRunTarget(request, "LSTM"), "and the outer target is back after it");
        CheckThreadMovedInsideScope(request);
    }
    Check(!cyxwiz::BoundNeuralRunTarget(bound), "the run target ends with its scope");

    // The trace: a target mismatch is a warning (an Engine fault)
    auto& trace = cyxwiz::TrainingTraceCollector::Instance();
    trace.StartRun("provider-target-mismatch-test");
    cyxwiz::NeuralDispatchEvent mismatch;
    mismatch.op = "lstm_forward";
    mismatch.layer = "LSTM";
    mismatch.device = "cpu";
    mismatch.outcome = NeuralDispatchOutcome::NotServed;
    mismatch.reason = BackendFallbackReasonName(BackendFallbackReason::TargetMismatch);
    mismatch.detail = "Not on the run's device: the run is bound to cuda device 0";
    cyxwiz::RecordNeuralDispatchForActiveTrace(mismatch);
    const auto snapshot = trace.Snapshot();
    trace.FinishRun("completed");
    Check(snapshot.warnings.size() == 1 && snapshot.warnings[0].find("target_mismatch") != std::string::npos,
          "a target mismatch is a trace warning");

    // Policy playback and the stress test: the run's scopes, on the policy's device
    {
        const cyxwiz::rl::PolicyRunScopes scopes(DeviceType::CPU, 0, cyxwiz::ExecutionPolicy::Strict);
        Check(cyxwiz::BoundNeuralRunTarget(bound) && cyxwiz::SameNeuralDeviceTarget(bound, cpu),
              "a policy's run binds its device as the provider target");
        Check(cyxwiz::CurrentNeuralProviderFailurePolicy() == cyxwiz::NeuralProviderFailurePolicy::Fail,
              "under Strict a provider failure stops it");
        trace.StartRun("policy-playback-scopes-test");
        cyxwiz::DispatchNeuralProviderOp(request, "LSTM", run);  // the stub serves it: observed
        const auto played = trace.Snapshot();
        trace.FinishRun("completed");
        Check(played.provider_dispatch_count == 1, "its provider calls reach the trace");
    }
    {
        const cyxwiz::rl::PolicyRunScopes scopes(DeviceType::CPU, 0, cyxwiz::ExecutionPolicy::Compatibility);
        Check(cyxwiz::CurrentNeuralProviderFailurePolicy() == cyxwiz::NeuralProviderFailurePolicy::FallBack,
              "under Compatibility it falls back");
    }
    {
        // A training run's preview plays with no observer: its calls never
        // reach the trace the running training records
        const cyxwiz::rl::PolicyRunScopes scopes(DeviceType::CPU, 0, cyxwiz::ExecutionPolicy::Compatibility, nullptr);
        trace.StartRun("policy-preview-scopes-test");
        const bool ran = cyxwiz::DispatchNeuralProviderOp(request, "LSTM", run);
        const auto previewed = trace.Snapshot();
        trace.FinishRun("completed");
        Check(ran && previewed.provider_dispatch_count == 0,
              "a preview's provider calls are not booked into the running training's trace");
    }
    Check(!cyxwiz::BoundNeuralRunTarget(bound) &&
              cyxwiz::CurrentNeuralProviderFailurePolicy() == cyxwiz::NeuralProviderFailurePolicy::FallBack,
          "the policy's scopes end with it");
    cyxwiz::NeuralProviderRegistry::Instance().UnregisterForTesting("cyxwiz.test-cpu-stub");

    // Compile asks the providers about the selected route, not about this
    // thread's ArrayFire device
    cyxwiz::SetPendingExecutionDeviceSelection(DeviceType::CUDA, 0);
    const cyxwiz::NeuralDeviceTarget compile_target = cyxwiz::RequestedRouteNeuralTarget();
    cyxwiz::ClearPendingExecutionDeviceSelection();
    Check(cyxwiz::SameNeuralDeviceTarget(compile_target, cuda),
          "Compile's provider target is the route chosen in Preferences > Devices");
    TestCompileTargetNeverEnumerates();
    TestStartupDeviceReorder();
    TestDeviceInventoryForDisplay();
    TestCpuRecoveryNeedsItsOwnQualification();
}

// The Adam part of an RL run's compute path once the joint step failed on
// its provider (AdamPart, the latched branch): the optimizers step per
// tensor from then on, so the part is ArrayFire with provider_latched and the
// failure, even though the provider ran the step before.
void TestAdamPartLatched() {
    using cyxwiz::DeviceType;
    RegisterStub(StubMode::Serve);
    cyxwiz::NeuralOpRequest request;
    request.target = {DeviceType::CPU, 0};
    request.op = cyxwiz::NeuralOp::AdamStep;
    request.dtype = cyxwiz::DataType::Float32;
    const auto step = [](bool ok) {
        return [ok](cyxwiz::INeuralNetworkProvider&) {
            cyxwiz::NeuralOpStatus status;
            status.ok = ok;
            if (!ok) status.detail = "the joint step failed on purpose";
            return status;
        };
    };
    const cyxwiz::NeuralDispatchTally tally;
    const bool ran = cyxwiz::DispatchNeuralProviderOp(request, "Adam", step(true));
    const bool failed = !cyxwiz::DispatchNeuralProviderOp(request, "Adam", step(false));
    const auto* entry = tally.Find("Adam", cyxwiz::NeuralOp::AdamStep, DeviceType::CPU);
    Check(ran && failed && entry && entry->ran == 1 && entry->failed == 1,
          "the joint Adam step ran on the provider once, then failed on it");
    cyxwiz::AdamRoute adam;
    adam.together = false;  // what the learner sets after the failure
    adam.why = "the joint step failed";
    const auto part = cyxwiz::AdamPart(tally, DeviceType::CPU, adam);
    Check(part && part->what == "Adam" && part->provider_id.empty() && !part->mixed &&
              part->reason == cyxwiz::BackendFallbackReasonName(cyxwiz::BackendFallbackReason::ProviderLatched) &&
              part->detail.find("the joint step failed on purpose") != std::string::npos &&
              part->detail.find("turned off for this run after a provider failure") != std::string::npos,
          "the part is ArrayFire, provider_latched, with the failure: " +
              (part ? part->reason + " / " + part->detail : std::string("no part")));
    // Refused before any failure (no failed call): per tensor with why, not latched
    const cyxwiz::NeuralDispatchTally refused_tally;
    (void)cyxwiz::DispatchNeuralProviderOp(request, "Adam", step(true));
    adam.why = "the optimizers' hyperparameters differ";
    const auto refused = cyxwiz::AdamPart(refused_tally, DeviceType::CPU, adam);
    Check(refused && refused->provider_id.empty() && refused->reason.empty() && refused->detail == adam.why,
          "without a failure the part is per tensor with why, not latched");
    // A model graph's run: the same latched part once the provider was asked
    // (GraphAdamPart); a step refused before any provider call (more tensors
    // than one launch takes) is outside the joint family: idle, with why
    const auto graph_latched = cyxwiz::GraphAdamPart(tally, DeviceType::CPU, adam);
    Check(graph_latched && !graph_latched->idle && graph_latched->provider_id.empty() &&
              graph_latched->reason == cyxwiz::BackendFallbackReasonName(cyxwiz::BackendFallbackReason::ProviderLatched),
          "a graph's joint step that failed on its provider is latched, not idle");
    const cyxwiz::NeuralDispatchTally never_asked;
    adam.why = "more than 32 tensors";
    const auto outside = cyxwiz::GraphAdamPart(never_asked, DeviceType::CPU, adam);
    Check(outside && outside->idle && outside->family == "joint_adam" &&
              outside->detail.find("more than 32 tensors") != std::string::npos,
          "a graph's step refused before any provider call is idle with why: " +
              (outside ? outside->detail : std::string("no part")));
    Check(!cyxwiz::GraphAdamPart(never_asked, DeviceType::CPU, cyxwiz::AdamRoute{}),
          "a graph's joint step still on and never asked has no part yet");
    cyxwiz::NeuralProviderRegistry::Instance().UnregisterForTesting("cyxwiz.test-cpu-stub");
}

void TestTrace() {
    auto& trace = cyxwiz::TrainingTraceCollector::Instance();
    trace.StartRun("provider-route-test");
    cyxwiz::NeuralDispatchEvent event;
    event.provider_id = "cyxwiz.test-cpu-stub";
    event.op = "lstm_forward";
    event.layer = "LSTM";
    event.device = "cpu";
    event.outcome = cyxwiz::NeuralDispatchOutcome::Ran;
    cyxwiz::RecordNeuralDispatchForActiveTrace(event);
    cyxwiz::RecordNeuralDispatchForActiveTrace(event);
    event.outcome = cyxwiz::NeuralDispatchOutcome::Declined;
    event.reason = "unsupported";
    event.detail = "a shorter last batch";
    cyxwiz::RecordNeuralDispatchForActiveTrace(event);
    cyxwiz::RecordNeuralDispatchForActiveTrace(event);
    const auto summary = trace.Snapshot();
    trace.FinishRun("completed");
    Check(summary.provider_dispatch_count == 4 && summary.provider_groups.size() == 2,
          "the trace groups the dispatches by provider, op and outcome");
    size_t ran = 0;
    for (const auto& group : summary.provider_groups)
        if (group.reason == "ran") ran = group.event_count;
    Check(ran == 2, "two runs counted in one group");
    size_t warnings = 0;
    for (const auto& warning : summary.warnings)
        if (warning.find("a shorter last batch") != std::string::npos) ++warnings;
    Check(warnings == 1, "a declined group is warned about once");
    // A finished run keeps its id; a later dispatch (a Run Test) is not its.
    cyxwiz::RecordNeuralDispatchForActiveTrace(event);
    Check(trace.Snapshot().provider_dispatch_count == 4, "a finished run takes no more dispatches");

    // An op no provider serves: in the trace, and no false alarm.
    //  - a provider that is missing and can be supplied: one "ok" event with
    //    the reason and what to do, no warning;
    //  - nothing offered for the op on the device (the CPU): counted only.
    // Neither counts as a dispatch a provider answered.
    trace.StartRun("provider-not-served-test");
    cyxwiz::NeuralDispatchEvent missing;
    missing.op = "ppo_sample";
    missing.layer = "PPO";
    missing.device = "cuda";
    missing.outcome = cyxwiz::NeuralDispatchOutcome::NotServed;
    missing.reason = cyxwiz::BackendFallbackReasonName(cyxwiz::BackendFallbackReason::ProviderNotInstalled);
    missing.detail = "NVIDIA provider not installed. Install the CUDA GPU pack.";
    cyxwiz::RecordNeuralDispatchForActiveTrace(missing);
    cyxwiz::RecordNeuralDispatchForActiveTrace(missing);  // a second thread of the run reporting it
    cyxwiz::NeuralDispatchEvent designed = missing;
    designed.op = "lstm_forward";
    designed.layer = "LSTM";
    designed.device = "cpu";
    designed.reason = cyxwiz::BackendFallbackReasonName(cyxwiz::BackendFallbackReason::ProviderNotOffered);
    designed.detail = "No provider is offered for this on the CPU";
    cyxwiz::RecordNeuralDispatchForActiveTrace(designed);
    const auto not_served = trace.Snapshot();
    trace.FinishRun("completed");
    Check(not_served.provider_dispatch_count == 0, "an unserved op is no dispatch a provider answered");
    size_t groups = 0;
    for (const auto& group : not_served.provider_groups)
        if (group.reason == "not_served" && group.category == "no provider") ++groups;
    Check(groups == 2 && not_served.provider_groups.size() == 2, "each unserved op is a group of the trace");
    Check(not_served.warnings.empty(), "an unserved op is not a warning: " +
                                           (not_served.warnings.empty() ? std::string() : not_served.warnings.front()));
    size_t said = 0, said_designed = 0;
    for (const auto& e : not_served.recent_events) {
        if (e.stage != "NeuralProvider.NotServed") continue;
        if (e.message.find("Install the CUDA GPU pack.") != std::string::npos && e.status == "ok") ++said;
        if (e.message.find("lstm_forward") != std::string::npos) ++said_designed;
    }
    Check(said == 1, "a missing provider is said once in the run's events, with what to do");
    Check(said_designed == 0, "the designed ArrayFire path of the CPU is not an event");
}

// ---- The compute path standard: expected path, Strict + path, the record ----

cyxwiz::ExecutionDeviceContext DeviceContext(const std::string& backend, cyxwiz::ExecutionPolicy policy) {
    cyxwiz::ExecutionDeviceContext context = CpuContext();
    context.requested_backend = backend;
    context.effective_backend = backend;
    context.physical_fingerprint = "pci:test:0000:01:00.0";
    context.execution_policy = policy;
    return context;
}

bool Contains(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

// A model graph's plan against the registry of record. With the providers
// turned off, a CUDA run is refused before it starts under Strict + path,
// naming the family, the expected path, the reason (provider_disabled) and
// what to do; the same run starts under Strict and under Compatibility, with
// the deviation in its record. Plan level: no CUDA device is needed.
void TestStrictPathPlan() {
    using cyxwiz::ExecutionPolicy;
    const auto config = LstmConfig();
    cyxwiz::SetNeuralProvidersDisabledForTesting(true);

    auto plan = cyxwiz::BuildExecutionPlacementPlan(config, DeviceContext("arrayfire_cuda", ExecutionPolicy::StrictPath));
    const auto* entry = LstmEntry(plan);
    Check(entry && entry->compute_family == "recurrent" && entry->expected_path == "cyxwiz.nvidia-cublas-cell" &&
              entry->expected_path_status == "shipped" && entry->planned_path == "arrayfire" &&
              entry->path_reason == "provider_disabled",
          "an LSTM on CUDA expects the NVIDIA provider; with providers off it is planned on ArrayFire, reason "
          "provider_disabled: " + (entry ? entry->path_reason : std::string("no entry")));
    const std::string refusal = plan.StrictBlockerSummary();
    Check(!plan.IsStrictlyExecutable(), "Strict + path refuses a CUDA run whose provider is turned off");
    // Plain words for the person: the part, the path it should take, where it
    // would run, why and what to do. No family name, provider id or reason code.
    // The graph's plain Adam is a provider part too (the joint Adam step)
    Check(refusal == "The recurrent layer LSTM and the Adam step should run on the NVIDIA provider on CUDA, but would "
                     "run on ArrayFire: Neural providers turned off. Unset CYXWIZ_DISABLE_NEURAL_PROVIDERS and start "
                     "again to use them.",
          "the refusal in plain words: " + refusal);
    // The ids and the reason code are beside it, for the log
    Check(plan.StrictBlockerCodeSummary() ==
              "LSTM family=recurrent expected=cyxwiz.nvidia-cublas-cell planned=arrayfire reason=provider_disabled; "
              "optimizer_update family=joint_adam expected=cyxwiz.nvidia-cublas-cell planned=arrayfire "
              "reason=provider_disabled",
          "the refusal's codes: " + plan.StrictBlockerCodeSummary());
    Check(entry && entry->physical_device == "pci:test:0000:01:00.0" && entry->runtime_device == "cuda:0",
          "the entry carries the physical and the runtime-local device identity: " +
              (entry ? entry->runtime_device : std::string()));

    plan = cyxwiz::BuildExecutionPlacementPlan(config, DeviceContext("arrayfire_cuda", ExecutionPolicy::Strict));
    entry = LstmEntry(plan);
    Check(plan.IsStrictlyExecutable(), "the same run starts under Strict: " + plan.StrictBlockerSummary());
    Check(entry && entry->path_reason == "provider_disabled", "and its plan still says why it is off the expected path");
    plan = cyxwiz::BuildExecutionPlacementPlan(config, DeviceContext("arrayfire_cuda", ExecutionPolicy::Compatibility));
    Check(plan.IsStrictlyExecutable() && plan.IsExecutable(), "and under Compatibility");

    // The record of that Strict run: expected, planned, and (nothing dispatched) what ran
    {
        const auto context = DeviceContext("arrayfire_cuda", ExecutionPolicy::Strict);
        const auto strict_plan = cyxwiz::BuildExecutionPlacementPlan(config, context);
        const auto record = cyxwiz::JoinComputePathRecord(strict_plan, {}, context, true);
        const auto row = std::find_if(record.rows.begin(), record.rows.end(),
                                      [](const cyxwiz::ComputePathRecordRow& r) { return r.family == "recurrent"; });
        Check(row != record.rows.end() && row->expected == "cyxwiz.nvidia-cublas-cell" && row->planned == "arrayfire" &&
                  row->ran == "arrayfire" && row->deviation && row->required && row->reason == "provider_disabled",
              "the record says what was expected, planned and ran, with the reason");
        Check(record.Deviations() == 2 && record.OffExpectedPath() && record.requested_device == "cuda:0" &&
                  record.policy == "strict",
              "two deviations (the LSTM, the Adam step), judged against the requested device, and worth a warning");
        // The Adam step is named "Adam", as in a learner's record, not by its plan entry
        const std::string line = cyxwiz::ComputePathRecordLine(record);
        Check(line == "Compute path off the expected path on CUDA (2 of 2 provider parts): LSTM, Adam: expected the "
                      "NVIDIA provider, planned ArrayFire, ran ArrayFire: Neural providers turned off. Unset "
                      "CYXWIZ_DISABLE_NEURAL_PROVIDERS and start again to use them.",
              "the outcome line says so in plain words: " + line);
        const std::string off = "expected cyxwiz.nvidia-cublas-cell, planned ArrayFire, ran ArrayFire: provider_disabled: "
                                "Neural providers turned off. Unset CYXWIZ_DISABLE_NEURAL_PROVIDERS and start again to use them.";
        Check(cyxwiz::ComputePathRecordDeviationCodes(record) == "LSTM: " + off + "; Adam: " + off,
              "and its ids and code are in the record's row text: " + cyxwiz::ComputePathRecordDeviationCodes(record));
        // The ArrayFire-only families are in the record too, as expected
        const auto loss = std::find_if(record.rows.begin(), record.rows.end(),
                                       [](const cyxwiz::ComputePathRecordRow& r) { return r.family == "loss"; });
        Check(loss != record.rows.end() && loss->expected == "arrayfire" && loss->ran == "arrayfire" && !loss->deviation,
              "the loss is expected on ArrayFire and runs there");
    }

    // Where no shipped provider is expected, Strict + path adds nothing: the
    // CPU (no provider by design) and OpenCL (its provider is experimental)
    plan = cyxwiz::BuildExecutionPlacementPlan(config, DeviceContext("arrayfire_cpu", ExecutionPolicy::StrictPath));
    entry = LstmEntry(plan);
    Check(plan.IsStrictlyExecutable() && entry && entry->expected_path == "arrayfire" && entry->path_reason.empty(),
          "on the CPU ArrayFire is the expected path: " + plan.StrictBlockerSummary());
    plan = cyxwiz::BuildExecutionPlacementPlan(config, DeviceContext("arrayfire_opencl", ExecutionPolicy::StrictPath));
    entry = LstmEntry(plan);
    Check(plan.IsStrictlyExecutable() && entry && entry->expected_path == "cyxwiz.opencl-cell" &&
              entry->expected_path_status == "experimental" && entry->path_reason == "provider_disabled",
          "an experimental provider is shown, never required: " + plan.StrictBlockerSummary());

    // A part off an experimental provider's path is in the record, as
    // information: no released package carries that provider
    {
        const auto context = DeviceContext("arrayfire_opencl", ExecutionPolicy::Compatibility);
        const auto record = cyxwiz::JoinComputePathRecord(cyxwiz::BuildExecutionPlacementPlan(config, context), {},
                                                          context, true);
        const std::string line = cyxwiz::ComputePathRecordLine(record);
        Check(record.Deviations() == 2 && !record.OffExpectedPath() && cyxwiz::ComputePathRecordViolations(record).empty() &&
                  Contains(line, "without its experimental provider") && Contains(line, "(experimental)"),
              "an unused experimental provider is said, without a warning: " + line);
        auto active = record;
        auto part = std::find_if(active.rows.begin(), active.rows.end(), [](const auto& row) { return row.deviation; });
        Check(part != active.rows.end(), "expected an experimental provider part");
        part->ran = part->expected;
        part->counted = true;
        part->ran_count = 48;
        part->reason.clear();
        part->detail.clear();
        const auto actual = cyxwiz::ComputePathRecordLine(active);
        Check(!Contains(actual, "without its experimental provider") && Contains(actual, "48 provider calls") &&
                  !active.OffExpectedPath(), "a plan difference must not hide actual provider use: " + actual);
    }

    // A CUDA request that recovered on the CPU is still judged as a CUDA run
    {
        auto context = DeviceContext("arrayfire_cuda", ExecutionPolicy::Compatibility);
        context.effective_backend = "arrayfire_cpu";
        context.selection_fallback_applied = true;
        context.selection_fallback_cause = cyxwiz::SelectionFallbackCause::NotVerified;
        context.selection_fallback_reason = "This route has no retained qualification evidence";
        context.error = "Requested selection failed at stage=execution_validation error=0 (This route has no retained "
                        "qualification evidence); ArrayFire CPU preflight succeeded";
        plan = cyxwiz::BuildExecutionPlacementPlan(config, context);
        entry = LstmEntry(plan);
        Check(entry && entry->expected_path == "cyxwiz.nvidia-cublas-cell" && entry->planned_path == "arrayfire" &&
                  entry->path_reason == "backend_unavailable" &&
                  entry->path_detail == "The run moved from CUDA to the CPU.",
              "a run that fell back to the CPU cannot pass by meeting the CPU's expectations: " +
                  (entry ? entry->path_reason + " " + entry->path_detail : std::string()));
        auto record = cyxwiz::JoinComputePathRecord(plan, {}, context, true);
        Check(record.requested_device == "cuda:0" && record.runtime_device == "cpu:0" && record.Deviations() == 2,
              "its record is judged against cuda and says it ran on the cpu");
        // Its line is about the device, with what to do, and lists no part:
        // every part is where it is because of the device
        std::string line = cyxwiz::ComputePathRecordLine(record);
        Check(line == "The run was set for CUDA and ran on the CPU: CUDA is not verified on this PC. Verify it in "
                      "Preferences > Devices to train on it. 2 of its 2 provider parts are off the path expected "
                      "on CUDA.",
              "a run that moved to the CPU says why and what to do: " + line);
        Check(!Contains(line, "expected the") && !Contains(line, "stage=") && !Contains(line, "error=") &&
                  !Contains(line, "retained qualification"),
              "no part by part list and no selection error text in it: " + line);
        Check(cyxwiz::ComputePathRecordJson(record).value("device_fallback", std::string()) == record.device_fallback &&
                  !record.device_fallback.empty(),
              "the record keeps the sentence as data");
        // Each cause has its own words; none carries a stage name or a code
        const auto words = [&context](cyxwiz::SelectionFallbackCause cause, const std::string& reason) {
            context.selection_fallback_cause = cause;
            context.selection_fallback_reason = reason;
            return cyxwiz::SelectionFallbackWords(context);
        };
        const std::string head = "The run was set for CUDA and ran on the CPU: ";
        std::string said = words(cyxwiz::SelectionFallbackCause::VerificationNotValid, "Evidence is for another driver");
        Check(said == head + "CUDA has no valid verification on this PC. Preferences > Devices shows why; verify it "
                             "again there.",
              "a verification that failed or is for another driver or runtime: " + said);
        // The model cannot run there: the reason is the sentence, with its own remedy, and nothing about verifying
        said = words(cyxwiz::SelectionFallbackCause::ModelUnsupported,
                     "Conv2D cannot run on ArrayFire CUDA here. Install the CUDA GPU pack");
        Check(said == head + "Conv2D cannot run on ArrayFire CUDA here. Install the CUDA GPU pack." &&
                  !Contains(said, "erif"),
              "a model the picked device cannot run says the model's reason: " + said);
        said = words(cyxwiz::SelectionFallbackCause::ModelUnsupported, "");
        Check(said == head + "this model cannot run on CUDA here.", "and has words without a reason: " + said);
        said = words(cyxwiz::SelectionFallbackCause::DeviceNotFound, "Requested route is not present in the current inventory");
        // The selection's own message is two sentences with a backend code: it is not quoted
        Check(said == head + "the device chosen in Preferences > Devices could not be identified on this PC now "
                             "(unplugged, a changed driver, or two devices alike). Open Preferences > Devices and "
                             "choose the device again.",
              "a saved device that is not on this PC: " + said);
        said = words(cyxwiz::SelectionFallbackCause::DidNotStart, "out of device memory");
        Check(said == head + "CUDA did not start (out of device memory). Verify it again in Preferences > Devices to "
                             "see what is wrong.",
              "a verified device that did not start: " + said);
        // ArrayFire's error words end with a full stop or a space
        said = words(cyxwiz::SelectionFallbackCause::DidNotStart, "Failed to load dynamic library. ");
        Check(Contains(said, "CUDA did not start (Failed to load dynamic library). Verify"),
              "a reason's own full stop and spaces stay out of the brackets: " + said);
        said = words(cyxwiz::SelectionFallbackCause::DidNotStart, " . ");
        Check(Contains(said, "CUDA did not start. Verify"), "a reason of nothing but those leaves no brackets: " + said);
        // The model's real reason has its own colon and remedy, and reads as one sentence after the head
        said = words(cyxwiz::SelectionFallbackCause::ModelUnsupported,
                     "Conv2D cannot run on ArrayFire CUDA here: the NVIDIA provider is not installed. Install the CUDA "
                     "GPU pack, or choose ArrayFire OpenCL on this GPU in Preferences > Devices (faster than the CPU)");
        Check(said == head + "Conv2D cannot run on ArrayFire CUDA here: the NVIDIA provider is not installed. Install "
                             "the CUDA GPU pack, or choose ArrayFire OpenCL on this GPU in Preferences > Devices "
                             "(faster than the CPU).",
              "the model's reason as the Engine words it: " + said);
        for (const auto cause :
             {cyxwiz::SelectionFallbackCause::NotVerified, cyxwiz::SelectionFallbackCause::VerificationNotValid,
              cyxwiz::SelectionFallbackCause::ModelUnsupported, cyxwiz::SelectionFallbackCause::DeviceNotFound,
              cyxwiz::SelectionFallbackCause::DidNotStart}) {
            said = words(cause, "its reason");
            Check(!Contains(said, "stage=") && !Contains(said, "error=") && !Contains(said, "preflight"),
                  "no stage name or code in the words of a cause: " + said);
        }
        // A context that names no cause has the selection's own words
        said = words(cyxwiz::SelectionFallbackCause::None, "");
        Check(Contains(said, head + "CUDA could not be used (Requested selection failed at stage=execution_validation"),
              "a fallback without a cause keeps the selection's words: " + said);
        // The record's line follows the cause
        context.selection_fallback_cause = cyxwiz::SelectionFallbackCause::DidNotStart;
        context.selection_fallback_reason = "out of device memory";
        record = cyxwiz::JoinComputePathRecord(cyxwiz::BuildExecutionPlacementPlan(config, context), {}, context, true);
        line = cyxwiz::ComputePathRecordLine(record);
        Check(Contains(line, head + "CUDA did not start (out of device memory). Verify it again in Preferences > "
                                    "Devices to see what is wrong. 2 of its 2 provider parts are off"),
              "the record's line follows it: " + line);
        // One provider part, and none: the count agrees in number, and is left out when nothing is off
        {
            cyxwiz::ComputePathRecord one;
            one.requested_device = "cuda:0";
            one.device_fallback = "It moved.";
            cyxwiz::ComputePathRecordRow row;
            row.what = "LSTM";
            row.expected = "cyxwiz.nvidia-cublas-cell";
            row.ran = "arrayfire";
            row.deviation = true;
            one.rows.push_back(row);
            Check(cyxwiz::ComputePathRecordLine(one) == "It moved. 1 of its 1 provider part is off the path expected on CUDA.",
                  "one provider part off: " + cyxwiz::ComputePathRecordLine(one));
            one.rows.front().deviation = false;
            Check(cyxwiz::ComputePathRecordLine(one) == "It moved.",
                  "no part off its path: the sentence alone: " + cyxwiz::ComputePathRecordLine(one));
        }
        // A fallback within one backend (another device of it) does not read as "from the CPU to the CPU"
        {
            auto same = DeviceContext("arrayfire_cpu", ExecutionPolicy::Compatibility);
            same.selection_fallback_applied = true;
            same.selection_fallback_cause = cyxwiz::SelectionFallbackCause::DeviceNotFound;
            const std::string text = cyxwiz::SelectionFallbackWords(same);
            Check(text.rfind("The run is not on the device that was picked: the device chosen in Preferences", 0) == 0 &&
                      cyxwiz::SelectionFallbackPartWords(same) == "The run is not on the device that was picked.",
                  "another device of the same backend: " + text);
        }
        // A run on the device that was picked has no such sentence
        Check(cyxwiz::SelectionFallbackWords(DeviceContext("arrayfire_cuda", ExecutionPolicy::Compatibility)).empty(),
              "no fallback, no words");
    }
    cyxwiz::SetNeuralProvidersDisabledForTesting(false);
}

// The same for a reinforcement learning run, which now has a placement plan
cyxwiz::RLTrainingConfiguration PpoPlanConfig() {
    cyxwiz::RLTrainingConfiguration c;
    c.algorithm = cyxwiz::RLAlgorithm::PPO;
    c.copies = 8;
    c.observation_size = 17;
    c.policy_outputs = 6;
    c.environment.actions.assign(6, {.low = -1.0f, .high = 1.0f});
    for (auto* layers : {&c.policy_layers, &c.value_layers}) {
        for (int i = 0; i < 2; ++i) {
            cyxwiz::CompiledLayer dense;
            dense.type = gui::NodeType::Dense;
            dense.units = 64;
            layers->push_back(dense);
            cyxwiz::CompiledLayer tanh;
            tanh.type = gui::NodeType::Tanh;
            layers->push_back(tanh);
        }
    }
    return c;
}

// TD3 at HalfCheetah's sizes (17 observations, 6 actions, 400-300 with ReLU,
// batch 256): each critic is 33,152,000 rows x weights per call, above the
// fused networks' size limit on CUDA, so the networks run on ArrayFire by
// design. The registry's expected path stays the NVIDIA provider: the plan
// says ArrayFire with the limit's reason, Strict + path does not refuse it,
// the run's record shows it within the path's design (no deviation) with the
// same words, and Compile's line says them too.
void TestRLSizeLimitPlan() {
    using cyxwiz::ExecutionPolicy;
    cyxwiz::RLTrainingConfiguration td3 = PpoPlanConfig();
    td3.algorithm = cyxwiz::RLAlgorithm::TD3;
    td3.copies = 1;
    td3.td3.batch_size = 256;
    td3.policy_layers.clear();
    for (const int units : {400, 300}) {
        cyxwiz::CompiledLayer dense;
        dense.type = gui::NodeType::Dense;
        dense.units = units;
        td3.policy_layers.push_back(dense);
        cyxwiz::CompiledLayer relu;
        relu.type = gui::NodeType::ReLU;
        td3.policy_layers.push_back(relu);
    }
    td3.q_layers = td3.policy_layers;
    td3.value_layers.clear();
    const auto context = DeviceContext("arrayfire_cuda", ExecutionPolicy::StrictPath);
    const auto plan = cyxwiz::BuildRLExecutionPlacementPlan(td3, context);
    const auto networks = std::find_if(plan.entries.begin(), plan.entries.end(),
                                       [](const cyxwiz::BackendPlacementEntry& e) { return e.node_name == "networks"; });
    // No Verify measure here: the reference figure, said as such
    const std::string words = "critic, twin critic, target critic and twin target critic: 33,152,000 rows x weights "
                              "per call each. The fused small-network kernels are faster up to " +
                              cyxwiz::GroupedWork(cyxwiz::kRlNetworkReferenceWork) +
                              " rows x weights (a reference figure from a GTX 1050 Ti; Verify measures your GPU)";
    Check(networks != plan.entries.end() && networks->compute_family == "fused_mlp" &&
              networks->expected_path == "cyxwiz.nvidia-cublas-cell" && networks->expected_path_status == "shipped" &&
              networks->planned_path == "arrayfire" && networks->path_reason == "dense_chain_above_ceiling" &&
              networks->path_detail == words && !cyxwiz::IsStrictPathBlocker(*networks),
          "TD3 400-300 at 256 on CUDA: the networks planned on ArrayFire above the size limit, no Strict + path "
          "blocker: " + (networks == plan.entries.end() ? std::string("no entry") : networks->path_reason + " / " +
                                                                                          networks->path_detail));
    for (const auto& blocker : plan.strict_blockers)
        Check(!Contains(blocker, "networks"), "the networks are no Strict + path blocker: " + blocker);

    // What the run plans for the same networks (rl_common.cpp, PlanNetworks):
    // the same limit, the same words
    const auto chain = [](std::vector<size_t> widths) {
        cyxwiz::NeuralOpRequest c;
        c.mlp_layers = widths.size() - 1;
        for (size_t l = 0; l < widths.size(); ++l) c.mlp_widths[l] = widths[l];
        return c;
    };
    const cyxwiz::rl::LearnerNetworks learner = cyxwiz::rl::Td3NetworkCalls(1, 256);
    std::vector<cyxwiz::NeuralOpRequest> chains{chain({17, 400, 300, 6}), chain({17, 400, 300, 6})};
    for (int i = 0; i < 4; ++i) chains.push_back(chain({23, 400, 300, 1}));
    cyxwiz::FusedMlp::Plan above;
    Check(cyxwiz::rl::AboveFusedNetworkLimit(
              learner, chains,
              cyxwiz::FusedWorkLimitFor({cyxwiz::DeviceType::CUDA, 0}, cyxwiz::FusedWorkConsumer::RlNetworks), above),
          "the run's planner finds the same networks above the limit");
    const cyxwiz::rl::NetworkRoute route =
        cyxwiz::rl::ArrayFireNetworkRoute(above.refusal, cyxwiz::rl::NetworksNamed(learner, above.refused));
    Check(route.detail == words && route.reason == "dense_chain_above_ceiling" && !route.not_a_chain &&
              route.missing_provider.empty() && route.text == "ArrayFire operations (" + words + ")",
          "the run's route says it in the same words: " + route.text);

    // The record of a run that ran so: the networks on ArrayFire by design, Adam on the provider
    cyxwiz::ComputePathPart adam;
    adam.what = "Adam";
    adam.family = "joint_adam";
    adam.provider_id = "cyxwiz.nvidia-cublas-cell";
    adam.ran = 4000;
    cyxwiz::ExecutionPlacementPlan ran_plan = plan;
    for (auto& entry : ran_plan.entries)  // as where the provider serves the Adam step
        if (entry.node_name == "Adam") cyxwiz::StampComputePath(entry, cyxwiz::GpuOperationFamily::JointAdam,
                                                                cyxwiz::DeviceType::CUDA, adam.provider_id);
    const auto record =
        cyxwiz::JoinComputePathRecord(ran_plan, {cyxwiz::rl::NetworksPart(route), adam}, context, true);
    const auto row = std::find_if(record.rows.begin(), record.rows.end(),
                                  [](const cyxwiz::ComputePathRecordRow& r) { return r.what == "networks"; });
    Check(row != record.rows.end() && row->size_limited && !row->deviation && row->required && row->ran == "arrayfire" &&
              row->reason == "dense_chain_above_ceiling" && row->detail == words,
          "the record: the networks on ArrayFire above the limit, by design and with why: " +
              (row == record.rows.end() ? std::string("no row") : cyxwiz::ComputePathRecordRowText(*row)));
    Check(!record.OffExpectedPath() && cyxwiz::ComputePathRecordViolations(record).empty(),
          "a Strict + path run above the limit keeps to its expected path at its end: " +
              cyxwiz::ComputePathRecordLine(record));
    const std::string line = cyxwiz::ComputePathRecordLine(record);
    Check(line == "Compute path as expected on CUDA: networks on ArrayFire; Adam on the NVIDIA provider. ArrayFire by "
                  "design for networks: " + words + ".",
          "the record's line says the networks are above the limit, not failed: " + line);
    Check(cyxwiz::ComputePathRecordRowText(*row) ==
              "networks: expected cyxwiz.nvidia-cublas-cell, planned ArrayFire, ran ArrayFire (0 provider calls): "
              "dense_chain_above_ceiling: " + words,
          "the row's text with its code: " + cyxwiz::ComputePathRecordRowText(*row));
    bool marked = false;
    const nlohmann::json record_data = cyxwiz::ComputePathRecordJson(record);
    for (const auto& data : record_data["parts"])
        marked |= data["what"] == "networks" && data["size_limited"] == true && data["deviation"] == false;
    Check(marked, "the record's data marks the part");

    // Compile's forecast says the same (its note's wording: test_rl_graph_compile)
    const auto forecast = cyxwiz::ForecastRLNetworks(td3, cyxwiz::DeviceType::CUDA, 0);
    Check(forecast.above_limit && !forecast.fused && forecast.why == words,
          "Compile's forecast names the same networks and size: " + forecast.why);
}

void TestRLPlan() {
    using cyxwiz::ExecutionPolicy;
    const auto config = PpoPlanConfig();
    const auto part = [](const cyxwiz::ExecutionPlacementPlan& plan, const std::string& name) {
        const auto it = std::find_if(plan.entries.begin(), plan.entries.end(),
                                     [&name](const cyxwiz::BackendPlacementEntry& e) { return e.node_name == name; });
        return it == plan.entries.end() ? nullptr : &*it;
    };
    cyxwiz::SetNeuralProvidersDisabledForTesting(true);
    auto plan = cyxwiz::BuildRLExecutionPlacementPlan(config, DeviceContext("arrayfire_cuda", ExecutionPolicy::StrictPath));
    const char* names[] = {"networks", "Adam", "PPO sample", "PPO loss", "PPO GAE"};
    const char* families[] = {"fused_mlp", "joint_adam", "ppo_sample", "ppo_loss", "ppo_gae"};
    for (int i = 0; i < 5; ++i) {
        const auto* entry = part(plan, names[i]);
        Check(entry && entry->compute_family == families[i] && entry->expected_path == "cyxwiz.nvidia-cublas-cell" &&
                  entry->planned_path == "arrayfire" && entry->path_reason == "provider_disabled",
              std::string("the PPO plan has ") + names[i] + " with its family, expected path and reason");
    }
    Check(part(plan, "environment") != nullptr &&
              part(plan, "environment")->status == cyxwiz::ExecutionPlacementStatus::DeclaredHostBoundary,
          "the environment is a declared host boundary");
    Check(!plan.fingerprint.empty() && !plan.summary.empty(), "the RL plan has a fingerprint and a summary");
    Check(plan.strict_blockers.size() == 5 &&
              plan.strict_blockers[0] == "The networks should run on the NVIDIA provider on CUDA, but would run on "
                                         "ArrayFire: Neural providers turned off. Unset CYXWIZ_DISABLE_NEURAL_PROVIDERS and start again to use them." &&
              Contains(plan.strict_blockers[1], "The Adam step should run on the NVIDIA provider on CUDA") &&
              Contains(plan.strict_blockers[2], "PPO's sampling should run on") &&
              Contains(plan.strict_blockers[3], "PPO's loss should run on") &&
              Contains(plan.strict_blockers[4], "PPO's advantages (GAE) should run on"),
          "Strict + path refuses the PPO run on CUDA with providers off, part by part, in plain words: " +
              plan.StrictBlockerSummary());
    // The refusal says the five parts that share one cause in one sentence;
    // strict_blockers keeps one entry per part (above)
    Check(plan.StrictBlockerSummary() ==
              "The networks, the Adam step, PPO's sampling, PPO's loss and PPO's advantages (GAE) should run on the "
              "NVIDIA provider on CUDA, but would run on ArrayFire: Neural providers turned off. Unset "
              "CYXWIZ_DISABLE_NEURAL_PROVIDERS and start again to use them.",
          "one sentence for the parts that share a cause: " + plan.StrictBlockerSummary());
    Check(!Contains(plan.StrictBlockerSummary(), "fused_mlp") && !Contains(plan.StrictBlockerSummary(), "provider_disabled") &&
              !Contains(plan.StrictBlockerSummary(), "cyxwiz."),
          "no family name, reason code or provider id in the refusal");
    Check(Contains(plan.StrictBlockerCodeSummary(), "networks family=fused_mlp expected=cyxwiz.nvidia-cublas-cell") &&
              Contains(plan.StrictBlockerCodeSummary(), "reason=provider_disabled"),
          "they are in its codes: " + plan.StrictBlockerCodeSummary());
    plan = cyxwiz::BuildRLExecutionPlacementPlan(config, DeviceContext("arrayfire_cuda", ExecutionPolicy::Strict));
    Check(plan.IsStrictlyExecutable(), "the same PPO run starts under Strict: " + plan.StrictBlockerSummary());
    {
        // Its record's line names the five parts once: they left their path the same way
        const auto context = DeviceContext("arrayfire_cuda", ExecutionPolicy::Strict);
        const std::string line = cyxwiz::ComputePathRecordLine(cyxwiz::JoinComputePathRecord(plan, {}, context, true));
        Check(line == "Compute path off the expected path on CUDA (5 of 5 provider parts): networks, Adam, PPO sample, "
                      "PPO loss, PPO GAE: expected the NVIDIA provider, planned ArrayFire, ran ArrayFire: Neural providers turned off. Unset CYXWIZ_DISABLE_NEURAL_PROVIDERS and start again to use them.",
              "parts off their path for one reason share one entry of the line: " + line);
    }
    plan = cyxwiz::BuildRLExecutionPlacementPlan(config, DeviceContext("arrayfire_cpu", ExecutionPolicy::StrictPath));
    Check(plan.IsStrictlyExecutable() && part(plan, "networks") && part(plan, "networks")->expected_path == "arrayfire",
          "on the CPU the PPO run's expected path is ArrayFire");
    // On OpenCL the networks expect the OpenCL provider, an experimental path:
    // with providers off they run on ArrayFire, and Strict + path still starts.
    plan = cyxwiz::BuildRLExecutionPlacementPlan(config, DeviceContext("arrayfire_opencl", ExecutionPolicy::StrictPath));
    Check(plan.IsStrictlyExecutable() && part(plan, "networks") &&
              part(plan, "networks")->expected_path_status == "experimental" &&
              part(plan, "networks")->expected_path == "cyxwiz.opencl-cell" &&
              part(plan, "networks")->planned_path == "arrayfire" &&
              part(plan, "networks")->path_reason == "provider_disabled",
          "on OpenCL the networks expect the experimental OpenCL provider; off, they run on ArrayFire and the run starts");

    // Networks that are not a chain of Dense layers and fused activations
    // (here a Layer Norm) are outside the fused family: a model's Dense
    // layers, whose CUDA path (the NVIDIA provider's fused chains) is
    // experimental, so they run on ArrayFire with why, and the run starts.
    // The other parts are still judged.
    {
        auto with_norm = config;
        cyxwiz::CompiledLayer norm;
        norm.type = gui::NodeType::LayerNorm;
        with_norm.policy_layers.insert(with_norm.policy_layers.begin() + 2, norm);
        plan = cyxwiz::BuildRLExecutionPlacementPlan(with_norm, DeviceContext("arrayfire_cuda", ExecutionPolicy::StrictPath));
        const auto* networks = part(plan, "networks");
        Check(networks && networks->compute_family == "dense_matmul" &&
                  networks->expected_path == "cyxwiz.nvidia-cublas-cell" &&
                  networks->expected_path_status == "experimental" && networks->planned_path == "arrayfire" &&
                  networks->path_reason.empty() &&
                  networks->path_detail == "a network is not a chain of Dense layers and fused activations" &&
                  !cyxwiz::IsStrictPathBlocker(*networks),
              "networks that are not a fusable chain are a model's Dense layers: experimental, ArrayFire with why, no blocker");
        Check(plan.strict_blockers.size() == 4, "the other four parts are still refused with providers off");
        // What the run reports for them carries the same family, so the record does not call it a deviation
        cyxwiz::FusedMlp::Refusal not_fusable;
        not_fusable.text = "LayerNorm is not a Dense layer or a fused activation";
        const cyxwiz::rl::NetworkRoute route = cyxwiz::rl::ArrayFireNetworkRoute(not_fusable, "policy network");
        const cyxwiz::ComputePathPart ran = cyxwiz::rl::NetworksPart(route);
        const auto context = DeviceContext("arrayfire_cuda", ExecutionPolicy::Strict);
        const auto record = cyxwiz::JoinComputePathRecord(
            cyxwiz::BuildRLExecutionPlacementPlan(with_norm, context), {ran}, context, true);
        const auto row = std::find_if(record.rows.begin(), record.rows.end(),
                                      [](const cyxwiz::ComputePathRecordRow& r) { return r.what == "networks"; });
        Check(route.not_a_chain && ran.family == "dense_matmul" && row != record.rows.end() && row->deviation &&
                  !row->required && row->ran == "arrayfire" && row->expected == "cyxwiz.nvidia-cublas-cell" &&
                  !row->detail.empty(),
              std::string("and the run's record agrees: an experimental path not taken, with why, never required: ") +
                  (row == record.rows.end() ? std::string("no networks row")
                                            : row->ran + " / " + row->expected + " / " + row->detail +
                                                  (row->deviation ? " / deviation" : "") +
                                                  (row->required ? " / required" : "")));
        // A real chain the provider is missing for stays the fused family's, off its path
        cyxwiz::FusedMlp::Refusal missing;
        missing.no_provider = true;
        missing.reason = "provider_disabled";
        Check(!cyxwiz::rl::ArrayFireNetworkRoute(missing).not_a_chain &&
                  cyxwiz::rl::NetworksPart(cyxwiz::rl::ArrayFireNetworkRoute(missing)).family == "fused_mlp",
              "a chain whose provider is missing is still the fused family's");
    }

    // The joint Adam step is planned with the count the trainers check their
    // own step against (rl/joint_adam_steps.h). SAC's critics step holds the
    // entropy weight when it is learned: with seven hidden Dense layers a
    // Q network has 16 tensors, so the step is 33 with it (over the
    // provider's 32) and 32 without.
    {
        auto sac = config;
        sac.algorithm = cyxwiz::RLAlgorithm::SAC;
        sac.q_layers.clear();
        for (int i = 0; i < 7; ++i) {
            cyxwiz::CompiledLayer dense;
            dense.type = gui::NodeType::Dense;
            dense.units = 64;
            sac.q_layers.push_back(dense);
            cyxwiz::CompiledLayer relu;
            relu.type = gui::NodeType::ReLU;
            sac.q_layers.push_back(relu);
        }
        sac.sac.ent_coef_auto = true;
        Check(cyxwiz::rl_placement_detail::JointAdamTensors(sac) == 33, "SAC's critics step counts the entropy weight: 33");
        sac.sac.ent_coef_auto = false;
        Check(cyxwiz::rl_placement_detail::JointAdamTensors(sac) == 32, "and 32 without it");
        Check(cyxwiz::rl::SacCriticsAdamTensors(16, true) == 33 && cyxwiz::rl::Td3CriticsAdamTensors(16) == 32 &&
                  cyxwiz::rl::DqnAdamTensors(16) == 16 && cyxwiz::rl::ActorAdamTensors(6) == 6 &&
                  cyxwiz::rl::PpoAdamTensors(6, 6, true) == 13 && cyxwiz::rl::PpoAdamTensors(6, 6, false) == 12,
              "the joint step of each learner");
        auto td3 = sac;
        td3.algorithm = cyxwiz::RLAlgorithm::TD3;
        auto dqn = sac;
        dqn.algorithm = cyxwiz::RLAlgorithm::DQN;
        Check(cyxwiz::rl_placement_detail::JointAdamTensors(td3) == 32 &&
                  cyxwiz::rl_placement_detail::JointAdamTensors(dqn) == 16 &&
                  cyxwiz::rl_placement_detail::JointAdamTensors(config) == 13,
              "TD3's critics, DQN's network, PPO's policy, value and log std");
    }

    // An off-policy learner: networks and Adam, and its replay buffer
    auto sac = config;
    sac.algorithm = cyxwiz::RLAlgorithm::SAC;
    sac.q_layers = sac.value_layers;
    plan = cyxwiz::BuildRLExecutionPlacementPlan(sac, DeviceContext("arrayfire_cuda", ExecutionPolicy::StrictPath));
    Check(plan.strict_blockers.size() == 2 && part(plan, "replay buffer") && !part(plan, "PPO loss"),
          "a SAC plan has its networks, its Adam step and its replay buffer: " + plan.StrictBlockerSummary());
    cyxwiz::SetNeuralProvidersDisabledForTesting(false);
    TestRLSizeLimitPlan();
}

// The mid-run decline rule: a provider that declines a request does not stop
// a Strict (or Strict + path) run; the decline is counted, the record marks
// the part a deviation, and a gate or a test fails on it at the end.
void TestMidRunDecline() {
    const cyxwiz::NeuralDeviceTarget cpu{cyxwiz::DeviceType::CPU, 0};
    auto stub = RegisterStub(StubMode::DeclineBackward);
    const cyxwiz::ScopedNeuralProviderFailurePolicy strict(cyxwiz::NeuralProviderFailurePolicy::Fail);
    const cyxwiz::NeuralDispatchTally tally;
    const auto forward = cyxwiz::RecurrentProviderRequest(cyxwiz::NeuralOp::LstmForward, cpu,
                                                          {kBatch, kSeq, kInput, kHidden, 1});
    const auto backward = cyxwiz::RecurrentProviderRequest(cyxwiz::NeuralOp::LstmBackward, cpu,
                                                           {kBatch, kSeq, kInput, kHidden, 1});
    const auto ok = [](cyxwiz::INeuralNetworkProvider&) {
        cyxwiz::NeuralOpStatus status;
        status.ok = true;
        return status;
    };
    bool threw = false;
    int ran = 0, declined = 0;
    try {
        for (int batch = 0; batch < 3; ++batch) {
            ran += cyxwiz::DispatchNeuralProviderOp(forward, "LSTM", ok) ? 1 : 0;
            declined += cyxwiz::DispatchNeuralProviderOp(backward, "LSTM", ok) ? 0 : 1;
        }
    } catch (const std::exception&) {
        threw = true;
    }
    Check(!threw && ran == 3 && declined == 3, "a declined request does not stop a run whose provider failures do");

    // The plan placed the layer on the provider (a shipped expectation); the run's tally says what ran
    cyxwiz::ExecutionPlacementPlan plan;
    cyxwiz::BackendPlacementEntry entry;
    entry.node_name = "LSTM";
    entry.compute_family = "recurrent";
    entry.expected_path = "cyxwiz.test-cpu-stub";
    entry.expected_path_status = "shipped";
    entry.planned_path = "cyxwiz.test-cpu-stub";
    plan.entries.push_back(entry);
    auto context = CpuContext();
    context.execution_policy = cyxwiz::ExecutionPolicy::StrictPath;
    const auto parts = cyxwiz::ComputePathPartsFromTally(tally.Entries(), cyxwiz::DeviceType::CPU);
    Check(parts.size() == 1 && parts[0].family == "recurrent" && parts[0].ran == 3 && parts[0].declined == 3 &&
              parts[0].mixed && parts[0].provider_id == "cyxwiz.test-cpu-stub",
          "the tally's counts become one part per family");
    const auto record = cyxwiz::JoinComputePathRecord(plan, parts, context, true);
    Check(record.rows.size() == 1 && record.rows[0].ran_count == 3 && record.rows[0].declined == 3 &&
              record.rows[0].deviation && record.rows[0].required && record.policy == "strict_path",
          "the record carries the decline with its counts as a deviation");
    const auto violations = cyxwiz::ComputePathRecordViolations(record);
    Check(violations.size() == 1 && Contains(violations[0], "3 declined") && Contains(violations[0], "some calls on ArrayFire"),
          "a gate or a test fails on it at the end: " + (violations.empty() ? std::string("none") : violations[0]));
    const nlohmann::json saved = cyxwiz::ComputePathRecordJson(record);
    Check(saved["required_deviations"] == 1 && saved["parts"][0]["declined"] == 3 && saved["policy"] == "strict_path",
          "and the saved record says the same");

    // A run that kept to its path: no deviation, no violation, and the line says so
    cyxwiz::ComputePathPart met;
    met.family = "recurrent";
    met.what = "LSTM";
    met.provider_id = "cyxwiz.test-cpu-stub";
    met.ran = 6;
    const auto kept = cyxwiz::JoinComputePathRecord(plan, {met}, context, true);
    Check(kept.Deviations() == 0 && cyxwiz::ComputePathRecordViolations(kept).empty() &&
              Contains(cyxwiz::ComputePathRecordLine(kept), "as expected") &&
              cyxwiz::ComputePathRecordLine(kept) ==
                  "Compute path as expected on the CPU: LSTM on the provider cyxwiz.test-cpu-stub.",
          "a run on its expected path: " + cyxwiz::ComputePathRecordLine(kept));
    // Before the run ends, a part that has not run yet is not judged
    const auto early = cyxwiz::JoinComputePathRecord(plan, {}, context, false);
    Check(early.Deviations() == 0 && early.rows[0].ran.empty(), "a part that has not run yet is not a deviation");
    // A part that did no work in a run that ended (a learner stopped before
    // its first optimizer step): neither path ran. It is not "ran on
    // ArrayFire", no deviation and no violation, and the line says so.
    cyxwiz::ComputePathPart idle;
    idle.family = "recurrent";
    idle.what = "LSTM";
    idle.idle = true;
    idle.detail = "no step was made";
    const auto unused = cyxwiz::JoinComputePathRecord(plan, {idle}, context, true);
    Check(unused.Deviations() == 0 && cyxwiz::ComputePathRecordViolations(unused).empty() &&
              unused.rows[0].idle && unused.rows[0].ran.empty() && !unused.rows[0].counted,
          "a part that did no work in an ended run is not judged");
    Check(cyxwiz::ComputePathRecordLine(unused) ==
              "Compute path as expected on the CPU: LSTM did not run (no step was made).",
          "and the line says it did not run: " + cyxwiz::ComputePathRecordLine(unused));
    Check(cyxwiz::ComputePathRecordJson(unused)["parts"][0]["idle"] == true &&
              Contains(cyxwiz::ComputePathRecordRowText(unused.rows[0]), "did not run (no step was made)"),
          "its row and the saved record say so too: " + cyxwiz::ComputePathRecordRowText(unused.rows[0]));
    // The same run with no part at all for the row is still a deviation: a
    // planned provider part that never asked its provider
    const auto silent = cyxwiz::JoinComputePathRecord(plan, {}, context, true);
    Check(silent.Deviations() == 1 && silent.rows[0].ran == "arrayfire" && !silent.rows[0].idle,
          "a planned provider part with no report at the end stays a deviation");
    cyxwiz::NeuralProviderRegistry::Instance().UnregisterForTesting("cyxwiz.test-cpu-stub");
}

// A part that ran and that the plan has no row for is in the record too: a
// layer the plan could not class before the run still asks its provider at
// run time, and a decline there must reach the record and fail a gate.
void TestUnplannedPart() {
    using cyxwiz::ExecutionPolicy;
    const auto context = DeviceContext("arrayfire_cuda", ExecutionPolicy::StrictPath);
    cyxwiz::ExecutionPlacementPlan plan;  // no fused_attention entry
    cyxwiz::ComputePathPart part;
    part.family = "fused_attention";
    part.what = "MultiHeadAttention";
    part.provider_id = "cyxwiz.nvidia-cublas-cell";
    part.ran = 10;
    part.declined = 2;
    part.mixed = true;
    part.reason = "nvidia_provider_unsupported_contract";
    part.detail = "attention head_dim must be 1..128";
    const auto record = cyxwiz::JoinComputePathRecord(plan, {part}, context, true);
    Check(record.rows.size() == 1 && record.rows[0].family == "fused_attention" &&
              record.rows[0].expected == "cyxwiz.nvidia-cublas-cell" && record.rows[0].status == "shipped" &&
              record.rows[0].planned.empty() && record.rows[0].declined == 2 && record.rows[0].deviation &&
              record.rows[0].required,
          "a tally part with no plan row becomes a row, judged against the registry of record");
    Check(cyxwiz::ComputePathRecordViolations(record).size() == 1 && record.OffExpectedPath(),
          "so its mid-run decline fails a Strict + path gate");
    const std::string line = cyxwiz::ComputePathRecordLine(record);
    Check(line == "Compute path off the expected path on CUDA (1 of 1 provider parts): MultiHeadAttention: expected the "
                  "NVIDIA provider, planned at run time, ran the NVIDIA provider, some calls on ArrayFire (10 provider "
                  "calls, 2 declined): attention head_dim must be 1..128",
          "its line: " + line);
    // An op of a family ArrayFire is expected for on the device is a row and no deviation
    const auto cpu_context = DeviceContext("arrayfire_cpu", ExecutionPolicy::StrictPath);
    cyxwiz::ComputePathPart not_served;
    not_served.family = "fused_attention";
    not_served.what = "MultiHeadAttention";
    not_served.not_served = 1;
    const auto on_cpu = cyxwiz::JoinComputePathRecord(plan, {not_served}, cpu_context, true);
    Check(on_cpu.rows.size() == 1 && on_cpu.rows[0].expected == "arrayfire" && !on_cpu.rows[0].deviation &&
              cyxwiz::ComputePathRecordViolations(on_cpu).empty(),
          "on the CPU the same part is expected on ArrayFire");

    // An attention layer whose shapes are not known before the run keeps the
    // fused family, with nothing planned: no pre-run blocker, judged at the end
    // (SGD: the layers alone are judged here; a graph's Adam is a provider
    // part of its own, the joint Adam step)
    cyxwiz::TrainingConfiguration config;
    config.batch_size = 2;
    config.optimizer_type = gui::NodeType::SGD;
    cyxwiz::CompiledLayer attention;
    attention.node_id = 41;
    attention.name = "Attention";
    attention.type = gui::NodeType::MultiHeadAttention;  // input_shape left empty: not known
    config.layers.push_back(attention);
    cyxwiz::BackendPlacementEntry placement;
    placement.node_id = attention.node_id;
    placement.node_name = attention.name;
    placement.node_type = "MultiHeadAttention";
    placement.status = cyxwiz::BackendPlacementStatus::Gpu;
    placement.reason_code = cyxwiz::BackendPlacementReason::ArrayFireTensorOpCapable;
    config.backend_placements.push_back(placement);
    cyxwiz::SetNeuralProvidersDisabledForTesting(true);
    auto built = cyxwiz::BuildExecutionPlacementPlan(config, context);
    const auto found = std::find_if(built.entries.begin(), built.entries.end(),
                                    [](const cyxwiz::BackendPlacementEntry& e) { return e.node_id == 41; });
    Check(found != built.entries.end() && found->compute_family == "fused_attention" && found->planned_path.empty() &&
              found->expected_path == "cyxwiz.nvidia-cublas-cell" && built.IsStrictlyExecutable(),
          "attention with unknown shapes: the fused family, nothing planned, no pre-run blocker: " +
              built.StrictBlockerSummary());
    // The same rule for a layer that reaches the plan without a compiler placement (the model-forward loop)
    cyxwiz::TrainingConfiguration bare = LstmConfig();
    bare.optimizer_type = gui::NodeType::SGD;
    bare.backend_placements.clear();
    bare.layers[0].input_shape.clear();  // shapes not known
    built = cyxwiz::BuildExecutionPlacementPlan(bare, context);
    const auto* lstm = LstmEntry(built);
    Check(lstm && lstm->compute_family == "recurrent" && lstm->planned_path.empty() && built.IsStrictlyExecutable(),
          "an LSTM with unknown shapes and no compiler placement is no pre-run blocker either: " +
              built.StrictBlockerSummary());
    bare = LstmConfig();
    bare.backend_placements.clear();  // shapes known, providers off: planned on ArrayFire, a blocker
    built = cyxwiz::BuildExecutionPlacementPlan(bare, context);
    lstm = LstmEntry(built);
    Check(lstm && lstm->planned_path == "arrayfire" && lstm->path_reason == "provider_disabled" &&
              !built.IsStrictlyExecutable(),
          "with its shapes known it is judged before the run, as a layer the compiler placed");
    cyxwiz::SetNeuralProvidersDisabledForTesting(false);

    // Another provider than the expected one is not the expected path: the
    // refusal says which provider was found
    cyxwiz::BackendPlacementEntry other;
    other.node_name = "LSTM";
    other.compute_family = "recurrent";
    other.expected_path = "cyxwiz.nvidia-cublas-cell";
    other.expected_path_status = "shipped";
    other.planned_path = "vendor.other-provider";
    Check(cyxwiz::IsStrictPathBlocker(other) &&
              cyxwiz::StrictPathBlockerText(other, cyxwiz::DeviceType::CUDA) ==
                  "The recurrent layer LSTM should run on the NVIDIA provider on CUDA, but would run on another provider "
                  "(vendor.other-provider): only the provider this Engine ships for the device is its expected path.",
          "another provider ahead of the expected one: " +
              cyxwiz::StrictPathBlockerText(other, cyxwiz::DeviceType::CUDA));
}

// With the NVIDIA provider there: the plan asks the joint Adam step with the
// count the trainer's step has. SAC's critics step at the provider's limit of
// 32 tensors is over it once the entropy weight is learned.
void TestAdamBoundaryPlan() {
    using cyxwiz::ExecutionPolicy;
    if (cyxwiz::NeuralProviderRegistry::Instance().ListServing({cyxwiz::DeviceType::CUDA, 0}).empty()) {
        std::cout << "joint Adam boundary against the provider not checked: no provider serves CUDA here\n";
        return;
    }
    auto sac = PpoPlanConfig();
    sac.algorithm = cyxwiz::RLAlgorithm::SAC;
    sac.q_layers.clear();
    for (int i = 0; i < 7; ++i) {
        cyxwiz::CompiledLayer dense;
        dense.type = gui::NodeType::Dense;
        dense.units = 64;
        sac.q_layers.push_back(dense);
        cyxwiz::CompiledLayer relu;
        relu.type = gui::NodeType::ReLU;
        sac.q_layers.push_back(relu);
    }
    const auto adam = [](const cyxwiz::ExecutionPlacementPlan& plan) {
        const auto it = std::find_if(plan.entries.begin(), plan.entries.end(),
                                     [](const cyxwiz::BackendPlacementEntry& e) { return e.node_name == "Adam"; });
        return it == plan.entries.end() ? nullptr : &*it;
    };
    const auto context = DeviceContext("arrayfire_cuda", ExecutionPolicy::StrictPath);
    sac.sac.ent_coef_auto = false;
    auto plan = cyxwiz::BuildRLExecutionPlacementPlan(sac, context);
    Check(adam(plan) && adam(plan)->planned_path == "cyxwiz.nvidia-cublas-cell",
          "32 tensors: the plan places the joint Adam step on the provider");
    sac.sac.ent_coef_auto = true;
    plan = cyxwiz::BuildRLExecutionPlacementPlan(sac, context);
    Check(adam(plan) && adam(plan)->planned_path == "arrayfire" &&
              adam(plan)->path_reason == "nvidia_provider_unsupported_contract",
          "33 tensors with the learned entropy weight: the plan knows the provider declines, as the run would find");
    const std::string refusal = plan.StrictBlockerSummary();
    Check(Contains(refusal, "The Adam step should run on the NVIDIA provider on CUDA, but would run on ArrayFire: The "
                            "NVIDIA provider does not take it: adam_step takes 1 to 32 tensors."),
          "and Strict + path refuses it before the run, in plain words: " + refusal);
}

// A run's trace says the run was strict for both strict levels: its
// residency verdict, kept in the trace and shown in the Studio Debugger
void TestTraceVerdict() {
    using cyxwiz::ExecutionPolicy;
    auto& trace = cyxwiz::TrainingTraceCollector::Instance();
    const std::pair<ExecutionPolicy, const char*> expected[] = {
        {ExecutionPolicy::Compatibility, "compatibility_completed"},
        {ExecutionPolicy::Strict, "strict_arrayfire_declared_boundaries"},
        {ExecutionPolicy::StrictPath, "strict_arrayfire_declared_boundaries"}};
    for (const auto& [policy, verdict] : expected) {
        trace.StartRun(std::string("policy-verdict-") + cyxwiz::ExecutionPolicyName(policy));
        auto context = CpuContext();
        context.execution_policy = policy;
        context.activation_succeeded = true;
        context.execution_validated = true;
        trace.RecordExecutionDeviceContext(context);
        trace.RecordTerminalEvent("completed", "completed_all_epochs", 1, 0.1f, 0.9f);
        trace.FinishRun("completed");
        const auto summary = trace.Snapshot();
        Check(summary.execution_policy == cyxwiz::ExecutionPolicyName(policy) && summary.residency_verdict == verdict,
              std::string("a ") + cyxwiz::ExecutionPolicyName(policy) + " run's verdict is " + verdict + ", not " +
                  summary.residency_verdict + " (" + summary.residency_reason + ")");
    }
}

// The three levels of the one policy, and how the saved file reads to an older Engine
void TestPolicyLevels() {
    using cyxwiz::ExecutionPolicy;
    Check(!cyxwiz::IsStrictExecutionPolicy(ExecutionPolicy::Compatibility) &&
              cyxwiz::IsStrictExecutionPolicy(ExecutionPolicy::Strict) &&
              cyxwiz::IsStrictExecutionPolicy(ExecutionPolicy::StrictPath),
          "Strict + path keeps what Strict keeps");
    Check(!cyxwiz::RequiresExpectedComputePath(ExecutionPolicy::Strict) &&
              cyxwiz::RequiresExpectedComputePath(ExecutionPolicy::StrictPath),
          "only Strict + path requires the expected path");
    Check(std::string(cyxwiz::ExecutionPolicyName(ExecutionPolicy::StrictPath)) == "strict_path" &&
              cyxwiz::ParseExecutionPolicy("strict_path") == ExecutionPolicy::StrictPath &&
              std::string(cyxwiz::ExecutionPolicyWord(ExecutionPolicy::StrictPath)) == "Strict + path",
          "its saved name and its word");
    Check(cyxwiz::OlderReaderExecutionPolicy(ExecutionPolicy::StrictPath) == ExecutionPolicy::Strict &&
              cyxwiz::OlderReaderExecutionPolicy(ExecutionPolicy::Compatibility) == ExecutionPolicy::Compatibility,
          "an older reader is given Strict for Strict + path");
    Check(cyxwiz::RecordedExecutionPolicyIsStrict("strict_path") && cyxwiz::RecordedExecutionPolicyIsStrict("strict") &&
              !cyxwiz::RecordedExecutionPolicyIsStrict("compatibility") && !cyxwiz::RecordedExecutionPolicyIsStrict(""),
          "a recorded run policy reads as strict for both strict levels");
}

}  // namespace

// The refusal's summary groups the Strict + path parts by their cause, keeps
// the parts' order, and leaves another Strict blocker as it is
void TestStrictPathRefusalGroupsParts() {
    cyxwiz::ExecutionPlacementPlan plan;
    const auto add = [&plan](const std::string& subject, const std::string& cause) {
        plan.strict_path_parts.push_back({plan.strict_blockers.size(), subject, cause});
        plan.strict_blockers.push_back(subject + " " + cause);
    };
    const std::string off = "should run on the NVIDIA provider on CUDA, but would run on ArrayFire: Off. Turn it on.";
    const std::string wide =
        "should run on the NVIDIA provider on CUDA, but would run on ArrayFire: The NVIDIA provider does not take it.";
    add("The networks", off);
    add("The Adam step", wide);
    plan.strict_blockers.push_back("Dense:Dense=cpu(backend_internal_error)");
    add("PPO's loss", off);
    Check(plan.strict_blockers.size() == 4, "one blocker per part, kept as data");
    Check(plan.StrictBlockerSummary() == "The networks and PPO's loss " + off + "; The Adam step " + wide +
                                             "; Dense:Dense=cpu(backend_internal_error)",
          "parts that share a cause are one sentence: " + plan.StrictBlockerSummary());
    cyxwiz::ExecutionPlacementPlan one;
    one.strict_path_parts.push_back({0, "The recurrent layer LSTM", off});
    one.strict_blockers.push_back("The recurrent layer LSTM " + off);
    Check(one.StrictBlockerSummary() == "The recurrent layer LSTM " + off, "a single part reads as before");
    Check(cyxwiz::ExecutionPlacementPlan::JoinStrictPathSubjects({"The networks", "The Adam step", "PPO's loss"}) ==
              "The networks, the Adam step and PPO's loss",
          "three parts in a list");
}

// A provider of a device family that takes nothing: it stands in for a real
// provider's id where that provider is not registered
class DecliningProvider final : public cyxwiz::INeuralNetworkProvider {
public:
    DecliningProvider(const char* id, cyxwiz::DeviceType platform) : id_(id), platform_(platform) {}
    const char* ProviderId() const override { return id_; }
    cyxwiz::DeviceType Platform() const override { return platform_; }
    std::string Version() const override { return std::string(id_) + " 0.0.1 / route test"; }
    cyxwiz::NeuralCapability QueryCapability(const cyxwiz::NeuralOpRequest&) const override {
        cyxwiz::NeuralCapability capability;
        capability.detail = "the stand-in takes nothing";
        return capability;
    }
    cyxwiz::NeuralResourceEstimate EstimateResources(const cyxwiz::NeuralOpRequest&) const override { return {}; }
    cyxwiz::NeuralOpStatus Execute(const cyxwiz::NeuralOpRequest&, cyxwiz::NeuralOpBuffers&) override {
        cyxwiz::NeuralOpStatus status;
        status.detail = "the stand-in runs nothing";
        return status;
    }

private:
    const char* id_;
    cyxwiz::DeviceType platform_;
};

// A provider whose check failed in Verify (the evidence applied for the
// module loaded now) is left out on that device: a Strict + path run on it is
// refused before it starts, naming the failed check and what to do. Plan
// level: no CUDA device is used. Where no NVIDIA provider is registered, a
// stub under its id stands in for it (it takes nothing).
void TestStrictPathNamesFailedCheck() {
    using cyxwiz::ExecutionPolicy;
    constexpr const char* kNvidia = "cyxwiz.nvidia-cublas-cell";
    const cyxwiz::NeuralDeviceTarget device{cyxwiz::DeviceType::CUDA, 0};
    auto& registry = cyxwiz::NeuralProviderRegistry::Instance();
    bool registered = false;
    for (const auto& provider : registry.List())
        if (std::string(provider->ProviderId()) == kNvidia) registered = true;
    struct Restore {
        cyxwiz::NeuralProviderRegistry& registry;
        bool stub;
        ~Restore() {
            registry.ClearFailedVerification("cyxwiz.nvidia-cublas-cell", {cyxwiz::DeviceType::CUDA, 0});
            if (stub) registry.UnregisterForTesting("cyxwiz.nvidia-cublas-cell");
        }
    } restore{registry, !registered};
    if (!registered) registry.Register(std::make_shared<DecliningProvider>(kNvidia, cyxwiz::DeviceType::CUDA));

    cyxwiz::LoadedProviderModule module;
    module.provider_id = kNvidia;
    module.file = "cyxwiz-nvidia-provider.dll";
    module.version = "cyxwiz.nvidia-cublas-cell 0.8.0 / route test";
    module.abi = 4;
    module.sha256 = std::string(64, 'd');
    cyxwiz::ComputePathEvidence failed;
    failed.family = "recurrent";
    failed.provider_id = kNvidia;
    failed.status = "shipped";
    failed.result = cyxwiz::ComputePathEvidenceResult::Failed;
    failed.stage = "parity";
    failed.detail = "LSTM differs from ArrayFire's CPU backend by 0.02 of its largest value";
    failed.module_file = module.file;
    failed.module_version = module.version;
    failed.module_abi = module.abi;
    failed.module_sha256 = module.sha256;
    cyxwiz::RouteQualificationRecord record;
    record.type = cyxwiz::DeviceType::CUDA;
    record.device_id = 0;
    record.physical_fingerprint = "pci:test:0000:01:00.0";
    record.operation_count = cyxwiz::kRouteQualificationOperationCount;
    record.pass_count = record.operation_count;
    record.certified = true;
    record.compute_paths = {failed};
    cyxwiz::RouteQualificationSnapshot snapshot;
    snapshot.matrix_id = cyxwiz::kRouteQualificationMatrixId;
    snapshot.routes = {record};
    cyxwiz::DeviceInfo route;
    route.type = cyxwiz::DeviceType::CUDA;
    route.device_id = 0;
    route.physical_fingerprint = record.physical_fingerprint;
    route.physical_fingerprint_known = true;
    const auto loaded = [module](cyxwiz::DeviceType platform) {
        return platform == cyxwiz::DeviceType::CUDA ? std::optional<cyxwiz::LoadedProviderModule>(module)
                                                     : std::nullopt;
    };
    const auto summary = cyxwiz::ApplyComputePathEvidence(snapshot, {route}, loaded);
    Check(summary.left_out.size() == 1 && registry.FailedVerification(kNvidia, device),
          "the failed check leaves the NVIDIA provider out on CUDA device 0: " + summary.OutcomeLine());

    const auto plan =
        cyxwiz::BuildExecutionPlacementPlan(LstmConfig(), DeviceContext("arrayfire_cuda", ExecutionPolicy::StrictPath));
    const auto* entry = LstmEntry(plan);
    Check(entry && entry->planned_path == "arrayfire" &&
              entry->path_reason ==
                  cyxwiz::BackendFallbackReasonName(cyxwiz::BackendFallbackReason::ProviderFailedVerification),
          "the LSTM is planned on ArrayFire because its provider failed its check: " +
              (entry ? entry->path_reason : std::string("no entry")));
    // Only the family that failed is left out: the Adam step is not refused for the recurrent check (with no CUDA
    // device in this process it has a reason of its own, after the LSTM's)
    const std::string lstm =
        "The recurrent layer LSTM should run on the NVIDIA provider on CUDA, but would run on ArrayFire: NVIDIA "
        "provider failed its check on this device. Preferences > Devices shows what failed and the fix; Verify again "
        "there once it is fixed.";
    const std::string said = plan.StrictBlockerSummary();
    Check(!plan.IsStrictlyExecutable() && said.compare(0, lstm.size(), lstm) == 0 &&
              said.find("failed its check", lstm.size()) == std::string::npos,
          "Strict + path refuses the run and names the failed check: " + said);
}

// The fused kernels' size limit from Verify's measure (fused_work_limit.h):
// the measure of a Verified fused MLP entry, for the module loaded now, on a
// route whose evidence is current, becomes the device's figure times the
// consumer's factor; another module, a route that is not current, another
// device or no measure leave the reference figure. The run's planner and
// Compile's forecast read the same figure. Plan level: no CUDA device is used.
void TestFusedWorkLimitFromEvidence() {
    using cyxwiz::FusedWorkConsumer;
    using cyxwiz::FusedWorkLimitFor;
    constexpr const char* kNvidia = "cyxwiz.nvidia-cublas-cell";
    const cyxwiz::NeuralDeviceTarget cuda0{cyxwiz::DeviceType::CUDA, 0};
    struct Restore {
        ~Restore() { cyxwiz::SetMeasuredFusedSpeeds({}); }
    } restore;
    cyxwiz::SetMeasuredFusedSpeeds({});

    // None: the reference figures on CUDA, none elsewhere
    auto limit = FusedWorkLimitFor(cuda0, FusedWorkConsumer::RlNetworks);
    Check(!limit.measured && limit.work == cyxwiz::kRlNetworkReferenceWork &&
              limit.Sentence() == "The fused small-network kernels are faster up to 20,000,000 rows x weights (a "
                                  "reference figure from a GTX 1050 Ti; Verify measures your GPU)",
          "no measure: the RL reference figure, said as such: " + limit.Sentence());
    Check(FusedWorkLimitFor(cuda0, FusedWorkConsumer::SupervisedChains).work == cyxwiz::kSupervisedChainReferenceWork,
          "no measure: the supervised chains' reference figure");
    Check(FusedWorkLimitFor({cyxwiz::DeviceType::OPENCL, 0}, FusedWorkConsumer::RlNetworks).work == 0 &&
              FusedWorkLimitFor({cyxwiz::DeviceType::CPU, 0}, FusedWorkConsumer::SupervisedChains).work == 0 &&
              FusedWorkLimitFor({cyxwiz::DeviceType::CPU, 0}, FusedWorkConsumer::SupervisedChains).Sentence().empty(),
          "no limit off CUDA (the OpenCL provider keeps its own ceiling)");

    cyxwiz::LoadedProviderModule module;
    module.provider_id = kNvidia;
    module.file = "cyxwiz-nvidia-provider.dll";
    module.version = "cyxwiz.nvidia-cublas-cell 0.8.0 / route test";
    module.abi = 5;
    module.sha256 = std::string(64, 'e');
    cyxwiz::ComputePathEvidence fused;
    fused.family = "fused_mlp";
    fused.provider_id = kNvidia;
    fused.status = "shipped";
    fused.result = cyxwiz::ComputePathEvidenceResult::Verified;
    fused.module_file = module.file;
    fused.module_version = module.version;
    fused.module_abi = module.abi;
    fused.module_sha256 = module.sha256;
    fused.fused_speed.bound = "crossed";
    fused.fused_speed.faster_up_to = 5'000'000;
    fused.fused_speed.points = {{1'949'696, 0.4, 0.9}, {7'976'960, 1.2, 0.95}};
    cyxwiz::RouteQualificationRecord record;
    record.type = cyxwiz::DeviceType::CUDA;
    record.device_id = 0;
    record.physical_fingerprint = "pci:test:0000:01:00.0";
    record.display_name = "NVIDIA GeForce Test GPU";
    record.identity_source = "test_inventory";
    record.operation_count = cyxwiz::kRouteQualificationOperationCount;
    record.pass_count = record.operation_count;
    record.certified = true;
    record.compute_paths = {fused};
    cyxwiz::RouteQualificationSnapshot snapshot;
    snapshot.matrix_id = cyxwiz::kRouteQualificationMatrixId;
    snapshot.captured_at = "2026-12-11T01:22:03Z";
    snapshot.routes = {record};
    cyxwiz::DeviceInfo route;
    route.type = cyxwiz::DeviceType::CUDA;
    route.device_id = 0;
    route.physical_fingerprint = record.physical_fingerprint;
    route.physical_fingerprint_known = true;
    const auto loaded_as = [](cyxwiz::LoadedProviderModule loaded) {
        return [loaded](cyxwiz::DeviceType platform) {
            return platform == cyxwiz::DeviceType::CUDA ? std::optional<cyxwiz::LoadedProviderModule>(loaded)
                                                         : std::nullopt;
        };
    };
    const auto scaled = [](double measured, double factor) {
        return static_cast<std::uint64_t>(std::llround(measured * factor / 1e5)) * 100'000u;
    };

    // Measured, current, this module: measured x the consumer's factor
    cyxwiz::ApplyComputePathEvidence(snapshot, {route}, loaded_as(module));
    limit = FusedWorkLimitFor(cuda0, FusedWorkConsumer::RlNetworks);
    const std::uint64_t rl_work = scaled(5'000'000, cyxwiz::kRlNetworkSpeedFactor);
    Check(limit.measured && limit.measured_work == 5'000'000 && limit.work == rl_work &&
              limit.Sentence() == "On NVIDIA GeForce Test GPU, the fused small-network kernels are faster up to " +
                                      cyxwiz::GroupedWork(rl_work) + " rows x weights (measured by Verify on 2026-12-11)",
          "the measure, scaled for the RL networks, said with the GPU and the day: " + limit.Sentence());
    const auto chains = FusedWorkLimitFor(cuda0, FusedWorkConsumer::SupervisedChains);
    Check(chains.measured && chains.work == scaled(5'000'000, cyxwiz::kSupervisedChainSpeedFactor),
          "the same measure, scaled for the supervised chains: " + chains.Sentence());
    Check(!FusedWorkLimitFor({cyxwiz::DeviceType::CUDA, 1}, FusedWorkConsumer::RlNetworks).measured,
          "another CUDA device keeps the reference figure");

    // The planners read it: TD3 400-300 at 256 (33,152,000 per critic) is
    // above the measured figure here, in its words, in the run's plan and in
    // Compile's forecast
    cyxwiz::RLTrainingConfiguration td3 = PpoPlanConfig();
    td3.algorithm = cyxwiz::RLAlgorithm::TD3;
    td3.copies = 1;
    td3.td3.batch_size = 256;
    td3.policy_layers.clear();
    for (const int units : {400, 300}) {
        cyxwiz::CompiledLayer dense;
        dense.type = gui::NodeType::Dense;
        dense.units = units;
        td3.policy_layers.push_back(dense);
        cyxwiz::CompiledLayer relu;
        relu.type = gui::NodeType::ReLU;
        td3.policy_layers.push_back(relu);
    }
    td3.q_layers = td3.policy_layers;
    td3.value_layers.clear();
    const auto forecast = cyxwiz::ForecastRLNetworks(td3, cyxwiz::DeviceType::CUDA, 0);
    Check(forecast.above_limit && Contains(forecast.why, limit.Sentence()),
          "Compile's forecast gives the measured figure: " + forecast.why);
    const auto plan = cyxwiz::BuildRLExecutionPlacementPlan(
        td3, DeviceContext("arrayfire_cuda", cyxwiz::ExecutionPolicy::StrictPath));
    const auto networks = std::find_if(plan.entries.begin(), plan.entries.end(),
                                       [](const cyxwiz::BackendPlacementEntry& e) { return e.node_name == "networks"; });
    Check(networks != plan.entries.end() && networks->path_reason == "dense_chain_above_ceiling" &&
              networks->path_detail == forecast.why && !cyxwiz::IsStrictPathBlocker(*networks),
          "the run's plan says the same, and Strict + path does not refuse it");
    // A measure above the run's networks: under the limit, by the same lookup
    snapshot.routes[0].compute_paths[0].fused_speed.faster_up_to = 40'000'000;
    cyxwiz::ApplyComputePathEvidence(snapshot, {route}, loaded_as(module));
    Check(!cyxwiz::ForecastRLNetworks(td3, cyxwiz::DeviceType::CUDA, 0).above_limit,
          "a faster GPU's measure keeps TD3 400-300 under the limit");

    // Another module: not this module's measure
    cyxwiz::LoadedProviderModule newer = module;
    newer.version = "cyxwiz.nvidia-cublas-cell 0.9.0 / route test";
    const auto other = cyxwiz::ApplyComputePathEvidence(snapshot, {route}, loaded_as(newer));
    Check(other.Count(cyxwiz::ComputePathEvidenceUse::OtherModule) == 1 &&
              !FusedWorkLimitFor(cuda0, FusedWorkConsumer::RlNetworks).measured,
          "a measure of another module is not used");
    // A route whose evidence is not current (another physical GPU)
    cyxwiz::DeviceInfo moved = route;
    moved.physical_fingerprint = "pci:test:0000:02:00.0";
    const auto stale = cyxwiz::ApplyComputePathEvidence(snapshot, {moved}, loaded_as(module));
    Check(stale.Count(cyxwiz::ComputePathEvidenceUse::StaleRoute) == 1 &&
              !FusedWorkLimitFor(cuda0, FusedWorkConsumer::RlNetworks).measured,
          "a stale route's measure is not used");
    // A Verified entry without a measure (evidence from before the measure)
    snapshot.routes[0].compute_paths[0].fused_speed = {};
    cyxwiz::ApplyComputePathEvidence(snapshot, {route}, loaded_as(module));
    Check(!FusedWorkLimitFor(cuda0, FusedWorkConsumer::RlNetworks).measured,
          "older evidence without a measure: the reference figure");
}

int main() {
#ifdef _WIN32
    const char* configured = std::getenv("AF_DISABLE_GRAPHICS");
    const auto* enable = std::getenv("CYXWIZ_ENABLE_ARRAYFIRE_GRAPHICS");
    const bool leave_unset = !configured && enable && std::string(enable) == "1";
    const std::string expected = configured ? configured : "1";
    Check(cyxwiz::ConfigureEngineArrayFireGraphics(), "Engine graphics configuration");
    const auto* active = std::getenv("AF_DISABLE_GRAPHICS");
    Check(leave_unset ? !active : active && expected == active, "Engine respects the ArrayFire graphics policy");
    std::cout << "AF_DISABLE_GRAPHICS=" << (active ? active : "unset") << '\n';
#endif
    if (!cyxwiz::test::BeginOracleTest("test_provider_route")) return 1;
    // With no device asked for, run where the stub provider serves (the
    // default device here may be a GPU).
    std::optional<cyxwiz::test::RequestedTestDevice> requested;
    if (!cyxwiz::test::ReadRequestedTestDevice(requested)) return 1;
    if (!requested && !cyxwiz::test::ActivateTestDevice({cyxwiz::DeviceType::CPU, 0, "cpu"})) return 1;
    TestRequestsMatchTheLayer();
    TestPlacement();
    TestDispatch();
    TestNotServed();
    {
        // TestRunTarget's stub serves the CPU and its checks are about a
        // thread on the CPU: it runs there whatever device the test was given
        const af::Backend backend = af::getActiveBackend();
        const int device = af::getDevice();
        af::setBackend(AF_BACKEND_CPU);
        TestRunTarget();
        af::setBackend(backend);
        af::setDevice(device);
    }
    TestLayer();
    TestAdamPartLatched();
    TestTrace();
    TestStrictPathPlan();
    TestStrictPathRefusalGroupsParts();
    TestStrictPathNamesFailedCheck();
    TestFusedWorkLimitFromEvidence();
    TestRLPlan();
    TestMidRunDecline();
    TestUnplannedPart();
    TestAdamBoundaryPlan();
    TestTraceVerdict();
    TestPolicyLevels();
    if (g_failures > 0) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "Provider route tests passed\n";
    return 0;
}
