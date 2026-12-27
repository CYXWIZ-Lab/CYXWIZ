// Training throughput profile (TOFIX118 P8): trains a saved graph with the
// shared core for a fixed number of batches and reports where a training step
// spends its time - per-batch wall time after warm-up, tokens/s, the stage
// breakdown and the host syncs from the training trace.
//
// Usage: cyxwiz-training-profile <graph.cyxgraph> [--batches N] [--warmup N]
//                                [--out result.json] [--memory 1]
//                                [--chain-limit N]
// The device is the test device, like every test's: CYXWIZ_TEST_ARRAYFIRE_BACKEND
// (cpu when unset), qualified and pinned with the Strict policy. The tool runs
// in a scratch user folder (scratch_user_folders.cpp), so the user's saved
// routes and compute preference are not read.
// Set CYXWIZ_PROFILE_STAGE_SYNC=1 to charge device time to the stage that
// issued it (removes CPU/GPU overlap; compare both runs).
// --chain-limit N: the supervised Dense chains' size limit for this run, in
// rows x weights per call (fused_work_limit.h; 0: none, so every chain the
// provider takes is fused; 1: every chain on ArrayFire), to time the fused
// kernels against ArrayFire on whole runs (a measurement, not the shipped
// limit).
#include "../src/core/fused_work_limit.h"
#include "../src/core/graph_document.h"
#include "../src/core/graph_job_memory_probe.h"
#include "../src/core/graph_training_job.h"
#include "../src/core/model_memory_estimate.h"
#include "../src/core/training_trace_collector.h"
#include "oracle/training_oracle_test.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

double Percentile(std::vector<double> values, double p) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const size_t index = std::min(values.size() - 1, static_cast<size_t>(p * (values.size() - 1) + 0.5));
    return values[index];
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: cyxwiz-training-profile <graph.cyxgraph> [--batches N] [--warmup N] [--out file] [--memory 1] "
                     "[--chain-limit N]\n";
        return 2;
    }
    const fs::path graph_path = argv[1];
    int batches = 100;
    int warmup = 10;
    fs::path out;
    bool memory_only = false;  // --memory 1: print the admission memory probe and exit
    std::optional<std::uint64_t> chain_limit;  // --chain-limit N
    for (int i = 2; i + 1 < argc; i += 2) {
        const std::string flag = argv[i];
        if (flag == "--batches") batches = std::max(1, std::atoi(argv[i + 1]));
        else if (flag == "--warmup") warmup = std::max(0, std::atoi(argv[i + 1]));
        else if (flag == "--out") out = argv[i + 1];
        else if (flag == "--memory") memory_only = std::string(argv[i + 1]) == "1";
        else if (flag == "--chain-limit") {
            chain_limit = std::strtoull(argv[i + 1], nullptr, 10);
            cyxwiz::SetFusedWorkLimitForTesting(cyxwiz::FusedWorkConsumer::SupervisedChains, *chain_limit);
        }
    }

    cyxwiz::test::PinTrainingDevice();  // the test device, qualified, Strict
    const auto pinned = cyxwiz::test::TrainingTestDevice();
    std::cerr << "training device: " << cyxwiz::ExecutionDeviceSelectionBackendName(pinned.type) << " " << pinned.id
              << " (Strict)\n";

    std::ifstream in(graph_path, std::ios::binary);
    if (!in) {
        std::cerr << "cannot open " << graph_path << "\n";
        return 2;
    }
    std::stringstream buffer;
    buffer << in.rdbuf();
    const json graph = json::parse(buffer.str());
    int tokens_per_sample = 0;
    for (const auto& node : graph["nodes"]) {
        const auto params = node.value("parameters", json::object());
        if (params.contains("max_sequence_length")) {
            tokens_per_sample = std::max(tokens_per_sample, std::atoi(params["max_sequence_length"].get<std::string>().c_str()));
        }
    }

    if (memory_only) {
        cyxwiz::GraphTrainingJobRequest probe_request;
        probe_request.graph_json = buffer.str();
        const auto probe = cyxwiz::ProbeGraphJobMemory(probe_request);
        json report{{"graph", graph_path.string()},
                    {"ok", probe.ok},
                    {"error", probe.error},
                    {"backend", probe.backend},
                    {"training_bytes", probe.training_bytes},
                    {"training_mb", static_cast<double>(probe.training_bytes) / (1024.0 * 1024.0)}};
        // The compile-time estimate beside the measurement. The probe's
        // baseline already holds the weights and kept state, so its growth
        // compares with the rest of the estimate.
        cyxwiz::GraphDocument document;
        std::string parse_error;
        if (cyxwiz::ParseGraphDocument(buffer.str(), document, parse_error)) {
            const auto config = cyxwiz::GraphCompiler{}.Compile(document.nodes, document.links, true);
            const auto estimate = cyxwiz::EstimateTrainingMemory(config);
            if (estimate.available) {
                const uint64_t growth = estimate.total_bytes - estimate.parameter_bytes - estimate.state_bytes;
                report["estimate"] = {{"total_mb", static_cast<double>(estimate.total_bytes) / (1024.0 * 1024.0)},
                                      {"weights_mb", static_cast<double>(estimate.parameter_bytes) / (1024.0 * 1024.0)},
                                      {"optimizer_mb", static_cast<double>(estimate.optimizer_bytes) / (1024.0 * 1024.0)},
                                      {"activations_mb", static_cast<double>(estimate.activation_bytes) / (1024.0 * 1024.0)},
                                      {"backward_mb", static_cast<double>(estimate.backward_bytes) / (1024.0 * 1024.0)},
                                      {"optimizer_step_mb", static_cast<double>(estimate.optimizer_step_bytes) / (1024.0 * 1024.0)},
                                      {"not_counted", estimate.not_counted},
                                      {"step_growth_mb", static_cast<double>(growth) / (1024.0 * 1024.0)},
                                      {"batch_size", estimate.batch_size}};
            }
        }
        std::cout << report.dump(2) << "\n";
        return probe.ok ? 0 : 1;
    }

    const fs::path work = fs::current_path() / "training_profile_checkpoints";
    cyxwiz::GraphTrainingJobRequest request;
    request.graph_json = buffer.str();
    request.epochs_override = 1;
    request.checkpoint_dir_override = work.string();

    int batch_size = 0;
    std::atomic<int> seen{0};
    std::vector<double> batch_ms;
    std::vector<float> losses;
    auto last = std::chrono::steady_clock::now();
    const auto start = last;
    cyxwiz::GraphTrainingJobCallbacks callbacks;
    callbacks.on_start = [&](int, int size) {
        batch_size = size;
        last = std::chrono::steady_clock::now();
    };
    callbacks.on_batch = [&](int, int, int, float loss, float) {
        const auto now = std::chrono::steady_clock::now();
        batch_ms.push_back(std::chrono::duration<double, std::milli>(now - last).count());
        last = now;
        losses.push_back(loss);
        // Stage/layer totals cover steady state only (warm-up compiles kernels).
        if (++seen == warmup) cyxwiz::TrainingTraceCollector::Instance().ResetTimings();
    };
    callbacks.should_cancel = [&] { return seen.load() >= batches; };

    std::cout << "profiling " << graph_path.filename().string() << " for " << batches << " batches\n";
    const auto result = cyxwiz::RunGraphTrainingJob(request, callbacks);
    const double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    if (!result.cancelled && !result.ok) {
        std::cerr << "training failed: " << result.error << "\n";
        return 1;
    }

    std::vector<double> steady(batch_ms.begin() + std::min<size_t>(warmup, batch_ms.size()), batch_ms.end());
    const double median = Percentile(steady, 0.5);
    const double tokens = static_cast<double>(batch_size) * tokens_per_sample;
    const auto trace = cyxwiz::TrainingTraceCollector::Instance().Snapshot();
    const double steady_batches = static_cast<double>(steady.size());

    json report{{"graph", graph_path.string()},
                {"batches_measured", steady.size()},
                {"warmup_batches", warmup},
                {"batch_size", batch_size},
                {"tokens_per_sample", tokens_per_sample},
                {"stage_sync", std::getenv("CYXWIZ_PROFILE_STAGE_SYNC") != nullptr},
                {"chain_limit", chain_limit ? json(*chain_limit) : json(nullptr)},
                {"device", trace.effective_backend + ":" + std::to_string(trace.effective_device_id) + " " +
                               trace.effective_device_name},
                {"batch_ms_median", median},
                {"batch_ms_mean", steady.empty() ? 0.0
                                                 : std::accumulate(steady.begin(), steady.end(), 0.0) /
                                                       static_cast<double>(steady.size())},
                {"batch_ms_p10", Percentile(steady, 0.1)},
                {"batch_ms_p90", Percentile(steady, 0.9)},
                {"batch_ms_p99", Percentile(steady, 0.99)},
                {"batch_ms_max", steady.empty() ? 0.0 : *std::max_element(steady.begin(), steady.end())},
                {"tokens_per_second", median > 0 ? tokens * 1000.0 / median : 0.0},
                {"wall_seconds_including_setup", wall_s},
                {"host_syncs_per_batch", seen ? double(trace.arrayfire_host_sync_count) / seen.load() : 0.0},
                {"host_sync_bytes_per_batch", seen ? double(trace.arrayfire_host_sync_bytes) / seen.load() : 0.0},
                {"first_loss", losses.empty() ? 0.0f : losses.front()},
                {"last_loss", losses.empty() ? 0.0f : losses.back()},
                // Every batch's reported loss: two builds compare curves with it.
                {"loss_curve", losses}};
    json stages = json::array();
    double stage_total = 0.0;
    json layer_report = json::array();
    for (const auto& t : trace.stage_timings) {
        if (t.stage.rfind("Model", 0) == 0 || t.stage.find('.') != std::string::npos) continue;  // layers and sub-spans
        stage_total += t.total_ms;
    }
    for (const auto& t : trace.stage_timings) {
        if (t.stage.rfind("Model", 0) == 0) {
            layer_report.push_back({{"layer", t.stage}, {"mean_ms", t.count ? t.total_ms / t.count : 0.0},
                                    {"max_ms", t.max_ms}});
            continue;
        }
        stages.push_back({{"stage", t.stage},
                          {"count", t.count},
                          {"mean_ms", t.count ? t.total_ms / t.count : 0.0},
                          {"max_ms", t.max_ms},
                          {"share", stage_total > 0 ? t.total_ms / stage_total : 0.0}});
    }
    report["stages"] = stages;
    report["layers"] = layer_report;
    json syncs = json::array();
    for (const auto& g : trace.arrayfire_host_sync_groups) {
        syncs.push_back({{"category", g.category}, {"operation", g.operation}, {"events", g.event_count},
                         {"bytes", g.bytes}});
    }
    report["host_sync_groups"] = syncs;

    (void)steady_batches;

    std::cout << report.dump(2) << "\n";
    if (!out.empty()) {
        std::ofstream file(out);
        file << report.dump(2) << "\n";
    }
    std::error_code ec;
    fs::remove_all(work, ec);
    return 0;
}
