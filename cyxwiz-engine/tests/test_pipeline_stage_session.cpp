// A pipeline job's stages (pipeline_stage_session.h), with everything that
// crosses between them as bytes (the activation and the targets forward, the
// gradient back), train as the model unsplit.
//
// A graph as the Engine saves it (Data Input -> Split -> Loader -> Dense 32 ->
// ReLU -> Dense 16 -> ReLU -> Dense 4 -> cross entropy -> Adam) trains 20
// steps on the rows of a Parquet file, given in two leases:
//  - as one stage (the whole model), and cut into two and three stages:
//    per-step losses and the final values match bit for bit on the CPU;
//  - against the round trainer itself (RoundTrainingSession, the
//    TrainingExecutor's own loop) on the same rows and seed;
//  - a stage's state saved after 10 steps and loaded into stages built anew
//    goes on as the run that was not stopped (the checkpoint a pipeline job
//    resumes from);
//  - what a stage refuses: an activation, targets or a gradient that do not
//    fit it, a state that does not fit, and a graph with a schedule.

#include "../src/core/execution_device_preferences.h"
#include "../src/core/pipeline_stage_session.h"
#include "../src/core/round_training_session.h"
#include "../src/core/training_checkpoint.h"
#include "pipeline_rows_fixture.h"
#include "route_qualification_test_fixture.h"
#include "support/test_device_switch.h"

#include <cyxwiz/device.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using cyxwiz::test::PipelineGraph;

int failures = 0;

void Check(bool ok, const std::string& what) {
    if (ok) return;
    std::printf("FAIL: %s\n", what.c_str());
    ++failures;
}

constexpr size_t kSteps = 20;
constexpr size_t kBatch = 8;
constexpr int kGraphSeed = 7;

// The run's device as the test device switch names it (unset: the CPU)
void SelectTestDevice() {
    const auto& wanted = cyxwiz::test::ProcessTestDevice();
    const auto devices = cyxwiz::Device::GetAvailableDevices();
    const auto found = std::find_if(devices.begin(), devices.end(), [&](const cyxwiz::DeviceInfo& device) {
        return device.type == wanted.type && (wanted.type == cyxwiz::DeviceType::CPU || device.device_id == wanted.id);
    });
    if (found == devices.end()) cyxwiz::test::SkipTest("the test device is not on this machine");
    cyxwiz::test::InstallQualifiedRouteSnapshot(devices);
    cyxwiz::ClearPendingExecutionDeviceSelection();
    cyxwiz::SetPendingExecutionDeviceSelection(found->type, found->device_id);
    cyxwiz::ClearSessionExecutionPolicy();
    cyxwiz::SetSessionExecutionPolicy(cyxwiz::ExecutionPolicy::Strict);
}

cyxwiz::GraphTrainingJobRequest Request(const std::string& graph, const fs::path& file) {
    cyxwiz::GraphTrainingJobRequest request;
    request.graph_json = graph;
    request.dataset_files["stage_rows"] = file.string();
    return request;
}

// The rows of steps [first, first + steps), one lease
cyxwiz::RoundData Rows(const fs::path& file, size_t first, size_t steps) {
    cyxwiz::RoundData data;
    data.leases.push_back({file, first * kBatch, steps * kBatch});
    return data;
}

std::vector<cyxwiz::ModelStageRange> RangesOf(const std::vector<size_t>& cuts, size_t layers) {
    std::vector<cyxwiz::ModelStageRange> ranges;
    size_t first = 0;
    for (const size_t cut : cuts) {
        ranges.push_back({first, cut});
        first = cut;
    }
    ranges.push_back({first, layers});
    return ranges;
}

using Stages = std::vector<std::unique_ptr<cyxwiz::PipelineStageSession>>;

Stages OpenStages(const std::string& graph, const fs::path& file, const std::vector<size_t>& cuts, size_t layers,
                  uint64_t seed, const std::string& what) {
    Stages stages;
    for (const auto& range : RangesOf(cuts, layers)) {
        SelectTestDevice();
        cyxwiz::RoundFailure failure;
        auto stage = cyxwiz::PipelineStageSession::Open(Request(graph, file), {range, seed}, failure);
        Check(stage != nullptr, what + ": stage " + std::to_string(range.first_layer) + "-" +
                                    std::to_string(range.end_layer) + " opens: " + failure.text);
        if (!stage) return {};
        stages.push_back(std::move(stage));
    }
    return stages;
}

// One step through every stage, as the workers and the coordinator run it:
// each tensor that crosses a cut leaves one stage as bytes and enters the next.
bool TrainStep(Stages& stages, double& loss, const std::string& what) {
    cyxwiz::RoundFailure failure;
    cyxwiz::StageTensorBytes activation, targets;
    bool ok = stages.front()->ForwardNext(activation, targets, failure);
    for (size_t k = 1; ok && k + 1 < stages.size(); ++k) {
        cyxwiz::StageTensorBytes next;
        ok = stages[k]->Forward(activation, next, failure);
        activation = std::move(next);
    }
    cyxwiz::StageTensorBytes gradient;
    const bool alone = stages.size() == 1;
    ok = ok && stages.back()->LossAndBackward(alone ? nullptr : &activation, alone ? nullptr : &targets, loss,
                                              alone ? nullptr : &gradient, failure);
    for (size_t k = stages.size() - 1; ok && k-- > 0;) {
        cyxwiz::StageTensorBytes before;
        ok = stages[k]->Backward(gradient, k > 0 ? &before : nullptr, failure);
        gradient = std::move(before);
    }
    Check(ok, what + ": a step trains: " + failure.text);
    if (!ok) return false;
    for (auto& stage : stages) stage->Step();
    return true;
}

struct Run {
    std::vector<double> losses;
    std::vector<float> values;  // the stages' values one after the other
    std::string hash;           // of the merged layout
};

// The stages' values one after the other, and their merged layout's hash
void Merge(Stages& stages, Run& run, const std::string& what) {
    std::vector<cyxwiz::ModelStateEntry> entries;
    run.values.clear();
    for (auto& stage : stages) {
        std::vector<float> values;
        std::string optimizer, error;
        Check(stage->SaveState(values, optimizer, error), what + ": a stage's state saves: " + error);
        Check(!optimizer.empty(), what + ": a stage's optimizer state is written");
        run.values.insert(run.values.end(), values.begin(), values.end());
        for (const auto& segment : stage->Layout().segments) {
            cyxwiz::ModelStateEntry entry;
            entry.name = segment.name;
            entry.role = segment.role;
            entry.value = cyxwiz::Tensor(segment.shape);
            entries.push_back(std::move(entry));
        }
    }
    cyxwiz::ModelStateLayout layout;
    std::string error;
    Check(cyxwiz::DescribeModelState(entries, layout, error), what + ": the merged layout: " + error);
    run.hash = layout.hash;
}

Run Train(const std::string& graph, const fs::path& file, const std::vector<size_t>& cuts, size_t layers, uint64_t seed,
          const std::string& what) {
    Run run;
    Stages stages = OpenStages(graph, file, cuts, layers, seed, what);
    if (stages.empty()) return run;
    // The rows in two leases, the second given halfway
    cyxwiz::RoundFailure failure;
    Check(stages.front()->AddRows(Rows(file, 0, kSteps / 2), failure), what + ": the first rows: " + failure.text);
    for (size_t step = 0; step < kSteps; ++step) {
        if (step == kSteps / 2) {
            Check(stages.front()->StepsReady() == 0, what + ": the first lease's batches are used up");
            Check(stages.front()->AddRows(Rows(file, kSteps / 2, kSteps / 2), failure),
                  what + ": the second rows: " + failure.text);
            Check(stages.front()->StepsReady() == kSteps / 2, what + ": the second lease makes its batches");
        }
        double loss = 0.0;
        if (!TrainStep(stages, loss, what)) return run;
        run.losses.push_back(loss);
    }
    Merge(stages, run, what);
    return run;
}

double Worst(const std::vector<double>& a, const std::vector<double>& b) {
    if (a.size() != b.size()) return std::numeric_limits<double>::infinity();
    double worst = 0.0;
    for (size_t i = 0; i < a.size(); ++i) worst = std::max(worst, std::abs(a[i] - b[i]));
    return worst;
}

double Worst(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return std::numeric_limits<double>::infinity();
    double worst = 0.0;
    for (size_t i = 0; i < a.size(); ++i) worst = std::max(worst, std::abs(static_cast<double>(a[i]) - b[i]));
    return worst;
}

void CompareSplit(const Run& whole, const Run& split, const std::string& what, bool print_steps) {
    if (print_steps) {
        for (size_t s = 0; s < std::min(whole.losses.size(), split.losses.size()); ++s)
            std::printf("    step %2zu  unsplit %.9f  split %.9f  diff %.3g\n", s + 1, whole.losses[s], split.losses[s],
                        std::abs(whole.losses[s] - split.losses[s]));
    }
    const double loss = Worst(whole.losses, split.losses);
    const double value = Worst(whole.values, split.values);
    Check(split.losses.size() == kSteps, what + ": every step trained");
    Check(loss == 0.0, what + ": every step's loss is the unsplit run's (worst " + std::to_string(loss) + ")");
    Check(value == 0.0, what + ": the final values are the unsplit run's (worst " + std::to_string(value) + ")");
    Check(!whole.hash.empty() && split.hash == whole.hash, what + ": the merged layout is the whole model's");
    std::printf("  %s: %zu steps, worst loss %.3g, worst value %.3g, layout %s\n", what.c_str(), split.losses.size(), loss,
                value, split.hash.substr(0, 16).c_str());
}

// The round trainer's own loop (TrainingExecutor) on the same rows and seed:
// its per-step losses and its final values.
void CompareWithRoundTrainer(const std::string& graph, const fs::path& file, const Run& whole, uint64_t seed) {
    SelectTestDevice();
    cyxwiz::RoundFailure failure;
    auto session = cyxwiz::RoundTrainingSession::Open(Request(graph, file), {0, 0}, failure);
    Check(session != nullptr, "the round trainer opens: " + failure.text);
    if (!session) return;
    const cyxwiz::ModelStateLayout layout = session->Layout();
    const std::vector<float> start = session->InitialState();
    Check(layout.exchanged_count == layout.total_count, "the round trainer's model has no frozen values");
    std::vector<double> losses;
    cyxwiz::RoundCallbacks callbacks;
    callbacks.on_progress = [&](uint64_t, uint64_t, double loss) { losses.push_back(loss); };
    cyxwiz::RoundData data;
    data.leases.push_back({file, 0, kSteps * kBatch});
    cyxwiz::RoundBudget budget;
    budget.max_steps = kSteps;
    cyxwiz::RoundOutcome outcome;
    SelectTestDevice();
    Check(session->TrainRound({1, 0, 0}, start, data, budget, callbacks, outcome, failure),
          "the round trainer trains: " + failure.text);
    std::vector<float> final_values(start.size());
    for (size_t i = 0; i < start.size() && i < outcome.delta.size(); ++i) final_values[i] = start[i] - outcome.delta[i];
    Check(layout.hash == whole.hash, "the round trainer's model has the pipeline's layout");
    Check(outcome.steps == kSteps && losses.size() == kSteps, "the round trainer trained every step (" +
                                                                 std::to_string(losses.size()) + " losses)");
    // The round starts from the state it is given; the pipeline from its seed.
    // The round trainer reports the epoch's mean loss so far (summed on the
    // device in float32), not each step's: its last report is compared with
    // the mean of the pipeline's losses.
    double mean = 0.0;
    for (const double step_loss : whole.losses) mean += step_loss;
    mean /= static_cast<double>(std::max<size_t>(1, whole.losses.size()));
    const double reported = losses.empty() ? std::numeric_limits<double>::infinity() : losses.back();
    const double loss = std::abs(reported - mean);
    // The update is (start - final) in float32, so the final values it gives
    // back are within a rounding of the start's size.
    const double value = Worst(whole.values, final_values);
    std::printf("  the round trainer (seed %llu as the pipeline's): epoch mean loss %.9f, the pipeline's %.9f "
                "(diff %.3g), worst final value diff %.3g\n",
                static_cast<unsigned long long>(seed), reported, mean, loss, value);
    Check(loss <= 1e-6 * std::max(1.0, mean), "the pipeline's mean loss is the round trainer's (diff " + std::to_string(loss) + ")");
    Check(value <= 1e-6, "the pipeline's final values are the round trainer's (worst " + std::to_string(value) + ")");
}

// Saved after 10 steps, loaded into stages built anew (with other weights),
// the run goes on as the one that was not stopped.
void CheckResume(const std::string& graph, const fs::path& file, const std::vector<size_t>& cuts, size_t layers,
                 uint64_t seed, const Run& uninterrupted) {
    const std::string what = "resumed at step 10";
    Stages first = OpenStages(graph, file, cuts, layers, seed, what);
    if (first.empty()) return;
    cyxwiz::RoundFailure failure;
    Check(first.front()->AddRows(Rows(file, 0, kSteps / 2), failure), what + ": rows: " + failure.text);
    std::vector<double> losses;
    for (size_t step = 0; step < kSteps / 2; ++step) {
        double loss = 0.0;
        if (!TrainStep(first, loss, what)) return;
        losses.push_back(loss);
    }
    std::vector<std::vector<float>> values(first.size());
    std::vector<std::string> optimizers(first.size());
    for (size_t k = 0; k < first.size(); ++k) {
        std::string error;
        Check(first[k]->SaveState(values[k], optimizers[k], error), what + ": saved: " + error);
    }
    first.clear();

    Stages resumed = OpenStages(graph, file, cuts, layers, seed + 1, what);
    if (resumed.empty()) return;
    for (size_t k = 0; k < resumed.size(); ++k) {
        std::string error;
        Check(resumed[k]->LoadState(values[k], optimizers[k], error), what + ": loaded: " + error);
    }
    Check(resumed.front()->AddRows(Rows(file, kSteps / 2, kSteps / 2), failure), what + ": rows: " + failure.text);
    for (size_t step = kSteps / 2; step < kSteps; ++step) {
        double loss = 0.0;
        if (!TrainStep(resumed, loss, what)) return;
        losses.push_back(loss);
    }
    Run run;
    run.losses = losses;
    Merge(resumed, run, what);
    CompareSplit(uninterrupted, run, what, false);

    // A state that does not fit is refused, and the stage is left as it was.
    std::string error;
    std::vector<float> short_values(values[0].begin(), values[0].end() - 1);
    Check(!resumed[0]->LoadState(short_values, optimizers[0], error) && error.find("values") != std::string::npos,
          "a state of another length is refused (" + error + ")");
    std::vector<float> not_finite = values[0];
    not_finite[3] = std::numeric_limits<float>::quiet_NaN();
    Check(!resumed[0]->LoadState(not_finite, optimizers[0], error) && error.find("finite") != std::string::npos,
          "a state that is not finite is refused (" + error + ")");
    Check(!resumed[0]->LoadState(values[0], "not an optimizer state", error), "a damaged optimizer state is refused (" + error + ")");
}

void CheckRefusals(const std::string& graph, const fs::path& file, size_t layers, uint64_t seed) {
    std::printf("refusals\n");
    Stages stages = OpenStages(graph, file, {2}, layers, seed, "refusals");
    if (stages.size() != 2) return;
    auto& first = *stages[0];
    auto& last = *stages[1];
    using cyxwiz::DataType;
    const std::vector<size_t> input = {kBatch, last.InputShape().at(0)};
    Check(last.InputProblem(DataType::Float32, input).empty(), "the last stage takes the first's output");
    const auto refused = [](const std::string& problem, const std::string& what) {
        Check(!problem.empty(), what + " is refused");
        std::printf("  refused, %s: %s\n", what.c_str(), problem.c_str());
    };
    refused(last.InputProblem(DataType::Float32, {kBatch, input[1] + 1}), "an activation of another width");
    refused(last.InputProblem(DataType::Float32, {kBatch + 1, input[1]}), "an activation of more rows than a batch");
    refused(last.InputProblem(DataType::Int32, input), "an activation that is not float32");
    refused(last.InputProblem(DataType::Float32, {input[1]}), "an activation without its batch dimension");
    refused(first.InputProblem(DataType::Float32, input), "an activation for the first stage");
    refused(last.TargetsProblem(DataType::Int32, {kBatch - 1}, kBatch), "targets for fewer rows than the batch");
    refused(last.TargetsProblem(DataType::Int32, {kBatch, 1000}, kBatch), "more target values a row than the model gives");
    refused(last.TargetsProblem(DataType::Float64, {kBatch}, kBatch), "targets that are float64");
    Check(last.TargetsProblem(DataType::Int32, {kBatch}, kBatch).empty(), "class numbers for each row are taken");
    refused(first.OutputGradientProblem(DataType::Float32, {kBatch, 32}), "a gradient before the forward");
    refused(last.OutputGradientProblem(DataType::Float32, {kBatch, 4}), "an output gradient for the last stage");

    cyxwiz::RoundFailure failure;
    Check(first.AddRows(Rows(file, 0, 1), failure), "rows: " + failure.text);
    cyxwiz::StageTensorBytes activation, targets;
    Check(first.ForwardNext(activation, targets, failure), "a forward: " + failure.text);
    Check(activation.shape == input && activation.type == DataType::Float32 &&
              activation.bytes.size() == kBatch * input[1] * sizeof(float),
          "the activation is float32 [batch, width] with its bytes");
    Check(targets.type == DataType::Int32 && targets.shape == std::vector<size_t>{kBatch} &&
              targets.bytes.size() == kBatch * sizeof(int32_t),
          "the targets are the batch's class numbers, int32");
    refused(first.OutputGradientProblem(DataType::Float32, {kBatch, input[1] + 1}), "a gradient of another shape");
    cyxwiz::StageTensorBytes wrong = activation;
    wrong.shape = {kBatch, input[1] + 1};
    double loss = 0.0;
    Check(!last.LossAndBackward(&wrong, &targets, loss, nullptr, failure), "the last stage refuses a misfit activation");
    Check(!first.ForwardNext(activation, targets, failure) && failure.text.find("no rows") != std::string::npos,
          "a step without rows is refused (" + failure.text + ")");

    SelectTestDevice();
    auto scheduled = cyxwiz::PipelineStageSession::Open(Request(PipelineGraph(kBatch, kGraphSeed, true), file), {{0, 2}, seed}, failure);
    Check(!scheduled && failure.text.find("schedule") != std::string::npos,
          "a graph with a learning-rate schedule is refused (" + failure.text + ")");
    std::printf("  refused, a schedule: %s\n", failure.text.c_str());
    SelectTestDevice();
    auto outside = cyxwiz::PipelineStageSession::Open(Request(PipelineGraph(kBatch, kGraphSeed), file), {{2, layers + 1}, seed}, failure);
    Check(!outside, "a stage past the model's layers is refused (" + failure.text + ")");
    std::printf("  refused, a stage past the layers: %s\n", failure.text.c_str());
}

}  // namespace

int main() {
    const fs::path work = fs::temp_directory_path() / "cyxwiz_pipeline_stage_session_test";
    std::error_code ec;
    fs::remove_all(work, ec);
    fs::create_directories(work);
    const fs::path file = work / "rows.parquet";
    if (!cyxwiz::test::WritePipelineRows(file, kSteps * kBatch)) {
        std::printf("FAIL: the rows could not be written\n");
        return 1;
    }
    const std::string graph = PipelineGraph(kBatch, kGraphSeed);

    // The model's compiled layers, as a job names its cuts
    SelectTestDevice();
    cyxwiz::PreparedGroupJob job;
    cyxwiz::RoundFailure failure;
    Check(cyxwiz::PrepareGroupJob(Request(graph, file), job, failure), "the job prepares: " + failure.text);
    if (failures) return 1;
    const size_t layers = job.config.layers.size();
    std::string names;
    for (const auto& layer : job.config.layers) names += (names.empty() ? "" : ", ") + layer.name;
    std::printf("the graph: %zu layers (%s)\n", layers, names.c_str());
    // The seed the round trainer's worker 0 builds on: the pipeline is given it.
    const uint64_t seed = cyxwiz::TrainingEpochSeed(kGraphSeed, 0) & 0x7fffffffu;

    const Run whole = Train(graph, file, {}, layers, seed, "the whole model as one stage");
    Check(whole.losses.size() == kSteps, "the unsplit run trains every step");
    if (whole.losses.size() == kSteps) {
        double early = 0.0, late = 0.0;
        for (size_t s = 0; s < 5; ++s) early += whole.losses[s] / 5.0;
        for (size_t s = kSteps - 5; s < kSteps; ++s) late += whole.losses[s] / 5.0;
        Check(late < early, "the unsplit run learns (" + std::to_string(early) + " -> " + std::to_string(late) + ")");
        CompareSplit(whole, Train(graph, file, {2}, layers, seed, "cut at {2}"), "cut at {2}", true);
        CompareSplit(whole, Train(graph, file, {1}, layers, seed, "cut at {1}"), "cut at {1}", false);
        CompareSplit(whole, Train(graph, file, {1, 3}, layers, seed, "cut at {1, 3}"), "cut at {1, 3}", false);
        CompareWithRoundTrainer(graph, file, whole, seed);
        CheckResume(graph, file, {2}, layers, seed, whole);
    }
    CheckRefusals(graph, file, layers, seed);

    fs::remove_all(work, ec);
    if (failures) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("pipeline stage sessions: every check passed\n");
    return 0;
}
