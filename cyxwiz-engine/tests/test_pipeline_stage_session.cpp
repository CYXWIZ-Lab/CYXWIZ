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
//  - a stage's state saved after 10 steps goes on as the run that was not
//    stopped, loaded into stages built anew and into stages that trained past
//    it (the checkpoint a pipeline job resumes from);
//  - a state that stops, is damaged or does not fit is never trained on, and
//    one loaded after it is;
//  - a stage's state goes out a tensor at a time and can be stopped anywhere;
//  - a memory cap refuses a stage that needs more, whole model or not, and
//    changes nothing for one that fits;
//  - with each stage's optimizer state in the host's memory the cut model still
//    trains as the unsplit one, a state saved on one side going on at the other;
//  - what a stage refuses: an activation, targets or a gradient that do not
//    fit it, a state that does not fit, and a graph with a schedule.

#include "../src/core/debug_run_paths.h"
#include "../src/core/execution_device_preferences.h"
#include "../src/core/pipeline_stage_session.h"
#include "../src/core/round_training_session.h"
#include "../src/core/sha256_digest.h"
#include "../src/core/training_checkpoint.h"
#include "pipeline_rows_fixture.h"
#include "route_qualification_test_fixture.h"
#include "support/test_device_switch.h"

#include <cyxwiz/cyxwiz.h>
#include <cyxwiz/device.h>
#include <cyxwiz/device_memory.h>

#include <nlohmann/json.hpp>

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

std::string Sha256Of(const std::string& bytes) {
    cyxwiz::Sha256Hasher hasher;
    std::string digest, error;
    Check(hasher.Update(bytes, error) && hasher.Finish(digest, error), "the test hashes: " + error);
    return digest;
}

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

// Whether a stage's cap counts the test device's memory alone: it has its own
bool CapCountsDeviceAlone() {
    const cyxwiz::DeviceInfo info = cyxwiz::Device(cyxwiz::test::ProcessTestDevice().type, cyxwiz::test::ProcessTestDevice().id).GetInfo();
    return info.shares_host_memory_known && !info.shares_host_memory;
}

// Memory that something else on the node takes, where the cap counts it
cyxwiz::Tensor TakeMemory(uint64_t bytes) {
    cyxwiz::Tensor taken(std::vector<size_t>{bytes / sizeof(float)});
    Check(taken.ReadData<float>() != nullptr, "the other memory is taken");
    if (CapCountsDeviceAlone()) taken.MoveToDevice();
    return taken;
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
using Place = cyxwiz::OptimizerStateChoice;

Stages OpenStages(const std::string& graph, const fs::path& file, const std::vector<size_t>& cuts, size_t layers,
                  uint64_t seed, const std::string& what, Place place = Place::Auto) {
    Stages stages;
    for (const auto& range : RangesOf(cuts, layers)) {
        SelectTestDevice();
        cyxwiz::RoundFailure failure;
        auto stage = cyxwiz::PipelineStageSession::Open(Request(graph, file), {range, seed, 0, place}, failure);
        Check(stage != nullptr, what + ": stage " + std::to_string(range.first_layer) + "-" +
                                    std::to_string(range.end_layer) + " opens: " + failure.text);
        if (!stage) return {};
        Check(stage->OptimizerStateInHost() == (place == Place::Host), what + ": the optimizer's state is where it was asked for");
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
    for (auto& stage : stages) {
        ok = stage->Step(failure);
        Check(ok, what + ": an optimizer step: " + failure.text);
        if (!ok) return false;
    }
    return true;
}

// A stage's whole state as SendState gives it, checked against the sizes it
// announces: every value of its layout, each tensor on its own.
bool SaveState(cyxwiz::PipelineStageSession& stage, std::vector<float>& values, std::string& optimizer, std::string& error) {
    std::string state;
    optimizer.clear();
    uint64_t state_bytes = 0, optimizer_bytes = 0;
    int begun = 0;
    size_t tensors = 0;
    cyxwiz::StageStateSink sink;
    sink.begin = [&](uint64_t of_state, uint64_t of_optimizer) {
        state_bytes = of_state;
        optimizer_bytes = of_optimizer;
        ++begun;
        return true;
    };
    sink.state = [&](std::string_view bytes) {
        Check(begun == 1 && optimizer.empty(), "the values come after the sizes and before the optimizer's state");
        state += bytes;
        ++tensors;
        return true;
    };
    sink.optimizer = [&](std::string_view bytes) {
        optimizer += bytes;
        return true;
    };
    if (!stage.SendState(sink, error)) return false;
    Check(state.size() == state_bytes && state_bytes == stage.Layout().total_count * sizeof(float) && optimizer.size() == optimizer_bytes,
          "a stage's state is as long as announced");
    Check(tensors == stage.Layout().segments.size(), "the values come a tensor at a time");
    values.resize(state.size() / sizeof(float));
    std::memcpy(values.data(), state.data(), state.size());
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
        Check(SaveState(*stage, values, optimizer, error), what + ": a stage's state saves: " + error);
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
          const std::string& what, Place place = Place::Auto) {
    Run run;
    Stages stages = OpenStages(graph, file, cuts, layers, seed, what, place);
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

// A state as SendState gave it, given back in pieces that end anywhere, until
// `stop` bytes.
struct StoredState {
    std::string values, optimizer;

    cyxwiz::StageStateSource Source(size_t stop = SIZE_MAX) const {
        cyxwiz::StageStateSource source;
        source.state_bytes = values.size();
        source.optimizer_bytes = optimizer.size();
        source.state_sha256 = Sha256Of(values);
        source.optimizer_sha256 = Sha256Of(optimizer);
        source.read = [bytes = values + optimizer, stop, at = size_t{0}](char* to, size_t count) mutable {
            if (count > std::min(stop, bytes.size()) - at) return false;
            std::memcpy(to, bytes.data() + at, count);
            at += count;
            return true;
        };
        return source;
    }
};

StoredState Store(cyxwiz::PipelineStageSession& stage, const std::string& what) {
    std::vector<float> values;
    StoredState stored;
    std::string error;
    Check(SaveState(stage, values, stored.optimizer, error), what + ": saved: " + error);
    stored.values.assign(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float));
    return stored;
}

// The state of step 10, loaded into stages that go on from there: they end as
// the run that was not stopped. The stages saved keep their optimizer's state at
// `place`, those built anew at `place_anew`.
void CheckResume(const std::string& graph, const fs::path& file, const std::vector<size_t>& cuts, size_t layers,
                 uint64_t seed, const Run& uninterrupted, Place place = Place::Auto, Place place_anew = Place::Auto) {
    using cyxwiz::StageLoad;
    cyxwiz::RoundFailure failure;
    std::vector<StoredState> stored;
    std::vector<double> before;
    // Trains the stages from step 10 to the end and compares.
    const auto go_on = [&](Stages& stages, const std::string& what) {
        for (size_t k = 0; k < stages.size(); ++k) {
            Check(stages[k]->LoadState(stored[k].Source(), failure) == StageLoad::Loaded, what + ": loaded: " + failure.text);
            Check(!stages[k]->AsBuilt(), what + ": a loaded stage is not as it was built");
        }
        Check(stages.front()->StepsReady() == 0, what + ": the rows given before are gone");
        Check(stages.front()->AddRows(Rows(file, kSteps / 2, kSteps / 2), failure), what + ": rows: " + failure.text);
        Run run;
        run.losses = before;
        for (size_t step = kSteps / 2; step < kSteps; ++step) {
            double loss = 0.0;
            if (!TrainStep(stages, loss, what)) return;
            run.losses.push_back(loss);
        }
        Merge(stages, run, what);
        CompareSplit(uninterrupted, run, what, false);
    };

    Stages first = OpenStages(graph, file, cuts, layers, seed, "stopped at step 10", place);
    if (first.empty()) return;
    for (const auto& stage : first) Check(stage->AsBuilt(), "a stage that did nothing is as it was built");
    Check(first.front()->AddRows(Rows(file, 0, kSteps), failure), "rows: " + failure.text);
    for (size_t step = 0; step < kSteps / 2; ++step) {
        double loss = 0.0;
        if (!TrainStep(first, loss, "up to step 10")) return;
        before.push_back(loss);
    }
    for (auto& stage : first) stored.push_back(Store(*stage, "at step 10"));
    // Three steps past it, and half of one more: a drop finds a stage so.
    for (int step = 0; step < 3; ++step) {
        double loss = 0.0;
        if (!TrainStep(first, loss, "past step 10")) return;
    }
    cyxwiz::StageTensorBytes activation, targets;
    Check(first.front()->ForwardNext(activation, targets, failure), "half a step: " + failure.text);
    go_on(first, "taken back to step 10");

    Stages anew = OpenStages(graph, file, cuts, layers, seed + 1, "built anew", place_anew);
    if (anew.empty()) return;
    go_on(anew, "built anew and resumed at step 10");
}

// Whatever goes wrong while a state comes in, nothing trains on what is there.
void CheckBrokenLoads(const std::string& graph, const fs::path& file, size_t layers, uint64_t seed) {
    using cyxwiz::StageLoad;
    Stages stages = OpenStages(graph, file, {}, layers, seed, "broken loads");
    if (stages.empty()) return;
    auto& stage = *stages[0];
    cyxwiz::RoundFailure failure;
    double loss = 0.0;
    Check(stage.AddRows(Rows(file, 0, 2), failure), "rows: " + failure.text);
    if (!TrainStep(stages, loss, "broken loads")) return;
    const StoredState good = Store(stage, "broken loads");
    const auto unusable = [&](const std::string& what) {
        cyxwiz::StageTensorBytes output, targets;
        std::vector<float> values;
        std::string optimizer, error;
        Check(!stage.AddRows(Rows(file, 0, 2), failure) && !stage.ForwardNext(output, targets, failure) && !stage.Step(failure) &&
                  failure.text.find("part of a state") != std::string::npos,
              what + ": the stage does not train (" + failure.text + ")");
        cyxwiz::StageStateSink sink;
        sink.begin = [](uint64_t, uint64_t) { return true; };
        sink.state = sink.optimizer = [](std::string_view) { return true; };
        Check(!stage.SendState(sink, error) && !error.empty(), what + ": nor is its state a checkpoint");
    };
    const size_t whole = good.values.size() + good.optimizer.size();
    for (const size_t stop : {size_t{0}, size_t{5}, good.values.size() / 2, good.values.size(), good.values.size() + 4, whole - 1}) {
        const std::string what = "a state that stops at byte " + std::to_string(stop);
        Check(stage.LoadState(good.Source(stop), failure) == StageLoad::Stopped, what);
        unusable(what);
    }
    // Damaged on the way: a value, one that is no number any more, the
    // optimizer's header (nothing after it can be read) and its last tensor.
    for (const size_t at : {size_t{1}, size_t{3}, good.values.size() + 2, good.values.size() + 30, whole - 2}) {
        StoredState bad = good;
        std::string& part = at < good.values.size() ? bad.values : bad.optimizer;
        char& byte = part[at < good.values.size() ? at : at - good.values.size()];
        byte = at == 3 ? '\x7f' : static_cast<char>(byte ^ 1);
        if (at == 3) bad.values[2] = '\xc0';
        cyxwiz::StageStateSource source = bad.Source();
        source.state_sha256 = Sha256Of(good.values);
        source.optimizer_sha256 = Sha256Of(good.optimizer);
        const std::string what = "a state damaged at byte " + std::to_string(at);
        Check(stage.LoadState(source, failure) == StageLoad::Damaged, what);
        unusable(what);
    }
    // What it was sent as, and not this stage's.
    const auto refused = [&](const StoredState& bad, const std::string& what, const std::string& why) {
        Check(stage.LoadState(bad.Source(), failure) == StageLoad::Failed && failure.text.find(why) != std::string::npos,
              what + " is refused (" + failure.text + ")");
    };
    StoredState bad = good;
    bad.values.resize(bad.values.size() - 4);
    refused(bad, "a state of another length", "bytes of values");
    bad = good;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::memcpy(bad.values.data() + 12, &nan, sizeof(nan));
    refused(bad, "a state that is not finite", "finite");
    bad = good;
    bad.optimizer = "not an optimizer state";
    refused(bad, "what is not an optimizer's state", "header is invalid");
    bad.optimizer.clear();
    refused(bad, "no optimizer's state", "header is invalid");
    unusable("a state that does not fit");

    // The whole of it after all that: the stage goes on, as one that had no trouble.
    Check(stage.LoadState(good.Source(), failure) == StageLoad::Loaded, "loaded after the broken ones: " + failure.text);
    const StoredState again = Store(stage, "loaded after the broken ones");
    Check(again.values == good.values && again.optimizer == good.optimizer, "a loaded state is given back as it was");
    Check(stage.AddRows(Rows(file, 1, 1), failure) && TrainStep(stages, loss, "after the broken loads"), "the stage trains on: " + failure.text);
}

// Stages with a tensor large enough for its moments to go to the host's memory
// (1024 x 1024, 4 MiB): cut or not, and resumed on either side, they train as
// the whole model with them on the device.
void CheckStateInHost(const fs::path& file, size_t layers, uint64_t seed) {
    const std::string graph = PipelineGraph(kBatch, kGraphSeed, false, 1024);
    const Run whole = Train(graph, file, {}, layers, seed, "the wide model on the device", Place::Device);
    if (whole.losses.size() != kSteps) return;
    const auto in_host = [&](const std::vector<size_t>& cuts, const std::string& what) {
        CompareSplit(whole, Train(graph, file, cuts, layers, seed, what, Place::Host), what, false);
    };
    in_host({}, "unsplit, state in the host's memory");
    in_host({2}, "cut at {2}, state in the host's memory");
    in_host({1, 3}, "cut at {1, 3}, state in the host's memory");
    CheckResume(graph, file, {2}, layers, seed, whole, Place::Host, Place::Host);
    CheckResume(graph, file, {2}, layers, seed, whole, Place::Host, Place::Device);
    CheckResume(graph, file, {2}, layers, seed, whole, Place::Device, Place::Host);

    // An optimizer that cannot is refused by its name, and trains where it can
    auto sgd = nlohmann::json::parse(graph);
    for (auto& node : sgd["nodes"])
        if (node["type"] == static_cast<int>(gui::NodeType::Adam)) node["type"] = static_cast<int>(gui::NodeType::SGD);
    for (const Place place : {Place::Host, Place::Auto}) {
        SelectTestDevice();
        cyxwiz::RoundFailure failure;
        const auto stage = cyxwiz::PipelineStageSession::Open(Request(sgd.dump(), file), {{0, layers}, seed, 0, place}, failure);
        if (place == Place::Auto) Check(stage && !stage->OptimizerStateInHost(), "SGD opens with its state on the device: " + failure.text);
        else Check(!stage && failure.kind == cyxwiz::TrainingFailureKind::Refused && failure.text.find("SGD cannot") != std::string::npos,
                   "SGD in the host's memory is refused (" + failure.text + ")");
    }
}

// A stage of a few megabytes under a cap: taking a state back holds less than
// training did, and one that finds the memory gone stops and says so.
void CheckLoadMemory(const fs::path& file, uint64_t seed, Place place) {
    const std::string graph = PipelineGraph(kBatch, kGraphSeed, false, 1024);
    SelectTestDevice();
    cyxwiz::PreparedGroupJob job;
    cyxwiz::RoundFailure failure;
    Check(cyxwiz::PrepareGroupJob(Request(graph, file), job, failure), "the wide job prepares: " + failure.text);
    const size_t layers = job.config.layers.size();
    constexpr uint64_t kCap = 512ull << 20;
    const auto open = [&] {
        SelectTestDevice();
        return cyxwiz::PipelineStageSession::Open(Request(graph, file), {{0, layers}, seed, kCap, place}, failure);
    };
    Stages trained;
    trained.push_back(open());
    Check(trained[0] != nullptr, "the wide stage opens: " + failure.text);
    if (!trained[0]) return;
    Check(trained[0]->AddRows(Rows(file, 0, 2), failure), "rows: " + failure.text);
    double loss = 0.0;
    if (!TrainStep(trained, loss, "the wide stage") || !TrainStep(trained, loss, "the wide stage")) return;
    const StoredState stored = Store(*trained[0], "the wide stage");
    const uint64_t training_peak = trained[0]->PeakMemoryBytes();
    // Into the stage that trained: its gradients are still there. Training held
    // more, so what loading holds is read as the state comes in.
    uint64_t loading = 0;
    cyxwiz::StageStateSource source = stored.Source();
    source.read = [&loading, read = source.read](char* to, size_t count) {
        loading = std::max<uint64_t>(loading, cyxwiz::ReadDeviceMemoryHeld().allocated_bytes + cyxwiz::MemoryManager::GetAllocatedBytes());
        return read(to, count);
    };
    Check(trained[0]->LoadState(source, failure) == cyxwiz::StageLoad::Loaded, "the wide state loads: " + failure.text);
    const uint64_t after = trained[0]->PeakMemoryBytes();
    trained.clear();
    auto anew = open();
    if (!anew) return;
    const uint64_t built = anew->PeakMemoryBytes();
    Check(anew->LoadState(stored.Source(), failure) == cyxwiz::StageLoad::Loaded, "the wide state loads into a new stage: " + failure.text);
    std::printf("  the wide stage%s: state %llu bytes, estimate %llu, most held: training %llu, then loading %llu; a new one: built %llu, loading %llu\n",
                place == Place::Host ? ", optimizer state in the host's memory" : "",
                static_cast<unsigned long long>(stored.values.size() + stored.optimizer.size()),
                static_cast<unsigned long long>(anew->EstimatedMemoryBytes()), static_cast<unsigned long long>(training_peak),
                static_cast<unsigned long long>(loading), static_cast<unsigned long long>(built),
                static_cast<unsigned long long>(anew->PeakMemoryBytes()));
    Check(after <= std::max(training_peak, anew->EstimatedMemoryBytes()), "taking a state back holds no more than training may");
    // The state, the gradients (as large as the values) and one more tensor (4 MiB): the old moments are gone.
    Check(loading < 2 * stored.values.size() + stored.optimizer.size() + (5ull << 20), "the state before is dropped first");
    // The state and one more tensor: no second copy of the moments.
    Check(anew->PeakMemoryBytes() < stored.values.size() + stored.optimizer.size() + (5ull << 20),
          "a state on its way in is not held beside itself");

    const cyxwiz::Tensor other = TakeMemory(kCap);
    Check(anew->LoadState(stored.Source(), failure) == cyxwiz::StageLoad::Failed &&
              failure.kind == cyxwiz::TrainingFailureKind::OutOfMemory,
          "a state over the cap stops (" + failure.text + ")");
}

// Any sink call that returns false stops a state being sent, without an error;
// the stage then sends it whole and trains on.
void CheckStoppedState(const std::string& graph, const fs::path& file, size_t layers, uint64_t seed) {
    Stages stages = OpenStages(graph, file, {}, layers, seed, "a stopped state");
    if (stages.empty()) return;
    cyxwiz::RoundFailure failure;
    Check(stages[0]->AddRows(Rows(file, 0, 2), failure), "rows: " + failure.text);
    double loss = 0.0;
    if (!TrainStep(stages, loss, "a stopped state")) return;
    std::vector<float> values, again;
    std::string optimizer, optimizer_again, error;
    Check(SaveState(*stages[0], values, optimizer, error), "a state saves: " + error);
    for (int stop = 0; stop < 12; ++stop) {
        int calls = 0;
        const auto go_on = [&] { return calls++ != stop; };
        cyxwiz::StageStateSink sink;
        sink.begin = [&](uint64_t, uint64_t) { return go_on(); };
        sink.state = [&](std::string_view) { return go_on(); };
        sink.optimizer = [&](std::string_view) { return go_on(); };
        Check(!stages[0]->SendState(sink, error) && error.empty() && calls == stop + 1,
              "a state stopped at call " + std::to_string(stop) + " ends there (" + std::to_string(calls) + " calls)");
    }
    Check(SaveState(*stages[0], again, optimizer_again, error) && again == values && optimizer_again == optimizer,
          "the state after a stopped one is the same");
    Check(TrainStep(stages, loss, "after a stopped state"), "the stage trains on");
}

// A cap on the stage's memory: one that is not enough refuses the stage before
// it is built, with both figures; one that is enough changes no value.
void CheckMemoryCap(const std::string& graph, const fs::path& file, size_t layers, uint64_t seed) {
    const auto open = [&](cyxwiz::ModelStageRange range, uint64_t cap, cyxwiz::RoundFailure& failure) {
        SelectTestDevice();
        return cyxwiz::PipelineStageSession::Open(Request(graph, file), {range, seed, cap}, failure);
    };
    cyxwiz::RoundFailure failure;
    constexpr uint64_t kEnough = 64ull << 20;  // for a model of about a thousand values
    auto whole = open({0, layers}, kEnough, failure);
    Check(whole != nullptr, "a stage under its cap opens: " + failure.text);
    if (!whole) return;
    const uint64_t estimate = whole->EstimatedMemoryBytes();
    std::printf("  the whole model's estimate: %llu bytes, held after the build: %llu\n",
                static_cast<unsigned long long>(estimate), static_cast<unsigned long long>(whole->PeakMemoryBytes()));
    // Weights, gradients, two moments and the new weights of a step at least.
    const uint64_t values = whole->Layout().total_count;
    Check(estimate > values * 4 * 5 && estimate < values * 4 * 20, "the estimate counts weights, gradients, moments and the step");
    auto free_stage = open({0, layers}, 0, failure);
    // A device with memory of its own: estimated to choose the optimizer state's place
    Check(free_stage && free_stage->EstimatedMemoryBytes() == (CapCountsDeviceAlone() ? estimate : 0),
          "without a cap only the choice of the optimizer state's place is estimated");
    std::vector<double> capped_losses, free_losses;
    std::vector<float> capped_values, free_values;
    std::string capped_optimizer, free_optimizer, error;
    const auto train = [&](std::unique_ptr<cyxwiz::PipelineStageSession> stage, std::vector<double>& losses,
                           std::vector<float>& final_values, std::string& optimizer) {
        Stages alone;
        alone.push_back(std::move(stage));
        Check(alone[0]->AddRows(Rows(file, 0, 5), failure), "rows: " + failure.text);
        for (int step = 0; step < 5; ++step) {
            double loss = 0.0;
            if (!TrainStep(alone, loss, "under a cap")) return;
            losses.push_back(loss);
        }
        Check(alone[0]->PeakMemoryBytes() > 0, "what the stage held was read");
        Check(SaveState(*alone[0], final_values, optimizer, error), "saved: " + error);
    };
    train(std::move(whole), capped_losses, capped_values, capped_optimizer);
    if (free_stage) train(std::move(free_stage), free_losses, free_values, free_optimizer);
    Check(!capped_losses.empty() && capped_losses == free_losses && capped_values == free_values && capped_optimizer == free_optimizer,
          "a cap that is not reached changes no value");

    // The estimate held, but the memory is not there: something on this node
    // takes it. The next phase of a step sees it and stops.
    if (auto stage = open({0, layers}, kEnough, failure)) {
        Check(stage->AddRows(Rows(file, 0, 1), failure), "rows: " + failure.text);
        const cyxwiz::Tensor other = TakeMemory(kEnough);
        cyxwiz::StageTensorBytes output, targets;
        Check(!stage->ForwardNext(output, targets, failure) && failure.kind == cyxwiz::TrainingFailureKind::OutOfMemory,
              "a stage over its cap while training stops");
        Check(failure.text.find("holds") != std::string::npos && failure.text.find("this node allows 64 MB") != std::string::npos,
              "with what it holds and what is allowed (" + failure.text + ")");
        std::printf("  stopped, over the cap while training: %s\n", failure.text.c_str());
    } else {
        Check(false, "a stage under its cap opens: " + failure.text);
    }

    // The same rule for the whole model and for a stage of it.
    for (const cyxwiz::ModelStageRange range : {cyxwiz::ModelStageRange{0, layers}, cyxwiz::ModelStageRange{2, layers}}) {
        auto refused = open(range, 8192, failure);
        Check(!refused && failure.kind == cyxwiz::TrainingFailureKind::OutOfMemory, "a stage over its cap is refused");
        Check(failure.text.find("need about") != std::string::npos && failure.text.find("this node allows") != std::string::npos,
              "with what it needs and what is allowed (" + failure.text + ")");
        std::printf("  refused, over the cap: %s\n", failure.text.c_str());
    }
    // One layer's weights alone (32 x 8 float32) over the cap: nothing is built to find out.
    auto refused = open({0, layers}, 512, failure);
    Check(!refused && failure.kind == cyxwiz::TrainingFailureKind::OutOfMemory && failure.text.find("alone") != std::string::npos,
          "a layer over the cap by itself is refused (" + failure.text + ")");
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
    // What a stage holds on its device is read only from a backend that was started.
    if (!cyxwiz::Initialize()) {
        std::printf("FAIL: the backend did not start\n");
        return 1;
    }
    const fs::path work = fs::temp_directory_path() / "cyxwiz_pipeline_stage_session_test";
    std::error_code ec;
    fs::remove_all(work, ec);
    fs::create_directories(work);
    // Not among the runs of this computer's Engine
    const cyxwiz::ScopedDebugRunRootOverrideForTesting runs(work / "runs");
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
    CheckStoppedState(graph, file, layers, seed);
    CheckBrokenLoads(graph, file, layers, seed);
    CheckStateInHost(file, layers, seed);
    CheckLoadMemory(file, seed, Place::Auto);
    CheckLoadMemory(file, seed, Place::Host);
    CheckMemoryCap(graph, file, layers, seed);
    CheckRefusals(graph, file, layers, seed);

    fs::remove_all(work, ec);
    if (failures) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("pipeline stage sessions: every check passed\n");
    return 0;
}
