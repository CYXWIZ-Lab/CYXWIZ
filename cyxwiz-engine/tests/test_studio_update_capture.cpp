// Exercise the real training path and read back the small update attachment.
// --benchmark compares identical runs with backward history on both sides.
#include "oracle/training_oracle_test.h"
#include "core/arrow_dataset.h"
#include "core/backward_history.h"
#include "core/debug_run_paths.h"
#include "core/graph_compiler.h"
#include "core/graph_node_factory.h"
#include "core/studio_live_debug.h"
#include "core/studio_recording.h"
#include "core/training_executor.h"
#include "core/training_trace_collector.h"
#include "core/update_history.h"
#include "core/rolling_capture.h"
#include <thread>

#include <arrayfire.h>
#include <arrow/api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace history = cyxwiz::update_history;
using Clock = std::chrono::steady_clock;
using Weights = std::map<std::string, std::vector<float>>;

void Require(bool pass, const std::string& why) {
    if (!pass) throw std::runtime_error(why);
}

struct Example {
    cyxwiz::TrainingConfiguration config;
    std::shared_ptr<cyxwiz::ArrowDataset> dataset;
    std::string recording;
    int trunk = -1;
};

// Match the size of a small classification graph without needing files installed
// alongside the test. Change node/pin IDs from the shipped examples.
Example Build(const fs::path& root, bool two_heads, int epochs) {
    constexpr auto name = "update_rows";
    const int rows = two_heads ? 192 : 48;
    std::vector<std::shared_ptr<arrow::Field>> fields;
    std::vector<std::shared_ptr<arrow::Array>> columns;
    for (int j = 0; j <= 8; ++j) {
        arrow::FloatBuilder column;
        for (int i = 0; i < rows; ++i) {
            const int label = i % 4;
            const float x = static_cast<float>((i * 37 + j * 17) % 101) / 101.f + (j == label ? 1.f : 0.f);
            Require(column.Append(j == 8 ? static_cast<float>(label) : x).ok(), "append row");
        }
        fields.push_back(arrow::field(j == 8 ? "label" : "x" + std::to_string(j), arrow::float32()));
        std::shared_ptr<arrow::Array> values;
        Require(column.Finish(&values).ok(), "finish column");
        columns.push_back(std::move(values));
    }
    std::vector<gui::MLNode> nodes;
    std::vector<gui::NodeLink> links;
    int next_node = 31, next_pin = 401;
    auto add = [&](gui::NodeType type, const char* label) {
        nodes.push_back(gui::CreateGraphNode(type, label, next_node, next_pin));
        return nodes.size() - 1;
    };
    auto wire = [&](size_t from, size_t to, size_t pin = 0) {
        const auto& a = nodes.at(from);
        const auto& b = nodes.at(to);
        links.push_back({static_cast<int>(links.size()) + 1, a.id, a.outputs.at(pin).id, b.id, b.inputs.at(pin).id});
    };
    using Type = gui::NodeType;
    const auto input = add(Type::DataInput, "Samples");
    gui::RebuildDataBoundaryPins(nodes[input], true, next_pin);
    nodes[input].parameters = {{"dataset_name", name}, {"shape", "[8]"}};
    const auto trunk = add(Type::Dense, "Features");
    nodes[trunk].parameters["units"] = "16";
    const auto gate = add(Type::ReLU, "Gate");
    wire(input, trunk);
    wire(trunk, gate);
    const auto optimizer = add(two_heads ? Type::Adam : Type::SGD, "Update");
    if (!two_heads) nodes[optimizer].parameters["momentum"] = "0";
    for (int h = 0; h < (two_heads ? 2 : 1); ++h) {
        const auto head = add(Type::Dense, h ? "Second" : "First");
        nodes[head].parameters["units"] = "4";
        const auto loss = add(Type::CrossEntropyLoss, h ? "Auxiliary loss" : "Main loss");
        nodes[loss].parameters["loss_weight"] = h ? "0.3" : "1";
        wire(gate, head);
        wire(head, loss);
        wire(input, loss, 1);
        wire(loss, optimizer);
    }

    cyxwiz::GraphCompiler compiler;
    auto config = compiler.Compile(nodes, links, true);
    if (!config.is_valid)
        for (const auto& issue : config.issues) std::cerr << issue.node_name << ": " << issue.message << '\n';
    Require(config.is_valid && (!two_heads || config.losses.size() == 2), "compile the training graph");
    config.dataset_name = name;
    config.epochs = epochs;
    config.batch_size = 32;
    config.learning_rate = 0.005f;
    config.train_ratio = 1;
    config.val_ratio = config.test_ratio = 0;
    config.shuffle = config.dataset_roles.policy.shuffle = false;
    config.model_seed = 52;
    config.num_workers = config.early_stopping_patience = config.log_interval = 0;
    config.save_best_checkpoint = false;
    config.checkpoint_dir = (root / "checkpoints").string();
    if (!two_heads) {
        config.grad_accum_steps = 2;
        config.regularization_l1 = .01f;
        config.regularization_l2 = .025f;
        config.grad_clip_norm = .05f;
    }
    return {std::move(config), std::make_shared<cyxwiz::ArrowDataset>(
                arrow::Table::Make(arrow::schema(fields), columns), name),
            cyxwiz::RecordStudioGraph(root, 67, nodes, links).Encode(), nodes[trunk].id};
}

struct Result {
    Weights parameters;
    double elapsed_ms = 0, capture_ms = 0;
    size_t allocated = 0, in_use = 0, payload = 0, max_value_bytes = 0;
    uint64_t rss = 0, reads = 0, read_bytes = 0;
};

void CheckCapture(const Example& example, const history::Step& capture, const Weights& final) {
    const int epoch = capture.epoch;
    const bool two_heads = example.config.losses.size() == 2;
    const int start = (epoch - 1) * (two_heads ? 6 : 1);
    Require(capture.before_step == start && capture.after_step == start + 1 && capture.batch == 1,
            "wrong step alignment");
    Require(capture.accumulated == (two_heads ? 1 : 2) && capture.last_batch == capture.accumulated,
            "wrong accumulation interval");
    const auto found = std::find_if(capture.parameters.begin(), capture.parameters.end(),
        [&](const auto& p) { return p.node == example.trunk && p.shape == std::vector<size_t>{16, 8}; });
    Require(found != capture.parameters.end(), "missing shared Dense weights: " + capture.note);
    const auto& p = *found;
    Require(p.before.size() == 128 && p.after.size() == 128 && p.gradient.size() == 128 && p.applied.size() == 128,
            "incomplete parameter capture: " + p.note);
    if (two_heads) {
        size_t checked = 0;
        for (const auto& param : capture.parameters) {
            if (param.node != example.trunk) continue;
            const auto attr = capture.branches.find(param.name);
            Require(attr != capture.branches.end(), "missing branch capture: " + param.name + " " + capture.branch_note);
            const auto& a = attr->second;
            Require(a.heads.size() == 2 && a.node == param.node && a.module == param.module && a.call == param.call,
                    "branch attachment identity");
            const auto n = param.before.size();
            Require(a.heads[0].loss != a.heads[1].loss && a.heads[0].gradient.size() == n &&
                    a.heads[1].gradient.size() == n && param.gradient.size() == n, "two full branch gradients");
            Require(std::abs(std::min(a.heads[0].weight, a.heads[1].weight) - 0.3) < 1.e-6 &&
                    std::max(a.heads[0].weight, a.heads[1].weight) == 1., "head weights");
            Require(param.step == capture.after_step, "Adam step is per parameter");
            Require(epoch == 1 || (param.first.size() == n && param.second.size() == n), "Adam moments");
            for (size_t i = 0; i < n; ++i) {
                const float total = a.heads[0].gradient[i] + a.heads[1].gradient[i];
                Require(std::abs(total - param.gradient[i]) <= 1.e-6f + 1.e-5f * std::abs(param.gradient[i]),
                        "branch sum " + param.name + " at offset " + std::to_string(i));
            }
            ++checked;
        }
        Require(checked == 2, "shared weight and bias");
    } else {
        Require(p.batches.size() == 2 && p.batches[0].weight == 32 && p.batches[1].weight == 16,
                "uneven batch target counts");
        Require(capture.norm > capture.clip && capture.clip > 0 && capture.l1 > 0 && capture.l2 > 0,
                "regularization and global clipping active");
        for (size_t i = 0; i < p.gradient.size(); ++i) {
            const float target = (2 * p.batches[0].gradient.at(i) + p.batches[1].gradient.at(i)) / 3;
            Require(std::abs(target - p.gradient[i]) < 1.e-5, "target-weighted gradient");
            const double w = p.before[i];
            const double penalty = capture.l1 * ((w > 0) - (w < 0)) + 2 * capture.l2 * w;
            const double scaled = (target + penalty) * capture.clip / (capture.norm + 1.e-6);
            Require(std::abs(scaled - p.applied[i]) < 1.e-5, "penalty then clipping");
            Require(std::abs(p.after[i] - (w - capture.lr * scaled)) < 1.e-5, "applied SGD step");
        }
        if (epoch == example.config.epochs)
            Require(p.after == final.at(p.name), "saved endpoint equals the final model");
    }
}

enum class Scenario { Update, Rolling, Waiting };

Result Train(const Example& example, bool enabled, bool observe, Scenario scenario) {
    const bool rolling_test = scenario != Scenario::Update;
    const bool awaiting = scenario == Scenario::Waiting;
    cyxwiz::test::PinTrainingDevice();
    const auto& config = example.config;
    cyxwiz::TrainingExecutor executor(config, cyxwiz::RunBatchers::Table(example.dataset, "label"));
    auto marker = cyxwiz::LiveMarker{};
    if (rolling_test) {
        marker.graph = cyxwiz::StudioRecording::Decode(example.recording);
        const auto* node = marker.graph.Find(example.trunk);
        Require(node && !node->pins.empty(), "missing recorded trunk");
        const auto out = std::find_if(node->pins.begin(), node->pins.end(), [](const auto& pin){return pin[0] == 1;});
        Require(out != node->pins.end(), "missing recorded output");
        const auto layer = std::find_if(config.layers.begin(), config.layers.end(), [&](const auto& l){
            return l.node_id == example.trunk;
        });
        Require(layer != config.layers.end(), "compiled trunk");
        marker.watches.push_back({example.trunk, size_t(layer-config.layers.begin()), true,
                                  {awaiting ? 2 : 0}, (*out)[1], false, 1});
    }
    auto live = std::make_shared<cyxwiz::StudioLiveDebug>(std::move(marker), true);
    live->record_updates = enabled && !rolling_test;
    if (rolling_test && enabled)
        live->rolling = std::make_shared<cyxwiz::rolling::Recorder>(live->Marker().watches.front(),
                                                                   cyxwiz::rolling::Plan{});
    if (rolling_test && !enabled && !awaiting) live->Release(false);
    executor.SetStudioDebug(example.recording, live);
    cyxwiz::TrainingExecutor::LayerSnapshotSchedule schedule;
    schedule.source_count = 1;
    schedule.every_epochs = config.epochs > 2 ? 3 : 1;
    schedule.options.selection.project = "update-capture";
    schedule.keep_runs = 16;
    executor.EnableLayerSnapshots(schedule);

    // Sample the allocator on the training thread only during warm-up.
    Result result;
    cyxwiz::EpochCallback observer;
    if (observe) observer = [&](int, float, float, float, float, float) {
        size_t allocated, buffers, in_use, active;
        af::deviceMemInfo(&allocated, &buffers, &in_use, &active);
        result.allocated = std::max(result.allocated, allocated);
        result.in_use = std::max(result.in_use, in_use);
    };

    std::jthread controls;
    if (rolling_test && enabled && !awaiting) {
        controls = std::jthread([live](std::stop_token stop) {
            const auto deadline = Clock::now()+std::chrono::seconds(60);
            while (!stop.stop_requested() && Clock::now() < deadline) {
                if (live->Read().paused) {
                    live->Release(false, true);
                    if (live->Read().paused) live->Release(false);
                    return;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            if (!stop.stop_requested()) live->Release(false);
        });
    }
    const auto begin = Clock::now();
    executor.Train(config.epochs, config.batch_size, nullptr, std::move(observer), nullptr);
    const auto metrics = executor.GetMetrics();
    Require(metrics.terminal_status == "completed", "training failed: " + metrics.terminal_reason);
    Require(metrics.optimizer_step_count == config.epochs * (config.losses.size() == 2 ? 6 : 1),
            "wrong optimizer step count: " + std::to_string(metrics.optimizer_step_count));
    auto model = executor.ReleaseModel();
    Require(model != nullptr, "missing model");
    for (const auto& [name, tensor] : model->GetParameters()) {
        const auto* v = tensor.ReadData<float>();
        result.parameters[name].assign(v, v + tensor.NumElements());
    }
    result.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - begin).count();

    const auto trace = cyxwiz::TrainingTraceCollector::Instance().Snapshot();
    for (const auto& event : trace.recent_events)
        result.rss = std::max(result.rss, event.process_resident_memory_bytes);
    for (const auto& group : trace.arrayfire_host_sync_groups) {
        if (group.operation != (rolling_test ? "StudioRollingCapture" : "StudioExplainUpdate")) continue;
        result.reads += group.event_count;
        result.read_bytes += group.bytes;
    }
    const auto snapshots = executor.LayerSnapshots();
    Require(!snapshots.empty(), "missing saved layer snapshots");
    const auto& run = snapshots.back().run_id;
    if (rolling_test) {
        const auto saved = cyxwiz::rolling::Load(run, live->Marker().graph);
        Require(bool(saved) == (enabled && !awaiting), "wrong rolling attachment");
        if (enabled) {
            const auto w = live->rolling->Read();
            result.capture_ms = w.capture_ms + w.save_ms;
            result.elapsed_ms -= w.paused_ms;
            result.max_value_bytes = w.Used();
            if (awaiting) {
                Require(w.state == cyxwiz::rolling::State::Clear && w.rows.size()==7 && w.Earlier()==6 &&
                        w.dropped == size_t(config.epochs*6-7) && w.bytes == size_t(4*config.epochs*6),
                        "unmatched watch did not rotate");
            } else {
                Require(saved && saved->state == cyxwiz::rolling::State::Complete && saved->hit == 0 &&
                        saved->Later()==2 && saved->rows[2].batch==3 && saved->values &&
                        saved->values->size()==64 && saved->target.backward &&
                        saved->rows[0].value==saved->values->front() && w.saved, "saved trigger or follow-up");
                result.payload=fs::file_size(cyxwiz::GetDebugRunStoreRoot()/run/"rolling.bin");
                Require(result.payload == w.Used(), "rolling byte count");
                auto stale = live->Marker().graph;
                ++stale.revision;
                Require(!cyxwiz::rolling::Load(run, stale), "wrong graph accepted");
            }
            std::cout << "rolling measured_ms=" << w.capture_ms << " save_ms=" << w.save_ms
                      << " excluded_pause_ms=" << w.paused_ms << " reads=" << w.reads << " bytes=" << w.bytes
                      << " used=" << w.Used() << " dropped=" << w.dropped << std::endl;
        }
        return result;
    }
    const auto layers = cyxwiz::GetDebugRunStoreRoot() / run / "layers";
    for (int epoch = 1; epoch <= config.epochs; ++epoch) {
        const auto file = layers / ("update-" + std::to_string(epoch) + ".cbor");
        if (epoch <= cyxwiz::backward_history::kEpochs) {
            const auto backward = cyxwiz::backward_history::Load(run, epoch);
            Require(backward && !backward->events.empty(), "ordinary backward evidence missing");
        }
        if (!enabled || epoch > history::kEpochs) {
            Require(!fs::exists(file), "unexpected optimizer step file");
            continue;
        }
        const auto saved = history::Load(run, epoch);
        Require(saved && saved->revision == 67, "missing step or wrong graph revision at epoch " + std::to_string(epoch));
        CheckCapture(example, *saved, result.parameters);
        result.capture_ms += saved->capture_ms;
        result.payload += fs::file_size(file);
        result.max_value_bytes = std::max(result.max_value_bytes, saved->bytes);
    }
    return result;
}

double MaxDelta(const Weights& a, const Weights& b) {
    Require(!a.empty() && a.size() == b.size(), "parameter count changed");
    double largest = 0;
    for (const auto& [name, values] : a) {
        const auto& other = b.at(name);
        Require(values.size() == other.size(), "parameter shape changed");
        for (size_t i = 0; i < values.size(); ++i) {
            const double d = std::abs(values[i] - other[i]);
            Require(std::isfinite(d) && d <= 1.e-5 * (1. + std::abs(values[i])),
                    "capture changed " + name + " at offset " + std::to_string(i) + " by " + std::to_string(d));
            largest = std::max(largest, d);
        }
    }
    return largest;
}

void Check(const Example& example, bool benchmark, Scenario scenario = Scenario::Update) {
    const auto off = Train(example, false, true, scenario);
    const auto on = Train(example, true, true, scenario);
    std::cout << "update_capture heads=" << example.config.losses.size() << " epochs=" << example.config.epochs
              << " max_abs_delta=" << MaxDelta(off.parameters, on.parameters)
              << " epoch_reserved_off_on=" << off.allocated << "/" << on.allocated
              << " epoch_in_use_off_on=" << off.in_use << "/" << on.in_use
              << " max_step_value_bytes=" << on.max_value_bytes << " stored_bytes=" << on.payload
              << " update_host_reads_off_on=" << off.reads << "/" << on.reads
              << " update_read_bytes_off_on=" << off.read_bytes << "/" << on.read_bytes << std::endl;
    if (!benchmark) return;

    std::array<double, 5> baseline{}, recorded{}, overhead{}, capture{};
    for (size_t i = 0; i < baseline.size(); ++i) {
        Result pair[2];
        for (int pass = 0; pass < 2; ++pass) {
            const bool enabled = (i + pass) % 2 != 0;
            pair[enabled] = Train(example, enabled, false, scenario);
            MaxDelta((enabled ? on : off).parameters, pair[enabled].parameters);
        }
        baseline[i] = pair[0].elapsed_ms;
        recorded[i] = pair[1].elapsed_ms;
        overhead[i] = 100 * (recorded[i] / baseline[i] - 1.);
        capture[i] = pair[1].capture_ms;
        std::cout << "update_capture pair=" << i + 1 << " train_ms_off_on=" << baseline[i] << "/" << recorded[i]
                  << " capture_ms=" << capture[i] << " sampled_rss_off_on=" << pair[0].rss << "/" << pair[1].rss
                  << " max_abs_delta=" << MaxDelta(pair[0].parameters, pair[1].parameters) << std::endl;
    }
    auto median = [](auto values) {
        std::sort(values.begin(), values.end());
        return values[values.size() / 2];
    };
    std::cout << "update_capture median_ms_off_on=" << median(baseline) << "/" << median(recorded)
              << " median_paired_pct=" << median(overhead) << " median_capture_ms=" << median(capture) << std::endl;
}
}  // namespace

int main(int argc, char** argv) try {
    const bool rolling = argc >= 2 && std::string(argv[1]) == "--rolling";
    const bool benchmark = argc >= 2 && std::string(argv[argc-1]) == "--benchmark";
    Require(rolling || benchmark || argc == 1, "usage: test_studio_update_capture [--rolling] [--benchmark]");
    const auto root = fs::temp_directory_path() / ("cyxwiz-update-" + std::to_string(Clock::now().time_since_epoch().count()));
    Require(fs::create_directory(root), "create temporary test directory");
    {
        cyxwiz::ScopedDebugRunRootOverrideForTesting isolated(root / "debug_runs");
        if (!cyxwiz::test::BeginTrainingOracleTest("test_studio_update_capture")) return 1;
        if (rolling) {
            const auto graph = Build(root, true, benchmark ? 9 : 2);
            std::cout << "Rolling: unobserved baseline vs first hit and two later batches" << std::endl;
            Check(graph, benchmark, Scenario::Rolling);
            std::cout << "Rolling: same nonfinite watch, without and with recording" << std::endl;
            Check(graph, benchmark, Scenario::Waiting);
        } else {
            Check(Build(root, false, 1), false);
            Check(Build(root, true, benchmark ? history::kEpochs + 1 : 2), benchmark);
        }
        const auto problem = cyxwiz::test::TrainingDeviceProblem();
        Require(problem.empty(), problem);
    }
    fs::remove_all(root);
    return 0;
} catch (const std::exception& e) {
    std::cerr << "update_capture FAILED: " << e.what() << '\n';
    return 1;
}
