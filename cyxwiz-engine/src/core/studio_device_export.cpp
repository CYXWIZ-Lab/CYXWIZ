#include "studio_device_export.h"
#include "studio_device_onnx.h"
#include "studio_replay_detail.h"
#include "studio_pin_binding.h"
#include "studio_capture_device.h"
#include "execution_device_context.h"
#include "graph_model.h"
#include "debug_host_read.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace cyxwiz::device_compare {
namespace {
using namespace controlled::detail;
using Role = CapturedTensorRole;
using Clock = std::chrono::steady_clock;
using std::to_string;
double Since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}
std::vector<float> Copy(const Tensor& v) {
    const auto* first = v.ReadData<float>();
    return {first, first + v.NumElements()};
}
// Explicitly scoped probes may start at one saved input, including the classifier
// on a sequence graph. They never certify the upstream operations.
size_t Single(controlled::Result& plan, controlled::Source s, const StudioRecording& current, int id) {
    const auto g = StudioRecording::Decode(s.run.studio_graph);
    const auto& layers = s.capture.Layers();
    const auto& sel = s.capture.Options().selection;
    const auto* n = g.Find(id);
    const auto match = MatchStudioGraph(g, current, id);
    Require(n && match.allowed && sel.project == g.project && sel.revision == g.revision,
            "Open the saved project and the same graph revision.");
    const bool relu = n->type == int(gui::NodeType::ReLU);
    Require(relu || n->type == int(gui::NodeType::Dense), "Choose one recorded Dense or ReLU call.");
    Require(std::count(s.run.module_nodes.begin(), s.run.module_nodes.end(), id) == 1 &&
                std::count_if(layers.begin(), layers.end(), [&](const auto& l) { return l.node_id == id; }) ==
                    1,
            "This call is missing or repeated. Record a unique invocation.");
    const auto it =
        std::find_if(layers.begin(), layers.end(), [&](const auto& l) { return l.node_id == id; });
    Require(it->invocation == 0 && it->module_index < s.run.module_nodes.size() &&
                s.run.module_nodes[it->module_index] == id,
            "The module and saved invocation do not match.");
    controlled::Call c;
    c.node = id;
    c.name = n->name;
    c.relu = relu;
    c.in = StudioBoundaryPin(g, *n, true);
    c.out = StudioBoundaryPin(g, *n, false);
    Require(c.in >= 0 && c.out >= 0 && it->ports.size() == 2 && it->ports[0].output != it->ports[1].output,
            "The chosen call needs a unique wired input and output.");
    for (const auto& p : it->ports)
        Require((p.pin_id == -1 || p.pin_id == (p.output ? c.out : c.in)) && p.unavailable.empty() &&
                    p.tensor_name == (p.output ? "output" : "input"),
                "The recording does not identify this tensor pin.");
    plan.path.push_back(std::move(c));
    return size_t(it - layers.begin());
}
std::vector<Input> Freeze(Result& r, const StudioRecording& current, controlled::Source s, int single,
                          Progress& progress) {
    const auto& layers = s.capture.Layers();
    Require(!layers.empty() && !s.capture.Truncated() && layers.size() <= 128 &&
                s.capture.BytesHeld() <= (64u << 20),
            "Choose a complete evaluation of up to 128 calls and 64 MiB.");
    r.snapshot_bytes = s.capture.BytesHeld();
    controlled::Result plan;
    size_t start = 0;
    r.single = single >= 0;
    if (r.single)
        start = Single(plan, s, current, single);
    else {
        controlled::Recipe recipe;
        recipe.graph = current;
        Plan(plan, recipe, s, false, true);
    }
    std::vector<Input> input;
    for (size_t i = 0; i < plan.path.size(); ++i) {
        Check(progress.cancel);
        const auto& c = plan.path[i];
        const auto& l = layers[start + i];
        const auto& x = Get(l, Role::Input, "input");
        const auto& y = Get(l, Role::Output, "output");
        const auto& a = x.Shape();
        const auto& b = y.Shape();
        Require(a.size() == 2 && b.size() == 2 && a[0] && a[0] <= 4096 &&
                    a[0] == s.capture.Options().samples && a[0] == b[0] && a[1] && b[1] &&
                    a[1] <= 1048576 / a[0] && b[1] <= 1048576 / a[0] && a[1] + b[1] <= 1048576 / a[0],
                "Choose a complete two-dimensional Float32 output within the inspection limit.");
        Boundary out;
        out.node = c.node;
        out.pin = c.out;
        out.name = c.name;
        out.parent = c.parent;
        out.relu = c.relu;
        out.rows = b[0];
        out.cols = b[1];
        out.a = Copy(y);
        Input v;
        v.x = Copy(x);
        if (c.parent >= 0) {
            auto& parent = r.calls.at(c.parent);
            parent.terminal = false;
            Require(v.x == parent.a, "A recorded input differs from its wired parent output.");
        }
        if (c.relu)
            Require(a == b, "The ReLU dimensions changed.");
        else {
            const auto& w = Get(l, Role::Parameter, "weight");
            const auto& bias = Get(l, Role::Parameter, "bias");
            Require(w.Shape() == std::vector<size_t>{b[1], a[1]} && bias.Shape() == std::vector<size_t>{b[1]},
                    "Weights and bias do not match the recorded dimensions.");
            v.weights = Copy(w);
            v.bias = Copy(bias);
        }
        r.calls.push_back(std::move(out));
        input.push_back(std::move(v));
    }
    return input;
}

DeviceType Type(Route route) {
    switch (route) {
    case Route::CPU:
        return DeviceType::CPU;
    case Route::CUDA:
        return DeviceType::CUDA;
    case Route::OpenCL:
        return DeviceType::OPENCL;
    default:
        throw std::runtime_error("Choose an ArrayFire device for the reference.");
    }
}
// A worker owns each route. No cached Tensor or device handles cross this scope.
void Run(Result& r, const std::vector<Input>& input, Target target, bool reference, Progress& progress) {
    const auto type = Type(target.route);
    const auto activation = Device(type, target.index).ActivateExact(true);
    const std::string label = std::string(RouteName(target.route)) + " " + to_string(target.index);
    Require(activation.success,
            label + " is unavailable. Choose a verified route in Preferences. No substitution was made.");
    const auto ctx = CaptureCurrentExecutionDeviceContext(ExecutionPolicy::Strict);
    Require(ctx.valid && ctx.effective_device_id == target.index &&
                DeviceTypeForContextBackend(int(af::getActiveBackend())) == type,
            "Could not confirm the requested device.");
    ScopedExecutionDeviceContext bind(ctx);
    auto& info = reference ? r.reference : r.target;
    info.name = label + "  " + ctx.device_name;
    for (int trial = -1; trial < 3; ++trial) {
        const auto start = Clock::now();
        Values results;
        size_t uploaded = 0, read = 0;
        for (size_t k = 0; k < input.size(); ++k) {
            Check(progress.cancel);
            auto& call = r.calls[k];
            const auto& v = input[k];
            const size_t features = v.x.size() / call.rows;
            af::array x;
            if (call.parent < 0) {
                x = Tensor({call.rows, features}, v.x.data()).GetArrayRowMajor2D();
                uploaded += v.x.size();
            } else
                x = results[call.parent];
            CapturedLayer layer{};
            if (!call.relu) {
                layer.tensors = {{Role::Parameter, "weight", Tensor({call.cols, features}, v.weights.data())},
                                 {Role::Parameter, "bias", Tensor({call.cols}, v.bias.data())}};
                uploaded += v.weights.size() + v.bias.size();
            }
            results.push_back(Forward(layer, x, call.relu));
            auto& y = results.back();
            Require(y.dims(0) == dim_t(call.rows) && y.dims(1) == dim_t(call.cols) && y.type() == f32,
                    "The device returned an incompatible tensor.");
            std::vector<float> values(call.rows * call.cols);
            ReadDebugValues(af::flat(af::transpose(y)), values.data(), "studio_device_export",
                            "fixed evaluation output");
            read += values.size();
            auto& previous = reference ? call.a : call.b;
            if (trial >= 0) {
                for (size_t j = 0; j < values.size(); ++j) {
                    if (!reference && trial == 0)
                        break;
                    const double d = Delta(values[j], previous[j]);
                    if (reference && trial == 0)
                        r.baseline = std::max(r.baseline, d);
                    else if (!(std::isnan(values[j]) && std::isnan(previous[j])) && values[j] != previous[j])
                        info.spread = std::max(info.spread, d);
                }
                if (trial == 0)
                    previous = std::move(values);
            }
            if (!reference)
                call.operation = call.relu ? "Maximum with zero" : "Matmul + bias";
        }
        if (trial >= 0)
            info.ms[trial] = Since(start);
        info.uploaded = uploaded * sizeof(float);
        info.read = read * sizeof(float);
        info.reads = input.size();
    }
    Require(af::getDevice() == target.index &&
                DeviceTypeForContextBackend(int(af::getActiveBackend())) == type,
            "Device changed during comparison.");
    Require(info.spread == 0, label + " gave inconsistent repeats. No device verdict.");
    if (reference)
        Require(r.baseline <= controlled::kTolerance, "The reference did not recover the saved output within "
                                                      "1e-5. Check the reference device and epoch.");
}
} // namespace
Result Evaluate(const StudioRecording& graph, controlled::Source s, Settings settings, Progress& progress) {
    const auto start = Clock::now();
    Result r;
    const auto* prior = Device::GetCurrentDevice();
    if (!prior) {
        r.error = "Could not identify the current device.";
        return r;
    }
    const Device restore(prior->GetType(), prior->GetDeviceId());
    try {
        Check(progress.cancel);
        auto inputs = Freeze(r, graph, s, settings.single_node, progress);
        progress.step = 1;
        Run(r, inputs, settings.a, true, progress);
        progress.step = 2;
        if (settings.b.Export())
            ExportAndRun(r, inputs, settings.b.route, progress.cancel);
        else
            Run(r, inputs, settings.b, false, progress);
        Check(progress.cancel);
        progress.step = 3;
    } catch (const af::exception&) {
        r.error = "The requested device could not evaluate this recording.";
    } catch (const std::exception& e) {
        r.error = e.what();
    }
    if (!restore.ActivateExact(false).success)
        r.error = "Could not restore the reader device.";
    if (!r.error.empty())
        r.calls.clear();
    r.elapsed_ms = Since(start);
    return r;
}
Result Read(const controlled::Request& request, Settings settings, Progress& progress) {
    Result r;
    const auto start = Clock::now();
    try {
        StudioCaptureDevice selected;
        Require(selected.Ready(), "The selected device is unavailable.");
        const auto loaded = Open(request.run, request.label, progress.cancel);
        Require(loaded.run.run_id == request.run, "The saved run identity changed.");
        r = Evaluate(request.recipe.graph, loaded.View(), settings, progress);
        r.elapsed_ms = Since(start);
    } catch (const std::exception& e) {
        r.error = e.what();
    }
    return r;
}
} // namespace cyxwiz::device_compare
