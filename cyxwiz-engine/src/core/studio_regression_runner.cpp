#include "graph_model.h"
#include "studio_capture_device.h"
#include "studio_regression.h"
#include "studio_replay_detail.h"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <iostream>
#include <nlohmann/json.hpp>
#include <set>

namespace cyxwiz::regression {
namespace {
namespace cr = controlled;
using cr::detail::Require;

using NodeType = gui::NodeType;
using Role = CapturedTensorRole;
using Floats = std::vector<float>;

// A small deterministic projection of the selected paths. The first two
// features survive each Dense. The last is its negative bias, clipped by ReLU.
// These are generator constants, independent of any recording's examples.
cr::detail::Loaded Generate(const Definition& d, cr::Recipe& recipe) {
    auto& graph = recipe.graph;
    graph.project = "generated_pair.v1";
    graph.revision = 1;
    LayerCaptureOptions options;
    options.selection.project = graph.project;
    options.selection.revision = 1;
    options.samples = 2;
    cr::detail::Loaded generated;
    auto& run = generated.run;
    run.run_id = "generated";
    run.label_shape = {2};
    run.label_values = {0, 1};
    std::set<int> used{d.edit.node};
    for (const auto& s : d.path) used.insert(s.node);
    int next = 0;
    auto fresh = [&]() {
        while (used.count(next)) ++next;
        return next++;
    };
    const int loader = fresh(), optimizer = fresh();
    graph.nodes.push_back({loader, int(NodeType::DataLoader), "Input", {{1, 1, 0}, {1, 2, 1}}});
    graph.nodes.push_back({optimizer, int(NodeType::Adam), "Objective", {{0, 1, 3}}});
    std::vector<CapturedLayer> layers;
    std::map<int, int> ports{{-1, 1}};
    const Floats input{2, 0, 0, 0, 3, 0}, dense{2, 0, -1, 0, 3, -1};
    const Floats weight{1, 0, 0, 0, 1, 0, 0, 0, 0}, bias{0, 0, -1};
    std::map<int, bool> positive{{-1, true}};
    for (const auto& s : d.path) {
        const std::string name = s.relu ? "ReLU" : "Dense";
        graph.nodes.push_back({s.node,
                               int(s.relu ? NodeType::ReLU : NodeType::Dense),
                               name,
                               {{0, s.input, 0}, {1, s.output, 0}}});
        graph.edges.push_back({s.parent < 0 ? loader : s.parent, ports.at(s.parent), s.node, s.input, 0});
        ports[s.node] = s.output;
        positive[s.node] = s.relu;
        CapturedLayer layer{layers.size(), s.node, name};
        layer.ports = {{false, s.input, "input", {}}, {true, s.output, "output", {}}};
        layer.tensors = {{Role::Input, "input", Tensor({2, 3}, (positive.at(s.parent) ? input : dense).data())},
                         {Role::Output, "output", Tensor({2, 3}, (s.relu ? input : dense).data())}};
        if (!s.relu) {
            layer.tensors.push_back({Role::Parameter, "weight", Tensor({3, 3}, weight.data())});
            layer.tensors.push_back({Role::Parameter, "bias", Tensor({3}, bias.data())});
        }
        run.module_nodes.push_back(s.node);
        layers.push_back(std::move(layer));
        if (std::any_of(d.path.begin(), d.path.end(), [&](const Step& p) { return p.parent == s.node; }))
            continue;
        const int loss = d.rule == Rule::ZeroWeight ? d.edit.node : fresh();
        graph.nodes.push_back(
            {loss, int(NodeType::CrossEntropyLoss), "Loss", {{0, 1, 0}, {0, 2, 1}, {1, 3, 3}}});
        graph.edges.push_back({s.node, s.output, loss, 1, 0});
        graph.edges.push_back({loader, 2, loss, 2, 1});
        graph.edges.push_back({loss, 3, optimizer, 1, 0});
        recipe.losses[loss]["loss_weight"] = d.rule == Rule::ZeroWeight ? "0.3" : "1";
    }
    std::sort(graph.edges.begin(), graph.edges.end());
    run.studio_graph = graph.Encode();
    generated.capture = std::make_shared<LayerCapture>(options, std::move(layers), 0, 0);
    return generated;
}

void Compare(Outcome& out, double expected, double actual, double tolerance) {
    Require(std::isfinite(expected) && std::isfinite(actual), "Non-finite comparison.");
    const auto delta = std::abs(expected - actual);
    const regression::Check row{out.compared++, expected, actual};
    if (out.examples.size() < 12) out.examples.push_back(row);
    if (delta > tolerance && !out.first) out.first = row;
    out.peak = std::max(out.peak, delta);
    out.status = out.first ? Status::Failed : Status::Passed;
}

// The synthetic negative control alters only the observed comparison values.
// It can never modify a capture, a live model or the result of the real check.
void Inspect(Report& report, const Definition& d, const cr::Result& r, cr::Source source,
             const std::atomic_bool& cancel) {
    const auto found = std::find_if(r.path.begin(), r.path.end(),
                                    [&](const auto& c) { return c.node == d.watch && c.out == d.pin; });
    Require(found != r.path.end() && found->output.size() == d.items * d.width &&
                found->trial_out.size() == found->output.size(),
            "Missing independently evaluated output.");
    const size_t index = static_cast<size_t>(found - r.path.begin());
    if (!d.Local()) report.control.emplace();
    auto check = [&](double expected, double actual, double bad) {
        Compare(report.current, expected, actual, d.tolerance);
        if (report.control) Compare(*report.control, expected, bad, d.tolerance);
    };
    if (d.rule == Rule::ZeroWeight) {
        const auto head = std::find_if(r.heads.begin(), r.heads.end(), [&](const auto& h) {
            return h.node == d.edit.node && h.source == int(index);
        });
        Require(head != r.heads.end() && head->base.weight > 0 &&
                    head->base.probability.size() == d.items * d.width &&
                    head->trial.probability.size() == head->base.probability.size(),
                "Missing loss.");
        check(0, head->trial.Contribution(), head->base.Contribution());
        for (size_t j = 0; j < head->base.probability.size(); ++j) {
            if (j % 4096 == 0) cr::detail::Check(cancel);
            check(head->base.probability[j], head->trial.probability[j], head->base.probability[j]);
        }
    } else {
        const auto edit = std::find_if(r.path.begin(), r.path.end(), [&](const auto& c) {
            return c.node == d.edit.node && c.in == d.edit.pin;
        });
        Require(edit != r.path.end() && edit->changed && edit->trial_in.size() == edit->input.size() &&
                    std::all_of(edit->trial_in.begin(), edit->trial_in.end(), [](float v) { return v == 0; }),
                "Missing mask.");
        const auto& values = found->trial_out;
        const float* bias = nullptr;
        if (d.rule == Rule::Bias) {
            const auto& b = cr::detail::Get(source.capture.Layers().at(index), Role::Parameter, "bias");
            Require(b.NumElements() == d.width, "Missing bias.");
            bias = b.ReadData<float>();
        }
        for (size_t j = 0; j < values.size(); ++j) {
            if (j % 4096 == 0) cr::detail::Check(cancel);
            const double expected = bias ? bias[j % d.width] : found->output[j];
            check(expected, values[j], bias ? 0.0 : (!found->relu && j % d.width == 2 ? -1.0 : 0.0));
        }
    }
}
bool RunId(const std::string& id) {
    return !id.empty() && id.size() <= 128 &&
           id.find_first_not_of("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKL"
                                "MNOPQRSTUVWXYZ_-") == std::string::npos;
}
std::string Coefficient(float w) {
    char b[64];
    const auto result = std::to_chars(b, b + sizeof b, w);
    Require(result.ec == std::errc{}, "Invalid coefficient.");
    return {b, result.ptr};
}
} // namespace

Report Run(const Definition& d, const std::string& run, const StudioRecording* current,
           const std::atomic_bool& stop) try {
    Report report;
    auto block = [&](const char* msg, Status status = Status::Blocked) {
        report.current = {status, msg};
        report.control.reset();
        return report;
    };
    if (stop) return block("Cancelled.", Status::Cancelled);
    if (Encode(d).empty()) return block("Review the test definition. This version cannot run it.");
    const StudioCaptureDevice device;
    if (!device.Ready()) return block("Select the required compute device.", Status::Skipped);
    const auto backend = af::getActiveBackend();
    report.device = std::string(backend == AF_BACKEND_CPU    ? "CPU "
                                : backend == AF_BACKEND_CUDA ? "CUDA "
                                                             : "OpenCL ") +
                    std::to_string(af::getDevice());
    if (report.device != d.device)
        return block("Select the device listed in the test. No other device was used.", Status::Skipped);
    cr::Request req;
    req.edit = d.edit;
    cr::detail::Loaded fixed;
    if (d.Local()) {
        if (!RunId(run)) return block("Open the original saved run to resolve this local test.");
        req.run = run;
        req.label = EpochCaptureLabel(d.epoch);
        fixed = cr::detail::Open(req.run, req.label, stop);
        req.recipe.graph = StudioRecording::Decode(fixed.run.studio_graph);
        if (current && !MatchStudioGraph(req.recipe.graph, *current, d.watch).allowed)
            return block("Open the matching project and graph revision.");
        for (const auto& [id, w] : d.coefficients) req.recipe.losses[id]["loss_weight"] = Coefficient(w);
    } else
        fixed = Generate(d, req.recipe);
    auto r = cr::detail::EvaluateObserved(req.recipe, fixed.View(), d.edit, std::nullopt, stop, d.watch);
    if (stop) return block("Cancelled.", Status::Cancelled);
    if (!r.verified || !r.applied || !r.error.empty())
        return block(r.mismatch ? "Baseline mismatch. Recheck the recording before testing an edit."
                                : "Could not verify the calls, labels or edit. Check the saved "
                                  "dependencies.");
    if (d.Local()) {
        const auto candidates = Describe(req, r, d.epoch);
        const bool bound =
            std::any_of(candidates.tests.begin(), candidates.tests.end(), [&](Definition actual) {
                actual.tolerance = d.tolerance;
                return Encode(actual) == Encode(d);
            });
        if (!bound)
            return block("The selected run or its saved values differ. Open the "
                         "original recording.");
    }
    report.baseline = r.compared;
    Inspect(report, d, r, fixed.View(), stop);
    if (stop) return block("Cancelled.", Status::Cancelled);
    return report;
} catch (...) {
    Report report;
    report.current = stop ? Outcome{Status::Cancelled, "Cancelled."}
                          : Outcome{Status::Blocked, "The recorded state or a required tensor is "
                                                     "unavailable. Check the source and epoch."};
    return report;
}

int Command(int argc, char** argv, const std::filesystem::path& launch_dir) try {
    auto reject = [](const char* text, int code = 2) {
        std::cout << nlohmann::json{{"status", code == 77 ? "skipped" : "blocked"}, {"reason", text}}.dump()
                  << '\n';
        return code;
    };
    if (argc < 3) return reject("Supply last or a test file.");
    const auto path = std::string(argv[2]) == "last" ? LastTest() : launch_dir / std::filesystem::path(argv[2]);
    auto d = Load(path);
    if (!d) return reject("Missing or unsupported test definition.");
    bool control = false;
    std::string run;
    for (int i = 3; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--negative-control" && !control && !d->Local())
            control = true;
        else if (arg == "--run" && d->Local() && i + 1 < argc && run.empty())
            run = argv[++i];
        else
            return reject("Check the regression test arguments.");
    }
    const auto type = d->device.find("CUDA ") == 0     ? DeviceType::CUDA
                      : d->device.find("OpenCL ") == 0 ? DeviceType::OPENCL
                                                       : DeviceType::CPU;
    const int id = std::stoi(d->device.substr(d->device.find(' ') + 1));
    if (!Device(type, id).ActivateExact(true).success) return reject("Required device unavailable.", 77);
    Device::RecordProcessDevice(type, id);
    const std::atomic_bool stop{false};
    auto report = Run(*d, run, nullptr, stop);
    const auto& out = control && report.control ? *report.control : report.current;
    if (out.status == Status::Blocked || out.status == Status::Skipped)
        return reject(out.message.c_str(), out.status == Status::Skipped ? 77 : 2);
    if (out.status == Status::Cancelled || !out.compared || (control && !report.control))
        return reject("No result.");
    nlohmann::json reply = {{"status", out.status == Status::Passed ? "passed" : "failed"},
                            {"device", report.device},
                            {"negative_control", control},
                            {"baseline_values", report.baseline},
                            {"checked", out.compared},
                            {"max_error", out.peak},
                            {"absolute_error", d->tolerance}};
    if (out.first)
        reply["first"] = {
            {"offset", out.first->index}, {"expected", out.first->expected}, {"actual", out.first->actual}};
    std::cout << reply.dump() << '\n';
    return out.status == Status::Passed ? 0 : 1;
} catch (...) {
    std::cout << R"({"status":"blocked","reason":"Could not initialize the test."})" << '\n';
    return 2;
}
} // namespace cyxwiz::regression
