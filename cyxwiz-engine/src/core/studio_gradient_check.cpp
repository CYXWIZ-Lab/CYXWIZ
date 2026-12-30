#include "studio_gradient_check.h"
#include "algorithms/layers/linear_backward.h"
#include "cox_loss.h"
#include "debug_host_read.h"
#include "debug_numerics.h"
#include "loss_node_types.h"
#include "studio_capture_device.h"
#include "studio_replay_detail.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cyxwiz/activations/relu.h>
#include <cyxwiz/losses/classification.h>
#include <set>

namespace cyxwiz::gradient {
using std::to_string;
using namespace controlled::detail;
namespace {
using Role = CapturedTensorRole;

void RiskSets(Result& out, const TrainingRunRecord& run, size_t n) {
    Require(n <= 64, "Cox requires recorded split membership for every item, up to 64 rows.");
    for (size_t i = 0; i < n; ++i) {
        float time = run.label_values[2 * i], event = run.label_values[2 * i + 1];
        Require(std::isfinite(time) && time > 0 && (event == 0 || event == 1),
                "Cox needs positive times and binary events.");
        out.risk.push_back({time, event == 1, 0, 0});
    }
    size_t events = 0, largest = 0;
    for (auto& row : out.risk) {
        for (const auto& peer : out.risk) {
            if (peer.time >= row.time)
                ++row.at_risk;
            if (peer.event && peer.time <= row.time)
                ++row.included;
        }
        if (row.event) {
            ++events;
            largest = std::max(largest, row.at_risk);
        }
    }
    const auto issue = DebugLossBatch::CoxIssue(n, events, largest);
    Require(issue.empty(), issue + " Choose comparable rows from one split.");
    const auto& t = run.trace;
    Require(
        t.evaluation_source >= 0 && t.evaluation_rows.size() == n && t.evaluation_parts.size() == n &&
            std::set<int64_t>(t.evaluation_rows.begin(), t.evaluation_rows.end()).size() == n &&
            std::all_of(t.evaluation_rows.begin(), t.evaluation_rows.end(), [](auto i) { return i >= 0; }) &&
            std::all_of(t.evaluation_parts.begin(), t.evaluation_parts.end(),
                        [&](int p) { return p >= 0 && p <= 2 && p == t.evaluation_parts.front(); }),
        "Cox needs distinct fixed items from one known split. Record backward "
        "history with a batch from one split.");
}

struct Evaluation {
    Result& out;
    controlled::Result& plan;
    controlled::Source source;
    const Values& values;
    const std::atomic_bool& stop;
    int selected = -1;
    const size_t n;
    Tensor labels;
    af::array sign, point;
    std::vector<bool> affected;
    std::vector<af::array> hot;
    bool cox;
    Evaluation(Result& out_, controlled::Result& p, controlled::Source src, const Values& v,
               const std::atomic_bool& cancel)
        : out(out_), plan(p), source(src), values(v), stop(cancel), n(src.capture.Options().samples),
          labels(p.targets.empty() ? Tensor(src.run.label_shape, src.run.label_values.data())
                                   : Tensor({n}, p.targets.data(), DataType::Int32)),
          affected(p.path.size()), cox(p.targets.empty()) {}

    af::array Input(int i) const {
        int parent = plan.path[i].parent;
        return parent < 0 ? Get(source.capture.Layers()[i], Role::Input, "input").GetArrayRowMajor2D()
                          : values[parent];
    }
    const Tensor& Param(int i, const char* name) const {
        return Get(source.capture.Layers()[i], Role::Parameter, name);
    }
    Target Make(int i, Kind kind) const {
        const auto& c = plan.path[i];
        const size_t in = c.input.size() / n, width = c.output.size() / n;
        bool param = kind == Kind::Weight || kind == Kind::Bias;
        int pin = param ? -1 : kind == Kind::Input ? c.in : c.out;
        std::string part = kind == Kind::Input    ? "IN " + to_string(pin)
                           : kind == Kind::Output ? "OUT " + to_string(pin)
                           : kind == Kind::Weight ? "Weight"
                                                  : "Bias";
        return {c.node,
                pin,
                kind,
                param ? width : n,
                kind == Kind::Bias     ? 1
                : kind == Kind::Output ? width
                                       : in,
                c.name + " #" + to_string(c.node) + "  " + part};
    }
    void Select() {
        auto& s = out.settings;
        if (cox) {
            s.reference = false;
            RiskSets(out, source.run, n);
            out.prediction = Make(plan.heads.front().source, Kind::Output);
        }
        for (int i = 0; i < int(values.size()); ++i) {
            const auto& c = plan.path[i];
            for (Kind kind : {Kind::Input, Kind::Output, Kind::Weight, Kind::Bias}) {
                if (c.relu && (kind == Kind::Weight || kind == Kind::Bias))
                    continue;
                Target t = Make(i, kind);
                if (t.rows * t.cols > (1u << 20))
                    continue;
                if (s.target.node < 0 && c.branch)
                    s.target = Make(c.parent, Kind::Output);
                out.choices.push_back(t);
            }
        }
        if (s.target.node < 0)
            s.target = Make(plan.heads.front().source, Kind::Output);
        Require(std::find(out.choices.begin(), out.choices.end(), s.target) != out.choices.end(),
                "The selected call or tensor is absent. Select a matching recording.");
        for (int i = 0; i < int(values.size()); ++i) {
            const auto& c = plan.path[i];
            if (c.node == s.target.node)
                selected = i;
            affected[i] = i == selected || (c.parent >= 0 && affected[c.parent]);
        }
        const auto& c = plan.path[selected];
        if (c.branch && s.target.kind == Kind::Input)
            out.shared = Make(c.parent, Kind::Output);
        auto count = s.target.rows * s.target.cols;
        Require(s.offset < count && s.step >= 1e-12 && s.step <= 1 && s.tolerance >= 0 && s.tolerance <= 1,
                "Choose an element in this tensor, a step from 1e-12 to 1 and a "
                "tolerance from 0 to 1.");
        Require(!s.reference || af::isDoubleAvailable(af::getDevice()),
                "Select Float32 probes on this device.");
        if (s.target.kind == Kind::Input) {
            out.saved = c.saved_in;
            point = Input(selected);
        } else if (s.target.kind == Kind::Output) {
            out.saved = c.saved_out;
            point = values[selected];
        } else {
            const auto& param = Param(selected, s.target.kind == Kind::Weight ? "weight" : "bias");
            const auto* data = param.ReadData<float>();
            out.saved.assign(data, data + count);
            point = s.target.kind == Kind::Weight ? param.GetArrayRowMajor2D() : param.GetSemanticArray();
        }
        const auto& origin = s.target.kind == Kind::Input    ? c.input
                             : s.target.kind == Kind::Output ? c.output
                                                            : out.saved;
        out.probe_origin = origin[s.offset];
        auto type = s.reference ? f64 : f32;
        if (s.vector) {
            // Deterministic probe ingress. Never seed the engine's random stream.
            std::vector<float> signs(count);
            uint32_t x = 125;
            for (auto& a : signs) {
                x = x * 1664525u + 1013904223u;
                a = x >= 0x80000000u ? 1.f : -1.f;
            }
            sign = af::transpose(af::array(s.target.cols, s.target.rows, signs.data())).as(type) /
                   std::sqrt(double(count));
        } else
            sign = (af::range(point.dims(), 0, u32) == unsigned(s.offset / s.target.cols) &&
                    af::range(point.dims(), 1, u32) == unsigned(s.offset % s.target.cols))
                       .as(type);
        sign.eval();
        if (!cox) {
            af::array ids(n, plan.targets.data());
            for (const auto& h : plan.heads) {
                const auto dim = values[h.source].dims();
                hot.push_back((af::range(dim, 1, s32) == af::tile(ids, 1, unsigned(dim[1]))).as(type));
            }
        }
    }

    void Backward() {
        const auto& s = out.settings;
        af::array total = af::constant(0, point.dims(), f32);
        std::vector<af::array> dots;
        for (const auto& h : plan.heads) {
            Check(stop);
            Branch b;
            b.node = h.node;
            b.name = h.name + " #" + to_string(h.node);
            b.weight = h.base.weight;
            b.included = affected[h.source];
            if (b.included) {
                int i = h.source;
                auto y = Tensor::FromArrayRowMajor2D(values[i]);
                Tensor grad = cox ? CoxLoss().Backward(y, labels) : CrossEntropyLoss().Backward(y, labels);
                af::array g = grad.GetArrayRowMajor2D() * h.base.weight;
                b.path = "#" + to_string(h.node);
                while (true) {
                    Check(stop);
                    const auto& c = plan.path[i];
                    b.path = "#" + to_string(c.node) + " > " + b.path;
                    if (i == selected && s.target.kind == Kind::Output)
                        break;
                    if (i == selected && s.target.kind == Kind::Weight)
                        g = linear_backward::Weight(g, Input(i));
                    else if (i == selected && s.target.kind == Kind::Bias)
                        g = linear_backward::Bias(g);
                    else if (c.relu)
                        g = ReLU()
                                .Backward(Tensor::FromArrayRowMajor2D(g),
                                          Tensor::FromArrayRowMajor2D(Input(i)))
                                .GetArrayRowMajor2D();
                    else
                        g = linear_backward::Input(g, Param(i, "weight").GetArrayRowMajor2D());
                    g.eval();
                    if (i == selected)
                        break;
                    if (c.branch)
                        b.input = Make(i, Kind::Input);
                    i = c.parent;
                }
                if (out.shared.node >= 0)
                    b.input = s.target;
                total = total + g;
                total.eval();
                dots.push_back(af::sum(af::flat(g.as(sign.type()) * sign), 0));
            } else {
                if (out.shared.node >= 0)
                    for (int j = h.source; j >= 0; j = plan.path[j].parent)
                        if (plan.path[j].parent == plan.path[selected].parent)
                            b.input = Make(j, Kind::Input);
                dots.push_back(af::constant(0, 1, sign.type()));
            }
            out.heads.push_back(std::move(b));
        }
        out.gradient.resize(out.saved.size());
        ReadDebugValues(af::flat(af::transpose(total)), out.gradient.data(), "gradient_check",
                        "selected derivative");
        out.read_bytes += out.gradient.size() * sizeof(float);
        ++out.reads;
        for (float v : out.gradient)
            out.range = std::max(out.range, std::abs(double(v)));
        auto packed = dots.front();
        for (size_t j = 1; j < dots.size(); ++j)
            packed = af::join(0, packed, dots[j]);
        auto host = Read(packed);
        for (size_t j = 0; j < dots.size(); ++j)
            out.backward += (out.heads[j].contribution = host[j]);
    }

    std::vector<double> Read(const af::array& a) {
        std::vector<double> v(a.elements());
        if (a.type() == f64)
            MaterializeArrayFireToHost(a, v.data(), ArrayFireHostSyncCategory::DebugSampleDump,
                                       "gradient_check", "arrayfire_aggregate_vector",
                                       "bounded_debug_readback", "loss and direction");
        else {
            std::vector<float> tmp(v.size());
            ReadDebugValues(a, tmp.data(), "gradient_check", "loss and direction");
            std::copy(tmp.begin(), tmp.end(), v.begin());
        }
        out.read_bytes += a.bytes();
        ++out.reads;
        return v;
    }

    af::array ProbeAt(double delta) {
        auto type = sign.type();
        const auto kind = out.settings.target.kind;
        const auto changed = point.as(type) + sign * delta;
        auto y = values;
        af::array boundary = af::constant(0, 1, type);
        for (int i = selected; i < int(y.size()); ++i) {
            if (!affected[i])
                continue;
            Check(stop);
            if (i == selected && kind == Kind::Output) {
                y[i] = changed;
                continue;
            }
            const auto& c = plan.path[i];
            af::array x = i != selected ? y[c.parent] : kind == Kind::Input ? changed : Input(i).as(type);
            if (c.relu) {
                boundary = af::max(boundary, af::anyTrue(af::flat((x > 0) != (Input(i) > 0)), 0).as(type));
                y[i] = af::max(x, 0.);
            } else {
                const auto w = i == selected && kind == Kind::Weight
                                   ? changed
                                   : Param(i, "weight").GetArrayRowMajor2D().as(type);
                const auto bias = i == selected && kind == Kind::Bias
                                      ? changed
                                      : Param(i, "bias").GetSemanticArray().as(type);
                y[i] = DeviceMatMulNT(x, w) + af::tile(af::moddims(bias, 1, w.dims(0)), unsigned(n), 1);
            }
            y[i].eval();
        }
        auto packed = boundary;
        for (size_t j = 0; j < plan.heads.size(); ++j) {
            const auto z = y[plan.heads[j].source].as(type);
            af::array loss;
            if (cox) {
                loss = CoxLoss().Forward(Tensor::FromArrayRowMajor2D(z), labels).GetRowMajorFlatArray();
            } else {
                const auto shifted = z - af::tile(af::max(z, 1), 1, unsigned(z.dims(1)));
                loss = af::mean(af::log(af::sum(af::exp(shifted), 1)) - af::sum(shifted * hot[j], 1), 0);
            }
            packed = af::join(0, packed, loss);
        }
        packed.eval();
        return packed;
    }

    void Sweep() {
        auto packed = ProbeAt(0);
        for (int i = 0; i < 5; ++i) {
            const auto h = std::ldexp(out.settings.step, i - 2);
            auto minus = ProbeAt(-h);
            auto plus = ProbeAt(h);
            packed = af::join(0, packed, minus, plus);
        }
        auto host = Read(packed);
        auto index = [&](size_t probe) { return probe * (out.heads.size() + 1); };
        auto loss = [&](size_t probe) {
            double sum = 0;
            for (size_t j = 0; j < out.heads.size(); ++j)
                sum += out.heads[j].weight * host[index(probe) + j + 1];
            return sum;
        };
        out.base = loss(0);
        for (size_t j = 0; j < out.heads.size(); ++j)
            out.heads[j].loss = host[j + 1];
        for (size_t i = 0; i < 5; ++i) {
            const auto a = i * 2 + 1;
            out.probes[i] =
                Compare(std::ldexp(out.settings.step, int(i) - 2), loss(a), out.base, loss(a + 1),
                        out.backward, out.settings.tolerance, host[index(a)] != 0 || host[index(a + 1)] != 0);
        }
    }
};
} // namespace

Result Evaluate(const controlled::Recipe& recipe, controlled::Source fixed, Settings s,
                const std::atomic_bool& cancel) {
    Result out;
    out.settings = s;
    controlled::Result plan;
    try {
        Check(cancel);
        const auto backend = af::getActiveBackend();
        out.device = backend == AF_BACKEND_CUDA     ? "CUDA"
                     : backend == AF_BACKEND_OPENCL ? "OpenCL"
                     : backend == AF_BACKEND_CPU    ? "CPU"
                                                    : "oneAPI";
        out.device += " " + std::to_string(af::getDevice());
        Plan(plan, recipe, fixed, true);
        auto values = Baseline(plan, fixed, cancel);
        Evaluation evaluation(out, plan, fixed, values, cancel);
        evaluation.Select();
        evaluation.Backward();
        evaluation.Sweep();
        Check(cancel);
        out.complete = true;
    } catch (const af::exception&) {
        out.error = "The selected device could not complete the gradient check.";
    } catch (const std::exception& e) {
        out.error = e.what();
        if (plan.mismatch) {
            const auto d = *plan.mismatch;
            const auto& c = plan.path[d.call];
            out.error = "Baseline mismatch at " + c.name + " #" + to_string(c.node) +
                        (d.output ? " OUT " : " IN ") + to_string(d.output ? c.out : c.in) + ", offset " +
                        to_string(d.offset) + ". Reopen the original snapshot and check again.";
        }
    }
    if (cancel)
        return Result{"Cancelled."};
    out.calls = plan.path.size();
    out.compared = plan.compared;
    out.peak = plan.peak;
    out.snapshot_bytes = plan.snapshot_bytes;
    out.read_bytes += plan.read_bytes;
    out.reads += plan.read_bytes ? plan.path.size() : 0;
    return out;
}
Result Read(const controlled::Request& req, Settings settings, const std::atomic_bool& cancel) {
    const auto start = std::chrono::steady_clock::now();
    try {
        const StudioCaptureDevice device;
        Require(device.Ready(), "The selected device is unavailable.");
        auto fixed = Open(req.run, req.label, cancel);
        auto result = Evaluate(req.recipe, fixed.View(), settings, cancel);
        result.elapsed_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        return result;
    } catch (const af::exception&) {
        return Result{"Could not open the recording on this device."};
    } catch (const std::exception& e) {
        return Result{e.what()};
    }
}
} // namespace cyxwiz::gradient
