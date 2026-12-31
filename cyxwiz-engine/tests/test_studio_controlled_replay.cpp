// Verify saved Dense and ReLU paths, isolated branch masks, loss weights and reference substitutions.
#include "core/studio_controlled_replay.h"
#include "core/studio_device_export.h"
#include "core/studio_device_onnx.h"
#include <limits>
#include "core/studio_gradient_check.h"
#include "core/studio_paired_inputs.h"
#include "core/transformer_module_options.h"
#include <cyxwiz/sequence_replay.h>
#include "core/graph_model.h"
#include "core/layer_capture_store.h"
#include "core/debug_run_paths.h"
#include "algorithms/arrayfire_backend_utils.h"
#include "oracle/training_oracle_test.h"
#include <algorithm>
#include <arrayfire.h>
#include <chrono>
#include <cmath>
#include <iostream>
#include <fstream>
#include <filesystem>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace {
using namespace cyxwiz;
using namespace cyxwiz::controlled;
using Role = CapturedTensorRole;
using Type = gui::NodeType;
void Check(bool ok, const std::string& why) {
    if (!ok)
        throw std::runtime_error(why);
}

struct Fixture {
    Recipe recipe;
    TrainingRunRecord run;
    LayerCaptureOptions options;
    std::vector<CapturedLayer> layers;
    void Layer(int id, int parent, std::vector<float> x, std::vector<float> y, std::vector<float> w = {},
               std::vector<float> b = {}) {
        const int in = id * 10, out = in + 1;
        std::string name = "Layer " + std::to_string(id);
        recipe.graph.nodes.push_back(
            {id, int(w.empty() ? Type::ReLU : Type::Dense), name, {{0, in, 0}, {1, out, 0}}});
        recipe.graph.edges.push_back({parent, parent * 10 + 1, id, in, 0});
        CapturedLayer l{layers.size(), id, name};
        l.ports = {{false, in, "input", {}}, {true, out, "output", {}}};
        const size_t n = options.samples;
        l.tensors = {{Role::Input, "input", Tensor({n, x.size() / n}, x.data())},
                     {Role::Output, "output", Tensor({n, y.size() / n}, y.data())}};
        if (!w.empty()) {
            l.tensors.push_back({Role::Parameter, "weight", Tensor({y.size() / n, x.size() / n}, w.data())});
            l.tensors.push_back({Role::Parameter, "bias", Tensor({b.size()}, b.data())});
        }
        layers.push_back(std::move(l));
        run.module_nodes.push_back(id);
    }
    Fixture() {
        auto& g = recipe.graph;
        g.project = options.selection.project = "controlled";
        g.revision = options.selection.revision = 123;
        options.samples = 2;
        g.nodes.push_back({1, int(Type::DataLoader), "Loader", {{1, 11, 0}, {1, 12, 1}}});
        Layer(2, 1, {1, 0, 1, 0, 1, 2}, {2, -2, -2.5, 3}, {1, -4, .5f, -3, 1, 1}, {.5f, 0});
        Layer(3, 2, {2, -2, -2.5, 3}, {2, 0, 0, 3});
        Layer(4, 3, {2, 0, 0, 3}, {2, 0, -1, 0, 3, -1}, {1, 0, 0, 1, 0, 0}, {0, 0, -1});
        Layer(5, 3, {2, 0, 0, 3}, {0, 2, -1, 3, 0, -1}, {0, 1, 1, 0, 0, 0}, {0, 0, -1});
        for (int id : {6, 7}) {
            const int pin = id * 10;
            g.nodes.push_back(
                {id, int(Type::CrossEntropyLoss), "CE", {{0, pin, 0}, {0, pin + 1, 1}, {1, pin + 2, 3}}});
            g.edges.push_back({id - 2, pin - 19, id, pin, 0});
            g.edges.push_back({1, 12, id, pin + 1, 0});
            g.edges.push_back({id, pin + 2, 8, 80, 0});
            recipe.losses[id]["loss_weight"] = id == 6 ? "1" : "0.3";
        }
        g.nodes.push_back({8, int(Type::Adam), "Optimizer", {{0, 80, 3}}});
        std::sort(g.edges.begin(), g.edges.end());
        run.studio_graph = g.Encode();
        run.run_id = "first";
        run.label_shape = {2};
        run.label_values = {0, 1};
    }
    Result Test(Edit edit = {}, Fixture* other = nullptr, bool stop = false, bool clipped = false) {
        LayerCapture fixed(options, layers, clipped ? 1 : 0, 0);
        std::optional<LayerCapture> ref;
        std::optional<Source> saved;
        if (other) {
            ref.emplace(other->options, other->layers, 0, 0);
            other->run.run_id = "second";
            saved.emplace(Source{other->run, *ref});
        }
        return Evaluate(recipe, {run, fixed}, edit, saved, std::atomic_bool{stop});
    }
};

gradient::Result Probe(Fixture& f, gradient::Settings s = {}, bool cancelled = false) {
    LayerCapture snapshot(f.options, f.layers, 0, 0);
    return gradient::Evaluate(f.recipe, {f.run, snapshot}, s, std::atomic_bool{cancelled});
}
void GradientTests() {
    using gradient::Compare;
    using gradient::Status;
    Check(Compare(.01, -.01, 0, .01, 1, .02, false).status == Status::Agree, "unit derivative");
    Check(Compare(.01, -.01, 0, .01, -1, .02, false).status == Status::Different, "wrong derivative");
    Check(Compare(.01, 0, 0, .01, 0, .02, true).status == Status::Boundary, "kink");
    Check(Compare(.01, 1, 1, 1, 0, .02, false).status == Status::Flat, "flat");
    Check(Compare(.01, 1, 1, 1, 1, .02, false).status == Status::Rounding, "rounding");
    Check(Compare(.01, 1, 1, 1, NAN, .02, false).status == Status::Invalid, "nonfinite");
    Fixture f;
    auto shared = Probe(f);
    Check(shared.complete && shared.heads.size() == 2 && shared.settings.target.pin == 31,
          "shared check " + shared.error);
    Check(shared.probes[2].status == Status::Agree &&
              std::abs(shared.backward - shared.probes[2].slope) < 1e-5,
          "slope");
    double sum = 0;
    for (auto& b : shared.heads) {
        gradient::Settings s;
        s.target = b.input;
        auto r = Probe(f, s);
        Check(r.complete && r.shared.pin == 31 && r.probes[2].status == Status::Agree &&
                  std::abs(r.backward - b.contribution) < 1e-6,
              "branch " + r.error);
        for (auto& h : r.heads)
            if (h.node != b.node)
                Check(!h.included && h.contribution == 0, "sibling");
        sum += r.backward;
    }
    Check(std::abs(sum - shared.backward) < 1e-6, "shared sum");
    for (const auto& target : shared.choices)
        for (bool vector : {false, true}) {
            gradient::Settings s;
            s.target = target;
            s.vector = vector;
            auto r = Probe(f, s);
            Check(r.complete && (r.probes[2].status == Status::Agree || r.probes[2].status == Status::Flat),
                  target.label + " vector=" + std::to_string(vector) + " " + r.error + " " +
                      std::to_string(r.backward) + " vs " + std::to_string(r.probes[2].slope));
            Check(r.gradient.size() == target.rows * target.cols && r.saved.size() == r.gradient.size(),
                  "size");
        }
    Check(!Probe(f, {}, true).complete, "cancel");
    auto settings = shared.settings;
    settings.offset = shared.saved.size();
    Check(!Probe(f, settings).complete, "bounds");
    settings.offset = 1;
    settings.target.pin++;
    Check(!Probe(f, settings).complete, "pin id");
    settings = shared.settings;
    settings.reference = false;
    settings.step = 1e-11;
    Check(Probe(f, settings).probes[2].status == Status::Rounding, "float32 tiny step");
    Fixture onehot;
    onehot.run.label_values = {1, 0, 0, 0, 1, 0};
    onehot.run.label_shape = {2, 3};
    auto encoded = Probe(onehot);
    Check(encoded.complete && std::abs(encoded.backward - shared.backward) < 1e-6, "one-hot derivative");
    auto shifted = shared.settings;
    shifted.vector = true;
    auto vector = Probe(f, shifted);
    double dot = 0;
    for (size_t i = 0; i < vector.gradient.size(); ++i)
        dot += gradient::Direction(shifted, i) * vector.gradient[i];
    Check(std::abs(dot - vector.backward) < 1e-6, "displayed direction");
    f.layers[1].tensors[1].tensor.MutableData<float>()[1] += .125f;
    auto bad = Probe(f);
    Check(!bad.complete && bad.gradient.empty() && bad.error.find("offset 1") != std::string::npos,
          "baseline guard");
    f.layers[1].tensors[1].tensor.MutableData<float>()[1] = 0;
    Check(Probe(f).complete, "recheck original");
    ++f.recipe.graph.revision;
    Check(!Probe(f).complete, "different graph");
}
void CoxTests() {
    Fixture f;
    f.layers.clear();
    f.run.module_nodes.clear();
    auto& g = f.recipe.graph;
    g.nodes.resize(1);
    g.edges.clear();
    f.recipe.losses.clear();
    f.options.samples = 3;
    f.Layer(2, 1, {1, 2, 3}, {0, 0, 0}, {0}, {0});
    for (auto& p : f.layers[0].ports)
        p.pin_id = -1;
    g.nodes.push_back({3, int(Type::CoxLoss), "Cox", {{0, 30, 0}, {0, 31, 1}, {1, 32, 3}}});
    g.nodes.push_back({4, int(Type::Adam), "Adam", {{0, 40, 3}}});
    g.edges.push_back({2, 21, 3, 30, 0});
    g.edges.push_back({1, 12, 3, 31, 0});
    g.edges.push_back({3, 32, 4, 40, 0});
    std::sort(g.edges.begin(), g.edges.end());
    f.recipe.losses[3] = {};
    f.run.studio_graph = g.Encode();
    f.run.label_values = {1, 1, 1, 1, 3, 0};
    f.run.label_shape = {3, 2};
    auto& t = f.run.trace;
    t.evaluation_source = 1;
    t.evaluation_rows = {4, 5, 6};
    t.evaluation_parts = {0, 0, 0};
    auto r = Probe(f);
    Check(r.complete && r.probes[2].status == gradient::Status::Agree && r.risk.size() == 3 &&
              r.risk[0].at_risk == 3 && std::abs(r.base - std::log(3.)) < 1e-5 &&
              std::abs(r.backward + 1. / 6) < 1e-5,
          "Cox ties " + r.error);
    t.evaluation_parts[2] = 1;
    Check(!Probe(f).complete, "mixed splits");
    t.evaluation_parts[2] = 0;
    t.evaluation_rows[2] = 4;
    Check(!Probe(f).complete, "duplicate");
    t.evaluation_rows[2] = 6;
    f.run.label_values = {1, 0, 2, 0, 3, 0};
    Check(!Probe(f).complete, "no events");
    f.run.label_values.back() = 1;
    Check(!Probe(f).complete, "no peer");
    f.run.label_values.back() = .1f;
    Check(!Probe(f).complete, "event domain");

    // Use the same 24 fixed items as the independent computation-truth oracle.
    const auto path = std::filesystem::path(__FILE__).parent_path() / "computation_truth" / "fixtures" /
                      "time_to_event_pytorch_lifelines.json";
    std::ifstream input(path);
    const auto example = nlohmann::json::parse(input).at("cox_loss").at(0);
    const auto eta = example.at("eta").get<std::vector<float>>();
    const auto expected = example.at("gradient").get<std::vector<float>>();
    const size_t n = eta.size();
    f.layers.clear();
    f.run.module_nodes.clear();
    f.options.samples = n;
    f.Layer(2, 1, eta, eta, {1}, {0});
    f.recipe.graph = StudioRecording::Decode(f.run.studio_graph);
    f.run.label_shape = {n, 2};
    f.run.label_values.clear();
    t.evaluation_parts.assign(n, 0);
    t.evaluation_rows.clear();
    for (size_t i = 0; i < n; ++i) {
        f.run.label_values.push_back(example.at("time").at(i).get<float>());
        f.run.label_values.push_back(example.at("event").at(i).get<float>());
        t.evaluation_rows.push_back(i);
    }
    gradient::Settings settings;
    settings.offset = 2;
    auto full = Probe(f, settings);
    Check(full.complete && full.probes[2].status == gradient::Status::Agree &&
              std::abs(full.base - example.at("loss").get<double>()) < 1e-5 &&
              full.gradient.size() == expected.size(),
          "Cox full risk set " + full.error);
    for (size_t i = 0; i < n; ++i)
        Check(std::abs(full.gradient[i] - expected[i]) < 1e-5, "Cox gradient " + std::to_string(i));
    settings.offset = 15;
    auto censored = Probe(f, settings);
    Check(censored.complete && censored.probes[2].status == gradient::Status::Flat &&
              censored.risk[15].included == 0,
          "Cox outside every risk set");
}
template <class Run> void GradientBench(const char* tag, Run run) {
    std::vector<double> samples;
    size_t pool = 0, buffers = 0, locked = 0, active = 0;
    gradient::Result r;
    for (int i = 0; i <= 20; ++i) {
        auto start = std::chrono::steady_clock::now();
        r = run();
        Check(r.complete && r.probes[2].status == gradient::Status::Agree,
              "benchmark check " + r.error + " " + std::to_string(r.backward) + " vs " +
                  std::to_string(r.probes[2].slope));
        if (i)
            samples.push_back(
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
        af::deviceMemInfo(&pool, &buffers, &locked, &active);
    }
    std::sort(samples.begin(), samples.end());
    std::cout << "Replay gradient " << tag << " " << r.device
              << " median_ms=" << (samples[9] + samples[10]) / 2 << " p95_ms=" << samples[18]
              << " values=" << r.ValueBytes() << " read=" << r.read_bytes << " reads=" << r.reads
              << " af_locked=" << locked << " af_pool=" << pool << " slope=" << r.backward
              << " measured=" << r.probes[2].slope << std::endl;
}

paired::Result PairRows(Fixture &f, paired::Settings s = {}, bool cancelled = false) {
    LayerCapture snapshot(f.options, f.layers, 0, 0);
    return paired::Evaluate(f.recipe, {f.run, snapshot}, s, std::atomic_bool{cancelled});
}
void PairedTests() {
    using ModeP = paired::Mode;
    Fixture f;
    auto good = PairRows(f);
    Check(good.complete && good.calls.size() == 6 && good.BRow(0) == 1 && good.BRow(1) == 0 &&
              good.Compare({}).checked == 24 && !good.Compare({}).first,
          "aligned heads " + good.error);
    paired::Settings s;
    s.freeze_labels = true;
    auto control = PairRows(f, s);
    auto report = control.Compare({});
    Check(control.complete && report.first && report.first->call == 4 && report.first->offset == 0 &&
              report.different == 4 && report.path[3].different == 0,
          "label control " + control.error);
    auto &call = good.calls.front();
    call.b[2] = 2.125f;
    Check(!good.Compare({.125, 0}).first && good.Compare({.124, 0}).first &&
              !good.Compare({0, .0625}).first && good.Compare({0, .0624}).first,
          "inclusive tolerance");
    call.b[2] = std::numeric_limits<float>::quiet_NaN();
    Check(good.Compare({1, 1}).first.has_value() && !paired::Tolerance{-1, 0}.Valid(), "invalid values");
    Check(!PairRows(f, {}, true).complete, "pair cancellation");
    s.position = 2;
    Check(!PairRows(f, s).complete, "invalid rotation");
    f.layers.pop_back();
    Check(PairRows(f).error.find("4 of 4") != std::string::npos &&
              PairRows(f).error.find("#5 IN 50") != std::string::npos,
          "missing call identity");
    f = Fixture{};
    f.recipe.graph.project = "other";
    Check(!PairRows(f).complete, "different project");
    f = Fixture{};
    f.layers.back().tensors.erase(f.layers.back().tensors.begin());
    Check(PairRows(f).error.find("#5 IN 50") != std::string::npos, "missing input identity");
    for (auto type : {Type::Dropout, Type::CoxLoss}) {
        f = Fixture{};
        f.recipe.graph.nodes[type == Type::Dropout ? 1 : 5].type = int(type);
        f.run.studio_graph = f.recipe.graph.Encode();
        Check(!PairRows(f).complete, "unsupported row contract");
    }
    f = Fixture{};
    f.layers.front().tensors[1].tensor = Tensor({2, 2}, DataType::Float32);
    Check(!PairRows(f).complete, "drifted baseline");

    for (auto type :
         {Type::TransformerDecoder, Type::CyxTransformerDecoder, Type::MultiHeadAttention, Type::LSTM}) {
        const bool mha = type == Type::MultiHeadAttention, lstm = type == Type::LSTM;
        Fixture seq;
        auto &graph = seq.recipe.graph;
        graph.nodes.resize(2);
        graph.nodes.back().type = int(type);
        graph.edges = {{1, 11, 2, 20, 0}};
        seq.run.studio_graph = graph.Encode();
        seq.run.module_nodes = {2};
        auto &params = seq.recipe.sequences[2];
        params = {{"num_heads", "2"}, {"dropout", "0"}, {"dim_feedforward", "8"}, {"ffn_dropout", "0"}};
        std::unique_ptr<Module> module;
        if (lstm) {
            params = {{"hidden_size", "4"}, {"return_sequences", "true"}};
            module = std::make_unique<LSTMModule>(4, 4, 1, false, true, 0.f);
        } else {
            params[mha ? "embed_dim" : "d_model"] = "4";
            if (mha)
                params["causal"] = "false";
            if (type == Type::CyxTransformerDecoder)
                params["repeat"] = "2";
            TransformerConfiguration cfg;
            Check(!ResolveTransformerConfiguration(type, params, cfg), "fixture config");
            if (mha)
                module = std::make_unique<MultiHeadAttentionModule>(4, 2, cfg.dropout, cfg.use_bias,
                                                                    ToMultiHeadAttentionOptions(cfg));
            else
                module = std::make_unique<TransformerDecoderModule>(4, 2, cfg.feedforward_width, cfg.dropout,
                                                                    cfg.norm_first, cfg.ffn_dropout,
                                                                    ToTransformerBlockOptions(cfg));
        }
        module->SetTraining(false);
        std::vector<float> values(32);
        for (size_t i = 0; i < values.size(); ++i)
            values[i] = float(i % 7) * .125f;
        Tensor input({2, 4, 4}, values.data());
        const int32_t lengths[] = {2, 4};
        Tensor len({2}, lengths, DataType::Int32);
        auto *reader = dynamic_cast<WindowedSequenceLengthReader *>(module.get());
        if (reader)
            reader->SetSequenceLengths(std::make_shared<SequenceLengths>(len, 4));
        LengthObservation observe;
        auto output = module->Forward(input);
        const auto *effective = LengthObservation::For(reader);
        Check(bool(effective) == bool(reader), "observe consumed lengths");
        seq.layers.resize(1);
        auto &l = seq.layers.front();
        l.tensors = {{Role::Input, "input", input}, {Role::Output, "output", output}};
        for (const auto &[key, t] : module->GetParameters())
            l.tensors.push_back({Role::Parameter, key, t});
        if (effective)
            l.tensors.push_back({Role::State, "effective_lengths", *effective});
        paired::Settings settings{lstm ? ModeP::Reset : mha ? ModeP::Padding : ModeP::Future, 2};
        SeedCurrentArrayFireRandomEngine(43);
        const af::array expected = af::randu(8);
        expected.eval();
        SeedCurrentArrayFireRandomEngine(43);
        auto pair = PairRows(seq, settings);
        Check(pair.complete && !pair.Compare({}).first && pair.Compare({}).checked == (reader ? 8 : 12),
              "sequence pair " + std::to_string(int(type)) + " " + pair.error);
        Check(af::allTrue<bool>(expected == af::randu(8)), "sequence replay changed random stream");
        if (lstm) {
            for (auto prior : {paired::Prior::Opposite, paired::Prior::Shifted}) {
                settings.prior = prior;
                auto next = PairRows(seq, settings);
                Check(next.complete && !next.Compare({}).first, "independent prior window");
            }
            l.tensors.push_back({Role::State, "initial_hidden", input});
            Check(!PairRows(seq, settings).complete, "explicit recurrent state");
        }
        if (!lstm)
            Check(pair.Difference(pair.calls[0], pair.settings.position * 4) > 0 ||
                      pair.calls[0].a != pair.calls[0].b || mha,
                  "edit must reach decoder");
        if (mha) {
            settings.mode = ModeP::Future;
            Check(!PairRows(seq, settings).complete, "bidirectional guard");
            settings.mode = ModeP::Padding;
            l.tensors.pop_back();
            Check(!PairRows(seq, settings).complete, "unknown padding");
        }
    }
}
template <class Run> void PairBench(const char *tag, Run run) {
    std::vector<double> times;
    size_t pool = 0, buffers = 0, locked = 0, active = 0;
    paired::Result pair;
    for (int i = 0; i <= 20; ++i) {
        const auto begin = std::chrono::steady_clock::now();
        pair = run();
        Check(pair.complete && !pair.Compare({}).first, "benchmark pair " + pair.error);
        if (i)
            times.push_back(
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count());
        af::deviceMemInfo(&pool, &buffers, &locked, &active);
    }
    std::sort(times.begin(), times.end());
    std::cout << "Paired " << tag << " " << pair.device << " median_ms=" << (times[9] + times[10]) / 2
              << " p95_ms=" << times[18] << " values=" << pair.ValueBytes() << " read=" << pair.read_bytes
              << " af_locked=" << locked << " af_pool=" << pool << std::endl;
}

void Tests() {
    PairedTests();
    Fixture f;
    Edit mask{Mode::Mask, 4, 40}, replace{Mode::Replace, 3, 31};
    SeedCurrentArrayFireRandomEngine(42);
    const af::array expected = af::randu(8);
    expected.eval();
    SeedCurrentArrayFireRandomEngine(42);
    GradientTests();
    CoxTests();
    const auto masked = f.Test(mask);
    Check(masked.applied && masked.verified, "mask " + masked.error);
    Check(masked.path[2].trial_out == std::vector<float>({0, 0, -1, 0, 0, -1}), "preserve downstream bias");
    Check(!masked.path[3].changed && masked.heads[1].base.probability == masked.heads[1].trial.probability,
          "sibling changed");
    Check(std::abs(masked.heads[0].base.mean - .11786496) < 1e-6, "known CE");
    Check(f.Test({Mode::Mask, 5, 50}).path[3].changed && !f.Test({Mode::Mask, 5, 40}).applied, "consumer pin");
    auto weight = f.Test({Mode::Weight, 7, -1, 0});
    Check(weight.applied && weight.heads[1].trial.Contribution() == 0 &&
              weight.heads[1].trial.probability == weight.heads[1].base.probability,
          "loss-only edit");
    Check(!f.Test({Mode::Weight, 7, -1, -1}).applied, "invalid weight");
    Fixture ref;
    Check(f.Test(replace, &ref).applied, "matched reference");
    ref.layers[3].tensors[2].tensor.MutableData<float>()[0] = 1;
    Check(!f.Test(replace, &ref).applied, "weights differ");
    Fixture changed;
    changed.layers[0].tensors[0].tensor.MutableData<float>()[0] = 9;
    Check(!f.Test(replace, &changed).applied, "different items");
    changed.recipe.graph.project = "another";
    changed.run.studio_graph = changed.recipe.graph.Encode();
    Check(f.Test(replace, &changed).error.find("project") != std::string::npos, "different project");
    Check(!f.Test(mask, nullptr, true).verified && !f.Test(mask, nullptr, false, true).verified,
          "cancel or clipped");
    Fixture mismatch;
    mismatch.layers[2].tensors[1].tensor.MutableData<float>()[4] = 1;
    auto bad = mismatch.Test(mask);
    Check(!bad.verified && !bad.applied && bad.mismatch && bad.mismatch->call == 2 && bad.mismatch->output &&
              bad.mismatch->offset == 4 && bad.heads.empty(),
          "first mismatch");
    Fixture missing;
    missing.layers[1].invocation = 1;
    Check(!f.Test(replace, &missing).applied, "call");
    missing.layers[1].invocation = 0;
    missing.layers[1].ports.clear();
    Check(!missing.Test().verified, "missing port");
    missing.layers = f.layers;
    missing.layers[2].tensors.pop_back();
    Check(!missing.Test().verified, "missing parameter");
    missing.layers = f.layers;
    missing.layers[0].tensors[0].tensor = Tensor(std::vector<size_t>{3, 2});
    Check(!missing.Test().verified, "shape");
    missing.layers = f.layers;
    missing.recipe.graph.revision++;
    Check(!missing.Test().verified, "edited graph");
    for (auto type : {Type::Dropout, Type::LSTM}) {
        Fixture unavailable;
        unavailable.recipe.graph.nodes[2].type = int(type);
        unavailable.run.studio_graph = unavailable.recipe.graph.Encode();
        Check(!unavailable.Test().verified, "unrecorded state");
    }
    Fixture dense;
    dense.run.label_values = {1, 0, 0, 0, 1, 0};
    dense.run.label_shape = {2, 3};
    Check(dense.Test().verified, "one-hot targets");
    dense.recipe.losses[6]["class_weight"] = "balanced";
    Check(!dense.Test().verified, "class weights");
    dense.recipe.losses[6] = {{"label_smoothing", "0.00"}};
    Check(dense.Test().verified, "numeric equivalents of zero");
    dense.recipe.losses[6] = {{"reduction", "sum"}};
    Check(!dense.Test().verified, "sum reduction");
    dense.recipe.losses[6] = {{"weights", "1,2,3"}};
    Check(!dense.Test().verified, "class weight alias");
    Check(f.Test().peak == 0 && f.layers[2].tensors[1].tensor.ReadData<float>()[4] == 3, "input mutation");
    const af::array next = af::randu(8);
    Check(af::allTrue<bool>(expected == next), "random stream changed");
}

// The large case includes the private tensor copy but excludes file IO. With
// 192 rows the path exceeds the inspection budget before any model computation.
template <class Evaluate> void DeviceBench(const char* example, Evaluate evaluate) {
    namespace dc = device_compare;
    dc::Settings config;
    config.a.route = af::getActiveBackend() == AF_BACKEND_CUDA ? dc::Route::CUDA : dc::Route::CPU;
    for (auto route :
         {dc::Route::CPU, dc::Route::CUDA, dc::Route::Mapped, dc::Route::Fused, dc::Route::Outputs}) {
        if (route == dc::Route::CUDA && config.a.route != dc::Route::CUDA)
            continue;
        config.b = {route};
        if (config.b.Export() && !dc::HasOnnx())
            continue;
        std::vector<double> ms;
        dc::Result r;
        dc::Progress p;
        size_t pool = 0, n = 0, locked = 0, m = 0;
        for (int i = 0; i < 11; ++i) {
            r = evaluate(config, p);
            Check(r.error.empty() && !r.calls.empty(), "Device bench: " + r.error);
            if (i)
                ms.push_back(r.elapsed_ms);
            af::deviceMemInfo(&pool, &n, &locked, &m);
        }
        const auto report = dc::Compare(r, {});
        std::sort(ms.begin(), ms.end());
        std::cout << "Device bench " << example << " " << r.reference.name << " vs " << r.target.name
                  << " count=" << report.total << " default=" << report.different
                  << " exact=" << dc::Compare(r, {0, 0}).different << " recover=" << r.baseline
                  << " max_delta=" << report.peak << " median_ms=" << (ms[4] + ms[5]) / 2
                  << " payload=" << r.snapshot_bytes << " retained=" << r.ValueBytes()
                  << " exchange=" << r.target.exchange_bytes
                  << " upload_a=" << r.reference.uploaded << " read_a=" << r.reference.read
                  << " reads_a=" << r.reference.reads << " af_locked=" << locked << " af_pool=" << pool
                  << std::endl;
    }
}
void Wide() {
    for (size_t rows : {192, 128}) {
        Fixture f;
        f.options.samples = rows;
        f.run.label_shape = {rows};
        f.run.label_values.assign(rows, 0);
        f.run.module_nodes.clear();
        f.layers.clear();
        // Reuse the fixture wiring and replace the four model tensors.
        const size_t width = 1024;
        std::vector<float> features(rows * width, 1), identity(width * width), bias(width);
        for (size_t i = 0; i < width; ++i)
            identity[i * width + i] = 1;
        f.Layer(2, 1, features, features, identity, bias);
        f.Layer(3, 2, features, features);
        std::vector<float> weights(3 * width), logits(3 * rows);
        weights[0] = 1;
        for (size_t i = 0; i < rows; ++i)
            logits[3 * i] = 1;
        for (int i : {4, 5})
            f.Layer(i, 3, features, logits, weights, {0, 0, 0});
        f.recipe.graph = StudioRecording::Decode(f.run.studio_graph);
        if (rows == 192) {
            auto large = f.Test();
            Check(!large.verified && !large.read_bytes &&
                      large.error.find("inspection limit") != std::string::npos,
                  "inspection budget");
            continue;
        }
        for (auto edit : {Edit{}, Edit{Mode::Mask, 4, 40}}) {
            std::vector<double> times;
            size_t alloc = 0, buffers = 0, locked = 0, active = 0;
            Result last;
            for (int i = 0; i <= 20; ++i) {
                const auto start = std::chrono::steady_clock::now();
                auto result = f.Test(edit);
                const auto elapsed =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start);
                Check(result.verified && result.peak == 0 && result.applied == (edit.mode == Mode::Mask),
                      "wide case: " + result.error);
                if (i)
                    times.push_back(elapsed.count());
                af::deviceMemInfo(&alloc, &buffers, &locked, &active);
                if (i == 20)
                    last = std::move(result);
            }
            std::sort(times.begin(), times.end());
            std::cout << "Replay wide " << last.device << " node=" << edit.node << " count=" << last.compared
                      << " median_ms=" << (times[9] + times[10]) / 2 << " p95_ms=" << times[18]
                      << " payload=" << last.snapshot_bytes << " values=" << last.ValueBytes()
                      << " read=" << last.read_bytes << " af_locked=" << locked << " af_pool=" << alloc
                      << std::endl;
        }
        PairBench("wide", [&] { return PairRows(f); });
        GradientBench("wide", [&] { return Probe(f); });
        LayerCapture capture(f.options, f.layers, 0, 0);
        DeviceBench("wide", [&](device_compare::Settings config, device_compare::Progress& p) {
            return device_compare::Evaluate(f.recipe.graph, {f.run, capture}, config, p);
        });
    }
}

// Optional local benchmark on an existing two-head recording. Does not write to the store.
void DeviceTests() {
    namespace dc = device_compare;
    auto active = af::getActiveBackend();
    dc::Settings config;
    config.a.route = active == AF_BACKEND_CUDA     ? dc::Route::CUDA
                     : active == AF_BACKEND_OPENCL ? dc::Route::OpenCL
                                                   : dc::Route::CPU;
    config.a.index = af::getDevice();
    config.b = {dc::Route::CPU};
    Fixture f;
    auto evaluate = [&](bool cancel = false) {
        LayerCapture snapshot(f.options, f.layers, 0, 0);
        dc::Progress p;
        p.cancel = cancel;
        auto result = dc::Evaluate(f.recipe.graph, {f.run, snapshot}, config, p);
        Check(af::getActiveBackend() == active && af::getDevice() == config.a.index, "reader route restored");
        return result;
    };
    auto r = evaluate();
    Check(r.error.empty() && r.calls.size() == 4, "Device comparison: " + r.error);
    auto report = dc::Compare(r, {});
    Check(report.total == 20 && !report.different && r.reference.read == 80 && r.reference.reads == 4,
          "route accounting");
    Check(r.Related(0, 1) && !r.Related(1, 2) && r.calls[2].pin == 41, "follow exact pin");
    r.calls[0].b[3] += .01f;
    r.calls[3].b[1] = std::numeric_limits<float>::quiet_NaN();
    report = dc::Compare(r, {});
    Check(report.different == 2 && report.jump == dc::Point{0, 3}, "first difference");
    Check(dc::Next(r, report, {}, report.jump, true) == dc::Point{3, 1}, "reverse wrap");
    Check(dc::Next(r, report, {}, dc::Point{3, 1}, false) == report.jump, "forward wrap");
    Check(dc::Compare(r, {.5, 0}).different == 1, "nonfinite fails");
    Check(!evaluate(true).error.empty(), "cancel");
    config.b.index = 9999;
    Check(evaluate().calls.empty(), "no backend substitution");
    config.b.index = 0;
    if (dc::HasOnnx()) {
        for (auto route : {dc::Route::Mapped, dc::Route::Fused, dc::Route::Outputs}) {
            config.b.route = route;
            r = evaluate();
            Check(r.error.empty(), "ONNX comparison: " + r.error);
            report = dc::Compare(r, {});
            Check(!report.different && report.total == (route == dc::Route::Mapped  ? 20u
                                                        : route == dc::Route::Fused ? 16u
                                                                                    : 12u),
                  "ONNX coverage");
            Check(r.target.exchange_bytes > 0 && !r.target.artifact.empty() &&
                      report.Partial() == (route != dc::Route::Mapped),
                  "ONNX evidence");
            Check((route == dc::Route::Mapped) == !r.calls[1].isolated.empty(), "isolation boundary");
            if (route == dc::Route::Fused)
                Check(r.calls[1].group == 0 && !r.calls[0].Visible(), "verified fusion");
        }
    }
    config.b = {dc::Route::CPU};
    config.single_node = 4;
    r = evaluate();
    Check(r.calls.size() == 1 && r.single && r.calls.front().node == 4, "single scope: " + r.error);
    f.layers[2].invocation = 1;
    Check(evaluate().calls.empty(), "repeated call");
    f.layers[2].invocation = 0;
    config.single_node = -1;
    f.layers[2].ports[1].pin_id = 999;
    Check(evaluate().calls.empty(), "misbound pin");
    f.layers[2].ports[1].pin_id = 41;
    f.recipe.graph.edges.pop_back();
    Check(evaluate().calls.empty(), "edited graph");
    f.recipe.graph = StudioRecording::Decode(f.run.studio_graph);
    f.layers[3].tensors[1].tensor.MutableData<float>()[1] += 1.f;
    Check(evaluate().calls.empty(), "failed recovery");
}
void Bench(const char* root, const char* id, const char* ref) {
    ScopedDebugRunRootOverrideForTesting isolated(root);
    Request req;
    req.run = id;
    req.label = EpochCaptureLabel(3);
    auto run = LoadTrainingRunRecord(id);
    Check(run.has_value(), "missing training run");
    req.recipe.graph = StudioRecording::Decode(run->studio_graph);
    req.recipe.losses[9]["loss_weight"] = "1";
    req.recipe.losses[11]["loss_weight"] = "0.3";
    req.reference_run = ref;
    req.reference_label = req.label;
    const std::atomic_bool stop{false};
    gradient::Settings settings;
    settings.offset = 1;
    DeviceBench("saved", [&](device_compare::Settings config, device_compare::Progress& p) {
        return device_compare::Read(req, config, p);
    });
    PairBench("saved", [&] { return paired::Read(req, {}, stop); });
    GradientBench("saved", [&] { return gradient::Read(req, settings, stop); });
    for (auto edit : {Edit{}, Edit{Mode::Mask, 6, 13}, Edit{Mode::Mask, 10, 22}, Edit{Mode::Weight, 11, -1, 0},
                      Edit{Mode::Replace, 5, 12}}) {
        if (edit.mode == Mode::Replace && req.reference_run.empty())
            continue;
        req.edit = edit;
        std::vector<double> samples;
        Result r;
        size_t alloc = 0, buffers = 0, locked = 0, active = 0;
        for (int i = 0; i <= 20; ++i) {
            r = Read(req, stop);
            Check(r.verified && (edit.mode == Mode::Verify || r.applied), "recording: " + r.error);
            Check(r.compared == 1024 && r.heads.size() == 2, "coverage");
            if (i)
                samples.push_back(r.elapsed_ms);
            af::deviceMemInfo(&alloc, &buffers, &locked, &active);
        }
        std::sort(samples.begin(), samples.end());
        double total = 0;
        int changed = 0;
        for (const auto& h : r.heads) {
            total += r.applied ? h.trial.Contribution() : h.base.Contribution();
            if (r.applied)
                for (size_t i = 0; i < r.targets.size(); ++i)
                    changed += h.trial.prediction[i] != h.base.prediction[i];
        }
        std::cout << "Replay " << r.device << " node=" << edit.node << " total=" << total << " flips=" << changed
                  << " max_error=" << r.peak << " median_ms=" << (samples[9] + samples[10]) / 2
                  << " p95_ms=" << samples[18] << " payload=" << r.snapshot_bytes << " values=" << r.ValueBytes()
                  << " read=" << r.read_bytes << " af_locked=" << locked << " af_pool=" << alloc << std::endl;
    }
}
} // namespace
int main(int argc, char** argv) try {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_studio_controlled_replay"))
        return 1;
    Tests();
    DeviceTests();
    if (argc >= 3) {
        Bench(argv[1], argv[2], argc > 3 ? argv[3] : "");
        Wide();
    }
    std::cout << "Controlled replay tests passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
