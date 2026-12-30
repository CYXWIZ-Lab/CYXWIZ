// Verify saved Dense and ReLU paths, isolated branch masks, loss weights and reference substitutions.
#include "core/studio_controlled_replay.h"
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

void Tests() {
    Fixture f;
    Edit mask{Mode::Mask, 4, 40}, replace{Mode::Replace, 3, 31};
    SeedCurrentArrayFireRandomEngine(42);
    const af::array expected = af::randu(8);
    expected.eval();
    SeedCurrentArrayFireRandomEngine(42);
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
    }
}

// Optional local benchmark on an existing two-head recording. Does not write to the store.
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
