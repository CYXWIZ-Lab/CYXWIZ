// Validation passes keep their time over a long training run: the ArrayFire state carried from one step to the next (BatchNorm running statistics, optimizer moments, the training health sums) is evaluated where it is updated.
//
// Left lazy, such state is one ArrayFire expression over every step so far.
// The call-centre sentiment example (Flatten, BatchNorm, Dense) showed it: on
// the CPU each validation pass took longer than the one before (25 s, 56 s,
// 136 s ... ~9 min) while training epochs kept their time, and on NVIDIA OpenCL
// training stopped with a kernel over the 4352-byte parameter limit. The
// BatchNorm update was never evaluated, and af::eval(a, b) on const arrays
// evaluates copies (algorithms/arrayfire_eval.h).
//
// This test trains a Flatten -> BatchNorm -> Dense model with Adam and the
// training health recorder, as TrainingExecutor does, for several epochs and
// times every training epoch and validation pass. It fails when a validation
// batch (a forward pass) costs more than a training step (forward, backward and
// the Adam step) several times over, or when the late passes take much longer
// than the early ones. Before the fix (CPU, 2026-12-06) a validation batch here
// took 1.2 s to 5.6 s against training steps of 0.06 s to 0.13 s, and the passes
// grew from 6 s to 34 s; after it they take about 0.03 s, with the same losses.
// The static rule beside it is scripts/checks/check_carried_state_eval.py.
//
// CYXWIZ_TEST_ARRAYFIRE_BACKEND=cpu|cuda|opencl|oneapi picks the device; unset,
// the ArrayFire CPU device runs it.

#include <cyxwiz/losses/classification.h>
#include <cyxwiz/optimizers/adam.h>
#include <cyxwiz/sequential.h>
#include <cyxwiz/tensor.h>

#include "../src/core/training_health.h"
#include "algorithms/arrayfire_eval.h"
#include "algorithms/arrayfire_launch_limits.h"
#include "computation_truth/test_device_selection.h"

#include <arrayfire.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <optional>
#include <stdexcept>
#include <vector>

namespace {

using cyxwiz::Tensor;

static_assert(cyxwiz::detail::AlignmentFramesPerEvaluation(9, 0) == 9);
static_assert(cyxwiz::detail::AlignmentFramesPerEvaluation(9, 1024) == 2);
static_assert(cyxwiz::detail::AlignmentFramesPerEvaluation(9, 2048) == 4);
static_assert(cyxwiz::detail::AlignmentFramesPerEvaluation(1, 4096) == 1);
static_assert(cyxwiz::detail::PitchFramesPerEvaluation(0) == 2);
static_assert(cyxwiz::detail::PitchFramesPerEvaluation(4095) == 1);
static_assert(cyxwiz::detail::PitchFramesPerEvaluation(4096) == 2);

constexpr size_t kFeatures = 2048;
constexpr size_t kBatch = 32;
constexpr int kStepsPerEpoch = 60;
constexpr int kValidationBatches = 6;
constexpr int kEpochs = 6;
// A validation batch may cost this many training steps; a late pass this many
// early ones (timing noise on a shared machine). The unevaluated state went far
// past both.
constexpr double kAllowedBatchPerStep = 2.0;
constexpr double kAllowedGrowth = 4.0;
// Passes this short are all noise: below it no growth is judged.
constexpr double kNoiseFloorSeconds = 0.05;

Tensor Labels(size_t rows, uint64_t seed) {
    std::vector<int32_t> ids(rows);
    for (size_t i = 0; i < rows; ++i) ids[i] = static_cast<int32_t>((i * 7 + seed) % 3);
    return Tensor({rows}, ids.data(), cyxwiz::DataType::Int32);
}

double Seconds(std::chrono::steady_clock::time_point since) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - since).count();
}

void CheckEvaluationGroups() {
    using cyxwiz::ArrayEvalMode;
    using cyxwiz::EvalArrayList;
    using cyxwiz::EvalArrays;
    EvalArrayList({});

    // Each update has three independent buffers. A single launch for these
    // means exceeded a 1024-byte OpenCL parameter budget on the second sample.
    std::vector<af::array> means(40);
    std::vector<af::array*> list;
    for (auto& mean : means) {
        mean = af::constant(0, 2, f32);
        list.push_back(&mean);
    }
    for (int step = 0; step < 3; ++step) {
        for (size_t i = 0; i < means.size(); ++i) {
            const float x = static_cast<float>(i + 1);
            const float values[] = {x, -x}, weights[] = {2.f, 3.f};
            means[i] = (means[i] + af::array(2, values) * af::array(2, weights)) * 0.5f;
        }
        EvalArrayList(list);
    }
    auto check_pair = [](const af::array& value, float first, float second) {
        if (value.dims() != af::dim4(2) || value.type() != f32)
            throw std::runtime_error("incorrect grouped evaluation shape or dtype");
        float pair[2];
        value.host(pair);
        if (pair[0] != first || pair[1] != second) throw std::runtime_error("incorrect grouped evaluation");
    };
    for (size_t i = 0; i < means.size(); ++i) {
        const float x = static_cast<float>(i + 1);
        check_pair(means[i], 1.75f * x, -2.625f * x);
    }

    // Shared inputs at the fusion boundary and a fixed pack just beyond it.
    af::array out[9];
    for (int count : {7, 8, 9}) {
        list.clear();
        for (int i = 0; i < count; ++i) {
            out[i] = means[0] + static_cast<float>(i);
            list.push_back(&out[i]);
        }
        if (count == 9) {
            EvalArrays(out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7], out[8]);
        } else {
            EvalArrayList(list, ArrayEvalMode::SharedInputs);
        }
        for (int i = 0; i < count; ++i) check_pair(out[i], 1.75f + i, -2.625f + i);
    }

    // Validate the tail even when the first eight outputs form a valid group.
    auto expect_error = [](af_err code, auto evaluate) {
        try {
            evaluate();
        } catch (af::exception& error) {
            if (error.err() == code) return;
            throw;
        }
        throw std::runtime_error("invalid evaluation group accepted");
    };
    out[8] = af::constant(0, 1, 2, f32);  // same element count, different dimensions
    expect_error(AF_ERR_SIZE, [&] { EvalArrayList(list, ArrayEvalMode::SharedInputs); });
    out[8] = af::constant(0, 2, s32);
    expect_error(AF_ERR_TYPE, [&] { EvalArrayList(list); });
    expect_error(AF_ERR_TYPE, [&] {
        EvalArrays(out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7], out[8]);
    });
    list.back() = nullptr;
    try {
        EvalArrayList(list);
        throw std::runtime_error("null evaluation input accepted");
    } catch (const std::invalid_argument&) {
    }
}

int Run() {
    std::optional<cyxwiz::test::RequestedTestDevice> request;
    if (!cyxwiz::test::ReadRequestedTestDevice(request)) return EXIT_FAILURE;
    if (!request) request = cyxwiz::test::RequestedTestDevice{cyxwiz::DeviceType::CPU, 0, "cpu"};
    if (!cyxwiz::test::ActivateTestDevice(*request)) return EXIT_FAILURE;
    CheckEvaluationGroups();

    cyxwiz::SequentialModel model;
    model.Add<cyxwiz::FlattenModule>();
    model.Add<cyxwiz::BatchNormModule>(kFeatures);
    model.Add<cyxwiz::LinearModule>(kFeatures, 64);
    model.Add<cyxwiz::ReLUModule>();
    model.Add<cyxwiz::DropoutModule>(0.3f);
    model.Add<cyxwiz::LinearModule>(64, 3);
    cyxwiz::CrossEntropyLoss loss;
    cyxwiz::AdamOptimizer adam(1e-4);
    cyxwiz::TrainingHealthRecorder health;

    std::vector<Tensor> train_x, train_y, val_x, val_y;
    for (int i = 0; i < 8; ++i) {
        train_x.push_back(Tensor::RandomSeeded({kBatch, kFeatures}, 100 + i));
        train_y.push_back(Labels(kBatch, i));
    }
    for (int i = 0; i < kValidationBatches; ++i) {
        val_x.push_back(Tensor::RandomSeeded({kBatch, kFeatures}, 900 + i));
        val_y.push_back(Labels(kBatch, i + 1));
    }

    std::vector<double> passes, epochs;
    for (int epoch = 1; epoch <= kEpochs; ++epoch) {
        // A training epoch: forward, loss, backward, health, Adam step.
        model.SetTraining(true);
        const auto train_start = std::chrono::steady_clock::now();
        for (int s = 0; s < kStepsPerEpoch; ++s) {
            const Tensor& x = train_x[s % train_x.size()];
            const Tensor& y = train_y[s % train_y.size()];
            const Tensor predictions = model.Forward(x);
            (void)loss.Forward(predictions, y).ReadData<float>();
            model.Backward(loss.Backward(predictions, y));
            auto params = model.GetTrainableParameters();
            auto grads = model.GetGradients();
            health.OnStep(grads);
            adam.Step(params, grads);
            model.SetParameters(params);
        }
        af::sync();
        epochs.push_back(Seconds(train_start));

        // A validation pass in eval mode, the health recorder watching.
        model.SetTraining(false);
        model.SetForwardObserver([&health](size_t index, const cyxwiz::Module& module, const Tensor& output) {
            health.OnValidationOutput(index, module, output);
        });
        const auto start = std::chrono::steady_clock::now();
        double val_loss = 0.0;
        for (int v = 0; v < kValidationBatches; ++v) {
            val_loss += loss.Forward(model.Forward(val_x[v]), val_y[v]).ReadData<float>()[0];
        }
        af::sync();
        passes.push_back(Seconds(start));
        model.SetForwardObserver({});
        (void)health.EndEpoch(epoch, model.GetTrainableParameters());
        std::printf("epoch %d: training %.3f s, validation pass %.3f s (loss %.4f)\n", epoch, epochs.back(),
                    passes.back(), val_loss / kValidationBatches);
        std::fflush(stdout);
    }

    bool ok = true;
    for (size_t e = 1; e < passes.size(); ++e) {
        const double per_batch = passes[e] / kValidationBatches;
        const double per_step = epochs[e] / kStepsPerEpoch;
        if (passes[e] > kNoiseFloorSeconds && per_batch > kAllowedBatchPerStep * per_step) {
            std::printf("FAIL: epoch %zu: a validation batch took %.3f s, a training step %.3f s: the forward "
                        "pass recomputes state carried across training steps\n",
                        e + 1, per_batch, per_step);
            ok = false;
        }
    }
    // The first pass also pays first-use costs: the early passes are 2 and 3.
    const double early = std::max({passes[1], passes[2], kNoiseFloorSeconds});
    const double late = std::min(passes[passes.size() - 2], passes.back());
    if (late > kAllowedGrowth * early) {
        std::printf("FAIL: the last validation passes took %.3f s, more than %.0f times the early %.3f s: "
                    "state carried across training steps grows as a lazy ArrayFire expression\n",
                    late, kAllowedGrowth, early);
        ok = false;
    }
    if (!ok) return EXIT_FAILURE;
    std::printf("Validation passes keep their time over %d epochs of %d steps (early %.3f s, late %.3f s)\n",
                kEpochs, kStepsPerEpoch, early, late);
    return EXIT_SUCCESS;
}

}  // namespace

int main() {
    try {
        return Run();
    } catch (const std::exception& e) {
        std::printf("FAIL: %s\n", e.what());
        return EXIT_FAILURE;
    }
}
