// An optimizer that keeps its state in the host's memory (Adam, AdamW, NAdam:
// SetStateInHostMemory) steps to the same values, bit for bit, as one that keeps
// it on the device: clipped and penalised, for tensors of every size and number of
// axes, switched in mid-run, saved by one and loaded by the other. Between steps
// the device holds less by the state's bytes, a step holds a few tensors of its
// largest parameter's size there and no new memory of the host's, and saving or
// loading never holds the state twice. An optimizer that cannot says so by name.
#include "../src/core/checkpoint_payload_io.h"
#include "../src/core/executable_model.h"
#include "../src/core/model_memory_estimate.h"
#include "../src/core/optimizer_step.h"
#include "algorithms/arrayfire_backend_utils.h"
#include "computation_truth/test_device_selection.h"

#include <cyxwiz/memory_manager.h>
#include <cyxwiz/optimizer.h>
#include <cyxwiz/sequential.h>
#include <cyxwiz/tensor.h>

#include <arrayfire.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace cyxwiz;

namespace {

using Tensors = std::map<std::string, Tensor>;
using MakeOptimizer = std::function<std::unique_ptr<Optimizer>()>;
constexpr double kMiB = 1024.0 * 1024.0;

int failures = 0;

void Check(bool condition, const std::string& message) {
    if (condition) return;
    ++failures;
    std::cout << "FAIL: " << message << "\n";
}

Tensor Random(const std::vector<size_t>& shape, unsigned seed, float scale) {
    size_t n = 1;
    for (const size_t d : shape) n *= d;
    std::vector<float> values(n);
    std::mt19937 rng(seed);
    for (float& v : values) v = scale * (static_cast<float>(rng() >> 8) / 8388608.0f - 1.0f);
    return Tensor(shape, values.data(), DataType::Float32);
}

// The first name whose tensors differ in a bit, empty when none does.
std::string FirstDifference(const Tensors& a, const Tensors& b) {
    if (a.size() != b.size()) return "the number of tensors";
    for (const auto& [name, tensor] : a) {
        const auto other = b.find(name);
        if (other == b.end() || tensor.Shape() != other->second.Shape() ||
            tensor.GetDataType() != other->second.GetDataType() ||
            std::memcmp(tensor.ReadData(), other->second.ReadData(), tensor.NumBytes()) != 0) {
            return name;
        }
    }
    return {};
}

// Dense layers of the given widths, each with a bias, on fixed weights.
SequentialExecutableModel Network(const std::vector<size_t>& widths) {
    auto model = std::make_unique<SequentialModel>();
    for (size_t i = 0; i + 1 < widths.size(); ++i) model->Add<LinearModule>(widths[i], widths[i + 1]);
    unsigned seed = 1;
    Tensors weights = model->GetParameters();
    for (auto& [name, weight] : weights) weight = Random(weight.Shape(), seed++, 0.5f);
    model->SetParameters(weights);
    return SequentialExecutableModel(std::move(model));
}

const std::vector<std::pair<std::string, MakeOptimizer>>& Supported() {
    static const std::vector<std::pair<std::string, MakeOptimizer>> optimizers = {
        {"Adam", [] { return std::make_unique<AdamOptimizer>(0.01); }},
        {"AdamW",
         [] {
             auto optimizer = std::make_unique<AdamWOptimizer>(0.01, 0.9, 0.999, 1e-8, 0.1);
             optimizer->SetNoDecayParameters({"layer0.bias"});
             return optimizer;
         }},
        {"NAdam", [] { return std::make_unique<NAdamOptimizer>(0.01); }},
    };
    return optimizers;
}

void PlaceState(Optimizer& optimizer, bool in_host, const std::string& what) {
    std::string why;
    Check(optimizer.SetStateInHostMemory(in_host, why) && why.empty() && optimizer.StateInHostMemory() == in_host,
          what + ": its state goes where it is asked to " + why);
}

// Each moment is where it belongs: in the host's memory from kHostStateBytes on.
// stepped: the small ones are on the device (a loaded one waits for its step).
void CheckWhere(const Optimizer& optimizer, bool in_host, size_t expected_in_host, const std::string& what,
                bool stepped = true) {
    OptimizerState header;
    std::string error, last;
    size_t held_in_host = 0;
    bool sorted = true;
    const bool visited = optimizer.VisitState(header, [&](const std::string& name, const Tensor& tensor) {
        sorted &= last < name;
        last = name;
        if (name.find("_moment/") == std::string::npos) return true;
        if (!stepped && tensor.NumBytes() < Optimizer::kHostStateBytes) return true;
        const bool host = tensor.HasCurrentHostData();
        held_in_host += host;
        Check(host == (in_host && tensor.NumBytes() >= Optimizer::kHostStateBytes),
              what + ": " + name + " is " + (host ? "in the host's memory" : "on the device"));
        return true;
    }, error);
    Check(visited && sorted && header.tensors.empty() && !header.optimizer_type.empty(),
          what + ": the state is visited in the order of its names " + error);
    Check(held_in_host == (in_host ? expected_in_host : 0), what + ": " + std::to_string(held_in_host) + " moments in the host's memory");
}

void CheckSame(SequentialExecutableModel& a, const Optimizer& of_a, SequentialExecutableModel& b, const Optimizer& of_b,
               int steps, const std::string& what) {
    const std::string weight = FirstDifference(a.GetParameters(), b.GetParameters());
    Check(weight.empty(), what + ": the weights differ in " + weight);
    OptimizerState x, y;
    std::string error;
    Check(of_a.ExportState(x, error) && of_b.ExportState(y, error), what + ": " + error);
    const std::string moment = FirstDifference(x.tensors, y.tensors);
    Check(moment.empty(), what + ": the exported states differ in " + moment);
    Check(x.optimizer_type == y.optimizer_type && x.step_count == steps && y.step_count == steps &&
              x.hyperparameters == y.hyperparameters,
          what + ": the exported settings differ");
}

// The bytes a checkpoint holds of the optimizer, and back.
std::string Save(const Optimizer& optimizer, const std::string& what) {
    std::string bytes, error;
    uint64_t announced = 0;
    Check(StreamOptimizerPayloadV2(
              optimizer, [&](uint64_t size) { announced = size; return true; },
              [&](std::string_view part) { bytes += part; return true; }, error) &&
              announced == bytes.size(),
          what + ": saves " + error);
    return bytes;
}

void Load(const std::string& bytes, Optimizer& optimizer, const std::string& what) {
    size_t at = 0;
    std::string error;
    Check(ReadOptimizerPayloadV2(
              bytes.size(),
              [&](char* to, size_t count) {
                  if (count > bytes.size() - at) return false;
                  std::memcpy(to, bytes.data() + at, count);
                  at += count;
                  return true;
              },
              {}, optimizer, error),
          what + ": loads " + error);
}

// The same steps with the state on the device, in the host's memory, switched
// in mid-run, and handed over in the middle from each side to the other.
void CheckSameValues(const std::string& sizes, const std::vector<size_t>& widths, size_t moments_in_host,
                     bool clip_and_penalty, unsigned steps) {
    OptimizerStepSettings settings;
    if (clip_and_penalty) {
        settings.grad_clip_norm = 0.5f;
        settings.regularization_l1 = 0.001f;
        settings.regularization_l2 = 0.01f;
    }
    std::vector<Tensors> gradients(steps);
    {
        auto shapes = Network(widths);
        unsigned seed = 100;
        for (Tensors& of_step : gradients)
            for (const auto& [name, param] : shapes.GetTrainableParameters()) of_step[name] = Random(param.Shape(), seed++, 0.3f);
    }
    for (const auto& [name, make] : Supported()) {
        const std::string what = name + ", " + sizes + (clip_and_penalty ? ", clip and penalty" : "");
        const auto step = [&](SequentialExecutableModel& model, Optimizer& optimizer, unsigned number) {
            Tensors own = gradients[number];
            AdamRoute route;
            OptimizerStepSettings with_route = settings;
            with_route.joint_adam = &route;  // as a stage steps: refused where the state is in the host's memory
            ApplyOptimizerStep(model, optimizer, own, with_route);
            if (optimizer.StateInHostMemory()) Check(!route.together, what + ": the joint step is off");
        };
        auto model = Network(widths), host_model = Network(widths);
        const auto device = make(), host = make();
        PlaceState(*host, true, what);
        std::string middle, host_middle;
        Tensors weights_then;
        for (unsigned number = 0; number < steps; ++number) {
            step(model, *device, number);
            step(host_model, *host, number);
            CheckWhere(*device, false, moments_in_host, what + ", on the device");
            CheckWhere(*host, true, moments_in_host, what + ", in the host's memory");
            if (number + 1 == steps / 2) {
                middle = Save(*device, what);
                host_middle = Save(*host, what);
                Check(middle == host_middle, what + ": both save the same bytes");
                weights_then = model.GetParameters();
            }
        }
        CheckSame(model, *device, host_model, *host, static_cast<int>(steps), what);

        // One side's checkpoint goes on at the other
        for (const bool to_host : {true, false}) {
            const std::string handed = what + (to_host ? ", saved on the device, loaded in the host's memory"
                                                       : ", saved in the host's memory, loaded on the device");
            auto resumed = Network(widths);
            resumed.SetParameters(weights_then);
            const auto optimizer = make();
            PlaceState(*optimizer, to_host, handed);
            Load(to_host ? middle : host_middle, *optimizer, handed);
            if (to_host) CheckWhere(*optimizer, true, moments_in_host, handed, false);
            for (unsigned number = steps / 2; number < steps; ++number) step(resumed, *optimizer, number);
            CheckSame(model, *device, resumed, *optimizer, static_cast<int>(steps), handed);
        }

        // Back and forth in mid-run: what is there moves at once
        auto switched = Network(widths);
        const auto optimizer = make();
        for (unsigned number = 0; number < steps; ++number) {
            PlaceState(*optimizer, number % 2 == 1, what);
            if (number > 0) CheckWhere(*optimizer, number % 2 == 1, moments_in_host, what + ", switched");
            step(switched, *optimizer, number);
        }
        CheckSame(model, *device, switched, *optimizer, static_cast<int>(steps), what + ", switched in mid-run");
    }
}

// Parameters of one to four axes, no two of one length: in the host's memory the
// state has another order than a checkpoint's, and it must not show anywhere.
void CheckEveryShape() {
    constexpr int kSteps = 3;
    const std::vector<std::vector<size_t>> shapes = {{300007}, {517, 1031}, {1031, 517}, {37, 101, 129}, {3, 1000, 97},
                                                     {67, 33, 5, 41}, {2, 3, 200, 301}};
    for (const auto& [name, make] : Supported()) {
        Tensors on_device, in_host;
        std::vector<Tensors> gradients(kSteps + 1);
        unsigned seed = 1;
        for (size_t i = 0; i < shapes.size(); ++i) {
            const std::string parameter = "p" + std::to_string(i);
            on_device[parameter] = in_host[parameter] = Random(shapes[i], seed++, 0.5f);
            for (Tensors& of_step : gradients) of_step[parameter] = Random(shapes[i], seed++, 0.3f);
        }
        const std::string what = name + ", parameters of every shape";
        const auto check = [&](const Optimizer& device, const Optimizer& host, int steps, const std::string& when) {
            const std::string weight = FirstDifference(on_device, in_host);
            Check(weight.empty(), what + when + ": the weights differ in " + weight);
            OptimizerState x, y;
            std::string error;
            Check(device.ExportState(x, error) && host.ExportState(y, error) && x.step_count == steps, what + when + ": " + error);
            const std::string moment = FirstDifference(x.tensors, y.tensors);
            Check(moment.empty(), what + when + ": the exported states differ in " + moment);
            Check(Save(device, what) == Save(host, what), what + when + ": both save the same bytes");
            OptimizerState header;
            const size_t held = MemoryManager::GetAllocatedBytes();
            size_t described = 0;
            const bool all = host.VisitState(header, [&](const std::string& moment_name, const Tensor& tensor) {
                const Tensor& exported = y.tensors.at(moment_name);
                described += tensor.Shape() == exported.Shape() && tensor.GetDataType() == exported.GetDataType() &&
                             (!host.StateInHostMemory() || exported.NumElements() == 1 || !tensor.ReadData());
                return true;
            }, error, false);
            Check(all && described == y.tensors.size() && MemoryManager::GetAllocatedBytes() == held,
                  what + when + ": described without its values " + error);
        };
        const auto device = make(), host = make();
        PlaceState(*host, true, what);
        for (int step = 0; step < kSteps; ++step) {
            device->Step(on_device, gradients[step]);
            host->Step(in_host, gradients[step]);
            CheckWhere(*host, true, 2 * shapes.size(), what);
        }
        check(*device, *host, kSteps, "");

        // Each goes on with what the other saved, then with its own state moved
        const std::string of_device = Save(*device, what), of_host = Save(*host, what);
        Load(of_device, *host, what);
        Load(of_host, *device, what);
        check(*device, *host, kSteps, ", loaded across");
        PlaceState(*host, false, what);
        PlaceState(*device, true, what);
        check(*device, *host, kSteps, ", moved across");
        device->Step(on_device, gradients[kSteps]);
        host->Step(in_host, gradients[kSteps]);
        CheckWhere(*device, true, 2 * shapes.size(), what + ", moved across");
        check(*device, *host, kSteps + 1, ", moved across and stepped");
    }
}

void CheckUnsupported() {
    const std::vector<std::pair<std::string, MakeOptimizer>> optimizers = {
        {"SGD", [] { return std::make_unique<SGDOptimizer>(0.05, 0.9); }},
        {"RMSprop", [] { return std::make_unique<RMSpropOptimizer>(0.01); }},
        {"AdaGrad", [] { return std::make_unique<AdaGradOptimizer>(0.01); }},
        {"Adadelta", [] { return std::make_unique<AdadeltaOptimizer>(); }},
        {"LAMB", [] { return std::make_unique<LAMBOptimizer>(0.01); }},
    };
    for (const auto& [name, make] : optimizers) {
        const auto optimizer = make();
        std::string why;
        Check(!optimizer->SetStateInHostMemory(true, why) && why.find(name + " cannot") == 0 && !optimizer->StateInHostMemory(),
              name + " says no by name: " + why);
        why.clear();
        Check(optimizer->SetStateInHostMemory(false, why) && why.empty(), name + " keeps its state on the device");
    }
    // The joint step would bring every moment to the device at once
    AdamOptimizer adam(0.01);
    PlaceState(adam, true, "Adam");
    Tensors params{{"w", Random({4, 4}, 1, 1.0f)}};
    const Tensors gradients{{"w", Random({4, 4}, 2, 1.0f)}};
    std::string why;
    Check(!AdamOptimizer::StepTogether({{&adam, &params, &gradients}}, 0.0f, why, nullptr) &&
              why.find("host's memory") != std::string::npos && adam.GetStepCount() == 0,
          "the joint step refuses it: " + why);
}

struct DeviceBytes {
    size_t total = 0, in_use = 0;
};
DeviceBytes Held() {
    size_t buffers = 0, buffers_in_use = 0;
    DeviceBytes held;
    af::deviceMemInfo(&held.total, &buffers, &held.in_use, &buffers_in_use);
    return held;
}

// What is held each time a moment goes back to the host's memory: the most on the
// device (ArrayFire keeps what an update freed until the next one starts, so the
// reading after an update is the most of it) and the least in the host's.
struct {
    size_t device = 0, host = 0, moments = 0, laid_out_anew = 0;
} noted;
void Note(const ArrayFireHostSyncEvent& event) {
    noted.device = (std::max)(noted.device, Held().total);
    noted.host = (std::min)(noted.host, MemoryManager::GetAllocatedBytes());
    ++noted.moments;
    noted.laid_out_anew += event.tensor_layout != "arrayfire_column_major";
}

// Linear layers of the given widths
std::unique_ptr<SequentialModel> Layers(const std::vector<std::pair<size_t, size_t>>& widths) {
    auto model = std::make_unique<SequentialModel>();
    for (const auto& [rows, columns] : widths) model->Add<LinearModule>(rows, columns, false);
    return model;
}

// A step with the state in the host's memory: what the device holds between
// steps and during one.
void CheckDeviceMemory(const std::string& name, const MakeOptimizer& make, std::unique_ptr<SequentialModel> layers,
                       size_t tensors_a_step) {
    SequentialExecutableModel model(std::move(layers));
    Tensors gradients;
    std::map<std::string, uint64_t> trained;
    size_t state = 0, largest = 0, moments = 0;
    for (const auto& [parameter, param] : model.GetTrainableParameters()) {
        af::array values = af::randu(static_cast<dim_t>(param.NumElements())) - 0.5f;
        values.eval();
        gradients[parameter] = Tensor::FromRowMajorFlatArray(values, param.Shape());
        gradients[parameter].MoveToDevice();  // laid out now, not in the first step
        trained[parameter] = param.NumBytes();
        largest = (std::max)(largest, param.NumBytes());
        if (param.NumBytes() < Optimizer::kHostStateBytes) continue;
        state += 2 * param.NumBytes();
        moments += 2;
    }
    const auto optimizer = make();
    const auto step = [&] {
        Tensors own = gradients;
        ApplyOptimizerStep(model, *optimizer, own, {});
        af::sync();
    };
    // The middle one of five steps: printed, not checked, the PC may be busy
    const auto step_ms = [&] {
        std::array<double, 5> times;
        for (double& time : times) {
            const auto start = std::chrono::steady_clock::now();
            step();
            time = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        }
        std::sort(times.begin(), times.end());
        return times[2];
    };
    step();
    const double ms_on_device = step_ms();
    af::deviceGC();
    const size_t on_device = Held().in_use, host_before = MemoryManager::GetAllocatedBytes();
    PlaceState(*optimizer, true, name);
    step();
    const DeviceBytes between = Held();
    const size_t in_host = MemoryManager::GetAllocatedBytes() - host_before;
    af::deviceGC();
    const size_t host_then = MemoryManager::GetAllocatedBytes();
    noted = {};
    noted.host = host_then;
    MemoryManager::ResetPeak();
    {
        const ScopedArrayFireHostSyncObserver observer(Note);
        step();
    }
    const size_t host_peak = MemoryManager::GetPeakBytes();
    const double ms_in_host = step_ms();
    const double rise = (static_cast<double>(noted.device) - static_cast<double>(between.in_use)) / kMiB;
    const bool in_turn = name != "NAdam";
    const double estimate = static_cast<double>(LayerByLayerStepBytes(trained, 2, in_turn, true, true)) / kMiB;
    std::cout << name << ": " << trained.size() << " tensors up to " << largest / kMiB << " MiB, state " << state / kMiB
              << " MiB; the device holds " << on_device / kMiB << " MiB with it, " << between.in_use / kMiB
              << " without (" << between.total / kMiB << " with what it keeps for reuse); a step rises by " << rise
              << " MiB, estimated " << estimate << "; the optimizer's step takes " << ms_on_device << " ms with it, "
              << ms_in_host << " without\n";
    Check(on_device - between.in_use == state, name + ": the device holds less by the state's bytes");
    Check(in_host == state, name + ": the host's memory holds them once");
    Check(noted.host == host_then && host_peak == host_then && MemoryManager::GetAllocatedBytes() == host_then,
          name + ": a step writes them where they were, with no memory let go or taken");
    Check(noted.moments == moments && noted.laid_out_anew == 0, name + ": " + std::to_string(noted.moments) + " go back, " +
                                                                   std::to_string(noted.laid_out_anew) + " of them laid out anew");
    Check(between.total - between.in_use < Optimizer::kStepInTurnBytes, name + ": what the step freed is not kept on the device");
    const double most = static_cast<double>(tensors_a_step * largest) / kMiB;
    Check(rise <= most + 1.0, name + ": a step rises by " + std::to_string(rise) + " MiB, more than " +
                                  std::to_string(tensors_a_step) + " of its largest tensor");
    Check(rise <= estimate + 1.0 && rise >= estimate * 0.9, name + ": the estimate of the step is not what it takes");
}

// Saving and loading hold the state once, and one more tensor at most.
void CheckOneCopy() {
    constexpr size_t kTensors = 6, kBytes = 2048 * 1024 * sizeof(float);
    for (const bool in_host : {false, true}) {
        const std::string what = in_host ? "state in the host's memory" : "state on the device";
        Tensors params, gradients;
        for (size_t i = 0; i < kTensors; ++i) {
            params["p" + std::to_string(i)] = Random({2048, 1024}, static_cast<unsigned>(i), 0.5f);
            gradients["p" + std::to_string(i)] = Random({2048, 1024}, static_cast<unsigned>(i + 50), 0.3f);
        }
        for (const auto& supported : Supported()) {
            const std::string& name = supported.first;
            const MakeOptimizer& make = supported.second;
            const auto optimizer = make();
            PlaceState(*optimizer, in_host, name);
            optimizer->Step(params, gradients);
            const auto extra = [](const std::function<void()>& run) {
                const size_t before = MemoryManager::GetAllocatedBytes();
                MemoryManager::ResetPeak();
                run();
                return static_cast<double>(MemoryManager::GetPeakBytes() - before) / kBytes;
            };
            std::string bytes;
            const double saving = extra([&] { bytes = Save(*optimizer, name); });
            Check(saving <= 1.01, name + ", " + what + ": saving holds " + std::to_string(saving) + " more tensors");
            const auto other = make();
            PlaceState(*other, in_host, name);
            const double loading = extra([&] { Load(bytes, *other, name); });
            Check(loading <= 2 * kTensors + 1.01, name + ", " + what + ": loading holds " + std::to_string(loading) +
                                                      " tensors for a state of " + std::to_string(2 * kTensors));
            std::cout << name << ", " << what << ": saving holds " << saving << " more tensors, loading " << loading
                      << " for a state of " << 2 * kTensors << "\n";

            // A state that is given, not handed over, stays whole
            OptimizerState state;
            std::string error;
            Check(optimizer->ExportState(state, error), name + ": " + error);
            const Tensors given = state.tensors;
            Check(other->ImportState(state, error) && FirstDifference(state.tensors, given).empty(),
                  name + ": importing a state leaves it as it was " + error);
            // One that does not fit changes nothing
            state.tensors.erase("second_moment/p0");
            OptimizerState before, after;
            Check(other->ExportState(before, error) && !other->TakeState(std::move(state), error) && !error.empty() &&
                      other->ExportState(after, error) && FirstDifference(before.tensors, after.tensors).empty(),
                  name + ": a state with a part missing is refused whole");
        }
    }
}

// The tensor's own move: the values, and which side holds them.
void CheckTensorMoves() {
    const std::vector<std::vector<size_t>> shapes = {{700}, {300, 500}, {6, 70, 90}, {3, 5, 40, 60}, {2, 3, 4, 5, 6}};
    for (const auto& shape : shapes) {
        const std::string what = "a tensor of " + std::to_string(shape.size()) + " axes";
        const Tensor original = Random(shape, 3, 1.0f);
        Tensor tensor = original;
        af::sync();
        const size_t host = MemoryManager::GetAllocatedBytes(), device = Held().in_use;
        tensor.MoveToDevice();
        af::sync();
        Check(!tensor.HasCurrentHostData() && MemoryManager::GetAllocatedBytes() == host - tensor.NumBytes() &&
                  Held().in_use >= device + tensor.NumBytes(),
              what + " moves to the device");
        Check(FirstDifference({{"t", tensor}}, {{"t", original}}).empty(), what + " keeps its values");
    }
    for (Tensor none : {Tensor(), Tensor({0, 4}, DataType::Float32)}) {
        none.MoveToDevice();
        Check(none.NumBytes() == (none.Shape().empty() ? sizeof(float) : size_t{0}), "a tensor without values has nothing to move");
    }
}

}  // namespace

int main() try {
    if (!cyxwiz::test::SelectTestDeviceFromEnvironment()) return 1;
    CheckTensorMoves();
    CheckUnsupported();
    CheckEveryShape();
    for (const bool clip_and_penalty : {false, true}) {
        CheckSameValues("small tensors", {7, 11, 3}, 0, clip_and_penalty, 4);
        // 511 x 512 is below 1 MiB, 512 x 512 is 1 MiB, 512 x 900 above it
        CheckSameValues("tensors around 1 MiB", {511, 512, 512, 900}, 4, clip_and_penalty, 4);
        // 67 MiB, one tensor at a time
        CheckSameValues("a tensor above 64 MiB", {4096, 4300}, 2, clip_and_penalty, 2);
    }
    CheckOneCopy();
    const MakeOptimizer adam = Supported()[0].second, nadam = Supported()[2].second;
    // Every size another one: what ArrayFire keeps for reuse serves no other
    const std::vector<std::pair<size_t, size_t>> middle = {{2048, 2048}, {2048, 3072}, {2048, 4096}, {2048, 5120}, {2048, 6144}};
    CheckDeviceMemory("Adam", adam, Layers({{4096, 4096}, {4096, 4224}, {4096, 4352}}), 3);
    CheckDeviceMemory("Adam, one kernel", adam, Layers(middle), 5);
    CheckDeviceMemory("NAdam", nadam, Layers(middle), 5);
    // One size: what it keeps serves the next, and no more of it is taken
    CheckDeviceMemory("Adam, layers of one size", adam, Layers({{2048, 4096}, {2048, 4096}, {2048, 4096}, {2048, 4096}}), 5);
    // Its largest weight is not the last of its layer, so the new one waits there
    auto recurrent = std::make_unique<SequentialModel>();
    recurrent->Add<RNNModule>(256, 4096);
    CheckDeviceMemory("Adam, a layer of several weights", adam, std::move(recurrent), 3);
    std::cout << (failures ? "FAILED: " + std::to_string(failures) : std::string("State in the host's memory passed")) << "\n";
    return failures ? 1 : 0;
} catch (const std::exception& e) {
    std::cout << "FAIL: " << e.what() << "\n";
    return 1;
}
