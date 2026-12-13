#include "fused_work_limit.h"

#include "rl_device_presentation.h"

#include <cmath>
#include <mutex>
#include <utility>

namespace cyxwiz {

namespace {

std::mutex g_mutex;
std::vector<MeasuredFusedSpeed> g_measured;
// A test's limit per consumer, while one is set
bool g_test_set[2] = {false, false};
std::uint64_t g_test_work[2] = {0, 0};

size_t Index(FusedWorkConsumer consumer) { return consumer == FusedWorkConsumer::SupervisedChains ? 0 : 1; }

std::uint64_t ReferenceWork(FusedWorkConsumer consumer) {
    return consumer == FusedWorkConsumer::SupervisedChains ? kSupervisedChainReferenceWork : kRlNetworkReferenceWork;
}

double Factor(FusedWorkConsumer consumer) {
    return consumer == FusedWorkConsumer::SupervisedChains ? kSupervisedChainSpeedFactor : kRlNetworkSpeedFactor;
}

// The device families a consumer keeps a limit on
bool HasLimitOn(FusedWorkConsumer, DeviceType platform) { return platform == DeviceType::CUDA; }

// To the nearest 100,000, at least 100,000
std::uint64_t Rounded(double work) {
    constexpr double kStep = 100'000.0;
    const double steps = std::round(work / kStep);
    return static_cast<std::uint64_t>((steps < 1.0 ? 1.0 : steps) * kStep);
}

}  // namespace

std::string GroupedWork(std::uint64_t work) {
    std::string digits = std::to_string(work);
    for (size_t at = digits.size(); at > 3; at -= 3) digits.insert(at - 3, ",");
    return digits;
}

std::string FusedWorkLimit::Sentence() const {
    if (work == 0) return {};
    const std::string up_to = std::string(rl_device::kFusedNetworkLimitWords) + " " + GroupedWork(work) + " rows x weights";
    if (measured)
        return "On " + (device_name.empty() ? std::string("this GPU") : device_name) + ", the " + up_to +
               " (measured by Verify" + (measured_on.empty() ? std::string() : " on " + measured_on) + ")";
    return "The " + up_to + " (a reference figure from a GTX 1050 Ti; Verify measures your GPU)";
}

void SetMeasuredFusedSpeeds(std::vector<MeasuredFusedSpeed> measured) {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_measured = std::move(measured);
}

std::vector<MeasuredFusedSpeed> MeasuredFusedSpeeds() {
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_measured;
}

FusedWorkLimit FusedWorkLimitFor(const NeuralDeviceTarget& target, FusedWorkConsumer consumer) {
    FusedWorkLimit limit;
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_test_set[Index(consumer)]) {
        limit.work = g_test_work[Index(consumer)];
        return limit;
    }
    if (!HasLimitOn(consumer, target.platform)) return limit;
    for (const MeasuredFusedSpeed& speed : g_measured) {
        if (speed.faster_up_to == 0 || !SameNeuralDeviceTarget(speed.target, target)) continue;
        limit.work = Rounded(static_cast<double>(speed.faster_up_to) * Factor(consumer));
        limit.measured = true;
        limit.measured_work = speed.faster_up_to;
        limit.device_name = speed.device_name;
        limit.measured_on = speed.measured_on;
        return limit;
    }
    limit.work = ReferenceWork(consumer);
    return limit;
}

void SetFusedWorkLimitForTesting(FusedWorkConsumer consumer, std::uint64_t work) {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_test_set[Index(consumer)] = true;
    g_test_work[Index(consumer)] = work;
}

void ResetFusedWorkLimitsForTesting() {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_test_set[0] = g_test_set[1] = false;
    g_test_work[0] = g_test_work[1] = 0;
}

}  // namespace cyxwiz
