// SPDX-License-Identifier: Apache-2.0
// Part of the CyxWiz plugin SDK (see cmake/sdk/NOTICE).
#pragma once

// How a layer reaches a native neural provider (TOFIX232).
//  - One request builder per op family. The layer builds its run-time request
//    with it, and the Engine's placement builds the same request from the
//    compiled shapes, so the placement and the run ask the same question.
//  - One dispatch: find the provider, run it, report the outcome. A run can
//    observe every outcome (ran, declined, failed, not served) and can make a
//    provider failure stop the run instead of falling back to ArrayFire.

#include "api_export.h"
#include "gpu_execution_modes.h"
#include "neural_provider.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz {

// ---- Request builders -------------------------------------------------------

// LSTM / GRU / RNN. Weights as the layer keeps them; batch-first input
// [batch, seq, input]. A backward op is a training request.
struct RecurrentProviderShape {
    size_t batch = 0;
    size_t seq = 0;
    size_t input = 0;
    size_t hidden = 0;
    size_t layers = 1;
    NeuralActivation activation = NeuralActivation::None;  // RNN: Tanh or Relu
};
CYXWIZ_API NeuralOpRequest RecurrentProviderRequest(NeuralOp op, const NeuralDeviceTarget& target,
                                                    const RecurrentProviderShape& shape);
// Whether a recurrent layer asks a provider at all: batch-first, one
// direction per call (a bidirectional layer asks for each direction's
// single-layer child), and no dropout between stacked layers while training.
// The layer also asks only when it starts from a zero state.
CYXWIZ_API bool RecurrentLayerAsksProvider(bool batch_first, bool training, float dropout,
                                           size_t layers);
// Whether a provider serves the backward of this recurrent forward request on
// its device. A training layer runs its forward on a provider only then: a
// provider forward whose backward is declined would recompute the batch on
// ArrayFire, a route the placement (which asks for both) did not declare.
CYXWIZ_API bool RecurrentProviderServesBackward(const NeuralOpRequest& forward);

// Conv2D on [H, W, Cin, N] (NeuralOpRequest's conv contract).
struct Conv2dProviderShape {
    size_t batch = 0;
    size_t height = 0;
    size_t width = 0;
    size_t in_channels = 0;
    size_t out_channels = 0;
    size_t kernel = 0;
    size_t stride = 1;
    size_t padding = 0;
    bool bias = false;
};
CYXWIZ_API NeuralOpRequest Conv2dProviderRequest(NeuralOp op, const NeuralDeviceTarget& target,
                                                 const Conv2dProviderShape& shape);

// Fused attention (NeuralOpRequest's attention contract). Only a layer whose
// mask is declared (causal, sliding window or none) asks.
struct AttentionProviderShape {
    size_t batch = 0;
    size_t seq = 0;
    size_t kv_seq = 0;
    size_t heads = 0;
    size_t kv_heads = 0;
    size_t head_dim = 0;
    size_t query_offset = 0;
    bool causal = false;
    size_t sliding_window = 0;
    float logit_softcap = 0.0f;
    float softmax_scale = 0.0f;
    bool alibi = false;
    bool training = false;
    float attention_dropout = 0.0f;  // applied only when training
    uint64_t dropout_seed = 0;
    bool key_lengths = false;  // the inputs end with the keys' lengths (NeuralOpRequest::key_lengths)
};
CYXWIZ_API NeuralOpRequest AttentionProviderRequest(NeuralOp op, const NeuralDeviceTarget& target,
                                                    const AttentionProviderShape& shape);

// ---- The registry of record and the provider ops -----------------------------
// The expected compute path of each operation family on each device family is
// declared in gpu_execution_modes.h (kDeclaredComputePaths). These tie that
// table to the provider interface.

// The operation family a provider op belongs to: every NeuralOp below
// kNeuralOpCount has one, and the family has an entry for every device
// family. No value for anything else (an op appended without a family): it is
// never classed as another family's.
CYXWIZ_API std::optional<GpuOperationFamily> NeuralOpFamily(NeuralOp op);
// The provider ops of a family, forward before backward; empty for a family
// no provider op of its own exists for (the losses, ...). A model's Dense
// layers (DenseMatmul) have none of their own: where a provider runs a chain
// of them, it runs the fused MLP's ops (NeuralOpFamily: FusedMlp).
CYXWIZ_API std::vector<NeuralOp> NeuralOpsOfFamily(GpuOperationFamily family);
// The provider requests of an entry's reference request on `target`, one per
// op of its family, built as the layers and the learners build theirs:
// device-resident Float32 for attention, Conv2D, the fused MLP (two hidden
// tanh layers and a plain output layer), a model's Dense chain (ReLU, the
// forward kept and the backward with both gradients), the joint Adam step and
// PPO's ops (a continuous policy); host-staged for the recurrent ops (RNN
// with tanh).
// Empty when the entry has no reference request or its family no provider op.
CYXWIZ_API std::vector<NeuralOpRequest> ReferenceProviderRequests(const DeclaredComputePath& entry,
                                                                  const NeuralDeviceTarget& target);
// The device a provider computes on for a run on `target`, as that provider's
// own runtime numbers it. ArrayFire's backend and device ("cuda:0") for a
// provider that works in ArrayFire's context; for the OpenCL provider's
// recurrent ops, which run on the provider's own list of OpenCL GPUs, also
// that list's index ("opencl:1, provider GPU 0"), or why it has none. With no
// provider: ArrayFire's backend and device.
CYXWIZ_API std::string NeuralProviderRuntimeDevice(const INeuralNetworkProvider* provider,
                                                   const NeuralDeviceTarget& target);

// ---- Dispatch, its observer and its failure policy --------------------------

enum class NeuralDispatchOutcome {
    Ran,       // the provider ran the op
    Declined,  // a provider serves the device but not this request: ArrayFire runs it on the same device
    Failed,    // the provider was chosen and failed
    // No provider serves the request's device family, or the request or the
    // thread is off the run's bound device (target_mismatch): ArrayFire runs
    // the op. Reported once per (layer, op, device family, cause) in an
    // observer's scope, not per call, so a target mismatch is reported even
    // after the op was reported not served. The reason (provider_not_built,
    // provider_not_installed, provider_abi_mismatch, provider_disabled,
    // provider_not_offered, the family's *_provider_unavailable, or
    // target_mismatch) and its words are in `detail`.
    NotServed,
};
CYXWIZ_API const char* NeuralDispatchOutcomeName(NeuralDispatchOutcome outcome);

struct NeuralDispatchEvent {
    std::string provider_id;       // empty for NotServed: there is no provider
    std::string provider_version;
    std::string op;      // NeuralOpName
    std::string layer;   // the layer family asking ("LSTM", "Conv2D", ...)
    std::string device;  // NeuralDevicePlatformName of the request's target
    NeuralDispatchOutcome outcome = NeuralDispatchOutcome::Ran;
    std::string reason;  // BackendFallbackReasonName, for every outcome but Ran
    std::string detail;
    // The same op and device family as values, for an observer that counts
    // per call without comparing the strings above (NeuralDispatchTally).
    NeuralOp op_code = NeuralOp::DeviceProbe;
    DeviceType platform = DeviceType::CPU;
};

// Called on the thread that dispatches (as the host-sync observer is).
using NeuralDispatchObserver = void (*)(const NeuralDispatchEvent& event);

// ---- Qualification: is a declared provider path met on this device? ---------

enum class ComputePathCheckResult {
    // The provider took every reference request of the entry, ran a sample
    // through the run's own entry point on the device, and its result matched
    // the same code on ArrayFire's CPU backend
    Verified,
    // The provider serves the device and did not: it declined a reference
    // request, another path ran, it failed, or its result differed
    Failed,
    // No provider serves the device for the family: `reason` says why (not
    // installed, did not load, another ABI, ...)
    Absent,
    // The check could not be made: the entry names no provider that exists
    // today, the thread is on another device, or ArrayFire's CPU backend
    // could not be used for the reference
    NotChecked,
};
CYXWIZ_API const char* ComputePathCheckResultName(ComputePathCheckResult result);

// One size of Verify's speed measure of the fused small-network kernels
// beside ArrayFire (ComputePathCheck::fused_speed)
struct FusedSpeedPoint {
    uint64_t work = 0;          // rows x weights of the network in one call
    double fused_ms = 0.0;      // a training step's calls on the provider; 0: it did not take this size
    double arrayfire_ms = 0.0;  // the same calls as the layers on ArrayFire; 0: not timed
};

// Where the fused small-network kernels stop being faster than ArrayFire on
// the checked device: measured after the fused MLP check passed, in the same
// process. A training step's calls (the forward kept, then the backward with
// the parameters' gradients, synchronised once as a step is) of one network
// (64 inputs, two hidden layers with ReLU, 16 outputs, 256 rows) whose hidden
// width puts it near 2, 8, 16 and 32 million rows x weights, on the provider
// and as the layers on ArrayFire. Timing only: it never changes the check's
// result.
struct FusedSpeedMeasure {
    // How faster_up_to was found
    enum class Bound {
        None,                // not measured (`note` says why)
        Crossed,             // between two sizes, interpolated
        FasterAtEverySize,   // faster at every size timed: the largest (a lower bound)
        SlowerAtEverySize,   // slower already at the smallest: the smallest (an upper bound)
    };
    Bound bound = Bound::None;
    // Rows x weights where the fused kernels stop being faster; 0 when None
    uint64_t faster_up_to = 0;
    std::vector<FusedSpeedPoint> points;
    double milliseconds = 0.0;  // the whole measure
    std::string note;           // why not measured, or what limited it (a size the provider declined)
};
// "crossed", "faster_at_every_size", "slower_at_every_size", "none"
CYXWIZ_API const char* FusedSpeedBoundName(FusedSpeedMeasure::Bound bound);
// Sets `measure`'s bound and faster_up_to from its points (in rising work;
// a point with either time 0 is skipped): the first size where the fused
// time is not under ArrayFire's, interpolated linearly in work from the size
// before it (the fused kernels' time grows about linearly with the work,
// ArrayFire's stays nearly flat). None when no point has both times.
CYXWIZ_API void DecideFusedSpeed(FusedSpeedMeasure& measure);

struct ComputePathCheck {
    GpuOperationFamily family = GpuOperationFamily::DeviceProbe;
    DeviceType device = DeviceType::CPU;
    std::string provider_id;  // the entry's
    ComputePathStatus status = ComputePathStatus::Shipped;
    ComputePathCheckResult result = ComputePathCheckResult::NotChecked;
    // BackendFallbackReasonName: provider_failed_verification when Failed,
    // the absence's reason when Absent; empty otherwise
    std::string reason;
    // The step that decided, when not Verified: "contract" (a reference
    // request), "sample" (the run's entry point), "path" (what ran),
    // "parity" (the result against the reference), "reference" (the CPU
    // reference could not be made), "device" (the thread's device)
    std::string stage;
    std::string detail;  // what was found, in words
    // The largest difference from the reference, relative to the
    // reference's largest magnitude (0 for the exact device probe)
    double largest_difference = 0.0;
    double milliseconds = 0.0;  // the whole check, reference included
    // The provider module the check ran against; empty where the device
    // family has none. Evidence is applied only to the same module.
    std::string module_file;
    std::string module_version;
    int module_abi = 0;
    std::string module_sha256;
    // The fused MLP entry, Verified: where its kernels stop being faster than
    // ArrayFire on this device (not counted in `milliseconds`). Bound::None
    // for every other family and result.
    FusedSpeedMeasure fused_speed;
};

// Checks a Shipped or Experimental provider entry on `target`, which must be
// the thread's ArrayFire device (the caller activates it). In order:
//  - a provider serves the device (else Absent, with
//    WhyNoNeuralProviderServes' reason);
//  - the entry's provider takes each reference request
//    (ReferenceProviderRequests) and is the one the registry finds;
//  - a small forward sample of the family through the run's own entry point
//    (the recurrent, attention and Conv2D layers, FusedMlp, the joint Adam
//    step, PPO's sampling, loss and GAE; the device probe, y = 2x, must be
//    exact), under the Fail provider policy, with a dispatch tally that must
//    show the entry's provider ran every op of the sample;
//  - the same code with the same inputs and parameters on ArrayFire's CPU
//    backend, where no provider runs, as the reference.
// A Verified fused MLP entry then has its speed measured beside ArrayFire on
// the device (fused_speed, about half a second to a second).
// Never throws; the thread is back on `target` when it returns. Changes no
// registry state: applying a failure is the caller's (Verify's evidence).
CYXWIZ_API ComputePathCheck QualifyDeclaredComputePath(const DeclaredComputePath& entry,
                                                       const NeuralDeviceTarget& target);

// An observer's scope on this thread: a run, or a test. It is also the scope
// of "once" for NotServed: each scope hears of an unserved (layer, op, device
// family) one time per cause (no provider, target mismatch), however often
// the op is asked for. A thread with no observer scope logs a target
// mismatch once per (op, cause) for the process.
class CYXWIZ_API ScopedNeuralDispatchObserver {
public:
    explicit ScopedNeuralDispatchObserver(NeuralDispatchObserver observer);
    ~ScopedNeuralDispatchObserver();
    ScopedNeuralDispatchObserver(const ScopedNeuralDispatchObserver&) = delete;
    ScopedNeuralDispatchObserver& operator=(const ScopedNeuralDispatchObserver&) = delete;

private:
    NeuralDispatchObserver previous_;
};

// What a provider failure does on this thread. FallBack (the default): the
// layer runs its ArrayFire path. Fail (a Strict run): the dispatch throws
// NeuralProviderRouteError, so the run stops naming the provider and the op.
enum class NeuralProviderFailurePolicy {
    FallBack,
    Fail,
};

class CYXWIZ_API ScopedNeuralProviderFailurePolicy {
public:
    explicit ScopedNeuralProviderFailurePolicy(NeuralProviderFailurePolicy policy);
    ~ScopedNeuralProviderFailurePolicy();
    ScopedNeuralProviderFailurePolicy(const ScopedNeuralProviderFailurePolicy&) = delete;
    ScopedNeuralProviderFailurePolicy& operator=(const ScopedNeuralProviderFailurePolicy&) = delete;

private:
    NeuralProviderFailurePolicy previous_;
};

CYXWIZ_API NeuralProviderFailurePolicy CurrentNeuralProviderFailurePolicy();

// What ran where, counted: every dispatch outcome on this thread while the
// tally lives, per (layer, op, device family). It is an observer scope of its
// own and passes each event on to the observer that was set before it, so a
// run's trace still sees everything. A trainer uses it to say how its ops
// computed; a test uses it to require a path (CYXWIZ_EXPECT_PATH).
//
// Why it is kept beside the Engine's trace collector, which counts the same
// events (training_trace_collector's provider groups): both are fed by the
// one event stream of DispatchNeuralProviderOp, so they cannot disagree on
// what ran; they are two views of it for two readers.
//
// Its cost per dispatch is small and allocates nothing for an op it has seen:
// entries are keyed by (op, device family, layer name), the entry of the last
// call is tried first, and a known entry's strings are written only when they
// change (a call that ran writes none). The tally is the
// backend's: synchronous, of one thread and one scope, readable while the
// run goes (a trainer's compute path each report) and present where there is
// no trace at all (backend and plugin code, tests, a run whose trace is not
// recording). The trace collector is the Engine's: process-wide, across the
// run's threads, persisted with the run for the Studio Debugger. Building the
// trace's counts from tallies would need a tally on every thread of every
// run kind and a hand-over at its end, and would lose the live counts.
class CYXWIZ_API NeuralDispatchTally {
public:
    struct Entry {
        std::string layer;        // "PPO", "Adam", "fused MLP", "LSTM", ...
        std::string op;           // NeuralOpName
        std::string device;       // NeuralDevicePlatformName
        std::string provider_id;  // the provider that ran or answered last; empty when none serves the device
        uint64_t ran = 0;
        uint64_t declined = 0;
        uint64_t failed = 0;
        uint64_t not_served = 0;  // reports, not calls: NotServed is reported once per scope
        std::string reason;       // of the last outcome that was not Ran
        std::string detail;
        // `op` and `device` as values: what the tally keys its entries by
        NeuralOp op_code = NeuralOp::DeviceProbe;
        DeviceType platform = DeviceType::CPU;
    };

    NeuralDispatchTally();
    ~NeuralDispatchTally();
    NeuralDispatchTally(const NeuralDispatchTally&) = delete;
    NeuralDispatchTally& operator=(const NeuralDispatchTally&) = delete;

    const std::vector<Entry>& Entries() const;
    // The entry of (layer, op) on `device`, or null when it was never
    // dispatched there. The same op of a layer on two devices is two entries.
    const Entry* Find(const char* layer, NeuralOp op, DeviceType device) const;

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

// Thrown by DispatchNeuralProviderOp under NeuralProviderFailurePolicy::Fail.
class NeuralProviderRouteError : public std::runtime_error {
public:
    explicit NeuralProviderRouteError(NeuralDispatchEvent event)
        : std::runtime_error("provider_route_changed: " + event.provider_id + " " + event.op +
                             " failed in " + event.layer + " (" + event.reason + "): " + event.detail),
          event_(std::move(event)) {}
    const NeuralDispatchEvent& Event() const { return event_; }

private:
    NeuralDispatchEvent event_;
};

// Whether `e` is a NeuralProviderRouteError. Decided inside the backend, so
// code in another module (a trainer's fallback handler) gets the right answer
// where type identity does not cross a shared-library boundary.
CYXWIZ_API bool IsNeuralProviderRouteError(const std::exception& e);

// Inside a run (ScopedNeuralRunTarget): whether the request's device and the
// thread's ArrayFire device are both the device the run bound. When not, no
// provider may be asked (it would read tensors that are not where it runs):
// false, logged as a warning and reported to the observer as NotServed with
// reason target_mismatch, once per (layer, op, device family) and scope (with
// no observer scope, once per op for the process). Outside a run: true.
// Cost: outside a run, one thread-local read. Inside a run, every call also
// reads the thread's ArrayFire backend and device (af::getActiveBackend and
// af::getDevice, two thread-local queries), so code that moves the thread's
// device in the middle of a run (a plugin environment's Step calling
// af::setDevice) is caught as a target mismatch at the next call.
CYXWIZ_API bool CheckNeuralRunTarget(const NeuralOpRequest& request, const char* layer);

// Runs `execute` on the first provider that serves request.target and
// supports the request. Returns true when it ran.
//  - Inside a run, the request or the thread is not on the run's bound
//    device: false; NotServed (target_mismatch) is reported once, as
//    CheckNeuralRunTarget says.
//  - No provider serves the device: false; NotServed is reported, once per
//    (layer, op, device family) in the observer's scope, with the reason
//    WhyNoNeuralProviderServes gives. Without an observer nothing is built.
//  - Every serving provider declines: false; Declined is reported.
//  - execute returns !ok: Failed is reported and logged; under the Fail
//    policy NeuralProviderRouteError is thrown, otherwise false.
// The caller runs its ArrayFire path whenever this returns false.
using NeuralProviderExecute = std::function<NeuralOpStatus(INeuralNetworkProvider& provider)>;
CYXWIZ_API bool DispatchNeuralProviderOp(const NeuralOpRequest& request, const char* layer,
                                         const NeuralProviderExecute& execute);

// For a caller that asks the registry once and then never dispatches when no
// provider takes the request (FusedMlp::For): reports to the thread's
// observer why not, as the dispatch would (NotServed once per scope, or
// Declined with the serving provider's reason). Nothing when a provider
// supports the request, and nothing without an observer.
CYXWIZ_API void ReportNeuralProviderProbe(const NeuralOpRequest& request, const char* layer);

} // namespace cyxwiz
