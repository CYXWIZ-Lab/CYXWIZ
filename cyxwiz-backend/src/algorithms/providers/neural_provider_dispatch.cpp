#include "cyxwiz/neural_provider_dispatch.h"
#include "neural_provider_modules.h"


#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace cyxwiz {

namespace {

thread_local NeuralDispatchObserver g_dispatch_observer = nullptr;
thread_local NeuralProviderFailurePolicy g_failure_policy = NeuralProviderFailurePolicy::FallBack;

// Why an op was not served, as part of the "once" key, so one cause never
// hides another: no provider serves the device (its reason, from
// WhyNoNeuralProviderServes, is a fact of the process or of the device's last
// check, and is reported once per run), or the request or the thread is off
// the run's bound device (target_mismatch).
enum class NotServedCause { NoProvider, TargetMismatch };

// What each observer scope on this thread has already heard is not served:
// one list per ScopedNeuralDispatchObserver, innermost last. A scope is a run
// (or a tally inside it), so "once per (layer, op, device family, cause) and
// run". A list holds a handful of entries: a run asks for a few ops.
struct NotServedKey {
    NeuralOp op;
    DeviceType platform;
    std::string layer;
    NotServedCause cause;
};
thread_local std::vector<std::vector<NotServedKey>> g_not_served_reported;

// Outside every observer scope (a thread no run observes, which can still
// hold a run target) there is no scope to remember in: a cause is logged once
// per (op, cause) for the process.
std::mutex g_unscoped_mutex;
std::vector<std::pair<NeuralOp, NotServedCause>> g_unscoped_reported;

bool IsBackwardRecurrentOp(NeuralOp op) {
    return op == NeuralOp::LstmBackward || op == NeuralOp::GruBackward || op == NeuralOp::RnnBackward;
}

void Notify(const NeuralDispatchEvent& event) {
    if (g_dispatch_observer) g_dispatch_observer(event);
}

// A provider's Version(), built once per provider object on this thread: an
// observed run builds an event for every call (an RL run makes thousands a
// second), and a Version() may format (the NVIDIA provider's uses a stream).
// Keyed by ownership, so a provider registered later at the same address is
// never given another's version.
const std::string& ProviderVersion(const std::shared_ptr<INeuralNetworkProvider>& provider) {
    thread_local std::vector<std::pair<std::weak_ptr<INeuralNetworkProvider>, std::string>> versions;
    for (const auto& [known, version] : versions)
        if (!known.owner_before(provider) && !provider.owner_before(known)) return version;
    versions.erase(std::remove_if(versions.begin(), versions.end(),
                                  [](const auto& entry) { return entry.first.expired(); }),
                   versions.end());
    versions.emplace_back(provider, provider->Version());
    return versions.back().second;
}

NeuralDispatchEvent MakeEvent(const NeuralOpRequest& request, const char* layer,
                              const std::shared_ptr<INeuralNetworkProvider>& provider, NeuralDispatchOutcome outcome) {
    NeuralDispatchEvent event;
    if (provider) {
        event.provider_id = provider->ProviderId();
        event.provider_version = ProviderVersion(provider);
    }
    event.op = NeuralOpName(request.op);
    event.layer = layer ? layer : "";
    event.device = NeuralDevicePlatformName(request.target.platform);
    event.outcome = outcome;
    event.op_code = request.op;
    event.platform = request.target.platform;
    return event;
}

// Whether this scope hears of (layer, op, device family) not being served
// for `cause` for the first time; it is remembered from then on. Outside
// every scope: whether the process hears of (op, cause) for the first time.
bool FirstInScope(const NeuralOpRequest& request, const char* layer, NotServedCause cause) {
    if (g_not_served_reported.empty()) {
        std::lock_guard<std::mutex> lock(g_unscoped_mutex);
        for (const auto& [op, known] : g_unscoped_reported)
            if (op == request.op && known == cause) return false;
        g_unscoped_reported.emplace_back(request.op, cause);
        return true;
    }
    auto& reported = g_not_served_reported.back();
    const char* name = layer ? layer : "";
    for (const auto& key : reported)
        if (key.op == request.op && key.platform == request.target.platform && key.layer == name &&
            key.cause == cause)
            return false;
    reported.push_back({request.op, request.target.platform, name, cause});
    return true;
}

// No provider serves the request's device family: tells the observer why,
// the first time its scope asks for this (layer, op, device family). Called
// only with an observer set, so an unobserved call builds nothing.
void ReportNotServedOnce(const NeuralOpRequest& request, const char* layer) {
    if (!FirstInScope(request, layer, NotServedCause::NoProvider)) return;
    const NeuralProviderAbsence absence = WhyNoNeuralProviderServes(request.target, request.op);
    NeuralDispatchEvent event = MakeEvent(request, layer, nullptr, NeuralDispatchOutcome::NotServed);
    event.reason = BackendFallbackReasonName(absence.reason);
    event.detail = absence.Sentence();
    // The path taken, once per op and run: Info when a provider is missing
    // and can be supplied; Debug for the designed ArrayFire path (the CPU)
    if (absence.fixable)
        spdlog::info("{} {} runs on ArrayFire on {}: {} ({})", event.layer, event.op, event.device, event.detail,
                     event.reason);
    else
        spdlog::debug("{} {} runs on ArrayFire on {}: {} ({})", event.layer, event.op, event.device, event.detail,
                      event.reason);
    Notify(event);
}

std::string TargetWords(const NeuralDeviceTarget& target) {
    return std::string(NeuralDevicePlatformName(target.platform)) + " device " + std::to_string(target.device_id);
}

void ReportDeclined(const NeuralOpRequest& request, const char* layer,
                    const std::shared_ptr<INeuralNetworkProvider>& serving) {
    const NeuralCapability capability = serving->QueryCapability(request);
    NeuralDispatchEvent event = MakeEvent(request, layer, serving, NeuralDispatchOutcome::Declined);
    event.reason = BackendFallbackReasonName(capability.reason);
    event.detail = capability.detail;
    Notify(event);
}

// The innermost tally of this thread, and the function it observes with
thread_local NeuralDispatchTally::Impl* g_tally = nullptr;
void TallyObserver(const NeuralDispatchEvent& event);

}  // namespace

NeuralOpRequest RecurrentProviderRequest(NeuralOp op, const NeuralDeviceTarget& target,
                                         const RecurrentProviderShape& shape) {
    NeuralOpRequest request;
    request.op = op;
    request.target = target;
    // The forward math is the same in training; the backward is the training op.
    request.training = IsBackwardRecurrentOp(op);
    request.dtype = DataType::Float32;
    request.batch = shape.batch;
    request.seq = shape.seq;
    request.input = shape.input;
    request.hidden = shape.hidden;
    request.layers = shape.layers;
    request.directions = 1;
    request.activation = shape.activation;
    return request;
}

bool RecurrentLayerAsksProvider(bool batch_first, bool training, float dropout, size_t layers) {
    return batch_first && !(training && dropout > 0.0f && layers > 1);
}

bool RecurrentProviderServesBackward(const NeuralOpRequest& forward) {
    NeuralOp backward;
    switch (forward.op) {
        case NeuralOp::LstmForward: backward = NeuralOp::LstmBackward; break;
        case NeuralOp::GruForward: backward = NeuralOp::GruBackward; break;
        case NeuralOp::RnnForward: backward = NeuralOp::RnnBackward; break;
        default: return false;
    }
    const RecurrentProviderShape shape{forward.batch, forward.seq,    forward.input,
                                       forward.hidden, forward.layers, forward.activation};
    return NeuralProviderRegistry::Instance().FindSupporting(RecurrentProviderRequest(backward, forward.target, shape)) !=
           nullptr;
}

NeuralOpRequest Conv2dProviderRequest(NeuralOp op, const NeuralDeviceTarget& target,
                                      const Conv2dProviderShape& shape) {
    NeuralOpRequest request;
    request.op = op;
    request.target = target;
    request.device_resident = true;
    request.dtype = DataType::Float32;
    request.batch = shape.batch;
    request.input = shape.in_channels;
    request.hidden = shape.out_channels;
    request.conv_height = shape.height;
    request.conv_width = shape.width;
    request.conv_kernel = shape.kernel;
    request.conv_stride = shape.stride;
    request.conv_padding = shape.padding;
    request.conv_bias = shape.bias;
    return request;
}

NeuralOpRequest AttentionProviderRequest(NeuralOp op, const NeuralDeviceTarget& target,
                                         const AttentionProviderShape& shape) {
    NeuralOpRequest request;
    request.op = op;
    request.target = target;
    request.device_resident = true;
    request.dtype = DataType::Float32;
    request.training = op == NeuralOp::AttentionBackward || shape.training;
    request.batch = shape.batch;
    request.heads = shape.heads;
    request.kv_heads = shape.kv_heads;
    request.seq = shape.seq;
    request.kv_seq = shape.kv_seq;
    request.head_dim = shape.head_dim;
    request.query_offset = shape.query_offset;
    request.causal = shape.causal;
    request.sliding_window = shape.sliding_window;
    request.logit_softcap = shape.logit_softcap;
    request.softmax_scale = shape.softmax_scale;
    request.position_strategy = shape.alibi ? NeuralPositionStrategy::Alibi : NeuralPositionStrategy::None;
    request.key_lengths = shape.key_lengths;
    if (request.training && shape.attention_dropout > 0.0f) {
        request.attention_dropout = shape.attention_dropout;
        request.dropout_seed = shape.dropout_seed;
    }
    return request;
}

// A new NeuralOp raises kNeuralOpCount (neural_provider.h): this then stops
// the build until the op has a case below and an entry in the registry of
// record (gpu_execution_modes.h).
static_assert(kNeuralOpCount == 17, "a NeuralOp was added: give it a family in NeuralOpFamily and its entries");

std::optional<GpuOperationFamily> NeuralOpFamily(NeuralOp op) {
    switch (op) {
        case NeuralOp::RnnForward:
        case NeuralOp::RnnBackward:
        case NeuralOp::LstmForward:
        case NeuralOp::LstmBackward:
        case NeuralOp::GruForward:
        case NeuralOp::GruBackward:
            return GpuOperationFamily::Recurrent;
        case NeuralOp::AttentionForward:
        case NeuralOp::AttentionBackward:
            return GpuOperationFamily::FusedAttention;
        case NeuralOp::DeviceProbe:
            return GpuOperationFamily::DeviceProbe;
        case NeuralOp::Conv2dForward:
        case NeuralOp::Conv2dBackward:
            return GpuOperationFamily::Convolution2d;
        case NeuralOp::MlpForward:
        case NeuralOp::MlpBackward:
            return GpuOperationFamily::FusedMlp;
        case NeuralOp::AdamStep:
            return GpuOperationFamily::JointAdam;
        case NeuralOp::PpoSample:
            return GpuOperationFamily::PpoSample;
        case NeuralOp::PpoLoss:
            return GpuOperationFamily::PpoLoss;
        case NeuralOp::PpoGae:
            return GpuOperationFamily::PpoGae;
    }
    return std::nullopt;  // not an op this build knows: never another family's
}

std::vector<NeuralOp> NeuralOpsOfFamily(GpuOperationFamily family) {
    switch (family) {
        case GpuOperationFamily::Recurrent:
            return {NeuralOp::RnnForward,  NeuralOp::RnnBackward, NeuralOp::LstmForward,
                    NeuralOp::LstmBackward, NeuralOp::GruForward,  NeuralOp::GruBackward};
        case GpuOperationFamily::FusedAttention:
            return {NeuralOp::AttentionForward, NeuralOp::AttentionBackward};
        case GpuOperationFamily::Convolution2d:
            return {NeuralOp::Conv2dForward, NeuralOp::Conv2dBackward};
        case GpuOperationFamily::FusedMlp:
            return {NeuralOp::MlpForward, NeuralOp::MlpBackward};
        case GpuOperationFamily::JointAdam:
            return {NeuralOp::AdamStep};
        case GpuOperationFamily::PpoSample:
            return {NeuralOp::PpoSample};
        case GpuOperationFamily::PpoLoss:
            return {NeuralOp::PpoLoss};
        case GpuOperationFamily::PpoGae:
            return {NeuralOp::PpoGae};
        case GpuOperationFamily::DeviceProbe:
            return {NeuralOp::DeviceProbe};
        default:
            return {};
    }
}

std::vector<NeuralOpRequest> ReferenceProviderRequests(const DeclaredComputePath& entry,
                                                       const NeuralDeviceTarget& target) {
    const GpuReferenceRequest& ref = entry.reference;
    std::vector<NeuralOpRequest> requests;
    // A device-resident Float32 request of `op`, as the device-resident callers start theirs
    const auto resident = [&target](NeuralOp op) {
        NeuralOpRequest r;
        r.op = op;
        r.target = target;
        r.device_resident = true;
        r.dtype = DataType::Float32;
        return r;
    };
    switch (entry.family) {
        case GpuOperationFamily::Recurrent: {
            if (ref.hidden == 0) break;
            RecurrentProviderShape shape;
            shape.batch = ref.batch;
            shape.seq = ref.seq;
            shape.input = ref.input;
            shape.hidden = ref.hidden;
            shape.layers = std::max(1u, ref.layers);
            for (const NeuralOp op : NeuralOpsOfFamily(entry.family)) {
                const bool rnn = op == NeuralOp::RnnForward || op == NeuralOp::RnnBackward;
                shape.activation = rnn ? NeuralActivation::Tanh : NeuralActivation::None;
                requests.push_back(RecurrentProviderRequest(op, target, shape));
            }
            break;
        }
        case GpuOperationFamily::FusedAttention: {
            if (ref.heads == 0 || ref.head_dim == 0) break;
            AttentionProviderShape shape;
            shape.batch = ref.batch;
            shape.seq = ref.seq;
            shape.kv_seq = ref.seq;
            shape.heads = ref.heads;
            shape.kv_heads = ref.heads;
            shape.head_dim = ref.head_dim;
            shape.softmax_scale = 1.0f / std::sqrt(static_cast<float>(ref.head_dim));
            shape.training = true;
            requests.push_back(AttentionProviderRequest(NeuralOp::AttentionForward, target, shape));
            requests.push_back(AttentionProviderRequest(NeuralOp::AttentionBackward, target, shape));
            break;
        }
        case GpuOperationFamily::Convolution2d: {
            if (ref.kernel == 0) break;
            Conv2dProviderShape shape;
            shape.batch = ref.batch;
            shape.height = ref.height;
            shape.width = ref.width;
            shape.in_channels = ref.input;
            shape.out_channels = ref.hidden;
            shape.kernel = ref.kernel;
            shape.stride = 1;
            shape.padding = ref.kernel / 2;
            shape.bias = true;
            requests.push_back(Conv2dProviderRequest(NeuralOp::Conv2dForward, target, shape));
            requests.push_back(Conv2dProviderRequest(NeuralOp::Conv2dBackward, target, shape));
            break;
        }
        case GpuOperationFamily::FusedMlp: {
            if (ref.layers == 0 || ref.layers + 1 > NeuralOpRequest::kMaxMlpLayers) break;
            NeuralOpRequest forward = resident(NeuralOp::MlpForward);
            forward.batch = 1;  // one row, as a rollout step asks; the backward takes the minibatch
            forward.mlp_layers = ref.layers + 1;
            forward.mlp_widths[0] = ref.input;
            for (unsigned l = 0; l < ref.layers; ++l) {
                forward.mlp_widths[l + 1] = ref.hidden;
                forward.mlp_activations[l] = NeuralActivation::Tanh;
            }
            forward.mlp_widths[ref.layers + 1] = ref.output;
            forward.mlp_activations[ref.layers] = NeuralActivation::None;
            NeuralOpRequest backward = forward;
            backward.op = NeuralOp::MlpBackward;
            backward.batch = ref.batch;
            backward.training = true;
            requests.push_back(forward);
            requests.push_back(backward);
            break;
        }
        case GpuOperationFamily::DenseMatmul: {
            // A supervised model's chain inside the model, in training: the
            // forward kept at the batch's rows and the backward with both
            // gradients (the input's goes on to the layers before the chain)
            if (ref.layers == 0 || ref.layers + 1 > NeuralOpRequest::kMaxMlpLayers) break;
            NeuralOpRequest forward = resident(NeuralOp::MlpForward);
            forward.batch = ref.batch;
            forward.training = true;
            forward.mlp_layers = ref.layers + 1;
            forward.mlp_widths[0] = ref.input;
            for (unsigned l = 0; l < ref.layers; ++l) {
                forward.mlp_widths[l + 1] = ref.hidden;
                forward.mlp_activations[l] = NeuralActivation::Relu;
            }
            forward.mlp_widths[ref.layers + 1] = ref.output;
            forward.mlp_activations[ref.layers] = NeuralActivation::None;
            NeuralOpRequest backward = forward;
            backward.op = NeuralOp::MlpBackward;
            backward.mlp_parameter_gradients = true;
            backward.mlp_input_gradient = true;
            requests.push_back(forward);
            requests.push_back(backward);
            break;
        }
        case GpuOperationFamily::JointAdam: {
            if (ref.tensors == 0) break;
            NeuralOpRequest r = resident(NeuralOp::AdamStep);
            r.adam_tensors = ref.tensors;
            r.adam_learning_rate = 3e-4f;
            // The bias corrections of the first step, as StepTogether computes them
            r.adam_bias_correction1 = 1.0f - r.adam_beta1;
            r.adam_bias_correction2 = 1.0f - r.adam_beta2;
            requests.push_back(r);
            break;
        }
        case GpuOperationFamily::PpoSample:
        case GpuOperationFamily::PpoLoss: {
            if (ref.output == 0) break;
            NeuralOpRequest r =
                resident(entry.family == GpuOperationFamily::PpoSample ? NeuralOp::PpoSample : NeuralOp::PpoLoss);
            r.batch = ref.batch;
            r.ppo_discrete = false;
            r.ppo_width = ref.output;
            requests.push_back(r);
            break;
        }
        case GpuOperationFamily::PpoGae: {
            if (ref.steps == 0) break;
            NeuralOpRequest r = resident(NeuralOp::PpoGae);
            r.batch = ref.batch;
            r.ppo_steps = ref.steps;
            requests.push_back(r);
            break;
        }
        case GpuOperationFamily::DeviceProbe: {
            if (ref.elements == 0) break;
            NeuralOpRequest r = resident(NeuralOp::DeviceProbe);
            r.elements = ref.elements;
            requests.push_back(r);
            break;
        }
        default:
            break;
    }
    return requests;
}

std::string NeuralProviderRuntimeDevice(const INeuralNetworkProvider* provider, const NeuralDeviceTarget& target) {
    std::string device =
        std::string(NeuralDevicePlatformName(target.platform)) + ":" + std::to_string(target.device_id);
    // The OpenCL provider keeps its own list of GPUs: its index for
    // ArrayFire's device, from the OpenCL module (cyxwiz-opencl-provider)
    if (provider && provider->Platform() == DeviceType::OPENCL && target.platform == DeviceType::OPENCL) {
        const auto gpu_index = reinterpret_cast<provider_modules::OpenclGpuIndexFn>(
            provider_modules::Symbol(provider_modules::Module::Opencl, provider_modules::kOpenclGpuIndex));
        int index = -1;
        char why[512] = {};
        if (gpu_index && gpu_index(provider, &target, &index, why, sizeof(why)))
            device += ", provider GPU " + std::to_string(index);
        else if (gpu_index && why[0] != '\0')
            device += ", no provider GPU (" + std::string(why) + ")";
    }
    return device;
}

const char* NeuralDispatchOutcomeName(NeuralDispatchOutcome outcome) {
    switch (outcome) {
        case NeuralDispatchOutcome::Ran: return "ran";
        case NeuralDispatchOutcome::Declined: return "declined";
        case NeuralDispatchOutcome::Failed: return "failed";
        case NeuralDispatchOutcome::NotServed: return "not_served";
    }
    return "unknown";
}

ScopedNeuralDispatchObserver::ScopedNeuralDispatchObserver(NeuralDispatchObserver observer)
    : previous_(g_dispatch_observer) {
    g_dispatch_observer = observer;
    g_not_served_reported.emplace_back();  // this scope has heard nothing yet
}

ScopedNeuralDispatchObserver::~ScopedNeuralDispatchObserver() {
    g_dispatch_observer = previous_;
    if (!g_not_served_reported.empty()) g_not_served_reported.pop_back();
}

struct NeuralDispatchTally::Impl {
    std::vector<Entry> entries;
    Impl* outer = nullptr;  // the tally this one is nested in
    NeuralDispatchObserver previous = nullptr;

    size_t last = 0;  // the entry of the last call: a run repeats a few ops

    static bool Is(const Entry& entry, const NeuralDispatchEvent& event) {
        return entry.op_code == event.op_code && entry.platform == event.platform && entry.layer == event.layer;
    }

    // Per dispatch, so kept small: two value compares and one short string
    // compare for the entry of the last call (else a scan of a handful of
    // entries), and no allocation for a known entry whose strings are the same.
    void Record(const NeuralDispatchEvent& event) {
        Entry* entry = nullptr;
        if (last < entries.size() && Is(entries[last], event)) {
            entry = &entries[last];
        } else {
            for (size_t i = 0; i < entries.size(); ++i) {
                if (Is(entries[i], event)) {
                    entry = &entries[i];
                    last = i;
                    break;
                }
            }
        }
        if (!entry) {
            entries.emplace_back();
            last = entries.size() - 1;
            entry = &entries.back();
            entry->layer = event.layer;
            entry->op = event.op;
            entry->device = event.device;
            entry->op_code = event.op_code;
            entry->platform = event.platform;
        }
        if ((!event.provider_id.empty() || event.outcome == NeuralDispatchOutcome::NotServed) &&
            entry->provider_id != event.provider_id)
            entry->provider_id = event.provider_id;
        switch (event.outcome) {
            case NeuralDispatchOutcome::Ran: ++entry->ran; return;
            case NeuralDispatchOutcome::Declined: ++entry->declined; break;
            case NeuralDispatchOutcome::Failed: ++entry->failed; break;
            case NeuralDispatchOutcome::NotServed: ++entry->not_served; break;
        }
        if (entry->reason != event.reason) entry->reason = event.reason;
        if (entry->detail != event.detail) entry->detail = event.detail;
    }
};

namespace {

void TallyObserver(const NeuralDispatchEvent& event) {
    NeuralDispatchTally::Impl* tally = g_tally;
    if (!tally) return;
    tally->Record(event);
    if (tally->previous == &TallyObserver) {
        // The tally around this one: it records, then passes on in its turn
        g_tally = tally->outer;
        TallyObserver(event);
        g_tally = tally;
    } else if (tally->previous) {
        tally->previous(event);
    }
}

}  // namespace

NeuralDispatchTally::NeuralDispatchTally() : impl_(std::make_unique<Impl>()) {
    impl_->outer = g_tally;
    impl_->previous = g_dispatch_observer;
    g_tally = impl_.get();
    g_dispatch_observer = &TallyObserver;
    g_not_served_reported.emplace_back();
}

NeuralDispatchTally::~NeuralDispatchTally() {
    g_dispatch_observer = impl_->previous;
    g_tally = impl_->outer;
    if (!g_not_served_reported.empty()) g_not_served_reported.pop_back();
}

const std::vector<NeuralDispatchTally::Entry>& NeuralDispatchTally::Entries() const {
    return impl_->entries;
}

const NeuralDispatchTally::Entry* NeuralDispatchTally::Find(const char* layer, NeuralOp op, DeviceType device) const {
    const char* name = NeuralOpName(op);
    const char* family = NeuralDevicePlatformName(device);
    for (const auto& entry : impl_->entries)
        if (entry.op == name && entry.layer == (layer ? layer : "") && entry.device == family) return &entry;
    return nullptr;
}

ScopedNeuralProviderFailurePolicy::ScopedNeuralProviderFailurePolicy(NeuralProviderFailurePolicy policy)
    : previous_(g_failure_policy) {
    g_failure_policy = policy;
}

ScopedNeuralProviderFailurePolicy::~ScopedNeuralProviderFailurePolicy() {
    g_failure_policy = previous_;
}

NeuralProviderFailurePolicy CurrentNeuralProviderFailurePolicy() {
    return g_failure_policy;
}

bool IsNeuralProviderRouteError(const std::exception& e) {
    return dynamic_cast<const NeuralProviderRouteError*>(&e) != nullptr;
}

bool CheckNeuralRunTarget(const NeuralOpRequest& request, const char* layer) {
    NeuralDeviceTarget bound;
    if (!BoundNeuralRunTarget(bound)) return true;  // outside a run: the request's own target
    const bool request_on_it = SameNeuralDeviceTarget(request.target, bound);
    // The thread's ArrayFire device is read on every check: code running on
    // the run's thread (a plugin environment's Step) may move it with
    // af::setDevice or af::setBackend at any time
    NeuralDeviceTarget thread;
    std::string error;
    const bool known = QueryArrayFireNeuralTarget(thread, error);
    const bool thread_on_it = known && SameNeuralDeviceTarget(thread, bound);
    if (thread_on_it && request_on_it) return true;
    if (!FirstInScope(request, layer, NotServedCause::TargetMismatch)) return false;
    // A provider would read tensors that are not where it runs: none is
    // asked, ArrayFire runs the op where its data is
    std::string detail = "the run is bound to " + TargetWords(bound);
    if (!known) detail += ", and ArrayFire's active device could not be read (" + error + ")";
    else if (!thread_on_it) detail += ", the thread's ArrayFire device is " + TargetWords(thread);
    if (!request_on_it) detail += ", the request names " + TargetWords(request.target);
    const NeuralProviderAbsence absence =
        DescribeNeuralProviderAbsence(BackendFallbackReason::TargetMismatch, request.target.platform);
    NeuralDispatchEvent event = MakeEvent(request, layer, nullptr, NeuralDispatchOutcome::NotServed);
    event.reason = BackendFallbackReasonName(BackendFallbackReason::TargetMismatch);
    event.detail = absence.name + ": " + detail + ". " + absence.fix;
    spdlog::warn("{} {}: no neural provider is asked ({}): {}", event.layer, event.op, event.reason, event.detail);
    Notify(event);
    return false;
}

bool DispatchNeuralProviderOp(const NeuralOpRequest& request, const char* layer,
                              const NeuralProviderExecute& execute) {
    if (!CheckNeuralRunTarget(request, layer)) return false;
    auto& registry = NeuralProviderRegistry::Instance();
    const auto provider = registry.FindSupporting(request);
    if (!provider) {
        const auto serving = registry.ListServing(request.target, request.op);
        if (!serving.empty()) {
            ReportDeclined(request, layer, serving.front());
        } else if (g_dispatch_observer) {
            // Unobserved, this costs what it did before: nothing is built
            ReportNotServedOnce(request, layer);
        }
        return false;
    }
    const NeuralOpStatus status = execute(*provider);
    if (status.ok) {
        // The common case, every batch: no event built unless someone observes.
        if (g_dispatch_observer) Notify(MakeEvent(request, layer, provider, NeuralDispatchOutcome::Ran));
        return true;
    }
    NeuralDispatchEvent event = MakeEvent(request, layer, provider, NeuralDispatchOutcome::Failed);
    event.reason = BackendFallbackReasonName(status.reason);
    event.detail = status.detail;
    Notify(event);
    if (g_failure_policy == NeuralProviderFailurePolicy::Fail) {
        throw NeuralProviderRouteError(std::move(event));
    }
    spdlog::warn("{}: provider {} {} failed ({}): {}; running the ArrayFire path", event.layer,
                 event.provider_id, event.op, event.reason, event.detail);
    return false;
}

void ReportNeuralProviderProbe(const NeuralOpRequest& request, const char* layer) {
    if (!CheckNeuralRunTarget(request, layer)) return;  // reported as target_mismatch
    if (!g_dispatch_observer) return;
    auto& registry = NeuralProviderRegistry::Instance();
    if (registry.FindSupporting(request)) return;
    const auto serving = registry.ListServing(request.target, request.op);
    if (serving.empty()) ReportNotServedOnce(request, layer);
    else ReportDeclined(request, layer, serving.front());
}

} // namespace cyxwiz
