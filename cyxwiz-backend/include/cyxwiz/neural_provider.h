// SPDX-License-Identifier: Apache-2.0
// Part of the CyxWiz plugin SDK (see cmake/sdk/NOTICE).
#pragma once

#include "api_export.h"
#include "backend_fallback_reason.h"
#include "device_type.h"
#include "tensor.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

// Native neural-network provider contract, implementing
// the boundary in backend_provider_boundary_design.md:
//  - operation-level boundary; CyxWiz Tensors are the interchange type,
//    explicit host copies in v1;
//  - per-run, per-family, compile-time binding — providers never make
//    placement policy, they answer capability queries;
//  - CyxWiz keeps autograd, optimizers, and checkpoints;
//  - one registry, one taxonomy (backend_fallback_reason.h), evidence via
//    the existing placement-observation spine.
// Variant enums (activation, gated FFN, position strategy) mirror the
// tofix112 property authority; extend them there first.

namespace cyxwiz {

enum class NeuralOp {
    RnnForward,
    RnnBackward,
    LstmForward,
    LstmBackward,
    GruForward,
    GruBackward,
    AttentionForward,
    AttentionBackward,
    // Device-resident interface check: outputs[0] =
    // 2 * inputs[0], elementwise. Exercises caller-owned device memory on the
    // caller's queue without any attention math.
    DeviceProbe,
    // Device-resident 2D convolution (TOFIX140 A1b); contract with the
    // NeuralOpRequest conv fields.
    Conv2dForward,
    Conv2dBackward,
    // A whole small multilayer perceptron (Dense + activation chain) in one
    // launch forward and two backward (TOFIX206 3.2); contract with the
    // NeuralOpRequest mlp fields.
    MlpForward,
    MlpBackward,
    // One Adam step over many tensors, after an optional global-norm clip
    // across all of their gradients (TOFIX206 3.2 C); contract with the
    // NeuralOpRequest adam fields.
    AdamStep,
    // PPO's per-step sampling, its minibatch loss and GAE, one launch each
    // (TOFIX206 3.2 B); contract with the NeuralOpRequest ppo fields.
    PpoSample,
    PpoLoss,
    PpoGae,
};

// How many provider ops there are: one past the last value of NeuralOp. A
// constant beside the enum, not a sentinel value in it, so plugins that
// switch over NeuralOp see no new case. When an op is appended, raise this
// with it: NeuralOpFamily (neural_provider_dispatch.h) must then give the op
// a family and gpu_execution_modes.h an entry, or the [gpu_execution] tests
// fail (an op past the count with a name, or an op in the count without a
// family).
inline constexpr int kNeuralOpCount = static_cast<int>(NeuralOp::PpoGae) + 1;

CYXWIZ_API const char* NeuralOpName(NeuralOp op);

enum class NeuralActivation {
    None,
    Relu,
    Gelu,
    Swish,
    Elu,
    Selu,
    SquaredRelu,
    Tanh,
    Sigmoid,
    LeakyRelu,  // negative slope in NeuralOpRequest::mlp_negative_slope
};

enum class NeuralFfnType {
    DenseMlp,
    GatedMlp,
};

enum class NeuralGateActivation {
    None,
    Glu,
    ReGlu,
    GeGlu,
    SwiGlu,
    LiGlu,
};

enum class NeuralPositionStrategy {
    None,
    ExternalAdditive,
    LearnedAbsolute,
    SinusoidalAbsolute,
    Rope,
    PartialRope,
    RelativeBias,
    Alibi,
};

// Device family a provider serves and a request targets (device-keyed
// dispatch rule, tofix68 2026-09-23). Dispatch keys on the run's SELECTED
// device, never on hardware presence: a CUDA provider is never chosen for
// a run the user pointed at OpenCL, oneAPI, or CPU, even when a CUDA
// device is installed. The default (CPU) target selects no provider —
// callers fill it from the run, and an unfilled request fails closed.
struct NeuralDeviceTarget {
    DeviceType platform = DeviceType::CPU;
    int device_id = 0;
};

inline bool SameNeuralDeviceTarget(const NeuralDeviceTarget& a, const NeuralDeviceTarget& b) {
    return a.platform == b.platform && a.device_id == b.device_id;
}

// The device the calling thread's run bound, as a provider target. A run's
// target is the device the run selected and bound (its
// ExecutionDeviceContext), never a thread's incidental ArrayFire state. The
// Engine opens this scope wherever it binds a run's device: training, Run
// Test, RL training, policy playback and the stress test. Nested scopes
// restore the outer target.
class CYXWIZ_API ScopedNeuralRunTarget {
public:
    explicit ScopedNeuralRunTarget(NeuralDeviceTarget target);
    ~ScopedNeuralRunTarget();
    ScopedNeuralRunTarget(const ScopedNeuralRunTarget&) = delete;
    ScopedNeuralRunTarget& operator=(const ScopedNeuralRunTarget&) = delete;

private:
    bool had_previous_ = false;
    NeuralDeviceTarget previous_;
};
// The target this thread's run bound; false outside a run.
CYXWIZ_API bool BoundNeuralRunTarget(NeuralDeviceTarget& target);
// The calling thread's active ArrayFire backend and device; false, with
// why, when the query fails.
CYXWIZ_API bool QueryArrayFireNeuralTarget(NeuralDeviceTarget& target, std::string& error);

// The target of a request made now: the run's bound device inside a run
// (ScopedNeuralRunTarget), else the thread's active ArrayFire backend and
// device. A failed query outside a run is logged as a warning (once per
// process, reason target_mismatch) and gives the CPU target, which no
// provider serves; inside a run the dispatch reports a thread whose
// ArrayFire state differs from the bound device as target_mismatch.
CYXWIZ_API NeuralDeviceTarget CaptureCurrentNeuralDeviceTarget();
// Stable lowercase names ("cpu", "cuda", "opencl", "oneapi", ...) matching
// CurrentArrayFireBackendName's vocabulary.
CYXWIZ_API const char* NeuralDevicePlatformName(DeviceType platform);

// Compact typed descriptor. Never carries ArrayFire expression trees, raw
// user-controlled device pointers, or Python objects. Capability answers
// are per FULL tuple — a provider that supports LstmForward with Relu but
// not Selu says so here, and the compiler routes truthfully.
struct NeuralOpRequest {
    NeuralOp op = NeuralOp::LstmForward;
    // The run's selected device; the registry consults only providers
    // whose Platform() serves it (see NeuralDeviceTarget).
    NeuralDeviceTarget target;
    bool training = false;
    DataType dtype = DataType::Float32;
    size_t batch = 0;
    size_t seq = 0;
    size_t input = 0;
    size_t hidden = 0;
    size_t layers = 1;
    size_t directions = 1;
    size_t heads = 0;  // attention ops only
    NeuralActivation activation = NeuralActivation::None;
    NeuralFfnType ffn_type = NeuralFfnType::DenseMlp;
    NeuralGateActivation gate_activation = NeuralGateActivation::None;
    NeuralPositionStrategy position_strategy = NeuralPositionStrategy::None;
    bool deterministic = false;
    // Incremented by CyxWiz on any weight mutation; providers may cache
    // device-resident parameter mirrors keyed by this token.
    uint64_t parameter_version = 0;
    // v2 device-resident execution: buffers are the caller's device memory
    // (ArrayFire arrays) and work runs on the caller's queue. Providers
    // answer capability for this mode separately from host (v1) execution.
    bool device_resident = false;
    size_t elements = 0;  // DeviceProbe only
    // Attention (device-resident) contract:
    //   inputs  Q [head_dim, seq, batch, heads]            (head_dim fastest)
    //           K, V [head_dim, kv_seq, batch, kv_heads]
    //           slopes [heads] when position_strategy == Alibi
    //   outputs O [head_dim, seq, batch, heads], LSE [seq, batch, heads]
    //           (natural-log sum of exp of the final scores per query row)
    // Scores: s = scale * q.k; soft-capped (cap * tanh(s / cap)) when
    // logit_softcap > 0; + slope * (key_pos - query_pos) for ALiBi; keys past
    // the query (causal) or `sliding_window`+ positions back are excluded.
    // Query i sits at position query_offset + i (KV-cached decoding).
    // AttentionBackward: inputs Q, K, V, O, dO, LSE[, slopes]; outputs dQ
    // [head_dim, seq, batch, heads], dK and dV [head_dim, kv_seq, batch,
    // kv_heads] (summed over the query heads sharing a kv head), and a
    // workspace delta [seq, batch, heads] = rowsum(dO * O).
    size_t kv_heads = 0;
    size_t head_dim = 0;
    size_t kv_seq = 0;
    size_t query_offset = 0;
    bool causal = false;
    size_t sliding_window = 0;
    float logit_softcap = 0.0f;
    float softmax_scale = 0.0f;
    // Attention dropout (applied when training): probabilities are kept with
    // 1 - p and scaled by 1/(1-p); keep/drop is a hash of (dropout_seed,
    // ((b * heads + h) * seq + i) * kv_seq + j), so forward and backward with
    // the same seed use the same mask. Softmax statistics (LSE) are pre-dropout.
    float attention_dropout = 0.0f;
    uint64_t dropout_seed = 0;
    // Padded keys (PyTorch's key_padding_mask, TOFIX242 2.5h): the inputs end
    // with the keys' lengths, Float32 [batch] holding whole numbers in
    // 1..kv_seq (after the slopes, forward and backward); batch row b sees
    // only its keys before min(kv_seq, length[b]), so a padded key gets no
    // attention and no dK / dV. Padded queries are computed as usual. A
    // provider that does not take the lengths declines the request.
    bool key_lengths = false;
    // 2D convolution (device-resident), TOFIX140 A1b. batch = N, input = Cin,
    // hidden = Cout; square kernel, symmetric padding (PyTorch Conv2d).
    // Layouts are the semantic arrays (first dimension fastest):
    //   Conv2dForward   inputs  X [H, W, Cin, N], Wt [k, k, Cin, Cout][, B [Cout]]
    //                   outputs Y [OH, OW, Cout, N]
    //   Conv2dBackward  inputs  X, Wt, dY [OH, OW, Cout, N]
    //                   outputs dX [H, W, Cin, N], dWt [k, k, Cin, Cout][, dB [Cout]]
    // OH = (H + 2*padding - k) / stride + 1 (likewise OW).
    size_t conv_height = 0;
    size_t conv_width = 0;
    size_t conv_kernel = 0;
    size_t conv_stride = 1;
    size_t conv_padding = 0;
    bool conv_bias = false;
    // Small multilayer perceptron (device-resident), TOFIX206 3.2. batch =
    // rows; layer l (0-based) maps mlp_widths[l] -> mlp_widths[l + 1], adds
    // its bias, then applies mlp_activations[l] (None for a plain Dense).
    // Weights as the Linear layer keeps them, [out, in]; every array is the
    // semantic array (first dimension fastest).
    //   MlpForward   inputs  X [rows, w0], W_1 [w1, w0], b_1 [w1], ... W_L, b_L
    //                outputs Y [rows, wL]; when `training`, also Z [rows,
    //                w1 + ... + wL]: every layer's pre-activation, in order
    //   MlpBackward  inputs  X, W_1 ... W_L, Z, dY [rows, wL]
    //                outputs dW_1, db_1, ... dW_L, db_L, each summed over the
    //                rows (as the Linear layer's gradients); with
    //                mlp_input_gradient, then dX [rows, w0] (SAC's actor
    //                loss reaches the action through the critics' input).
    //                Without mlp_parameter_gradients only dX (both off is
    //                refused).
    static constexpr size_t kMaxMlpLayers = 8;
    size_t mlp_layers = 0;
    size_t mlp_widths[kMaxMlpLayers + 1] = {};
    NeuralActivation mlp_activations[kMaxMlpLayers] = {};
    float mlp_negative_slope = 0.01f;  // LeakyRelu
    float mlp_elu_alpha = 1.0f;        // Elu
    // Two networks over the same X per launch (mlp_networks = 2; PPO's policy
    // and value networks): the second network's chain in mlp2_*, its input
    // width mlp2_widths[0] = mlp_widths[0]. Buffers, the first network's
    // before the second's:
    //   MlpForward   inputs  X, W_1, b_1 ... of the first, W_1, b_1 ... of the second
    //                outputs Y_1, Y_2; when `training`, also Z_1, Z_2
    //   MlpBackward  inputs  X, W_1 ... Z_1, dY_1 of the first, W_1 ... Z_2, dY_2 of the second
    //                outputs dW_1, db_1 ... of the first, then of the second;
    //                with mlp_input_gradient, then dX_1, dX_2
    size_t mlp_networks = 1;
    size_t mlp2_layers = 0;
    size_t mlp2_widths[kMaxMlpLayers + 1] = {};
    NeuralActivation mlp2_activations[kMaxMlpLayers] = {};
    float mlp2_negative_slope = 0.01f;
    float mlp2_elu_alpha = 1.0f;
    bool mlp_input_gradient = false;     // MlpBackward also gives each network's dX
    bool mlp_parameter_gradients = true; // MlpBackward gives dW, db (off: dX only)
    // Adam over adam_tensors tensors (device-resident), TOFIX206 3.2 C.
    //   inputs  for each tensor t: param_t, grad_t, m_t, v_t (any shape, the
    //           four of a tensor the same size)
    //   outputs for each tensor t: param'_t, m'_t, v'_t; with adam_max_norm
    //           > 0 optionally one more, of one value: ||all gradients||_2
    //           before the clip (the norm a training run reports)
    // With adam_max_norm > 0 the gradients are first scaled by
    // min(1, max_norm / (||all gradients||_2 + 1e-6)); then m' = b1 m + (1 -
    // b1) g, v' = b2 v + (1 - b2) g^2, param' = param - lr (m' / bc1) /
    // (sqrt(v' / bc2) + eps), bc1 / bc2 the bias corrections of the step.
    static constexpr size_t kMaxAdamTensors = 32;
    size_t adam_tensors = 0;
    float adam_learning_rate = 0.0f;
    float adam_beta1 = 0.9f;
    float adam_beta2 = 0.999f;
    float adam_epsilon = 1e-8f;
    float adam_bias_correction1 = 1.0f;
    float adam_bias_correction2 = 1.0f;
    float adam_max_norm = 0.0f;  // <= 0: no clip
    // PPO (device-resident), TOFIX206 3.2 B. batch = rows; ppo_width = K
    // logits per row (categorical) or A actions per row (Gaussian). Arrays
    // are semantic (first dimension fastest); [rows] may also be [rows, 1].
    //   PpoSample  inputs  head [rows, W], value [rows][, log_std [W]]
    //              outputs one [rows * (2 + A)] array: the values, the
    //              log-probabilities, then the actions row by row (A = 1,
    //              an index, for a categorical policy). Draws come from a
    //              counter-based hash of ppo_seed and the element.
    //   PpoLoss    inputs  head [rows, W], value, actions ([rows] indices or
    //              [rows, W]), old_log_prob, advantages, returns,
    //              old_values [rows][, log_std [W]]
    //              outputs grad_head [rows, W], grad_value [rows], log_prob
    //              [rows], statistics [6] (as PpoLossResult)[, grad_log_std [W]]
    //   PpoGae     inputs  rewards, values, dones [ppo_steps, copies],
    //              last_values [copies]; batch = copies
    //              outputs advantages, returns [ppo_steps, copies]
    bool ppo_discrete = true;
    size_t ppo_width = 0;
    size_t ppo_steps = 0;
    uint64_t ppo_seed = 0;
    float ppo_clip_range = 0.2f;
    float ppo_clip_range_vf = 0.0f;
    float ppo_ent_coef = 0.0f;
    float ppo_vf_coef = 0.5f;
    bool ppo_normalize_advantage = true;
    float ppo_gamma = 0.99f;
    float ppo_gae_lambda = 0.95f;
};

// Host-side CyxWiz-owned buffers, explicit copies at the boundary (v1).
// Per-op slot meaning is documented with each op's execution contract.
struct NeuralOpBuffers {
    std::vector<const Tensor*> inputs;
    std::vector<const Tensor*> weights;
    std::vector<Tensor*> outputs;
    std::vector<Tensor*> gradients;
};

// v2 device-resident execution. The caller's device
// queue: ArrayFire's own CUDA stream, or its OpenCL context/queue/device, so
// provider kernels are ordered with ArrayFire work without host syncs.
struct NeuralDeviceQueue {
    DeviceType platform = DeviceType::CPU;
    int native_device = -1;        // CUDA ordinal (OpenCL: unused)
    void* cuda_stream = nullptr;   // cudaStream_t
    void* cl_context = nullptr;    // cl_context (not retained)
    void* cl_queue = nullptr;      // cl_command_queue (not retained)
    void* cl_device = nullptr;     // cl_device_id
    // oneAPI: ArrayFire exposes no SYCL queue, so the provider opens its own
    // queue on the device ArrayFire reports (name + platform from its device
    // listing) and runs on host-staged data.
    std::string oneapi_device_name;
    std::string oneapi_platform_name;
};

// One caller-owned device buffer, locked for the duration of the call.
// CUDA: a float* device pointer; OpenCL: a cl_mem; oneAPI: a host float*
// (the oneAPI tenant is host-staged, see neural_device_interop.cpp). Layout
// per op contract.
struct NeuralDeviceBuffer {
    void* handle = nullptr;
    size_t elements = 0;
};

struct NeuralDeviceOpBuffers {
    NeuralDeviceQueue queue;
    std::vector<NeuralDeviceBuffer> inputs;
    std::vector<NeuralDeviceBuffer> outputs;
};

struct NeuralCapability {
    bool supported = false;
    BackendFallbackReason reason =
        BackendFallbackReason::NvidiaProviderUnsupportedContract;
    std::string detail;
};

struct NeuralResourceEstimate {
    size_t workspace_bytes = 0;
    size_t reserve_bytes = 0;
};

struct NeuralOpStatus {
    bool ok = false;
    BackendFallbackReason reason =
        BackendFallbackReason::NvidiaProviderExecutionFailed;
    std::string detail;
};

class CYXWIZ_API INeuralNetworkProvider {
public:
    virtual ~INeuralNetworkProvider() = default;

    virtual const char* ProviderId() const = 0;
    // Device family this provider serves. The registry filters on it
    // BEFORE asking capability; a provider is never consulted for a
    // request targeting another family.
    virtual DeviceType Platform() const = 0;
    // Provider semver plus toolkit identity, e.g.
    // "cyxwiz.nvidia-cublas-cell 0.1.0 / CUDA 12.6 / cuBLAS 12".
    virtual std::string Version() const = 0;
    virtual NeuralCapability QueryCapability(
        const NeuralOpRequest& request) const = 0;
    virtual NeuralResourceEstimate EstimateResources(
        const NeuralOpRequest& request) const = 0;
    virtual NeuralOpStatus Execute(const NeuralOpRequest& request,
                                   NeuralOpBuffers& buffers) = 0;
    // v2: execute on caller-owned device buffers on buffers.queue. Enqueue
    // only - no host synchronization; the caller's queue orders later work.
    // Providers that do not implement it answer unsupported for requests
    // with device_resident=true and keep this default.
    virtual NeuralOpStatus ExecuteDevice(const NeuralOpRequest& request,
                                         NeuralDeviceOpBuffers& buffers) {
        (void)request;
        (void)buffers;
        NeuralOpStatus status;
        status.reason = BackendFallbackReason::NvidiaProviderUnsupportedContract;
        status.detail = "device-resident execution is not implemented by this provider";
        return status;
    }
};

// Runs a device-resident op on CyxWiz Tensors that live in ArrayFire memory:
// locks each tensor's device buffer, captures ArrayFire's native queue for
// the active backend, calls provider.ExecuteDevice, then unlocks. Output
// tensors are allocated here with the given shapes (Float32) and returned
// through `outputs`. No host copies or synchronization.
CYXWIZ_API NeuralOpStatus ExecuteNeuralOpOnDevice(
    INeuralNetworkProvider& provider, const NeuralOpRequest& request,
    const std::vector<const Tensor*>& inputs,
    const std::vector<std::vector<size_t>>& output_shapes,
    std::vector<Tensor>& outputs);

// Test-only: makes the registry answer as if no providers were registered
// (List() empty, FindSupporting() null), so AF-vs-native oracle tests and
// legacy placement-policy tests keep measuring what they measure; a call
// through a provider found before (ExecuteNeuralOpOnDevice) fails, as a
// provider failing mid-run does. Never set in production code.
CYXWIZ_API void SetNeuralProvidersDisabledForTesting(bool disabled);
CYXWIZ_API bool NeuralProvidersDisabledForTesting();

// The run-time interface of a provider module (cyxwiz-nvidia-provider,
// cyxwiz-opencl-provider): it exports cyxwiz_<name>_abi() returning this
// number and cyxwiz_<name>_register(NeuralProviderRegistry*). A module with
// another number is not loaded. Raise it when the provider interface changes.
// 2: the small-MLP, Adam and PPO ops (MlpForward/Backward, AdamStep,
// PpoSample/Loss/Gae), their request fields and NeuralActivation::LeakyRelu
// (TOFIX206 3.2).
// 3: one or two networks per MLP launch (mlp_networks, mlp2_*: the request's
// later fields moved).
// 4: MlpBackward's input gradient, with or without the parameters'
// (mlp_input_gradient, mlp_parameter_gradients: the request's later fields
// moved).
// 5: AdamStep's optional last output, the gradients' norm before the clip.
#define CYXWIZ_NEURAL_PROVIDER_MODULE_ABI 5

#ifdef CYXWIZ_HAS_NVIDIA_DNN_PROVIDER
// Test-only: synchronizes the device and reports free/total device memory
// (through the NVIDIA provider module when it is loaded) so repeated-run
// leak checks (tofix68 validation gate) can run from a test binary that
// does not link the CUDA runtime. Never used by placement or execution logic.
CYXWIZ_API bool NvidiaProviderDeviceMemoryForTesting(size_t& free_bytes,
                                                     size_t& total_bytes);
#endif

#ifdef CYXWIZ_HAS_OPENCL_DNN_PROVIDER
// OpenCL tenant retention floor (owner ruling 2026-09-23): requests whose
// hidden size is below this value are declined with
// OpenclProviderBelowRetentionFloor so they stay on the portable path. The
// tenant measured 0.82x of native CPU at hidden=8 and 2.4x at hidden=16;
// the CUDA tenant has no floor because it is never slower (GRU ruling).
// The value is the OpenCL provider module's; 16 while the module is not
// loaded.
CYXWIZ_API size_t OpenclProviderRetentionFloorHidden();
// Test-only: override the floor (0 disables it) so small-tuple parity tests
// keep exercising the provider math; no effect while the module is not
// loaded. Never set in production code.
CYXWIZ_API void SetOpenclProviderRetentionFloorForTesting(size_t hidden_floor);
// OpenCL provider small-network ceiling: an MlpForward or MlpBackward call
// whose work (rows times the sum over its networks and layers of inputs times
// units) is above this is declined with OpenclProviderAboveRetentionCeiling
// and the networks stay on ArrayFire, where the provider measured slower
// (0.3x to 0.9x of ArrayFire on an Intel Iris Xe above it). The value is the
// OpenCL provider module's; 5,000,000 while the module is not loaded.
CYXWIZ_API size_t OpenclProviderMlpCeilingWork();
// Test-only: override the ceiling (0 disables it) so parity tests and
// benchmarks can run larger networks on the provider; no effect while the
// module is not loaded. Never set in production code.
CYXWIZ_API void SetOpenclProviderMlpCeilingForTesting(size_t ceiling_work);
#endif

#ifdef CYXWIZ_HAS_ONEAPI_DNN_PROVIDER
// oneAPI provider attention floor: attention whose score matrix (seq x
// kv_seq) holds fewer entries than this is declined with
// OneapiProviderBelowRetentionFloor and stays on ArrayFire. The host-staged
// provider measured 0.45x of ArrayFire at 256 tokens, 0.57x at 512, 1.3x at
// 1,024 and 3.1x at 2,048 on an integrated GPU; 1,048,576 (1,024 x 1,024)
// unless a test set another value.
CYXWIZ_API size_t OneapiProviderAttentionFloorScores();
// Test-only: override the floor (0 disables it) so small-shape parity tests
// keep exercising the provider's kernels. Never set in production code.
CYXWIZ_API void SetOneapiProviderAttentionFloorForTesting(size_t floor_scores);
#endif

// Why no provider serves a device family, with the words shown wherever the
// reason is shown: a display name ("NVIDIA provider not installed") and one
// sentence saying what to do ("Install the CUDA GPU pack."). `fixable` is
// false when there is nothing to do: no provider is offered for the operation
// on that family, and ArrayFire is the designed path.
struct NeuralProviderAbsence {
    BackendFallbackReason reason = BackendFallbackReason::ProviderNotOffered;
    bool fixable = false;
    std::string name;
    std::string fix;
    // "<name>. <fix>"
    std::string Sentence() const { return fix.empty() ? name : name + ". " + fix; }
};

// Whether any provider implements `op` for a device family, in any build:
// every op on CUDA, recurrent layers and attention on OpenCL, attention on
// oneAPI, nothing on the CPU. It says what exists, not what is installed.
// Read from the registry of record (gpu_execution_modes.h): the op's family
// has a shipped or experimental provider entry on that device family.
CYXWIZ_API bool NeuralProviderOfferedFor(DeviceType platform, NeuralOp op);

// Why no registered provider serves `target` (a device of a family) for `op`
// in this process, decided in this order:
//  - no provider is offered for the op on that family: provider_not_offered;
//  - providers are turned off for the process: provider_disabled;
//  - a registered provider of the family failed its check on this device
//    (NeuralProviderRegistry::MarkFailedVerification):
//    provider_failed_verification;
//  - NVIDIA (CUDA): the module file is there and the system could not load it
//    (a library it needs is missing): provider_load_failed, its words naming
//    the file and the system's error; it was found with another ABI or
//    without its entry points: provider_abi_mismatch; it loaded and found no
//    CUDA device: nvidia_provider_unavailable; it was not found:
//    provider_not_installed when this build made the module
//    (CYXWIZ_HAS_NVIDIA_DNN_PROVIDER), else provider_not_built. A module that
//    is found is used whatever the build flag says, so "built" is judged by
//    the define only when none is found;
//  - OpenCL: the same as NVIDIA, for its module (cyxwiz-opencl-provider,
//    CYXWIZ_HAS_OPENCL_DNN_PROVIDER), with opencl_provider_unavailable when it
//    loaded and found no OpenCL GPU;
//  - oneAPI: compiled out: provider_not_built; the kernel library is absent:
//    provider_not_installed; it has another ABI: provider_abi_mismatch.
// Meant for the case where ListServing(target) is empty; when a provider
// does serve the device, ask its QueryCapability instead.
CYXWIZ_API NeuralProviderAbsence WhyNoNeuralProviderServes(const NeuralDeviceTarget& target, NeuralOp op);
// The words of `reason` on a device family, for any of the reasons above.
// For provider_load_failed these are the general words; the file and the
// system's error are in WhyNoNeuralProviderServes' answer.
CYXWIZ_API NeuralProviderAbsence DescribeNeuralProviderAbsence(BackendFallbackReason reason, DeviceType platform);

// The single provider registry (no parallel provider lists anywhere else).
// Built-in providers self-register on first access when their build flag
// is enabled AND their runtime probe succeeds; an empty registry is the
// normal state of a portable build.
class CYXWIZ_API NeuralProviderRegistry {
public:
    static NeuralProviderRegistry& Instance();

    void Register(std::shared_ptr<INeuralNetworkProvider> provider);
    // Test-only: removes the providers registered under `provider_id`, so a
    // test's stub does not outlive the test (the registry is process-wide and
    // tests run in random order). Never called in production code.
    void UnregisterForTesting(const std::string& provider_id);
    std::vector<std::shared_ptr<INeuralNetworkProvider>> List() const;
    // Registered providers whose Platform() serves the target's device
    // family (device-keyed dispatch: stage 1 of lookup), less those that
    // failed their check on the target's device (MarkFailedVerification).
    std::vector<std::shared_ptr<INeuralNetworkProvider>> ListServing(
        const NeuralDeviceTarget& target) const;
    // First provider SERVING request.target that reports Supported for the
    // exact tuple (stage 2), or nullptr — the caller (compiler placement,
    // layer dispatch) owns the fallback decision. Providers on other
    // device families, and a provider that failed its check on the target's
    // device, are never consulted.
    std::shared_ptr<INeuralNetworkProvider> FindSupporting(
        const NeuralOpRequest& request) const;

    // A provider that failed its check (Verify) on one device: from then on
    // ListServing and FindSupporting leave it out for that device only (the
    // platform and the device id), so placement, Strict + path, the dispatch
    // and the run record follow, and WhyNoNeuralProviderServes answers
    // provider_failed_verification there. Another device of the same family
    // keeps it. `detail` is what the check found. Marking again replaces the
    // detail; the mark lasts until cleared or the process ends.
    // `families` (GpuOperationFamilyName) narrows the mark to the ops of those
    // families: a check that only found wrong numbers in one family (fused
    // MLP) keeps the provider for the families that passed (attention).
    // Empty: every op on the device. An op of no known family is left out
    // whenever the provider has any mark on the device.
    void MarkFailedVerification(const std::string& provider_id, const NeuralDeviceTarget& target,
                                const std::string& detail, std::vector<std::string> families = {});
    // Takes the mark off (a later check passed); nothing when there is none.
    void ClearFailedVerification(const std::string& provider_id, const NeuralDeviceTarget& target);
    // Whether `provider_id` failed its check on `target`; `detail`, when
    // given, gets what the check found.
    bool FailedVerification(const std::string& provider_id, const NeuralDeviceTarget& target,
                            std::string* detail = nullptr) const;
    // Whether that mark leaves `provider_id` out for `op` on `target`.
    bool FailedVerificationFor(const std::string& provider_id, const NeuralDeviceTarget& target, NeuralOp op) const;
    // ListServing for one op: a provider marked only for other families stays.
    std::vector<std::shared_ptr<INeuralNetworkProvider>> ListServing(const NeuralDeviceTarget& target,
                                                                     NeuralOp op) const;

    NeuralProviderRegistry(const NeuralProviderRegistry&) = delete;
    NeuralProviderRegistry& operator=(const NeuralProviderRegistry&) = delete;

private:
    NeuralProviderRegistry() = default;
    struct State;
    State& GetState() const;
};

} // namespace cyxwiz
