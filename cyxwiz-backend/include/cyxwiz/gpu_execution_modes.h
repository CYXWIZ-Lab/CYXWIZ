// SPDX-License-Identifier: Apache-2.0
// Part of the CyxWiz plugin SDK (see cmake/sdk/NOTICE).
#pragma once

#include "device_type.h"

#include <cstddef>

namespace cyxwiz {

// Operator-owned GPU execution modes (tofix67 slice 4, architecture
// decision 2). Every ArrayFire-first operation family declares how it
// executes on a GPU-selected backend; the engine's placement layer consumes
// the declaration when building placement entries. This table is the
// audited registry of record — change a family's mode only with parity and
// benchmark evidence (ticket validation rules).
enum class GpuExecutionMode {
    DirectArrayFire,
    StagedArrayFire,
    NativeProvider,
    Cpu,
    Unsupported,
};

constexpr const char* GpuExecutionModeName(GpuExecutionMode mode) {
    switch (mode) {
    case GpuExecutionMode::DirectArrayFire:
        return "direct_arrayfire";
    case GpuExecutionMode::StagedArrayFire:
        return "staged_arrayfire";
    case GpuExecutionMode::NativeProvider:
        return "native_provider";
    case GpuExecutionMode::Cpu:
        return "cpu";
    case GpuExecutionMode::Unsupported:
        return "unsupported";
    }
    return "unsupported";
}

// The ticket's initial operation families. Granularity follows the audit in
// tofix67: a family groups operations that share one execution strategy and
// one shape-signature convention.
enum class GpuOperationFamily {
    Recurrent,
    DenseMatmul,
    EmbeddingIndexing,
    AttentionNormalization,
    ConvolutionPooling,
    Activation,
    Loss,
    Optimizer,
    Reduction,
    Transform,
    Evaluation,
    GraphTensorOp,
    // The operation groups a native neural provider can run (the compute path
    // standard). Each is the provider-served part of a family above, split
    // out because its expected path differs per device family:
    //  - FusedAttention: attention with a declared mask (MultiHeadAttention
    //    with a causal or no mask, a decoder block's self-attention); every
    //    other attention form and normalisation stay AttentionNormalization.
    //  - Convolution2d: Conv2D; Conv1D, Conv3D and pooling stay
    //    ConvolutionPooling.
    //  - FusedMlp: a small Dense + activation chain run as whole-network
    //    kernels (the reinforcement learning networks). A model graph's Dense
    //    layers are DenseMatmul, also where the same kernels run a chain of
    //    them (a sequential model's training on CUDA).
    //  - JointAdam: one Adam step over all of an update's tensors: plain
    //    Adam, in a reinforcement learning learner or a model graph, up to
    //    32 tensors; every other optimizer step stays Optimizer.
    //  - PpoSample, PpoLoss, PpoGae: PPO's sampling, minibatch loss and
    //    advantages.
    //  - DeviceProbe: the provider interface's own check op, in no model.
    // Appended: the values above keep their numbers.
    FusedAttention,
    Convolution2d,
    FusedMlp,
    JointAdam,
    PpoSample,
    PpoLoss,
    PpoGae,
    DeviceProbe,
};

constexpr const char* GpuOperationFamilyName(GpuOperationFamily family) {
    switch (family) {
    case GpuOperationFamily::Recurrent:
        return "recurrent";
    case GpuOperationFamily::DenseMatmul:
        return "dense_matmul";
    case GpuOperationFamily::EmbeddingIndexing:
        return "embedding_indexing";
    case GpuOperationFamily::AttentionNormalization:
        return "attention_normalization";
    case GpuOperationFamily::ConvolutionPooling:
        return "convolution_pooling";
    case GpuOperationFamily::Activation:
        return "activation";
    case GpuOperationFamily::Loss:
        return "loss";
    case GpuOperationFamily::Optimizer:
        return "optimizer";
    case GpuOperationFamily::Reduction:
        return "reduction";
    case GpuOperationFamily::Transform:
        return "transform";
    case GpuOperationFamily::Evaluation:
        return "evaluation";
    case GpuOperationFamily::GraphTensorOp:
        return "graph_tensor_op";
    case GpuOperationFamily::FusedAttention:
        return "fused_attention";
    case GpuOperationFamily::Convolution2d:
        return "convolution_2d";
    case GpuOperationFamily::FusedMlp:
        return "fused_mlp";
    case GpuOperationFamily::JointAdam:
        return "joint_adam";
    case GpuOperationFamily::PpoSample:
        return "ppo_sample";
    case GpuOperationFamily::PpoLoss:
        return "ppo_loss";
    case GpuOperationFamily::PpoGae:
        return "ppo_gae";
    case GpuOperationFamily::DeviceProbe:
        return "device_probe";
    }
    return "unclassified";
}

// Modes reflect what the code does today (audited 2026-09-22 in tofix67; the
// TOFIX140 sweeps of 2026-10-10 / 11 made every model layer, loss, optimizer and
// the recurrent family ArrayFire-only: no native-CPU fallback, a backend failure
// is reported):
//
// - Recurrent: staged. The ArrayFire per-timestep plan (eval barriers), or the
//   native provider op where one exists.
// - DenseMatmul / EmbeddingIndexing / AttentionNormalization (attention,
//   Transformer encoder / decoder, PositionalEncoding, LayerNorm) /
//   ConvolutionPooling / Activation / Loss / Optimizer / Reduction / Transform /
//   GraphTensorOp: direct ArrayFire calls.
// - Evaluation: native CPU by design: the host-vector evaluation owner is
//   enforced ArrayFire-free by source scan.
// - The provider-served groups (FusedAttention ... DeviceProbe): what
//   ArrayFire does where no provider runs them, which is their parent
//   family's mode.
//
// This overload is the family's ArrayFire mode, the same on every device. It
// knows no provider: the path a family is expected to take on a device family
// is DeclaredGpuExecutionMode(family, device) and the table behind it, below.
constexpr GpuExecutionMode DeclaredGpuExecutionMode(
    GpuOperationFamily family) {
    switch (family) {
    case GpuOperationFamily::Recurrent:
        return GpuExecutionMode::StagedArrayFire;
    case GpuOperationFamily::DenseMatmul:
        return GpuExecutionMode::DirectArrayFire;
    case GpuOperationFamily::EmbeddingIndexing:
        return GpuExecutionMode::DirectArrayFire;
    case GpuOperationFamily::AttentionNormalization:
        return GpuExecutionMode::DirectArrayFire;
    case GpuOperationFamily::ConvolutionPooling:
        return GpuExecutionMode::DirectArrayFire;
    case GpuOperationFamily::Activation:
        return GpuExecutionMode::DirectArrayFire;
    case GpuOperationFamily::Loss:
        return GpuExecutionMode::DirectArrayFire;
    case GpuOperationFamily::Optimizer:
        return GpuExecutionMode::DirectArrayFire;
    case GpuOperationFamily::Reduction:
        return GpuExecutionMode::DirectArrayFire;
    case GpuOperationFamily::Transform:
        return GpuExecutionMode::DirectArrayFire;
    case GpuOperationFamily::Evaluation:
        return GpuExecutionMode::Cpu;
    case GpuOperationFamily::GraphTensorOp:
        return GpuExecutionMode::DirectArrayFire;
    case GpuOperationFamily::FusedAttention:
    case GpuOperationFamily::Convolution2d:
    case GpuOperationFamily::FusedMlp:
    case GpuOperationFamily::JointAdam:
    case GpuOperationFamily::PpoSample:
    case GpuOperationFamily::PpoLoss:
    case GpuOperationFamily::PpoGae:
        return GpuExecutionMode::DirectArrayFire;
    case GpuOperationFamily::DeviceProbe:
        return GpuExecutionMode::Unsupported;  // ArrayFire has no such op
    }
    return GpuExecutionMode::Unsupported;
}

// ---- The expected compute path, per operation family and device family ------
//
// The registry of record of the compute path standard: for each operation
// family on each device family, the path the Engine promises (a native
// provider, or ArrayFire as an explicit decision), the request it is promised
// for, how far the promise goes, and the evidence behind it.
//
// The entry names THE expected provider. Another provider that serves the same
// device family and takes the request (a plugin's, a test's) is not the
// expected path: the run's record shows it as a deviation and a Strict + path
// run is refused, naming the provider that was found. A provider becomes an
// expected path only by its own entry here, with its parity test and its
// benchmark.
//
// Rules (kept by the [gpu_execution] tests and by the docs check):
//  - an entry is filled from what the provider's QueryCapability answers, not
//    from intent: for every Shipped and Experimental provider entry the
//    registered provider answers `supported` to the entry's reference
//    request, and for a Planned one no provider does;
//  - every NeuralOp a provider accepts belongs to a family with an entry;
//  - no provider op without an entry, a parity test and a benchmark record;
//  - the page "What runs on my hardware" (docs/reference/compute-paths-by-device.md)
//    is generated from this table by scripts/docs/generate_compute_paths.py,
//    which reads the rows below as text. Keep each row on one line, as
//    CYXWIZ_COMPUTE_PATH(family, device, mode, provider, status, reference,
//    "parity test", "benchmark", "note"), with plain string literals for the
//    last three.

// How far an entry's promise goes.
enum class ComputePathStatus {
    // In released packages. A Strict + path run is refused before it starts
    // when the entry is not met.
    Shipped,
    // The provider runs it where it is built (a developer build); no released
    // package carries it, or its floor is not measured yet. Shown, never
    // required: ArrayFire is an accepted path.
    Experimental,
    // Decided and not built: no provider accepts the op on this device
    // family, and ArrayFire runs it today.
    Planned,
};

constexpr const char* ComputePathStatusName(ComputePathStatus status) {
    switch (status) {
    case ComputePathStatus::Shipped:
        return "shipped";
    case ComputePathStatus::Experimental:
        return "experimental";
    case ComputePathStatus::Planned:
        return "planned";
    }
    return "planned";
}

// The representative request an entry's path is promised for, and its floor:
// a provider that keeps a floor in code (the OpenCL provider declines a
// hidden size under 16, the oneAPI provider attention under 1,024 x 1,024
// tokens) is promised from this shape up, so its entry's reference is at its
// floor or above (AttentionLong for the oneAPI provider); one that keeps a
// ceiling (the OpenCL provider's small networks above 5,000,000 rows x
// weights) is promised up to it, so the reference is under it (Mlp). Zero: not used by the
// family. The backend turns it into the provider requests the layers make
// (ReferenceProviderRequests, neural_provider_dispatch.h).
//   recurrent        batch x seq x input -> hidden, `layers` stacked
//   fused attention  batch x seq tokens, heads x head_dim
//   convolution      batch x height x width x input -> hidden, kernel
//   fused MLP        batch rows, input -> `layers` hidden layers of `hidden`
//                    (tanh) -> output
//   dense chain      the same with ReLU, forward kept and backward with the
//                    parameters' and the input's gradients, at batch rows
//   joint Adam       `tensors` tensors in one step
//   PPO              batch rows (GAE: copies) x `steps`, `output` actions
//   device probe     `elements` values
struct GpuReferenceRequest {
    unsigned batch = 0;
    unsigned seq = 0;
    unsigned input = 0;
    unsigned hidden = 0;
    unsigned output = 0;
    unsigned layers = 0;
    unsigned heads = 0;
    unsigned head_dim = 0;
    unsigned height = 0;
    unsigned width = 0;
    unsigned kernel = 0;
    unsigned tensors = 0;
    unsigned steps = 0;
    unsigned elements = 0;
};

struct DeclaredComputePath {
    GpuOperationFamily family = GpuOperationFamily::GraphTensorOp;
    DeviceType device = DeviceType::CPU;
    // NativeProvider: `provider_id` runs it. Anything else: ArrayFire (or the
    // host, for Evaluation) is the path, by decision.
    GpuExecutionMode mode = GpuExecutionMode::DirectArrayFire;
    const char* provider_id = "";  // "" unless mode is NativeProvider
    ComputePathStatus status = ComputePathStatus::Shipped;
    GpuReferenceRequest reference = {};
    const char* parity_test = "";  // the test that compares the path with its reference
    const char* benchmark = "";    // the benchmark record: what was measured, or the benchmark's source
    const char* note = "";
};

// The largest relative difference a provider check's Verified sample may have
// from the reference (the parity tests hold the providers to tighter bounds).
// Here, not with the check itself, so the screens that show the limit (also
// the installer, which links no backend) read the one value.
inline constexpr double kComputePathCheckTolerance = 1e-4;

namespace compute_path_reference {
// {batch, seq, input, hidden, output, layers, heads, head_dim, height, width, kernel, tensors, steps, elements}
inline constexpr GpuReferenceRequest NoReference = {};
inline constexpr GpuReferenceRequest Recurrent = {32, 64, 64, 128, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0};
inline constexpr GpuReferenceRequest Attention = {8, 256, 0, 0, 0, 0, 8, 64, 0, 0, 0, 0, 0, 0};
// At the oneAPI provider's floor (1,024 x 1,024 scores): shorter attention stays on ArrayFire there
inline constexpr GpuReferenceRequest AttentionLong = {4, 1024, 0, 0, 0, 0, 8, 32, 0, 0, 0, 0, 0, 0};
inline constexpr GpuReferenceRequest Convolution = {32, 0, 3, 16, 0, 0, 0, 0, 32, 32, 3, 0, 0, 0};
inline constexpr GpuReferenceRequest Mlp = {64, 0, 17, 64, 6, 2, 0, 0, 0, 0, 0, 0, 0, 0};
// Under the supervised chains' ceiling (8,000,000 rows x weights): 128 x 9,472
inline constexpr GpuReferenceRequest DenseChain = {128, 0, 64, 128, 10, 1, 0, 0, 0, 0, 0, 0, 0, 0};
inline constexpr GpuReferenceRequest Adam = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 13, 0, 0};
inline constexpr GpuReferenceRequest PpoSample = {8, 0, 0, 0, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0};
inline constexpr GpuReferenceRequest PpoLoss = {64, 0, 0, 0, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0};
inline constexpr GpuReferenceRequest PpoGae = {8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 256, 0};
inline constexpr GpuReferenceRequest Probe = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1024};
}  // namespace compute_path_reference

namespace compute_path_provider {
inline constexpr const char* NoProvider = "";
inline constexpr const char* Nvidia = "cyxwiz.nvidia-cublas-cell";
inline constexpr const char* Opencl = "cyxwiz.opencl-cell";
inline constexpr const char* Oneapi = "cyxwiz.oneapi-sycl-attention";
}  // namespace compute_path_provider

#define CYXWIZ_COMPUTE_PATH(family, device, mode, provider, status, reference, parity, benchmark, note) \
    DeclaredComputePath{GpuOperationFamily::family, DeviceType::device, GpuExecutionMode::mode, \
                        compute_path_provider::provider, ComputePathStatus::status, \
                        compute_path_reference::reference, parity, benchmark, note}

// One row per operation family and device family (CPU, CUDA, OpenCL, oneAPI).
inline constexpr DeclaredComputePath kDeclaredComputePaths[] = {
    // Recurrent: RNN, LSTM, GRU
    CYXWIZ_COMPUTE_PATH(Recurrent, CPU, StagedArrayFire, NoProvider, Shipped, NoReference, "tests/unit/test_rnn_layer.cpp", "", "The ArrayFire per-timestep plan. No provider is offered."),
    CYXWIZ_COMPUTE_PATH(Recurrent, CUDA, NativeProvider, Nvidia, Shipped, Recurrent, "tests/unit/test_nvidia_provider_rnn_parity.cpp", "LSTM 3.1x to 111x and GRU 1.1x to 100x over the CPU path it replaced", "One direction per call, a zero starting state, no dropout between stacked layers."),
    CYXWIZ_COMPUTE_PATH(Recurrent, OPENCL, NativeProvider, Opencl, Experimental, Recurrent, "tests/unit/test_opencl_provider_parity.cpp", "0.82x at hidden size 8, 2.4x at 16 and up to 146x over the CPU path it replaced", "Hidden size 16 or more: smaller layers stay on ArrayFire."),
    CYXWIZ_COMPUTE_PATH(Recurrent, ONEAPI, StagedArrayFire, NoProvider, Shipped, NoReference, "tests/unit/test_rnn_layer.cpp", "", "The ArrayFire per-timestep plan. No provider is offered."),
    // FusedAttention: attention with a declared mask
    CYXWIZ_COMPUTE_PATH(FusedAttention, CPU, DirectArrayFire, NoProvider, Shipped, NoReference, "tests/unit/test_neural_device_resident.cpp", "", "No provider is offered: ArrayFire runs it by design."),
    CYXWIZ_COMPUTE_PATH(FusedAttention, CUDA, NativeProvider, Nvidia, Shipped, Attention, "tests/unit/test_neural_device_resident.cpp", "tests/unit/test_fused_attention_benchmark.cpp", "Head size up to 128; positions none or ALiBi."),
    CYXWIZ_COMPUTE_PATH(FusedAttention, OPENCL, NativeProvider, Opencl, Experimental, Attention, "tests/unit/test_neural_device_resident.cpp", "tests/unit/test_fused_attention_benchmark.cpp", "On an OpenCL GPU. Head size up to 128; positions none or ALiBi."),
    CYXWIZ_COMPUTE_PATH(FusedAttention, ONEAPI, NativeProvider, Oneapi, Experimental, AttentionLong, "tests/unit/test_neural_device_resident.cpp", "0.45x of ArrayFire at 256 tokens, 0.57x at 512, 1.3x at 1,024 and 3.1x at 2,048 on an integrated GPU", "Host-staged. Sequences under 1,024 tokens stay on ArrayFire. Head size up to 128; positions none or ALiBi."),
    // Convolution2d: Conv2D
    CYXWIZ_COMPUTE_PATH(Convolution2d, CPU, DirectArrayFire, NoProvider, Shipped, NoReference, "tests/unit/test_conv2d_layer.cpp", "", "No provider is offered: ArrayFire runs it by design."),
    CYXWIZ_COMPUTE_PATH(Convolution2d, CUDA, NativeProvider, Nvidia, Shipped, Convolution, "tests/unit/test_conv2d_layer.cpp", "105x to 1,460x over ArrayFire's CUDA convolution (cyxwiz-engine/tests/benchmarks_conv2d_provider.cpp)", "Needed on CUDA: ArrayFire cannot compile its CUDA convolution kernel for real image sizes."),
    CYXWIZ_COMPUTE_PATH(Convolution2d, OPENCL, NativeProvider, Opencl, Experimental, Convolution, "tests/unit/test_conv2d_layer.cpp", "Forward 1.2x to 4.0x and forward with backward 1.1x to 4.4x over ArrayFire's OpenCL path on a GTX 1050 Ti; forward up to 19x and forward with backward up to 13x on an Intel Iris Xe (tests/unit/test_neural_device_resident.cpp, [conv_cost])", "On an OpenCL GPU. Kernel sides up to 16 and up to 4,000,000,000 multiply-adds a call. The backward runs on the provider up to 8,192 weights (kernel side x kernel side x input channels x output channels) and on ArrayFire above."),
    CYXWIZ_COMPUTE_PATH(Convolution2d, ONEAPI, DirectArrayFire, NoProvider, Shipped, NoReference, "tests/unit/test_conv2d_layer.cpp", "", "No provider is offered: ArrayFire runs it by design."),
    // FusedMlp: the reinforcement learning networks
    CYXWIZ_COMPUTE_PATH(FusedMlp, CPU, DirectArrayFire, NoProvider, Shipped, NoReference, "cyxwiz-engine/tests/test_fused_mlp.cpp", "", "No provider is offered: ArrayFire runs it by design."),
    CYXWIZ_COMPUTE_PATH(FusedMlp, CUDA, NativeProvider, Nvidia, Shipped, Mlp, "cyxwiz-engine/tests/test_fused_mlp.cpp", "5.2x to 5.9x over the layers on ArrayFire at CartPole sizes", "Up to 8 Dense layers with a bias, an input up to 1,024 wide and layers up to 512 wide. Networks with a call larger than the fused kernels are faster for stay on ArrayFire, by design: Verify measures that size on each GPU (20,000,000 rows times weights per network until it has)."),
    CYXWIZ_COMPUTE_PATH(FusedMlp, OPENCL, NativeProvider, Opencl, Experimental, Mlp, "cyxwiz-engine/tests/test_fused_mlp.cpp", "0.15 ms against 1.0 ms on ArrayFire for CartPole's two networks at a rollout step, 0.4 ms against 3.0 ms forward and backward at a 256-row minibatch, on a GTX 1050 Ti", "On an OpenCL GPU. Up to 8 Dense layers with a bias, an input up to 1,024 wide and layers up to 512 wide. Calls above 5,000,000 rows times weights stay on ArrayFire."),
    CYXWIZ_COMPUTE_PATH(FusedMlp, ONEAPI, DirectArrayFire, NoProvider, Shipped, NoReference, "cyxwiz-engine/tests/test_fused_mlp.cpp", "", "No provider is offered: ArrayFire runs it by design."),
    // JointAdam: one Adam step over all of an update's tensors (a learner's, a model graph's plain Adam)
    CYXWIZ_COMPUTE_PATH(JointAdam, CPU, DirectArrayFire, NoProvider, Shipped, NoReference, "cyxwiz-engine/tests/test_fused_adam.cpp", "", "Each optimizer steps tensor by tensor. No provider is offered."),
    CYXWIZ_COMPUTE_PATH(JointAdam, CUDA, NativeProvider, Nvidia, Shipped, Adam, "cyxwiz-engine/tests/test_fused_adam.cpp", "one GPU launch for all of an update's tensors (two with clipping), in place of several per tensor", "Plain Adam with the same settings for every tensor, up to 32 tensors."),
    CYXWIZ_COMPUTE_PATH(JointAdam, OPENCL, NativeProvider, Opencl, Experimental, Adam, "cyxwiz-engine/tests/test_fused_adam.cpp", "0.95 ms against 6.2 ms on ArrayFire for CartPole's 12 tensors, clipped, on a GTX 1050 Ti", "On an OpenCL GPU. Plain Adam with the same settings for every tensor, up to 32 tensors."),
    CYXWIZ_COMPUTE_PATH(JointAdam, ONEAPI, DirectArrayFire, NoProvider, Shipped, NoReference, "cyxwiz-engine/tests/test_fused_adam.cpp", "", "Each optimizer steps tensor by tensor. No provider is offered."),
    // PpoSample, PpoLoss, PpoGae
    CYXWIZ_COMPUTE_PATH(PpoSample, CPU, DirectArrayFire, NoProvider, Shipped, NoReference, "cyxwiz-engine/tests/test_fused_ppo.cpp", "", "No provider is offered: ArrayFire runs it by design."),
    CYXWIZ_COMPUTE_PATH(PpoSample, CUDA, NativeProvider, Nvidia, Shipped, PpoSample, "cyxwiz-engine/tests/test_fused_ppo.cpp", "CartPole to a mean return of 475 in 7.9 s, against 31.9 s on ArrayFire", "Up to 64 choices or 32 actions."),
    CYXWIZ_COMPUTE_PATH(PpoSample, OPENCL, NativeProvider, Opencl, Experimental, PpoSample, "cyxwiz-engine/tests/test_fused_ppo.cpp", "0.09 ms against 1.0 ms on ArrayFire at 8 rows of 2 choices on a GTX 1050 Ti", "On an OpenCL GPU. Up to 64 choices or 32 actions."),
    CYXWIZ_COMPUTE_PATH(PpoSample, ONEAPI, DirectArrayFire, NoProvider, Shipped, NoReference, "cyxwiz-engine/tests/test_fused_ppo.cpp", "", "No provider is offered: ArrayFire runs it by design."),
    CYXWIZ_COMPUTE_PATH(PpoLoss, CPU, DirectArrayFire, NoProvider, Shipped, NoReference, "cyxwiz-engine/tests/test_fused_ppo.cpp", "", "No provider is offered: ArrayFire runs it by design."),
    CYXWIZ_COMPUTE_PATH(PpoLoss, CUDA, NativeProvider, Nvidia, Shipped, PpoLoss, "cyxwiz-engine/tests/test_fused_ppo.cpp", "CartPole to a mean return of 475 in 7.9 s, against 31.9 s on ArrayFire", "Minibatches up to 65,536 rows; up to 64 choices or 32 actions."),
    CYXWIZ_COMPUTE_PATH(PpoLoss, OPENCL, NativeProvider, Opencl, Experimental, PpoLoss, "cyxwiz-engine/tests/test_fused_ppo.cpp", "0.08 ms against 1.6 ms on ArrayFire at 256 rows of 2 choices on a GTX 1050 Ti", "On an OpenCL GPU. Minibatches up to 65,536 rows; up to 64 choices or 32 actions."),
    CYXWIZ_COMPUTE_PATH(PpoLoss, ONEAPI, DirectArrayFire, NoProvider, Shipped, NoReference, "cyxwiz-engine/tests/test_fused_ppo.cpp", "", "No provider is offered: ArrayFire runs it by design."),
    CYXWIZ_COMPUTE_PATH(PpoGae, CPU, DirectArrayFire, NoProvider, Shipped, NoReference, "cyxwiz-engine/tests/test_fused_ppo.cpp", "", "No provider is offered: ArrayFire runs it by design."),
    CYXWIZ_COMPUTE_PATH(PpoGae, CUDA, NativeProvider, Nvidia, Shipped, PpoGae, "cyxwiz-engine/tests/test_fused_ppo.cpp", "CartPole to a mean return of 475 in 7.9 s, against 31.9 s on ArrayFire", "Up to 67,108,864 steps times copies in one call."),
    CYXWIZ_COMPUTE_PATH(PpoGae, OPENCL, NativeProvider, Opencl, Experimental, PpoGae, "cyxwiz-engine/tests/test_fused_ppo.cpp", "0.05 ms against 25 ms on ArrayFire at 256 steps of 8 copies on a GTX 1050 Ti", "On an OpenCL GPU. Up to 67,108,864 steps times copies in one call, run as several launches when long."),
    CYXWIZ_COMPUTE_PATH(PpoGae, ONEAPI, DirectArrayFire, NoProvider, Shipped, NoReference, "cyxwiz-engine/tests/test_fused_ppo.cpp", "", "No provider is offered: ArrayFire runs it by design."),
    // DeviceProbe: the provider interface's own check, in no model
    CYXWIZ_COMPUTE_PATH(DeviceProbe, CPU, Unsupported, NoProvider, Shipped, NoReference, "", "", "No provider serves the CPU."),
    CYXWIZ_COMPUTE_PATH(DeviceProbe, CUDA, NativeProvider, Nvidia, Shipped, Probe, "tests/unit/test_neural_device_resident.cpp", "", "An interface check, in no model."),
    CYXWIZ_COMPUTE_PATH(DeviceProbe, OPENCL, NativeProvider, Opencl, Experimental, Probe, "tests/unit/test_neural_device_resident.cpp", "", "An interface check, in no model."),
    CYXWIZ_COMPUTE_PATH(DeviceProbe, ONEAPI, NativeProvider, Oneapi, Experimental, Probe, "tests/unit/test_neural_device_resident.cpp", "", "An interface check, in no model."),
    // DenseMatmul: a model graph's Dense layers
    CYXWIZ_COMPUTE_PATH(DenseMatmul, CPU, DirectArrayFire, NoProvider, Shipped, NoReference, "", "", "No provider is offered: ArrayFire runs it by design."),
    CYXWIZ_COMPUTE_PATH(DenseMatmul, CUDA, NativeProvider, Nvidia, Experimental, DenseChain, "cyxwiz-engine/tests/test_dense_chains.cpp", "Forward and backward 0.14 ms against 0.28 ms on ArrayFire for 784-128-10 at 32 rows and 0.21 ms against 0.53 ms for 64-128-64-10 at 128 rows, on a GTX 1050 Ti (tests/unit/test_neural_device_resident.cpp, [dense_cost])", "In training, a sequential model's chains of up to 8 Dense layers and their activations (an input up to 1,024 wide, layers up to 512 wide) run as one fused call each. A call larger than the fused kernels are faster for stays on ArrayFire (Verify measures that size on each GPU; 8,000,000 rows times weights until it has), and so do a branched graph's Dense layers."),
    CYXWIZ_COMPUTE_PATH(DenseMatmul, OPENCL, DirectArrayFire, NoProvider, Shipped, NoReference, "", "", "No provider is offered: ArrayFire runs it by design."),
    CYXWIZ_COMPUTE_PATH(DenseMatmul, ONEAPI, DirectArrayFire, NoProvider, Shipped, NoReference, "", "", "No provider is offered: ArrayFire runs it by design."),
    // The ArrayFire-only families: the same decision on every device family
    CYXWIZ_COMPUTE_PATH(EmbeddingIndexing, CPU, DirectArrayFire, NoProvider, Shipped, NoReference, "", "", "No provider is offered: ArrayFire runs it by design."),
    CYXWIZ_COMPUTE_PATH(EmbeddingIndexing, CUDA, DirectArrayFire, NoProvider, Shipped, NoReference, "", "", "No provider is offered: ArrayFire runs it by design."),
    CYXWIZ_COMPUTE_PATH(EmbeddingIndexing, OPENCL, DirectArrayFire, NoProvider, Shipped, NoReference, "", "", "No provider is offered: ArrayFire runs it by design."),
    CYXWIZ_COMPUTE_PATH(EmbeddingIndexing, ONEAPI, DirectArrayFire, NoProvider, Shipped, NoReference, "", "", "No provider is offered: ArrayFire runs it by design."),
    CYXWIZ_COMPUTE_PATH(AttentionNormalization, CPU, DirectArrayFire, NoProvider, Shipped, NoReference, "", "", "No provider is offered: ArrayFire runs it by design."),
    CYXWIZ_COMPUTE_PATH(AttentionNormalization, CUDA, DirectArrayFire, NoProvider, Shipped, NoReference, "", "", "No provider is offered: ArrayFire runs it by design."),
    CYXWIZ_COMPUTE_PATH(AttentionNormalization, OPENCL, DirectArrayFire, NoProvider, Shipped, NoReference, "", "", "No provider is offered: ArrayFire runs it by design."),
    CYXWIZ_COMPUTE_PATH(AttentionNormalization, ONEAPI, DirectArrayFire, NoProvider, Shipped, NoReference, "", "", "No provider is offered: ArrayFire runs it by design."),
    CYXWIZ_COMPUTE_PATH(ConvolutionPooling, CPU, DirectArrayFire, NoProvider, Shipped, NoReference, "", "", "No provider is offered: ArrayFire runs it by design."),
    CYXWIZ_COMPUTE_PATH(ConvolutionPooling, CUDA, DirectArrayFire, NoProvider, Shipped, NoReference, "", "", "No provider is offered: ArrayFire runs it by design."),
    CYXWIZ_COMPUTE_PATH(ConvolutionPooling, OPENCL, DirectArrayFire, NoProvider, Shipped, NoReference, "", "", "No provider is offered: ArrayFire runs it by design."),
    CYXWIZ_COMPUTE_PATH(ConvolutionPooling, ONEAPI, DirectArrayFire, NoProvider, Shipped, NoReference, "", "", "No provider is offered: ArrayFire runs it by design."),
    CYXWIZ_COMPUTE_PATH(Activation, CPU, DirectArrayFire, NoProvider, Shipped, NoReference, "", "", "No provider is offered: ArrayFire runs it by design."),
    CYXWIZ_COMPUTE_PATH(Activation, CUDA, DirectArrayFire, NoProvider, Shipped, NoReference, "", "", "No provider is offered: ArrayFire runs it by design."),
    CYXWIZ_COMPUTE_PATH(Activation, OPENCL, DirectArrayFire, NoProvider, Shipped, NoReference, "", "", "No provider is offered: ArrayFire runs it by design."),
    CYXWIZ_COMPUTE_PATH(Activation, ONEAPI, DirectArrayFire, NoProvider, Shipped, NoReference, "", "", "No provider is offered: ArrayFire runs it by design."),
    CYXWIZ_COMPUTE_PATH(Loss, CPU, DirectArrayFire, NoProvider, Shipped, NoReference, "", "", "No provider is offered: ArrayFire runs it by design."),
    CYXWIZ_COMPUTE_PATH(Loss, CUDA, DirectArrayFire, NoProvider, Shipped, NoReference, "", "", "No provider is offered: ArrayFire runs it by design."),
    CYXWIZ_COMPUTE_PATH(Loss, OPENCL, DirectArrayFire, NoProvider, Shipped, NoReference, "", "", "No provider is offered: ArrayFire runs it by design."),
    CYXWIZ_COMPUTE_PATH(Loss, ONEAPI, DirectArrayFire, NoProvider, Shipped, NoReference, "", "", "No provider is offered: ArrayFire runs it by design."),
    CYXWIZ_COMPUTE_PATH(Optimizer, CPU, DirectArrayFire, NoProvider, Shipped, NoReference, "", "", "Each optimizer steps tensor by tensor. No provider is offered."),
    CYXWIZ_COMPUTE_PATH(Optimizer, CUDA, DirectArrayFire, NoProvider, Shipped, NoReference, "", "", "Each optimizer steps tensor by tensor. No provider is offered."),
    CYXWIZ_COMPUTE_PATH(Optimizer, OPENCL, DirectArrayFire, NoProvider, Shipped, NoReference, "", "", "Each optimizer steps tensor by tensor. No provider is offered."),
    CYXWIZ_COMPUTE_PATH(Optimizer, ONEAPI, DirectArrayFire, NoProvider, Shipped, NoReference, "", "", "Each optimizer steps tensor by tensor. No provider is offered."),
    CYXWIZ_COMPUTE_PATH(Reduction, CPU, DirectArrayFire, NoProvider, Shipped, NoReference, "", "", "No provider is offered: ArrayFire runs it by design."),
    CYXWIZ_COMPUTE_PATH(Reduction, CUDA, DirectArrayFire, NoProvider, Shipped, NoReference, "", "", "No provider is offered: ArrayFire runs it by design."),
    CYXWIZ_COMPUTE_PATH(Reduction, OPENCL, DirectArrayFire, NoProvider, Shipped, NoReference, "", "", "No provider is offered: ArrayFire runs it by design."),
    CYXWIZ_COMPUTE_PATH(Reduction, ONEAPI, DirectArrayFire, NoProvider, Shipped, NoReference, "", "", "No provider is offered: ArrayFire runs it by design."),
    CYXWIZ_COMPUTE_PATH(Transform, CPU, DirectArrayFire, NoProvider, Shipped, NoReference, "", "", "No provider is offered: ArrayFire runs it by design."),
    CYXWIZ_COMPUTE_PATH(Transform, CUDA, DirectArrayFire, NoProvider, Shipped, NoReference, "", "", "No provider is offered: ArrayFire runs it by design."),
    CYXWIZ_COMPUTE_PATH(Transform, OPENCL, DirectArrayFire, NoProvider, Shipped, NoReference, "", "", "No provider is offered: ArrayFire runs it by design."),
    CYXWIZ_COMPUTE_PATH(Transform, ONEAPI, DirectArrayFire, NoProvider, Shipped, NoReference, "", "", "No provider is offered: ArrayFire runs it by design."),
    CYXWIZ_COMPUTE_PATH(GraphTensorOp, CPU, DirectArrayFire, NoProvider, Shipped, NoReference, "", "", "No provider is offered: ArrayFire runs it by design."),
    CYXWIZ_COMPUTE_PATH(GraphTensorOp, CUDA, DirectArrayFire, NoProvider, Shipped, NoReference, "", "", "No provider is offered: ArrayFire runs it by design."),
    CYXWIZ_COMPUTE_PATH(GraphTensorOp, OPENCL, DirectArrayFire, NoProvider, Shipped, NoReference, "", "", "No provider is offered: ArrayFire runs it by design."),
    CYXWIZ_COMPUTE_PATH(GraphTensorOp, ONEAPI, DirectArrayFire, NoProvider, Shipped, NoReference, "", "", "No provider is offered: ArrayFire runs it by design."),
    // Evaluation: on the host by design, whatever the device
    CYXWIZ_COMPUTE_PATH(Evaluation, CPU, Cpu, NoProvider, Shipped, NoReference, "", "", "Metrics over host vectors, by design."),
    CYXWIZ_COMPUTE_PATH(Evaluation, CUDA, Cpu, NoProvider, Shipped, NoReference, "", "", "Metrics over host vectors, by design."),
    CYXWIZ_COMPUTE_PATH(Evaluation, OPENCL, Cpu, NoProvider, Shipped, NoReference, "", "", "Metrics over host vectors, by design."),
    CYXWIZ_COMPUTE_PATH(Evaluation, ONEAPI, Cpu, NoProvider, Shipped, NoReference, "", "", "Metrics over host vectors, by design."),
};

#undef CYXWIZ_COMPUTE_PATH

inline constexpr size_t kDeclaredComputePathCount = sizeof(kDeclaredComputePaths) / sizeof(kDeclaredComputePaths[0]);

// The entry of a family on a device family; null for a device family the
// table has no row for (Metal, Vulkan: no ArrayFire route exists for them).
constexpr const DeclaredComputePath* FindDeclaredComputePath(GpuOperationFamily family, DeviceType device) {
    for (size_t i = 0; i < kDeclaredComputePathCount; ++i) {
        if (kDeclaredComputePaths[i].family == family && kDeclaredComputePaths[i].device == device) {
            return &kDeclaredComputePaths[i];
        }
    }
    return nullptr;
}

// Whether the entry's path is a provider that exists today: a Shipped or
// Experimental provider entry. A Planned entry names the provider it is
// planned for; ArrayFire runs it until then.
constexpr bool ComputePathRunsOnProvider(const DeclaredComputePath& entry) {
    return entry.mode == GpuExecutionMode::NativeProvider && entry.status != ComputePathStatus::Planned;
}

// The mode a family runs in on a device family today: NativeProvider where a
// Shipped or Experimental entry names one, else the family's ArrayFire mode
// (also for a Planned entry and for a device family without a row).
constexpr GpuExecutionMode DeclaredGpuExecutionMode(GpuOperationFamily family, DeviceType device) {
    const DeclaredComputePath* entry = FindDeclaredComputePath(family, device);
    if (entry == nullptr) return DeclaredGpuExecutionMode(family);
    if (entry->mode == GpuExecutionMode::NativeProvider) {
        return ComputePathRunsOnProvider(*entry) ? GpuExecutionMode::NativeProvider : DeclaredGpuExecutionMode(family);
    }
    return entry->mode;
}

// The path the entry promises today, as the placement record names it: the
// provider's id, "arrayfire", "host" for the families that run on the host by
// design, or "none" where nothing runs the op (the device probe on the CPU).
constexpr const char* DeclaredComputePathName(const DeclaredComputePath& entry) {
    if (ComputePathRunsOnProvider(entry)) return entry.provider_id;
    if (entry.mode == GpuExecutionMode::Cpu) return "host";
    if (entry.mode == GpuExecutionMode::Unsupported) return "none";
    return "arrayfire";
}

} // namespace cyxwiz
