// tofix112 phase 5b, package 1: device-resident provider execution.
// A provider runs device_probe (y = 2x) directly on ArrayFire's device memory
// and queue: correct values, and no host synchronization during the call.
// Each backend section warns and returns when its backend or tenant is absent,
// so the suite stays truthful on machines without the hardware.

#include <catch2/catch_test_macros.hpp>

#include <cyxwiz/fused_mlp.h>
#include <cyxwiz/layers/attention.h>
#include <cyxwiz/layers/transformer.h>
#include <cyxwiz/neural_provider.h>
#include <cyxwiz/neural_provider_dispatch.h>
#include <cyxwiz/optimizers/adam.h>
#include <cyxwiz/optimizers/gradient_clipping.h>
#include <cyxwiz/rl/ppo.h>
#include <cyxwiz/sequential.h>
#include <cyxwiz/tensor.h>
#include "algorithms/arrayfire_backend_utils.h"
#include "algorithms/providers/opencl_conv2d_limits.h"
#include "oneapi_attention_floor_override.h"
#include "opencl_mlp_ceiling_override.h"
#include "../../cyxwiz-engine/tests/support/test_device_switch.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <arrayfire.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <initializer_list>
#include <iterator>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

int g_host_syncs = 0;
void CountHostSync(const cyxwiz::ArrayFireHostSyncEvent&) { ++g_host_syncs; }

struct BackendGuard {
    af::Backend previous = AF_BACKEND_CPU;
    int previous_device = 0;
    bool active = false;
    ~BackendGuard() {
        if (!active) return;
        try {
            af::setBackend(previous);
            af::setDevice(previous_device);
        } catch (...) {
        }
    }
};

// Whether the test device switch lets this run compute on `backend`
// (test_device_switch.h): the CPU always, a GPU backend only when the switch
// names it or is `default`
bool SwitchAllows(af::Backend backend) {
    switch (backend) {
        case AF_BACKEND_CUDA: return cyxwiz::test::TestDeviceAllows(cyxwiz::DeviceType::CUDA);
        case AF_BACKEND_OPENCL: return cyxwiz::test::TestDeviceAllows(cyxwiz::DeviceType::OPENCL);
        case AF_BACKEND_ONEAPI: return cyxwiz::test::TestDeviceAllows(cyxwiz::DeviceType::ONEAPI);
        default: return true;
    }
}

// The switch's value, for a message
std::string SwitchName() {
    return "CYXWIZ_TEST_ARRAYFIRE_BACKEND=" + cyxwiz::test::ProcessTestDevice().name;
}

// Ends the test case as skipped unless the switch allows `backend`
void SkipUnlessSwitchAllows(af::Backend backend) {
    if (!SwitchAllows(backend)) SKIP("the test device switch hides this backend (" << SwitchName() << ")");
}

// Device-resident calls never read back to the host, except on oneAPI,
// whose tenant is host-staged: one attributed read per input.
int ExpectedHostSyncs(size_t inputs) {
    return af::getActiveBackend() == AF_BACKEND_ONEAPI ? static_cast<int>(inputs) : 0;
}

bool RunProbe(af::Backend backend, int device, const char* label) {
    if (!SwitchAllows(backend)) {
        WARN(label << ": the test device switch hides this backend (" << SwitchName()
                   << "); device probe not exercised");
        return false;
    }
    BackendGuard guard;
    try {
        guard.previous = af::getActiveBackend();
        guard.previous_device = af::getDevice();
        af::setBackend(backend);
        af::setDevice(device);
        guard.active = true;
    } catch (...) {
        WARN(label << ": ArrayFire backend not available in this process; device probe not exercised");
        return false;
    }
    cyxwiz::NeuralOpRequest request;
    request.op = cyxwiz::NeuralOp::DeviceProbe;
    request.target = cyxwiz::CaptureCurrentNeuralDeviceTarget();
    request.device_resident = true;
    request.elements = 100003;  // not a multiple of the work-group size
    auto provider = cyxwiz::NeuralProviderRegistry::Instance().FindSupporting(request);
    if (!provider) {
        WARN(label << ": no provider serves device-resident execution here; not exercised");
        return false;
    }
    const af::array values = af::randu(static_cast<dim_t>(request.elements)) - 0.5f;
    const cyxwiz::Tensor input = cyxwiz::Tensor::FromSemanticArray(values, {request.elements});

    std::vector<cyxwiz::Tensor> outputs;
    g_host_syncs = 0;
    cyxwiz::NeuralOpStatus status;
    {
        const cyxwiz::ScopedArrayFireHostSyncObserver observer(&CountHostSync);
        status = cyxwiz::ExecuteNeuralOpOnDevice(*provider, request, {&input}, {{request.elements}}, outputs);
    }
    // The OpenCL tenant serves GPUs only and says so when it runs: an OpenCL
    // device that is a processor (Intel's CPU runtime) is declined, not a failure
    if (!status.ok && status.reason == cyxwiz::BackendFallbackReason::OpenclProviderUnsupportedContract &&
        status.detail.find("serves GPU devices only") != std::string::npos) {
        WARN(label << ": not a GPU, declined by the provider as designed; device probe not exercised");
        return false;
    }
    INFO(label << " provider " << provider->ProviderId() << ": " << status.detail);
    REQUIRE(status.ok);
    CHECK(g_host_syncs == ExpectedHostSyncs(1));
    REQUIRE(outputs.size() == 1);
    REQUIRE(outputs[0].Shape() == std::vector<size_t>{request.elements});

    // Ordered after the provider kernel on the same queue; compared on device.
    const af::array expected = 2.0f * values;
    const float max_error = af::max<float>(af::abs(outputs[0].GetSemanticArray() - expected));
    CHECK(max_error == 0.0f);

    // The output keeps working as an ordinary ArrayFire array afterwards.
    const float sum = af::sum<float>(outputs[0].GetSemanticArray() - 2.0f * values);
    CHECK(sum == 0.0f);

    // A v1 (host-copy) call with a device-resident request is refused.
    cyxwiz::NeuralOpBuffers host_buffers;
    CHECK_FALSE(provider->Execute(request, host_buffers).ok);
    return true;
}

}  // namespace

TEST_CASE("Device-resident provider execution on ArrayFire CUDA memory",
          "[neural_provider][device_resident][cuda]") {
    RunProbe(AF_BACKEND_CUDA, 0, "cuda");
}

TEST_CASE("Device-resident provider execution on ArrayFire OpenCL memory",
          "[neural_provider][device_resident][opencl]") {
    SkipUnlessSwitchAllows(AF_BACKEND_OPENCL);
    RunProbe(AF_BACKEND_OPENCL, 0, "opencl device 0");
    int count = 0;
    try {
        af::Backend previous = af::getActiveBackend();
        af::setBackend(AF_BACKEND_OPENCL);
        count = af::getDeviceCount();
        af::setBackend(previous);
    } catch (...) {
    }
    if (count > 1) {
        RunProbe(AF_BACKEND_OPENCL, 1, "opencl device 1");
    }
}

namespace {

// True when a provider actually runs device-resident work on the active
// device (the OpenCL tenant declines non-GPU OpenCL devices at execution).
bool ActiveDeviceServed() {
    cyxwiz::NeuralOpRequest request;
    request.op = cyxwiz::NeuralOp::DeviceProbe;
    request.target = cyxwiz::CaptureCurrentNeuralDeviceTarget();
    request.device_resident = true;
    request.elements = 4;
    auto provider = cyxwiz::NeuralProviderRegistry::Instance().FindSupporting(request);
    if (!provider) return false;
    const cyxwiz::Tensor input = cyxwiz::Tensor::FromSemanticArray(af::constant(1.0f, 4), {4});
    std::vector<cyxwiz::Tensor> outputs;
    return cyxwiz::ExecuteNeuralOpOnDevice(*provider, request, {&input}, {{4}}, outputs).ok;
}

// When set, references and error reductions run on ArrayFire's CPU backend
// instead of the device under test. Used for the oneAPI tenant: ArrayFire
// 3.10's own oneAPI kernels intermittently fault on the Intel CPU OpenCL
// runtime (seen in af::max over [257, 257, 3, 2] scores; tofix112), and an
// independent backend is the stronger oracle anyway.
bool g_reference_on_cpu = false;

class ReferenceBackend {
public:
    ReferenceBackend() : active_(g_reference_on_cpu) {
        if (!active_) return;
        backend_ = af::getActiveBackend();
        device_ = af::getDevice();
    }
    ~ReferenceBackend() {
        if (!active_ || !entered_) return;
        try {
            af::setBackend(backend_);
            af::setDevice(device_);
        } catch (...) {
        }
    }
    ReferenceBackend(const ReferenceBackend&) = delete;
    ReferenceBackend& operator=(const ReferenceBackend&) = delete;

    // Call before Enter(): copies a device array for the reference backend.
    af::array Move(const af::array& a) {
        if (!active_) return a;
        REQUIRE_FALSE(entered_);
        std::vector<float> host(static_cast<size_t>(a.elements()));
        a.as(f32).host(host.data());
        staged_.push_back({a.dims(), std::move(host)});
        return af::array();  // placeholder, rebuilt by Enter()
    }
    // Switches to the CPU backend and rebuilds the moved arrays there, in
    // the order they were moved.
    void Enter(std::initializer_list<af::array*> targets) {
        if (!active_) return;
        REQUIRE(targets.size() == staged_.size());
        af::setBackend(AF_BACKEND_CPU);
        entered_ = true;
        size_t i = 0;
        for (af::array* target : targets) {
            *target = af::array(staged_[i].dims, staged_[i].data.data());
            ++i;
        }
    }

private:
    struct Staged {
        af::dim4 dims;
        std::vector<float> data;
    };
    bool active_ = false;
    bool entered_ = false;
    af::Backend backend_ = AF_BACKEND_CPU;
    int device_ = 0;
    std::vector<Staged> staged_;
};

struct AttentionCase {
    const char* label;
    int batch, heads, kv_heads, sq, sk, head_dim, offset;
    bool causal;
    int window;
    float softcap;
    bool alibi;
    // Padded keys (NeuralOpRequest::key_lengths): each batch row's real keys;
    // empty: every key is real.
    std::vector<int> lengths = {};
};

// Keys at or past each row's length hidden: [Sq, Sk, B, H].
af::array PaddedKeys(const AttentionCase& c) {
    if (c.lengths.empty()) return af::constant(0, af::dim4(c.sq, c.sk, c.batch, c.heads), b8);
    std::vector<float> host;
    for (const int length : c.lengths) host.push_back(static_cast<float>(length));
    const af::array lengths = af::moddims(af::array(c.batch, host.data()), af::dim4(1, 1, c.batch));
    const af::array kpos = af::range(af::dim4(c.sq, c.sk, c.batch), 1, f32);
    return af::tile(kpos >= af::tile(lengths, af::dim4(c.sq, c.sk, 1)), af::dim4(1, 1, 1, c.heads));
}

// The lengths input the kernels read (Float32 [batch]).
cyxwiz::Tensor KeyLengths(const AttentionCase& c) {
    if (c.lengths.empty()) return cyxwiz::Tensor();
    std::vector<float> host;
    for (const int length : c.lengths) host.push_back(static_cast<float>(length));
    return cyxwiz::Tensor::FromSemanticArray(af::array(c.batch, host.data()), {size_t(c.batch)});
}

// Materialized ArrayFire reference in the provider layouts:
// Q [D, Sq, B, H], K/V [D, Sk, B, KVH] -> O [D, Sq, B, H], LSE [Sq, B, H].
void ReferenceAttention(const AttentionCase& c, const af::array& Q, const af::array& K, const af::array& V,
                        const af::array& slopes, float scale, af::array& O, af::array& LSE) {
    const int groups = c.heads / c.kv_heads;
    af::array q = af::reorder(Q, 1, 0, 2, 3);  // [Sq, D, B, H]
    af::array k = af::reorder(K, 1, 0, 2, 3);  // [Sk, D, B, KVH]
    af::array v = af::reorder(V, 1, 0, 2, 3);
    if (groups > 1) {  // head h uses kv head h / groups
        af::array idx = af::floor(af::range(af::dim4(c.heads)) / groups).as(s32);
        k = af::lookup(k, idx, 3);
        v = af::lookup(v, idx, 3);
    }
    af::array scores = af::matmul(q, k, AF_MAT_NONE, AF_MAT_TRANS) * scale;  // [Sq, Sk, B, H]
    if (c.softcap > 0.0f) scores = c.softcap * af::tanh(scores / c.softcap);
    const af::dim4 grid(c.sq, c.sk);
    const af::array qpos = af::range(grid, 0, f32) + static_cast<float>(c.offset);
    const af::array kpos = af::range(grid, 1, f32);
    if (c.alibi) {
        scores = scores + af::tile(kpos - qpos, af::dim4(1, 1, c.batch, c.heads)) *
                              af::tile(af::moddims(slopes, af::dim4(1, 1, 1, c.heads)), af::dim4(c.sq, c.sk, c.batch, 1));
    }
    af::array hidden = af::constant(0, grid, b8);
    if (c.causal) hidden = hidden || (kpos > qpos);
    if (c.window > 0) hidden = hidden || (qpos - kpos >= static_cast<float>(c.window));
    scores = af::select(af::tile(hidden, af::dim4(1, 1, c.batch, c.heads)) || PaddedKeys(c), -INFINITY, scores);
    const af::array row_max = af::max(scores, 1);
    const af::array e = af::exp(scores - af::tile(row_max, af::dim4(1, c.sk)));
    const af::array sum = af::sum(e, 1);
    const af::array p = e / af::tile(sum, af::dim4(1, c.sk));
    O = af::reorder(af::matmul(p, v), 1, 0, 2, 3);                       // [D, Sq, B, H]
    LSE = af::moddims(row_max + af::log(sum), af::dim4(c.sq, c.batch, c.heads));
}

void RunAttentionForward(const AttentionCase& c) {
    cyxwiz::NeuralOpRequest request;
    request.op = cyxwiz::NeuralOp::AttentionForward;
    request.target = cyxwiz::CaptureCurrentNeuralDeviceTarget();
    request.device_resident = true;
    request.batch = c.batch;
    request.heads = c.heads;
    request.kv_heads = c.kv_heads;
    request.seq = c.sq;
    request.kv_seq = c.sk;
    request.head_dim = c.head_dim;
    request.query_offset = c.offset;
    request.causal = c.causal;
    request.sliding_window = c.window;
    request.logit_softcap = c.softcap;
    request.softmax_scale = 1.0f / std::sqrt(static_cast<float>(c.head_dim));
    request.position_strategy = c.alibi ? cyxwiz::NeuralPositionStrategy::Alibi : cyxwiz::NeuralPositionStrategy::None;
    request.key_lengths = !c.lengths.empty();
    auto provider = cyxwiz::NeuralProviderRegistry::Instance().FindSupporting(request);
    REQUIRE(provider);
    af::setSeed(52);
    const af::array Q = af::randu(c.head_dim, c.sq, c.batch, c.heads) - 0.5f;
    const af::array K = af::randu(c.head_dim, c.sk, c.batch, c.kv_heads) - 0.5f;
    const af::array V = af::randu(c.head_dim, c.sk, c.batch, c.kv_heads) - 0.5f;
    const af::array slopes = af::randu(c.heads) * 0.5f;
    const cyxwiz::Tensor q = cyxwiz::Tensor::FromSemanticArray(Q, {size_t(c.head_dim), size_t(c.sq), size_t(c.batch), size_t(c.heads)});
    const cyxwiz::Tensor k = cyxwiz::Tensor::FromSemanticArray(K, {size_t(c.head_dim), size_t(c.sk), size_t(c.batch), size_t(c.kv_heads)});
    const cyxwiz::Tensor v = cyxwiz::Tensor::FromSemanticArray(V, {size_t(c.head_dim), size_t(c.sk), size_t(c.batch), size_t(c.kv_heads)});
    const cyxwiz::Tensor s = cyxwiz::Tensor::FromSemanticArray(slopes, {size_t(c.heads)});
    const cyxwiz::Tensor lengths = KeyLengths(c);
    std::vector<const cyxwiz::Tensor*> inputs{&q, &k, &v};
    if (c.alibi) inputs.push_back(&s);
    if (request.key_lengths) inputs.push_back(&lengths);
    std::vector<cyxwiz::Tensor> outputs;
    g_host_syncs = 0;
    cyxwiz::NeuralOpStatus status;
    {
        const cyxwiz::ScopedArrayFireHostSyncObserver observer(&CountHostSync);
        status = cyxwiz::ExecuteNeuralOpOnDevice(
            *provider, request, inputs,
            {{size_t(c.head_dim), size_t(c.sq), size_t(c.batch), size_t(c.heads)},
             {size_t(c.sq), size_t(c.batch), size_t(c.heads)}},
            outputs);
    }
    INFO(c.label << ": " << status.detail);
    REQUIRE(status.ok);
    CHECK(g_host_syncs == ExpectedHostSyncs(inputs.size()));
    af::array rq = Q, rk = K, rv = V, rs = slopes;
    af::array out_o = outputs[0].GetSemanticArray(), out_lse = outputs[1].GetSemanticArray();
    ReferenceBackend reference;
    if (g_reference_on_cpu) {
        for (af::array* a : {&rq, &rk, &rv, &rs, &out_o, &out_lse}) *a = reference.Move(*a);
        reference.Enter({&rq, &rk, &rv, &rs, &out_o, &out_lse});
    }
    af::array O, LSE;
    ReferenceAttention(c, rq, rk, rv, rs, request.softmax_scale, O, LSE);
    const float o_error = af::max<float>(af::abs(out_o - af::moddims(O, out_o.dims())));
    const float lse_error = af::max<float>(af::abs(out_lse - af::moddims(LSE, out_lse.dims())));
    INFO(c.label << ": max |O - ref| = " << o_error << ", max |LSE - ref| = " << lse_error);
    CHECK(o_error < 2e-5f);
    CHECK(lse_error < 2e-5f);
}

// Analytic reference gradients from the materialized softmax (same math as
// MultiHeadAttentionLayer's ArrayFire backward, which is PyTorch-checked).
void ReferenceAttentionBackward(const AttentionCase& c, const af::array& Q, const af::array& K, const af::array& V,
                                const af::array& dO, const af::array& slopes, float scale, af::array& dQ,
                                af::array& dK, af::array& dV) {
    const int groups = c.heads / c.kv_heads;
    af::array q = af::reorder(Q, 1, 0, 2, 3);
    af::array k = af::reorder(K, 1, 0, 2, 3);
    af::array v = af::reorder(V, 1, 0, 2, 3);
    const af::array go = af::reorder(dO, 1, 0, 2, 3);  // [Sq, D, B, H]
    if (groups > 1) {
        af::array idx = af::floor(af::range(af::dim4(c.heads)) / groups).as(s32);
        k = af::lookup(k, idx, 3);
        v = af::lookup(v, idx, 3);
    }
    const af::array raw = af::matmul(q, k, AF_MAT_NONE, AF_MAT_TRANS) * scale;
    af::array t = af::constant(0.0f, raw.dims());
    af::array scores = raw;
    if (c.softcap > 0.0f) {
        t = af::tanh(raw / c.softcap);
        scores = c.softcap * t;
    }
    const af::dim4 grid(c.sq, c.sk);
    const af::array qpos = af::range(grid, 0, f32) + static_cast<float>(c.offset);
    const af::array kpos = af::range(grid, 1, f32);
    if (c.alibi) {
        scores = scores + af::tile(kpos - qpos, af::dim4(1, 1, c.batch, c.heads)) *
                              af::tile(af::moddims(slopes, af::dim4(1, 1, 1, c.heads)), af::dim4(c.sq, c.sk, c.batch, 1));
    }
    af::array hidden = af::constant(0, grid, b8);
    if (c.causal) hidden = hidden || (kpos > qpos);
    if (c.window > 0) hidden = hidden || (qpos - kpos >= static_cast<float>(c.window));
    scores = af::select(af::tile(hidden, af::dim4(1, 1, c.batch, c.heads)) || PaddedKeys(c), -INFINITY, scores);
    const af::array e = af::exp(scores - af::tile(af::max(scores, 1), af::dim4(1, c.sk)));
    const af::array p = e / af::tile(af::sum(e, 1), af::dim4(1, c.sk));
    const af::array dp = af::matmul(go, v, AF_MAT_NONE, AF_MAT_TRANS);            // [Sq, Sk, B, H]
    af::array ds = p * (dp - af::tile(af::sum(p * dp, 1), af::dim4(1, c.sk)));
    if (c.softcap > 0.0f) ds = ds * (1.0f - t * t);
    ds = ds * scale;
    af::array dq = af::matmul(ds, k);                                             // [Sq, D, B, H]
    af::array dk = af::matmul(ds, q, AF_MAT_TRANS);                               // [Sk, D, B, H]
    af::array dv = af::matmul(p, go, AF_MAT_TRANS);
    if (groups > 1) {  // sum the query heads of each kv head
        dk = af::sum(af::moddims(dk, af::dim4(c.sk * c.head_dim * c.batch, groups, c.kv_heads)), 1);
        dv = af::sum(af::moddims(dv, af::dim4(c.sk * c.head_dim * c.batch, groups, c.kv_heads)), 1);
        dk = af::moddims(dk, af::dim4(c.sk, c.head_dim, c.batch, c.kv_heads));
        dv = af::moddims(dv, af::dim4(c.sk, c.head_dim, c.batch, c.kv_heads));
    }
    dQ = af::reorder(dq, 1, 0, 2, 3);
    dK = af::reorder(dk, 1, 0, 2, 3);
    dV = af::reorder(dv, 1, 0, 2, 3);
}

void RunAttentionBackward(const AttentionCase& c, bool check_delta = false) {
    cyxwiz::NeuralOpRequest request;
    request.op = cyxwiz::NeuralOp::AttentionForward;
    request.target = cyxwiz::CaptureCurrentNeuralDeviceTarget();
    request.device_resident = true;
    request.batch = c.batch;
    request.heads = c.heads;
    request.kv_heads = c.kv_heads;
    request.seq = c.sq;
    request.kv_seq = c.sk;
    request.head_dim = c.head_dim;
    request.query_offset = c.offset;
    request.causal = c.causal;
    request.sliding_window = c.window;
    request.logit_softcap = c.softcap;
    request.softmax_scale = 1.0f / std::sqrt(static_cast<float>(c.head_dim));
    request.position_strategy = c.alibi ? cyxwiz::NeuralPositionStrategy::Alibi : cyxwiz::NeuralPositionStrategy::None;
    request.key_lengths = !c.lengths.empty();
    auto provider = cyxwiz::NeuralProviderRegistry::Instance().FindSupporting(request);
    REQUIRE(provider);
    af::setSeed(97);
    const size_t d = c.head_dim, sq = c.sq, sk = c.sk, b = c.batch, hq = c.heads, hk = c.kv_heads;
    const af::array Q = af::randu(c.head_dim, c.sq, c.batch, c.heads) - 0.5f;
    const af::array K = af::randu(c.head_dim, c.sk, c.batch, c.kv_heads) - 0.5f;
    const af::array V = af::randu(c.head_dim, c.sk, c.batch, c.kv_heads) - 0.5f;
    const af::array dO = af::randu(c.head_dim, c.sq, c.batch, c.heads) - 0.5f;
    const af::array slopes = af::randu(c.heads) * 0.5f;
    const cyxwiz::Tensor q = cyxwiz::Tensor::FromSemanticArray(Q, {d, sq, b, hq});
    const cyxwiz::Tensor k = cyxwiz::Tensor::FromSemanticArray(K, {d, sk, b, hk});
    const cyxwiz::Tensor v = cyxwiz::Tensor::FromSemanticArray(V, {d, sk, b, hk});
    const cyxwiz::Tensor go = cyxwiz::Tensor::FromSemanticArray(dO, {d, sq, b, hq});
    const cyxwiz::Tensor s = cyxwiz::Tensor::FromSemanticArray(slopes, {hq});
    const cyxwiz::Tensor lengths = KeyLengths(c);
    std::vector<const cyxwiz::Tensor*> fwd_inputs{&q, &k, &v};
    if (c.alibi) fwd_inputs.push_back(&s);
    if (request.key_lengths) fwd_inputs.push_back(&lengths);
    std::vector<cyxwiz::Tensor> forward;
    REQUIRE(cyxwiz::ExecuteNeuralOpOnDevice(*provider, request, fwd_inputs, {{d, sq, b, hq}, {sq, b, hq}}, forward).ok);

    request.op = cyxwiz::NeuralOp::AttentionBackward;
    std::vector<const cyxwiz::Tensor*> inputs{&q, &k, &v, &forward[0], &go, &forward[1]};
    if (c.alibi) inputs.push_back(&s);
    if (request.key_lengths) inputs.push_back(&lengths);
    std::vector<cyxwiz::Tensor> grads;
    g_host_syncs = 0;
    cyxwiz::NeuralOpStatus status;
    {
        const cyxwiz::ScopedArrayFireHostSyncObserver observer(&CountHostSync);
        status = cyxwiz::ExecuteNeuralOpOnDevice(*provider, request, inputs,
                                                 {{d, sq, b, hq}, {d, sk, b, hk}, {d, sk, b, hk}, {sq, b, hq}}, grads);
    }
    INFO(c.label << ": " << status.detail);
    REQUIRE(status.ok);
    CHECK(g_host_syncs == ExpectedHostSyncs(inputs.size()));
    if (check_delta) {
        // The separate delta kernel reduces across the head width for each query.
        REQUIRE(grads.size() == 4);
        const auto delta = grads[3].GetSemanticArray();
        const auto expected = af::sum(forward[0].GetSemanticArray() * dO, 0);
        CHECK(af::allTrue<bool>(af::abs(delta - af::moddims(expected, delta.dims())) < 5e-5f));
    }
    af::array rq = Q, rk = K, rv = V, rgo = dO, rs = slopes;
    af::array g_q = grads[0].GetSemanticArray(), g_k = grads[1].GetSemanticArray(), g_v = grads[2].GetSemanticArray();
        ReferenceBackend reference;
    if (g_reference_on_cpu) {
        for (af::array* a : {&rq, &rk, &rv, &rgo, &rs, &g_q, &g_k, &g_v}) *a = reference.Move(*a);
        reference.Enter({&rq, &rk, &rv, &rgo, &rs, &g_q, &g_k, &g_v});
    }
    af::array dQ, dK, dV;
    ReferenceAttentionBackward(c, rq, rk, rv, rgo, rs, request.softmax_scale, dQ, dK, dV);
    const float eq = af::max<float>(af::abs(g_q - af::moddims(dQ, g_q.dims())));
    const float ek = af::max<float>(af::abs(g_k - af::moddims(dK, g_k.dims())));
    const float ev = af::max<float>(af::abs(g_v - af::moddims(dV, g_v.dims())));
    INFO(c.label << ": max |dQ| err " << eq << ", |dK| err " << ek << ", |dV| err " << ev);
    CHECK(eq < 5e-5f);
    CHECK(ek < 5e-5f);
    CHECK(ev < 5e-5f);
}

}  // namespace

// Run [cuda_attention_first] alone in a fresh process to cover lazy initialization.
TEST_CASE("CUDA attention survives the first general device operation",
          "[neural_provider][device_resident][attention][cuda][cuda_attention_first]") {
    SkipUnlessSwitchAllows(AF_BACKEND_CUDA);
    BackendGuard guard;
    guard.previous = af::getActiveBackend();
    guard.previous_device = af::getDevice();
    guard.active = true;
    try {
        af::setBackend(AF_BACKEND_CUDA);
    } catch (const af::exception&) {
        SKIP("ArrayFire CUDA device unavailable");
    }
    // ActiveDeviceServed executes a probe and would initialize the general kernels first.
    const auto target = cyxwiz::CaptureCurrentNeuralDeviceTarget();
    if (cyxwiz::NeuralProviderRegistry::Instance().ListServing(target).empty())
        SKIP("No device-resident CUDA provider");

    // Cross the 128-row block boundary for both query and key launches.
    // Switching to an odd width exercises runtime compilation even when
    // the provider ships d8. Revisit d8 after the general module loads.
    const auto check = [](const AttentionCase& c) {
        RunAttentionForward(c);
        RunAttentionBackward(c, true);
    };
    check({"padded d8, partial blocks", 2, 2, 2, 129, 137, 8, 0, false, 0, 0.0f, false, {137, 65}});
    check({"padded causal d13 GQA", 2, 4, 2, 17, 23, 13, 6, true, 0, 0.0f, false, {23, 11}});
    const bool probe_ran = RunProbe(AF_BACKEND_CUDA, af::getDevice(), "cuda after attention");
    REQUIRE(probe_ran);
    check({"padded d8 after probe", 2, 4, 4, 8, 8, 8, 0, false, 0, 0.0f, false, {8, 3}});
}

TEST_CASE("Fused attention forward matches the materialized reference on CUDA",
          "[neural_provider][device_resident][attention][cuda]") {
    SkipUnlessSwitchAllows(AF_BACKEND_CUDA);
    BackendGuard guard;
    try {
        guard.previous = af::getActiveBackend();
        guard.previous_device = af::getDevice();
        af::setBackend(AF_BACKEND_CUDA);
        guard.active = true;
    } catch (...) {
        WARN("ArrayFire CUDA backend not available; fused attention not exercised");
        return;
    }
    cyxwiz::NeuralOpRequest probe;
    probe.op = cyxwiz::NeuralOp::AttentionForward;
    probe.target = cyxwiz::CaptureCurrentNeuralDeviceTarget();
    if (cyxwiz::NeuralProviderRegistry::Instance().ListServing(probe.target).empty()) {
        WARN("no CUDA provider; fused attention not exercised");
        return;
    }
    const AttentionCase cases[] = {
        {"causal d64", 2, 4, 4, 100, 100, 64, 0, true, 0, 0.0f, false},
        {"causal d32 70 (dropout-test shape)", 2, 2, 2, 70, 70, 32, 0, true, 0, 0.0f, false},
        {"bidirectional d32", 2, 2, 2, 70, 90, 32, 0, false, 0, 0.0f, false},
        {"gqa 4q/2kv", 2, 4, 2, 65, 65, 32, 0, true, 0, 0.0f, false},
        {"mqa 4q/1kv", 1, 4, 1, 40, 40, 16, 0, true, 0, 0.0f, false},
        {"sliding window 17", 2, 2, 2, 130, 130, 32, 0, true, 17, 0.0f, false},
        {"softcap 3", 2, 2, 2, 50, 50, 32, 0, true, 0, 3.0f, false},
        {"alibi", 2, 4, 4, 60, 60, 32, 0, true, 0, 0.0f, true},
        {"kv-cache step (offset 100, 1 query)", 2, 4, 2, 1, 101, 32, 100, true, 0, 0.0f, true},
        {"kv-cache prefill chunk (offset 64)", 1, 2, 2, 7, 71, 64, 64, true, 9, 2.0f, false},
        {"head_dim 128", 1, 2, 2, 33, 33, 128, 0, true, 0, 0.0f, false},
        {"head_dim 8", 3, 2, 2, 257, 257, 8, 0, true, 0, 0.0f, false},
        {"padded keys d32", 3, 2, 2, 70, 70, 32, 0, false, 0, 0.0f, false, {70, 33, 1}},
        {"padded keys d64 gqa", 2, 4, 2, 40, 40, 64, 0, false, 0, 0.0f, false, {17, 40}},
        {"padded keys d4 (cross lengths)", 2, 2, 2, 6, 9, 4, 0, false, 0, 0.0f, false, {3, 9}},
        {"padded keys + causal + softcap", 2, 2, 2, 50, 50, 16, 0, true, 0, 3.0f, false, {20, 50}},
    };
    for (const auto& c : cases) RunAttentionForward(c);
    for (const auto& c : cases) RunAttentionBackward(c);
}

TEST_CASE("Fused attention matches the materialized reference on OpenCL",
          "[neural_provider][device_resident][attention][opencl]") {
    SkipUnlessSwitchAllows(AF_BACKEND_OPENCL);
    int count = 0;
    try {
        const af::Backend previous = af::getActiveBackend();
        af::setBackend(AF_BACKEND_OPENCL);
        count = af::getDeviceCount();
        af::setBackend(previous);
    } catch (...) {
        WARN("ArrayFire OpenCL backend not available; fused attention not exercised");
        return;
    }
    const AttentionCase cases[] = {
        {"causal d64", 2, 4, 4, 100, 100, 64, 0, true, 0, 0.0f, false},
        {"bidirectional d32", 2, 2, 2, 70, 90, 32, 0, false, 0, 0.0f, false},
        {"gqa 4q/2kv", 2, 4, 2, 65, 65, 32, 0, true, 0, 0.0f, false},
        {"sliding window 17 + softcap", 2, 2, 2, 130, 130, 32, 0, true, 17, 3.0f, false},
        {"alibi + kv-cache step", 2, 4, 2, 1, 101, 32, 100, true, 0, 0.0f, true},
        {"head_dim 128", 1, 2, 2, 33, 33, 128, 0, true, 0, 0.0f, false},
        {"padded keys d32", 3, 2, 2, 70, 70, 32, 0, false, 0, 0.0f, false, {70, 33, 1}},
        {"padded keys d64 gqa", 2, 4, 2, 40, 40, 64, 0, false, 0, 0.0f, false, {17, 40}},
        {"padded keys d4 (cross lengths)", 2, 2, 2, 6, 9, 4, 0, false, 0, 0.0f, false, {3, 9}},
        {"padded keys + causal + softcap", 2, 2, 2, 50, 50, 16, 0, true, 0, 3.0f, false, {20, 50}},
    };
    for (int device = 0; device < count; ++device) {
        BackendGuard guard;
        guard.previous = af::getActiveBackend();
        guard.previous_device = af::getDevice();
        af::setBackend(AF_BACKEND_OPENCL);
        af::setDevice(device);
        guard.active = true;
        cyxwiz::NeuralOpRequest probe;
        probe.target = cyxwiz::CaptureCurrentNeuralDeviceTarget();
        if (cyxwiz::NeuralProviderRegistry::Instance().ListServing(probe.target).empty()) {
            WARN("no OpenCL provider; fused attention not exercised");
            return;
        }
        if (!ActiveDeviceServed()) {
            WARN("OpenCL device " << device << " is not served (not a GPU); fused attention not exercised there");
            continue;
        }
        INFO("OpenCL device " << device << ": " << af::infoString());
        for (const auto& c : cases) RunAttentionForward(c);
        for (const auto& c : cases) RunAttentionBackward(c);
    }
}

namespace {

// Host copy of the kernels' counter-based dropout decision.
float HostKeep(uint64_t seed, uint64_t index, float p) {
    uint64_t z = seed + index * 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    const float u = static_cast<float>(z >> 40) * (1.0f / 16777216.0f);
    return u >= p ? 1.0f / (1.0f - p) : 0.0f;
}

// Mask in the reference score layout [Sq, Sk, B, H] (i fastest).
af::array DropoutMask(int batch, int heads, int sq, int sk, uint64_t seed, float p, double& kept_fraction) {
    std::vector<float> host(static_cast<size_t>(sq) * sk * batch * heads);
    size_t kept = 0;
    for (int h = 0; h < heads; ++h)
        for (int b = 0; b < batch; ++b)
            for (int j = 0; j < sk; ++j)
                for (int i = 0; i < sq; ++i) {
                    const uint64_t index = ((static_cast<uint64_t>(b) * heads + h) * sq + i) * sk + j;
                    const float keep = HostKeep(seed, index, p);
                    kept += keep > 0.0f;
                    host[i + static_cast<size_t>(sq) * (j + static_cast<size_t>(sk) * (b + static_cast<size_t>(batch) * h))] = keep;
                }
    kept_fraction = static_cast<double>(kept) / host.size();
    return af::array(sq, sk, batch, heads, host.data());
}

void RunAttentionDropout(const AttentionCase& c, float p, uint64_t seed) {
    cyxwiz::NeuralOpRequest request;
    request.op = cyxwiz::NeuralOp::AttentionForward;
    request.target = cyxwiz::CaptureCurrentNeuralDeviceTarget();
    request.device_resident = true;
    request.training = true;
    request.batch = c.batch;
    request.heads = c.heads;
    request.kv_heads = c.kv_heads;
    request.seq = c.sq;
    request.kv_seq = c.sk;
    request.head_dim = c.head_dim;
    request.causal = c.causal;
    request.softmax_scale = 1.0f / std::sqrt(static_cast<float>(c.head_dim));
    request.attention_dropout = p;
    request.dropout_seed = seed;
    auto provider = cyxwiz::NeuralProviderRegistry::Instance().FindSupporting(request);
    REQUIRE(provider);
    af::setSeed(11);
    const size_t d = c.head_dim, sq = c.sq, sk = c.sk, b = c.batch, hq = c.heads, hk = c.kv_heads;
    const af::array Q = af::randu(c.head_dim, c.sq, c.batch, c.heads) - 0.5f;
    const af::array K = af::randu(c.head_dim, c.sk, c.batch, c.kv_heads) - 0.5f;
    const af::array V = af::randu(c.head_dim, c.sk, c.batch, c.kv_heads) - 0.5f;
    const af::array dO = af::randu(c.head_dim, c.sq, c.batch, c.heads) - 0.5f;
    const cyxwiz::Tensor q = cyxwiz::Tensor::FromSemanticArray(Q, {d, sq, b, hq});
    const cyxwiz::Tensor k = cyxwiz::Tensor::FromSemanticArray(K, {d, sk, b, hk});
    const cyxwiz::Tensor v = cyxwiz::Tensor::FromSemanticArray(V, {d, sk, b, hk});
    const cyxwiz::Tensor go = cyxwiz::Tensor::FromSemanticArray(dO, {d, sq, b, hq});
    std::vector<cyxwiz::Tensor> forward;
    REQUIRE(cyxwiz::ExecuteNeuralOpOnDevice(*provider, request, {&q, &k, &v}, {{d, sq, b, hq}, {sq, b, hq}}, forward).ok);
    request.op = cyxwiz::NeuralOp::AttentionBackward;
    std::vector<cyxwiz::Tensor> grads;
    REQUIRE(cyxwiz::ExecuteNeuralOpOnDevice(*provider, request, {&q, &k, &v, &forward[0], &go, &forward[1]},
                                            {{d, sq, b, hq}, {d, sk, b, hk}, {d, sk, b, hk}, {sq, b, hq}}, grads).ok);

    // Reference with the same mask.
    af::array Q_ref = Q, K_ref = K, V_ref = V, dO_ref = dO;
    af::array f_o = forward[0].GetSemanticArray(), g_q = grads[0].GetSemanticArray();
    af::array g_k = grads[1].GetSemanticArray(), g_v = grads[2].GetSemanticArray();
    ReferenceBackend reference;
    if (g_reference_on_cpu) {
        for (af::array* a : {&Q_ref, &K_ref, &V_ref, &dO_ref, &f_o, &g_q, &g_k, &g_v}) *a = reference.Move(*a);
        reference.Enter({&Q_ref, &K_ref, &V_ref, &dO_ref, &f_o, &g_q, &g_k, &g_v});
    }
    double kept_fraction = 0.0;
    const af::array mask = DropoutMask(c.batch, c.heads, c.sq, c.sk, seed, p, kept_fraction);
    const int groups = c.heads / c.kv_heads;
    af::array qh = af::reorder(Q_ref, 1, 0, 2, 3), kh = af::reorder(K_ref, 1, 0, 2, 3), vh = af::reorder(V_ref, 1, 0, 2, 3);
    const af::array goh = af::reorder(dO_ref, 1, 0, 2, 3);
    if (groups > 1) {
        af::array idx = af::floor(af::range(af::dim4(c.heads)) / groups).as(s32);
        kh = af::lookup(kh, idx, 3);
        vh = af::lookup(vh, idx, 3);
    }
    af::array scores = af::matmul(qh, kh, AF_MAT_NONE, AF_MAT_TRANS) * request.softmax_scale;
    const af::dim4 grid(c.sq, c.sk);
    if (c.causal) {
        const af::array hidden = af::range(grid, 1, f32) > af::range(grid, 0, f32);
        scores = af::select(af::tile(hidden, af::dim4(1, 1, c.batch, c.heads)), -INFINITY, scores);
    }
    const af::array e = af::exp(scores - af::tile(af::max(scores, 1), af::dim4(1, c.sk)));
    const af::array prob = e / af::tile(af::sum(e, 1), af::dim4(1, c.sk));
    const af::array dropped = prob * mask;
    const af::array o_ref = af::matmul(dropped, vh);                                  // [Sq, D, B, H]
    const af::array delta = af::sum(o_ref * goh, 1);                                  // [Sq, 1, B, H]
    const af::array dp = af::matmul(goh, vh, AF_MAT_NONE, AF_MAT_TRANS) * mask;
    const af::array ds = prob * (dp - af::tile(delta, af::dim4(1, c.sk))) * request.softmax_scale;
    af::array dq = af::matmul(ds, kh), dk = af::matmul(ds, qh, AF_MAT_TRANS), dv = af::matmul(dropped, goh, AF_MAT_TRANS);
    if (groups > 1) {
        dk = af::moddims(af::sum(af::moddims(dk, af::dim4(c.sk * c.head_dim * c.batch, groups, c.kv_heads)), 1),
                         af::dim4(c.sk, c.head_dim, c.batch, c.kv_heads));
        dv = af::moddims(af::sum(af::moddims(dv, af::dim4(c.sk * c.head_dim * c.batch, groups, c.kv_heads)), 1),
                         af::dim4(c.sk, c.head_dim, c.batch, c.kv_heads));
    }
    const float eo = af::max<float>(af::abs(f_o - af::moddims(af::reorder(o_ref, 1, 0, 2, 3), f_o.dims())));
    const float eq = af::max<float>(af::abs(g_q - af::moddims(af::reorder(dq, 1, 0, 2, 3), g_q.dims())));
    const float ek = af::max<float>(af::abs(g_k - af::moddims(af::reorder(dk, 1, 0, 2, 3), g_k.dims())));
    const float ev = af::max<float>(af::abs(g_v - af::moddims(af::reorder(dv, 1, 0, 2, 3), g_v.dims())));
    INFO(c.label << " p=" << p << ": kept " << kept_fraction << ", errors O " << eo << " dQ " << eq << " dK " << ek
                 << " dV " << ev);
    CHECK(std::abs(kept_fraction - (1.0 - p)) < 0.02);
    CHECK(eo < 5e-5f);
    CHECK(eq < 1e-4f);
    CHECK(ek < 1e-4f);
    CHECK(ev < 1e-4f);
}

void RunDropoutCasesOn(af::Backend backend, int device) {
    BackendGuard guard;
    guard.previous = af::getActiveBackend();
    guard.previous_device = af::getDevice();
    af::setBackend(backend);
    af::setDevice(device);
    guard.active = true;
    cyxwiz::NeuralOpRequest probe;
    probe.target = cyxwiz::CaptureCurrentNeuralDeviceTarget();
    if (cyxwiz::NeuralProviderRegistry::Instance().ListServing(probe.target).empty() || !ActiveDeviceServed()) {
        WARN("no provider serves this device; attention dropout not exercised");
        return;
    }
    const AttentionCase cases[] = {
        {"dropout causal d32", 2, 2, 2, 70, 70, 32, 0, true, 0, 0.0f, false},
        {"dropout gqa bidirectional d16", 1, 4, 2, 45, 60, 16, 0, false, 0, 0.0f, false},
    };
    for (const auto& c : cases) {
        RunAttentionDropout(c, 0.0f, 7ull);
        RunAttentionDropout(c, 0.1f, 1234567ull);
        RunAttentionDropout(c, 0.5f, 42ull);
    }
}

}  // namespace

TEST_CASE("Fused attention dropout matches a reference with the same mask",
          "[neural_provider][device_resident][attention][dropout]") {
    if (!SwitchAllows(AF_BACKEND_CUDA)) {
        WARN("the test device switch hides CUDA (" << SwitchName() << "); CUDA attention dropout not exercised");
    } else {
        try {
            af::setBackend(AF_BACKEND_CUDA);
            RunDropoutCasesOn(AF_BACKEND_CUDA, 0);
        } catch (const af::exception&) {
            WARN("ArrayFire CUDA backend not available");
        }
    }
    int count = 0;
    if (!SwitchAllows(AF_BACKEND_OPENCL)) {
        WARN("the test device switch hides OpenCL (" << SwitchName() << "); OpenCL attention dropout not exercised");
    } else {
        try {
            af::setBackend(AF_BACKEND_OPENCL);
            count = af::getDeviceCount();
        } catch (const af::exception&) {
        }
    }
    for (int device = 0; device < count; ++device) RunDropoutCasesOn(AF_BACKEND_OPENCL, device);
    af::setBackend(AF_BACKEND_CPU);
}

TEST_CASE("Attention layers with dropout train through the fused kernels",
          "[neural_provider][device_resident][attention][dropout]") {
    SkipUnlessSwitchAllows(AF_BACKEND_CUDA);
    try {
        af::setBackend(AF_BACKEND_CUDA);
    } catch (const af::exception&) {
        WARN("ArrayFire CUDA backend not available");
        return;
    }
    if (!ActiveDeviceServed()) {
        WARN("no CUDA provider; layer dropout path not exercised");
        af::setBackend(AF_BACKEND_CPU);
        return;
    }
    cyxwiz::MultiHeadAttentionLayer layer(32, 4, 0.25f, true);
    layer.DeclareStandardMask(true, 0);
    const cyxwiz::Tensor input = cyxwiz::Tensor::FromSemanticArray(af::randu(2, 40, 32) - 0.5f, {2, 40, 32});
    const cyxwiz::Tensor mask = cyxwiz::TransformerDecoderLayer::GenerateCausalMask(40);
    layer.SetTraining(false);
    const af::array eval_out = layer.Forward(input, input, input, &mask).GetSemanticArray();
    CHECK(layer.LastForwardUsedFusedAttention());
    layer.SetTraining(true);
    const af::array train_out = layer.Forward(input, input, input, &mask).GetSemanticArray();
    CHECK(layer.LastForwardUsedFusedAttention());
    CHECK(af::max<float>(af::abs(train_out - eval_out)) > 1e-3f);  // dropout was applied
    const cyxwiz::Tensor grad = layer.Backward(cyxwiz::Tensor::FromSemanticArray(af::constant(0.01f, 2, 40, 32), {2, 40, 32}));
    CHECK(af::allTrue<bool>(af::isNaN(grad.GetSemanticArray()) == 0));
    const auto params = layer.GetParameters();
    CHECK(af::sum<float>(af::abs(params.at("grad_W_q").GetSemanticArray())) > 0.0f);
    af::setBackend(AF_BACKEND_CPU);
}

// oneAPI tenant. Selecting an unqualified oneAPI device can crash inside
// ArrayFire itself (older iGPU drivers), so the device is opt-in:
// CYXWIZ_ONEAPI_TEST_DEVICE=<ArrayFire oneAPI device index>.
TEST_CASE("Fused attention matches the materialized reference on oneAPI",
          "[neural_provider][device_resident][attention][oneapi]") {
    SkipUnlessSwitchAllows(AF_BACKEND_ONEAPI);
    const char* chosen = std::getenv("CYXWIZ_ONEAPI_TEST_DEVICE");
    if (!chosen || !*chosen) {
        WARN("CYXWIZ_ONEAPI_TEST_DEVICE is not set; oneAPI tenant not exercised");
        return;
    }
    const int device = std::atoi(chosen);
    BackendGuard guard;
    try {
        guard.previous = af::getActiveBackend();
        guard.previous_device = af::getDevice();
        af::setBackend(AF_BACKEND_ONEAPI);
        af::setDevice(device);
        guard.active = true;
    } catch (...) {
        WARN("ArrayFire oneAPI backend or device " << device << " not available; oneAPI tenant not exercised");
        return;
    }
    INFO("oneAPI device " << device << ": " << af::infoString());
    cyxwiz::NeuralOpRequest probe;
    probe.target = cyxwiz::CaptureCurrentNeuralDeviceTarget();
    if (cyxwiz::NeuralProviderRegistry::Instance().ListServing(probe.target).empty()) {
        WARN("no oneAPI provider (kernel library not built); oneAPI tenant not exercised");
        return;
    }
    RunProbe(AF_BACKEND_ONEAPI, device, "oneapi");
    REQUIRE(ActiveDeviceServed());
#ifdef CYXWIZ_HAS_ONEAPI_DNN_PROVIDER
    // The cases, the dropout cases and the layer below are all under the
    // provider's attention floor: parity of the kernels, at any size
    const OneapiAttentionFloorOverride no_floor(0);
#endif
    struct ReferenceOnCpu {
        ReferenceOnCpu() { g_reference_on_cpu = true; }
        ~ReferenceOnCpu() { g_reference_on_cpu = false; }
    } reference_on_cpu;
    const AttentionCase cases[] = {
        {"causal d64", 2, 4, 4, 100, 100, 64, 0, true, 0, 0.0f, false},
        {"bidirectional d32", 2, 2, 2, 70, 90, 32, 0, false, 0, 0.0f, false},
        {"gqa 4q/2kv", 2, 4, 2, 65, 65, 32, 0, true, 0, 0.0f, false},
        {"mqa 4q/1kv d16", 1, 4, 1, 40, 40, 16, 0, true, 0, 0.0f, false},
        {"sliding window 17 + softcap", 2, 2, 2, 130, 130, 32, 0, true, 17, 3.0f, false},
        {"alibi + kv-cache step", 2, 4, 2, 1, 101, 32, 100, true, 0, 0.0f, true},
        {"kv-cache prefill chunk (offset 64)", 1, 2, 2, 7, 71, 64, 64, true, 9, 2.0f, false},
        {"head_dim 128", 1, 2, 2, 33, 33, 128, 0, true, 0, 0.0f, false},
        {"head_dim 8", 3, 2, 2, 257, 257, 8, 0, true, 0, 0.0f, false},
        {"head_dim 48 (bucket 64)", 1, 2, 2, 50, 50, 48, 0, true, 0, 0.0f, false},
        {"alibi", 2, 4, 4, 60, 60, 32, 0, true, 0, 0.0f, true},
        {"alibi + gqa", 2, 4, 2, 60, 60, 32, 0, true, 0, 0.0f, true},
        {"kv-cache step, gqa, no alibi", 2, 4, 2, 1, 101, 32, 100, true, 0, 0.0f, false},
        {"kv-cache step, alibi, mha", 2, 4, 4, 1, 101, 32, 100, true, 0, 0.0f, true},
    };
    for (const auto& c : cases) RunAttentionForward(c);
    for (const auto& c : cases) RunAttentionBackward(c);
    RunDropoutCasesOn(AF_BACKEND_ONEAPI, device);

    // The attention layer takes the fused path on this device too.
    cyxwiz::MultiHeadAttentionLayer layer(32, 4, 0.0f, true);
    layer.DeclareStandardMask(true, 0);
    const cyxwiz::Tensor input = cyxwiz::Tensor::FromSemanticArray(af::randu(2, 40, 32) - 0.5f, {2, 40, 32});
    const cyxwiz::Tensor mask = cyxwiz::TransformerDecoderLayer::GenerateCausalMask(40);
    layer.SetTraining(true);
    const af::array out = layer.Forward(input, input, input, &mask).GetSemanticArray();
    CHECK(layer.LastForwardUsedFusedAttention());
    const cyxwiz::Tensor grad =
        layer.Backward(cyxwiz::Tensor::FromSemanticArray(af::constant(0.01f, 2, 40, 32), {2, 40, 32}));
    CHECK(af::allTrue<bool>(af::isNaN(grad.GetSemanticArray()) == 0));
    CHECK(af::allTrue<bool>(af::isNaN(out) == 0));
}

// The oneAPI provider's attention floor on the real device: a 256-token
// request stays on ArrayFire, with the floor's reason; a 1,024-token one is
// the provider's (also the registry of record's reference for oneAPI). Opt-in
// device, as above.
TEST_CASE("The oneAPI provider declines attention under its floor on the device",
          "[neural_provider][device_resident][attention][oneapi]") {
    SkipUnlessSwitchAllows(AF_BACKEND_ONEAPI);
    const char* chosen = std::getenv("CYXWIZ_ONEAPI_TEST_DEVICE");
    if (!chosen || !*chosen) {
        WARN("CYXWIZ_ONEAPI_TEST_DEVICE is not set; oneAPI attention floor not exercised");
        return;
    }
    const int device = std::atoi(chosen);
    BackendGuard guard;
    try {
        guard.previous = af::getActiveBackend();
        guard.previous_device = af::getDevice();
        af::setBackend(AF_BACKEND_ONEAPI);
        af::setDevice(device);
        guard.active = true;
    } catch (...) {
        WARN("ArrayFire oneAPI backend or device " << device << " not available; oneAPI attention floor not exercised");
        return;
    }
    INFO("oneAPI device " << device << ": " << af::infoString());
    cyxwiz::NeuralOpRequest request;
    request.target = cyxwiz::CaptureCurrentNeuralDeviceTarget();
    const auto serving = cyxwiz::NeuralProviderRegistry::Instance().ListServing(request.target);
    if (serving.empty()) {
        WARN("no oneAPI provider (kernel library not built); oneAPI attention floor not exercised");
        return;
    }
    REQUIRE(std::string(serving.front()->ProviderId()) == "cyxwiz.oneapi-sycl-attention");
#ifdef CYXWIZ_HAS_ONEAPI_DNN_PROVIDER
    REQUIRE(cyxwiz::OneapiProviderAttentionFloorScores() == 1024u * 1024u);
#endif
    request.device_resident = true;
    request.batch = 4;
    request.heads = 8;
    request.kv_heads = 8;
    request.head_dim = 32;
    request.causal = true;
    request.training = true;
    request.softmax_scale = 1.0f / std::sqrt(32.0f);
    for (const cyxwiz::NeuralOp op : {cyxwiz::NeuralOp::AttentionForward, cyxwiz::NeuralOp::AttentionBackward}) {
        request.op = op;
        INFO(cyxwiz::NeuralOpName(op));
        request.seq = request.kv_seq = 256;
        const cyxwiz::NeuralCapability below = serving.front()->QueryCapability(request);
        INFO("256 tokens: " << below.detail);
        CHECK_FALSE(below.supported);
        CHECK(below.reason == cyxwiz::BackendFallbackReason::OneapiProviderBelowRetentionFloor);
        CHECK(below.detail.find("below the oneAPI provider's floor") != std::string::npos);
        CHECK(cyxwiz::NeuralProviderRegistry::Instance().FindSupporting(request) == nullptr);
        // Called anyway, it refuses before touching any buffer
        cyxwiz::NeuralDeviceOpBuffers no_buffers;
        const cyxwiz::NeuralOpStatus refused = serving.front()->ExecuteDevice(request, no_buffers);
        CHECK_FALSE(refused.ok);
        CHECK(refused.reason == cyxwiz::BackendFallbackReason::OneapiProviderBelowRetentionFloor);

        request.seq = request.kv_seq = 1024;
        const cyxwiz::NeuralCapability at = serving.front()->QueryCapability(request);
        INFO("1,024 tokens: " << at.detail);
        CHECK(at.supported);
        CHECK(cyxwiz::NeuralProviderRegistry::Instance().FindSupporting(request) == serving.front());
    }
}

namespace {

// CartPole's policy and value networks (4-64-64-2, 4-64-64-1, tanh), or two
// 17-256-256-6 networks, at `rows` rows: one small-network call on two networks
cyxwiz::NeuralOpRequest PairRequest(cyxwiz::NeuralOp op, size_t rows, bool wide) {
    cyxwiz::NeuralOpRequest r;
    r.op = op;
    r.target = cyxwiz::CaptureCurrentNeuralDeviceTarget();
    r.device_resident = true;
    r.dtype = cyxwiz::DataType::Float32;
    r.batch = rows;
    r.training = op == cyxwiz::NeuralOp::MlpBackward;
    const size_t in = wide ? 17 : 4, hidden = wide ? 256 : 64;
    r.mlp_networks = 2;
    r.mlp_layers = r.mlp2_layers = 3;
    const size_t a[] = {in, hidden, hidden, wide ? size_t{6} : size_t{2}};
    const size_t b[] = {in, hidden, hidden, wide ? size_t{6} : size_t{1}};
    for (size_t l = 0; l < 4; ++l) {
        r.mlp_widths[l] = a[l];
        r.mlp2_widths[l] = b[l];
    }
    r.mlp_activations[0] = r.mlp_activations[1] = cyxwiz::NeuralActivation::Tanh;
    r.mlp2_activations[0] = r.mlp2_activations[1] = cyxwiz::NeuralActivation::Tanh;
    return r;
}

}  // namespace

TEST_CASE("The OpenCL provider declines small-network calls above its ceiling on the device",
          "[neural_provider][device_resident][mlp][opencl]") {
    SkipUnlessSwitchAllows(AF_BACKEND_OPENCL);
    BackendGuard guard;
    try {
        guard.previous = af::getActiveBackend();
        guard.previous_device = af::getDevice();
        af::setBackend(AF_BACKEND_OPENCL);
        af::setDevice(0);
        guard.active = true;
    } catch (...) {
        WARN("ArrayFire OpenCL backend not available; the small-network ceiling not exercised");
        return;
    }
    const auto serving = cyxwiz::NeuralProviderRegistry::Instance().ListServing(cyxwiz::CaptureCurrentNeuralDeviceTarget());
    if (serving.empty()) {
        WARN("no OpenCL provider serves device 0; the small-network ceiling not exercised");
        return;
    }
    REQUIRE(std::string(serving.front()->ProviderId()) == "cyxwiz.opencl-cell");
#ifdef CYXWIZ_HAS_OPENCL_DNN_PROVIDER
    REQUIRE(cyxwiz::OpenclProviderMlpCeilingWork() == 5000000u);
#endif
    auto& registry = cyxwiz::NeuralProviderRegistry::Instance();
    for (const cyxwiz::NeuralOp op : {cyxwiz::NeuralOp::MlpForward, cyxwiz::NeuralOp::MlpBackward}) {
        INFO(cyxwiz::NeuralOpName(op));
        // CartPole's minibatch (2,277,376 rows x weights): taken
        const auto under = PairRequest(op, 256, false);
        const cyxwiz::NeuralCapability taken = serving.front()->QueryCapability(under);
        INFO("256 rows: " << taken.detail);
        if (!taken.supported && taken.reason == cyxwiz::BackendFallbackReason::OpenclProviderUnsupportedContract) {
            WARN("device 0 is not a GPU the provider serves; the small-network ceiling not exercised");
            return;
        }
        CHECK(taken.supported);
        CHECK(registry.FindSupporting(under) == serving.front());
        // Two 17-256-256-6 networks at 256 rows (36,569,088): declined, and the
        // registry routes it to ArrayFire
        const auto over = PairRequest(op, 256, true);
        const cyxwiz::NeuralCapability declined = serving.front()->QueryCapability(over);
        INFO("17-256-256-6 x256: " << declined.detail);
        CHECK_FALSE(declined.supported);
        CHECK(declined.reason == cyxwiz::BackendFallbackReason::OpenclProviderAboveRetentionCeiling);
        CHECK(declined.detail.find("this call is 36,569,088 rows x weights; above 5,000,000") != std::string::npos);
        CHECK(registry.FindSupporting(over) == nullptr);
        // Called anyway, it refuses before touching any buffer
        cyxwiz::NeuralDeviceOpBuffers no_buffers;
        const cyxwiz::NeuralOpStatus refused = serving.front()->ExecuteDevice(over, no_buffers);
        CHECK_FALSE(refused.ok);
        CHECK(refused.reason == cyxwiz::BackendFallbackReason::OpenclProviderAboveRetentionCeiling);
#ifdef CYXWIZ_HAS_OPENCL_DNN_PROVIDER
        // A policy knob, not a contract limit: lifted (test hook), the same call
        // is taken, and the ceiling comes back on scope exit
        {
            const OpenclMlpCeilingOverride no_ceiling(0);
            CHECK(serving.front()->QueryCapability(over).supported);
            CHECK(registry.FindSupporting(over) == serving.front());
        }
        CHECK_FALSE(serving.front()->QueryCapability(over).supported);
#endif
    }
}

TEST_CASE("Device-resident requests fail closed without a serving provider",
          "[neural_provider][device_resident]") {
    cyxwiz::NeuralOpRequest request;
    request.op = cyxwiz::NeuralOp::AttentionForward;
    request.target = cyxwiz::CaptureCurrentNeuralDeviceTarget();
    request.device_resident = true;
    for (const auto& provider : cyxwiz::NeuralProviderRegistry::Instance().List()) {
        const auto capability = provider->QueryCapability(request);
        // Backward and the OpenCL tenant are not implemented yet; the CUDA
        // tenant accepts only complete forward requests.
        CHECK_FALSE(capability.supported);
    }
    CHECK(std::string(cyxwiz::NeuralOpName(cyxwiz::NeuralOp::DeviceProbe)) == "device_probe");
}

// Padded keys on oneAPI (TOFIX242 2.5h, review amendment): its kernel takes no
// key lengths until it is verified on a oneAPI device, so the provider
// declines such requests and the layer runs ArrayFire's masked path. The
// capability is answered without a device.
TEST_CASE("The oneAPI attention kernel declines padded keys",
          "[neural_provider][device_resident][attention][oneapi]") {
    const cyxwiz::NeuralDeviceTarget target{cyxwiz::DeviceType::ONEAPI, 0};
    const auto serving = cyxwiz::NeuralProviderRegistry::Instance().ListServing(target);
    if (serving.empty()) {
        WARN("no oneAPI provider registered (kernel library not built); not exercised");
        return;
    }
#ifdef CYXWIZ_HAS_ONEAPI_DNN_PROVIDER
    // The shapes below are under the provider's attention floor
    const OneapiAttentionFloorOverride no_floor(0);
#endif
    cyxwiz::AttentionProviderShape shape;
    shape.batch = 2;
    shape.seq = shape.kv_seq = 8;
    shape.heads = shape.kv_heads = 2;
    shape.head_dim = 4;
    shape.softmax_scale = 0.5f;
    for (const auto op : {cyxwiz::NeuralOp::AttentionForward, cyxwiz::NeuralOp::AttentionBackward}) {
        const cyxwiz::NeuralOpRequest plain = cyxwiz::AttentionProviderRequest(op, target, shape);
        CHECK(serving.front()->QueryCapability(plain).supported);
        shape.key_lengths = true;
        const cyxwiz::NeuralOpRequest padded = cyxwiz::AttentionProviderRequest(op, target, shape);
        shape.key_lengths = false;
        const auto capability = serving.front()->QueryCapability(padded);
        CHECK_FALSE(capability.supported);
        CHECK(capability.detail.find("key lengths") != std::string::npos);
    }
}

// What one device-resident provider call costs beside one ArrayFire op on the
// same device, at the sizes reinforcement learning uses (8 values). A fused
// kernel only pays off where a provider call costs less than the ArrayFire
// ops it replaces. A measurement, hidden from ordinary runs:
//   cyxwiz-tests "[dispatch_cost]"   (with CYXWIZ_TEST_ARRAYFIRE_BACKEND=cuda
//   or opencl: the test device switch picks the device family)
TEST_CASE("One provider call beside one ArrayFire op at small sizes", "[.][dispatch_cost]") {
    struct Route {
        af::Backend backend;
        const char* name;
    };
    for (const Route route : {Route{AF_BACKEND_CUDA, "cuda"}, Route{AF_BACKEND_OPENCL, "opencl"}}) {
        if (!SwitchAllows(route.backend)) continue;  // the test device switch picks the family
        BackendGuard guard;
        try {
            guard.previous = af::getActiveBackend();
            guard.previous_device = af::getDevice();
            af::setBackend(route.backend);
            af::setDevice(0);
            guard.active = true;
        } catch (...) {
            WARN(route.name << ": ArrayFire backend not available in this process; not measured");
            continue;
        }
        if (!ActiveDeviceServed()) {
            WARN(route.name << ": no provider runs device-resident work on device 0; not measured");
            continue;
        }
        for (const size_t elements : {size_t{8}, size_t{1024}}) {
            cyxwiz::NeuralOpRequest request;
            request.op = cyxwiz::NeuralOp::DeviceProbe;
            request.target = cyxwiz::CaptureCurrentNeuralDeviceTarget();
            request.device_resident = true;
            request.elements = elements;
            auto provider = cyxwiz::NeuralProviderRegistry::Instance().FindSupporting(request);
            REQUIRE(provider);
            const af::array values = af::randu(static_cast<dim_t>(elements)) - 0.5f;
            values.eval();
            const cyxwiz::Tensor input = cyxwiz::Tensor::FromSemanticArray(values, {elements});

            bool provider_ok = true;
            const auto provider_calls = [&](int count) {
                std::vector<cyxwiz::Tensor> outputs;
                for (int i = 0; i < count && provider_ok; ++i) {
                    outputs.clear();
                    provider_ok =
                        cyxwiz::ExecuteNeuralOpOnDevice(*provider, request, {&input}, {{elements}}, outputs).ok;
                }
                af::sync();
            };
            const auto arrayfire_ops = [&](int count) {
                for (int i = 0; i < count; ++i) {
                    const af::array doubled = 2.0f * values;
                    doubled.eval();
                }
                af::sync();
            };
            const auto microseconds_each = [](const auto& run, int count) {
                const auto start = std::chrono::steady_clock::now();
                run(count);
                const std::chrono::duration<double, std::micro> spent = std::chrono::steady_clock::now() - start;
                return spent.count() / count;
            };
            // The first calls compile the kernels
            provider_calls(200);
            arrayfire_ops(200);
            const int calls = 10000;
            const double provider_us = microseconds_each(provider_calls, calls);
            const double arrayfire_us = microseconds_each(arrayfire_ops, calls);
            REQUIRE(provider_ok);
            char line[200];
            std::snprintf(line, sizeof(line),
                          "%s, %zu values, %d calls each: one provider call %.1f us, one ArrayFire op %.1f us", route.name,
                          elements, calls, provider_us, arrayfire_us);
            WARN(line);
        }
    }
}

// The PPO measurements below, hidden from ordinary runs:
//   cyxwiz-tests "[gae_cost]", "[ppo_sample_cost]", "[ppo_loss_cost]",
//   "[adam_cost]", "[mlp_cost]"
// (with CYXWIZ_TEST_ARRAYFIRE_BACKEND=cuda or opencl: the test device switch
// picks the device family). Each runs an operation through its public entry point as a
// trainer calls it, on the device's provider and on ArrayFire (providers
// turned off), compares the results first and then times both.
namespace {

// `measure(route name)` on each GPU route CYXWIZ_TEST_ARRAYFIRE_BACKEND
// allows whose device 0 a provider serves, with ArrayFire on that device
template <typename F>
void ForEachMeasuredRoute(F measure) {
    struct Route {
        af::Backend backend;
        const char* name;
    };
    for (const Route route : {Route{AF_BACKEND_CUDA, "cuda"}, Route{AF_BACKEND_OPENCL, "opencl"}}) {
        if (!SwitchAllows(route.backend)) continue;  // the test device switch picks the family
        BackendGuard guard;
        try {
            guard.previous = af::getActiveBackend();
            guard.previous_device = af::getDevice();
            af::setBackend(route.backend);
            af::setDevice(0);
            guard.active = true;
        } catch (...) {
            WARN(route.name << ": ArrayFire backend not available in this process; not measured");
            continue;
        }
        if (!ActiveDeviceServed()) {
            WARN(route.name << ": no provider runs device-resident work on device 0; not measured");
            continue;
        }
        measure(std::string(route.name));
    }
}

// `request` (its PPO fields set) has a provider on the active device
bool ProviderTakes(cyxwiz::NeuralOpRequest request) {
    request.target = cyxwiz::CaptureCurrentNeuralDeviceTarget();
    request.device_resident = true;
    return cyxwiz::NeuralProviderRegistry::Instance().FindSupporting(request) != nullptr;
}

template <typename F>
void OnArrayFire(const F& run) {
    cyxwiz::SetNeuralProvidersDisabledForTesting(true);
    run();
    cyxwiz::SetNeuralProvidersDisabledForTesting(false);
}

// The time of one `call` in milliseconds, and the calls timed: warmed up,
// repeated for about two seconds (at least ten calls), the queue finished
// every ten calls and at the end. On ArrayFire unless `provider`.
template <typename F>
std::pair<double, int> MillisecondsEach(const F& call, bool provider, double budget_ms = 2000.0) {
    const auto timed = [&]() {
        for (int i = 0; i < 3; ++i) call();
        af::sync();
        int calls = 0;
        const auto start = std::chrono::steady_clock::now();
        std::chrono::duration<double, std::milli> spent{};
        do {
            call();
            ++calls;
            if (calls % 10 == 0) {
                af::sync();
                spent = std::chrono::steady_clock::now() - start;
            }
        } while (calls < 10 || spent.count() < budget_ms);
        af::sync();
        spent = std::chrono::steady_clock::now() - start;
        return std::make_pair(spent.count() / calls, calls);
    };
    std::pair<double, int> result;
    if (provider) {
        result = timed();
    } else {
        OnArrayFire([&]() { result = timed(); });
    }
    return result;
}

void ReportCost(const std::string& route, const std::string& shape, const std::pair<double, int>& provider,
                const std::pair<double, int>& arrayfire, const std::string& compared) {
    char line[320];
    std::snprintf(line, sizeof(line),
                  "%s, %s: provider %.3f ms per call (%d calls), ArrayFire %.3f ms per call (%d calls), %.1fx; %s",
                  route.c_str(), shape.c_str(), provider.first, provider.second, arrayfire.first, arrayfire.second,
                  arrayfire.first / provider.first, compared.c_str());
    WARN(line);
}

// Normal values from the host's generator: the same on every route
cyxwiz::Tensor HostNormal(const std::vector<size_t>& shape, unsigned seed, float scale, float offset = 0.0f) {
    size_t n = 1;
    for (const size_t d : shape) n *= d;
    std::vector<float> v(n);
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(offset, scale);
    for (float& f : v) f = dist(rng);
    return cyxwiz::Tensor(shape, v.data(), cyxwiz::DataType::Float32);
}

std::vector<float> HostValues(const cyxwiz::Tensor& t) {
    const float* d = t.ReadData<float>();
    return std::vector<float>(d, d + t.NumElements());
}

// The largest difference of `got` from `want`, relative to want's largest value
double RelativeDifference(const std::vector<float>& got, const std::vector<float>& want) {
    if (got.size() != want.size()) return 1e30;
    double d = 0.0, scale = 1e-6;
    for (size_t i = 0; i < got.size(); ++i) {
        d = std::max(d, static_cast<double>(std::fabs(got[i] - want[i])));
        scale = std::max(scale, static_cast<double>(std::fabs(want[i])));
    }
    return d / scale;
}

}  // namespace

// PPO's advantages (GAE): the registry of record's reference shape (256 steps
// of 8 copies) and a larger one
TEST_CASE("PPO's advantages on a provider beside ArrayFire", "[.][gae_cost]") {
    ForEachMeasuredRoute([](const std::string& route) {
        struct Shape {
            size_t steps, copies;
        };
        for (const Shape shape : {Shape{256, 8}, Shape{2048, 64}}) {
            cyxwiz::NeuralOpRequest request;
            request.op = cyxwiz::NeuralOp::PpoGae;
            request.batch = shape.copies;
            request.ppo_steps = shape.steps;
            if (!ProviderTakes(request)) {
                WARN(route << ": no provider runs PPO's advantages here; not measured");
                break;
            }
            const std::vector<size_t> dims{shape.steps, shape.copies};
            const auto tensor = [&dims](const af::array& values) {
                values.eval();
                return cyxwiz::Tensor::FromSemanticArray(values, dims);
            };
            const dim_t steps = static_cast<dim_t>(shape.steps), copies = static_cast<dim_t>(shape.copies);
            const cyxwiz::Tensor rewards = tensor(af::randn(steps, copies));
            const cyxwiz::Tensor values = tensor(af::randn(steps, copies));
            const cyxwiz::Tensor dones = tensor((af::randu(steps, copies) < 1.0f / 7.0f).as(f32));
            const af::array last_array = af::randn(copies);
            last_array.eval();
            const cyxwiz::Tensor last = cyxwiz::Tensor::FromSemanticArray(last_array, {shape.copies});
            cyxwiz::Tensor advantages, returns;
            const auto call = [&]() {
                cyxwiz::rl::ComputeGae(rewards, values, dones, last, 0.99f, 0.95f, advantages, returns);
                advantages.GetSemanticArray().eval();
                returns.GetSemanticArray().eval();
            };

            // The same results first: the provider's, then ArrayFire's
            const auto before = cyxwiz::rl::PpoProviderCountsForTesting();
            call();
            const auto after = cyxwiz::rl::PpoProviderCountsForTesting();
            REQUIRE(after.ran - before.ran == 1);
            REQUIRE(after.failed == before.failed);
            const af::array device_advantages = advantages.GetSemanticArray().copy();
            const af::array device_returns = returns.GetSemanticArray().copy();
            OnArrayFire(call);
            const auto relative = [](const af::array& got, const af::array& reference) {
                const float scale = std::max(1e-6f, af::max<float>(af::abs(reference)));
                return af::max<float>(af::abs(got - reference)) / scale;
            };
            const float difference = std::max(relative(device_advantages, advantages.GetSemanticArray()),
                                              relative(device_returns, returns.GetSemanticArray()));
            INFO(route << " " << shape.steps << " steps x " << shape.copies << " copies: differs by " << difference);
            CHECK(difference < 1e-5f);

            char compared[64];
            std::snprintf(compared, sizeof(compared), "results differ by %.2g", difference);
            ReportCost(route, std::to_string(shape.steps) + " steps x " + std::to_string(shape.copies) + " copies",
                       MillisecondsEach(call, true), MillisecondsEach(call, false), compared);
        }
    });
}

// PPO's rollout step (sampling) at a trainer's shapes: CartPole's (8 copies,
// 2 choices) and a continuous one (64 rows, 6 actions). The provider draws
// from its own generator, which ArrayFire's sampling does not reproduce, so
// what is compared is what can be: the values passed through, and the
// log-probabilities of the provider's draws against ArrayFire's of the same
// actions. A call is timed as a trainer makes it, with its host read. Where
// both routes run, their draws for the same seed are compared too.
TEST_CASE("PPO's sampling on a provider beside ArrayFire", "[.][ppo_sample_cost]") {
    struct Shape {
        size_t rows, width;
        bool discrete;
    };
    const Shape shapes[] = {{8, 2, true}, {64, 6, false}};
    std::vector<std::vector<std::vector<float>>> draws(std::size(shapes));  // per shape, per route
    ForEachMeasuredRoute([&](const std::string& route) {
        for (size_t s = 0; s < std::size(shapes); ++s) {
            const Shape shape = shapes[s];
            const std::string name = std::to_string(shape.rows) + " rows x " + std::to_string(shape.width) +
                                     (shape.discrete ? " choices" : " actions");
            cyxwiz::NeuralOpRequest request;
            request.op = cyxwiz::NeuralOp::PpoSample;
            request.batch = shape.rows;
            request.ppo_width = shape.width;
            request.ppo_discrete = shape.discrete;
            if (!ProviderTakes(request)) {
                WARN(route << ": no provider runs PPO's sampling at " << name << "; not measured");
                continue;
            }
            const cyxwiz::Tensor head = HostNormal({shape.rows, shape.width}, 1, 1.0f);
            const cyxwiz::Tensor value = HostNormal({shape.rows, 1}, 2, 1.0f);
            const cyxwiz::Tensor log_std =
                shape.discrete ? cyxwiz::Tensor() : HostNormal({shape.width}, 3, 0.3f, -0.5f);
            uint64_t seed = 77;
            std::vector<float> packed;
            const auto call = [&]() {
                packed = HostValues(cyxwiz::rl::PpoSampleStep(head, value, log_std, shape.discrete, seed));
            };

            const auto before = cyxwiz::rl::PpoProviderCountsForTesting();
            call();
            const auto after = cyxwiz::rl::PpoProviderCountsForTesting();
            REQUIRE(after.ran - before.ran == 1);
            REQUIRE(after.failed == before.failed);
            const size_t rows = shape.rows, act = shape.discrete ? 1 : shape.width;
            REQUIRE(packed.size() == rows * (2 + act));
            draws[s].push_back(packed);
            const auto at = [&packed](size_t offset) { return packed.begin() + static_cast<std::ptrdiff_t>(offset); };
            const std::vector<float> values(at(0), at(rows)), log_prob(at(rows), at(2 * rows));
            const std::vector<float> actions(at(2 * rows), packed.end());
            CHECK(values == HostValues(value));
            std::vector<float> reference;
            OnArrayFire([&]() {
                const cyxwiz::Tensor drawn = shape.discrete
                                                 ? cyxwiz::Tensor({rows}, actions.data(), cyxwiz::DataType::Float32)
                                                 : cyxwiz::Tensor({rows, act}, actions.data(), cyxwiz::DataType::Float32);
                reference = HostValues(shape.discrete ? cyxwiz::rl::CategoricalLogProb(head, drawn)
                                                      : cyxwiz::rl::GaussianLogProb(head, log_std, drawn));
            });
            const double difference = RelativeDifference(log_prob, reference);
            INFO(route << " " << name << ": the draws' log-probabilities differ by " << difference);
            CHECK(difference < 1e-5);

            // A new seed per call, as a trainer's steps
            const auto timed_call = [&]() {
                ++seed;
                call();
            };
            char compared[96];
            std::snprintf(compared, sizeof(compared), "the draws' log-probabilities differ by %.2g", difference);
            ReportCost(route, name, MillisecondsEach(timed_call, true), MillisecondsEach(timed_call, false), compared);
        }
    });
    for (size_t s = 0; s < std::size(shapes); ++s) {
        if (draws[s].size() != 2) continue;
        const auto& cuda = draws[s][0];
        const auto& opencl = draws[s][1];
        size_t different = 0;
        for (size_t i = 0; i < cuda.size(); ++i) different += cuda[i] != opencl[i] ? 1 : 0;
        char line[200];
        std::snprintf(line, sizeof(line),
                      "%zu rows x %zu: the CUDA and OpenCL providers' first draws differ in %zu of %zu values, "
                      "largest relative difference %.2g",
                      shapes[s].rows, shapes[s].width, different, cuda.size(), RelativeDifference(opencl, cuda));
        WARN(line);
    }
}

// PPO's minibatch loss at a trainer's shapes: minibatches of 64, 256 (the
// CartPole trainer's) and 512 rows, categorical (2 choices, CartPole's) and
// Gaussian (6 actions). Every output is compared with ArrayFire's.
TEST_CASE("PPO's loss on a provider beside ArrayFire", "[.][ppo_loss_cost]") {
    ForEachMeasuredRoute([](const std::string& route) {
        for (const bool discrete : {true, false}) {
            for (const size_t rows : {size_t{64}, size_t{256}, size_t{512}}) {
                const size_t width = discrete ? 2 : 6;
                const std::string name = std::to_string(rows) + " rows x " + std::to_string(width) +
                                         (discrete ? " choices" : " actions");
                cyxwiz::NeuralOpRequest request;
                request.op = cyxwiz::NeuralOp::PpoLoss;
                request.batch = rows;
                request.ppo_width = width;
                request.ppo_discrete = discrete;
                if (!ProviderTakes(request)) {
                    WARN(route << ": no provider runs PPO's loss at " << name << "; not measured");
                    continue;
                }
                const cyxwiz::Tensor head = HostNormal({rows, width}, 11, 1.0f);
                const cyxwiz::Tensor log_std = HostNormal({width}, 12, 0.3f, -0.5f);
                const cyxwiz::Tensor value = HostNormal({rows, 1}, 13, 1.0f);
                cyxwiz::rl::PpoBatch batch;
                if (discrete) {
                    std::vector<float> indices(rows);
                    std::mt19937 rng(14);
                    for (float& f : indices) f = static_cast<float>(rng() % width);
                    batch.actions = cyxwiz::Tensor({rows}, indices.data(), cyxwiz::DataType::Float32);
                } else {
                    batch.actions = HostNormal({rows, width}, 14, 1.0f);
                }
                // old log-probabilities near the current ones, so some ratios clip and some do not
                std::vector<float> old_log_prob = HostValues(
                    discrete ? cyxwiz::rl::CategoricalLogProb(head, batch.actions)
                             : cyxwiz::rl::GaussianLogProb(head, log_std, batch.actions));
                const std::vector<float> noise = HostValues(HostNormal({rows}, 15, 0.3f));
                for (size_t i = 0; i < rows; ++i) old_log_prob[i] += noise[i];
                batch.old_log_prob = cyxwiz::Tensor({rows}, old_log_prob.data(), cyxwiz::DataType::Float32);
                batch.advantages = HostNormal({rows}, 16, 2.0f, 0.3f);
                batch.returns = HostNormal({rows}, 17, 1.0f);
                batch.old_values = HostNormal({rows}, 18, 1.0f);
                cyxwiz::rl::PpoLossSettings settings;
                settings.ent_coef = 0.01f;
                cyxwiz::rl::PpoLossResult result;
                const auto call = [&]() {
                    result = discrete ? cyxwiz::rl::PpoCategoricalLoss(head, value, batch, settings)
                                      : cyxwiz::rl::PpoGaussianLoss(head, log_std, value, batch, settings);
                    result.statistics.GetSemanticArray().eval();
                    result.grad_policy_output.GetSemanticArray().eval();
                    result.grad_value_output.GetSemanticArray().eval();
                    if (!discrete) result.grad_log_std.GetSemanticArray().eval();
                };
                const auto outputs = [&]() {
                    std::vector<std::vector<float>> o{HostValues(result.statistics), HostValues(result.log_prob),
                                                      HostValues(result.grad_policy_output),
                                                      HostValues(result.grad_value_output)};
                    if (!discrete) o.push_back(HostValues(result.grad_log_std));
                    return o;
                };

                const auto before = cyxwiz::rl::PpoProviderCountsForTesting();
                call();
                const auto after = cyxwiz::rl::PpoProviderCountsForTesting();
                REQUIRE(after.ran - before.ran == 1);
                REQUIRE(after.failed == before.failed);
                const auto device = outputs();
                OnArrayFire(call);
                const auto reference = outputs();
                double difference = 0.0, log_std_difference = 0.0;
                for (size_t i = 0; i < device.size(); ++i) {
                    const double d = RelativeDifference(device[i], reference[i]);
                    // grad_log_std sums the rows' mixed-sign terms in another order (as test_fused_ppo)
                    if (i == 4)
                        log_std_difference = d;
                    else
                        difference = std::max(difference, d);
                }
                INFO(route << " " << name << ": differs by " << difference << ", grad_log_std by " << log_std_difference);
                CHECK(difference < 1e-5);
                CHECK(log_std_difference < 5e-5);

                char compared[96];
                std::snprintf(compared, sizeof(compared), "results differ by %.2g (grad_log_std %.2g)", difference,
                              log_std_difference);
                ReportCost(route, name, MillisecondsEach(call, true), MillisecondsEach(call, false), compared);
            }
        }
    });
}

namespace {

// A trainer's networks and their Adam optimizers, stepped as the PPO trainer
// steps them: all together (AdamOptimizer::StepTogether) while that runs;
// once it does not, one global-norm clip on the device and each optimizer's
// own Step, from then on.
struct AdamLearner {
    std::vector<std::map<std::string, cyxwiz::Tensor>> parameters;
    std::vector<std::unique_ptr<cyxwiz::AdamOptimizer>> optimizers;
    bool together = true;

    void Step(const std::vector<std::map<std::string, cyxwiz::Tensor>>& gradients, float max_norm) {
        if (together) {
            std::vector<cyxwiz::AdamOptimizer::Group> groups;
            for (size_t i = 0; i < parameters.size(); ++i)
                groups.push_back({optimizers[i].get(), &parameters[i], &gradients[i]});
            std::string why;
            if (cyxwiz::AdamOptimizer::StepTogether(groups, max_norm, why)) return;
            together = false;
        }
        std::map<std::string, cyxwiz::Tensor> all;
        for (size_t i = 0; i < gradients.size(); ++i)
            for (const auto& [name, g] : gradients[i]) all[std::to_string(i) + ":" + name] = g;
        cyxwiz::ClipGradientsByGlobalNormOnDevice(all, max_norm);
        for (size_t i = 0; i < gradients.size(); ++i) {
            std::map<std::string, cyxwiz::Tensor> clipped;
            for (const auto& [name, g] : gradients[i]) clipped[name] = all.at(std::to_string(i) + ":" + name);
            optimizers[i]->Step(parameters[i], clipped);
        }
    }

    // Every parameter and moment, in a fixed order
    std::vector<std::vector<float>> Values() const {
        std::vector<std::vector<float>> values;
        for (size_t i = 0; i < parameters.size(); ++i) {
            for (const auto& [name, p] : parameters[i]) values.push_back(HostValues(p));
            cyxwiz::OptimizerState state;
            std::string error;
            if (!optimizers[i]->ExportState(state, error)) continue;
            for (const auto& [key, t] : state.tensors)
                if (t.GetDataType() == cyxwiz::DataType::Float32) values.push_back(HostValues(t));
        }
        return values;
    }
};

// One network's six tensors (input -> hidden -> hidden -> output), as a
// trainer's Linear layers name them
std::map<std::string, cyxwiz::Tensor> AdamNetwork(size_t in, size_t hidden, size_t out, unsigned seed, float scale) {
    return {{"layer0.weight", HostNormal({hidden, in}, seed, scale)},
            {"layer0.bias", HostNormal({hidden}, seed + 1, scale)},
            {"layer2.weight", HostNormal({hidden, hidden}, seed + 2, scale)},
            {"layer2.bias", HostNormal({hidden}, seed + 3, scale)},
            {"layer4.weight", HostNormal({out, hidden}, seed + 4, scale)},
            {"layer4.bias", HostNormal({out}, seed + 5, scale)}};
}

}  // namespace

// The joint Adam step with PPO's clip (0.5) at the CartPole trainer's size
// (a 4-64-64-2 policy and a 4-64-64-1 value network, 12 tensors in one step)
// and a larger one (two 17-256-256-6 networks): the provider's step against
// the per-tensor ArrayFire path a trainer takes without it. Both start from
// the same parameters and are compared after one step; the timed calls then
// keep stepping with the same gradients.
TEST_CASE("The joint Adam step on a provider beside ArrayFire", "[.][adam_cost]") {
    ForEachMeasuredRoute([](const std::string& route) {
        struct Shape {
            const char* name;
            size_t in, hidden, policy_out, value_out;
        };
        for (const Shape shape : {Shape{"CartPole, 4-64-64-2 and 4-64-64-1", 4, 64, 2, 1},
                                  Shape{"two 17-256-256-6 networks", 17, 256, 6, 6}}) {
            cyxwiz::NeuralOpRequest request;
            request.op = cyxwiz::NeuralOp::AdamStep;
            request.adam_tensors = 12;
            request.adam_bias_correction1 = 1.0f - request.adam_beta1;
            request.adam_bias_correction2 = 1.0f - request.adam_beta2;
            request.adam_max_norm = 0.5f;
            if (!ProviderTakes(request)) {
                WARN(route << ": no provider runs the joint Adam step here; not measured");
                break;
            }
            const auto learner = [&shape]() {
                AdamLearner l;
                l.parameters = {AdamNetwork(shape.in, shape.hidden, shape.policy_out, 21, 0.2f),
                                AdamNetwork(shape.in, shape.hidden, shape.value_out, 31, 0.2f)};
                for (int i = 0; i < 2; ++i)
                    l.optimizers.push_back(std::make_unique<cyxwiz::AdamOptimizer>(3e-4, 0.9, 0.999, 1e-5));
                return l;
            };
            // Gradients whose norm is above the clip, so every step clips
            const std::vector<std::map<std::string, cyxwiz::Tensor>> gradients{
                AdamNetwork(shape.in, shape.hidden, shape.policy_out, 41, 0.1f),
                AdamNetwork(shape.in, shape.hidden, shape.value_out, 51, 0.1f)};
            constexpr float kMaxNorm = 0.5f;
            AdamLearner on_provider = learner(), on_arrayfire = learner();

            // The same results first: one step each way
            on_provider.Step(gradients, kMaxNorm);
            REQUIRE(on_provider.together);
            OnArrayFire([&]() { on_arrayfire.Step(gradients, kMaxNorm); });
            REQUIRE_FALSE(on_arrayfire.together);
            const auto device = on_provider.Values(), reference = on_arrayfire.Values();
            REQUIRE(device.size() == reference.size());
            double difference = 0.0;
            for (size_t i = 0; i < device.size(); ++i)
                difference = std::max(difference, RelativeDifference(device[i], reference[i]));
            INFO(route << " " << shape.name << ": differs by " << difference);
            CHECK(difference < 1e-5);

            char compared[64];
            std::snprintf(compared, sizeof(compared), "results differ by %.2g", difference);
            const auto provider_cost = MillisecondsEach([&]() { on_provider.Step(gradients, kMaxNorm); }, true);
            REQUIRE(on_provider.together);
            ReportCost(route, std::string(shape.name) + ", 12 tensors", provider_cost,
                       MillisecondsEach([&]() { on_arrayfire.Step(gradients, kMaxNorm); }, false), compared);
        }
    });
}

namespace {

// A trainer's network: Dense + tanh, in -> hidden -> hidden -> out
cyxwiz::SequentialModel MlpNetwork(size_t in, size_t hidden, size_t out) {
    cyxwiz::SequentialModel m;
    m.Add<cyxwiz::LinearModule>(in, hidden, true);
    m.Add<cyxwiz::TanhModule>();
    m.Add<cyxwiz::LinearModule>(hidden, hidden, true);
    m.Add<cyxwiz::TanhModule>();
    m.Add<cyxwiz::LinearModule>(hidden, out, true);
    m.SetTraining(true);
    return m;
}

// The largest relative difference between two networks' gradients, by name
double GradientsDifference(const std::map<std::string, cyxwiz::Tensor>& got,
                           const std::map<std::string, cyxwiz::Tensor>& want) {
    if (got.size() != want.size()) return 1e30;
    double difference = 0.0;
    for (const auto& [name, g] : want) {
        const auto it = got.find(name);
        difference = std::max(difference, it == got.end() ? 1e30 : RelativeDifference(HostValues(it->second), HostValues(g)));
    }
    return difference;
}

}  // namespace

// The small networks as the PPO trainer runs them: a policy and a value
// network over the same rows, both in one call each way on the provider
// (FusedMlp::ForwardPair / BackwardPair), and each network's own layers on
// ArrayFire without it (Forward, then Backward and GetGradients). At each
// size, a forward with nothing kept (a rollout step) and a forward that
// keeps its pre-activations with the backward (a minibatch). A sweep over
// rows and widths, each line with its work (rows times the sum over both
// networks' layers of inputs times units), to find where the provider stops
// being faster. The results are compared first. About a second per timing.
TEST_CASE("The small networks on a provider beside ArrayFire", "[.][mlp_cost]") {
#ifdef CYXWIZ_HAS_OPENCL_DNN_PROVIDER
    // The sweep runs past the OpenCL provider's ceiling: that is what it measures
    const OpenclMlpCeilingOverride no_ceiling(0);
#endif
    ForEachMeasuredRoute([](const std::string& route) {
        struct Shape {
            const char* name;
            size_t in, hidden, policy_out, value_out;
            std::vector<size_t> rows;
        };
        const std::vector<Shape> shapes{{"CartPole, 4-64-64-2 and 4-64-64-1", 4, 64, 2, 1, {8, 256, 1024, 4096}},
                                        {"two 17-128-128-6 networks", 17, 128, 6, 6, {256, 512}},
                                        {"two 17-256-256-6 networks", 17, 256, 6, 6, {32, 64, 128, 256}}};
        constexpr double kBudgetMs = 1000.0;
        for (const Shape& shape : shapes) {
            cyxwiz::SequentialModel policy = MlpNetwork(shape.in, shape.hidden, shape.policy_out);
            cyxwiz::SequentialModel value = MlpNetwork(shape.in, shape.hidden, shape.value_out);
            std::string why;
            auto fused_policy = cyxwiz::FusedMlp::For(policy, why);
            auto fused_value = fused_policy ? cyxwiz::FusedMlp::For(value, why) : nullptr;
            if (!fused_policy || !fused_value) {
                WARN(route << ": no provider runs the small networks here (" << why << "); not measured");
                break;
            }
            // Per row: inputs times units over both networks' layers
            const size_t weights = 2 * (shape.in * shape.hidden + shape.hidden * shape.hidden) +
                                   shape.hidden * (shape.policy_out + shape.value_out);
            char compared[64];
            for (const size_t rows : shape.rows) {
                const std::string sized = std::string(shape.name) + ", " + std::to_string(rows) + " rows (work " +
                                          std::to_string(rows * weights) + ")";
                const cyxwiz::Tensor x = HostNormal({rows, shape.in}, 71, 1.0f);

                // Forward alone, nothing kept
                const auto [policy_y, value_y] = cyxwiz::FusedMlp::ForwardPair(*fused_policy, *fused_value, x, false);
                cyxwiz::Tensor want_policy, want_value;
                OnArrayFire([&]() {
                    want_policy = policy.Forward(x);
                    want_value = value.Forward(x);
                });
                const double forward_difference =
                    std::max(RelativeDifference(HostValues(policy_y), HostValues(want_policy)),
                             RelativeDifference(HostValues(value_y), HostValues(want_value)));
                INFO(route << " " << sized << " forward: differs by " << forward_difference);
                CHECK(forward_difference < 1e-5);
                std::snprintf(compared, sizeof(compared), "results differ by %.2g", forward_difference);
                ReportCost(route, sized + ", forward",
                           MillisecondsEach(
                               [&]() { cyxwiz::FusedMlp::ForwardPair(*fused_policy, *fused_value, x, false); }, true,
                               kBudgetMs),
                           MillisecondsEach(
                               [&]() {
                                   policy.Forward(x);
                                   value.Forward(x);
                               },
                               false, kBudgetMs),
                           compared);

                // Forward kept, then both backwards
                const cyxwiz::Tensor dy_policy = HostNormal({rows, shape.policy_out}, 72, 0.1f);
                const cyxwiz::Tensor dy_value = HostNormal({rows, shape.value_out}, 73, 0.1f);
                const auto on_provider = [&]() {
                    cyxwiz::FusedMlp::ForwardPair(*fused_policy, *fused_value, x, true);
                    return cyxwiz::FusedMlp::BackwardPair(*fused_policy, dy_policy, *fused_value, dy_value);
                };
                const auto on_arrayfire = [&]() {
                    policy.Forward(x);
                    value.Forward(x);
                    policy.Backward(dy_policy);
                    auto policy_grads = policy.GetGradients();
                    value.Backward(dy_value);
                    return std::make_pair(std::move(policy_grads), value.GetGradients());
                };
                const auto got = on_provider();
                std::pair<std::map<std::string, cyxwiz::Tensor>, std::map<std::string, cyxwiz::Tensor>> want;
                OnArrayFire([&]() { want = on_arrayfire(); });
                const double difference =
                    std::max(GradientsDifference(got.first, want.first), GradientsDifference(got.second, want.second));
                INFO(route << " " << sized << " forward + backward: differs by " << difference);
                CHECK(difference < 1e-4);
                std::snprintf(compared, sizeof(compared), "gradients differ by %.2g", difference);
                ReportCost(route, sized + ", forward + backward",
                           MillisecondsEach([&]() { on_provider(); }, true, kBudgetMs),
                           MillisecondsEach([&]() { on_arrayfire(); }, false, kBudgetMs), compared);
            }
        }
    });
}

TEST_CASE("Large CUDA Dense batches preserve a kept forward and accept a short final batch",
          "[neural_provider][device_resident][cuda][dense_batch]") {
    SkipUnlessSwitchAllows(AF_BACKEND_CUDA);
    BackendGuard guard;
    guard.previous = af::getActiveBackend();
    guard.previous_device = af::getDevice();
    guard.active = true;
    try {
        af::setBackend(AF_BACKEND_CUDA);
        af::setDevice(0);
    } catch (const af::exception&) {
        SKIP("ArrayFire CUDA device unavailable");
    }
    if (!ActiveDeviceServed()) SKIP("No device-resident CUDA provider");

    // Odd leading dimensions, a wider input than either scratch matrix
    // and a nonlinear derivative. Reuse the same chain across both paths.
    auto model = MlpNetwork(193, 121, 7);
    std::string why;
    auto fused = cyxwiz::FusedMlp::For(model, why);
    INFO(why);
    REQUIRE(fused);
    for (size_t rows : {1025u, 13u, 1025u}) {
        CAPTURE(rows);
        const auto x = HostNormal({rows, 193}, 71, 0.3f);
        const auto dy = HostNormal({rows, 7}, 72, 0.1f);
        const auto inference = HostValues(fused->Forward(x, false));
        const auto training = HostValues(fused->Forward(x, true));
        CHECK(HostValues(fused->KeptInput()) == HostValues(x));
        const auto dx = HostValues(fused->BackwardIntoLayers(dy, true));
        const auto grads = model.GetGradients();
        CHECK(HostValues(fused->InputGradient(dy)) == dx);
        CHECK(GradientsDifference(fused->Backward(dy), grads) == 0.0);
        OnArrayFire([&]() {
            const auto expected = HostValues(model.Forward(x));
            CHECK(RelativeDifference(inference, expected) < 1e-5);
            CHECK(RelativeDifference(training, expected) < 1e-5);
            CHECK(RelativeDifference(dx, HostValues(model.Backward(dy))) < 1e-4);
            CHECK(GradientsDifference(grads, model.GetGradients()) < 1e-4);
        });
    }
}

// A supervised model's Dense layers through the small-network kernels, hidden
// from ordinary runs: cyxwiz-tests "[dense_cost]". One network (Dense + ReLU,
// the last Dense without an activation: logits), FusedMlp::Forward / Backward
// on the provider against the model's own layers on ArrayFire (Forward, then
// Backward and GetGradients, as a training step runs them). Each line has its
// work (rows times the sum over the layers of inputs times units).
TEST_CASE("A supervised model's Dense layers on a provider beside ArrayFire", "[.][dense_cost]") {
#ifdef CYXWIZ_HAS_OPENCL_DNN_PROVIDER
    const OpenclMlpCeilingOverride no_ceiling(0);
#endif
    ForEachMeasuredRoute([](const std::string& route) {
        struct Shape {
            const char* name;
            std::vector<size_t> widths;
        };
        const std::vector<Shape> shapes{{"784-128-10", {784, 128, 10}},
                                        {"784-256-128-10", {784, 256, 128, 10}},
                                        {"784-512-512-10", {784, 512, 512, 10}},
                                        {"64-64-1", {64, 64, 1}},
                                        {"64-128-64-10", {64, 128, 64, 10}},
                                        {"32-256-256-256-1", {32, 256, 256, 256, 1}}};
        const std::vector<size_t> all_rows{32, 64, 128, 256, 512, 1024, 4096};
        // Host input (the default): each timed call gets a new host tensor of
        // the same values, as each training step gets a new host batch
        // (HostBatchTensor), so every call pays the one upload a step needs.
        // CYXWIZ_DENSE_COST_DEVICE_INPUT=1: the input lives on the device only.
        const char* device_input_flag = std::getenv("CYXWIZ_DENSE_COST_DEVICE_INPUT");
        const bool device_input = device_input_flag && std::string(device_input_flag) == "1";
        constexpr double kBudgetMs = 500.0;
        for (const Shape& shape : shapes) {
            cyxwiz::SequentialModel model;
            size_t weights = 0;
            for (size_t l = 0; l + 1 < shape.widths.size(); ++l) {
                model.Add<cyxwiz::LinearModule>(shape.widths[l], shape.widths[l + 1], true);
                if (l + 2 < shape.widths.size()) model.Add<cyxwiz::ReLUModule>();
                weights += shape.widths[l] * shape.widths[l + 1];
            }
            model.SetTraining(true);
            std::string why;
            auto fused = cyxwiz::FusedMlp::For(model, why);
            if (!fused) {
                WARN(route << ": no provider runs " << shape.name << " (" << why << "); not measured");
                continue;
            }
            const size_t in = shape.widths.front(), out = shape.widths.back();
            char compared[64];
            for (const size_t rows : all_rows) {
                const std::string sized = std::string(shape.name) + ", " + std::to_string(rows) + " rows (work " +
                                          std::to_string(rows * weights) + ")";
                const cyxwiz::Tensor host_x = HostNormal({rows, in}, 81, 1.0f);
                const cyxwiz::Tensor x =
                    device_input ? cyxwiz::Tensor::FromArrayRowMajor2D(host_x.GetArrayRowMajor2D()) : host_x;
                const std::vector<float> x_values = HostValues(host_x);
                const auto batch = [&]() {
                    return device_input ? x : cyxwiz::Tensor({rows, in}, x_values.data(), cyxwiz::DataType::Float32);
                };
                const cyxwiz::Tensor y = fused->Forward(x, false);
                cyxwiz::Tensor want;
                OnArrayFire([&]() { want = model.Forward(x); });
                const double forward_difference = RelativeDifference(HostValues(y), HostValues(want));
                INFO(route << " " << sized << " forward: differs by " << forward_difference);
                CHECK(forward_difference < 1e-5);
                std::snprintf(compared, sizeof(compared), "results differ by %.2g", forward_difference);
                ReportCost(route, sized + ", forward",
                           MillisecondsEach([&]() { fused->Forward(batch(), false); }, true, kBudgetMs),
                           MillisecondsEach([&]() { model.Forward(batch()); }, false, kBudgetMs), compared);

                const cyxwiz::Tensor host_dy = HostNormal({rows, out}, 82, 0.1f);
                const cyxwiz::Tensor dy =
                    device_input ? cyxwiz::Tensor::FromArrayRowMajor2D(host_dy.GetArrayRowMajor2D()) : host_dy;
                const auto on_provider = [&](const cyxwiz::Tensor& input) {
                    fused->Forward(input, true);
                    return fused->Backward(dy);
                };
                const auto on_arrayfire = [&](const cyxwiz::Tensor& input) {
                    model.Forward(input);
                    model.Backward(dy);
                    return model.GetGradients();
                };
                const auto got = on_provider(x);
                std::map<std::string, cyxwiz::Tensor> grads;
                OnArrayFire([&]() { grads = on_arrayfire(x); });
                const double difference = GradientsDifference(got, grads);
                INFO(route << " " << sized << " forward + backward: differs by " << difference);
                CHECK(difference < 1e-4);
                std::snprintf(compared, sizeof(compared), "gradients differ by %.2g", difference);
                ReportCost(route, sized + ", forward + backward",
                           MillisecondsEach([&]() { on_provider(batch()); }, true, kBudgetMs),
                           MillisecondsEach([&]() { on_arrayfire(batch()); }, false, kBudgetMs), compared);
            }
        }
    });
}

namespace {

// An off-policy learner's network: Dense + ReLU, in -> h1 -> h2 -> out
cyxwiz::SequentialModel ReluNetwork(size_t in, size_t h1, size_t h2, size_t out) {
    cyxwiz::SequentialModel m;
    m.Add<cyxwiz::LinearModule>(in, h1, true);
    m.Add<cyxwiz::ReLUModule>();
    m.Add<cyxwiz::LinearModule>(h1, h2, true);
    m.Add<cyxwiz::ReLUModule>();
    m.Add<cyxwiz::LinearModule>(h2, out, true);
    m.SetTraining(true);
    return m;
}

// `host` as a tensor that lives on the device only (a replay buffer's batch)
cyxwiz::Tensor OnDevice(const cyxwiz::Tensor& host) {
    return cyxwiz::Tensor::FromArrayRowMajor2D(host.GetArrayRowMajor2D());
}

}  // namespace

// The reinforcement learning learners' network calls on a provider beside
// ArrayFire, hidden from ordinary runs: cyxwiz-tests "[rl_cost]". SAC's and
// TD3's networks at HalfCheetah's sizes (17 observations, 6 actions): an actor
// 17-h1-h2-12 (SAC: a mean and a log std per action) and two critics
// 23-h1-h2-1 ([observation | action]), with ReLU. Each call as the learner
// sends it on the fused kernels (learner_networks.h: a pair's two networks in
// one launch, a critic's input gradient alone) against the same networks'
// layers as the learner runs them on ArrayFire. The inputs live on the device,
// as the replay buffer's batches do. Each line gives the work of one critic
// (rows times the sum over its layers of inputs times units) and of the call.
// Each size ends with a whole update's network calls as SAC sends them, and
// as TD3 sends them over two updates (its actor every second one).
TEST_CASE("The reinforcement learning networks on a provider beside ArrayFire", "[.][rl_cost]") {
    ForEachMeasuredRoute([](const std::string& route) {
        struct Shape {
            size_t h1, h2;
            std::vector<size_t> rows;
        };
        const std::vector<Shape> shapes{{64, 64, {100, 256}},    {128, 128, {100, 256}}, {200, 200, {100, 256}},
                                        {256, 256, {100, 256, 512}}, {300, 300, {100, 256}}, {350, 300, {100, 256}},
                                        {400, 300, {100, 256}},   {512, 512, {100, 256}}};
        constexpr size_t kObservations = 17, kActions = 6;
        constexpr size_t kCriticIn = kObservations + kActions;
        constexpr double kBudgetMs = 400.0;
        for (const Shape& shape : shapes) {
            cyxwiz::SequentialModel actor = ReluNetwork(kObservations, shape.h1, shape.h2, 2 * kActions);
            cyxwiz::SequentialModel q1 = ReluNetwork(kCriticIn, shape.h1, shape.h2, 1);
            cyxwiz::SequentialModel q2 = ReluNetwork(kCriticIn, shape.h1, shape.h2, 1);
            cyxwiz::SequentialModel q1_target = ReluNetwork(kCriticIn, shape.h1, shape.h2, 1);
            cyxwiz::SequentialModel q2_target = ReluNetwork(kCriticIn, shape.h1, shape.h2, 1);
            q1_target.SetTraining(false);
            q2_target.SetTraining(false);
            std::string why;
            auto fa = cyxwiz::FusedMlp::For(actor, why);
            auto f1 = fa ? cyxwiz::FusedMlp::For(q1, why) : nullptr;
            auto f2 = f1 ? cyxwiz::FusedMlp::For(q2, why) : nullptr;
            auto f1t = f2 ? cyxwiz::FusedMlp::For(q1_target, why) : nullptr;
            auto f2t = f1t ? cyxwiz::FusedMlp::For(q2_target, why) : nullptr;
            if (!f2t) {
                WARN(route << ": no provider runs " << shape.h1 << "-" << shape.h2 << " (" << why << "); not measured");
                continue;
            }
            const size_t critic_weights = kCriticIn * shape.h1 + shape.h1 * shape.h2 + shape.h2;
            const std::string layers = std::to_string(shape.h1) + "-" + std::to_string(shape.h2);
            char compared[64];
            for (const size_t rows : shape.rows) {
                const std::string sized = layers + ", " + std::to_string(rows) + " rows (critic work " +
                                          std::to_string(rows * critic_weights) + ", pair " +
                                          std::to_string(2 * rows * critic_weights) + ")";
                const cyxwiz::Tensor obs = OnDevice(HostNormal({rows, kObservations}, 91, 1.0f));
                const cyxwiz::Tensor critic_x = OnDevice(HostNormal({rows, kCriticIn}, 92, 1.0f));
                const cyxwiz::Tensor dq1 = OnDevice(HostNormal({rows, 1}, 93, 0.1f));
                const cyxwiz::Tensor dq2 = OnDevice(HostNormal({rows, 1}, 94, 0.1f));
                const cyxwiz::Tensor da = OnDevice(HostNormal({rows, 2 * kActions}, 95, 0.1f));

                // The critics' pair kept and both backwards: the results first
                const auto pair_update_fused = [&]() {
                    cyxwiz::FusedMlp::ForwardPair(*f1, *f2, critic_x, true);
                    return cyxwiz::FusedMlp::BackwardPair(*f1, dq1, *f2, dq2);
                };
                const auto pair_update_layers = [&]() {
                    q1.Forward(critic_x);
                    q2.Forward(critic_x);
                    q1.Backward(dq1);
                    auto g1 = q1.GetGradients();
                    q2.Backward(dq2);
                    return std::make_pair(std::move(g1), q2.GetGradients());
                };
                {
                    const auto got = pair_update_fused();
                    std::pair<std::map<std::string, cyxwiz::Tensor>, std::map<std::string, cyxwiz::Tensor>> want;
                    OnArrayFire([&]() { want = pair_update_layers(); });
                    const double difference = std::max(GradientsDifference(got.first, want.first),
                                                       GradientsDifference(got.second, want.second));
                    INFO(route << " " << sized << " critics' gradients differ by " << difference);
                    CHECK(difference < 1e-4);
                    std::snprintf(compared, sizeof(compared), "gradients differ by %.2g", difference);
                }
                ReportCost(route, sized + ", critics' pair kept + backward",
                           MillisecondsEach([&]() { pair_update_fused(); }, true, kBudgetMs),
                           MillisecondsEach([&]() { pair_update_layers(); }, false, kBudgetMs), compared);

                // The target critics' pair, nothing kept
                ReportCost(route, sized + ", target critics' pair forward",
                           MillisecondsEach([&]() { cyxwiz::FusedMlp::ForwardPair(*f1t, *f2t, critic_x, false); },
                                            true, kBudgetMs),
                           MillisecondsEach(
                               [&]() {
                                   q1_target.Forward(critic_x);
                                   q2_target.Forward(critic_x);
                               },
                               false, kBudgetMs),
                           "-");

                // SAC's actor loss: the critics' pair kept, their input's gradients
                const auto pair_input_fused = [&]() {
                    cyxwiz::FusedMlp::ForwardPair(*f1, *f2, critic_x, true);
                    return cyxwiz::FusedMlp::InputGradientPair(*f1, dq1, *f2, dq2);
                };
                const auto pair_input_layers = [&]() {
                    q1.Forward(critic_x);
                    q2.Forward(critic_x);
                    cyxwiz::Tensor g1 = q1.Backward(dq1);
                    return std::make_pair(std::move(g1), q2.Backward(dq2));
                };
                {
                    const auto got = pair_input_fused();
                    std::pair<cyxwiz::Tensor, cyxwiz::Tensor> want;
                    OnArrayFire([&]() { want = pair_input_layers(); });
                    const double difference =
                        std::max(RelativeDifference(HostValues(got.first), HostValues(want.first)),
                                 RelativeDifference(HostValues(got.second), HostValues(want.second)));
                    INFO(route << " " << sized << " critics' input gradients differ by " << difference);
                    CHECK(difference < 1e-4);
                    std::snprintf(compared, sizeof(compared), "input gradients differ by %.2g", difference);
                }
                ReportCost(route, sized + ", critics' pair kept + input gradient",
                           MillisecondsEach([&]() { pair_input_fused(); }, true, kBudgetMs),
                           MillisecondsEach([&]() { pair_input_layers(); }, false, kBudgetMs), compared);

                // TD3's actor loss: one critic kept, its input's gradient
                ReportCost(route, sized + ", one critic kept + input gradient",
                           MillisecondsEach(
                               [&]() {
                                   f1->Forward(critic_x, true);
                                   f1->InputGradient(dq1);
                               },
                               true, kBudgetMs),
                           MillisecondsEach(
                               [&]() {
                                   q1.Forward(critic_x);
                                   q1.Backward(dq1);
                               },
                               false, kBudgetMs),
                           "-");

                // One critic kept and its backward: a pair's half, to see how a pair's cost adds up
                ReportCost(route, sized + ", one critic kept + backward",
                           MillisecondsEach(
                               [&]() {
                                   f1->Forward(critic_x, true);
                                   f1->Backward(dq1);
                               },
                               true, kBudgetMs),
                           MillisecondsEach(
                               [&]() {
                                   q1.Forward(critic_x);
                                   q1.Backward(dq1);
                                   q1.GetGradients();
                               },
                               false, kBudgetMs),
                           "-");

                // The actor kept and its backward
                ReportCost(route, sized + ", actor kept + backward",
                           MillisecondsEach(
                               [&]() {
                                   fa->Forward(obs, true);
                                   fa->Backward(da);
                               },
                               true, kBudgetMs),
                           MillisecondsEach(
                               [&]() {
                                   actor.Forward(obs);
                                   actor.Backward(da);
                                   actor.GetGradients();
                               },
                               false, kBudgetMs),
                           "-");

                // A whole SAC update's network calls (SacNetworkCalls): the
                // actor on the next observations, the target critics, the
                // critics kept and backward, the actor kept, the critics kept
                // with their input's gradient, the actor's backward
                const auto sac_fused = [&]() {
                    fa->Forward(obs, false);
                    cyxwiz::FusedMlp::ForwardPair(*f1t, *f2t, critic_x, false);
                    cyxwiz::FusedMlp::ForwardPair(*f1, *f2, critic_x, true);
                    cyxwiz::FusedMlp::BackwardPair(*f1, dq1, *f2, dq2);
                    fa->Forward(obs, true);
                    cyxwiz::FusedMlp::ForwardPair(*f1, *f2, critic_x, true);
                    cyxwiz::FusedMlp::InputGradientPair(*f1, dq1, *f2, dq2);
                    fa->Backward(da);
                };
                const auto sac_layers = [&]() {
                    actor.Forward(obs);
                    q1_target.Forward(critic_x);
                    q2_target.Forward(critic_x);
                    q1.Forward(critic_x);
                    q2.Forward(critic_x);
                    q1.Backward(dq1);
                    q1.GetGradients();
                    q2.Backward(dq2);
                    q2.GetGradients();
                    actor.Forward(obs);
                    q1.Forward(critic_x);
                    q2.Forward(critic_x);
                    q1.Backward(dq1);
                    q2.Backward(dq2);
                    actor.Backward(da);
                    actor.GetGradients();
                };
                ReportCost(route, sized + ", SAC update", MillisecondsEach(sac_fused, true, kBudgetMs),
                           MillisecondsEach(sac_layers, false, kBudgetMs), "-");

                // Two TD3 updates' network calls (Td3NetworkCalls): each the
                // target actor, the target critics, the critics kept and
                // backward; the second also the actor kept, the first critic
                // kept with its input's gradient, the actor's backward. Per update.
                const auto td3_fused = [&]() {
                    for (int update = 0; update < 2; ++update) {
                        fa->Forward(obs, false);
                        cyxwiz::FusedMlp::ForwardPair(*f1t, *f2t, critic_x, false);
                        cyxwiz::FusedMlp::ForwardPair(*f1, *f2, critic_x, true);
                        cyxwiz::FusedMlp::BackwardPair(*f1, dq1, *f2, dq2);
                    }
                    fa->Forward(obs, true);
                    f1->Forward(critic_x, true);
                    f1->InputGradient(dq1);
                    fa->Backward(da);
                };
                const auto td3_layers = [&]() {
                    for (int update = 0; update < 2; ++update) {
                        actor.Forward(obs);
                        q1_target.Forward(critic_x);
                        q2_target.Forward(critic_x);
                        q1.Forward(critic_x);
                        q2.Forward(critic_x);
                        q1.Backward(dq1);
                        q1.GetGradients();
                        q2.Backward(dq2);
                        q2.GetGradients();
                    }
                    actor.Forward(obs);
                    q1.Forward(critic_x);
                    q1.Backward(dq1);
                    actor.Backward(da);
                    actor.GetGradients();
                };
                auto td3_on_provider = MillisecondsEach(td3_fused, true, kBudgetMs);
                auto td3_on_arrayfire = MillisecondsEach(td3_layers, false, kBudgetMs);
                td3_on_provider.first /= 2.0;
                td3_on_arrayfire.first /= 2.0;
                ReportCost(route, sized + ", TD3 update", td3_on_provider, td3_on_arrayfire, "-");
            }
        }
    });
}

// Where ArrayFire's Conv2D spends its time, hidden from ordinary runs:
//   cyxwiz-tests "[conv_stages]"
// The whole layer (forward + backward) on each GPU route, and on OpenCL, with
// providers turned off, each stage of the layer's ArrayFire path
// (layers/conv2d.cpp) alone: the same ArrayFire calls on the same sizes. On
// CUDA the whole layer is the NVIDIA provider's.
TEST_CASE("Where ArrayFire's Conv2D spends its time", "[.][conv_stages]") {
    struct Shape {
        const char* name;
        int h, w, cin, cout, batch;
    };
    const Shape shapes[] = {
        {"1 to 8 channels at 28x28, batch 64", 28, 28, 1, 8, 64},
        {"3 to 16 channels at 64x64, batch 32", 64, 64, 3, 16, 32},
        {"16 to 32 channels at 32x32, batch 32", 32, 32, 16, 32, 32},
        {"32 to 64 channels at 16x16, batch 64", 16, 16, 32, 64, 64},
    };
    constexpr double kBudgetMs = 500.0;
    constexpr int k = 3, pad = 1;
    ForEachMeasuredRoute([&](const std::string& route) {
        for (const Shape& s : shapes) {
            const size_t h = static_cast<size_t>(s.h), w = static_cast<size_t>(s.w);
            cyxwiz::Conv2DModule conv(s.cin, s.cout, k, 1, pad, true);
            const cyxwiz::Tensor x = HostNormal({h, w, static_cast<size_t>(s.cin), static_cast<size_t>(s.batch)}, 1, 1.0f);
            const cyxwiz::Tensor dy =
                HostNormal({h, w, static_cast<size_t>(s.cout), static_cast<size_t>(s.batch)}, 2, 1.0f);
            const bool provider = route == "cuda";
            const double whole = MillisecondsEach(
                                     [&]() {
                                         conv.Forward(x);
                                         conv.Backward(dy);
                                     },
                                     provider, kBudgetMs)
                                     .first;
            char line[640];
            if (provider) {
                std::snprintf(line, sizeof(line), "%s, %s: forward + backward %.2f ms (the provider)", route.c_str(),
                              s.name, whole);
                WARN(line);
                continue;
            }
            const dim_t K = static_cast<dim_t>(k) * k * s.cin, P = static_cast<dim_t>(s.h) * s.w;
            const dim_t columns_wide = P * s.batch;
            const af::array ax = af::randn(s.h, s.w, s.cin, s.batch);
            const af::array filters = af::randn(K, static_cast<dim_t>(s.cout));
            const af::array ady = af::randn(s.h, s.w, s.cout, s.batch);
            const af::array bias = af::randn(1, 1, s.cout, 1);
            const auto columns_of = [&]() {
                af::array patches = af::unwrap(
                    af::pad(ax, af::dim4(pad, pad, 0, 0), af::dim4(pad, pad, 0, 0), AF_PAD_ZERO), k, k, 1, 1, 0, 0);
                patches = af::reorder(patches, 0, 2, 1, 3);
                return af::moddims(patches, K, columns_wide);
            };
            const auto gradient_columns_of = [&]() {
                return af::moddims(af::reorder(ady, 2, 0, 1, 3), static_cast<dim_t>(s.cout), columns_wide);
            };
            af::array columns = columns_of();
            af::array gradient_columns = gradient_columns_of();
            af::array output_columns = af::matmulTN(filters, columns);
            af::array input_columns = af::matmul(filters, gradient_columns);
            columns.eval();
            gradient_columns.eval();
            output_columns.eval();
            input_columns.eval();
            const auto stage = [&](const auto& call) { return MillisecondsEach(call, false, kBudgetMs).first; };
            const double unwrap_ms = stage([&]() { columns_of().eval(); });
            const double forward_product = stage([&]() { af::matmulTN(filters, columns).eval(); });
            const double output_ms = stage([&]() {
                af::array output = af::reorder(af::moddims(output_columns, s.cout, s.h, s.w, s.batch), 1, 2, 0, 3);
                output += af::tile(bias, af::dim4(s.h, s.w, 1, s.batch));
                output.eval();
            });
            const double gradient_columns_ms = stage([&]() { gradient_columns_of().eval(); });
            const double weight_product = stage([&]() { af::matmulNT(columns, gradient_columns).eval(); });
            const double bias_ms = stage([&]() { af::sum(af::sum(af::sum(ady, 0), 1), 3).eval(); });
            const double input_product = stage([&]() { af::matmul(filters, gradient_columns).eval(); });
            const double fold_ms = stage([&]() {
                const af::array patches =
                    af::reorder(af::moddims(input_columns, static_cast<dim_t>(k) * k, s.cin, P, s.batch), 0, 2, 1, 3);
                af::array folded = af::wrap(patches, s.h + 2 * pad, s.w + 2 * pad, k, k, 1, 1, 0, 0);
                folded = folded(af::seq(pad, pad + s.h - 1), af::seq(pad, pad + s.w - 1), af::span, af::span);
                folded.eval();
            });
            const double products = forward_product + weight_product + input_product;
            const double rest = 2.0 * unwrap_ms + output_ms + gradient_columns_ms + bias_ms + fold_ms;
            std::snprintf(line, sizeof(line),
                          "%s, %s: forward + backward %.2f ms; stages %.2f ms: the three matrix products %.2f "
                          "(forward %.2f, weight gradient %.2f, input gradient %.2f), the rest %.2f (columns %.2f "
                          "twice, output reorder and bias %.2f, gradient columns %.2f, bias gradient %.2f, fold %.2f)",
                          route.c_str(), s.name, whole, products + rest, products, forward_product, weight_product,
                          input_product, rest, unwrap_ms, output_ms, gradient_columns_ms, bias_ms, fold_ms);
            WARN(line);
        }
    });
}

// Conv2D on the OpenCL provider beside the layer's ArrayFire path, hidden from
// ordinary runs:
//   cyxwiz-tests "[conv_cost]"
// On CUDA the NVIDIA provider serves Conv2D, so only the OpenCL route is
// measured. For each shape, the forward alone and the forward + backward
// through Conv2DModule, on the provider and on ArrayFire (providers turned
// off), the results compared first. Each line carries the multiply-adds of one
// of the three products (K x P x N x Cout: K = k*k*Cin, P the output pixels).
// A shape above the backward's ceiling (k*k*Cin*Cout above 8,192) runs its
// backward on ArrayFire on both sides, as a training run does.
TEST_CASE("Conv2D on a provider beside ArrayFire", "[.][conv_cost]") {
    struct Shape {
        const char* name;
        size_t h, w, cin, cout, batch;
        int k, stride, pad;
    };
    const Shape shapes[] = {
        {"1 to 8 channels at 28x28, batch 64", 28, 28, 1, 8, 64, 3, 1, 1},
        {"3 to 16 channels at 64x64, batch 32", 64, 64, 3, 16, 32, 3, 1, 1},
        {"3 to 32 channels at 32x32, batch 64", 32, 32, 3, 32, 64, 3, 1, 1},
        {"3 to 16 channels at 128x128, batch 8", 128, 128, 3, 16, 8, 3, 1, 1},
        {"8 to 16 channels at 32x32, batch 32", 32, 32, 8, 16, 32, 3, 1, 1},
        {"16 to 32 channels at 32x32, batch 32", 32, 32, 16, 32, 32, 3, 1, 1},
        {"16 to 16 channels at 16x16, batch 64", 16, 16, 16, 16, 64, 3, 1, 1},
        {"32 to 64 channels at 16x16, batch 64", 16, 16, 32, 64, 64, 3, 1, 1},
        {"64 to 64 channels at 8x8, batch 64", 8, 8, 64, 64, 64, 3, 1, 1},
        {"3 to 16 channels at 64x64, batch 32, 5x5 kernel, padding 2", 64, 64, 3, 16, 32, 5, 1, 2},
        {"3 to 16 channels at 64x64, batch 32, stride 2", 64, 64, 3, 16, 32, 3, 2, 1},
    };
    constexpr double kBudgetMs = 500.0;
    ForEachMeasuredRoute([&](const std::string& route) {
        if (route != "opencl") {
            WARN(route << ": the NVIDIA provider serves Conv2D here; not measured");
            return;
        }
        for (const Shape& s : shapes) {
            const size_t k = static_cast<size_t>(s.k), stride = static_cast<size_t>(s.stride);
            const size_t pad = static_cast<size_t>(s.pad);
            const size_t oh = (s.h + 2 * pad - k) / stride + 1, ow = (s.w + 2 * pad - k) / stride + 1;
            const size_t products = k * k * s.cin * oh * ow * s.batch * s.cout;
            const std::string sized = std::string(s.name) + " (multiply-adds " + std::to_string(products) + ")";
            cyxwiz::Conv2DModule conv(static_cast<int>(s.cin), static_cast<int>(s.cout), s.k, s.stride, s.pad, true);
            const cyxwiz::Tensor x = HostNormal({s.h, s.w, s.cin, s.batch}, 1, 1.0f);
            const cyxwiz::Tensor dy = HostNormal({oh, ow, s.cout, s.batch}, 2, 1.0f);
            char compared[64];

            // Forward alone
            cyxwiz::Tensor y;
            {
                const cyxwiz::NeuralDispatchTally tally;
                y = conv.Forward(x);
                const auto* ran = tally.Find("Conv2D", cyxwiz::NeuralOp::Conv2dForward, cyxwiz::DeviceType::OPENCL);
                INFO(route << " " << sized << ": the provider ran the forward");
                CHECK((ran != nullptr && ran->ran == 1));
            }
            cyxwiz::Tensor want_y;
            OnArrayFire([&]() { want_y = conv.Forward(x); });
            const double forward_difference = RelativeDifference(HostValues(y), HostValues(want_y));
            INFO(route << " " << sized << " forward: differs by " << forward_difference);
            CHECK(forward_difference < 1e-4);
            std::snprintf(compared, sizeof(compared), "results differ by %.2g", forward_difference);
            ReportCost(route, sized + ", forward", MillisecondsEach([&]() { conv.Forward(x); }, true, kBudgetMs),
                       MillisecondsEach([&]() { conv.Forward(x); }, false, kBudgetMs), compared);

            // Forward, then backward, with the gradients
            const auto both = [&]() {
                conv.Forward(x);
                const cyxwiz::Tensor dx = conv.Backward(dy);
                std::map<std::string, cyxwiz::Tensor> gradients = conv.GetGradients();
                gradients["input"] = dx;
                return gradients;
            };
            // Above the backward's ceiling the provider declines it and
            // ArrayFire runs it after the provider's forward
            const bool backward_taken =
                k * k * s.cin * s.cout <= cyxwiz::opencl_conv2d_limits::kBackwardCeilingWeights;
            std::map<std::string, cyxwiz::Tensor> got;
            {
                const cyxwiz::NeuralDispatchTally tally;
                got = both();
                const auto* entry =
                    tally.Find("Conv2D", cyxwiz::NeuralOp::Conv2dBackward, cyxwiz::DeviceType::OPENCL);
                INFO(route << " " << sized << ": the backward on "
                           << (backward_taken ? "the provider" : "ArrayFire (declined by the provider)"));
                REQUIRE(entry != nullptr);
                CHECK(entry->ran == (backward_taken ? 1u : 0u));
                CHECK(entry->declined == (backward_taken ? 0u : 1u));
            }
            std::map<std::string, cyxwiz::Tensor> want;
            OnArrayFire([&]() { want = both(); });
            const double difference = GradientsDifference(got, want);
            INFO(route << " " << sized << " forward + backward: differs by " << difference);
            CHECK(difference < 1e-4);
            std::snprintf(compared, sizeof(compared), "gradients differ by %.2g", difference);
            ReportCost(route, sized + ", forward + backward",
                       MillisecondsEach(
                           [&]() {
                               conv.Forward(x);
                               conv.Backward(dy);
                           },
                           true, kBudgetMs),
                       MillisecondsEach(
                           [&]() {
                               conv.Forward(x);
                               conv.Backward(dy);
                           },
                           false, kBudgetMs),
                       compared);
        }
    });
}
