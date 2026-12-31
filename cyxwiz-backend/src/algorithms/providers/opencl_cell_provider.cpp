// OpenCL neural-network provider (tofix68, device-keyed dispatch tenant #2).
//
// Second tenant of the INeuralNetworkProvider boundary, serving
// DeviceType::OPENCL. What it serves is declared in gpu_execution_modes.h
// (kDeclaredComputePaths), and it serves it in two ways:
// - Recurrent layers (stacked LSTM/GRU forward + backward, single-layer RNN
//   forward), under the NVIDIA provider's operation contract so the layers,
//   compiler placement and tests are shared: hand-written tiled OpenCL GEMM
//   kernels and the same fused cell kernels ported from CUDA C to OpenCL C,
//   in the provider's own context with explicit host boundary copies (v1).
//   No BLAS library dependency (CLBlast is the documented upgrade if the
//   GEMMs become the bottleneck).
// - Device-resident ops (the device probe, fused attention, 2D convolution,
//   the small networks whole, the joint Adam step and PPO's sampling, loss
//   and advantages, GAE): kernels that run in ArrayFire's own context and queue on
//   ArrayFire's memory, with no host copy (ExecuteDevice,
//   neural_device_interop.cpp).
// Honours the tofix68 rules: capability answers per full tuple, typed
// failures.
//
// Device selection: the request's target.device_id is ArrayFire's OpenCL
// device id, and the provider keeps its own list of GPUs (platform order,
// device order). ArrayFire orders its devices itself (GPUs first, CPU
// devices after them, its own ranking among GPUs), so the two indices need
// not agree on a machine with GPUs of several vendors. The provider maps
// ArrayFire's id to its GPU whenever ArrayFire's active device on the calling
// thread is the target, which it is for every run-time call, and remembers
// the answer for the process (opencl_device_match.h: by cl_device_id, PCI
// address or UUID, or name and vendor; by index only when ArrayFire's device
// handle could not be read or identical twins cannot be told apart, with a
// warning that the physical GPU is uncertain; else declined with why). Only for a
// query about a device ArrayFire has not been on in this process (Compile,
// before any run) does it use its own index without remembering it. After
// the first call on a device, a query or a call costs one map lookup.
#ifdef CYXWIZ_HAS_OPENCL_DNN_PROVIDER

#include "cyxwiz/neural_provider.h"
#include "neural_adam_contract.h"
#include "neural_attention_contract.h"
#include "neural_conv2d_contract.h"
#include "neural_mlp_contract.h"
#include "neural_ppo_contract.h"
#include "opencl_conv2d_limits.h"
#include "opencl_mlp_ceiling.h"

#define CL_TARGET_OPENCL_VERSION 120
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS
#ifdef __APPLE__
#include <OpenCL/opencl.h>  // macOS ships OpenCL 1.2 as a framework, not CL/cl.h
#else
#include <CL/cl.h>
#endif
#ifdef CYXWIZ_HAS_OPENCL_CLBLAST
#include <clblast.h>
#endif

#ifndef NOMINMAX
#define NOMINMAX  // arrayfire.h pulls windows.h; keep std::max usable
#endif
#include <arrayfire.h>
#include <spdlog/spdlog.h>

#include "../../core/loaded_library.h"
#include "neural_provider_modules.h"
#include "opencl_device_match.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

namespace cyxwiz {

namespace {

constexpr const char* kProviderId = "cyxwiz.opencl-cell";
constexpr const char* kProviderSemver = "0.9.0-conv2d";
// Owner ruling 2026-09-23 (track68): below this hidden size the tenant is
// slower than native CPU (0.82x at hidden=8; 2.4x at hidden=16), so it
// declines and the layer keeps the portable path. Test-overridable only
// (SetOpenclProviderRetentionFloorForTesting, through the module's entry
// point).
std::atomic<size_t> g_retention_floor_hidden{provider_modules::kOpenclRetentionFloorHiddenDefault};
// The small networks' ceiling (opencl_mlp_ceiling.h): above it a call stays
// on ArrayFire. Test-overridable only (SetOpenclProviderMlpCeilingForTesting,
// through the module's entry point).
std::atomic<size_t> g_mlp_ceiling_work{provider_modules::kOpenclMlpCeilingWorkDefault};

// Row-major float kernels. Layout conventions match the CUDA provider and
// the CPU references: x is [batch, seq, features], the row index of the
// pre-computed input projections for (b, t) is b*seq + t, recurrent
// projections and states are [batch, gates*hidden] contiguous. LSTM gate
// order i, f, g, o; GRU gate order r, z, n with hn_pre cached.
constexpr const char* kKernelSource = R"(
#define TILE 16

float cyx_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

__kernel void cyx_fill(__global float* p, const float v, const int n) {
  const int i = get_global_id(0);
  if (i < n) p[i] = v;
}

// C[m][n] = beta*C[m][n] + sum_k A[m*lda+k] * B[n*ldb+k]   (A: MxK, B: NxK)
__kernel void cyx_gemm_abt(const int M, const int N, const int K,
                           __global const float* A, const int a_off, const int lda,
                           __global const float* B, const int b_off, const int ldb,
                           __global float* C, const int c_off, const int ldc,
                           const float beta) {
  __local float As[TILE][TILE];
  __local float Bs[TILE][TILE];
  const int tx = get_local_id(0);
  const int ty = get_local_id(1);
  const int n = get_group_id(0) * TILE + tx;
  const int m = get_group_id(1) * TILE + ty;
  float acc = 0.0f;
  for (int k0 = 0; k0 < K; k0 += TILE) {
    const int ka = k0 + tx;
    As[ty][tx] = (m < M && ka < K) ? A[a_off + m * lda + ka] : 0.0f;
    const int kb = k0 + ty;
    Bs[ty][tx] = (n < N && kb < K) ? B[b_off + n * ldb + kb] : 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int kk = 0; kk < TILE; ++kk) acc += As[ty][kk] * Bs[kk][tx];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (m < M && n < N) {
    const int idx = c_off + m * ldc + n;
    C[idx] = (beta == 0.0f ? 0.0f : beta * C[idx]) + acc;
  }
}

// C[m][n] = beta*C[m][n] + sum_k A[m*lda+k] * B[k*ldb+n]   (A: MxK, B: KxN)
__kernel void cyx_gemm_ab(const int M, const int N, const int K,
                          __global const float* A, const int a_off, const int lda,
                          __global const float* B, const int b_off, const int ldb,
                          __global float* C, const int c_off, const int ldc,
                          const float beta) {
  __local float As[TILE][TILE];
  __local float Bs[TILE][TILE];
  const int tx = get_local_id(0);
  const int ty = get_local_id(1);
  const int n = get_group_id(0) * TILE + tx;
  const int m = get_group_id(1) * TILE + ty;
  float acc = 0.0f;
  for (int k0 = 0; k0 < K; k0 += TILE) {
    const int ka = k0 + tx;
    As[ty][tx] = (m < M && ka < K) ? A[a_off + m * lda + ka] : 0.0f;
    const int kb = k0 + ty;
    Bs[ty][tx] = (n < N && kb < K) ? B[b_off + kb * ldb + n] : 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int kk = 0; kk < TILE; ++kk) acc += As[ty][kk] * Bs[kk][tx];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (m < M && n < N) {
    const int idx = c_off + m * ldc + n;
    C[idx] = (beta == 0.0f ? 0.0f : beta * C[idx]) + acc;
  }
}

// C[k][n] += sum_m A[m*lda+k] * B[m*ldb+n]   (A: MxK, B: MxN, C: KxN)
__kernel void cyx_gemm_atb_accum(const int M, const int K, const int N,
                                 __global const float* A, const int a_off, const int lda,
                                 __global const float* B, const int b_off, const int ldb,
                                 __global float* C, const int c_off, const int ldc) {
  __local float As[TILE][TILE];
  __local float Bs[TILE][TILE];
  const int tx = get_local_id(0);
  const int ty = get_local_id(1);
  const int n = get_group_id(0) * TILE + tx;
  const int k = get_group_id(1) * TILE + ty;
  float acc = 0.0f;
  for (int m0 = 0; m0 < M; m0 += TILE) {
    const int ma = m0 + tx;
    As[ty][tx] = (k < K && ma < M) ? A[a_off + ma * lda + k] : 0.0f;
    const int mb = m0 + ty;
    Bs[ty][tx] = (n < N && mb < M) ? B[b_off + mb * ldb + n] : 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int mm = 0; mm < TILE; ++mm) acc += As[ty][mm] * Bs[mm][tx];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (k < K && n < N) C[c_off + k * ldc + n] += acc;
}

// out[g] = sum_r A[r*lda+g]
__kernel void cyx_colsum(const int rows, const int cols,
                         __global const float* A, const int lda,
                         __global float* out) {
  const int g = get_global_id(0);
  if (g >= cols) return;
  float s = 0.0f;
  for (int r = 0; r < rows; ++r) s += A[r * lda + g];
  out[g] = s;
}

__kernel void cyx_rnn_cell(__global const float* gates_ih,
                           __global const float* gates_hh,
                           __global const float* bias_ih,
                           __global const float* bias_hh,
                           __global float* hidden_out,
                           __global float* sequence_out,
                           const int t, const int seq, const int hidden,
                           const int total, const int use_tanh) {
  const int idx = get_global_id(0);
  if (idx >= total) return;
  const int b = idx / hidden;
  const int j = idx - b * hidden;
  const float a = gates_ih[(b * seq + t) * hidden + j] + gates_hh[idx] +
                  bias_ih[j] + bias_hh[j];
  const float v = use_tanh ? tanh(a) : (a > 0.0f ? a : 0.0f);
  hidden_out[idx] = v;
  sequence_out[(b * seq + t) * hidden + j] = v;
}

__kernel void cyx_rnn_backward_cell(__global const float* grad_y,
                                    __global const float* dh_recurrent,
                                    __global const float* sequence_out,
                                    __global float* da,
                                    const int t, const int seq,
                                    const int hidden, const int total,
                                    const int use_tanh) {
  const int idx = get_global_id(0);
  if (idx >= total) return;
  const int b = idx / hidden;
  const int j = idx - b * hidden;
  const int pos = (b * seq + t) * hidden + j;
  const float h_t = sequence_out[pos];
  const float dh = grad_y[pos] + dh_recurrent[idx];
  const float deriv = use_tanh ? (1.0f - h_t * h_t) : (h_t > 0.0f ? 1.0f : 0.0f);
  da[pos] = dh * deriv;
}

__kernel void cyx_lstm_cell(__global const float* gates_ih,
                            __global const float* gates_hh,
                            __global const float* bias_ih,
                            __global const float* bias_hh,
                            __global float* cell_state,
                            __global float* hidden_out,
                            __global float* sequence_out,
                            __global float* act_gate_cache,
                            __global float* cell_cache,
                            const int t, const int seq, const int hidden,
                            const int total, const int has_cache) {
  const int idx = get_global_id(0);
  if (idx >= total) return;
  const int b = idx / hidden;
  const int j = idx - b * hidden;
  const int row_ih = (b * seq + t) * 4 * hidden;
  const int row_hh = b * 4 * hidden;
  const float a_i = gates_ih[row_ih + j] + gates_hh[row_hh + j] + bias_ih[j] + bias_hh[j];
  const float a_f = gates_ih[row_ih + hidden + j] + gates_hh[row_hh + hidden + j] +
                    bias_ih[hidden + j] + bias_hh[hidden + j];
  const float a_g = gates_ih[row_ih + 2 * hidden + j] + gates_hh[row_hh + 2 * hidden + j] +
                    bias_ih[2 * hidden + j] + bias_hh[2 * hidden + j];
  const float a_o = gates_ih[row_ih + 3 * hidden + j] + gates_hh[row_hh + 3 * hidden + j] +
                    bias_ih[3 * hidden + j] + bias_hh[3 * hidden + j];
  const float i_gate = cyx_sigmoid(a_i);
  const float f_gate = cyx_sigmoid(a_f);
  const float g_gate = tanh(a_g);
  const float o_gate = cyx_sigmoid(a_o);
  const float c = f_gate * cell_state[idx] + i_gate * g_gate;
  cell_state[idx] = c;
  const float h = o_gate * tanh(c);
  hidden_out[idx] = h;
  sequence_out[(b * seq + t) * hidden + j] = h;
  if (has_cache) {
    act_gate_cache[row_ih + j] = i_gate;
    act_gate_cache[row_ih + hidden + j] = f_gate;
    act_gate_cache[row_ih + 2 * hidden + j] = g_gate;
    act_gate_cache[row_ih + 3 * hidden + j] = o_gate;
    cell_cache[(b * seq + t) * hidden + j] = c;
  }
}

__kernel void cyx_lstm_backward_cell(__global const float* grad_y,
                                     __global const float* dh_recurrent,
                                     __global float* dc,
                                     __global const float* act_gate_cache,
                                     __global const float* cell_cache,
                                     __global float* da,
                                     const int t, const int seq,
                                     const int hidden, const int total) {
  const int idx = get_global_id(0);
  if (idx >= total) return;
  const int b = idx / hidden;
  const int j = idx - b * hidden;
  const int row = (b * seq + t) * 4 * hidden;
  const float i_gate = act_gate_cache[row + j];
  const float f_gate = act_gate_cache[row + hidden + j];
  const float g_gate = act_gate_cache[row + 2 * hidden + j];
  const float o_gate = act_gate_cache[row + 3 * hidden + j];
  const float c_t = cell_cache[(b * seq + t) * hidden + j];
  const float c_prev = t > 0 ? cell_cache[(b * seq + t - 1) * hidden + j] : 0.0f;
  const float tanh_c = tanh(c_t);
  const float dh = grad_y[(b * seq + t) * hidden + j] + dh_recurrent[idx];
  const float d_o = dh * tanh_c;
  const float d_c = dh * o_gate * (1.0f - tanh_c * tanh_c) + dc[idx];
  const float d_i = d_c * g_gate;
  const float d_f = d_c * c_prev;
  const float d_g = d_c * i_gate;
  da[row + j] = d_i * i_gate * (1.0f - i_gate);
  da[row + hidden + j] = d_f * f_gate * (1.0f - f_gate);
  da[row + 2 * hidden + j] = d_g * (1.0f - g_gate * g_gate);
  da[row + 3 * hidden + j] = d_o * o_gate * (1.0f - o_gate);
  dc[idx] = d_c * f_gate;
}

__kernel void cyx_gru_cell(__global const float* gates_ih,
                           __global const float* gates_hh,
                           __global const float* bias_ih,
                           __global const float* bias_hh,
                           __global float* hidden_state,
                           __global float* sequence_out,
                           __global float* gate_cache,
                           const int t, const int seq, const int hidden,
                           const int total, const int has_cache) {
  const int idx = get_global_id(0);
  if (idx >= total) return;
  const int b = idx / hidden;
  const int j = idx - b * hidden;
  const int row_ih = (b * seq + t) * 3 * hidden;
  const int row_hh = b * 3 * hidden;
  const float r = cyx_sigmoid(gates_ih[row_ih + j] + bias_ih[j] +
                              gates_hh[row_hh + j] + bias_hh[j]);
  const float z = cyx_sigmoid(gates_ih[row_ih + hidden + j] + bias_ih[hidden + j] +
                              gates_hh[row_hh + hidden + j] + bias_hh[hidden + j]);
  const float hn_pre = gates_hh[row_hh + 2 * hidden + j] + bias_hh[2 * hidden + j];
  const float n = tanh(gates_ih[row_ih + 2 * hidden + j] + bias_ih[2 * hidden + j] +
                       r * hn_pre);
  const float h_prev = hidden_state[idx];
  const float h = (1.0f - z) * n + z * h_prev;
  hidden_state[idx] = h;
  sequence_out[(b * seq + t) * hidden + j] = h;
  if (has_cache) {
    const int row_c = (b * seq + t) * 4 * hidden;
    gate_cache[row_c + j] = r;
    gate_cache[row_c + hidden + j] = z;
    gate_cache[row_c + 2 * hidden + j] = n;
    gate_cache[row_c + 3 * hidden + j] = hn_pre;
  }
}

__kernel void cyx_gru_backward_cell(__global const float* grad_y,
                                    __global float* dh_recurrent,
                                    __global const float* gate_cache,
                                    __global const float* sequence_out,
                                    __global float* dgates_x,
                                    __global float* dgates_h,
                                    const int t, const int seq,
                                    const int hidden, const int total) {
  const int idx = get_global_id(0);
  if (idx >= total) return;
  const int b = idx / hidden;
  const int j = idx - b * hidden;
  const int row_c = (b * seq + t) * 4 * hidden;
  const int row_g = (b * seq + t) * 3 * hidden;
  const float r = gate_cache[row_c + j];
  const float z = gate_cache[row_c + hidden + j];
  const float n = gate_cache[row_c + 2 * hidden + j];
  const float hn_pre = gate_cache[row_c + 3 * hidden + j];
  const float h_prev = t > 0 ? sequence_out[(b * seq + t - 1) * hidden + j] : 0.0f;
  const float dh = grad_y[(b * seq + t) * hidden + j] + dh_recurrent[idx];
  const float dn = dh * (1.0f - z);
  const float dz = dh * (h_prev - n);
  const float dn_pre = dn * (1.0f - n * n);
  const float dr = dn_pre * hn_pre;
  const float d_hn_pre = dn_pre * r;
  const float d_r_pre = dr * r * (1.0f - r);
  const float d_z_pre = dz * z * (1.0f - z);
  dgates_x[row_g + j] = d_r_pre;
  dgates_x[row_g + hidden + j] = d_z_pre;
  dgates_x[row_g + 2 * hidden + j] = dn_pre;
  dgates_h[row_g + j] = d_r_pre;
  dgates_h[row_g + hidden + j] = d_z_pre;
  dgates_h[row_g + 2 * hidden + j] = d_hn_pre;
  dh_recurrent[idx] = dh * z;
}
)";

struct OpenclDeviceInfo {
    cl_platform_id platform = nullptr;
    cl_device_id device = nullptr;
    std::string name;
    std::string vendor;
    std::string version;
    std::string pci;   // "domain:bus:device.function", when the driver has cl_khr_pci_bus_info
    std::string uuid;  // hex, when it has cl_khr_device_uuid
};

struct OpenclRuntimeProbe {
    bool ok = false;
    std::vector<OpenclDeviceInfo> gpu_devices;  // platform order, device order
    std::string failure;
};

std::string DeviceString(cl_device_id device, cl_device_info what) {
    size_t size = 0;
    if (clGetDeviceInfo(device, what, 0, nullptr, &size) != CL_SUCCESS ||
        size == 0) {
        return {};
    }
    std::string value(size, '\0');
    clGetDeviceInfo(device, what, size, value.data(), nullptr);
    while (!value.empty() && (value.back() == '\0' || value.back() == ' ')) {
        value.pop_back();
    }
    return value;
}

// The device's PCI address and UUID, from the KHR extensions (empty when the
// driver has neither): the hardware's identity across OpenCL loaders.
#ifndef CL_DEVICE_PCI_BUS_INFO_KHR
#define CL_DEVICE_PCI_BUS_INFO_KHR 0x410F
#endif
#ifndef CL_DEVICE_UUID_KHR
#define CL_DEVICE_UUID_KHR 0x106A
#endif
std::string DevicePci(cl_device_id device) {
    struct {
        cl_uint domain, bus, slot, function;  // cl_device_pci_bus_info_khr
    } info{};
    if (clGetDeviceInfo(device, CL_DEVICE_PCI_BUS_INFO_KHR, sizeof(info), &info, nullptr) != CL_SUCCESS) return {};
    std::ostringstream out;
    out << info.domain << ':' << info.bus << ':' << info.slot << '.' << info.function;
    return out.str();
}

std::string DeviceUuid(cl_device_id device) {
    unsigned char uuid[16] = {};
    if (clGetDeviceInfo(device, CL_DEVICE_UUID_KHR, sizeof(uuid), uuid, nullptr) != CL_SUCCESS) return {};
    static const char* digits = "0123456789abcdef";
    std::string hex;
    bool any = false;
    for (const unsigned char byte : uuid) {
        hex += digits[byte >> 4];
        hex += digits[byte & 15];
        any = any || byte != 0;
    }
    return any ? hex : std::string();
}

opencl_match::DeviceDescriptor Describe(cl_device_id device) {
    opencl_match::DeviceDescriptor d;
    d.id = device;
    d.name = DeviceString(device, CL_DEVICE_NAME);
    d.vendor = DeviceString(device, CL_DEVICE_VENDOR);
    d.pci = DevicePci(device);
    d.uuid = DeviceUuid(device);
    return d;
}

OpenclRuntimeProbe ProbeOpenclRuntime() {
    OpenclRuntimeProbe probe;
    cl_uint platform_count = 0;
    if (clGetPlatformIDs(0, nullptr, &platform_count) != CL_SUCCESS ||
        platform_count == 0) {
        probe.failure = "no OpenCL platform (ICD) available";
        return probe;
    }
    std::vector<cl_platform_id> platforms(platform_count);
    clGetPlatformIDs(platform_count, platforms.data(), nullptr);
    for (cl_platform_id platform : platforms) {
        cl_uint device_count = 0;
        if (clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 0, nullptr,
                           &device_count) != CL_SUCCESS ||
            device_count == 0) {
            continue;
        }
        std::vector<cl_device_id> devices(device_count);
        clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, device_count,
                       devices.data(), nullptr);
        for (cl_device_id device : devices) {
            OpenclDeviceInfo info;
            info.platform = platform;
            info.device = device;
            info.name = DeviceString(device, CL_DEVICE_NAME);
            info.vendor = DeviceString(device, CL_DEVICE_VENDOR);
            info.version = DeviceString(device, CL_DEVICE_VERSION);
            info.pci = DevicePci(device);
            info.uuid = DeviceUuid(device);
            probe.gpu_devices.push_back(info);
        }
    }
    if (probe.gpu_devices.empty()) {
        probe.failure = "no OpenCL GPU device on any platform";
        return probe;
    }
    probe.ok = true;
    return probe;
}

// RAII device buffer.
struct ClBuffer {
    cl_mem mem = nullptr;
    size_t bytes = 0;
    ~ClBuffer() {
        if (mem) clReleaseMemObject(mem);
    }
    bool Allocate(cl_context context, size_t size) {
        if (mem) {
            clReleaseMemObject(mem);
            mem = nullptr;
        }
        bytes = std::max<size_t>(size, sizeof(float));  // OpenCL forbids 0
        cl_int err = CL_SUCCESS;
        mem = clCreateBuffer(context, CL_MEM_READ_WRITE, bytes, nullptr, &err);
        if (err != CL_SUCCESS) {
            mem = nullptr;
            return false;
        }
        return true;
    }
};

// Device-resident (v2) kernels, built in ArrayFire's own context so they can
// read and write ArrayFire's cl_mem buffers on ArrayFire's queue
// (tofix112 phase 5b). Separate from the cell program.
constexpr const char* kDeviceKernelSource = R"CLC(
__kernel void cyx_device_probe(__global const float* x, __global float* y, int n) {
    const int i = get_global_id(0);
    if (i < n) y[i] = 2.0f * x[i];
}
)CLC";

constexpr const char* kAttentionKernelSource = R"CLC(
// Fused attention, same algorithm and contract as the
// CUDA tenant: one work-item per query (or key) row, ATTN_BR rows per
// work-group, ATTN_BC-row K/V (or Q/dO) tiles in local memory, online
// softmax; HEAD_DIM is a build-time define. With has_lengths, each batch
// row's keys end at min(Sk, key_lengths[b]): padded keys get no attention and
// no dK / dV.
#define ATTN_BR 64
// dK/dV uses two vector tiles and three scalar tiles. At D=128
// 32 rows would need 33,152 bytes, above a 32 KiB local memory limit.
#if HEAD_DIM > 126
#define ATTN_BC 16
#else
#define ATTN_BC 32
#endif

// Counter-based attention-dropout mask, identical to the CUDA tenant's.
float cyx_keep(ulong seed, ulong index, float p) {
    if (p <= 0.0f) return 1.0f;
    ulong z = seed + index * 0x9E3779B97F4A7C15UL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
    z ^= z >> 31;
    const float u = (float)(z >> 40) * (1.0f / 16777216.0f);
    return u >= p ? 1.0f / (1.0f - p) : 0.0f;
}

float cyx_score(float dot, float scale, float softcap, float slope_term, float* tanh_out) {
    float x = dot * scale;
    float t = 0.0f;
    if (softcap > 0.0f) { t = tanh(x / softcap); x = softcap * t; }
    *tanh_out = t;
    return x + slope_term;
}

__kernel __attribute__((reqd_work_group_size(ATTN_BR, 1, 1)))
void cyx_attention_forward(__global const float* Q, __global const float* K, __global const float* V,
                           __global const float* slopes, int has_slopes,
                           __global const float* key_lengths, int has_lengths, __global float* O, __global float* LSE,
                           int B, int H, int KVH, int Sq, int Sk, int q_offset,
                           int causal, int window, float softcap, float scale, float dropout, ulong seed)
{
    __local float Ks[ATTN_BC][HEAD_DIM];
    __local float Vs[ATTN_BC][HEAD_DIM];
    const int lid = get_local_id(0);
    const int h = get_group_id(1);
    const int b = get_group_id(2);
    const int kvh = h / (H / KVH);
    const int row = get_group_id(0) * ATTN_BR + lid;
    const bool active = row < Sq;
    const int qpos = row + q_offset;
    const size_t q_base = (((size_t)h * B + b) * Sq + row) * HEAD_DIM;
    const size_t kv_base = ((size_t)kvh * B + b) * Sk * HEAD_DIM;
    float q[HEAD_DIM];
    float acc[HEAD_DIM];
    for (int d = 0; d < HEAD_DIM; ++d) { q[d] = active ? Q[q_base + d] : 0.0f; acc[d] = 0.0f; }
    const float slope = has_slopes ? slopes[h] : 0.0f;
    const int k_limit = has_lengths ? min(Sk, (int)key_lengths[b]) : Sk;
    float m = -INFINITY;
    float l = 0.0f;
    const int first_q = get_group_id(0) * ATTN_BR + q_offset;
    const int last_q = min(Sq, (int)(get_group_id(0) + 1) * ATTN_BR) - 1 + q_offset;
    const int k_end = causal ? min(k_limit, last_q + 1) : k_limit;
    int k_begin = window > 0 ? max(0, first_q - window + 1) : 0;
    k_begin = (k_begin / ATTN_BC) * ATTN_BC;
    for (int k0 = k_begin; k0 < k_end; k0 += ATTN_BC) {
        for (int idx = lid; idx < ATTN_BC * HEAD_DIM; idx += ATTN_BR) {
            const int j = idx / HEAD_DIM;
            const int d = idx - j * HEAD_DIM;
            const int key = k0 + j;
            const bool in = key < Sk;
            Ks[j][d] = in ? K[kv_base + (size_t)key * HEAD_DIM + d] : 0.0f;
            Vs[j][d] = in ? V[kv_base + (size_t)key * HEAD_DIM + d] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (active) {
            float s[ATTN_BC];
            float tile_max = -INFINITY;
            for (int j = 0; j < ATTN_BC; ++j) {
                const int key = k0 + j;
                const bool valid = key < k_limit && (!causal || key <= qpos) && (window <= 0 || qpos - key < window);
                if (!valid) { s[j] = -INFINITY; continue; }
                float dot = 0.0f;
                for (int d = 0; d < HEAD_DIM; ++d) dot += q[d] * Ks[j][d];
                float t;
                const float x = cyx_score(dot, scale, softcap, has_slopes ? slope * (float)(key - qpos) : 0.0f, &t);
                s[j] = x;
                tile_max = fmax(tile_max, x);
            }
            if (tile_max > -INFINITY) {
                const float m_new = fmax(m, tile_max);
                const float correction = (m == -INFINITY) ? 0.0f : exp(m - m_new);
                l *= correction;
                for (int d = 0; d < HEAD_DIM; ++d) acc[d] *= correction;
                const ulong drop_row = (((ulong)b * H + h) * Sq + row) * Sk;
                for (int j = 0; j < ATTN_BC; ++j) {
                    if (s[j] == -INFINITY) continue;
                    const float p = exp(s[j] - m_new);
                    l += p;
                    const float pk = p * cyx_keep(seed, drop_row + (ulong)(k0 + j), dropout);
                    for (int d = 0; d < HEAD_DIM; ++d) acc[d] += pk * Vs[j][d];
                }
                m = m_new;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (active) {
        const float inv = l > 0.0f ? 1.0f / l : 0.0f;
        for (int d = 0; d < HEAD_DIM; ++d) O[q_base + d] = acc[d] * inv;
        LSE[((size_t)h * B + b) * Sq + row] = l > 0.0f ? m + log(l) : -INFINITY;
    }
}

__kernel void cyx_attention_backward_delta(__global const float* O, __global const float* dO,
                                           __global float* delta, int rows)
{
    const int r = get_global_id(0);
    if (r >= rows) return;
    float sum = 0.0f;
    for (int d = 0; d < HEAD_DIM; ++d) sum += O[(size_t)r * HEAD_DIM + d] * dO[(size_t)r * HEAD_DIM + d];
    delta[r] = sum;
}

__kernel __attribute__((reqd_work_group_size(ATTN_BR, 1, 1)))
void cyx_attention_backward_dq(__global const float* Q, __global const float* K, __global const float* V,
                               __global const float* dO, __global const float* LSE, __global const float* delta,
                               __global const float* slopes, int has_slopes,
                               __global const float* key_lengths, int has_lengths, __global float* dQ,
                               __global float* inv_mass,
                               int B, int H, int KVH, int Sq, int Sk, int q_offset,
                               int causal, int window, float softcap, float scale, float dropout, ulong seed)
{
    __local float Ks[ATTN_BC][HEAD_DIM];
    __local float Vs[ATTN_BC][HEAD_DIM];
    const int lid = get_local_id(0);
    const int h = get_group_id(1);
    const int b = get_group_id(2);
    const int kvh = h / (H / KVH);
    const int row = get_group_id(0) * ATTN_BR + lid;
    const bool active = row < Sq;
    const int qpos = row + q_offset;
    const size_t row_index = ((size_t)h * B + b) * Sq + row;
    const size_t q_base = row_index * HEAD_DIM;
    const size_t kv_base = ((size_t)kvh * B + b) * Sk * HEAD_DIM;
    float q[HEAD_DIM], go[HEAD_DIM], dq[HEAD_DIM];
    for (int d = 0; d < HEAD_DIM; ++d) {
        q[d] = active ? Q[q_base + d] : 0.0f;
        go[d] = active ? dO[q_base + d] : 0.0f;
        dq[d] = 0.0f;
    }
    const float lse = active ? LSE[row_index] : 0.0f;
    const float dl = active ? delta[row_index] : 0.0f;
    // LSE = max + log(sum) can lose the log term when max is large.
    // Recover the common normalization factor before applying dropout.
    float mass = 0.0f;
    const float slope = has_slopes ? slopes[h] : 0.0f;
    const int k_limit = has_lengths ? min(Sk, (int)key_lengths[b]) : Sk;
    const int first_q = get_group_id(0) * ATTN_BR + q_offset;
    const int last_q = min(Sq, (int)(get_group_id(0) + 1) * ATTN_BR) - 1 + q_offset;
    const int k_end = causal ? min(k_limit, last_q + 1) : k_limit;
    int k_begin = window > 0 ? max(0, first_q - window + 1) : 0;
    k_begin = (k_begin / ATTN_BC) * ATTN_BC;
    for (int k0 = k_begin; k0 < k_end; k0 += ATTN_BC) {
        for (int idx = lid; idx < ATTN_BC * HEAD_DIM; idx += ATTN_BR) {
            const int j = idx / HEAD_DIM;
            const int d = idx - j * HEAD_DIM;
            const int key = k0 + j;
            const bool in = key < Sk;
            Ks[j][d] = in ? K[kv_base + (size_t)key * HEAD_DIM + d] : 0.0f;
            Vs[j][d] = in ? V[kv_base + (size_t)key * HEAD_DIM + d] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (active && lse > -INFINITY) {
            for (int j = 0; j < ATTN_BC; ++j) {
                const int key = k0 + j;
                const bool valid = key < k_limit && (!causal || key <= qpos) && (window <= 0 || qpos - key < window);
                if (!valid) continue;
                float dot = 0.0f, dp = 0.0f;
                for (int d = 0; d < HEAD_DIM; ++d) { dot += q[d] * Ks[j][d]; dp += go[d] * Vs[j][d]; }
                float t;
                const float x = cyx_score(dot, scale, softcap, has_slopes ? slope * (float)(key - qpos) : 0.0f, &t);
                const float p = exp(x - lse);
                mass += p;
                const float keep = cyx_keep(seed, (((ulong)b * H + h) * Sq + row) * Sk + key, dropout);
                float ds = p * (dp * keep - dl);
                if (softcap > 0.0f) ds *= (1.0f - t * t);
                ds *= scale;
                for (int d = 0; d < HEAD_DIM; ++d) dq[d] += ds * Ks[j][d];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (active) {
        const float inv = mass > 0.0f ? 1.0f / mass : (mass == 0.0f ? 0.0f : mass);
        inv_mass[row_index] = inv;
        for (int d = 0; d < HEAD_DIM; ++d) dQ[q_base + d] = dq[d] * inv;
    }
}

__kernel __attribute__((reqd_work_group_size(ATTN_BR, 1, 1)))
void cyx_attention_backward_dkdv(__global const float* Q, __global const float* K, __global const float* V,
                                 __global const float* dO, __global const float* LSE, __global const float* delta,
                                 __global const float* slopes, int has_slopes,
                                 __global const float* key_lengths, int has_lengths,
                                 __global float* dK, __global float* dV,
                                 __global const float* inv_mass,
                                 int B, int H, int KVH, int Sq, int Sk, int q_offset,
                                 int causal, int window, float softcap, float scale, float dropout, ulong seed)
{
    __local float Qs[ATTN_BC][HEAD_DIM];
    __local float Gs[ATTN_BC][HEAD_DIM];
    __local float Ls[ATTN_BC];
    __local float Ds[ATTN_BC];
    __local float invs[ATTN_BC];
    const int lid = get_local_id(0);
    const int kvh = get_group_id(1);
    const int b = get_group_id(2);
    const int key = get_group_id(0) * ATTN_BR + lid;
    const int k_limit = has_lengths ? min(Sk, (int)key_lengths[b]) : Sk;
    const bool active = key < Sk;
    const bool real_key = key < k_limit;  // a padded key keeps dK = dV = 0
    const size_t k_base = (((size_t)kvh * B + b) * Sk + key) * HEAD_DIM;
    float k[HEAD_DIM], v[HEAD_DIM], dk[HEAD_DIM], dv[HEAD_DIM];
    for (int d = 0; d < HEAD_DIM; ++d) {
        k[d] = active ? K[k_base + d] : 0.0f;
        v[d] = active ? V[k_base + d] : 0.0f;
        dk[d] = 0.0f;
        dv[d] = 0.0f;
    }
    const int groups = H / KVH;
    const int first_key = get_group_id(0) * ATTN_BR;
    const int last_key = min(Sk, (int)(get_group_id(0) + 1) * ATTN_BR) - 1;
    int q_begin = causal ? max(0, first_key - q_offset) : 0;
    q_begin = (q_begin / ATTN_BC) * ATTN_BC;
    // A work-group of padded keys only has nothing to add (the same for the
    // whole group: one batch row).
    const int q_end = first_key >= k_limit ? 0 :
        window > 0 ? (int)min((long)Sq, (long)last_key + window - q_offset) : Sq;
    for (int g = 0; g < groups; ++g) {
        const int h = kvh * groups + g;
        const float slope = has_slopes ? slopes[h] : 0.0f;
        const size_t head_rows = ((size_t)h * B + b) * Sq;
        for (int i0 = q_begin; i0 < q_end; i0 += ATTN_BC) {
            for (int idx = lid; idx < ATTN_BC * HEAD_DIM; idx += ATTN_BR) {
                const int i = idx / HEAD_DIM;
                const int d = idx - i * HEAD_DIM;
                const int row = i0 + i;
                const bool in = row < Sq;
                Qs[i][d] = in ? Q[(head_rows + row) * HEAD_DIM + d] : 0.0f;
                Gs[i][d] = in ? dO[(head_rows + row) * HEAD_DIM + d] : 0.0f;
            }
            for (int i = lid; i < ATTN_BC; i += ATTN_BR) {
                const int row = i0 + i;
                Ls[i] = row < Sq ? LSE[head_rows + row] : -INFINITY;
                Ds[i] = row < Sq ? delta[head_rows + row] : 0.0f;
                invs[i] = row < Sq ? inv_mass[head_rows + row] : 0.0f;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (real_key) {
                for (int i = 0; i < ATTN_BC; ++i) {
                    const int row = i0 + i;
                    const int qpos = row + q_offset;
                    const bool valid = row < Sq && Ls[i] > -INFINITY && (!causal || key <= qpos) &&
                                       (window <= 0 || qpos - key < window);
                    if (!valid) continue;
                    float dot = 0.0f, dp = 0.0f;
                    for (int d = 0; d < HEAD_DIM; ++d) { dot += Qs[i][d] * k[d]; dp += Gs[i][d] * v[d]; }
                    float t;
                    const float x = cyx_score(dot, scale, softcap, has_slopes ? slope * (float)(key - qpos) : 0.0f, &t);
                    const float p = exp(x - Ls[i]) * invs[i];
                    const float keep = cyx_keep(seed, (((ulong)b * H + h) * Sq + row) * Sk + key, dropout);
                    float ds = p * (dp * keep - Ds[i]);
                    if (softcap > 0.0f) ds *= (1.0f - t * t);
                    ds *= scale;
                    const float pk = p * keep;
                    for (int d = 0; d < HEAD_DIM; ++d) {
                        dv[d] += pk * Gs[i][d];
                        dk[d] += ds * Qs[i][d];
                    }
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
    if (active) {
        for (int d = 0; d < HEAD_DIM; ++d) { dK[k_base + d] = dk[d]; dV[k_base + d] = dv[d]; }
    }
}
)CLC";

// PPO's kernels, the CUDA tenant's algorithms (nvidia_cublas_provider.cpp,
// kPpoKernelSource) in OpenCL C: the rollout step's sampling (one work-item
// per row), the minibatch loss with every gradient and the six statistics
// (one work-group: its sums run in a fixed order) and the advantages, GAE
// (one work-item per copy). Arrays are semantic, the first dimension fastest:
// head [rows, W] is head[r + k * rows]. The draws use the CUDA tenant's
// counter-based hash, so a seed gives both the same uniforms bit for bit.
constexpr const char* kPpoKernelSource = R"CLC(
#define PPO_LOG_SQRT_2PI 0.91893853320467274178f

ulong ppo_mix(ulong z) {
    z += 0x9E3779B97F4A7C15UL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
    return z ^ (z >> 31);
}
// Uniform in (0, 1): 24 bits, never 0 or 1
float ppo_uniform(ulong seed, ulong i) {
    const ulong h = ppo_mix(seed ^ ppo_mix(i));
    return ((float)(h >> 40) + 0.5f) * (1.0f / 16777216.0f);
}

// out: the values [rows], the log-probabilities [rows], then the actions row
// by row ([rows] indices, or [rows, width] with the actions fastest).
// log_std is unused (may be null) for a categorical policy.
__kernel void cyx_ppo_sample(__global const float* head, __global const float* value,
                             __global const float* log_std, __global float* out,
                             const int rows, const int width, const int discrete, const ulong seed) {
    const int r = get_global_id(0);
    if (r >= rows) return;
    out[r] = value[r];
    if (discrete) {
        float m = -FLT_MAX;
        for (int k = 0; k < width; ++k) m = fmax(m, head[r + k * rows]);
        float s = 0.0f;
        for (int k = 0; k < width; ++k) s += exp(head[r + k * rows] - m);
        const float lse = log(s);
        int best = 0;
        float best_score = -FLT_MAX;
        for (int k = 0; k < width; ++k) {
            // Gumbel-max: argmax(log p - log(-log u)) is a draw from p
            const float u = ppo_uniform(seed, (ulong)r * width + k);
            const float score = (head[r + k * rows] - m - lse) - log(-log(u));
            if (score > best_score) { best_score = score; best = k; }
        }
        out[rows + r] = head[r + best * rows] - m - lse;
        out[2 * rows + r] = (float)best;
    } else {
        float lp = 0.0f;
        for (int j = 0; j < width; ++j) {
            // Box-Muller from two hashed uniforms
            const ulong i = 2UL * ((ulong)r * width + j);
            const float u1 = ppo_uniform(seed, i), u2 = ppo_uniform(seed, i + 1);
            const float z = sqrt(-2.0f * log(u1)) * cospi(2.0f * u2);
            const float ls = log_std[j];
            out[2 * rows + r * width + j] = head[r + j * rows] + z * exp(ls);
            lp += -0.5f * z * z - ls - PPO_LOG_SQRT_2PI;
        }
        out[rows + r] = lp;
    }
}

// The work-group's sum of v; every work-item calls it (it holds barriers).
// The group's size is a power of two.
float ppo_group_sum(float v, __local float* sh) {
    const int t = get_local_id(0);
    sh[t] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = get_local_size(0) / 2; s > 0; s >>= 1) {
        if (t < s) sh[t] += sh[t + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float total = sh[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    return total;
}

// d(policy_loss) / d(log_prob) of one row, with the clipped surrogate's
// terms: torch.minimum sends a tie's gradient half to each side; clamp passes
// it inside [1 - c, 1 + c], ends included
float ppo_dlogp(float adv, float ratio, float clip, float b) {
    const float s1 = adv * ratio;
    const float s2 = adv * fmin(fmax(ratio, 1.0f - clip), 1.0f + clip);
    const float tie = s1 == s2 ? 1.0f : 0.0f;
    const float w1 = (s1 < s2 ? 1.0f : 0.0f) + 0.5f * tie;
    const float w2 = (s2 < s1 ? 1.0f : 0.0f) + 0.5f * tie;
    const float inside = (ratio >= 1.0f - clip && ratio <= 1.0f + clip) ? 1.0f : 0.0f;
    return -(adv * (w1 + w2 * inside) * ratio) / b;
}

// One work-group. stats: loss, policy_loss, value_loss, entropy_loss,
// approx_kl, clip_fraction. log_std and grad_log_std are unused (may be null)
// for a categorical policy.
__kernel void cyx_ppo_loss(__global const float* head, __global const float* value,
                           __global const float* actions, __global const float* old_lp,
                           __global const float* adv_in, __global const float* returns,
                           __global const float* old_values, __global const float* log_std,
                           __global float* grad_head, __global float* grad_value,
                           __global float* log_prob, __global float* stats,
                           __global float* grad_log_std, const int rows, const int width, const int discrete,
                           const float clip, const float clip_vf, const float ent_coef, const float vf_coef,
                           const int normalize, __local float* sh) {
    const int t = get_local_id(0), threads = get_local_size(0);
    const float b = (float)rows;
    // Advantage normalisation (unbiased std), as SB3
    float mean = 0.0f, inv_std = 1.0f;
    if (normalize && rows > 1) {
        float s = 0.0f;
        for (int r = t; r < rows; r += threads) s += adv_in[r];
        mean = ppo_group_sum(s, sh) / b;
        float q = 0.0f;
        for (int r = t; r < rows; r += threads) { const float c = adv_in[r] - mean; q += c * c; }
        inv_std = 1.0f / (sqrt(ppo_group_sum(q, sh) / (b - 1.0f)) + 1e-8f);
    }
    float pol = 0.0f, val = 0.0f, kl = 0.0f, clipped_rows = 0.0f, ent = 0.0f;
    for (int r = t; r < rows; r += threads) {
        const float adv = (adv_in[r] - mean) * inv_std;
        float lp = 0.0f, m = 0.0f, lse = 0.0f, h = 0.0f;
        int a = 0;
        if (discrete) {
            m = -FLT_MAX;
            for (int k = 0; k < width; ++k) m = fmax(m, head[r + k * rows]);
            float s = 0.0f;
            for (int k = 0; k < width; ++k) s += exp(head[r + k * rows] - m);
            lse = log(s);
            a = (int)rint(actions[r]);
            // An index outside the choices has no probability (the ArrayFire path's one-hot is all zero)
            lp = (a >= 0 && a < width) ? head[r + a * rows] - m - lse : 0.0f;
            for (int k = 0; k < width; ++k) {
                const float lpk = head[r + k * rows] - m - lse;
                h -= exp(lpk) * lpk;
            }
            ent += h;
        } else {
            for (int j = 0; j < width; ++j) {
                const float ls = log_std[j];
                const float d = actions[r + j * rows] - head[r + j * rows];
                lp += -0.5f * d * d * exp(-2.0f * ls) - ls - PPO_LOG_SQRT_2PI;
            }
        }
        log_prob[r] = lp;
        const float log_ratio = lp - old_lp[r];
        const float ratio = exp(log_ratio);
        pol += fmin(adv * ratio, adv * fmin(fmax(ratio, 1.0f - clip), 1.0f + clip));
        const float dlogp = ppo_dlogp(adv, ratio, clip, b);
        kl += (ratio - 1.0f) - log_ratio;
        clipped_rows += fabs(ratio - 1.0f) > clip ? 1.0f : 0.0f;
        float predicted = value[r], pass = 1.0f;
        if (clip_vf > 0.0f) {
            const float delta = value[r] - old_values[r];
            predicted = old_values[r] + fmin(fmax(delta, -clip_vf), clip_vf);
            pass = (delta >= -clip_vf && delta <= clip_vf) ? 1.0f : 0.0f;
        }
        const float error = predicted - returns[r];
        val += error * error;
        grad_value[r] = vf_coef * 2.0f * error * pass / b;
        if (discrete) {
            for (int k = 0; k < width; ++k) {
                const float lpk = head[r + k * rows] - m - lse;
                const float p = exp(lpk);
                const float onehot = k == a ? 1.0f : 0.0f;
                // d log_prob / d logits = one_hot - p; d entropy / d logits = -p (log p + H)
                grad_head[r + k * rows] = dlogp * (onehot - p) + ent_coef * p * (lpk + h) / b;
            }
        } else {
            for (int j = 0; j < width; ++j) {
                const float d = actions[r + j * rows] - head[r + j * rows];
                grad_head[r + j * rows] = dlogp * d * exp(-2.0f * log_std[j]);
            }
        }
    }
    const float policy_loss = -ppo_group_sum(pol, sh) / b;
    const float value_loss = ppo_group_sum(val, sh) / b;
    const float approx_kl = ppo_group_sum(kl, sh) / b;
    const float clip_fraction = ppo_group_sum(clipped_rows, sh) / b;
    float entropy_loss = 0.0f;
    if (discrete) {
        entropy_loss = -ppo_group_sum(ent, sh) / b;
    } else {
        float e = 0.0f;
        for (int j = 0; j < width; ++j) e += 0.5f + PPO_LOG_SQRT_2PI + log_std[j];
        entropy_loss = -e;
        // d loss / d log_std_j = sum over rows of dlogp (d^2 / var - 1), minus ent_coef
        for (int j = 0; j < width; ++j) {
            float g = 0.0f;
            for (int r = t; r < rows; r += threads) {
                const float adv = (adv_in[r] - mean) * inv_std;
                const float ratio = exp(log_prob[r] - old_lp[r]);
                const float dlogp = ppo_dlogp(adv, ratio, clip, b);
                const float d = actions[r + j * rows] - head[r + j * rows];
                g += dlogp * (d * d * exp(-2.0f * log_std[j]) - 1.0f);
            }
            const float total = ppo_group_sum(g, sh);
            if (t == 0) grad_log_std[j] = total - ent_coef;
        }
    }
    if (t == 0) {
        stats[0] = policy_loss + ent_coef * entropy_loss + vf_coef * value_loss;
        stats[1] = policy_loss;
        stats[2] = value_loss;
        stats[3] = entropy_loss;
        stats[4] = approx_kl;
        stats[5] = clip_fraction;
    }
}

// The advantages: one work-item per copy, backwards over the steps
// [t_begin, t_end) of [steps, copies] arrays (steps fastest). A call is split
// into launches from the last step back (see ExecutePpo); a launch that
// does not end at the last step starts from the advantage and value one step
// later, which the launch before it wrote.
__kernel void cyx_ppo_gae(__global const float* rewards, __global const float* values,
                          __global const float* dones, __global const float* last_values,
                          __global float* advantages, __global float* returns,
                          const int steps, const int copies, const int t_begin, const int t_end,
                          const float gamma, const float lambda) {
    const int n = get_global_id(0);
    if (n >= copies) return;
    const int base = n * steps;
    float next_value = t_end == steps ? last_values[n] : values[base + t_end];
    float gae = t_end == steps ? 0.0f : advantages[base + t_end];
    for (int t = t_end - 1; t >= t_begin; --t) {
        const int i = base + t;
        const float value = values[i];
        const float not_done = 1.0f - dones[i];
        const float delta = rewards[i] + gamma * next_value * not_done - value;
        gae = delta + gamma * lambda * not_done * gae;
        advantages[i] = gae;
        returns[i] = gae + value;
        next_value = value;
    }
}
)CLC";

// The joint Adam step, the CUDA tenant's algorithm (nvidia_cublas_provider.cpp,
// kAdamKernelSource) in OpenCL C. An OpenCL 1.2 kernel takes each buffer as
// an argument of its own (no table of pointers), and its arguments may be
// held to 1,024 bytes in all: so the sum of squares takes every gradient (up
// to 32, two arguments each) in one launch, and the update up to
// kAdamApplyTensors tensors (eight arguments each) per launch. The sum of
// squares leaves one partial per work-group of each tensor, from a fixed
// range, so its order does not change between runs; every work-group of the
// update merges the partials in the same order and takes the clip's scale.
// Arrays are flat; a tensor's seven arrays have the same count.
constexpr size_t kAdamSumsqTensors = 32;  // the gradients cyx_adam_sumsq lists
constexpr size_t kAdamApplyTensors = 8;   // the tensors cyx_adam_apply lists
constexpr size_t kAdamSumsqGroups = 8;    // work-groups per tensor in the sum of squares
constexpr size_t kAdamApplyGroups = 64;   // at most, per tensor in the update
constexpr size_t kAdamPartials = kAdamSumsqTensors * kAdamSumsqGroups;
constexpr size_t kAdamWorkspaceBytes = kAdamPartials * sizeof(cl_float2);
static_assert(kAdamSumsqTensors == NeuralOpRequest::kMaxAdamTensors, "kernel and request limits differ");
constexpr const char* kAdamKernelSource = R"CLC(
// A partial (peak, ssq) represents peak^2 * ssq. Only square ratios
// bounded by one, even on devices without double precision. NaN wins
// over infinity, and neither zero nor infinity is divided by itself.
float2 adam_merge(float2 a, float2 b) {
    if (isnan(a.x) || b.x == 0.0f) return a;
    if (isnan(b.x) || a.x == 0.0f) return b;
    if (a.x < b.x) {
        const float2 tmp = a;
        a = b;
        b = tmp;
    }
    if (isinf(a.x)) return a;
    const float ratio = b.x / a.x;
    return (float2)(a.x, a.y + (b.y * ratio) * ratio);
}

// The work-group's combined partial. Every work-item calls it (it holds barriers).
// The group's size is a power of two.
float2 adam_group_sum(float2 v, __local float2* sh, int active) {
    const int t = get_local_id(0);
    sh[t] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = get_local_size(0) / 2; s > 0; s >>= 1) {
        // Zero-filled lanes beyond active cannot affect these levels.
        // active is uniform, so the whole group skips the same barriers.
        if (s >= active) continue;
        if (t < s) sh[t] = adam_merge(sh[t], sh[t + s]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float2 total = sh[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    return total;
}

#define ADAM_G(i) __global const float* g##i, const long n##i
#define ADAM_PICK_G(i) case i: g = g##i; n = n##i; break;

// Range [groups x local, tensors], work-groups [local, 1]: one partial sum of
// squares per work-group of each tensor, partial[t * groups + group]. Unused
// gradients are null with a count of 0.
__kernel void cyx_adam_sumsq(ADAM_G(0), ADAM_G(1), ADAM_G(2), ADAM_G(3), ADAM_G(4), ADAM_G(5), ADAM_G(6), ADAM_G(7),
                             ADAM_G(8), ADAM_G(9), ADAM_G(10), ADAM_G(11), ADAM_G(12), ADAM_G(13), ADAM_G(14),
                             ADAM_G(15), ADAM_G(16), ADAM_G(17), ADAM_G(18), ADAM_G(19), ADAM_G(20), ADAM_G(21),
                             ADAM_G(22), ADAM_G(23), ADAM_G(24), ADAM_G(25), ADAM_G(26), ADAM_G(27), ADAM_G(28),
                             ADAM_G(29), ADAM_G(30), ADAM_G(31), __global float2* partial, __local float2* sh) {
    const int t = (int)get_group_id(1);
    __global const float* g = 0;
    long n = 0;
    switch (t) {
        ADAM_PICK_G(0) ADAM_PICK_G(1) ADAM_PICK_G(2) ADAM_PICK_G(3) ADAM_PICK_G(4) ADAM_PICK_G(5) ADAM_PICK_G(6)
        ADAM_PICK_G(7) ADAM_PICK_G(8) ADAM_PICK_G(9) ADAM_PICK_G(10) ADAM_PICK_G(11) ADAM_PICK_G(12) ADAM_PICK_G(13)
        ADAM_PICK_G(14) ADAM_PICK_G(15) ADAM_PICK_G(16) ADAM_PICK_G(17) ADAM_PICK_G(18) ADAM_PICK_G(19) ADAM_PICK_G(20)
        ADAM_PICK_G(21) ADAM_PICK_G(22) ADAM_PICK_G(23) ADAM_PICK_G(24) ADAM_PICK_G(25) ADAM_PICK_G(26) ADAM_PICK_G(27)
        ADAM_PICK_G(28) ADAM_PICK_G(29) ADAM_PICK_G(30) ADAM_PICK_G(31)
    }
    const long first = (long)(get_group_id(0) * get_local_size(0));
    const size_t slot = t * get_num_groups(0) + get_group_id(0);
    if (first >= n) {
        // The apply kernel still visits this slot. Clear stale scratch.
        if (get_local_id(0) == 0) partial[slot] = (float2)(0.0f);
        return;
    }
    float2 acc = (float2)(0.0f);
    for (long k = get_global_id(0); k < n; k += get_global_size(0))
        acc = adam_merge(acc, (float2)(fabs(g[k]), 1.0f));
    const int active = (int)min((long)get_local_size(0), n - first);
    const float2 total = adam_group_sum(acc, sh, active);
    if (get_local_id(0) == 0) partial[slot] = total;
}

#define ADAM_T(i) __global const float* p##i, __global const float* g##i, __global const float* m##i, \
                  __global const float* v##i, __global float* po##i, __global float* mo##i, __global float* vo##i, \
                  const long n##i
#define ADAM_PICK_T(i) case i: p = p##i; g = g##i; m = m##i; v = v##i; po = po##i; mo = mo##i; vo = vo##i; n = n##i; break;

// Range [groups x local, tensors of this launch], work-groups [local, 1].
// `partials` sums of squares from cyx_adam_sumsq when max_norm > 0 (else
// none, and no clip). Unused tensors are null with a count of 0. norm_out:
// null, or where the first work-group writes the norm (one launch passes it).
__kernel void cyx_adam_apply(ADAM_T(0), ADAM_T(1), ADAM_T(2), ADAM_T(3), ADAM_T(4), ADAM_T(5), ADAM_T(6), ADAM_T(7),
                             __global const float2* partial, const int partials, const float max_norm, const float lr,
                             const float b1, const float b2, const float eps, const float bc1, const float bc2,
                             __global float* norm_out, __local float2* sh) {
    __global const float *p = 0, *g = 0, *m = 0, *v = 0;
    __global float *po = 0, *mo = 0, *vo = 0;
    long n = 0;
    switch (get_group_id(1)) {
        ADAM_PICK_T(0) ADAM_PICK_T(1) ADAM_PICK_T(2) ADAM_PICK_T(3) ADAM_PICK_T(4) ADAM_PICK_T(5) ADAM_PICK_T(6)
        ADAM_PICK_T(7)
    }
    // The launch covers the largest tensor in this group of up to eight.
    // Smaller tensors need only a prefix of its work-groups. Return before
    // the reduction, uniformly for every work-item in the group.
    if ((long)(get_group_id(0) * get_local_size(0)) >= n) return;
    float scale = 1.0f;
    float divisor = 0.0f;
    if (max_norm > 0.0f) {
        float2 s = (float2)(0.0f);
        for (int i = get_local_id(0); i < partials; i += get_local_size(0)) s = adam_merge(s, partial[i]);
        const float2 total = adam_group_sum(s, sh, partials);
        const float peak = total.x;
        const float root = sqrt(total.y);
        const float norm = peak * root;
        if (norm_out && get_group_id(0) == 0 && get_group_id(1) == 0 && get_local_id(0) == 0) norm_out[0] = norm;
        // The Intel OpenCL compiler can lower the comparison to a min
        // that selects 1 for NaN. A NaN norm must reach every gradient.
        if (isnan(peak)) {
            scale = peak;
        } else if (isinf(peak)) {
            scale = 0.0f;
        } else if (peak > 1.0f) {
            // A finite input can have a norm above FLT_MAX. Compute the
            // clip in units of peak, independent of the reported norm.
            const float clipped_peak = max_norm / (root + 1e-6f / peak);
            scale = fmin(1.0f, clipped_peak / peak);
            if (scale < FLT_MIN) {
                // Some devices flush a subnormal coefficient to zero.
                divisor = peak;
                scale = clipped_peak;
            }
        } else {
            scale = fmin(1.0f, max_norm / (norm + 1e-6f));
        }
    }
    for (long k = get_global_id(0); k < n; k += get_global_size(0)) {
        const float gk = (divisor > 0.0f ? g[k] / divisor : g[k]) * scale;
        const float mk = b1 * m[k] + (1.0f - b1) * gk;
        const float vk = b2 * v[k] + (1.0f - b2) * gk * gk;
        mo[k] = mk;
        vo[k] = vk;
        po[k] = p[k] - lr * (mk / bc1) / (sqrt(vk / bc2) + eps);
    }
}
)CLC";

// The small networks whole (NeuralOp::MlpForward / MlpBackward), the CUDA
// tenant's algorithms (nvidia_cublas_provider.cpp, kMlpKernelSource) in
// OpenCL C: the forward carries MLP_RB rows per work-group through every
// layer, their activations in local memory; the backward's first kernel
// gives every layer's deltas (and the input's gradient), its second the
// weights' and biases' gradients, each a sum over the rows in row order.
// An OpenCL 1.2 kernel takes each buffer as an argument of its own (no table
// of pointers), and its arguments may be held to 1,024 bytes in all: so each
// kernel lists every buffer of the contract's largest call (two networks of
// up to 8 layers) with the unused ones null, and each network's shape as a
// struct of 29 numbers passed by value. The largest list, the forward's, is
// 544 bytes (kMlpForwardArgBytes), so a call is one launch forward and two
// backward (one without the parameters' gradients), as on CUDA. Arrays are
// the semantic [rows, width] arrays, element (r, j) at r + j * rows; weights
// [out, in]. Activation codes are NeuralActivation's values. Above the
// ceiling's work (opencl_mlp_ceiling.h) a call is declined: the row-order
// sums make large calls slower than ArrayFire.
constexpr size_t kMlpRowsPerGroup = 4;   // MLP_RB
constexpr size_t kMlpGradTile = 16;      // MLP_GT: the gradient kernel's work-group is MLP_GT x MLP_GT
constexpr size_t kMlpTileFloats = 33;    // MLP_TU_PAD: local floats per input of the deltas' weight tile
constexpr size_t kMlpMostThreads = 256;  // the forward's and the deltas' work-groups, at most
constexpr size_t kMlpLayers = NeuralOpRequest::kMaxMlpLayers;
// A network's shape, as the kernels' MlpShape (same order and types)
struct MlpShapeCl {
    cl_int layers = 0;
    cl_int widths[kMlpLayers + 1] = {};
    cl_int acts[kMlpLayers] = {};
    cl_int zoff[kMlpLayers + 1] = {};  // where each layer's pre-activations start in Z; zoff[layers]: Z's width
    cl_float slope = 0.01f;
    cl_float alpha = 1.0f;
};
static_assert(sizeof(MlpShapeCl) == 29 * 4, "the kernels' MlpShape is 29 four-byte numbers");
static_assert(kMlpLayers == 8, "the kernels list 8 layers per network");
// Each kernel's arguments, buffers and local memory at 8 bytes each (a 64-bit
// device's handle): within the 1,024 bytes every OpenCL device takes
constexpr size_t kClHandleBytes = 8;
constexpr size_t kMlpForwardArgBytes =
    (1 + 4 * kMlpLayers + 4 + 1) * kClHandleBytes + 2 * sizeof(MlpShapeCl) + 2 * sizeof(cl_int);
constexpr size_t kMlpDeltasArgBytes =
    (2 * kMlpLayers + 7 + 1) * kClHandleBytes + 2 * sizeof(MlpShapeCl) + 3 * sizeof(cl_int);
constexpr size_t kMlpGradsArgBytes = (4 + 4 * kMlpLayers) * kClHandleBytes + 2 * sizeof(MlpShapeCl) + 2 * sizeof(cl_int);
static_assert(kMlpForwardArgBytes == 544 && kMlpDeltasArgBytes <= 544 && kMlpGradsArgBytes <= 544,
              "the forward's argument list is the largest");
static_assert(kMlpForwardArgBytes <= 1024, "one launch per kernel takes every buffer of the largest call");
constexpr const char* kMlpKernelSource = R"CLC(
#define MLP_RB 4
#define MLP_TU 32
#define MLP_TU_PAD 33
#define MLP_GT 16
#define MLP_GR 32
typedef struct {
    int layers;
    int widths[9];
    int acts[8];
    int zoff[9];
    float slope;
    float alpha;
} MlpShape;

// Eight buffers p0 ... p7, one per layer, and the one for layer l
#define MLP_LIST(T, p) T p##0, T p##1, T p##2, T p##3, T p##4, T p##5, T p##6, T p##7
#define MLP_ARGS(p) p##0, p##1, p##2, p##3, p##4, p##5, p##6, p##7
__global const float* mlp_in(int l, MLP_LIST(__global const float*, p)) {
    switch (l) {
    case 0: return p0; case 1: return p1; case 2: return p2; case 3: return p3;
    case 4: return p4; case 5: return p5; case 6: return p6; default: return p7;
    }
}
__global float* mlp_out(int l, MLP_LIST(__global float*, p)) {
    switch (l) {
    case 0: return p0; case 1: return p1; case 2: return p2; case 3: return p3;
    case 4: return p4; case 5: return p5; case 6: return p6; default: return p7;
    }
}

float mlp_sigmoid(float z) { return 1.0f / (1.0f + exp(-z)); }

float mlp_act(int a, float z, float slope, float alpha) {
    switch (a) {
    case 1: return z > 0.0f ? z : 0.0f;
    case 2: { const float k = 0.7978845608028654f * (z + 0.044715f * z * z * z);
              return 0.5f * z * (1.0f + tanh(k)); }
    case 3: return z * mlp_sigmoid(z);
    case 4: return z > 0.0f ? z : alpha * (exp(z) - 1.0f);
    case 5: return 1.0507009873554805f * (z > 0.0f ? z : 1.6732632423543772f * (exp(z) - 1.0f));
    case 7: return tanh(z);
    case 8: return mlp_sigmoid(z);
    case 9: return z > 0.0f ? z : slope * z;
    default: return z;
    }
}

float mlp_dact(int a, float z, float slope, float alpha) {
    switch (a) {
    case 1: return z > 0.0f ? 1.0f : 0.0f;
    case 2: { const float c = 0.7978845608028654f;
              const float t = tanh(c * (z + 0.044715f * z * z * z));
              return 0.5f * (1.0f + t) + 0.5f * z * (1.0f - t * t) * c * (1.0f + 3.0f * 0.044715f * z * z); }
    case 3: { const float s = mlp_sigmoid(z); return s * (1.0f + z * (1.0f - s)); }
    case 4: return z > 0.0f ? 1.0f : alpha * exp(z);
    case 5: return 1.0507009873554805f * (z > 0.0f ? 1.0f : 1.6732632423543772f * exp(z));
    case 7: { const float t = tanh(z); return 1.0f - t * t; }
    case 8: { const float s = mlp_sigmoid(z); return s * (1.0f - s); }
    case 9: return z > 0.0f ? 1.0f : slope;
    default: return 1.0f;
    }
}

// Range [row groups x local, networks], work-groups [local, 1]: Y (and Z, the
// pre-activations, when z is not null) of network get_group_id(1) for MLP_RB
// rows per work-group. Local memory: 2 * MLP_RB * maxw floats, maxw the
// widest of the input and the layers.
__kernel void cyx_mlp_forward(__global const float* x,
                              MLP_LIST(__global const float*, wa), MLP_LIST(__global const float*, ba),
                              MLP_LIST(__global const float*, wb), MLP_LIST(__global const float*, bb),
                              __global float* ya, __global float* yb, __global float* za, __global float* zb,
                              const MlpShape sa, const MlpShape sb, const int rows, const int maxw,
                              __local float* sh) {
    const int n = (int)get_group_id(1);
    const MlpShape s = n ? sb : sa;
    __global float* y = n ? yb : ya;
    __global float* z = n ? zb : za;
    __local float* cur = sh;
    __local float* nxt = sh + MLP_RB * maxw;
    const int t = (int)get_local_id(0), threads = (int)get_local_size(0);
    const int r0 = (int)get_group_id(0) * MLP_RB;
    const int nr = min(MLP_RB, rows - r0);
    const int w0 = s.widths[0];
    for (int k = t; k < MLP_RB * w0; k += threads) {
        const int rb = k / w0, i = k - rb * w0;
        cur[rb * maxw + i] = rb < nr ? x[(r0 + rb) + (size_t)i * rows] : 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int l = 0; l < s.layers; ++l) {
        const int win = s.widths[l], wout = s.widths[l + 1];
        __global const float* W = n ? mlp_in(l, MLP_ARGS(wb)) : mlp_in(l, MLP_ARGS(wa));
        __global const float* B = n ? mlp_in(l, MLP_ARGS(bb)) : mlp_in(l, MLP_ARGS(ba));
        for (int u = t; u < wout; u += threads) {
            const float bias = B[u];
            float acc[MLP_RB];
            for (int rb = 0; rb < MLP_RB; ++rb) acc[rb] = bias;
            for (int i = 0; i < win; ++i) {
                const float wv = W[u + (size_t)i * wout];
                for (int rb = 0; rb < MLP_RB; ++rb) acc[rb] += cur[rb * maxw + i] * wv;
            }
            for (int rb = 0; rb < MLP_RB; ++rb) {
                float a = 0.0f;
                if (rb < nr) {
                    if (z) z[(r0 + rb) + (size_t)(s.zoff[l] + u) * rows] = acc[rb];
                    a = mlp_act(s.acts[l], acc[rb], s.slope, s.alpha);
                    if (l + 1 == s.layers) y[(r0 + rb) + (size_t)u * rows] = a;
                }
                nxt[rb * maxw + u] = a;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        __local float* swap = cur;
        cur = nxt;
        nxt = swap;
    }
}

// Same range: every layer's delta (dLoss/dZ) from dY for MLP_RB rows per
// work-group, and the input's gradient W_1^T * delta_1 when dx is not null.
// The deltas go to `delta` unit-fastest, delta[(zoff + u) + r * zwidth], the
// first network's [rows, its Z width] before the second's, so the gradient
// kernel's reads coalesce. W^T * delta reads the weights through a local tile
// of MLP_TU units x ic inputs, ic inputs at a time, one work-item each (ic <=
// the work-group's size); each input's sum runs over the units in the same
// order whatever ic is. Local memory: 2 * MLP_RB * maxw + MLP_TU_PAD * ic
// floats, maxw the widest layer (not the input).
__kernel void cyx_mlp_deltas(MLP_LIST(__global const float*, wa), MLP_LIST(__global const float*, wb),
                             __global const float* za, __global const float* zb,
                             __global const float* dya, __global const float* dyb, __global float* delta,
                             __global float* dxa, __global float* dxb, const MlpShape sa, const MlpShape sb,
                             const int rows, const int maxw, const int ic, __local float* sh) {
    const int n = (int)get_group_id(1);
    const MlpShape s = n ? sb : sa;
    __global const float* z = n ? zb : za;
    __global const float* dy = n ? dyb : dya;
    __global float* d = delta + (n ? (size_t)rows * sa.zoff[sa.layers] : 0);
    __local float* cur = sh;
    __local float* nxt = sh + MLP_RB * maxw;
    __local float* tile = sh + 2 * MLP_RB * maxw;
    const int t = (int)get_local_id(0), threads = (int)get_local_size(0);
    const int r0 = (int)get_group_id(0) * MLP_RB;
    const int nr = min(MLP_RB, rows - r0);
    const int L = s.layers;
    const int zw = s.zoff[L];
    const int wl = s.widths[L];
    for (int k = t; k < MLP_RB * wl; k += threads) {
        const int rb = k / wl, u = k - rb * wl;
        float dv = 0.0f;
        if (rb < nr) {
            const size_t zi = (r0 + rb) + (size_t)(s.zoff[L - 1] + u) * rows;
            dv = dy[(r0 + rb) + (size_t)u * rows] * mlp_dact(s.acts[L - 1], z[zi], s.slope, s.alpha);
            d[(s.zoff[L - 1] + u) + (size_t)(r0 + rb) * zw] = dv;
        }
        cur[rb * maxw + u] = dv;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int l = L - 1; l >= 1; --l) {
        const int wout = s.widths[l + 1], win = s.widths[l];
        __global const float* W = n ? mlp_in(l, MLP_ARGS(wb)) : mlp_in(l, MLP_ARGS(wa));
        for (int i0 = 0; i0 < win; i0 += ic) {
            const int ci = min(ic, win - i0);
            float acc[MLP_RB];
            for (int rb = 0; rb < MLP_RB; ++rb) acc[rb] = 0.0f;
            for (int u0 = 0; u0 < wout; u0 += MLP_TU) {
                const int tu = min(MLP_TU, wout - u0);
                for (int k = t; k < MLP_TU * ci; k += threads) {
                    const int uu = k % MLP_TU, ii = k / MLP_TU;
                    tile[ii * MLP_TU_PAD + uu] = uu < tu ? W[(u0 + uu) + (size_t)(i0 + ii) * wout] : 0.0f;
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                if (t < ci) {
                    for (int uu = 0; uu < tu; ++uu) {
                        const float wv = tile[t * MLP_TU_PAD + uu];
                        for (int rb = 0; rb < MLP_RB; ++rb) acc[rb] += cur[rb * maxw + u0 + uu] * wv;
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            if (t < ci) {
                for (int rb = 0; rb < MLP_RB; ++rb) {
                    float dv = 0.0f;
                    if (rb < nr) {
                        const size_t zi = (r0 + rb) + (size_t)(s.zoff[l - 1] + i0 + t) * rows;
                        dv = acc[rb] * mlp_dact(s.acts[l - 1], z[zi], s.slope, s.alpha);
                        d[(s.zoff[l - 1] + i0 + t) + (size_t)(r0 + rb) * zw] = dv;
                    }
                    nxt[rb * maxw + i0 + t] = dv;
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        __local float* swap = cur;
        cur = nxt;
        nxt = swap;
    }
    // cur holds the first layer's deltas: dX = delta_1 * W_1 (no activation
    // before the input), in unit order
    __global float* dx = n ? dxb : dxa;
    if (dx) {
        const int w0 = s.widths[0], w1 = s.widths[1];
        __global const float* W = n ? wb0 : wa0;
        for (int i = t; i < w0; i += threads) {
            float acc[MLP_RB];
            for (int rb = 0; rb < MLP_RB; ++rb) acc[rb] = 0.0f;
            for (int u = 0; u < w1; ++u) {
                const float wv = W[u + (size_t)i * w1];
                for (int rb = 0; rb < MLP_RB; ++rb) acc[rb] += cur[rb * maxw + u] * wv;
            }
            for (int rb = 0; rb < nr; ++rb) dx[(r0 + rb) + (size_t)i * rows] = acc[rb];
        }
    }
}

// Range [tiles x MLP_GT * MLP_GT], the first network's tiles0 tiles before
// the second's: every layer's weight and bias gradients, the sums over the
// rows, one work-group per MLP_GT x MLP_GT tile of a layer's [units x (inputs
// + 1)] (the bias as the input that is always 1), the rows read MLP_GR at a
// time into local memory so that every delta and activation is read once per
// tile. Each work-item sums its weight's rows in row order (no atomics).
__kernel __attribute__((reqd_work_group_size(MLP_GT * MLP_GT, 1, 1)))
void cyx_mlp_param_grads(__global const float* x, __global const float* za, __global const float* zb,
                         __global const float* delta, MLP_LIST(__global float*, dwa), MLP_LIST(__global float*, dba),
                         MLP_LIST(__global float*, dwb), MLP_LIST(__global float*, dbb), const MlpShape sa,
                         const MlpShape sb, const int rows, const int tiles0) {
    __local float dt[MLP_GR][MLP_GT + 1];
    __local float at[MLP_GR][MLP_GT + 1];
    int b = (int)get_group_id(0);
    const int n = b < tiles0 ? 0 : 1;
    if (n == 1) b -= tiles0;
    const MlpShape s = n ? sb : sa;
    int l = 0, win = 0, wout = 0, tiles_i = 0;
    for (; l < s.layers; ++l) {
        win = s.widths[l];
        wout = s.widths[l + 1];
        tiles_i = (win + MLP_GT) / MLP_GT;  // win + 1 columns
        const int tiles = (wout + MLP_GT - 1) / MLP_GT * tiles_i;
        if (b < tiles) break;
        b -= tiles;
    }
    if (l == s.layers) return;  // the whole work-group: b is the group's
    const int u0 = b / tiles_i * MLP_GT, i0 = b % tiles_i * MLP_GT;
    const int zw = s.zoff[s.layers];
    // Unit-fastest: row r, unit u at dl[u + r * zw]
    __global const float* dl = delta + (n ? (size_t)rows * sa.zoff[sa.layers] : 0) + s.zoff[l];
    __global const float* z = n ? zb : za;
    const int act = l > 0 ? s.acts[l - 1] : 0;
    const int t = (int)get_local_id(0);
    const int tu = t % MLP_GT, ti = t / MLP_GT;
    float acc = 0.0f;
    for (int r0 = 0; r0 < rows; r0 += MLP_GR) {
        const int nr = min(MLP_GR, rows - r0);
        for (int k = t; k < MLP_GR * MLP_GT; k += MLP_GT * MLP_GT) {
            const int rr = k / MLP_GT, uu = k % MLP_GT;  // units fastest: the deltas' order
            const int u = u0 + uu;
            dt[rr][uu] = rr < nr && u < wout ? dl[u + (size_t)(r0 + rr) * zw] : 0.0f;
        }
        for (int k = t; k < MLP_GR * MLP_GT; k += MLP_GT * MLP_GT) {
            const int rr = k % MLP_GR, ii = k / MLP_GR;  // rows fastest: X's and Z's order
            const int i = i0 + ii;
            float a = 0.0f;
            if (rr < nr && i == win) a = 1.0f;
            else if (rr < nr && i < win)
                a = l == 0 ? x[(r0 + rr) + (size_t)i * rows]
                           : mlp_act(act, z[(r0 + rr) + (size_t)(s.zoff[l - 1] + i) * rows], s.slope, s.alpha);
            at[rr][ii] = a;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int rr = 0; rr < nr; ++rr) acc += dt[rr][tu] * at[rr][ti];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const int u = u0 + tu, i = i0 + ti;
    if (u >= wout) return;
    if (i < win) {
        __global float* dw = n ? mlp_out(l, MLP_ARGS(dwb)) : mlp_out(l, MLP_ARGS(dwa));
        dw[u + (size_t)i * wout] = acc;
    } else if (i == win) {
        __global float* db = n ? mlp_out(l, MLP_ARGS(dbb)) : mlp_out(l, MLP_ARGS(dba));
        db[u] = acc;
    }
}
)CLC";

// 2D convolution (NeuralOp::Conv2dForward / Conv2dBackward) by direct
// kernels that read X, Wt and dY where they are: no column matrix, no fold
// (ArrayFire's OpenCL path is columns and its own GEMMs; on CUDA the NVIDIA
// tenant's im2col and cuBLAS). The forward and the input's gradient give each
// work-item one pixel and CONV_TC channels, the weights of a block of channels
// staged in local memory; the weights' and the bias's gradient (the bias as
// one more row whose input is 1) is a sum over pixels times batch, cut into
// chunks: partial sums per chunk, each work-group adding its lanes in a fixed
// tree, then one launch that adds the chunks in order. The chunks depend on the
// shape only, so a shape's results are the same on every run. A forward is one
// launch; a backward is three (input gradient, partial sums, their reduce).
// Arrays are first-dimension-fastest, as on NeuralOpRequest: X[h + H*(w +
// W*(c + C*n))], Wt[i + k*(j + k*(c + C*co))] (i along the height),
// Y[oh + OH*(ow + OW*(co + Cout*n))].
constexpr size_t kConvTile = 8;               // CONV_TC: channels per work-item
constexpr size_t kConvWeightFloats = 2048;    // the forward's and input gradient's staged weights per block, at most
constexpr size_t kConvGroup = 128;            // the forward's and input gradient's work-groups, at most
constexpr size_t kConvPartialGroup = 256;     // the partial sums' work-groups, at most (a power of two)
constexpr size_t kConvPartialRowLanes = 64;   // rows a partial work-group sums at once, at most
constexpr size_t kConvPartialGroups = 256;    // the partial launch's work-groups the chunks aim for
constexpr size_t kConvPartialPixels = 8;      // pixels per lane in a chunk, at least
// How the weight gradient's sum over P*N pixels is cut, from the shape and the
// device's work-group alone: a shape always sums in the same order.
struct ConvPartials {
    size_t rows = 0;  // the weight gradient's, the bias one more
    size_t row_lanes = 1, pixel_lanes = 0, row_blocks = 0;
    size_t chunk = 0, chunks = 0;  // pixels in one, and how many
};

// Rows by row_lanes and pixel lanes a group, and chunks of the pixels: about
// kConvPartialGroups groups in all, each lane given at least
// kConvPartialPixels pixels.
inline ConvPartials ConvPartialsOf(const conv2d_contract::Geometry& g, bool bias, size_t partial_group) {
    ConvPartials p;
    p.rows = g.K + (bias ? 1 : 0);
    while (p.row_lanes < p.rows && p.row_lanes < std::min(kConvPartialRowLanes, partial_group)) p.row_lanes *= 2;
    p.pixel_lanes = partial_group / p.row_lanes;
    p.row_blocks = (p.rows + p.row_lanes - 1) / p.row_lanes;
    const size_t pixels = g.P * static_cast<size_t>(g.N);
    const size_t per_chunk = p.row_blocks * ((static_cast<size_t>(g.Cout) + kConvTile - 1) / kConvTile);
    const size_t chunks = std::max<size_t>(1, std::min((kConvPartialGroups + per_chunk - 1) / per_chunk,
                                                       pixels / (p.pixel_lanes * kConvPartialPixels)));
    const size_t even = (pixels + chunks - 1) / chunks;
    p.chunk = (even + p.pixel_lanes - 1) / p.pixel_lanes * p.pixel_lanes;
    p.chunks = (pixels + p.chunk - 1) / p.chunk;
    return p;
}

// The largest kernel side the provider takes stages one channel within the budget
static_assert(opencl_conv2d_limits::kLargestKernelSide * opencl_conv2d_limits::kLargestKernelSide * kConvTile <=
              kConvWeightFloats);
constexpr const char* kConvKernelSource = R"CLC(
#define CONV_TC 8

// Range [OH*OW*N rounded up to the group, ceil(Cout / CONV_TC)], groups
// [local, 1]: one output pixel and CONV_TC output channels per work-item. The
// weights of `cb` input channels at a time are staged as wl[t + CONV_TC * r],
// r = i + k*j + k*k*(c - c0). `bias` is null without one.
__kernel void cyx_conv_forward(__global const float* x, __global const float* wt, __global const float* bias,
                               __global float* y, const int H, const int W, const int C, const int k,
                               const int stride, const int pad, const int OH, const int OW, const int Cout,
                               const int N, const int cb, __local float* wl) {
    const long P = (long)OH * OW;
    const long m = get_global_id(0);
    const bool live = m < P * N;
    const int co0 = (int)get_group_id(1) * CONV_TC;
    const int kk2 = k * k;
    const long K = (long)kk2 * C;
    int n = 0, oh = 0, ow = 0;
    if (live) {
        n = (int)(m / P);
        const int q = (int)(m - (long)n * P);
        oh = q % OH;
        ow = q / OH;
    }
    const int h0 = oh * stride - pad, w0 = ow * stride - pad;
    // The kernel's rows and columns that fall inside the image
    const int i_lo = max(0, -h0), i_hi = min(k, H - h0), j_lo = max(0, -w0), j_hi = min(k, W - w0);
    float acc[CONV_TC];
    for (int t = 0; t < CONV_TC; ++t) acc[t] = 0.0f;
    for (int c0 = 0; c0 < C; c0 += cb) {
        const int cn = min(cb, C - c0);
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int e = get_local_id(0); e < cn * kk2 * CONV_TC; e += get_local_size(0)) {
            const int t = e % CONV_TC, co = co0 + t;
            wl[e] = co < Cout ? wt[(long)kk2 * c0 + e / CONV_TC + K * co] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (!live) continue;
        for (int cc = 0; cc < cn; ++cc) {
            __global const float* plane = x + (long)H * W * ((long)c0 + cc + (long)C * n);
            for (int j = j_lo; j < j_hi; ++j) {
                const long column = (long)H * (w0 + j) + h0;
                __local const float* wj = wl + CONV_TC * (k * j + kk2 * cc);
                for (int i = i_lo; i < i_hi; ++i) {
                    const float v = plane[column + i];
                    __local const float* wr = wj + CONV_TC * i;
                    for (int t = 0; t < CONV_TC; ++t) acc[t] += v * wr[t];
                }
            }
        }
    }
    if (!live) return;
    for (int t = 0; t < CONV_TC; ++t) {
        const int co = co0 + t;
        if (co < Cout) y[oh + (long)OH * (ow + (long)OW * (co + (long)Cout * n))] = acc[t] + (bias ? bias[co] : 0.0f);
    }
}

// Range [H*W*N rounded up to the group, ceil(C / CONV_TC)], groups [local, 1]:
// one input pixel and CONV_TC input channels per work-item, summing every
// output pixel whose window covers it (the kernel rows i with h + pad - i a
// multiple of the stride). The weights of `cb` output channels at a time are
// staged as wl[t + CONV_TC * r], r = i + k*j + k*k*(co - co0).
__kernel void cyx_conv_input_grad(__global const float* dy, __global const float* wt, __global float* dx,
                                  const int H, const int W, const int C, const int k, const int stride,
                                  const int pad, const int OH, const int OW, const int Cout, const int N,
                                  const int cb, __local float* wl) {
    const long HW = (long)H * W;
    const long P = (long)OH * OW;
    const long m = get_global_id(0);
    const bool live = m < HW * N;
    const int c0 = (int)get_group_id(1) * CONV_TC;
    const int kk2 = k * k;
    int n = 0, h = 0, w = 0;
    if (live) {
        n = (int)(m / HW);
        const int q = (int)(m - (long)n * HW);
        h = q % H;
        w = q / H;
    }
    const int hp = h + pad, wp = w + pad;
    const int i_first = hp % stride, j_first = wp % stride;
    float acc[CONV_TC];
    for (int t = 0; t < CONV_TC; ++t) acc[t] = 0.0f;
    for (int co0 = 0; co0 < Cout; co0 += cb) {
        const int cn = min(cb, Cout - co0);
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int e = get_local_id(0); e < cn * kk2 * CONV_TC; e += get_local_size(0)) {
            const int t = e % CONV_TC, r = e / CONV_TC, c = c0 + t;
            wl[e] = c < C ? wt[r % kk2 + kk2 * (c + (long)C * (co0 + r / kk2))] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (!live) continue;
        for (int cc = 0; cc < cn; ++cc) {
            __global const float* plane = dy + P * ((long)co0 + cc + (long)Cout * n);
            for (int j = j_first; j < k && j <= wp; j += stride) {
                const int ow = (wp - j) / stride;
                if (ow >= OW) continue;
                __local const float* wj = wl + CONV_TC * (k * j + kk2 * cc);
                for (int i = i_first; i < k && i <= hp; i += stride) {
                    const int oh = (hp - i) / stride;
                    if (oh >= OH) continue;
                    const float v = plane[oh + (long)OH * ow];
                    __local const float* wr = wj + CONV_TC * i;
                    for (int t = 0; t < CONV_TC; ++t) acc[t] += v * wr[t];
                }
            }
        }
    }
    if (!live) return;
    for (int t = 0; t < CONV_TC; ++t) {
        const int c = c0 + t;
        if (c < C) dx[h + (long)H * (w + (long)W * (c + (long)C * n))] = acc[t];
    }
}

// Range [row blocks x local, ceil(Cout / CONV_TC), chunks], groups [local, 1,
// 1], local = KL x PL lanes (a power of two). Rows r < K are the weights (r =
// i + k*j + k*k*c), r == K (with a bias, rows = K + 1) the bias. Lane (lk, lp)
// sums row r = block * KL + lk for CONV_TC output channels over the chunk's
// pixels lp, lp + PL, ... of the P*N; the group adds its PL sums in a fixed
// tree. partial[chunk * rows * Cout + r + rows * co].
__kernel void cyx_conv_weight_partial(__global const float* x, __global const float* dy, __global float* partial,
                                      const int H, const int W, const int C, const int k, const int stride,
                                      const int pad, const int OH, const int OW, const int Cout, const int N,
                                      const int rows, const int KL, const long chunk, __local float* sh) {
    const int lid = get_local_id(0);
    const int PL = (int)get_local_size(0) / KL;
    const int lk = lid % KL, lp = lid / KL;
    const int r = (int)get_group_id(0) * KL + lk;
    const int co0 = (int)get_group_id(1) * CONV_TC;
    const long P = (long)OH * OW;
    const long start = (long)get_group_id(2) * chunk;
    const long end = min(start + chunk, P * N);
    const int kk2 = k * k;
    const int K = kk2 * C;
    const int i = r % k, j = (r / k) % k, c = r / kk2;
    // Channels past Cout read the last one; their sums are not written
    long channel[CONV_TC];
    for (int t = 0; t < CONV_TC; ++t) channel[t] = P * min(co0 + t, Cout - 1);
    float acc[CONV_TC];
    for (int t = 0; t < CONV_TC; ++t) acc[t] = 0.0f;
    if (r < rows) {
        for (long q = start + lp; q < end; q += PL) {
            const int n = (int)(q / P);
            const int pix = (int)(q - (long)n * P);
            float v = 1.0f;
            if (r < K) {
                const int h = (pix % OH) * stride - pad + i, w = (pix / OH) * stride - pad + j;
                v = (h >= 0 && h < H && w >= 0 && w < W) ? x[h + (long)H * (w + (long)W * (c + (long)C * n))] : 0.0f;
            }
            __global const float* g = dy + pix + P * (long)Cout * n;
            for (int t = 0; t < CONV_TC; ++t) acc[t] += v * g[channel[t]];
        }
    }
    const long out = (long)get_group_id(2) * rows * Cout + r;
    for (int t = 0; t < CONV_TC; ++t) {
        sh[lid] = acc[t];
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int s = PL / 2; s > 0; s >>= 1) {
            if (lp < s) sh[lid] += sh[lid + s * KL];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (lp == 0 && r < rows && co0 + t < Cout) partial[out + (long)rows * (co0 + t)] = sh[lk];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// One work-item per row and output channel: the chunks' partial sums in chunk
// order, into dWt (rows r < K) or dB (r == K)
__kernel void cyx_conv_weight_reduce(__global const float* partial, __global float* dwt, __global float* db,
                                     const int rows, const int K, const int Cout, const int chunks) {
    const long e = get_global_id(0);
    const long count = (long)rows * Cout;
    if (e >= count) return;
    float sum = 0.0f;
    for (int s = 0; s < chunks; ++s) sum += partial[s * count + e];
    const int r = (int)(e % rows), co = (int)(e / rows);
    if (r < K) dwt[r + (long)K * co] = sum;
    else db[co] = sum;
}
)CLC";

class DeviceResidentProgram {
public:
    ~DeviceResidentProgram() {
        ReleaseAttention();
        ReleasePpo();
        ReleaseAdam();
        ReleaseMlp();
        ReleaseConv();
        if (probe_) clReleaseKernel(probe_);
        if (program_) clReleaseProgram(program_);
    }

    bool Ensure(cl_context context, cl_device_id device, std::string& failure) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (ready_ && context == context_ && device == device_) return true;
        if (probe_) clReleaseKernel(probe_);
        if (program_) clReleaseProgram(program_);
        probe_ = nullptr;
        program_ = nullptr;
        ready_ = false;
        program_ = Build(context, device, kDeviceKernelSource, "-cl-std=CL1.2", "device", failure);
        if (!program_) return false;
        cl_int err = CL_SUCCESS;
        probe_ = clCreateKernel(program_, "cyx_device_probe", &err);
        if (err != CL_SUCCESS) {
            failure = "OpenCL device kernel lookup failed: cyx_device_probe";
            return false;
        }
        context_ = context;
        device_ = device;
        ready_ = true;
        return true;
    }

    cl_kernel Probe() const { return probe_; }
    std::mutex& Mutex() { return mutex_; }

    struct AttentionKernels {
        cl_program program = nullptr;
        cl_kernel forward = nullptr;
        cl_kernel delta = nullptr;
        cl_kernel dq = nullptr;
        cl_kernel dkdv = nullptr;
    };
    // Attention kernels for ArrayFire's context/device and a head width;
    // built on first use. Caller holds Mutex().
    const AttentionKernels* Attention(cl_context context, cl_device_id device, int head_dim, std::string& failure) {
        if (context != attention_context_ || device != attention_device_) {
            ReleaseAttention();
            attention_context_ = context;
            attention_device_ = device;
        }
        auto found = attention_.find(head_dim);
        if (found != attention_.end()) return &found->second;
        AttentionKernels kernels;
        const std::string options = "-cl-std=CL1.2 -DHEAD_DIM=" + std::to_string(head_dim);
        kernels.program = Build(context, device, kAttentionKernelSource, options.c_str(), "attention", failure);
        if (!kernels.program) return nullptr;
        cl_int err = CL_SUCCESS;
        kernels.forward = clCreateKernel(kernels.program, "cyx_attention_forward", &err);
        if (err == CL_SUCCESS) kernels.delta = clCreateKernel(kernels.program, "cyx_attention_backward_delta", &err);
        if (err == CL_SUCCESS) kernels.dq = clCreateKernel(kernels.program, "cyx_attention_backward_dq", &err);
        if (err == CL_SUCCESS) kernels.dkdv = clCreateKernel(kernels.program, "cyx_attention_backward_dkdv", &err);
        if (err != CL_SUCCESS) {
            for (cl_kernel k : {kernels.forward, kernels.delta, kernels.dq, kernels.dkdv}) if (k) clReleaseKernel(k);
            clReleaseProgram(kernels.program);
            failure = "OpenCL attention kernel lookup failed";
            return nullptr;
        }
        return &(attention_[head_dim] = kernels);
    }

    // Caller holds Mutex() through enqueue. Only launches on the same queue
    // are ordered by our barriers. Keep one high-water buffer across head
    // widths and retire it on a queue switch, even within the same context.
    cl_mem AttentionInverseMass(cl_command_queue queue, size_t bytes) {
        if (queue != attention_queue_) {
            if (clRetainCommandQueue(queue) != CL_SUCCESS) return nullptr;
            ReleaseAttentionWorkspace();
            attention_queue_ = queue;
        }
        return Grow(attention_context_, attention_inv_mass_, attention_inv_mass_bytes_, bytes);
    }

    struct PpoKernels {
        cl_kernel sample = nullptr;
        cl_kernel loss = nullptr;
        cl_kernel gae = nullptr;
        size_t loss_group = 0;  // the loss kernel's work-group size: a power of two
    };
    // PPO's kernels for ArrayFire's context/device, in their own program
    // built on first use, so the device probe and attention do not pay for
    // its compile. Caller holds Mutex().
    const PpoKernels* Ppo(cl_context context, cl_device_id device, std::string& failure) {
        if (ppo_program_ && context == ppo_context_ && device == ppo_device_) return &ppo_;
        ReleasePpo();
        ppo_program_ = Build(context, device, kPpoKernelSource, "-cl-std=CL1.2", "ppo", failure);
        if (!ppo_program_) return nullptr;
        cl_int err = CL_SUCCESS;
        ppo_.sample = clCreateKernel(ppo_program_, "cyx_ppo_sample", &err);
        if (err == CL_SUCCESS) ppo_.loss = clCreateKernel(ppo_program_, "cyx_ppo_loss", &err);
        if (err == CL_SUCCESS) ppo_.gae = clCreateKernel(ppo_program_, "cyx_ppo_gae", &err);
        // The loss runs as one work-group of up to 256 work-items, the
        // largest power of two the kernel takes on this device
        size_t most = 0;
        if (err == CL_SUCCESS)
            err = clGetKernelWorkGroupInfo(ppo_.loss, device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(most), &most, nullptr);
        if (err != CL_SUCCESS || most == 0) {
            ReleasePpo();
            failure = "OpenCL device kernel lookup failed: the PPO kernels";
            return nullptr;
        }
        for (ppo_.loss_group = 1; ppo_.loss_group * 2 <= std::min<size_t>(most, 256);) ppo_.loss_group *= 2;
        ppo_context_ = context;
        ppo_device_ = device;
        return &ppo_;
    }

    struct AdamKernels {
        cl_kernel sumsq = nullptr;
        cl_kernel apply = nullptr;
        size_t group = 0;          // both kernels' work-group size: a power of two
        cl_mem partial = nullptr;  // kAdamPartials (peak, ssq) pairs, ordered by the queue's barriers
    };
    // The joint Adam step's kernels for ArrayFire's context/device, in their
    // own program built on first use. Caller holds Mutex().
    const AdamKernels* Adam(cl_context context, cl_device_id device, std::string& failure) {
        if (adam_program_ && context == adam_context_ && device == adam_device_) return &adam_;
        ReleaseAdam();
        adam_program_ = Build(context, device, kAdamKernelSource, "-cl-std=CL1.2", "adam", failure);
        if (!adam_program_) return nullptr;
        cl_int err = CL_SUCCESS;
        adam_.sumsq = clCreateKernel(adam_program_, "cyx_adam_sumsq", &err);
        if (err == CL_SUCCESS) adam_.apply = clCreateKernel(adam_program_, "cyx_adam_apply", &err);
        if (err == CL_SUCCESS)
            adam_.partial = clCreateBuffer(context, CL_MEM_READ_WRITE, kAdamWorkspaceBytes, nullptr, &err);
        // Up to 256 work-items, the largest power of two both kernels take on this device
        size_t most = 256;
        for (cl_kernel kernel : {adam_.sumsq, adam_.apply}) {
            size_t here = 0;
            if (err == CL_SUCCESS)
                err = clGetKernelWorkGroupInfo(kernel, device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(here), &here, nullptr);
            most = std::min(most, here);
        }
        if (err != CL_SUCCESS || most == 0) {
            ReleaseAdam();
            failure = "OpenCL device kernel lookup failed: the Adam kernels";
            return nullptr;
        }
        for (adam_.group = 1; adam_.group * 2 <= most;) adam_.group *= 2;
        adam_context_ = context;
        adam_device_ = device;
        return &adam_;
    }

    struct MlpKernels {
        cl_kernel forward = nullptr;
        cl_kernel deltas = nullptr;
        cl_kernel grads = nullptr;
        size_t most_threads = 0;    // the forward's and the deltas' work-groups, at most
        size_t forward_local = 0;   // local memory bytes each kernel can take for its rows and tile
        size_t deltas_local = 0;
        cl_mem workspace = nullptr;  // the backward's deltas; the queue's order guards its reuse
        size_t workspace_bytes = 0;
    };
    // The small networks' kernels for ArrayFire's context/device, in their
    // own program built on first use. Caller holds Mutex().
    MlpKernels* Mlp(cl_context context, cl_device_id device, std::string& failure) {
        if (mlp_program_ && context == mlp_context_ && device == mlp_device_) return &mlp_;
        ReleaseMlp();
        mlp_program_ = Build(context, device, kMlpKernelSource, "-cl-std=CL1.2", "mlp", failure);
        if (!mlp_program_) return nullptr;
        cl_int err = CL_SUCCESS;
        mlp_.forward = clCreateKernel(mlp_program_, "cyx_mlp_forward", &err);
        if (err == CL_SUCCESS) mlp_.deltas = clCreateKernel(mlp_program_, "cyx_mlp_deltas", &err);
        if (err == CL_SUCCESS) mlp_.grads = clCreateKernel(mlp_program_, "cyx_mlp_param_grads", &err);
        cl_ulong device_local = 0;
        if (err == CL_SUCCESS)
            err = clGetDeviceInfo(device, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(device_local), &device_local, nullptr);
        size_t most = kMlpMostThreads, grads_most = 0;
        cl_ulong own_local[2] = {};  // the forward's and the deltas' own local memory
        cl_kernel sized[2] = {mlp_.forward, mlp_.deltas};
        for (size_t k = 0; k < 2; ++k) {
            size_t here = 0;
            if (err == CL_SUCCESS)
                err = clGetKernelWorkGroupInfo(sized[k], device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(here), &here, nullptr);
            if (err == CL_SUCCESS)
                err = clGetKernelWorkGroupInfo(sized[k], device, CL_KERNEL_LOCAL_MEM_SIZE, sizeof(own_local[k]),
                                               &own_local[k], nullptr);
            most = std::min(most, here);
        }
        if (err == CL_SUCCESS)
            err = clGetKernelWorkGroupInfo(mlp_.grads, device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(grads_most),
                                           &grads_most, nullptr);
        if (err != CL_SUCCESS || most == 0) {
            ReleaseMlp();
            failure = "OpenCL device kernel lookup failed: the small-network kernels";
            return nullptr;
        }
        if (grads_most < kMlpGradTile * kMlpGradTile) {
            ReleaseMlp();
            failure = "the small-network gradient kernel needs work-groups of " +
                      std::to_string(kMlpGradTile * kMlpGradTile) + " on this device, which takes " +
                      std::to_string(grads_most);
            return nullptr;
        }
        mlp_.most_threads = most;
        mlp_.forward_local = device_local > own_local[0] ? static_cast<size_t>(device_local - own_local[0]) : 0;
        mlp_.deltas_local = device_local > own_local[1] ? static_cast<size_t>(device_local - own_local[1]) : 0;
        mlp_context_ = context;
        mlp_device_ = device;
        return &mlp_;
    }

    // The backward's delta workspace of at least `bytes`, grown on demand.
    // Caller holds Mutex() and has the kernels from Mlp().
    cl_mem MlpWorkspace(size_t bytes) { return Grow(mlp_context_, mlp_.workspace, mlp_.workspace_bytes, bytes); }

    struct ConvKernels {
        cl_kernel forward = nullptr;
        cl_kernel input_grad = nullptr;
        cl_kernel weight_partial = nullptr;
        cl_kernel weight_reduce = nullptr;
        size_t forward_group = 0;   // work-group sizes
        size_t input_group = 0;
        size_t partial_group = 0;   // a power of two
        size_t reduce_group = 0;
        size_t forward_local = 0;   // local memory bytes the forward and the input gradient can take for weights
        size_t input_local = 0;
        cl_mem workspace = nullptr;  // the weight gradient's partial sums; the queue's barriers order its reuse
        size_t workspace_bytes = 0;
    };
    // The convolution's kernels for ArrayFire's context/device, in their own
    // program built on first use. Caller holds Mutex().
    ConvKernels* Conv(cl_context context, cl_device_id device, std::string& failure) {
        if (conv_program_ && context == conv_context_ && device == conv_device_) return &conv_;
        ReleaseConv();
        conv_program_ = Build(context, device, kConvKernelSource, "-cl-std=CL1.2", "conv2d", failure);
        if (!conv_program_) return nullptr;
        cl_int err = CL_SUCCESS;
        conv_.forward = clCreateKernel(conv_program_, "cyx_conv_forward", &err);
        if (err == CL_SUCCESS) conv_.input_grad = clCreateKernel(conv_program_, "cyx_conv_input_grad", &err);
        if (err == CL_SUCCESS) conv_.weight_partial = clCreateKernel(conv_program_, "cyx_conv_weight_partial", &err);
        if (err == CL_SUCCESS) conv_.weight_reduce = clCreateKernel(conv_program_, "cyx_conv_weight_reduce", &err);
        cl_ulong device_local = 0;
        if (err == CL_SUCCESS)
            err = clGetDeviceInfo(device, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(device_local), &device_local, nullptr);
        size_t most[4] = {};
        cl_ulong own_local[2] = {};  // the forward's and the input gradient's own local memory
        const cl_kernel kernels[4] = {conv_.forward, conv_.input_grad, conv_.weight_partial, conv_.weight_reduce};
        for (size_t i = 0; i < 4; ++i) {
            if (err == CL_SUCCESS)
                err = clGetKernelWorkGroupInfo(kernels[i], device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(most[i]), &most[i],
                                               nullptr);
            if (i < 2 && err == CL_SUCCESS)
                err = clGetKernelWorkGroupInfo(kernels[i], device, CL_KERNEL_LOCAL_MEM_SIZE, sizeof(own_local[i]),
                                               &own_local[i], nullptr);
        }
        if (err != CL_SUCCESS || most[0] == 0 || most[1] == 0 || most[2] == 0 || most[3] == 0) {
            ReleaseConv();
            failure = "OpenCL device kernel lookup failed: the conv2d kernels";
            return nullptr;
        }
        conv_.forward_group = std::min(kConvGroup, most[0]);
        conv_.input_group = std::min(kConvGroup, most[1]);
        for (conv_.partial_group = 1; conv_.partial_group * 2 <= std::min(kConvPartialGroup, most[2]);)
            conv_.partial_group *= 2;
        conv_.reduce_group = std::min(kConvGroup, most[3]);
        conv_.forward_local = device_local > own_local[0] ? static_cast<size_t>(device_local - own_local[0]) : 0;
        conv_.input_local = device_local > own_local[1] ? static_cast<size_t>(device_local - own_local[1]) : 0;
        conv_context_ = context;
        conv_device_ = device;
        return &conv_;
    }

    // The weight gradient's partial sums, at least `bytes`, grown on demand.
    // Caller holds Mutex() and has the kernels from Conv().
    cl_mem ConvWorkspace(size_t bytes) { return Grow(conv_context_, conv_.workspace, conv_.workspace_bytes, bytes); }

private:
    // `buffer` of at least `bytes` (a released buffer lives until the launches
    // that use it have finished); null when it cannot be had
    static cl_mem Grow(cl_context context, cl_mem& buffer, size_t& held, size_t bytes) {
        if (buffer && held >= bytes) return buffer;
        if (buffer) clReleaseMemObject(buffer);
        held = 0;
        cl_int err = CL_SUCCESS;
        buffer = clCreateBuffer(context, CL_MEM_READ_WRITE, bytes, nullptr, &err);
        if (err != CL_SUCCESS) {
            buffer = nullptr;
            return nullptr;
        }
        held = bytes;
        return buffer;
    }

    void ReleaseConv() {
        for (cl_kernel kernel : {conv_.forward, conv_.input_grad, conv_.weight_partial, conv_.weight_reduce})
            if (kernel) clReleaseKernel(kernel);
        if (conv_.workspace) clReleaseMemObject(conv_.workspace);
        if (conv_program_) clReleaseProgram(conv_program_);
        conv_ = {};
        conv_program_ = nullptr;
        conv_context_ = nullptr;
        conv_device_ = nullptr;
    }
    cl_program conv_program_ = nullptr;
    ConvKernels conv_;
    cl_context conv_context_ = nullptr;
    cl_device_id conv_device_ = nullptr;

    // A program from `source` for `device`; null with why (the build log)
    static cl_program Build(cl_context context, cl_device_id device, const char* source, const char* options,
                            const char* what, std::string& failure) {
        cl_int err = CL_SUCCESS;
        const size_t length = std::strlen(source);
        cl_program program = clCreateProgramWithSource(context, 1, &source, &length, &err);
        if (err != CL_SUCCESS) {
            failure = std::string("OpenCL ") + what + " program creation failed (" + std::to_string(err) + ")";
            return nullptr;
        }
        if (clBuildProgram(program, 1, &device, options, nullptr, nullptr) != CL_SUCCESS) {
            size_t log_size = 0;
            clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_size);
            std::string log(log_size, '\0');
            clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, log_size, log.data(), nullptr);
            clReleaseProgram(program);
            failure = std::string("OpenCL ") + what + " program build failed: " + log;
            return nullptr;
        }
        return program;
    }

    void ReleasePpo() {
        for (cl_kernel kernel : {ppo_.sample, ppo_.loss, ppo_.gae}) if (kernel) clReleaseKernel(kernel);
        if (ppo_program_) clReleaseProgram(ppo_program_);
        ppo_ = {};
        ppo_program_ = nullptr;
        ppo_context_ = nullptr;
        ppo_device_ = nullptr;
    }
    cl_program ppo_program_ = nullptr;
    PpoKernels ppo_;
    cl_context ppo_context_ = nullptr;
    cl_device_id ppo_device_ = nullptr;

    void ReleaseAdam() {
        for (cl_kernel kernel : {adam_.sumsq, adam_.apply}) if (kernel) clReleaseKernel(kernel);
        if (adam_.partial) clReleaseMemObject(adam_.partial);
        if (adam_program_) clReleaseProgram(adam_program_);
        adam_ = {};
        adam_program_ = nullptr;
        adam_context_ = nullptr;
        adam_device_ = nullptr;
    }
    cl_program adam_program_ = nullptr;
    AdamKernels adam_;
    cl_context adam_context_ = nullptr;
    cl_device_id adam_device_ = nullptr;

    void ReleaseMlp() {
        for (cl_kernel kernel : {mlp_.forward, mlp_.deltas, mlp_.grads}) if (kernel) clReleaseKernel(kernel);
        if (mlp_.workspace) clReleaseMemObject(mlp_.workspace);
        if (mlp_program_) clReleaseProgram(mlp_program_);
        mlp_ = {};
        mlp_program_ = nullptr;
        mlp_context_ = nullptr;
        mlp_device_ = nullptr;
    }
    cl_program mlp_program_ = nullptr;
    MlpKernels mlp_;
    cl_context mlp_context_ = nullptr;
    cl_device_id mlp_device_ = nullptr;

    void ReleaseAttentionWorkspace() {
        if (attention_inv_mass_) clReleaseMemObject(attention_inv_mass_);
        if (attention_queue_) clReleaseCommandQueue(attention_queue_);
        attention_inv_mass_ = nullptr;
        attention_inv_mass_bytes_ = 0;
        attention_queue_ = nullptr;
    }

    void ReleaseAttention() {
        ReleaseAttentionWorkspace();
        for (auto& [dim, k] : attention_) {
            for (cl_kernel kernel : {k.forward, k.delta, k.dq, k.dkdv}) if (kernel) clReleaseKernel(kernel);
            if (k.program) clReleaseProgram(k.program);
        }
        attention_.clear();
    }
    std::map<int, AttentionKernels> attention_;
    cl_context attention_context_ = nullptr;
    cl_device_id attention_device_ = nullptr;
    cl_command_queue attention_queue_ = nullptr;
    cl_mem attention_inv_mass_ = nullptr;
    size_t attention_inv_mass_bytes_ = 0;

    std::mutex mutex_;
    bool ready_ = false;
    cl_context context_ = nullptr;
    cl_device_id device_ = nullptr;
    cl_program program_ = nullptr;
    cl_kernel probe_ = nullptr;
};

// Per-device compiled state: context, in-order queue, program, kernels.
class OpenclExecutionState {
public:
    ~OpenclExecutionState() {
        for (cl_kernel k : {fill_, gemm_abt_, gemm_ab_, gemm_atb_accum_, colsum_,
                            rnn_cell_, rnn_backward_cell_, lstm_cell_,
                            lstm_backward_cell_, gru_cell_, gru_backward_cell_}) {
            if (k) clReleaseKernel(k);
        }
        if (program_) clReleaseProgram(program_);
        if (queue_) clReleaseCommandQueue(queue_);
        if (context_) clReleaseContext(context_);
    }

    bool Ensure(const OpenclDeviceInfo& device, std::string& failure) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (ready_) return true;
        cl_int err = CL_SUCCESS;
        const cl_context_properties props[] = {
            CL_CONTEXT_PLATFORM,
            reinterpret_cast<cl_context_properties>(device.platform), 0};
        context_ = clCreateContext(props, 1, &device.device, nullptr, nullptr,
                                   &err);
        if (err != CL_SUCCESS) {
            failure = "OpenCL context creation failed (" + std::to_string(err) + ")";
            return false;
        }
        queue_ = clCreateCommandQueue(context_, device.device, 0, &err);
        if (err != CL_SUCCESS) {
            failure = "OpenCL queue creation failed (" + std::to_string(err) + ")";
            return false;
        }
        const char* source = kKernelSource;
        const size_t length = std::strlen(kKernelSource);
        program_ = clCreateProgramWithSource(context_, 1, &source, &length, &err);
        if (err != CL_SUCCESS) {
            failure = "OpenCL program creation failed (" + std::to_string(err) + ")";
            return false;
        }
        err = clBuildProgram(program_, 1, &device.device,
                             "-cl-std=CL1.2 -cl-mad-enable", nullptr, nullptr);
        if (err != CL_SUCCESS) {
            size_t log_size = 0;
            clGetProgramBuildInfo(program_, device.device, CL_PROGRAM_BUILD_LOG,
                                  0, nullptr, &log_size);
            std::string log(log_size, '\0');
            clGetProgramBuildInfo(program_, device.device, CL_PROGRAM_BUILD_LOG,
                                  log_size, log.data(), nullptr);
            failure = "OpenCL program build failed: " + log;
            return false;
        }
        struct Slot {
            cl_kernel* target;
            const char* name;
        };
        const Slot slots[] = {
            {&fill_, "cyx_fill"},
            {&gemm_abt_, "cyx_gemm_abt"},
            {&gemm_ab_, "cyx_gemm_ab"},
            {&gemm_atb_accum_, "cyx_gemm_atb_accum"},
            {&colsum_, "cyx_colsum"},
            {&rnn_cell_, "cyx_rnn_cell"},
            {&rnn_backward_cell_, "cyx_rnn_backward_cell"},
            {&lstm_cell_, "cyx_lstm_cell"},
            {&lstm_backward_cell_, "cyx_lstm_backward_cell"},
            {&gru_cell_, "cyx_gru_cell"},
            {&gru_backward_cell_, "cyx_gru_backward_cell"},
        };
        for (const auto& slot : slots) {
            *slot.target = clCreateKernel(program_, slot.name, &err);
            if (err != CL_SUCCESS) {
                failure = std::string("OpenCL kernel lookup failed: ") + slot.name;
                return false;
            }
        }
        ready_ = true;
        return true;
    }

    cl_context Context() const { return context_; }
    cl_command_queue Queue() const { return queue_; }
    std::mutex& ExecuteMutex() { return mutex_; }
    cl_kernel Fill() const { return fill_; }
    cl_kernel GemmAbt() const { return gemm_abt_; }
    cl_kernel GemmAb() const { return gemm_ab_; }
    cl_kernel GemmAtbAccum() const { return gemm_atb_accum_; }
    cl_kernel Colsum() const { return colsum_; }
    cl_kernel RnnCell() const { return rnn_cell_; }
    cl_kernel RnnBackwardCell() const { return rnn_backward_cell_; }
    cl_kernel LstmCell() const { return lstm_cell_; }
    cl_kernel LstmBackwardCell() const { return lstm_backward_cell_; }
    cl_kernel GruCell() const { return gru_cell_; }
    cl_kernel GruBackwardCell() const { return gru_backward_cell_; }

private:
    std::mutex mutex_;
    bool ready_ = false;
    cl_context context_ = nullptr;
    cl_command_queue queue_ = nullptr;
    cl_program program_ = nullptr;
    cl_kernel fill_ = nullptr;
    cl_kernel gemm_abt_ = nullptr;
    cl_kernel gemm_ab_ = nullptr;
    cl_kernel gemm_atb_accum_ = nullptr;
    cl_kernel colsum_ = nullptr;
    cl_kernel rnn_cell_ = nullptr;
    cl_kernel rnn_backward_cell_ = nullptr;
    cl_kernel lstm_cell_ = nullptr;
    cl_kernel lstm_backward_cell_ = nullptr;
    cl_kernel gru_cell_ = nullptr;
    cl_kernel gru_backward_cell_ = nullptr;
};

// ---- kernel-argument helpers -------------------------------------------
inline bool SetArg(cl_kernel k, cl_uint i, const ClBuffer& b) {
    return clSetKernelArg(k, i, sizeof(cl_mem), &b.mem) == CL_SUCCESS;
}
inline bool SetArg(cl_kernel k, cl_uint i, int v) {
    return clSetKernelArg(k, i, sizeof(int), &v) == CL_SUCCESS;
}
inline bool SetArg(cl_kernel k, cl_uint i, float v) {
    return clSetKernelArg(k, i, sizeof(float), &v) == CL_SUCCESS;
}
template <typename... Args>
bool SetArgs(cl_kernel k, Args&&... args) {
    cl_uint index = 0;
    bool ok = true;
    ((ok = ok && SetArg(k, index++, args)), ...);
    return ok;
}

constexpr size_t kTile = 16;
constexpr size_t kBlock = 256;

inline size_t RoundUp(size_t value, size_t multiple) {
    return (value + multiple - 1) / multiple * multiple;
}

inline bool Launch1D(cl_command_queue queue, cl_kernel kernel, size_t total) {
    const size_t global = RoundUp(std::max<size_t>(total, 1), kBlock);
    const size_t local = kBlock;
    return clEnqueueNDRangeKernel(queue, kernel, 1, nullptr, &global, &local, 0,
                                  nullptr, nullptr) == CL_SUCCESS;
}

inline bool Launch2D(cl_command_queue queue, cl_kernel kernel, size_t rows,
                     size_t cols) {
    const size_t global[2] = {RoundUp(std::max<size_t>(cols, 1), kTile),
                              RoundUp(std::max<size_t>(rows, 1), kTile)};
    const size_t local[2] = {kTile, kTile};
    return clEnqueueNDRangeKernel(queue, kernel, 2, nullptr, global, local, 0,
                                  nullptr, nullptr) == CL_SUCCESS;
}

inline bool Upload(cl_command_queue queue, const ClBuffer& dst, const float* src,
                   size_t bytes) {
    return clEnqueueWriteBuffer(queue, dst.mem, CL_TRUE, 0, bytes, src, 0,
                                nullptr, nullptr) == CL_SUCCESS;
}

inline bool Download(cl_command_queue queue, float* dst, const ClBuffer& src,
                     size_t bytes) {
    return clEnqueueReadBuffer(queue, src.mem, CL_TRUE, 0, bytes, dst, 0,
                               nullptr, nullptr) == CL_SUCCESS;
}

inline bool Zero(cl_command_queue queue, cl_kernel fill, const ClBuffer& b,
                 size_t count) {
    return SetArgs(fill, b, 0.0f, static_cast<int>(count)) &&
           Launch1D(queue, fill, count);
}

inline bool CopyDevice(cl_command_queue queue, const ClBuffer& dst,
                       size_t dst_offset_elems, const ClBuffer& src,
                       size_t count) {
    return clEnqueueCopyBuffer(queue, src.mem, dst.mem, 0,
                               dst_offset_elems * sizeof(float),
                               count * sizeof(float), 0, nullptr,
                               nullptr) == CL_SUCCESS;
}

// The kernels pad positions to 64-row tiles and use a signed delta count.
// Check products before estimating workspace or constructing device buffers.
bool AttentionFitsOpenCl(const NeuralOpRequest& r) {
    constexpr size_t max_rows = (std::numeric_limits<cl_int>::max)();
    constexpr size_t max_floats = (std::numeric_limits<size_t>::max)() / sizeof(cl_float);
    return r.batch && r.heads && r.kv_heads && r.head_dim && r.seq && r.kv_seq &&
           r.seq <= max_rows - 63 && r.query_offset <= max_rows - 63 - r.seq && r.kv_seq <= max_rows - 63 &&
           r.seq <= max_rows / r.batch / r.heads &&
           r.seq <= max_floats / r.batch / r.heads / r.head_dim &&
           r.kv_seq <= max_floats / r.batch / r.kv_heads / r.head_dim;
}

class OpenclCellProvider final : public INeuralNetworkProvider {
public:
    explicit OpenclCellProvider(OpenclRuntimeProbe probe)
        : probe_(std::move(probe)),
          gpu_descriptors_(Descriptors(probe_)),
          states_(probe_.gpu_devices.size()) {
        for (auto& state : states_) {
            state = std::make_unique<OpenclExecutionState>();
        }
    }

    // The index, in this provider's own GPU list, of ArrayFire's OpenCL
    // device `target.device_id` (the recurrent ops run there); -1 with why.
    // For the run's placement record (NeuralProviderRuntimeDevice).
    int GpuIndexFor(const NeuralDeviceTarget& target, std::string& why) const { return ProbeIndexFor(target, why); }

    const char* ProviderId() const override { return kProviderId; }
    DeviceType Platform() const override { return DeviceType::OPENCL; }

    std::string Version() const override {
        std::ostringstream out;
        out << kProviderId << " " << kProviderSemver << " / OpenCL GPU devices "
            << probe_.gpu_devices.size()
#ifdef CYXWIZ_HAS_OPENCL_CLBLAST
            << " / GEMM CLBlast"
#else
            << " / GEMM built-in tiled kernels"
#endif
            ;
        for (size_t i = 0; i < probe_.gpu_devices.size(); ++i) {
            const auto& d = probe_.gpu_devices[i];
            out << " / device" << i << " '" << d.name << "' (" << d.vendor
                << ", " << d.version << ")";
        }
        return out.str();
    }

    NeuralCapability QueryCapability(
        const NeuralOpRequest& request) const override {
        NeuralCapability capability;
        capability.reason =
            BackendFallbackReason::OpenclProviderUnsupportedContract;
        if (request.target.platform != DeviceType::OPENCL) {
            capability.detail =
                std::string("request targets ") +
                NeuralDevicePlatformName(request.target.platform) +
                "; this provider serves opencl only";
            return capability;
        }
        // v2 device-resident ops run in ArrayFire's context on its device
        // (tofix112 phase 5b), so the enumerated-device check does not apply.
        if ((request.op == NeuralOp::AttentionForward || request.op == NeuralOp::AttentionBackward) &&
            request.device_resident) {
            capability.detail = attention_contract::Error(request);
            if (!capability.detail.empty()) return capability;
            if (!AttentionFitsOpenCl(request)) {
                capability.detail = "attention dimensions exceed the OpenCL row or buffer limits";
                return capability;
            }
            capability.supported = true;
            capability.reason = BackendFallbackReason::BackendInternalError;
            return capability;
        }
        if (request.op == NeuralOp::PpoSample || request.op == NeuralOp::PpoLoss || request.op == NeuralOp::PpoGae) {
            capability.detail = ppo_contract::Error(request);
            if (!capability.detail.empty()) return capability;
            capability.supported = true;
            capability.reason = BackendFallbackReason::BackendInternalError;
            return capability;
        }
        if (request.op == NeuralOp::AdamStep) {
            capability.detail = adam_contract::Error(request);
            if (!capability.detail.empty()) return capability;
            capability.supported = true;
            capability.reason = BackendFallbackReason::BackendInternalError;
            return capability;
        }
        if (request.op == NeuralOp::MlpForward || request.op == NeuralOp::MlpBackward) {
            capability.detail = mlp_contract::Error(request);
            if (!capability.detail.empty()) return capability;
            if (opencl_mlp_ceiling::Declines(request, g_mlp_ceiling_work.load(), capability)) return capability;
            capability.supported = true;
            capability.reason = BackendFallbackReason::BackendInternalError;
            return capability;
        }
        if (request.op == NeuralOp::Conv2dForward || request.op == NeuralOp::Conv2dBackward) {
            capability.detail = conv2d_contract::ContractError(request);
            if (!capability.detail.empty()) return capability;
            if (opencl_conv2d_limits::Declines(request, capability)) return capability;
            capability.supported = true;
            capability.reason = BackendFallbackReason::BackendInternalError;
            return capability;
        }
        if (request.op == NeuralOp::DeviceProbe || request.device_resident) {
            if (request.op != NeuralOp::DeviceProbe || !request.device_resident) {
                capability.detail = "device-resident execution covers device_probe, attention, conv2d_forward, "
                                    "conv2d_backward, mlp_forward, mlp_backward, adam_step, ppo_sample, ppo_loss "
                                    "and ppo_gae";
                return capability;
            }
            if (request.dtype != DataType::Float32 || request.elements == 0 ||
                request.elements > static_cast<size_t>(std::numeric_limits<int>::max())) {
                capability.detail = "device_probe needs Float32 and 1..INT_MAX elements";
                return capability;
            }
            capability.supported = true;
            capability.reason = BackendFallbackReason::BackendInternalError;
            capability.detail.clear();
            return capability;
        }
        if (ProbeIndexFor(request.target, capability.detail) < 0) {
            capability.reason = BackendFallbackReason::OpenclProviderUnavailable;
            return capability;
        }
        const bool is_rnn = request.op == NeuralOp::RnnForward ||
                            request.op == NeuralOp::RnnBackward;
        const bool is_lstm = request.op == NeuralOp::LstmForward ||
                             request.op == NeuralOp::LstmBackward;
        const bool is_gru = request.op == NeuralOp::GruForward ||
                            request.op == NeuralOp::GruBackward;
        if (!is_rnn && !is_lstm && !is_gru) {
            capability.detail =
                std::string(NeuralOpName(request.op)) +
                " is not implemented yet (supported: rnn_forward, "
                "rnn_backward, lstm_forward, lstm_backward, gru_forward, "
                "gru_backward)";
            return capability;
        }
        if (request.dtype != DataType::Float32) {
            capability.detail = "contract is Float32 only";
            return capability;
        }
        if (request.directions != 1) {
            capability.detail = "contract is single-direction";
            return capability;
        }
        if (request.layers < 1) {
            capability.detail = "layers must be positive";
            return capability;
        }
        if (is_rnn && request.activation != NeuralActivation::Tanh &&
            request.activation != NeuralActivation::Relu) {
            capability.detail = "rnn_forward supports tanh or relu";
            return capability;
        }
        if ((is_lstm || is_gru) &&
            request.activation != NeuralActivation::None) {
            capability.detail =
                "LSTM/GRU own their gate activations; request.activation "
                "must be None";
            return capability;
        }
        if (request.batch == 0 || request.seq == 0 || request.input == 0 ||
            request.hidden == 0) {
            capability.detail = "all dimensions must be positive";
            return capability;
        }
        const size_t retention_floor = g_retention_floor_hidden.load();
        if (request.hidden < retention_floor) {
            capability.reason =
                BackendFallbackReason::OpenclProviderBelowRetentionFloor;
            capability.detail =
                "hidden=" + std::to_string(request.hidden) +
                " is below the OpenCL tenant retention floor (hidden >= " +
                std::to_string(retention_floor) +
                "): the tenant measured 0.82x of native CPU at hidden=8 and "
                "2.4x at hidden=16, so tiny layers stay "
                "on the portable path";
            return capability;
        }
        capability.supported = true;
        capability.reason = BackendFallbackReason::BackendInternalError;
        capability.detail.clear();
        return capability;
    }

    NeuralResourceEstimate EstimateResources(
        const NeuralOpRequest& request) const override {
        // Same buffer plan as the CUDA provider (contract 0.6.0).
        NeuralResourceEstimate estimate;
        const size_t f = sizeof(float);
        if (request.op == NeuralOp::AttentionForward || request.op == NeuralOp::AttentionBackward) {
            if (request.op == NeuralOp::AttentionBackward && AttentionFitsOpenCl(request)) {
                estimate.workspace_bytes = request.seq * request.batch * request.heads * sizeof(cl_float);
            }
            return estimate;
        }
        if (request.op == NeuralOp::AdamStep) {
            // The provider allocates the reusable partial buffer at kernel creation, even with clipping off.
            estimate.workspace_bytes = kAdamWorkspaceBytes;
            return estimate;
        }
        if (request.op == NeuralOp::Conv2dForward) return estimate;  // straight into the output
        if (request.op == NeuralOp::Conv2dBackward) {
            // The partial sums, for the largest work-group a device can have
            const conv2d_contract::Geometry g = conv2d_contract::GeometryOf(request);
            const ConvPartials partials = ConvPartialsOf(g, request.conv_bias, kConvPartialGroup);
            estimate.workspace_bytes = partials.chunks * partials.rows * g.Cout * f;
            return estimate;
        }
        const bool is_lstm = request.op == NeuralOp::LstmForward ||
                             request.op == NeuralOp::LstmBackward;
        const bool is_gru = request.op == NeuralOp::GruForward ||
                            request.op == NeuralOp::GruBackward;
        const bool backward = request.op == NeuralOp::LstmBackward ||
                              request.op == NeuralOp::GruBackward ||
                              request.op == NeuralOp::RnnBackward;
        const size_t gates = is_lstm ? 4 : (is_gru ? 3 : 1);
        const size_t layers = std::max<size_t>(1, request.layers);
        const size_t rows = request.batch * request.seq;
        const size_t gate_width = gates * request.hidden;
        size_t weight_elems = 0;
        size_t input_elems = 0;
        for (size_t l = 0; l < layers; ++l) {
            const size_t in = l == 0 ? request.input : request.hidden;
            weight_elems += gate_width * in + gate_width * request.hidden +
                            2 * gate_width;
            input_elems += rows * in;
        }
        estimate.workspace_bytes =
            rows * request.input * f + weight_elems * f +
            rows * gate_width * f + request.batch * gate_width * f +
            2 * request.batch * request.hidden * f +
            layers * rows * request.hidden * f;
        if (backward) {
            estimate.workspace_bytes +=
                rows * request.hidden * f +
                ((is_lstm || is_gru) ? layers * rows * 4 * request.hidden * f : 0) +
                (is_lstm ? layers * rows * request.hidden * f : 0) +
                (is_gru ? 2 : 1) * rows * gate_width * f +
                request.batch * request.hidden * f + input_elems * f +
                weight_elems * f + rows * f;
        } else {
            estimate.workspace_bytes +=
                (is_lstm ? 2 : 1) * layers * request.batch * request.hidden * f;
        }
        return estimate;
    }

    NeuralOpStatus Execute(const NeuralOpRequest& request,
                           NeuralOpBuffers& buffers) override {
        if (request.device_resident) {
            return Fail(BackendFallbackReason::OpenclProviderUnsupportedContract,
                        "device-resident requests run through ExecuteDevice");
        }
        const NeuralCapability capability = QueryCapability(request);
        if (!capability.supported) {
            return Fail(capability.reason, capability.detail);
        }
        switch (request.op) {
        case NeuralOp::RnnForward:
            return ExecuteStackedForward(request, buffers, CellKind::Rnn);
        case NeuralOp::RnnBackward:
            return ExecuteStackedBackward(request, buffers, CellKind::Rnn);
        case NeuralOp::LstmForward:
            return ExecuteStackedForward(request, buffers, CellKind::Lstm);
        case NeuralOp::LstmBackward:
            return ExecuteStackedBackward(request, buffers, CellKind::Lstm);
        case NeuralOp::GruForward:
            return ExecuteStackedForward(request, buffers, CellKind::Gru);
        case NeuralOp::GruBackward:
            return ExecuteStackedBackward(request, buffers, CellKind::Gru);
        default:
            break;
        }
        return Fail(BackendFallbackReason::OpenclProviderUnsupportedContract,
                    "op is not executable by this provider");
    }

private:
    enum class CellKind { Rnn, Lstm, Gru };
    static size_t GatesFor(CellKind kind) {
        return kind == CellKind::Lstm ? 4 : (kind == CellKind::Gru ? 3 : 1);
    }

    static NeuralOpStatus Fail(BackendFallbackReason reason,
                               const std::string& detail) {
        NeuralOpStatus status;
        status.ok = false;
        status.reason = reason;
        status.detail = detail;
        return status;
    }
    static NeuralOpStatus Ok() {
        NeuralOpStatus status;
        status.ok = true;
        status.reason = BackendFallbackReason::BackendInternalError;
        return status;
    }
    static NeuralOpStatus ExecFail(const std::string& detail) {
        return Fail(BackendFallbackReason::OpenclProviderExecutionFailed, detail);
    }
    static NeuralOpStatus AllocFail() {
        return Fail(BackendFallbackReason::OpenclProviderWorkspaceExhausted,
                    "device workspace allocation failed");
    }

    struct LayerDeviceWeights {
        ClBuffer w_ih, w_hh, b_ih, b_hh;
        size_t in_features = 0;
    };

    static bool StackedWeightsMatch(const std::vector<const Tensor*>& weights,
                                    size_t layers, size_t gate_width,
                                    size_t input, size_t hidden) {
        if (weights.size() != 4 * layers) return false;
        for (size_t l = 0; l < layers; ++l) {
            const size_t in = l == 0 ? input : hidden;
            const Tensor* w_ih = weights[4 * l];
            const Tensor* w_hh = weights[4 * l + 1];
            const Tensor* b_ih = weights[4 * l + 2];
            const Tensor* b_hh = weights[4 * l + 3];
            if (!w_ih || !w_hh || !b_ih || !b_hh ||
                w_ih->NumElements() != gate_width * in ||
                w_hh->NumElements() != gate_width * hidden ||
                b_ih->NumElements() != gate_width ||
                b_hh->NumElements() != gate_width) {
                return false;
            }
        }
        return true;
    }

    bool UploadStackedWeights(OpenclExecutionState& state,
                              const std::vector<const Tensor*>& weights,
                              size_t layers, size_t gate_width, size_t input,
                              size_t hidden,
                              std::vector<LayerDeviceWeights>& out,
                              NeuralOpStatus& failure) {
        const size_t f = sizeof(float);
        out.clear();
        out.resize(layers);
        for (size_t l = 0; l < layers; ++l) {
            auto& w = out[l];
            w.in_features = l == 0 ? input : hidden;
            if (!w.w_ih.Allocate(state.Context(), gate_width * w.in_features * f) ||
                !w.w_hh.Allocate(state.Context(), gate_width * hidden * f) ||
                !w.b_ih.Allocate(state.Context(), gate_width * f) ||
                !w.b_hh.Allocate(state.Context(), gate_width * f)) {
                failure = AllocFail();
                return false;
            }
            const bool uploaded =
                Upload(state.Queue(), w.w_ih, weights[4 * l]->ReadData<float>(),
                       gate_width * w.in_features * f) &&
                Upload(state.Queue(), w.w_hh, weights[4 * l + 1]->ReadData<float>(),
                       gate_width * hidden * f) &&
                Upload(state.Queue(), w.b_ih, weights[4 * l + 2]->ReadData<float>(),
                       gate_width * f) &&
                Upload(state.Queue(), w.b_hh, weights[4 * l + 3]->ReadData<float>(),
                       gate_width * f);
            if (!uploaded) {
                failure = ExecFail("host-to-device transfer failed (weights)");
                return false;
            }
        }
        return true;
    }

    // GEMM wrappers mirroring the CUDA provider's row-major helpers, with
    // element offsets in place of pointer arithmetic.
#ifdef CYXWIZ_HAS_OPENCL_CLBLAST
    // CLBlast row-major SGEMM with element offsets. Returns false on any
    // CLBlast status other than success so the caller can fall back.
    // Measured on the GTX 1050 Ti OpenCL platform (2026-09-23): CLBlast's
    // per-call overhead loses to the built-in tiled kernel on the small
    // per-timestep recurrent GEMMs, so it is used only above a work
    // threshold (m*n*k) where its tuned kernels win.
    static constexpr size_t kClblastMinWork = size_t{1} << 24;  // 16.8M MACs
    static bool ClblastGemm(OpenclExecutionState& s, bool transpose_a,
                            bool transpose_b, size_t m, size_t n, size_t k,
                            const ClBuffer& A, size_t a_off, size_t lda,
                            const ClBuffer& B, size_t b_off, size_t ldb,
                            ClBuffer& C, size_t c_off, size_t ldc, float beta) {
        if (m * n * k < kClblastMinWork) {
            return false;  // built-in kernel path
        }
        cl_command_queue queue = s.Queue();
        const auto status = clblast::Gemm<float>(
            clblast::Layout::kRowMajor,
            transpose_a ? clblast::Transpose::kYes : clblast::Transpose::kNo,
            transpose_b ? clblast::Transpose::kYes : clblast::Transpose::kNo,
            m, n, k, 1.0f, A.mem, a_off, lda, B.mem, b_off, ldb, beta, C.mem,
            c_off, ldc, &queue, nullptr);
        return status == clblast::StatusCode::kSuccess;
    }
#endif

    bool GemmABt(OpenclExecutionState& s, size_t m, size_t n, size_t k,
                 const ClBuffer& A, size_t a_off, size_t lda, const ClBuffer& B,
                 size_t b_off, size_t ldb, ClBuffer& C, size_t c_off, size_t ldc,
                 float beta) {
#ifdef CYXWIZ_HAS_OPENCL_CLBLAST
        if (ClblastGemm(s, false, true, m, n, k, A, a_off, lda, B, b_off, ldb,
                        C, c_off, ldc, beta)) {
            return true;
        }
#endif
        cl_kernel kernel = s.GemmAbt();
        return SetArgs(kernel, static_cast<int>(m), static_cast<int>(n),
                       static_cast<int>(k), A, static_cast<int>(a_off),
                       static_cast<int>(lda), B, static_cast<int>(b_off),
                       static_cast<int>(ldb), C, static_cast<int>(c_off),
                       static_cast<int>(ldc), beta) &&
               Launch2D(s.Queue(), kernel, m, n);
    }
    bool GemmAB(OpenclExecutionState& s, size_t m, size_t n, size_t k,
                const ClBuffer& A, size_t a_off, size_t lda, const ClBuffer& B,
                size_t b_off, size_t ldb, ClBuffer& C, size_t c_off, size_t ldc,
                float beta) {
#ifdef CYXWIZ_HAS_OPENCL_CLBLAST
        if (ClblastGemm(s, false, false, m, n, k, A, a_off, lda, B, b_off, ldb,
                        C, c_off, ldc, beta)) {
            return true;
        }
#endif
        cl_kernel kernel = s.GemmAb();
        return SetArgs(kernel, static_cast<int>(m), static_cast<int>(n),
                       static_cast<int>(k), A, static_cast<int>(a_off),
                       static_cast<int>(lda), B, static_cast<int>(b_off),
                       static_cast<int>(ldb), C, static_cast<int>(c_off),
                       static_cast<int>(ldc), beta) &&
               Launch2D(s.Queue(), kernel, m, n);
    }
    // C[k x n] += A[m x k]^T * B[m x n]
    bool GemmAtBAccum(OpenclExecutionState& s, size_t m, size_t k, size_t n,
                      const ClBuffer& A, size_t a_off, size_t lda,
                      const ClBuffer& B, size_t b_off, size_t ldb, ClBuffer& C,
                      size_t c_off, size_t ldc) {
#ifdef CYXWIZ_HAS_OPENCL_CLBLAST
        // C[k x n] += A[m x k]^T * B[m x n]
        if (ClblastGemm(s, true, false, k, n, m, A, a_off, lda, B, b_off, ldb,
                        C, c_off, ldc, 1.0f)) {
            return true;
        }
#endif
        cl_kernel kernel = s.GemmAtbAccum();
        return SetArgs(kernel, static_cast<int>(m), static_cast<int>(k),
                       static_cast<int>(n), A, static_cast<int>(a_off),
                       static_cast<int>(lda), B, static_cast<int>(b_off),
                       static_cast<int>(ldb), C, static_cast<int>(c_off),
                       static_cast<int>(ldc)) &&
               Launch2D(s.Queue(), kernel, k, n);
    }
    bool Colsum(OpenclExecutionState& s, size_t rows, size_t cols,
                const ClBuffer& A, size_t lda, ClBuffer& out) {
        cl_kernel kernel = s.Colsum();
        return SetArgs(kernel, static_cast<int>(rows), static_cast<int>(cols), A,
                       static_cast<int>(lda), out) &&
               Launch1D(s.Queue(), kernel, cols);
    }

    OpenclExecutionState* EnsureState(const NeuralOpRequest& request,
                                      NeuralOpStatus& failure) {
        std::string message;
        const int mapped = ProbeIndexFor(request.target, message);
        if (mapped < 0) {
            failure = Fail(BackendFallbackReason::OpenclProviderUnavailable, message);
            return nullptr;
        }
        const size_t index = static_cast<size_t>(mapped);
        if (!states_[index]->Ensure(probe_.gpu_devices[index], message)) {
            failure = Fail(BackendFallbackReason::OpenclProviderUnavailable, message);
            return nullptr;
        }
        return states_[index].get();
    }

    // One layer's forward from a ZERO initial state. Caches are written
    // when has_cache is set (training recompute); dummy buffers otherwise.
    bool RunStackedLayerForward(OpenclExecutionState& s, CellKind kind,
                                size_t batch, size_t seq, size_t hidden,
                                const ClBuffer& d_input,
                                const LayerDeviceWeights& w, ClBuffer& d_gih,
                                ClBuffer& d_ghh, ClBuffer& d_h, ClBuffer& d_c,
                                ClBuffer& d_y, ClBuffer& gate_cache,
                                ClBuffer& cell_cache, bool has_cache,
                                int use_tanh, std::string& detail) {
        const size_t gate_width = GatesFor(kind) * hidden;
        const size_t rows = batch * seq;
        if (!Zero(s.Queue(), s.Fill(), d_h, batch * hidden) ||
            (kind == CellKind::Lstm &&
             !Zero(s.Queue(), s.Fill(), d_c, batch * hidden))) {
            detail = "state reset failed";
            return false;
        }
        if (!GemmABt(s, rows, gate_width, w.in_features, d_input, 0,
                     w.in_features, w.w_ih, 0, w.in_features, d_gih, 0,
                     gate_width, 0.0f)) {
            detail = "input-projection GEMM failed";
            return false;
        }
        const int total = static_cast<int>(batch * hidden);
        for (size_t t = 0; t < seq; ++t) {
            if (!GemmABt(s, batch, gate_width, hidden, d_h, 0, hidden, w.w_hh, 0,
                         hidden, d_ghh, 0, gate_width, 0.0f)) {
                detail = "recurrent-projection GEMM failed";
                return false;
            }
            bool launched;
            if (kind == CellKind::Lstm) {
                launched = SetArgs(s.LstmCell(), d_gih, d_ghh, w.b_ih, w.b_hh, d_c,
                                   d_h, d_y, gate_cache, cell_cache,
                                   static_cast<int>(t), static_cast<int>(seq),
                                   static_cast<int>(hidden), total,
                                   has_cache ? 1 : 0) &&
                           Launch1D(s.Queue(), s.LstmCell(), batch * hidden);
            } else if (kind == CellKind::Gru) {
                launched = SetArgs(s.GruCell(), d_gih, d_ghh, w.b_ih, w.b_hh, d_h,
                                   d_y, gate_cache, static_cast<int>(t),
                                   static_cast<int>(seq),
                                   static_cast<int>(hidden), total,
                                   has_cache ? 1 : 0) &&
                           Launch1D(s.Queue(), s.GruCell(), batch * hidden);
            } else {
                launched = SetArgs(s.RnnCell(), d_gih, d_ghh, w.b_ih, w.b_hh, d_h,
                                   d_y, static_cast<int>(t),
                                   static_cast<int>(seq),
                                   static_cast<int>(hidden), total, use_tanh) &&
                           Launch1D(s.Queue(), s.RnnCell(), batch * hidden);
            }
            if (!launched) {
                detail = "cell kernel launch failed";
                return false;
            }
        }
        return true;
    }

    NeuralOpStatus ExecuteStackedForward(const NeuralOpRequest& request,
                                         NeuralOpBuffers& buffers,
                                         CellKind kind) {
        const size_t layers = request.layers;
        const size_t batch = request.batch;
        const size_t seq = request.seq;
        const size_t input = request.input;
        const size_t hidden = request.hidden;
        const size_t gate_width = GatesFor(kind) * hidden;
        const size_t rows = batch * seq;
        const size_t state_count = layers * batch * hidden;
        const size_t state_outputs = kind == CellKind::Lstm ? 2 : 1;
        const int use_tanh = request.activation == NeuralActivation::Tanh ? 1 : 0;
        const bool wants_states = buffers.outputs.size() == 1 + state_outputs;
        bool states_ok = true;
        if (wants_states) {
            for (size_t i = 1; i <= state_outputs; ++i) {
                states_ok = states_ok && buffers.outputs[i] &&
                            buffers.outputs[i]->NumElements() == state_count;
            }
        }
        if (buffers.inputs.size() != 1 || !buffers.inputs[0] ||
            (buffers.outputs.size() != 1 && !wants_states) || !states_ok ||
            !buffers.outputs[0] ||
            buffers.inputs[0]->NumElements() != rows * input ||
            buffers.outputs[0]->NumElements() != rows * hidden ||
            !StackedWeightsMatch(buffers.weights, layers, gate_width, input,
                                 hidden)) {
            return Fail(BackendFallbackReason::OpenclProviderUnsupportedContract,
                        std::string(NeuralOpName(request.op)) +
                            " buffer contract violated");
        }
        NeuralOpStatus failure;
        OpenclExecutionState* state = EnsureState(request, failure);
        if (!state) return failure;
        OpenclExecutionState& s = *state;
        std::lock_guard<std::mutex> lock(s.ExecuteMutex());
        const size_t f = sizeof(float);
        std::vector<LayerDeviceWeights> weights;
        if (!UploadStackedWeights(s, buffers.weights, layers, gate_width, input,
                                  hidden, weights, failure)) {
            return failure;
        }
        ClBuffer d_x, d_gih, d_ghh, d_h, d_c, d_hn, d_cn, dummy;
        std::vector<ClBuffer> d_y(layers);
        bool allocated = d_x.Allocate(s.Context(), rows * input * f) &&
                         d_gih.Allocate(s.Context(), rows * gate_width * f) &&
                         d_ghh.Allocate(s.Context(), batch * gate_width * f) &&
                         d_h.Allocate(s.Context(), batch * hidden * f) &&
                         d_c.Allocate(s.Context(), batch * hidden * f) &&
                         d_hn.Allocate(s.Context(), state_count * f) &&
                         d_cn.Allocate(s.Context(), state_count * f) &&
                         dummy.Allocate(s.Context(), f);
        for (size_t l = 0; allocated && l < layers; ++l) {
            allocated = d_y[l].Allocate(s.Context(), rows * hidden * f);
        }
        if (!allocated) return AllocFail();
        if (!Upload(s.Queue(), d_x, buffers.inputs[0]->ReadData<float>(),
                    rows * input * f)) {
            return ExecFail("host-to-device transfer failed");
        }
        for (size_t l = 0; l < layers; ++l) {
            const ClBuffer& d_input = l == 0 ? d_x : d_y[l - 1];
            std::string detail;
            if (!RunStackedLayerForward(s, kind, batch, seq, hidden, d_input,
                                        weights[l], d_gih, d_ghh, d_h, d_c,
                                        d_y[l], dummy, dummy, false, use_tanh,
                                        detail)) {
                return ExecFail("layer " + std::to_string(l) + ": " + detail);
            }
            if (!CopyDevice(s.Queue(), d_hn, l * batch * hidden, d_h,
                            batch * hidden) ||
                (kind == CellKind::Lstm &&
                 !CopyDevice(s.Queue(), d_cn, l * batch * hidden, d_c,
                             batch * hidden))) {
                return ExecFail("final state capture failed");
            }
        }
        bool downloaded =
            clFinish(s.Queue()) == CL_SUCCESS &&
            Download(s.Queue(), buffers.outputs[0]->Data<float>(),
                     d_y[layers - 1], rows * hidden * f);
        if (downloaded && wants_states) {
            downloaded =
                Download(s.Queue(), buffers.outputs[1]->Data<float>(), d_hn,
                         state_count * f) &&
                (kind != CellKind::Lstm ||
                 Download(s.Queue(), buffers.outputs[2]->Data<float>(), d_cn,
                          state_count * f));
        }
        if (!downloaded) return ExecFail("device execution or readback failed");
        return Ok();
    }

    NeuralOpStatus ExecuteStackedBackward(const NeuralOpRequest& request,
                                          NeuralOpBuffers& buffers,
                                          CellKind kind) {
        const size_t layers = request.layers;
        const size_t batch = request.batch;
        const size_t seq = request.seq;
        const size_t input = request.input;
        const size_t hidden = request.hidden;
        const size_t gate_width = GatesFor(kind) * hidden;
        const size_t rows = batch * seq;
        bool grads_ok = buffers.gradients.size() == 4 * layers;
        for (size_t l = 0; grads_ok && l < layers; ++l) {
            const size_t in = l == 0 ? input : hidden;
            grads_ok = buffers.gradients[4 * l] && buffers.gradients[4 * l + 1] &&
                       buffers.gradients[4 * l + 2] && buffers.gradients[4 * l + 3] &&
                       buffers.gradients[4 * l]->NumElements() == gate_width * in &&
                       buffers.gradients[4 * l + 1]->NumElements() ==
                           gate_width * hidden &&
                       buffers.gradients[4 * l + 2]->NumElements() == gate_width &&
                       buffers.gradients[4 * l + 3]->NumElements() == gate_width;
        }
        if (buffers.inputs.size() != 2 || buffers.outputs.size() != 1 ||
            !buffers.inputs[0] || !buffers.inputs[1] || !buffers.outputs[0] ||
            buffers.inputs[0]->NumElements() != rows * input ||
            buffers.inputs[1]->NumElements() != rows * hidden ||
            buffers.outputs[0]->NumElements() != rows * input || !grads_ok ||
            !StackedWeightsMatch(buffers.weights, layers, gate_width, input,
                                 hidden)) {
            return Fail(BackendFallbackReason::OpenclProviderUnsupportedContract,
                        std::string(NeuralOpName(request.op)) +
                            " buffer contract violated");
        }
        NeuralOpStatus failure;
        OpenclExecutionState* state = EnsureState(request, failure);
        if (!state) return failure;
        OpenclExecutionState& s = *state;
        std::lock_guard<std::mutex> lock(s.ExecuteMutex());
        const size_t f = sizeof(float);
        const bool lstm = kind == CellKind::Lstm;
        const bool gated = kind != CellKind::Rnn;
        const bool shared_gates = kind != CellKind::Gru;
        const int use_tanh = request.activation == NeuralActivation::Tanh ? 1 : 0;
        std::vector<LayerDeviceWeights> weights;
        if (!UploadStackedWeights(s, buffers.weights, layers, gate_width, input,
                                  hidden, weights, failure)) {
            return failure;
        }
        ClBuffer d_x, d_dy, d_gih, d_ghh, d_h, d_c, d_dhrec, d_dgx, d_dgh, dummy;
        std::vector<ClBuffer> d_y(layers), d_gates(layers), d_ccache(layers),
            d_dx(layers), d_dwih(layers), d_dwhh(layers), d_dbih(layers),
            d_dbhh(layers);
        bool allocated = d_x.Allocate(s.Context(), rows * input * f) &&
                         d_dy.Allocate(s.Context(), rows * hidden * f) &&
                         d_gih.Allocate(s.Context(), rows * gate_width * f) &&
                         d_ghh.Allocate(s.Context(), batch * gate_width * f) &&
                         d_h.Allocate(s.Context(), batch * hidden * f) &&
                         d_c.Allocate(s.Context(), batch * hidden * f) &&
                         d_dhrec.Allocate(s.Context(), batch * hidden * f) &&
                         d_dgx.Allocate(s.Context(), rows * gate_width * f) &&
                         d_dgh.Allocate(s.Context(), shared_gates ? f : rows * gate_width * f) &&
                         dummy.Allocate(s.Context(), f);
        for (size_t l = 0; allocated && l < layers; ++l) {
            const size_t in = l == 0 ? input : hidden;
            allocated = d_y[l].Allocate(s.Context(), rows * hidden * f) &&
                        d_gates[l].Allocate(s.Context(), gated ? rows * 4 * hidden * f : f) &&
                        d_ccache[l].Allocate(s.Context(), lstm ? rows * hidden * f : f) &&
                        d_dx[l].Allocate(s.Context(), rows * in * f) &&
                        d_dwih[l].Allocate(s.Context(), gate_width * in * f) &&
                        d_dwhh[l].Allocate(s.Context(), gate_width * hidden * f) &&
                        d_dbih[l].Allocate(s.Context(), gate_width * f) &&
                        d_dbhh[l].Allocate(s.Context(), gate_width * f);
        }
        if (!allocated) return AllocFail();
        if (!Upload(s.Queue(), d_x, buffers.inputs[0]->ReadData<float>(),
                    rows * input * f) ||
            !Upload(s.Queue(), d_dy, buffers.inputs[1]->ReadData<float>(),
                    rows * hidden * f)) {
            return ExecFail("host-to-device transfer failed");
        }
        // Recompute every layer's forward with caches.
        for (size_t l = 0; l < layers; ++l) {
            const ClBuffer& d_input = l == 0 ? d_x : d_y[l - 1];
            std::string detail;
            if (!RunStackedLayerForward(s, kind, batch, seq, hidden, d_input,
                                        weights[l], d_gih, d_ghh, d_h, d_c,
                                        d_y[l], d_gates[l], d_ccache[l], gated,
                                        use_tanh, detail)) {
                return ExecFail("training forward layer " + std::to_string(l) +
                                ": " + detail);
            }
        }
        const int total = static_cast<int>(batch * hidden);
        const size_t ld_gates = seq * gate_width;
        // BPTT top-down; layer l's dx is layer l-1's dy.
        const ClBuffer* d_dy_cur = &d_dy;
        for (size_t li = layers; li-- > 0;) {
            const LayerDeviceWeights& w = weights[li];
            const size_t in = w.in_features;
            const ClBuffer& d_input = li == 0 ? d_x : d_y[li - 1];
            if (!Zero(s.Queue(), s.Fill(), d_dhrec, batch * hidden) ||
                !Zero(s.Queue(), s.Fill(), d_c, batch * hidden) ||
                !Zero(s.Queue(), s.Fill(), d_dwih[li], gate_width * in) ||
                !Zero(s.Queue(), s.Fill(), d_dwhh[li], gate_width * hidden)) {
                return ExecFail("gradient reset failed");
            }
            for (size_t t = seq; t-- > 0;) {
                bool launched;
                if (lstm) {
                    launched =
                        SetArgs(s.LstmBackwardCell(), *d_dy_cur, d_dhrec, d_c,
                                d_gates[li], d_ccache[li], d_dgx,
                                static_cast<int>(t), static_cast<int>(seq),
                                static_cast<int>(hidden), total) &&
                        Launch1D(s.Queue(), s.LstmBackwardCell(), batch * hidden);
                } else if (kind == CellKind::Gru) {
                    launched =
                        SetArgs(s.GruBackwardCell(), *d_dy_cur, d_dhrec,
                                d_gates[li], d_y[li], d_dgx, d_dgh,
                                static_cast<int>(t), static_cast<int>(seq),
                                static_cast<int>(hidden), total) &&
                        Launch1D(s.Queue(), s.GruBackwardCell(), batch * hidden);
                } else {
                    launched =
                        SetArgs(s.RnnBackwardCell(), *d_dy_cur, d_dhrec,
                                d_y[li], d_dgx, static_cast<int>(t),
                                static_cast<int>(seq), static_cast<int>(hidden),
                                total, use_tanh) &&
                        Launch1D(s.Queue(), s.RnnBackwardCell(), batch * hidden);
                }
                if (!launched) return ExecFail("backward cell launch failed");
                const size_t g_off = t * gate_width;
                const ClBuffer& dgh = shared_gates ? d_dgx : d_dgh;
                // dh for t-1: LSTM has no direct term (beta 0); GRU adds to
                // the direct part the cell wrote (beta 1).
                if (!GemmAB(s, batch, hidden, gate_width, dgh, g_off, ld_gates,
                            w.w_hh, 0, hidden, d_dhrec, 0, hidden,
                            shared_gates ? 0.0f : 1.0f)) {
                    return ExecFail("recurrent gradient GEMM failed");
                }
                if (!GemmAtBAccum(s, batch, gate_width, in, d_dgx, g_off, ld_gates,
                                  d_input, t * in, seq * in, d_dwih[li], 0, in)) {
                    return ExecFail("input weight-gradient GEMM failed");
                }
                if (t > 0 &&
                    !GemmAtBAccum(s, batch, gate_width, hidden, dgh, g_off,
                                  ld_gates, d_y[li], (t - 1) * hidden,
                                  seq * hidden, d_dwhh[li], 0, hidden)) {
                    return ExecFail("hidden weight-gradient GEMM failed");
                }
            }
            if (!GemmAB(s, rows, in, gate_width, d_dgx, 0, gate_width, w.w_ih, 0,
                        in, d_dx[li], 0, in, 0.0f)) {
                return ExecFail("input gradient GEMM failed");
            }
            if (!Colsum(s, rows, gate_width, d_dgx, gate_width, d_dbih[li])) {
                return ExecFail("bias gradient reduction failed");
            }
            if (shared_gates) {
                if (!CopyDevice(s.Queue(), d_dbhh[li], 0, d_dbih[li], gate_width)) {
                    return ExecFail("bias gradient copy failed");
                }
            } else if (!Colsum(s, rows, gate_width, d_dgh, gate_width,
                               d_dbhh[li])) {
                return ExecFail("bias gradient reduction failed");
            }
            d_dy_cur = &d_dx[li];
        }
        bool downloaded =
            clFinish(s.Queue()) == CL_SUCCESS &&
            Download(s.Queue(), buffers.outputs[0]->Data<float>(), d_dx[0],
                     rows * input * f);
        for (size_t l = 0; downloaded && l < layers; ++l) {
            const size_t in = l == 0 ? input : hidden;
            downloaded =
                Download(s.Queue(), buffers.gradients[4 * l]->Data<float>(),
                         d_dwih[l], gate_width * in * f) &&
                Download(s.Queue(), buffers.gradients[4 * l + 1]->Data<float>(),
                         d_dwhh[l], gate_width * hidden * f) &&
                Download(s.Queue(), buffers.gradients[4 * l + 2]->Data<float>(),
                         d_dbih[l], gate_width * f) &&
                Download(s.Queue(), buffers.gradients[4 * l + 3]->Data<float>(),
                         d_dbhh[l], gate_width * f);
        }
        if (!downloaded) return ExecFail("device execution or readback failed");
        return Ok();
    }

    NeuralOpStatus ExecuteAttention(const NeuralOpRequest& r, NeuralDeviceOpBuffers& buffers) {
        const bool backward = r.op == NeuralOp::AttentionBackward;
        const bool alibi = r.position_strategy == NeuralPositionStrategy::Alibi;
        if (!AttentionFitsOpenCl(r)) {
            return Fail(BackendFallbackReason::OpenclProviderUnsupportedContract,
                        "attention dimensions exceed the OpenCL row or buffer limits");
        }
        const size_t q_elements = r.head_dim * r.seq * r.batch * r.heads;
        const size_t kv_elements = r.head_dim * r.kv_seq * r.batch * r.kv_heads;
        const size_t rows = r.seq * r.batch * r.heads;
        const auto& in = buffers.inputs;
        const auto& out = buffers.outputs;
        const size_t lengths_at = backward ? (alibi ? 7u : 6u) : (alibi ? 4u : 3u);
        const bool lengths_ok = !r.key_lengths || (in.size() > lengths_at && in[lengths_at].elements == r.batch);
        const size_t inputs = lengths_at + (r.key_lengths ? 1u : 0u);
        const bool shapes_ok = lengths_ok && (backward
            ? (in.size() == inputs && out.size() == 4 && in[0].elements == q_elements &&
               in[1].elements == kv_elements && in[2].elements == kv_elements && in[3].elements == q_elements &&
               in[4].elements == q_elements && in[5].elements == rows && (!alibi || in[6].elements == r.heads) &&
               out[0].elements == q_elements && out[1].elements == kv_elements && out[2].elements == kv_elements &&
               out[3].elements == rows)
            : (in.size() == inputs && out.size() == 2 && in[0].elements == q_elements &&
               in[1].elements == kv_elements && in[2].elements == kv_elements &&
               (!alibi || in[3].elements == r.heads) && out[0].elements == q_elements && out[1].elements == rows));
        if (!shapes_ok) {
            return Fail(BackendFallbackReason::OpenclProviderUnsupportedContract,
                        "attention buffers do not match the request");
        }
        const auto context = static_cast<cl_context>(buffers.queue.cl_context);
        const auto device = static_cast<cl_device_id>(buffers.queue.cl_device);
        const auto queue = static_cast<cl_command_queue>(buffers.queue.cl_queue);
        std::lock_guard<std::mutex> lock(device_program_.Mutex());
        std::string failure;
        const auto* kernels = device_program_.Attention(context, device, static_cast<int>(r.head_dim), failure);
        if (!kernels) return ExecFail(failure);
        cl_mem inv_mass = nullptr;
        if (backward) {
            inv_mass = device_program_.AttentionInverseMass(queue, rows * sizeof(cl_float));
            if (!inv_mass)
                return Fail(BackendFallbackReason::OpenclProviderWorkspaceExhausted,
                            "attention backward row normalization workspace");
        }
        const auto mem = [](const NeuralDeviceBuffer& b) { return static_cast<cl_mem>(b.handle); };
        cl_mem slopes = alibi ? mem(in[alibi && backward ? 6 : 3]) : nullptr;
        const int has_slopes = alibi ? 1 : 0;
        cl_mem key_lengths = r.key_lengths ? mem(in[lengths_at]) : nullptr;
        const int has_lengths = r.key_lengths ? 1 : 0;
        const int batch = static_cast<int>(r.batch), heads = static_cast<int>(r.heads);
        const int kv_heads = static_cast<int>(r.kv_heads), sq = static_cast<int>(r.seq), sk = static_cast<int>(r.kv_seq);
        const int offset = static_cast<int>(r.query_offset), causal = r.causal ? 1 : 0;
        const int window = static_cast<int>(r.sliding_window);
        const float softcap = r.logit_softcap, scale = r.softmax_scale;
        cl_uint arg = 0;
        bool ok = true;
        const auto set_mem = [&](cl_kernel k, cl_mem m) {
            ok = ok && clSetKernelArg(k, arg++, sizeof(cl_mem), &m) == CL_SUCCESS;
        };
        const auto set_int = [&](cl_kernel k, int v) {
            ok = ok && clSetKernelArg(k, arg++, sizeof(int), &v) == CL_SUCCESS;
        };
        const auto set_float = [&](cl_kernel k, float v) {
            ok = ok && clSetKernelArg(k, arg++, sizeof(float), &v) == CL_SUCCESS;
        };
        const float dropout = r.training ? r.attention_dropout : 0.0f;
        const cl_ulong seed = static_cast<cl_ulong>(r.dropout_seed);
        const auto set_tail = [&](cl_kernel k) {
            for (int v : {batch, heads, kv_heads, sq, sk, offset, causal, window}) set_int(k, v);
            set_float(k, softcap);
            set_float(k, scale);
            set_float(k, dropout);
            ok = ok && clSetKernelArg(k, arg++, sizeof(cl_ulong), &seed) == CL_SUCCESS;
        };
        // Some OpenCL runtimes (e.g. Intel's CPU device) execute commands out
        // of order; explicit barriers order our kernels against ArrayFire's
        // work and against each other. They are free on in-order queues.
        const auto barrier = [&]() {
            ok = ok && clEnqueueBarrierWithWaitList(queue, 0, nullptr, nullptr) == CL_SUCCESS;
        };
        barrier();
        const size_t local[3] = {64, 1, 1};
        const auto launch3 = [&](cl_kernel k, size_t rows_to_cover, size_t dim1) {
            const size_t global[3] = {((rows_to_cover + 63) / 64) * 64, dim1, r.batch};
            ok = ok && clEnqueueNDRangeKernel(queue, k, 3, nullptr, global, local, 0, nullptr, nullptr) == CL_SUCCESS;
        };
        if (!backward) {
            cl_kernel k = kernels->forward;
            arg = 0;
            set_mem(k, mem(in[0])); set_mem(k, mem(in[1])); set_mem(k, mem(in[2]));
            set_mem(k, slopes); set_int(k, has_slopes);
            set_mem(k, key_lengths); set_int(k, has_lengths);
            set_mem(k, mem(out[0])); set_mem(k, mem(out[1]));
            set_tail(k);
            launch3(k, r.seq, r.heads);
            barrier();
            return ok ? Ok() : ExecFail("attention_forward launch failed");
        }
        cl_kernel kd = kernels->delta;
        arg = 0;
        set_mem(kd, mem(in[3])); set_mem(kd, mem(in[4])); set_mem(kd, mem(out[3])); set_int(kd, static_cast<int>(rows));
        const size_t delta_global = ((rows + 63) / 64) * 64;
        const size_t delta_local = 64;
        ok = ok && clEnqueueNDRangeKernel(queue, kd, 1, nullptr, &delta_global, &delta_local, 0, nullptr, nullptr) ==
                       CL_SUCCESS;
        barrier();  // dQ and dK/dV read delta
        cl_kernel kq = kernels->dq;
        arg = 0;
        set_mem(kq, mem(in[0])); set_mem(kq, mem(in[1])); set_mem(kq, mem(in[2])); set_mem(kq, mem(in[4]));
        set_mem(kq, mem(in[5])); set_mem(kq, mem(out[3])); set_mem(kq, slopes); set_int(kq, has_slopes);
        set_mem(kq, key_lengths); set_int(kq, has_lengths);
        set_mem(kq, mem(out[0])); set_mem(kq, inv_mass);
        set_tail(kq);
        launch3(kq, r.seq, r.heads);
        barrier();  // dK/dV reads the reciprocal probability mass written by dQ
        cl_kernel kkv = kernels->dkdv;
        arg = 0;
        set_mem(kkv, mem(in[0])); set_mem(kkv, mem(in[1])); set_mem(kkv, mem(in[2])); set_mem(kkv, mem(in[4]));
        set_mem(kkv, mem(in[5])); set_mem(kkv, mem(out[3])); set_mem(kkv, slopes); set_int(kkv, has_slopes);
        set_mem(kkv, key_lengths); set_int(kkv, has_lengths);
        set_mem(kkv, mem(out[1])); set_mem(kkv, mem(out[2])); set_mem(kkv, inv_mass);
        set_tail(kkv);
        launch3(kkv, r.kv_seq, r.kv_heads);
        barrier();
        return ok ? Ok() : ExecFail("attention_backward launch failed");
    }

    // One GAE launch covers at most this many steps of every copy, and at
    // most kGaeLaunchElements steps times copies (at least one step): each
    // copy's steps run one after another in one work-item, so a launch over
    // all of a long call could outlast the operating system's GPU time limit
    static constexpr size_t kGaeLaunchSteps = 2048;
    static constexpr size_t kGaeLaunchElements = size_t{1} << 22;

    // PPO's sampling, loss or advantages on ArrayFire's queue. Barriers order
    // the launches against ArrayFire's work and each other on an
    // out-of-order queue; they are free on an in-order queue.
    NeuralOpStatus ExecutePpo(const NeuralOpRequest& r, NeuralDeviceOpBuffers& buffers) {
        const std::string mismatch = ppo_contract::BufferError(r, buffers);
        if (!mismatch.empty()) return Fail(BackendFallbackReason::OpenclProviderUnsupportedContract, mismatch);
        const auto& in = buffers.inputs;
        const auto& out = buffers.outputs;
        const auto context = static_cast<cl_context>(buffers.queue.cl_context);
        const auto device = static_cast<cl_device_id>(buffers.queue.cl_device);
        const auto queue = static_cast<cl_command_queue>(buffers.queue.cl_queue);
        std::lock_guard<std::mutex> lock(device_program_.Mutex());
        std::string failure;
        const DeviceResidentProgram::PpoKernels* kernels = device_program_.Ppo(context, device, failure);
        if (!kernels) return ExecFail(failure);
        const auto mem = [](const NeuralDeviceBuffer& b) { return static_cast<cl_mem>(b.handle); };
        const bool discrete = r.ppo_discrete;
        const int rows = static_cast<int>(r.batch), width = static_cast<int>(r.ppo_width);
        const int discrete_flag = discrete ? 1 : 0;
        bool ok = true;
        cl_kernel kernel = nullptr;
        cl_uint arg = 0;
        const auto set = [&](size_t size, const void* value) {
            ok = ok && clSetKernelArg(kernel, arg++, size, value) == CL_SUCCESS;
        };
        // A buffer argument; null for one the kernel does not read (a
        // categorical policy's log_std and grad_log_std)
        const auto set_mem = [&](cl_mem m) { set(sizeof(cl_mem), m ? &m : nullptr); };
        const auto launch = [&](size_t global, size_t local) {
            ok = ok && clEnqueueNDRangeKernel(queue, kernel, 1, nullptr, &global, &local, 0, nullptr, nullptr) ==
                           CL_SUCCESS &&
                 clEnqueueBarrierWithWaitList(queue, 0, nullptr, nullptr) == CL_SUCCESS;
        };
        const auto groups_of = [](size_t n, size_t local) { return ((n + local - 1) / local) * local; };
        ok = clEnqueueBarrierWithWaitList(queue, 0, nullptr, nullptr) == CL_SUCCESS;

        if (r.op == NeuralOp::PpoSample) {
            kernel = kernels->sample;
            const cl_ulong seed = r.ppo_seed;
            set_mem(mem(in[0]));
            set_mem(mem(in[1]));
            set_mem(discrete ? nullptr : mem(in[2]));
            set_mem(mem(out[0]));
            set(sizeof(int), &rows);
            set(sizeof(int), &width);
            set(sizeof(int), &discrete_flag);
            set(sizeof(cl_ulong), &seed);
            launch(groups_of(r.batch, 128), 128);
            return ok ? Ok() : ExecFail("ppo_sample launch failed");
        }
        if (r.op == NeuralOp::PpoLoss) {
            kernel = kernels->loss;
            const float clip = r.ppo_clip_range, clip_vf = r.ppo_clip_range_vf;
            const float ent = r.ppo_ent_coef, vf = r.ppo_vf_coef;
            const int normalize = r.ppo_normalize_advantage ? 1 : 0;
            for (size_t i = 0; i < 7; ++i) set_mem(mem(in[i]));
            set_mem(discrete ? nullptr : mem(in[7]));
            for (size_t i = 0; i < 4; ++i) set_mem(mem(out[i]));
            set_mem(discrete ? nullptr : mem(out[4]));
            set(sizeof(int), &rows);
            set(sizeof(int), &width);
            set(sizeof(int), &discrete_flag);
            set(sizeof(float), &clip);
            set(sizeof(float), &clip_vf);
            set(sizeof(float), &ent);
            set(sizeof(float), &vf);
            set(sizeof(int), &normalize);
            set(kernels->loss_group * sizeof(float), nullptr);  // the group's sums, in local memory
            launch(kernels->loss_group, kernels->loss_group);
            return ok ? Ok() : ExecFail("ppo_loss launch failed");
        }

        // PpoGae, from the last step back
        kernel = kernels->gae;
        const int steps = static_cast<int>(r.ppo_steps);
        const float gamma = r.ppo_gamma, lambda = r.ppo_gae_lambda;
        for (size_t i = 0; i < 4; ++i) set_mem(mem(in[i]));
        set_mem(mem(out[0]));
        set_mem(mem(out[1]));
        set(sizeof(int), &steps);
        set(sizeof(int), &rows);  // the copies
        const cl_uint range_arg = arg;  // t_begin, t_end: set per launch
        arg += 2;
        set(sizeof(float), &gamma);
        set(sizeof(float), &lambda);
        const size_t span = std::max<size_t>(1, std::min(kGaeLaunchSteps, kGaeLaunchElements / r.batch));
        for (size_t end = r.ppo_steps; ok && end > 0;) {
            const size_t begin = end > span ? end - span : 0;
            const int t_begin = static_cast<int>(begin), t_end = static_cast<int>(end);
            ok = clSetKernelArg(kernel, range_arg, sizeof(int), &t_begin) == CL_SUCCESS &&
                 clSetKernelArg(kernel, range_arg + 1, sizeof(int), &t_end) == CL_SUCCESS;
            launch(groups_of(r.batch, 64), 64);
            end = begin;
        }
        return ok ? Ok() : ExecFail("ppo_gae launch failed");
    }

    // The joint Adam step on ArrayFire's queue: with the clip, one launch for
    // every gradient's sum of squares, then one update launch per
    // kAdamApplyTensors tensors (the update launches are independent of each
    // other). Barriers order them against ArrayFire's work and the partial
    // sums' reuse on an out-of-order queue; they are free on an in-order queue.
    NeuralOpStatus ExecuteAdamStep(const NeuralOpRequest& r, NeuralDeviceOpBuffers& buffers) {
        const std::string mismatch = adam_contract::BufferError(r, buffers);
        if (!mismatch.empty()) return Fail(BackendFallbackReason::OpenclProviderUnsupportedContract, mismatch);
        const auto& in = buffers.inputs;
        const auto& out = buffers.outputs;
        // Each tensor has its own count. A count that fits in a Float32 buffer
        // also fits cl_long with room for the last grid-stride increment.
        for (size_t t = 0; t < r.adam_tensors; ++t) {
            if (in[4 * t].elements > std::numeric_limits<size_t>::max() / sizeof(cl_float))
                return Fail(BackendFallbackReason::OpenclProviderUnsupportedContract,
                            "adam_step tensor exceeds the Float32 buffer size range");
        }
        const auto context = static_cast<cl_context>(buffers.queue.cl_context);
        const auto device = static_cast<cl_device_id>(buffers.queue.cl_device);
        const auto queue = static_cast<cl_command_queue>(buffers.queue.cl_queue);
        std::lock_guard<std::mutex> lock(device_program_.Mutex());
        std::string failure;
        const DeviceResidentProgram::AdamKernels* kernels = device_program_.Adam(context, device, failure);
        if (!kernels) return ExecFail(failure);
        const size_t tensors = r.adam_tensors;
        const size_t local = kernels->group;
        const auto mem = [](const NeuralDeviceBuffer& b) { return static_cast<cl_mem>(b.handle); };
        bool ok = true;
        cl_kernel kernel = nullptr;
        cl_uint arg = 0;
        const auto set = [&](size_t size, const void* value) {
            ok = ok && clSetKernelArg(kernel, arg++, size, value) == CL_SUCCESS;
        };
        // A buffer argument; null for a tensor slot the call does not fill
        const auto set_mem = [&](cl_mem m) { set(sizeof(cl_mem), m ? &m : nullptr); };
        const auto set_count = [&](size_t n) {
            const cl_long count = static_cast<cl_long>(n);
            set(sizeof(cl_long), &count);
        };
        const auto launch = [&](size_t groups, size_t rows) {
            const size_t global[2] = {groups * local, rows};
            const size_t group[2] = {local, 1};
            ok = ok && clEnqueueNDRangeKernel(queue, kernel, 2, nullptr, global, group, 0, nullptr, nullptr) == CL_SUCCESS;
        };
        const auto barrier = [&]() { ok = ok && clEnqueueBarrierWithWaitList(queue, 0, nullptr, nullptr) == CL_SUCCESS; };
        barrier();

        const float max_norm = r.adam_max_norm;
        int partials = 0;
        if (max_norm > 0.0f) {
            kernel = kernels->sumsq;
            arg = 0;
            for (size_t t = 0; t < kAdamSumsqTensors; ++t) {
                set_mem(t < tensors ? mem(in[4 * t + 1]) : nullptr);
                set_count(t < tensors ? in[4 * t + 1].elements : 0);
            }
            set_mem(kernels->partial);
            set(local * sizeof(cl_float2), nullptr);
            launch(kAdamSumsqGroups, tensors);
            barrier();
            partials = static_cast<int>(tensors * kAdamSumsqGroups);
        }
        const float lr = r.adam_learning_rate, b1 = r.adam_beta1, b2 = r.adam_beta2, eps = r.adam_epsilon;
        const float bc1 = r.adam_bias_correction1, bc2 = r.adam_bias_correction2;
        kernel = kernels->apply;
        for (size_t first = 0; ok && first < tensors; first += kAdamApplyTensors) {
            const size_t here = std::min(kAdamApplyTensors, tensors - first);
            size_t most = 0;
            arg = 0;
            for (size_t i = 0; i < kAdamApplyTensors; ++i) {
                const size_t t = first + i;
                for (size_t b = 0; b < 4; ++b) set_mem(i < here ? mem(in[4 * t + b]) : nullptr);
                for (size_t b = 0; b < 3; ++b) set_mem(i < here ? mem(out[3 * t + b]) : nullptr);
                set_count(i < here ? in[4 * t].elements : 0);
                if (i < here) most = std::max(most, in[4 * t].elements);
            }
            set_mem(kernels->partial);
            set(sizeof(int), &partials);
            for (const float* value : {&max_norm, &lr, &b1, &b2, &eps, &bc1, &bc2}) set(sizeof(float), value);
            // The norm, once: from the first launch
            set_mem(first == 0 && adam_contract::WantsNorm(r, buffers) ? mem(out[3 * tensors]) : nullptr);
            set(local * sizeof(cl_float2), nullptr);
            launch(std::min(kAdamApplyGroups, 1 + (most - 1) / local), here);
        }
        barrier();
        return ok ? Ok() : ExecFail("adam_step launch failed");
    }

    // The small networks on ArrayFire's queue: the forward in one launch, the
    // backward in two (the deltas, then the parameters' gradients when asked
    // for), each over both networks. Barriers order them against ArrayFire's
    // work, each other and the delta workspace's reuse on an out-of-order
    // queue; they are free on an in-order queue.
    NeuralOpStatus ExecuteMlp(const NeuralOpRequest& r, NeuralDeviceOpBuffers& buffers) {
        const std::string mismatch = mlp_contract::BufferError(r, buffers);
        if (!mismatch.empty()) return Fail(BackendFallbackReason::OpenclProviderUnsupportedContract, mismatch);
        const bool backward = r.op == NeuralOp::MlpBackward;
        const size_t nets = r.mlp_networks, rows = r.batch;
        const auto& in = buffers.inputs;
        const auto& out = buffers.outputs;
        const auto mem = [](const NeuralDeviceBuffer& b) { return static_cast<cl_mem>(b.handle); };
        // Each network's shape and buffers; a second network's stay empty and null
        MlpShapeCl shape[2];
        cl_mem w[2][kMlpLayers] = {}, b[2][kMlpLayers] = {}, dw[2][kMlpLayers] = {}, db[2][kMlpLayers] = {};
        cl_mem y[2] = {}, z[2] = {}, dy[2] = {}, dx[2] = {};
        size_t widest = 1, widest_hidden = 1, z_widths = 0;
        int tiles[2] = {};  // the gradient kernel's work-groups per network
        size_t gradients = 0;  // the dX outputs follow the parameters' gradients
        if (backward && r.mlp_parameter_gradients)
            for (size_t n = 0; n < nets; ++n) gradients += 2 * mlp_contract::ChainOf(r, n).layers;
        for (size_t n = 0, i = 1, o = 0; n < nets; ++n) {
            const mlp_contract::Chain c = mlp_contract::ChainOf(r, n);
            MlpShapeCl& s = shape[n];
            s.layers = static_cast<cl_int>(c.layers);
            s.slope = c.slope;
            s.alpha = c.alpha;
            size_t zoff = 0;
            for (size_t l = 0; l <= c.layers; ++l) {
                s.widths[l] = static_cast<cl_int>(c.widths[l]);
                widest = std::max(widest, c.widths[l]);
                if (l > 0) widest_hidden = std::max(widest_hidden, c.widths[l]);
            }
            for (size_t l = 0; l < c.layers; ++l) {
                s.acts[l] = static_cast<cl_int>(c.acts[l]);
                s.zoff[l] = static_cast<cl_int>(zoff);
                zoff += c.widths[l + 1];
            }
            s.zoff[c.layers] = static_cast<cl_int>(zoff);
            z_widths += zoff;
            if (!backward) {
                for (size_t l = 0; l < c.layers; ++l, i += 2) {
                    w[n][l] = mem(in[i]);
                    b[n][l] = mem(in[i + 1]);
                }
                y[n] = mem(out[n]);
                if (r.training) z[n] = mem(out[nets + n]);
                continue;
            }
            for (size_t l = 0; l < c.layers; ++l, ++i) {
                w[n][l] = mem(in[i]);
                if (!r.mlp_parameter_gradients) continue;
                dw[n][l] = mem(out[o]);
                db[n][l] = mem(out[o + 1]);
                o += 2;
                // MLP_GT x MLP_GT tiles of [units x (inputs + 1)]
                tiles[n] += static_cast<int>((c.widths[l + 1] + kMlpGradTile - 1) / kMlpGradTile *
                                             ((c.widths[l] + kMlpGradTile) / kMlpGradTile));
            }
            z[n] = mem(in[i]);
            dy[n] = mem(in[i + 1]);
            i += 2;
            if (r.mlp_input_gradient) dx[n] = mem(out[gradients + n]);
        }

        const auto context = static_cast<cl_context>(buffers.queue.cl_context);
        const auto device = static_cast<cl_device_id>(buffers.queue.cl_device);
        const auto queue = static_cast<cl_command_queue>(buffers.queue.cl_queue);
        std::lock_guard<std::mutex> lock(device_program_.Mutex());
        std::string failure;
        DeviceResidentProgram::MlpKernels* kernels = device_program_.Mlp(context, device, failure);
        if (!kernels) return ExecFail(failure);
        // Work-items per group: the widest layer in whole 32s, at most 256 and
        // what the device takes (the sums do not depend on it)
        const size_t threads =
            std::min(kernels->most_threads, std::min(kMlpMostThreads, std::max<size_t>(32, (widest_hidden + 31) / 32 * 32)));
        const size_t groups = (rows + kMlpRowsPerGroup - 1) / kMlpRowsPerGroup;
        const cl_int rows_arg = static_cast<cl_int>(rows);
        bool ok = true;
        cl_kernel kernel = nullptr;
        cl_uint arg = 0;
        const auto set = [&](size_t size, const void* value) {
            ok = ok && clSetKernelArg(kernel, arg++, size, value) == CL_SUCCESS;
        };
        // A buffer argument; null for a slot the call does not fill
        const auto set_mem = [&](cl_mem m) { set(sizeof(cl_mem), m ? &m : nullptr); };
        const auto set_layers = [&](const cl_mem (&list)[kMlpLayers]) {
            for (const cl_mem m : list) set_mem(m);
        };
        const auto launch_rows = [&]() {
            const size_t global[2] = {groups * threads, nets};
            const size_t local[2] = {threads, 1};
            ok = ok && clEnqueueNDRangeKernel(queue, kernel, 2, nullptr, global, local, 0, nullptr, nullptr) == CL_SUCCESS;
        };
        const auto barrier = [&]() { ok = ok && clEnqueueBarrierWithWaitList(queue, 0, nullptr, nullptr) == CL_SUCCESS; };

        if (!backward) {
            const size_t local_bytes = 2 * kMlpRowsPerGroup * widest * sizeof(float);
            if (local_bytes > kernels->forward_local)
                return ExecFail("mlp_forward needs " + std::to_string(local_bytes) + " bytes of local memory; the device gives " +
                                std::to_string(kernels->forward_local));
            const cl_int maxw = static_cast<cl_int>(widest);
            kernel = kernels->forward;
            set_mem(mem(in[0]));
            set_layers(w[0]);
            set_layers(b[0]);
            set_layers(w[1]);
            set_layers(b[1]);
            for (const cl_mem m : {y[0], y[1], z[0], z[1]}) set_mem(m);
            set(sizeof(MlpShapeCl), &shape[0]);
            set(sizeof(MlpShapeCl), &shape[1]);
            set(sizeof(cl_int), &rows_arg);
            set(sizeof(cl_int), &maxw);
            set(local_bytes, nullptr);
            barrier();
            launch_rows();
            barrier();
            return ok ? Ok() : ExecFail("mlp_forward launch failed");
        }

        // The weight tile's inputs: one work-item each, as many as the group
        // has (in whole 32s) while the rows and the tile fit the local memory
        const size_t rows_bytes = 2 * kMlpRowsPerGroup * widest_hidden * sizeof(float);
        const size_t room = kernels->deltas_local > rows_bytes ? kernels->deltas_local - rows_bytes : 0;
        size_t chunk = std::min(threads, room / (kMlpTileFloats * sizeof(float)));
        if (chunk >= 32) chunk = chunk / 32 * 32;
        if (chunk == 0)
            return ExecFail("mlp_backward needs more than " + std::to_string(rows_bytes) +
                            " bytes of local memory; the device gives " + std::to_string(kernels->deltas_local));
        cl_mem delta = device_program_.MlpWorkspace(rows * z_widths * sizeof(float));
        if (!delta) return Fail(BackendFallbackReason::OpenclProviderWorkspaceExhausted, "mlp delta workspace");
        const cl_int maxw = static_cast<cl_int>(widest_hidden), ic = static_cast<cl_int>(chunk);
        kernel = kernels->deltas;
        set_layers(w[0]);
        set_layers(w[1]);
        for (const cl_mem m : {z[0], z[1], dy[0], dy[1], delta, dx[0], dx[1]}) set_mem(m);
        set(sizeof(MlpShapeCl), &shape[0]);
        set(sizeof(MlpShapeCl), &shape[1]);
        set(sizeof(cl_int), &rows_arg);
        set(sizeof(cl_int), &maxw);
        set(sizeof(cl_int), &ic);
        set(rows_bytes + kMlpTileFloats * chunk * sizeof(float), nullptr);
        barrier();
        launch_rows();
        barrier();
        if (!r.mlp_parameter_gradients) return ok ? Ok() : ExecFail("mlp_backward deltas launch failed");
        const cl_int tiles0 = tiles[0];
        kernel = kernels->grads;
        arg = 0;
        for (const cl_mem m : {mem(in[0]), z[0], z[1], delta}) set_mem(m);
        set_layers(dw[0]);
        set_layers(db[0]);
        set_layers(dw[1]);
        set_layers(db[1]);
        set(sizeof(MlpShapeCl), &shape[0]);
        set(sizeof(MlpShapeCl), &shape[1]);
        set(sizeof(cl_int), &rows_arg);
        set(sizeof(cl_int), &tiles0);
        const size_t group = kMlpGradTile * kMlpGradTile;
        const size_t global = static_cast<size_t>(tiles[0] + tiles[1]) * group;
        ok = ok && clEnqueueNDRangeKernel(queue, kernel, 1, nullptr, &global, &group, 0, nullptr, nullptr) == CL_SUCCESS;
        barrier();
        return ok ? Ok() : ExecFail("mlp_backward launch failed");
    }

    // 2D convolution on ArrayFire's queue (kConvKernelSource): the forward in
    // one launch; the backward in three, the input gradient and the weight
    // gradient's partial sums (independent: both read only), then the partial
    // sums' reduce. Barriers order them against ArrayFire's work, each other
    // and the partial workspace's reuse.
    NeuralOpStatus ExecuteConv2d(const NeuralOpRequest& r, NeuralDeviceOpBuffers& buffers) {
        const std::string mismatch = conv2d_contract::BufferError(r, buffers);
        if (!mismatch.empty()) return Fail(BackendFallbackReason::OpenclProviderUnsupportedContract, mismatch);
        const conv2d_contract::Geometry g = conv2d_contract::GeometryOf(r);
        const bool backward = r.op == NeuralOp::Conv2dBackward;
        const auto& in = buffers.inputs;
        const auto& out = buffers.outputs;
        const auto mem = [](const NeuralDeviceBuffer& b) { return static_cast<cl_mem>(b.handle); };
        const auto context = static_cast<cl_context>(buffers.queue.cl_context);
        const auto device = static_cast<cl_device_id>(buffers.queue.cl_device);
        const auto queue = static_cast<cl_command_queue>(buffers.queue.cl_queue);
        std::lock_guard<std::mutex> lock(device_program_.Mutex());
        std::string failure;
        DeviceResidentProgram::ConvKernels* kernels = device_program_.Conv(context, device, failure);
        if (!kernels) return ExecFail(failure);
        bool ok = true;
        cl_kernel kernel = nullptr;
        cl_uint arg = 0;
        const auto set = [&](size_t size, const void* value) {
            ok = ok && clSetKernelArg(kernel, arg++, size, value) == CL_SUCCESS;
        };
        // A buffer argument; null for the bias the call does not have
        const auto set_mem = [&](cl_mem m) { set(sizeof(cl_mem), m ? &m : nullptr); };
        const auto set_ints = [&](std::initializer_list<cl_int> values) {
            for (const cl_int v : values) set(sizeof(cl_int), &v);
        };
        const auto begin = [&](cl_kernel which) {
            kernel = which;
            arg = 0;
        };
        const auto launch = [&](size_t items, size_t tiles, size_t chunks, size_t local) {
            const size_t global[3] = {RoundUp(std::max<size_t>(items, 1), local), tiles, chunks};
            const size_t group[3] = {local, 1, 1};
            ok = ok && clEnqueueNDRangeKernel(queue, kernel, 3, nullptr, global, group, 0, nullptr, nullptr) == CL_SUCCESS;
        };
        const auto barrier = [&]() { ok = ok && clEnqueueBarrierWithWaitList(queue, 0, nullptr, nullptr) == CL_SUCCESS; };
        const size_t kk2 = static_cast<size_t>(g.k) * g.k;
        const size_t tiles_out = (static_cast<size_t>(g.Cout) + kConvTile - 1) / kConvTile;
        const size_t tiles_in = (static_cast<size_t>(g.C) + kConvTile - 1) / kConvTile;
        // Channels whose weights are staged at once: within kConvWeightFloats
        // (at least one) and the local memory the kernel can take
        const auto block_of = [&](int channels, size_t local, const char* what, cl_int& block,
                                  NeuralOpStatus& status) {
            block = static_cast<cl_int>(
                std::min<size_t>(static_cast<size_t>(channels), std::max<size_t>(1, kConvWeightFloats / (kk2 * kConvTile))));
            const size_t bytes = static_cast<size_t>(block) * kk2 * kConvTile * sizeof(float);
            if (bytes <= local) return true;
            status = ExecFail(std::string(what) + " needs " + std::to_string(bytes) +
                              " bytes of local memory; the device gives " + std::to_string(local));
            return false;
        };
        const cl_int H = g.H, W = g.W, C = g.C, k = g.k, stride = g.stride, pad = g.pad, OH = g.OH, OW = g.OW,
                     Cout = g.Cout, N = g.N;
        NeuralOpStatus status;
        cl_int block = 0;

        if (!backward) {
            if (!block_of(g.C, kernels->forward_local, "conv2d_forward", block, status)) return status;
            begin(kernels->forward);
            for (const cl_mem m : {mem(in[0]), mem(in[1]), r.conv_bias ? mem(in[2]) : nullptr, mem(out[0])})
                set_mem(m);
            set_ints({H, W, C, k, stride, pad, OH, OW, Cout, N, block});
            set(static_cast<size_t>(block) * kk2 * kConvTile * sizeof(float), nullptr);
            barrier();
            launch(g.P * g.N, tiles_out, 1, kernels->forward_group);
            barrier();
            return ok ? Ok() : ExecFail("conv2d_forward launch failed");
        }

        if (!block_of(g.Cout, kernels->input_local, "conv2d_backward", block, status)) return status;
        const ConvPartials partials = ConvPartialsOf(g, r.conv_bias, kernels->partial_group);
        const auto [rows, row_lanes, pixel_lanes, row_blocks, chunk, chunks] = partials;
        cl_mem partial = device_program_.ConvWorkspace(chunks * rows * g.Cout * sizeof(float));
        if (!partial)
            return Fail(BackendFallbackReason::OpenclProviderWorkspaceExhausted, "conv2d weight-gradient workspace");

        barrier();
        begin(kernels->input_grad);
        for (const cl_mem m : {mem(in[2]), mem(in[1]), mem(out[0])}) set_mem(m);
        set_ints({H, W, C, k, stride, pad, OH, OW, Cout, N, block});
        set(static_cast<size_t>(block) * kk2 * kConvTile * sizeof(float), nullptr);
        launch(g.InputElements() / g.C, tiles_in, 1, kernels->input_group);

        begin(kernels->weight_partial);
        for (const cl_mem m : {mem(in[0]), mem(in[2]), partial}) set_mem(m);
        set_ints({H, W, C, k, stride, pad, OH, OW, Cout, N, static_cast<cl_int>(rows), static_cast<cl_int>(row_lanes)});
        const cl_long chunk_arg = static_cast<cl_long>(chunk);
        set(sizeof(cl_long), &chunk_arg);
        set(kernels->partial_group * sizeof(float), nullptr);
        launch(row_blocks * kernels->partial_group, tiles_out, chunks, kernels->partial_group);
        barrier();

        begin(kernels->weight_reduce);
        for (const cl_mem m : {partial, mem(out[1]), r.conv_bias ? mem(out[2]) : nullptr}) set_mem(m);
        set_ints({static_cast<cl_int>(rows), static_cast<cl_int>(g.K), Cout, static_cast<cl_int>(chunks)});
        launch(rows * g.Cout, 1, 1, kernels->reduce_group);
        barrier();
        return ok ? Ok() : ExecFail("conv2d_backward launch failed");
    }

    NeuralOpStatus ExecuteDevice(const NeuralOpRequest& request,
                                 NeuralDeviceOpBuffers& buffers) override {
        const NeuralCapability capability = QueryCapability(request);
        if (!capability.supported) return Fail(capability.reason, capability.detail);
        if (buffers.queue.platform != DeviceType::OPENCL || !buffers.queue.cl_context ||
            !buffers.queue.cl_queue || !buffers.queue.cl_device) {
            return Fail(BackendFallbackReason::OpenclProviderUnsupportedContract,
                        "device-resident execution needs an OpenCL context, queue and device");
        }
        // This tenant serves GPU devices (like its v1 ops). ArrayFire's OpenCL
        // backend can also expose CPU devices; those keep the ArrayFire path.
        cl_device_type device_type = 0;
        if (clGetDeviceInfo(static_cast<cl_device_id>(buffers.queue.cl_device), CL_DEVICE_TYPE, sizeof(device_type),
                            &device_type, nullptr) != CL_SUCCESS ||
            (device_type & CL_DEVICE_TYPE_GPU) == 0) {
            return Fail(BackendFallbackReason::OpenclProviderUnsupportedContract,
                        "the active OpenCL device is not a GPU; this tenant serves GPU devices only");
        }
        if (request.op == NeuralOp::AttentionForward || request.op == NeuralOp::AttentionBackward) {
            return ExecuteAttention(request, buffers);
        }
        if (request.op == NeuralOp::PpoSample || request.op == NeuralOp::PpoLoss || request.op == NeuralOp::PpoGae)
            return ExecutePpo(request, buffers);
        if (request.op == NeuralOp::AdamStep) return ExecuteAdamStep(request, buffers);
        if (request.op == NeuralOp::MlpForward || request.op == NeuralOp::MlpBackward) return ExecuteMlp(request, buffers);
        if (request.op == NeuralOp::Conv2dForward || request.op == NeuralOp::Conv2dBackward)
            return ExecuteConv2d(request, buffers);
        if (buffers.inputs.size() != 1 || buffers.outputs.size() != 1 ||
            buffers.inputs[0].elements != request.elements ||
            buffers.outputs[0].elements != request.elements) {
            return Fail(BackendFallbackReason::OpenclProviderUnsupportedContract,
                        "device_probe needs one input and one output of request.elements");
        }
        const auto context = static_cast<cl_context>(buffers.queue.cl_context);
        const auto device = static_cast<cl_device_id>(buffers.queue.cl_device);
        std::string failure;
        if (!device_program_.Ensure(context, device, failure)) return ExecFail(failure);
        std::lock_guard<std::mutex> lock(device_program_.Mutex());
        cl_kernel kernel = device_program_.Probe();
        cl_mem x = static_cast<cl_mem>(buffers.inputs[0].handle);
        cl_mem y = static_cast<cl_mem>(buffers.outputs[0].handle);
        const int n = static_cast<int>(request.elements);
        if (clSetKernelArg(kernel, 0, sizeof(cl_mem), &x) != CL_SUCCESS ||
            clSetKernelArg(kernel, 1, sizeof(cl_mem), &y) != CL_SUCCESS ||
            clSetKernelArg(kernel, 2, sizeof(int), &n) != CL_SUCCESS) {
            return ExecFail("device_probe argument binding failed");
        }
        const size_t local = 64;
        const size_t global = ((request.elements + local - 1) / local) * local;
        // Enqueue on ArrayFire's queue between barriers (ordered with its work
        // even on out-of-order queues), no finish.
        const auto probe_queue = static_cast<cl_command_queue>(buffers.queue.cl_queue);
        if (clEnqueueBarrierWithWaitList(probe_queue, 0, nullptr, nullptr) != CL_SUCCESS ||
            clEnqueueNDRangeKernel(probe_queue, kernel, 1, nullptr, &global, &local, 0, nullptr, nullptr) != CL_SUCCESS ||
            clEnqueueBarrierWithWaitList(probe_queue, 0, nullptr, nullptr) != CL_SUCCESS) {
            return ExecFail("device_probe launch failed");
        }
        return Ok();
    }

    // The provider's GPU for ArrayFire's OpenCL device `target.device_id`
    // (see the file's head); -1 with why when it has none. Once a device is
    // identified, a lookup.
    int ProbeIndexFor(const NeuralDeviceTarget& target, std::string& why) const {
        const int af_id = target.device_id;
        if (af_id < 0) {
            why = "ArrayFire OpenCL device " + std::to_string(af_id) + " does not exist";
            return -1;
        }
        if (const auto known = identified_.Find(af_id)) {
            if (known->index < 0) why = known->why;
            return known->index;
        }
        // Identify it now when ArrayFire is on it on this thread
        bool on_it = false;
        try {
            on_it = af::getActiveBackend() == AF_BACKEND_OPENCL && af::getDevice() == af_id;
        } catch (...) {
            on_it = false;
        }
        if (on_it) {
            opencl_match::Match match = IdentifyActiveDevice(af_id);
            if (match.index >= 0 && match.uncertain.empty())
                spdlog::debug("OpenCL provider: ArrayFire OpenCL device {} is the provider's GPU {} (by {})", af_id,
                              match.index, opencl_match::MatchedByName(match.by));
            const opencl_match::Match kept = identified_.Keep(
                af_id, std::move(match), gpu_descriptors_, [](const std::string& warning) { spdlog::warn("{}", warning); });
            if (kept.index < 0) why = kept.why;
            return kept.index;
        }
        // Not identified yet in this process (Compile, before any run): the
        // provider's own index, not remembered
        if (static_cast<size_t>(af_id) >= probe_.gpu_devices.size()) {
            why = "target OpenCL device index " + std::to_string(af_id) + " is not an enumerated GPU device (" +
                  std::to_string(probe_.gpu_devices.size()) + " available)";
            return -1;
        }
        return af_id;
    }

    // ArrayFire's active OpenCL device (af_id) among the provider's GPUs.
    // Its OpenCL library is loaded (it is the active backend), so its symbols
    // are looked up once for the process.
    opencl_match::Match IdentifyActiveDevice(int af_id) const {
        std::call_once(symbols_once_, [this] {
            get_device_ = reinterpret_cast<GetAfDevice>(detail::FindLoadedSymbol("afopencl", "afcl_get_device_id"));
            get_device_type_ =
                reinterpret_cast<GetAfDeviceType>(detail::FindLoadedSymbol("afopencl", "afcl_get_device_type"));
        });
        opencl_match::DeviceKind kind = opencl_match::DeviceKind::Unknown;
        int type = -1;  // afcl_device_type: CL_DEVICE_TYPE_* values, -1 unknown
        if (get_device_type_ && get_device_type_(&type) == AF_SUCCESS && type != -1)
            kind = type == static_cast<int>(CL_DEVICE_TYPE_GPU) ? opencl_match::DeviceKind::Gpu
                                                                : opencl_match::DeviceKind::NotGpu;
        opencl_match::DeviceDescriptor active;
        void* identity = nullptr;
        if (kind != opencl_match::DeviceKind::NotGpu && get_device_ && get_device_(&identity) == AF_SUCCESS && identity)
            active = Describe(static_cast<cl_device_id>(identity));
        return opencl_match::MatchArrayFireDevice(af_id, kind, active, gpu_descriptors_);
    }

    static std::vector<opencl_match::DeviceDescriptor> Descriptors(const OpenclRuntimeProbe& probe) {
        std::vector<opencl_match::DeviceDescriptor> out;
        for (const auto& d : probe.gpu_devices) out.push_back({d.device, d.name, d.vendor, d.pci, d.uuid});
        return out;
    }

    OpenclRuntimeProbe probe_;
    std::vector<opencl_match::DeviceDescriptor> gpu_descriptors_;
    std::vector<std::unique_ptr<OpenclExecutionState>> states_;
    // ArrayFire OpenCL device id -> index in probe_.gpu_devices (-1: none of
    // them, with why), for the process, an uncertain match by position included
    mutable opencl_match::IdentifiedDevices identified_;
    using GetAfDevice = af_err (*)(void**);
    using GetAfDeviceType = af_err (*)(int*);
    mutable std::once_flag symbols_once_;
    mutable GetAfDevice get_device_ = nullptr;
    mutable GetAfDeviceType get_device_type_ = nullptr;
    DeviceResidentProgram device_program_;
};

} // namespace

void RegisterOpenclCellNeuralProvider(NeuralProviderRegistry& registry) {
    const OpenclRuntimeProbe probe = ProbeOpenclRuntime();
    if (!probe.ok) {
        spdlog::info("OpenCL neural provider not registered (reason={}): {}",
                     BackendFallbackReasonName(
                         BackendFallbackReason::OpenclProviderUnavailable),
                     probe.failure);
        return;
    }
    auto provider = std::make_shared<OpenclCellProvider>(probe);
    spdlog::info("OpenCL neural provider registered: {}", provider->Version());
    registry.Register(std::move(provider));
}

} // namespace cyxwiz

// The module's entry points (cyxwiz-opencl-provider, TOFIX116 S3): the backend
// loads this library at run time and calls them; see
// neural_provider_modules.h and the module table in neural_provider_registry.cpp.
#if defined(_WIN32)
#define CYXWIZ_OPENCL_PROVIDER_EXPORT extern "C" __declspec(dllexport)
#else
#define CYXWIZ_OPENCL_PROVIDER_EXPORT extern "C" __attribute__((visibility("default")))
#endif

CYXWIZ_OPENCL_PROVIDER_EXPORT int cyxwiz_opencl_provider_abi() { return CYXWIZ_NEURAL_PROVIDER_MODULE_ABI; }

CYXWIZ_OPENCL_PROVIDER_EXPORT void cyxwiz_opencl_provider_register(cyxwiz::NeuralProviderRegistry* registry) {
    if (registry) cyxwiz::RegisterOpenclCellNeuralProvider(*registry);
}

// For NeuralProviderRuntimeDevice (neural_provider_dispatch.cpp): the index,
// in the provider's own list of GPUs, of ArrayFire's OpenCL device
// `target->device_id`; false, with why, when `provider` is not this module's
// provider or it has no GPU for it.
CYXWIZ_OPENCL_PROVIDER_EXPORT bool cyxwiz_opencl_provider_gpu_index(const cyxwiz::INeuralNetworkProvider* provider,
                                                                   const cyxwiz::NeuralDeviceTarget* target,
                                                                   int* index, char* why, size_t why_size) {
    if (why && why_size > 0) why[0] = '\0';
    const auto* opencl = dynamic_cast<const cyxwiz::OpenclCellProvider*>(provider);
    if (!opencl || !target || !index) return false;
    std::string reason;
    *index = opencl->GpuIndexFor(*target, reason);
    if (why && why_size > 0 && !reason.empty()) {
        const size_t n = std::min(reason.size(), why_size - 1);
        std::memcpy(why, reason.data(), n);
        why[n] = '\0';
    }
    return *index >= 0;
}

CYXWIZ_OPENCL_PROVIDER_EXPORT size_t cyxwiz_opencl_provider_retention_floor() {
    return cyxwiz::g_retention_floor_hidden.load();
}

CYXWIZ_OPENCL_PROVIDER_EXPORT void cyxwiz_opencl_provider_set_retention_floor(size_t hidden_floor) {
    cyxwiz::g_retention_floor_hidden.store(hidden_floor);
}

CYXWIZ_OPENCL_PROVIDER_EXPORT size_t cyxwiz_opencl_provider_mlp_ceiling() {
    return cyxwiz::g_mlp_ceiling_work.load();
}

CYXWIZ_OPENCL_PROVIDER_EXPORT void cyxwiz_opencl_provider_set_mlp_ceiling(size_t ceiling_work) {
    cyxwiz::g_mlp_ceiling_work.store(ceiling_work);
}

#endif // CYXWIZ_HAS_OPENCL_DNN_PROVIDER
