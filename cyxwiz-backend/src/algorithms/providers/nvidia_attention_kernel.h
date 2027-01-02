#pragma once

// One source and one set of launch constants for both the optional build-time
// compiler and the provider's runtime path. This file needs NVRTC, not a GPU.
#include <nvrtc.h>

#include <string>

namespace cyxwiz::cuda_attention {

inline constexpr unsigned kAttentionBlockThreads = 128;

inline constexpr char kAttentionKernelSource[] = R"(
#ifndef ATTN_BR
#define ATTN_BR 64
#endif
#define CYX_INF __int_as_float(0x7f800000)
// Attention dropout without a stored mask: a counter-based hash
// (SplitMix64 finalizer) of (seed, score index) decides keep/drop, so the
// backward kernels regenerate exactly the forward's mask. Returns the kept
// scale 1/(1-p) or 0.
__device__ __forceinline__ float cyx_keep(unsigned long long seed, unsigned long long index, float p) {
    if (p <= 0.0f) return 1.0f;
    unsigned long long z = seed + index * 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    const float u = (float)(z >> 40) * (1.0f / 16777216.0f);
    return u >= p ? 1.0f / (1.0f - p) : 0.0f;
}
#define ATTN_BC 32
extern "C" __global__ void cyxwiz_attention_forward(
    const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
    const float* __restrict__ slopes, const float* __restrict__ key_lengths,
    float* __restrict__ O, float* __restrict__ LSE,
    int B, int H, int KVH, int Sq, int Sk, int q_offset,
    int causal, int window, float softcap, float scale, float dropout, unsigned long long seed)
{
    __shared__ float Ks[ATTN_BC][HEAD_DIM];
    __shared__ float Vs[ATTN_BC][HEAD_DIM];
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    const int kvh = h / (H / KVH);
    const int row = blockIdx.x * ATTN_BR + threadIdx.x;
    const bool active = row < Sq;
    const int qpos = row + q_offset;
    const size_t q_base = (((size_t)h * B + b) * Sq + row) * HEAD_DIM;
    const size_t kv_base = ((size_t)kvh * B + b) * Sk * HEAD_DIM;
    float q[HEAD_DIM];
    float acc[HEAD_DIM];
    for (int d = 0; d < HEAD_DIM; ++d) {
        q[d] = active ? Q[q_base + d] : 0.0f;
        acc[d] = 0.0f;
    }
    const float slope = slopes ? slopes[h] : 0.0f;
    const int k_limit = key_lengths ? min(Sk, (int)key_lengths[b]) : Sk;
    float m = -CYX_INF;
    float l = 0.0f;

    // Keys this block can see: causal stops after the block's last query;
    // a sliding window starts at the block's first query - window + 1; none
    // at or past the row's length.
    const int first_q = blockIdx.x * ATTN_BR + q_offset;
    const int last_q = min(Sq, (int)(blockIdx.x + 1) * ATTN_BR) - 1 + q_offset;
    const int k_end = causal ? min(k_limit, last_q + 1) : k_limit;
    int k_begin = window > 0 ? max(0, first_q - window + 1) : 0;
    k_begin = (k_begin / ATTN_BC) * ATTN_BC;

    for (int k0 = k_begin; k0 < k_end; k0 += ATTN_BC) {
        for (int idx = threadIdx.x; idx < ATTN_BC * HEAD_DIM; idx += ATTN_BR) {
            const int j = idx / HEAD_DIM;
            const int d = idx - j * HEAD_DIM;
            const int key = k0 + j;
            const bool in = key < Sk;
            Ks[j][d] = in ? K[kv_base + (size_t)key * HEAD_DIM + d] : 0.0f;
            Vs[j][d] = in ? V[kv_base + (size_t)key * HEAD_DIM + d] : 0.0f;
        }
        __syncthreads();
        if (active) {
            float s[ATTN_BC];
            float tile_max = -CYX_INF;
            for (int j = 0; j < ATTN_BC; ++j) {
                const int key = k0 + j;
                const bool valid = key < k_limit && (!causal || key <= qpos) &&
                                   (window <= 0 || qpos - key < window);
                if (!valid) { s[j] = -CYX_INF; continue; }
                float dot = 0.0f;
                for (int d = 0; d < HEAD_DIM; ++d) dot += q[d] * Ks[j][d];
                float x = dot * scale;
                if (softcap > 0.0f) x = softcap * tanhf(x / softcap);
                if (slopes) x += slope * (float)(key - qpos);
                s[j] = x;
                tile_max = fmaxf(tile_max, x);
            }
            if (tile_max > -CYX_INF) {
                const float m_new = fmaxf(m, tile_max);
                const float correction = (m == -CYX_INF) ? 0.0f : __expf(m - m_new);
                l *= correction;
                for (int d = 0; d < HEAD_DIM; ++d) acc[d] *= correction;
                const unsigned long long drop_row = (((unsigned long long)b * H + h) * Sq + row) * Sk;
                for (int j = 0; j < ATTN_BC; ++j) {
                    if (s[j] == -CYX_INF) continue;
                    const float p = __expf(s[j] - m_new);
                    l += p;  // softmax statistics are taken before dropout
                    const float pk = p * cyx_keep(seed, drop_row + (unsigned long long)(k0 + j), dropout);
                    for (int d = 0; d < HEAD_DIM; ++d) acc[d] += pk * Vs[j][d];
                }
                m = m_new;
            }
        }
        __syncthreads();
    }
    if (active) {
        const float inv = l > 0.0f ? 1.0f / l : 0.0f;
        for (int d = 0; d < HEAD_DIM; ++d) O[q_base + d] = acc[d] * inv;
        LSE[((size_t)h * B + b) * Sq + row] = l > 0.0f ? m + logf(l) : -CYX_INF;
    }
}

// ---- backward (recompute probabilities from Q, K and the saved LSE) ------
__device__ __forceinline__ float cyx_score(float dot, float scale, float softcap, float slope_term,
                                           float* tanh_out) {
    float x = dot * scale;
    float t = 0.0f;
    if (softcap > 0.0f) { t = tanhf(x / softcap); x = softcap * t; }
    *tanh_out = t;
    return x + slope_term;
}

extern "C" __global__ void cyxwiz_attention_backward_delta(
    const float* __restrict__ O, const float* __restrict__ dO, float* __restrict__ delta, int rows)
{
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    float sum = 0.0f;
    for (int d = 0; d < HEAD_DIM; ++d) sum += O[(size_t)r * HEAD_DIM + d] * dO[(size_t)r * HEAD_DIM + d];
    delta[r] = sum;
}

// Wide heads split each row over ATTN_SPLIT adjacent threads (partial dot
// products combined with a warp shuffle) so per-thread arrays stay in
// registers; ATTN_ROWS rows per 64-thread block.
#if HEAD_DIM >= 64 && (HEAD_DIM % 2) == 0
#define ATTN_SPLIT 2
#else
#define ATTN_SPLIT 1
#endif
#define ATTN_PART (HEAD_DIM / ATTN_SPLIT)
#define ATTN_ROWS (ATTN_BR / ATTN_SPLIT)

__device__ __forceinline__ float cyx_pair_sum(float x) {
#if ATTN_SPLIT == 2
    x += __shfl_xor_sync(0xffffffffu, x, 1);
#endif
    return x;
}

extern "C" __global__ void cyxwiz_attention_backward_dq(
    const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
    const float* __restrict__ dO, const float* __restrict__ LSE, const float* __restrict__ delta,
    const float* __restrict__ slopes, const float* __restrict__ key_lengths, float* __restrict__ dQ,
    float* __restrict__ inv_mass,
    int B, int H, int KVH, int Sq, int Sk, int q_offset,
    int causal, int window, float softcap, float scale, float dropout, unsigned long long seed)
{
    __shared__ float Ks[ATTN_BC][HEAD_DIM];
    __shared__ float Vs[ATTN_BC][HEAD_DIM];
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    const int kvh = h / (H / KVH);
    const int part = threadIdx.x % ATTN_SPLIT;
    const int d0 = part * ATTN_PART;
    const int row = blockIdx.x * ATTN_ROWS + threadIdx.x / ATTN_SPLIT;
    const bool active = row < Sq;
    const int qpos = row + q_offset;
    const size_t row_index = ((size_t)h * B + b) * Sq + row;
    const size_t q_base = row_index * HEAD_DIM + d0;
    const size_t kv_base = ((size_t)kvh * B + b) * Sk * HEAD_DIM;
    float q[ATTN_PART], go[ATTN_PART], dq[ATTN_PART];
    #pragma unroll
    for (int d = 0; d < ATTN_PART; ++d) {
        q[d] = active ? Q[q_base + d] : 0.0f;
        go[d] = active ? dO[q_base + d] : 0.0f;
        dq[d] = 0.0f;
    }
    const float lse = active ? LSE[row_index] : 0.0f;
    const float dl = active ? delta[row_index] : 0.0f;
    // A large score offset can round away log(sum) in the Float32 LSE.
    // Recover the common row factor while recomputing the probabilities.
    float mass = 0.0f;
    const float slope = slopes ? slopes[h] : 0.0f;
    const int k_limit = key_lengths ? min(Sk, (int)key_lengths[b]) : Sk;
    const bool row_ok = active && lse > -CYX_INF;
    const int first_q = blockIdx.x * ATTN_ROWS + q_offset;
    const int last_q = min(Sq, (int)(blockIdx.x + 1) * ATTN_ROWS) - 1 + q_offset;
    const int k_end = causal ? min(k_limit, last_q + 1) : k_limit;
    int k_begin = window > 0 ? max(0, first_q - window + 1) : 0;
    k_begin = (k_begin / ATTN_BC) * ATTN_BC;
    const unsigned long long drop_row = (((unsigned long long)b * H + h) * Sq + row) * Sk;
    for (int k0 = k_begin; k0 < k_end; k0 += ATTN_BC) {
        for (int idx = threadIdx.x; idx < ATTN_BC * HEAD_DIM; idx += ATTN_BR) {
            const int j = idx / HEAD_DIM;
            const int d = idx - j * HEAD_DIM;
            const int key = k0 + j;
            const bool in = key < Sk;
            Ks[j][d] = in ? K[kv_base + (size_t)key * HEAD_DIM + d] : 0.0f;
            Vs[j][d] = in ? V[kv_base + (size_t)key * HEAD_DIM + d] : 0.0f;
        }
        __syncthreads();
        for (int j = 0; j < ATTN_BC; ++j) {
            const int key = k0 + j;
            // Every lane runs the shuffles; validity only gates the update.
            float dot = 0.0f, dp = 0.0f;
            #pragma unroll
            for (int d = 0; d < ATTN_PART; ++d) {
                dot += q[d] * Ks[j][d0 + d];
                dp += go[d] * Vs[j][d0 + d];
            }
            dot = cyx_pair_sum(dot);
            dp = cyx_pair_sum(dp);
            const bool valid = row_ok && key < k_limit && (!causal || key <= qpos) && (window <= 0 || qpos - key < window);
            if (!valid) continue;
            float t;
            const float x = cyx_score(dot, scale, softcap, slopes ? slope * (float)(key - qpos) : 0.0f, &t);
            const float p = __expf(x - lse);
            mass += p;  // pre-dropout, including keys dropped in the forward
            const float keep = cyx_keep(seed, drop_row + key, dropout);
            float ds = p * (dp * keep - dl);
            if (softcap > 0.0f) ds *= (1.0f - t * t);
            ds *= scale;
            #pragma unroll
            for (int d = 0; d < ATTN_PART; ++d) dq[d] += ds * Ks[j][d0 + d];
        }
        __syncthreads();
    }
    if (active) {
        // Both parts see the same reduced dot products. Only one writes
        // the row scalar. A fully masked row keeps zero mass and zero dQ.
        const float inv = mass > 0.0f ? 1.0f / mass : mass;
        if (part == 0) inv_mass[row_index] = inv;
        #pragma unroll
        for (int d = 0; d < ATTN_PART; ++d) dQ[q_base + d] = dq[d] * inv;
    }
}

// One key row (split over ATTN_SPLIT threads) of one kv head; walks every
// query head of its group.
extern "C" __global__ void cyxwiz_attention_backward_dkdv(
    const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
    const float* __restrict__ dO, const float* __restrict__ LSE, const float* __restrict__ delta,
    const float* __restrict__ slopes, const float* __restrict__ key_lengths,
    float* __restrict__ dK, float* __restrict__ dV, const float* __restrict__ inv_mass,
    int B, int H, int KVH, int Sq, int Sk, int q_offset,
    int causal, int window, float softcap, float scale, float dropout, unsigned long long seed)
{
    __shared__ float Qs[ATTN_BC][HEAD_DIM];
    __shared__ float Gs[ATTN_BC][HEAD_DIM];
    __shared__ float Ls[ATTN_BC];
    __shared__ float Ds[ATTN_BC];
    __shared__ float inv_masses[ATTN_BC];
    const int kvh = blockIdx.y;
    const int b = blockIdx.z;
    const int part = threadIdx.x % ATTN_SPLIT;
    const int d0 = part * ATTN_PART;
    const int key = blockIdx.x * ATTN_ROWS + threadIdx.x / ATTN_SPLIT;
    const int k_limit = key_lengths ? min(Sk, (int)key_lengths[b]) : Sk;
    const bool active = key < Sk;
    const bool real_key = key < k_limit;  // a padded key keeps dK = dV = 0
    const size_t k_base = (((size_t)kvh * B + b) * Sk + key) * HEAD_DIM + d0;
    float k[ATTN_PART], v[ATTN_PART], dk[ATTN_PART], dv[ATTN_PART];
    #pragma unroll
    for (int d = 0; d < ATTN_PART; ++d) {
        k[d] = active ? K[k_base + d] : 0.0f;
        v[d] = active ? V[k_base + d] : 0.0f;
        dk[d] = 0.0f;
        dv[d] = 0.0f;
    }
    const int groups = H / KVH;
    const int first_key = blockIdx.x * ATTN_ROWS;
    const int last_key = min(Sk, (int)(blockIdx.x + 1) * ATTN_ROWS) - 1;
    int q_begin = causal ? max(0, first_key - q_offset) : 0;
    q_begin = (q_begin / ATTN_BC) * ATTN_BC;
    // A block of padded keys only has nothing to add (the same for the
    // whole block: one batch row).
    const int q_end = first_key >= k_limit ? 0 : window > 0 ? min(Sq, last_key + window - q_offset) : Sq;
    for (int g = 0; g < groups; ++g) {
        const int h = kvh * groups + g;
        const float slope = slopes ? slopes[h] : 0.0f;
        const size_t head_rows = ((size_t)h * B + b) * Sq;
        for (int i0 = q_begin; i0 < q_end; i0 += ATTN_BC) {
            for (int idx = threadIdx.x; idx < ATTN_BC * HEAD_DIM; idx += ATTN_BR) {
                const int i = idx / HEAD_DIM;
                const int d = idx - i * HEAD_DIM;
                const int row = i0 + i;
                const bool in = row < Sq;
                Qs[i][d] = in ? Q[(head_rows + row) * HEAD_DIM + d] : 0.0f;
                Gs[i][d] = in ? dO[(head_rows + row) * HEAD_DIM + d] : 0.0f;
            }
            for (int i = threadIdx.x; i < ATTN_BC; i += ATTN_BR) {
                const int row = i0 + i;
                Ls[i] = row < Sq ? LSE[head_rows + row] : -CYX_INF;
                Ds[i] = row < Sq ? delta[head_rows + row] : 0.0f;
                inv_masses[i] = row < Sq ? inv_mass[head_rows + row] : 0.0f;
            }
            __syncthreads();
            for (int i = 0; i < ATTN_BC; ++i) {
                const int row = i0 + i;
                const int qpos = row + q_offset;
                float dot = 0.0f, dp = 0.0f;
                #pragma unroll
                for (int d = 0; d < ATTN_PART; ++d) {
                    dot += Qs[i][d0 + d] * k[d];
                    dp += Gs[i][d0 + d] * v[d];
                }
                dot = cyx_pair_sum(dot);
                dp = cyx_pair_sum(dp);
                const bool valid = real_key && row < Sq && Ls[i] > -CYX_INF && (!causal || key <= qpos) &&
                                   (window <= 0 || qpos - key < window);
                if (!valid) continue;
                float t;
                const float x = cyx_score(dot, scale, softcap, slopes ? slope * (float)(key - qpos) : 0.0f, &t);
                const float p = __expf(x - Ls[i]) * inv_masses[i];
                const float keep = cyx_keep(seed, (((unsigned long long)b * H + h) * Sq + row) * Sk + key, dropout);
                float ds = p * (dp * keep - Ds[i]);
                if (softcap > 0.0f) ds *= (1.0f - t * t);
                ds *= scale;
                const float pk = p * keep;
                #pragma unroll
                for (int d = 0; d < ATTN_PART; ++d) {
                    dv[d] += pk * Gs[i][d0 + d];
                    dk[d] += ds * Qs[i][d0 + d];
                }
            }
            __syncthreads();
        }
    }
    if (active) {
        #pragma unroll
        for (int d = 0; d < ATTN_PART; ++d) {
            dK[k_base + d] = dk[d];
            dV[k_base + d] = dv[d];
        }
    }
}
)";

inline bool Compile(int compute, int head_dim, std::string& ptx, std::string& failure) {
    struct Program {
        nvrtcProgram handle = nullptr;
        ~Program() {
            if (handle) nvrtcDestroyProgram(&handle);
        }
    } program;
    auto fail = [&](const char* stage, nvrtcResult status) {
        failure = std::string("NVRTC attention ") + stage + ": " + nvrtcGetErrorString(status);
        return false;
    };
    auto status = nvrtcCreateProgram(&program.handle, kAttentionKernelSource, "cyxwiz_attention.cu",
                                     0, nullptr, nullptr);
    if (status != NVRTC_SUCCESS) return fail("program creation", status);
    const std::string arch = "--gpu-architecture=compute_" + std::to_string(compute);
    const std::string dim = "-DHEAD_DIM=" + std::to_string(head_dim);
    const std::string rows = "-DATTN_BR=" + std::to_string(kAttentionBlockThreads);
    const char* options[] = {arch.c_str(), dim.c_str(), rows.c_str(), "--use_fast_math"};
    status = nvrtcCompileProgram(program.handle, 4, options);
    if (status != NVRTC_SUCCESS) {
        fail("compilation", status);
        size_t size = 0;
        if (nvrtcGetProgramLogSize(program.handle, &size) == NVRTC_SUCCESS && size > 1) {
            std::string log(size, '\0');
            if (nvrtcGetProgramLog(program.handle, log.data()) == NVRTC_SUCCESS) {
                failure += ": ";
                failure += log.c_str();
            }
        }
        return false;
    }
    size_t size = 0;
    status = nvrtcGetPTXSize(program.handle, &size);
    if (status != NVRTC_SUCCESS) return fail("PTX size", status);
    if (size <= 1) {
        failure = "NVRTC attention returned empty PTX";
        return false;
    }
    ptx.resize(size);
    status = nvrtcGetPTX(program.handle, ptx.data());
    if (status != NVRTC_SUCCESS) return fail("PTX retrieval", status);
    return true;
}

}  // namespace cyxwiz::cuda_attention
