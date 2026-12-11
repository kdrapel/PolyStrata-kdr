// src/poly/qwen4_gdn_prompt_hip.cu - RDNA4 (gfx12) WMMA fused chunk-16 GDN prompt recurrence for Qwen4 / Qwen3.5.
//
// Drop-in HIP implementation of q4_gdn_prompt_fused() for s_dim=128, k_heads=16, v_heads=32 or 48, conv_k=4.
// Uses native wave32 v_wmma_f32_16x16x16_f16_w32_gfx12 (FP16 11-bit mantissa, FP32 accumulation) with zero
// register transposes and zero intermediate LDS round-trips for state S, r, d, and output.
// Gated by STRATA_POLY_GDN_PROMPT (default ON on gfx12; STRATA_POLY_GDN_PROMPT=0 falls back to gdn_step_sigmoid).
#include "qwen4_kernels.hpp"
#include "strata/kernels/gfx_arch.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

inline cudaStream_t cs(void* s) { return static_cast<cudaStream_t>(s); }

void checked_launch(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

std::atomic<int> g_gdn_prompt_override{-1};

bool gdn_prompt_is_on() {
    const int ov = g_gdn_prompt_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = []() {
        const char* s = std::getenv("STRATA_POLY_GDN_PROMPT");
        return !(s && s[0] == '0');
    }();
    return env_on;
}

bool device_is_gfx12_wmma(int& dev_out) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    dev_out = dev;
    static std::atomic<int> cache[64];
    int v = cache[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        cudaDeviceProp p{};
        bool ok = false;
        if (cudaGetDeviceProperties(&p, dev) == cudaSuccess)
            ok = strata::kernels::gfx_arch_is_gfx12_wmma(p.gcnArchName);
        v = ok ? 1 : -1;
        cache[dev].store(v, std::memory_order_relaxed);
    }
    return v > 0;
}

constexpr int S = 128;
constexpr int HK = 16;
constexpr int CK = 16;
constexpr int NTH = 256;
constexpr float kLog2E = 1.4426950408889634f;

template <int HV>
__host__ __device__ constexpr int conv_channels() {
    return 2 * HK * S + HV * S;
}

// Per-(qh, chunk) normalized Q, K, and pre-transposed K^T in FP16.
struct alignas(256) QkChunkHip {
    _Float16 q[CK * S];    // [16, 128]
    _Float16 k[CK * S];    // [16, 128]
    _Float16 kt[S * CK];   // [128, 16]
};

// Per-(v_head, chunk) control matrices & decay vectors.
struct alignas(256) ControlHip {
    _Float16 solve[CK * CK];  // [16, 16]
    _Float16 mqk[CK * CK];    // [16, 16]
    float prefix[CK];
    float suffix[CK];
    uint32_t pad[32];
};
static_assert(sizeof(QkChunkHip) == 12288, "QkChunkHip size");
static_assert(sizeof(ControlHip) == 1280, "ControlHip size");

__device__ __forceinline__ float sigm_fast(float x) { return 1.0f / (1.0f + __expf(-x)); }

__device__ __forceinline__ float conv_silu_f32(float v0, float v1, float v2, float x, const float (&w)[4]) {
    const float s = fmaf(x, w[3], fmaf(v2, w[2], fmaf(v1, w[1], v0 * w[0])));
    return s / (1.0f + __expf(-s));
}

#if defined(__gfx1200__) || defined(__gfx1201__)
#define GDN_HIP_WMMA 1
typedef _Float16 gdn_wh8 __attribute__((ext_vector_type(8)));
typedef float gdn_wf8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ gdn_wf8 wmma16(gdn_wh8 a, gdn_wh8 b, gdn_wf8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}

__device__ __forceinline__ gdn_wf8 wf8_zero() {
    return gdn_wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
}

__device__ __forceinline__ gdn_wh8 wf8_to_wh8(gdn_wf8 v) {
    gdn_wh8 r;
#pragma unroll
    for (int i = 0; i < 8; ++i) r[i] = (_Float16) v[i];
    return r;
}
#else
#define GDN_HIP_WMMA 0
#endif

// ---- 1. Gates kernel ----

template <int HV>
__global__ void gdn_gates_hip_kernel(const float* alpha_in, const float* beta_in, int ab_stride,
                                     const float* __restrict__ dt, const float* __restrict__ ssm_a,
                                     float* gate_out, float* beta_out, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * HV) return;
    const int64_t t = i / HV;
    const int h = (int) (i - t * HV);
    const float a_val = alpha_in[t * ab_stride + h];
    const float b_val = beta_in[t * ab_stride + h];
    const float v = a_val + dt[h];
    gate_out[i] = (v > 20.0f ? v : log1pf(__expf(v))) * ssm_a[h];
    beta_out[i] = 1.0f / (1.0f + __expf(-b_val));
}

// ---- 2. Prepare kernel: conv1d+SiLU on q/k, L2 norm, WMMA KK & QK Gram, forward-sub ----

template <int G>
struct PrepareSharedHip {
    _Float16 q[CK * S];
    _Float16 k[CK * S];
    float gram[2][CK * CK];
    float prefix[G][CK];
    float beta[G][CK];
    float lower[G][CK * CK];
    float inv[G][CK * CK];
    float sumsq[NTH / 32][CK];
};

template <int HV>
__global__ void __launch_bounds__(NTH, 2)
gdn_prepare_hip_kernel(const float* __restrict__ hist, const float* __restrict__ qkv, int qkv_stride,
                       const float* __restrict__ conv_w, const float* __restrict__ gate,
                       const float* __restrict__ beta, float eps, int T,
                       QkChunkHip* __restrict__ qk_out, ControlHip* __restrict__ ctl_out) {
#if GDN_HIP_WMMA
    constexpr int G = HV / HK;
    __shared__ PrepareSharedHip<G> sm;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int qh = blockIdx.x % HK, chunk = blockIdx.x / HK;
    const int start = chunk * CK, length = min(CK, T - start);

    const int col = tid & (S - 1), ch = (tid < S ? 0 : HK * S) + qh * S + col;
    const float4 wv = *reinterpret_cast<const float4*>(conv_w + ch * 4);
    const float w[4] = {wv.x, wv.y, wv.z, wv.w};
    auto input = [&](int t) { return t >= 0 ? qkv[(int64_t) t * qkv_stride + ch] : hist[ch * 3 + t + 3]; };
    float x0 = input(start - 3), x1 = input(start - 2), x2 = input(start - 1), v[CK];
#pragma unroll
    for (int r = 0; r < CK; ++r) {
        const float x = r < length ? qkv[(int64_t) (start + r) * qkv_stride + ch] : 0.0f;
        v[r] = r < length ? conv_silu_f32(x0, x1, x2, x, w) : 0.0f;
        x0 = x1;
        x1 = x2;
        x2 = x;
    }

#pragma unroll
    for (int r = 0; r < CK; ++r) {
        float sq = v[r] * v[r];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if (lane == 0) sm.sumsq[warp][r] = sq;
    }
    __syncthreads();

    const int chunks = (T + CK - 1) / CK;
    QkChunkHip* qk_dst = qk_out + (int64_t) qh * chunks + chunk;
    {
        const int w0 = tid < S ? 0 : 4;
        _Float16* sm_dst = tid < S ? sm.q : sm.k;
        _Float16* gl_dst = tid < S ? qk_dst->q : qk_dst->k;
#pragma unroll
        for (int r = 0; r < CK; ++r) {
            const float inv =
                rsqrtf(sm.sumsq[w0][r] + sm.sumsq[w0 + 1][r] + sm.sumsq[w0 + 2][r] + sm.sumsq[w0 + 3][r] + eps);
            const _Float16 val = (_Float16) (v[r] * inv);
            sm_dst[r * S + col] = val;
            gl_dst[r * S + col] = val;
            if (tid >= S) qk_dst->kt[col * CK + r] = val;
        }
    }

    if (tid < CK * G) {
        const int j = tid / CK, i = tid % CK, head = qh + j * HK;
        const int64_t off = (int64_t) (start + i) * HV + head;
        float g = i < length ? gate[off] : 0.0f;
        sm.beta[j][i] = i < length ? beta[off] : 0.0f;
#pragma unroll
        for (int o = 1; o < CK; o <<= 1) {
            const float prev = __shfl_up_sync(0xffffffffu, g, o, CK);
            if (i >= o) g += prev;
        }
        sm.prefix[j][i] = g;
        ControlHip* c_dst = ctl_out + (int64_t) head * chunks + chunk;
        c_dst->prefix[i] = exp2f(g * kLog2E);
        const float last = __shfl_sync(0xffffffffu, g, CK - 1, CK);
        c_dst->suffix[i] = exp2f((last - g) * kLog2E);
    }
    __syncthreads();

    // Warp 0 computes KK = K * K^T; Warp 1 computes QK = Q * K^T (both 16x16 via 8 WMMAs).
    if (warp < 2) {
        const int c16 = lane & 15;
        const int kh = lane >> 4;
        const _Float16* a_mat = (warp == 0) ? sm.k : sm.q;
        gdn_wf8 acc = wf8_zero();
#pragma unroll
        for (int m = 0; m < S / 16; ++m) {
            const gdn_wh8 af = *reinterpret_cast<const gdn_wh8*>(a_mat + c16 * S + m * 16 + kh * 8);
            const gdn_wh8 bf = *reinterpret_cast<const gdn_wh8*>(sm.k + c16 * S + m * 16 + kh * 8);
            acc = wmma16(af, bf, acc);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            sm.gram[warp][(kh * 8 + i) * CK + c16] = acc[i];
        }
    }
    __syncthreads();

    for (int e = tid; e < G * CK * CK; e += NTH) {
        const int j = e / (CK * CK), r = (e / CK) % CK, c = e % CK;
        const int head = qh + j * HK;
        const float decay = r >= c ? exp2f((sm.prefix[j][r] - sm.prefix[j][c]) * kLog2E) : 0.0f;
        const float kk = r >= c ? sm.gram[0][r * CK + c] * decay : 0.0f;
        sm.lower[j][r * CK + c] = r > c ? sm.beta[j][r] * kk : 0.0f;
        ControlHip* c_dst = ctl_out + (int64_t) head * chunks + chunk;
        c_dst->mqk[r * CK + c] = (_Float16) (r >= c ? sm.gram[1][r * CK + c] * decay : 0.0f);
    }
    __syncthreads();

    // Forward substitution: inv = (I + lower)^{-1}, one warp per value head j < G.
    for (int r = 0; r < CK; ++r) {
        if (warp < G && lane < 16) {
            const int c = lane;
            const float* lower = sm.lower[warp];
            float* inv = sm.inv[warp];
            float v_val = (r == c) ? 1.0f : 0.0f;
#pragma unroll
            for (int j = 0; j < r; ++j) v_val = fmaf(-lower[r * CK + j], inv[j * CK + c], v_val);
            inv[r * CK + c] = v_val;
        }
        __syncthreads();
    }

    for (int e = tid; e < G * CK * CK; e += NTH) {
        const int j = e / (CK * CK), r = (e / CK) % CK, c = e % CK;
        const int head = qh + j * HK;
        ControlHip* c_dst = ctl_out + (int64_t) head * chunks + chunk;
        c_dst->solve[r * CK + c] = (_Float16) (sm.inv[j][r * CK + c] * sm.beta[j][c]);
    }
#else
    (void) hist; (void) qkv; (void) qkv_stride; (void) conv_w; (void) gate;
    (void) beta; (void) eps; (void) T; (void) qk_out; (void) ctl_out;
#endif
}

// ---- 3. Recurrence kernel: 4 warps/block (DV=64 value cols), zero-transpose gfx12 WMMA ----

constexpr int kChunkWarps = 4;
constexpr int kChunkDV = kChunkWarps * 16;  // 64 value columns per block -> 2 blocks/head

struct ChunkSharedHip {
    _Float16 q[CK * S];         // 4096 B
    _Float16 k[CK * S];         // 4096 B
    _Float16 kt[S * CK];        // 4096 B
    _Float16 solve[CK * CK];    // 512 B
    _Float16 mqk[CK * CK];      // 512 B
    float prefix[CK];           // 64 B
    float suffix[CK];           // 64 B
    float v_raw[CK * kChunkDV]; // 4096 B  (total ~17.5 KB -> 3+ blocks/CU easily)
};

template <int HV>
__global__ void __launch_bounds__(kChunkWarps * 32, 2)
gdn_chunk_hip_kernel(float* __restrict__ state, const float* __restrict__ hist,
                     const float* __restrict__ qkv, int qkv_stride,
                     const float* __restrict__ conv_w, const QkChunkHip* __restrict__ qk_all,
                     const ControlHip* __restrict__ ctl_all, _Float16* __restrict__ y_out, int T) {
#if GDN_HIP_WMMA
    __shared__ ChunkSharedHip sm;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col = lane & 15;
    const int kh = lane >> 4;
    const int head = blockIdx.x / (S / kChunkDV);
    const int vstart = (blockIdx.x % (S / kChunkDV)) * kChunkDV;
    const int wcol = warp * 16 + col;
    const int vcol = vstart + wcol;
    const int chunks = (T + CK - 1) / CK;
    const float scale = rsqrtf((float) S);

    // Load PolyStrata state[head][vcol][key] directly into WMMA fragment layout:
    // st[m][i] = S[v = vcol, key = m * 16 + kh * 8 + i] (2 x float4 coalesced loads per m).
    float* st_ptr = state + ((size_t) head * S + (size_t) vcol) * S;
    gdn_wf8 st[S / 16];
#pragma unroll
    for (int m = 0; m < S / 16; ++m) {
        const float4 a = *reinterpret_cast<const float4*>(st_ptr + m * 16 + kh * 8);
        const float4 b = *reinterpret_cast<const float4*>(st_ptr + m * 16 + kh * 8 + 4);
        st[m] = gdn_wf8{a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    }

    // Load 4-tap conv1d weights and initial 3-token history for this value column.
    const int ch = 2 * HK * S + head * S + vcol;
    const float4 wv = *reinterpret_cast<const float4*>(conv_w + ch * 4);
    const float w[4] = {wv.x, wv.y, wv.z, wv.w};
    float prev0 = hist[ch * 3 + 0];
    float prev1 = hist[ch * 3 + 1];
    float prev2 = hist[ch * 3 + 2];

    const QkChunkHip* qk_base = qk_all + (int64_t) (head % HK) * chunks;
    const ControlHip* ctl_base = ctl_all + (int64_t) head * chunks;
    const float* v_src = qkv + 2 * HK * S + head * S + vstart;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        // Cooperatively load q, k, kt (12 KB = 768 uint4s -> 6 uint4s/thread) + control + v_raw (4 KB = 256 float4s).
        const uint4* qk_u4 = reinterpret_cast<const uint4*>(qk_base + chunk);
        uint4* sm_qk_u4 = reinterpret_cast<uint4*>(sm.q);
#pragma unroll
        for (int i = tid; i < (int) (sizeof(QkChunkHip) / 16); i += kChunkWarps * 32) {
            sm_qk_u4[i] = qk_u4[i];
        }
        const uint4* ctl_u4 = reinterpret_cast<const uint4*>(ctl_base + chunk);
        uint4* sm_ctl_u4 = reinterpret_cast<uint4*>(sm.solve);
        if (tid < (int) ((2 * CK * CK * sizeof(_Float16) + 2 * CK * sizeof(float)) / 16)) {
            sm_ctl_u4[tid] = ctl_u4[tid];
        }
#pragma unroll
        for (int i = tid; i < CK * (kChunkDV / 4); i += kChunkWarps * 32) {
            const int r = i / (kChunkDV / 4);
            const int c4 = (i % (kChunkDV / 4)) * 4;
            const int t = chunk * CK + r;
            *reinterpret_cast<float4*>(sm.v_raw + r * kChunkDV + c4) =
                (t < T) ? *reinterpret_cast<const float4*>(v_src + (int64_t) t * qkv_stride + c4)
                        : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        __syncthreads();

        // 1. pred = K * S^T, hist_acc = Q * S^T (16 WMMAs, zero transpose).
        gdn_wf8 pred = wf8_zero();
        gdn_wf8 hist_acc = wf8_zero();
#pragma unroll
        for (int m = 0; m < S / 16; ++m) {
            const gdn_wh8 ka = *reinterpret_cast<const gdn_wh8*>(sm.k + col * S + m * 16 + kh * 8);
            const gdn_wh8 qa = *reinterpret_cast<const gdn_wh8*>(sm.q + col * S + m * 16 + kh * 8);
            const gdn_wh8 sb = wf8_to_wh8(st[m]);
            pred = wmma16(ka, sb, pred);
            hist_acc = wmma16(qa, sb, hist_acc);
        }

        // 2. Conv1d + SiLU on this lane's 8 rows (kh*8 + 0..7) of vcol, then r = v - prefix * pred.
        gdn_wf8 r_vec;
        const int r0 = kh * 8;
        float x0, x1, x2;
        if (kh == 0) {
            x0 = prev0; x1 = prev1; x2 = prev2;
        } else {
            x0 = sm.v_raw[5 * kChunkDV + wcol];
            x1 = sm.v_raw[6 * kChunkDV + wcol];
            x2 = sm.v_raw[7 * kChunkDV + wcol];
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = r0 + i;
            const float x = sm.v_raw[row * kChunkDV + wcol];
            const float vv = (chunk * CK + row < T) ? conv_silu_f32(x0, x1, x2, x, w) : 0.0f;
            x0 = x1; x1 = x2; x2 = x;
            r_vec[i] = vv - sm.prefix[row] * pred[i];
        }
        prev0 = sm.v_raw[13 * kChunkDV + wcol];
        prev1 = sm.v_raw[14 * kChunkDV + wcol];
        prev2 = sm.v_raw[15 * kChunkDV + wcol];

        // 3. Within-chunk solve: d = solve * r (1 WMMA, zero LDS round-trip).
        const gdn_wh8 sa = *reinterpret_cast<const gdn_wh8*>(sm.solve + col * CK + kh * 8);
        const gdn_wf8 d_vec = wmma16(sa, wf8_to_wh8(r_vec), wf8_zero());

        // 4. Output: hist_acc = prefix * hist_acc + mqk * d (1 WMMA, zero LDS round-trip).
#pragma unroll
        for (int i = 0; i < 8; ++i) hist_acc[i] *= sm.prefix[r0 + i];
        const gdn_wh8 ma = *reinterpret_cast<const gdn_wh8*>(sm.mqk + col * CK + kh * 8);
        hist_acc = wmma16(ma, wf8_to_wh8(d_vec), hist_acc);

        // Store y_out[t, head, vcol] in FP16.
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = chunk * CK + r0 + i;
            if (t < T) {
                y_out[((int64_t) t * HV + head) * S + vcol] = (_Float16) (hist_acc[i] * scale);
            }
        }

        // 5. State update: S = decay * S + K^T * (d * suffix) (8 WMMAs, zero transpose).
        gdn_wh8 ds_b;
#pragma unroll
        for (int i = 0; i < 8; ++i) ds_b[i] = (_Float16) (d_vec[i] * sm.suffix[r0 + i]);
        const float decay = sm.prefix[CK - 1];
#pragma unroll
        for (int m = 0; m < S / 16; ++m) {
#pragma unroll
            for (int i = 0; i < 8; ++i) st[m][i] *= decay;
            const gdn_wh8 kta = *reinterpret_cast<const gdn_wh8*>(sm.kt + (m * 16 + col) * CK + kh * 8);
            st[m] = wmma16(kta, ds_b, st[m]);
        }
        __syncthreads();
    }

    // Write final state back to PolyStrata state[head][vcol][key].
#pragma unroll
    for (int m = 0; m < S / 16; ++m) {
        *reinterpret_cast<float4*>(st_ptr + m * 16 + kh * 8) =
            make_float4(st[m][0], st[m][1], st[m][2], st[m][3]);
        *reinterpret_cast<float4*>(st_ptr + m * 16 + kh * 8 + 4) =
            make_float4(st[m][4], st[m][5], st[m][6], st[m][7]);
    }
#else
    (void) state; (void) hist; (void) qkv; (void) qkv_stride; (void) conv_w;
    (void) qk_all; (void) ctl_all; (void) y_out; (void) T;
#endif
}

// ---- 4. Conv history update + fused gated output RMSNorm ----

template <int HV>
__global__ void gdn_conv_hist_hip_kernel(float* __restrict__ hist, const float* __restrict__ qkv,
                                         int qkv_stride, int64_t T) {
    constexpr int C = conv_channels<HV>();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float v[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int64_t t = T - 3 + k;
        v[k] = t >= 0 ? qkv[t * qkv_stride + c] : hist[c * 3 + (int) (t + 3)];
    }
    hist[c * 3 + 0] = v[0];
    hist[c * 3 + 1] = v[1];
    hist[c * 3 + 2] = v[2];
}

constexpr int kNormWarps = 8;

template <int HV, bool SIGMOID_GATE>
__global__ void __launch_bounds__(kNormWarps * 32)
gdn_out_norm_hip_kernel(const float* __restrict__ z, int z_stride, const float* __restrict__ gamma, float eps,
                        const _Float16* __restrict__ y, float* __restrict__ out) {
    constexpr int kNormHeads = (HV + kNormWarps - 1) / kNormWarps;
    const int64_t t = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
    for (int i = 0; i < kNormHeads; ++i) {
        const int head = warp + i * kNormWarps;
        if (head >= HV) break;
        const size_t y_base = (size_t) t * HV * S + (size_t) head * S;
        const size_t z_base = (size_t) t * z_stride + (size_t) head * S;
        float oc[4];
        float sp = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            oc[k] = (float) y[y_base + lane + 32 * k];
            sp = fmaf(oc[k], oc[k], sp);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sp += __shfl_xor_sync(0xffffffffu, sp, o);
        const float inv = rsqrtf(sp / (float) S + eps);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int col = lane + 32 * k;
            const float zv = z[z_base + col];
            const float g = SIGMOID_GATE ? sigm_fast(zv) : (zv * sigm_fast(zv));
            out[y_base + col] = oc[k] * inv * gamma[col] * g;
        }
    }
}

size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

template <int HV>
bool run_gdn_prompt_hip(const float* qkv_in, int qkv_stride, const float* z_in, int z_stride,
                        const float* alpha_in, const float* beta_in, int ab_stride,
                        const float* conv_w, float* hist, const float* dt, const float* ssm_a,
                        float* state, const float* o_norm, float* out,
                        float* gate_tmp, float* beta_tmp, void* work, size_t work_bytes,
                        int rows, float eps, bool sigmoid_gate, cudaStream_t s) {
    const int chunks = (rows + CK - 1) / CK;
    const size_t qk_bytes = align256((size_t) HK * chunks * sizeof(QkChunkHip));
    const size_t ctl_bytes = align256((size_t) HV * chunks * sizeof(ControlHip));
    const size_t y_bytes = (size_t) rows * HV * S * sizeof(_Float16);

    uint8_t* wbase = static_cast<uint8_t*>(work);
    const size_t misalign = reinterpret_cast<uintptr_t>(wbase) & 255u;
    const size_t pad = misalign ? (256u - misalign) : 0u;
    if (pad + qk_bytes + ctl_bytes + y_bytes > work_bytes) return false;
    wbase += pad;

    QkChunkHip* qk = reinterpret_cast<QkChunkHip*>(wbase);
    ControlHip* ctl = reinterpret_cast<ControlHip*>(wbase + qk_bytes);
    _Float16* y = reinterpret_cast<_Float16*>(wbase + qk_bytes + ctl_bytes);

    const int64_t total_gates = (int64_t) rows * HV;
    gdn_gates_hip_kernel<HV><<<(unsigned) ((total_gates + 255) / 256), 256, 0, s>>>(
        alpha_in, beta_in, ab_stride, dt, ssm_a, gate_tmp, beta_tmp, rows);
    gdn_prepare_hip_kernel<HV><<<(unsigned) (HK * chunks), NTH, 0, s>>>(
        hist, qkv_in, qkv_stride, conv_w, gate_tmp, beta_tmp, eps, rows, qk, ctl);
    gdn_chunk_hip_kernel<HV><<<(unsigned) (HV * (S / kChunkDV)), kChunkWarps * 32, 0, s>>>(
        state, hist, qkv_in, qkv_stride, conv_w, qk, ctl, y, rows);

    constexpr int C = conv_channels<HV>();
    gdn_conv_hist_hip_kernel<HV><<<C / 128, 128, 0, s>>>(hist, qkv_in, qkv_stride, rows);

    if (sigmoid_gate) {
        gdn_out_norm_hip_kernel<HV, true><<<(unsigned) rows, kNormWarps * 32, 0, s>>>(
            z_in, z_stride, o_norm, eps, y, out);
    } else {
        gdn_out_norm_hip_kernel<HV, false><<<(unsigned) rows, kNormWarps * 32, 0, s>>>(
            z_in, z_stride, o_norm, eps, y, out);
    }
    checked_launch("q4_gdn_prompt_fused_hip");
    return true;
}

}  // namespace

bool q4_gdn_prompt_enabled() { return gdn_prompt_is_on(); }

void q4_gdn_prompt_override(int mode) { g_gdn_prompt_override.store(mode, std::memory_order_relaxed); }

size_t q4_gdn_prompt_work_bytes(int rows, int v_heads) {
    if (rows <= 0) return 0;
    const int chunks = (rows + CK - 1) / CK;
    return 256u + align256((size_t) HK * chunks * sizeof(QkChunkHip)) +
           align256((size_t) v_heads * chunks * sizeof(ControlHip)) +
           (size_t) rows * (size_t) v_heads * S * sizeof(_Float16);
}

bool q4_gdn_prompt_fused(const float* qkv_in, int qkv_stride, const float* z_in, int z_stride,
                         const float* alpha_in, const float* beta_in, int ab_stride,
                         const float* conv_w, float* hist, const float* dt, const float* ssm_a,
                         float* state, const float* o_norm, float* out,
                         float* gate_tmp, float* beta_tmp, void* work, size_t work_bytes,
                         int s_dim, int v_heads, int k_heads, int rows, float eps,
                         bool sigmoid_gate, void* stream) {
    if (!gdn_prompt_is_on() || rows <= 0) return false;
    int dev = 0;
    if (!device_is_gfx12_wmma(dev)) return false;
    if (s_dim != S || k_heads != HK || (v_heads != 32 && v_heads != 48)) return false;
    if (!qkv_in || !z_in || !alpha_in || !beta_in || !conv_w || !hist || !dt || !ssm_a || !state || !o_norm ||
        !out || !gate_tmp || !beta_tmp || !work)
        return false;
    if ((reinterpret_cast<uintptr_t>(qkv_in) & 15u) != 0 || (qkv_stride & 3) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(conv_w) & 15u) != 0) return false;
    if (work_bytes < q4_gdn_prompt_work_bytes(rows, v_heads)) return false;

    const cudaStream_t s = cs(stream);
    if (v_heads == 32) {
        return run_gdn_prompt_hip<32>(qkv_in, qkv_stride, z_in, z_stride, alpha_in, beta_in, ab_stride,
                                      conv_w, hist, dt, ssm_a, state, o_norm, out, gate_tmp, beta_tmp,
                                      work, work_bytes, rows, eps, sigmoid_gate, s);
    }
    return run_gdn_prompt_hip<48>(qkv_in, qkv_stride, z_in, z_stride, alpha_in, beta_in, ab_stride,
                                  conv_w, hist, dt, ssm_a, state, o_norm, out, gate_tmp, beta_tmp,
                                  work, work_bytes, rows, eps, sigmoid_gate, s);
}

}  // namespace strata::poly
