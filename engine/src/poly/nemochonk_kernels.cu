// src/poly/nemochonk_kernels.cu - strata-poly kernels for Mistral 5 Nano (NemoChonk 95B-A7B).
#include "nemochonk_kernels.hpp"

#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"
#endif

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace strata::poly::nemochonk {
namespace {

constexpr int kWarp = 32;

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int o = kWarp / 2; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o, kWarp);
    return x;
}

__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
    for (int o = kWarp / 2; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o, kWarp));
    return x;
}

void check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        const char* s = cudaGetErrorString(e);
        throw std::runtime_error(std::string("nemochonk ") + what + ": " + (s ? s : "unknown error"));
    }
}

__global__ void hc3_sum_kernel(const float* __restrict__ r, const float* __restrict__ w, float* __restrict__ cur,
                               int n_embd, int rows) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (d >= n_embd || t >= rows) return;
    const float* p = r + (size_t) t * 3u * n_embd + (size_t) d;
    float sum = w[0] * p[0] + w[1] * p[n_embd] + w[2] * p[2 * n_embd];
    cur[(size_t) t * n_embd + (size_t) d] = sum;
}

__device__ __forceinline__ float block_sum_n(float x, float* part) {
    x = warp_sum(x);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = x;
    __syncthreads();
    float s = 0.0f;
    for (int k = 0; k < (int) (blockDim.x / kWarp); ++k) s += part[k];
    __syncthreads();
    return s;
}

__host__ __device__ __forceinline__ int sum_threads_n(int n) {
    int threads = 128;
    while (threads < 1024 && threads * 4 < n) threads *= 2;
    return threads;
}

struct Q81BlockM {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81BlockM) == 36, "q8_1 block size");

__device__ __forceinline__ void q81_store(float xi, int i, void* xq) {
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = strata::kernels::q8_1_finite(amax / 127.0f);
    const int8_t q = strata::kernels::q8_1_quant(xi, d, amax);
    Q81BlockM* y = (Q81BlockM*) xq;
    y[i / 32].qs[i % 32] = q;
    if ((i % 32) == 0) y[i / 32].ds = strata::kernels::q8_1_ds(d, sum);
}

template <bool DUAL>
__global__ void hc3_pre_norm_kernel(const float* __restrict__ r, const float* __restrict__ wa,
                                    const float* __restrict__ na, const float* __restrict__ wm,
                                    const float* __restrict__ nm, float* __restrict__ xn,
                                    float* __restrict__ shortcut, void* __restrict__ xq,
                                    void* __restrict__ xq_short, int n_embd, int rows, float eps) {
    __shared__ float part[32];
    const int t = (int) blockIdx.x;
    if (t >= rows) return;
    const float* p = r + (size_t) t * 3u * (size_t) n_embd;
    float sa = 0.0f, sb = 0.0f;
    for (int d = (int) threadIdx.x; d < n_embd; d += (int) blockDim.x) {
        const float p0 = p[d], p1 = p[n_embd + d], p2 = p[2 * n_embd + d];
        const float a = wa[0] * p0 + wa[1] * p1 + wa[2] * p2;
        sa += a * a;
        if (DUAL) {
            const float b = wm[0] * p0 + wm[1] * p1 + wm[2] * p2;
            sb += b * b;
        }
    }
    sa = block_sum_n(sa, part);
    if (DUAL) sb = block_sum_n(sb, part);
    const float sca = 1.0f / sqrtf(sa / (float) n_embd + eps);
    const float scb = DUAL ? 1.0f / sqrtf(sb / (float) n_embd + eps) : 0.0f;
    float* xa = xn + (size_t) t * (size_t) n_embd;
    float* xs = DUAL ? shortcut + (size_t) t * (size_t) n_embd : nullptr;
    for (int d = (int) threadIdx.x; d < n_embd; d += (int) blockDim.x) {
        const float p0 = p[d], p1 = p[n_embd + d], p2 = p[2 * n_embd + d];
        const float a = wa[0] * p0 + wa[1] * p1 + wa[2] * p2;
        const float xi = na ? a * sca * na[d] : a * sca;
        xa[d] = xi;
        if (xq) q81_store(xi, t * n_embd + d, xq);
        if (DUAL) {
            const float b = wm[0] * p0 + wm[1] * p1 + wm[2] * p2;
            const float xs_i = nm ? b * scb * nm[d] : b * scb;
            xs[d] = xs_i;
            if (xq_short) q81_store(xs_i, t * n_embd + d, xq_short);
        }
    }
}

__global__ void hc3_write_ffn_norm_kernel(float* __restrict__ r, const float* __restrict__ mix,
                                          const float* __restrict__ w, const float* __restrict__ update,
                                          const float* __restrict__ wf, const float* __restrict__ nf,
                                          float* __restrict__ xn, void* __restrict__ xq, int n_embd, int rows,
                                          float eps) {
    __shared__ float part[32];
    const int t = (int) blockIdx.x;
    if (t >= rows) return;
    float* p = r + (size_t) t * 3u * (size_t) n_embd;
    for (int d = (int) threadIdx.x; d < n_embd; d += (int) blockDim.x) {
        const float r0 = p[d], r1 = p[n_embd + d], r2 = p[2 * n_embd + d];
        const float u = update[(size_t) t * (size_t) n_embd + (size_t) d];
        p[d] = mix[0] * r0 + mix[1] * r1 + mix[2] * r2 + w[0] * u;
        p[n_embd + d] = mix[3] * r0 + mix[4] * r1 + mix[5] * r2 + w[1] * u;
        p[2 * n_embd + d] = mix[6] * r0 + mix[7] * r1 + mix[8] * r2 + w[2] * u;
    }
    float ss = 0.0f;
    for (int d = (int) threadIdx.x; d < n_embd; d += (int) blockDim.x) {
        const float v = wf[0] * p[d] + wf[1] * p[n_embd + d] + wf[2] * p[2 * n_embd + d];
        ss += v * v;
    }
    ss = block_sum_n(ss, part);
    const float scale = 1.0f / sqrtf(ss / (float) n_embd + eps);
    float* x = xn + (size_t) t * (size_t) n_embd;
    for (int d = (int) threadIdx.x; d < n_embd; d += (int) blockDim.x) {
        const float v = wf[0] * p[d] + wf[1] * p[n_embd + d] + wf[2] * p[2 * n_embd + d];
        const float xi = nf ? v * scale * nf[d] : v * scale;
        x[d] = xi;
        if (xq) q81_store(xi, t * n_embd + d, xq);
    }
}

__global__ void hc3_head_norm_kernel(const float* __restrict__ r, const float* __restrict__ w,
                                     const float* __restrict__ norm, float* __restrict__ h, int n_embd, int rows,
                                     float eps) {
    __shared__ float part[32];
    const int t = (int) blockIdx.x;
    if (t >= rows) return;
    const float* p = r + (size_t) t * 3u * (size_t) n_embd;
    float ss = 0.0f;
    for (int d = (int) threadIdx.x; d < n_embd; d += (int) blockDim.x) {
        const float v = w[0] * p[d] + w[1] * p[n_embd + d] + w[2] * p[2 * n_embd + d];
        ss += v * v;
    }
    ss = block_sum_n(ss, part);
    const float scale = 1.0f / sqrtf(ss / (float) n_embd + eps);
    float* y = h + (size_t) t * (size_t) n_embd;
    for (int d = (int) threadIdx.x; d < n_embd; d += (int) blockDim.x) {
        const float v = w[0] * p[d] + w[1] * p[n_embd + d] + w[2] * p[2 * n_embd + d];
        y[d] = norm ? v * scale * norm[d] : v * scale;
    }
}

__global__ void hc3_write_kernel(float* __restrict__ r, const float* __restrict__ mix, const float* __restrict__ w,
                                 const float* __restrict__ update, const float* __restrict__ extra, int n_embd,
                                 int rows) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (d >= n_embd || t >= rows) return;
    float* p = r + (size_t) t * 3u * n_embd + (size_t) d;
    const float r0 = p[0], r1 = p[n_embd], r2 = p[2 * n_embd];
    float u = update[(size_t) t * n_embd + (size_t) d];
    if (extra) u = u + extra[(size_t) t * n_embd + (size_t) d] * 1.0f;
    p[0] = mix[0] * r0 + mix[1] * r1 + mix[2] * r2 + w[0] * u;
    p[n_embd] = mix[3] * r0 + mix[4] * r1 + mix[5] * r2 + w[1] * u;
    p[2 * n_embd] = mix[6] * r0 + mix[7] * r1 + mix[8] * r2 + w[2] * u;
}

__global__ void sqrelu_clamp_kernel(const float* __restrict__ x, float* __restrict__ y, int n, float limit) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float t = tanhf(x[i] / limit);
    const float z = t > 0.0f ? t * limit : 0.0f;
    y[i] = z * z;
}

__global__ void l2_norm_rows_kernel(float* __restrict__ x, int width, float eps, float extra_scale) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    float* p = x + (size_t) row * width;
    float v = 0.0f;
    for (int i = tid; i < width; i += blockDim.x) {
        const float a = p[i];
        v += a * a;
    }
    __shared__ float part[kWarp];
    v = warp_sum(v);
    if ((tid & 31) == 0) part[tid >> 5] = v;
    __syncthreads();
    float total = 0.0f;
    const int nw = (int) (blockDim.x + 31) / 32;
    for (int w = 0; w < nw; ++w) total += part[w];
    const float scale = extra_scale / sqrtf(total + eps);
    for (int i = tid; i < width; i += blockDim.x) p[i] *= scale;
}

__device__ __forceinline__ float softplusf(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

template <int PER>
__global__ void __launch_bounds__(256)
    gdp_recurrence_kernel(const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ vv,
                          const float* __restrict__ alpha, const float* __restrict__ beta, const float* __restrict__ dt,
                          const float* __restrict__ ssm_a, float* __restrict__ s, float* __restrict__ out, int rows,
                          int heads, int dim, int v_dim, int r) {
    const int nw = (int) (blockDim.x / kWarp);
    const int cols_per_block = nw * 2;
    const int cols_per_head = (v_dim + cols_per_block - 1) / cols_per_block;
    const int h = (int) blockIdx.x / cols_per_head;
    const int j0 = ((int) blockIdx.x % cols_per_head) * cols_per_block + (int) (threadIdx.x / kWarp) * 2;
    const int j1 = j0 + 1;
    const int lane = (int) threadIdx.x & (kWarp - 1);
    if (h >= heads || j0 >= v_dim) return;
    const bool has1 = j1 < v_dim;
    extern __shared__ float sh[];
    float* qs = sh;                  // dim
    float* ks = sh + dim;            // dim, reused per update

    const size_t k_row = (size_t) heads * dim;
    const size_t v_row = (size_t) heads * v_dim;
    float* col0 = s + ((size_t) h * v_dim + (size_t) j0) * (size_t) dim;
    float* col1 = col0 + dim;
    float c0[PER], c1[PER];
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        c0[k] = col0[lane + k * kWarp];
        c1[k] = has1 ? col1[lane + k * kWarp] : 0.0f;
    }

    for (int t = 0; t < rows; ++t) {
        for (int i = (int) threadIdx.x; i < dim; i += (int) blockDim.x)
            qs[i] = qn[(size_t) t * k_row + (size_t) h * dim + i];
        __syncthreads();
        float g0 = 0.0f;
        if (lane == 0) g0 = expf(softplusf(alpha[(size_t) t * heads + h] + dt[h]) * ssm_a[h]);
        g0 = __shfl_sync(0xffffffffu, g0, 0);
        for (int u = 0; u < r; ++u) {
            for (int i = (int) threadIdx.x; i < dim; i += (int) blockDim.x)
                ks[i] = kn[((size_t) t * r + (size_t) u) * k_row + (size_t) h * dim + i];
            __syncthreads();
            const float decay = u == 0 ? g0 : 1.0f;
            float bt = 0.0f;
            if (lane == 0)
                bt = 1.0f / (1.0f + expf(-beta[((size_t) t * r + (size_t) u) * heads + h]));
            bt = __shfl_sync(0xffffffffu, bt, 0);
            float sk0 = 0.0f, sk1 = 0.0f;
#pragma unroll
            for (int k = 0; k < PER; ++k) {
                const int i = lane + k * kWarp;
                sk0 += c0[k] * decay * ks[i];
                sk1 += c1[k] * decay * ks[i];
            }
            sk0 = warp_sum(sk0);
            sk1 = warp_sum(sk1);
            const size_t vat = ((size_t) t * r + (size_t) u) * v_row + (size_t) h * v_dim + (size_t) j0;
            const float v0 = vv[vat];
            const float v1 = has1 ? vv[vat + 1] : 0.0f;
            const float d0 = (v0 - sk0) * bt;
            const float d1 = (v1 - sk1) * bt;
            float o0 = 0.0f, o1 = 0.0f;
#pragma unroll
            for (int k = 0; k < PER; ++k) {
                const int i = lane + k * kWarp;
                c0[k] = c0[k] * decay + ks[i] * d0;
                c1[k] = c1[k] * decay + ks[i] * d1;
                if (u == r - 1) {
                    o0 += c0[k] * qs[i];
                    o1 += c1[k] * qs[i];
                }
            }
            if (u == r - 1) {
                o0 = warp_sum(o0);
                o1 = warp_sum(o1);
                if (lane == 0) {
                    const size_t oat = (size_t) t * v_row + (size_t) h * v_dim + (size_t) j0;
                    out[oat] = o0;
                    if (has1) out[oat + 1] = o1;
                }
            }
            __syncthreads();
        }
    }
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        col0[lane + k * kWarp] = c0[k];
        if (has1) col1[lane + k * kWarp] = c1[k];
    }
}

__global__ void gdp_gate_norm_kernel(const float* __restrict__ o, const float* __restrict__ gate,
                                     const float* __restrict__ norm_w, float* __restrict__ y, int rows, int heads,
                                     int v_dim, float eps) {
    const int row = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = (int) threadIdx.x;
    const size_t base = ((size_t) row * heads + (size_t) h) * (size_t) v_dim;
    // NemoChonk's graph multiplies the output by SiLU(gate) before the per-head RMS norm.
    float v = 0.0f;
    for (int i = tid; i < v_dim; i += (int) blockDim.x) {
        const float g = gate[base + (size_t) i];
        const float a = o[base + (size_t) i] * (g / (1.0f + expf(-g)));
        v += a * a;
    }
    __shared__ float part[kWarp];
    v = warp_sum(v);
    if ((tid & 31) == 0) part[tid >> 5] = v;
    __syncthreads();
    float total = 0.0f;
    const int nw = (int) (blockDim.x + 31) / 32;
    for (int w = 0; w < nw; ++w) total += part[w];
    const float inv = rsqrtf(total / (float) v_dim + eps);
    for (int i = tid; i < v_dim; i += (int) blockDim.x) {
        const float g = gate[base + (size_t) i];
        const float silu = g / (1.0f + expf(-g));
        y[base + (size_t) i] = o[base + (size_t) i] * silu * inv * norm_w[(size_t) h * v_dim + (size_t) i];
    }
}

__device__ __forceinline__ void load_half8(const __half* __restrict__ p, float* out) {
    const uint4 v = *reinterpret_cast<const uint4*>(p);
    const __half2* h2 = reinterpret_cast<const __half2*>(&v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __half22float2(h2[j]);
        out[2 * j] = f.x;
        out[2 * j + 1] = f.y;
    }
}

// Vectorized warp attention for a prompt row: one warp per (row, head), each lane holds 8 contiguous values so
// K and V loads are single 16-byte accesses (head_dim 256), two keys unrolled to overlap dot and softmax.
template <bool DENSE>
__device__ __forceinline__ void attend_row_impl(const float* __restrict__ q, const uint16_t* __restrict__ kc,
                                                const uint16_t* __restrict__ vc, const int32_t* __restrict__ sel,
                                                int sel_stride, int top_k, long long pos, int rows, int n_head,
                                                int head_dim, float scale, float* __restrict__ out) {
    const int t = (int) blockIdx.x;
    const int h = (int) blockIdx.y;
    const int lane = (int) threadIdx.x;
    if (t >= rows || h >= n_head) return;
    const size_t dim = (size_t) head_dim;
    float qv[8];
    const float* qrow = q + ((size_t) t * n_head + (size_t) h) * dim + lane * 8;
    const float4 qa = *reinterpret_cast<const float4*>(qrow);
    const float4 qb = *reinterpret_cast<const float4*>(qrow + 4);
    qv[0] = qa.x; qv[1] = qa.y; qv[2] = qa.z; qv[3] = qa.w;
    qv[4] = qb.x; qv[5] = qb.y; qv[6] = qb.z; qv[7] = qb.w;
    float m = -INFINITY, l = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const long long n_keys = DENSE ? (pos + t + 1) : (long long) top_k;
    const int32_t* srow = DENSE ? nullptr : sel + (size_t) t * (size_t) sel_stride;
    const __half* kh = reinterpret_cast<const __half*>(kc);
    const __half* vh = reinterpret_cast<const __half*>(vc);
    const long long at = pos + t;
    auto one = [&](long long key) {
        if (key < 0 || (!DENSE && key > at)) return;
        float xv[8], vv[8];
        load_half8(kh + (size_t) key * dim + lane * 8, xv);
        float d = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) d += qv[j] * xv[j];
        d = warp_sum(d) * scale;
        const float mn = fmaxf(m, d);
        const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - mn);
        const float p = __expf(d - mn);
        l = l * alpha + p;
        m = mn;
        load_half8(vh + (size_t) key * dim + lane * 8, vv);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = acc[j] * alpha + p * vv[j];
    };
    long long kk = 0;
    for (; kk + 1 < n_keys; kk += 2) {
        const long long k0 = DENSE ? kk : (long long) srow[kk];
        const long long k1 = DENSE ? kk + 1 : (long long) srow[kk + 1];
        const bool ok0 = k0 >= 0 && (DENSE || k0 <= at);
        const bool ok1 = k1 >= 0 && (DENSE || k1 <= at);
        if (!ok0 || !ok1) {
            if (ok0) one(k0);
            if (ok1) one(k1);
            continue;
        }
        float x0[8], x1[8];
        load_half8(kh + (size_t) k0 * dim + lane * 8, x0);
        load_half8(kh + (size_t) k1 * dim + lane * 8, x1);
        float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            d0 += qv[j] * x0[j];
            d1 += qv[j] * x1[j];
        }
#pragma unroll
        for (int o = kWarp / 2; o > 0; o >>= 1) {
            d0 += __shfl_xor_sync(0xffffffffu, d0, o, kWarp);
            d1 += __shfl_xor_sync(0xffffffffu, d1, o, kWarp);
        }
        d0 *= scale;
        d1 *= scale;
        const float mn = fmaxf(m, fmaxf(d0, d1));
        const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - mn);
        const float p0 = __expf(d0 - mn), p1 = __expf(d1 - mn);
        l = l * alpha + p0 + p1;
        m = mn;
        float v0[8], v1[8];
        load_half8(vh + (size_t) k0 * dim + lane * 8, v0);
        load_half8(vh + (size_t) k1 * dim + lane * 8, v1);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = acc[j] * alpha + p0 * v0[j] + p1 * v1[j];
    }
    if (kk < n_keys) {
        const long long key = DENSE ? kk : (long long) srow[kk];
        one(key);
    }
    float* orow = out + ((size_t) t * n_head + (size_t) h) * dim + lane * 8;
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    *reinterpret_cast<float4*>(orow) = make_float4(acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv);
    *reinterpret_cast<float4*>(orow + 4) = make_float4(acc[4] * inv, acc[5] * inv, acc[6] * inv, acc[7] * inv);
}

__global__ void attend_kernel_dense(const float* q, const uint16_t* kc, const uint16_t* vc, const int32_t* sel,
                                    int sel_stride, int top_k, long long pos, int rows, int n_head, int head_dim,
                                    float scale, float* out) {
    attend_row_impl<true>(q, kc, vc, sel, sel_stride, top_k, pos, rows, n_head, head_dim, scale, out);
}
__global__ void attend_kernel_sparse(const float* q, const uint16_t* kc, const uint16_t* vc, const int32_t* sel,
                                     int sel_stride, int top_k, long long pos, int rows, int n_head, int head_dim,
                                     float scale, float* out) {
    attend_row_impl<false>(q, kc, vc, sel, sel_stride, top_k, pos, rows, n_head, head_dim, scale, out);
}

// Generic head_dim (multiple of 32, up to 256): lane reads strided values.
__global__ void attend_kernel_generic(const float* __restrict__ q, const uint16_t* __restrict__ kc,
                                      const uint16_t* __restrict__ vc, const int32_t* __restrict__ sel, int sel_stride,
                                      int top_k, int dense_rows, long long pos, int rows, int n_head, int head_dim,
                                      float scale, float* __restrict__ out) {
    const int t = (int) blockIdx.x;
    const int h = (int) blockIdx.y;
    const int lane = (int) threadIdx.x;
    if (t >= rows || h >= n_head) return;
    const int per = head_dim / kWarp;
    float qv[8];
    const float* qrow = q + ((size_t) t * n_head + (size_t) h) * (size_t) head_dim;
#pragma unroll
    for (int k = 0; k < 8; ++k) qv[k] = 0.0f;
    for (int k = 0; k < per; ++k) qv[k] = qrow[lane + k * kWarp];
    float m = -INFINITY, l = 0.0f;
    float acc[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] = 0.0f;
    const bool dense = t < dense_rows;
    const long long n_keys = dense ? (pos + t + 1) : (long long) top_k;
    const int32_t* srow = dense ? nullptr : sel + (size_t) t * (size_t) sel_stride;
    for (long long kk = 0; kk < n_keys; ++kk) {
        const long long key = dense ? kk : (long long) srow[kk];
        if (key < 0 || key > pos + t) continue;
        const __half* kh = reinterpret_cast<const __half*>(kc) + (size_t) key * (size_t) head_dim;
        const __half* vh = reinterpret_cast<const __half*>(vc) + (size_t) key * (size_t) head_dim;
        float dot = 0.0f;
        for (int k = 0; k < per; ++k) dot += qv[k] * __half2float(kh[lane + k * kWarp]);
        dot = warp_sum(dot) * scale;
        const float mn = fmaxf(m, dot);
        const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - mn);
        const float p = __expf(dot - mn);
        l = l * alpha + p;
        m = mn;
        for (int k = 0; k < per; ++k)
            acc[k] = acc[k] * alpha + p * __half2float(vh[lane + k * kWarp]);
    }
    float* orow = out + ((size_t) t * n_head + (size_t) h) * (size_t) head_dim;
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    for (int k = 0; k < per; ++k) orow[lane + k * kWarp] = acc[k] * inv;
}

// Split-K attention for a single decode row: one warp per (head, split), then combine partial softmax statistics
// per head.  head_dim is 256 (8 contiguous values a lane).
constexpr int kAttSplits = 32;

__global__ void __launch_bounds__(kWarp)
attend_split_kernel(const float* __restrict__ q, const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
                    const int32_t* __restrict__ sel, int n_keys, int dense, long long pos, int n_head, float scale,
                    int n_splits, int per_split, float* __restrict__ pm, float* __restrict__ pl,
                    float* __restrict__ pacc) {
    const int h = (int) blockIdx.y;
    const int s = (int) blockIdx.x;
    const int lane = (int) threadIdx.x;
    if (h >= n_head) return;
    const size_t dim = 256;
    const float* qrow = q + (size_t) h * dim + lane * 8;
    const float4 qa = *reinterpret_cast<const float4*>(qrow);
    const float4 qb = *reinterpret_cast<const float4*>(qrow + 4);
    float qv[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
    float m = -INFINITY, l = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const __half* kh = reinterpret_cast<const __half*>(kc);
    const __half* vh = reinterpret_cast<const __half*>(vc);
    const int first = s * per_split;
    const int last = min(first + per_split, n_keys);
    auto one = [&](long long key) {
        if (key < 0 || (!dense && key > pos)) return;
        float xv[8], vv[8];
        load_half8(kh + (size_t) key * dim + lane * 8, xv);
        float d = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) d += qv[j] * xv[j];
        d = warp_sum(d) * scale;
        const float mn = fmaxf(m, d);
        const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - mn);
        const float p = __expf(d - mn);
        l = l * alpha + p;
        m = mn;
        load_half8(vh + (size_t) key * dim + lane * 8, vv);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = acc[j] * alpha + p * vv[j];
    };
    int kk = first;
    for (; kk + 1 < last; kk += 2) {
        const long long k0 = dense ? kk : (long long) sel[kk];
        const long long k1 = dense ? kk + 1 : (long long) sel[kk + 1];
        const bool ok0 = k0 >= 0 && (dense || k0 <= pos);
        const bool ok1 = k1 >= 0 && (dense || k1 <= pos);
        if (!ok0 || !ok1) {
            if (ok0) one(k0);
            if (ok1) one(k1);
            continue;
        }
        float x0[8], x1[8];
        load_half8(kh + (size_t) k0 * dim + lane * 8, x0);
        load_half8(kh + (size_t) k1 * dim + lane * 8, x1);
        float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            d0 += qv[j] * x0[j];
            d1 += qv[j] * x1[j];
        }
#pragma unroll
        for (int o = kWarp / 2; o > 0; o >>= 1) {
            d0 += __shfl_xor_sync(0xffffffffu, d0, o, kWarp);
            d1 += __shfl_xor_sync(0xffffffffu, d1, o, kWarp);
        }
        d0 *= scale;
        d1 *= scale;
        const float mn = fmaxf(m, fmaxf(d0, d1));
        const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - mn);
        const float p0 = __expf(d0 - mn), p1 = __expf(d1 - mn);
        l = l * alpha + p0 + p1;
        m = mn;
        float v0[8], v1[8];
        load_half8(vh + (size_t) k0 * dim + lane * 8, v0);
        load_half8(vh + (size_t) k1 * dim + lane * 8, v1);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = acc[j] * alpha + p0 * v0[j] + p1 * v1[j];
    }
    if (kk < last) {
        const long long key = dense ? kk : (long long) sel[kk];
        if (key >= 0 && (dense || key <= pos)) one(key);
    }
    const int idx = h * n_splits + s;
    if (lane == 0) {
        pm[idx] = m;
        pl[idx] = l;
    }
    float* dst = pacc + (size_t) idx * dim + lane * 8;
    *reinterpret_cast<float4*>(dst) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    *reinterpret_cast<float4*>(dst + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
}

__global__ void attend_split_combine_kernel(const float* __restrict__ pm, const float* __restrict__ pl,
                                            const float* __restrict__ pacc, int n_head, int n_splits, int dim,
                                            float* __restrict__ out) {
    const int h = (int) blockIdx.x;
    const int d = (int) threadIdx.x;
    __shared__ float w[64];
    __shared__ float inv_l;
    if (threadIdx.x == 0) {
        float mx = -INFINITY;
        for (int s = 0; s < n_splits; ++s) mx = fmaxf(mx, pm[h * n_splits + s]);
        float L = 0.0f;
        for (int s = 0; s < n_splits; ++s) {
            const float ms = pm[h * n_splits + s];
            const float ws = (ms == -INFINITY || mx == -INFINITY) ? 0.0f : __expf(ms - mx);
            w[s] = ws;
            L += ws * pl[h * n_splits + s];
        }
        inv_l = L > 0.0f ? 1.0f / L : 0.0f;
    }
    __syncthreads();
    if (d < dim) {
        float sum = 0.0f;
        for (int s = 0; s < n_splits; ++s)
            sum += w[s] * pacc[((size_t) h * n_splits + s) * (size_t) dim + d];
        out[(size_t) h * dim + d] = sum * inv_l;
    }
}

constexpr int kIdxTile = 32;

// One warp computes the combined 4-head score of keys from a shared 32-key tile: 4 groups of 8 lanes hold the four
// heads, each lane 16 of the 128 values, so all 32 lanes are busy (the generic kernel leaves 28 of 32 lanes idle).
__device__ __forceinline__ float idx4_key_dot(const float* __restrict__ q, float wh, const float4* __restrict__ key,
                                              int sub) {
    float d = 0.0f;
    const float4 a0 = key[0], a1 = key[1], a2 = key[2], a3 = key[3];
    d = q[0] * a0.x;  d += q[1] * a0.y;  d += q[2] * a0.z;  d += q[3] * a0.w;
    d += q[4] * a1.x; d += q[5] * a1.y; d += q[6] * a1.z; d += q[7] * a1.w;
    d += q[8] * a2.x; d += q[9] * a2.y; d += q[10] * a2.z; d += q[11] * a2.w;
    d += q[12] * a3.x; d += q[13] * a3.y; d += q[14] * a3.z; d += q[15] * a3.w;
    d += __shfl_xor_sync(0xffffffffu, d, 4, 8);
    d += __shfl_xor_sync(0xffffffffu, d, 2, 8);
    d += __shfl_xor_sync(0xffffffffu, d, 1, 8);
    float v = sub == 0 ? fmaxf(d, 0.0f) * wh : 0.0f;
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ void idx4_load_tile(float4* __restrict__ tile, const uint16_t* __restrict__ keys, int p0,
                                               int cnt, int tid, int stride) {
    const uint2* k2 = reinterpret_cast<const uint2*>(keys);
    for (int i = tid; i < cnt * 32; i += stride) {
        const uint2 v = k2[(size_t) p0 * 32 + (size_t) i];
        const __half2 h0 = *reinterpret_cast<const __half2*>(&v.x);
        const __half2 h1 = *reinterpret_cast<const __half2*>(&v.y);
        const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        tile[i] = make_float4(f0.x, f0.y, f1.x, f1.y);
    }
}

__global__ void idx_score4_prompt_kernel(const float* __restrict__ q, const float* __restrict__ w,
                                         const uint16_t* __restrict__ keys, float* __restrict__ score,
                                         int score_stride, int rows, long long pos, float wscale) {
    __shared__ float4 tile[kIdxTile * 32];
    const int lane = (int) threadIdx.x & 31, warp = (int) threadIdx.x >> 5;
    const int warps = (int) blockDim.x >> 5;
    const int tok = (int) blockIdx.y * warps + warp;
    const int p0 = (int) blockIdx.x * kIdxTile;
    const int max_end = (int) (pos + rows);
    const int n = max_end - p0;
    if (n <= 0) return;
    const int cnt = n < kIdxTile ? n : kIdxTile;
    idx4_load_tile(tile, keys, p0, cnt, (int) threadIdx.x, (int) blockDim.x);
    __syncthreads();
    if (tok >= rows) return;
    const int grp = lane >> 3, sub = lane & 7;
    float qr[16];
    const float4* qv = reinterpret_cast<const float4*>(q + ((size_t) tok * 4 + (size_t) grp) * 128 + sub * 16);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 v = qv[i];
        qr[4 * i] = v.x; qr[4 * i + 1] = v.y; qr[4 * i + 2] = v.z; qr[4 * i + 3] = v.w;
    }
    const float wh = w[(size_t) tok * 4 + (size_t) grp] * wscale;
    const int n_pool = (int) (pos + tok + 1) - p0;
    if (n_pool <= 0) return;
    float* out = score + (size_t) tok * (size_t) score_stride + p0;
    int j = 0;
    const int lim = n_pool < cnt ? n_pool : cnt;
    for (; j + 1 < lim; j += 2) {
        const float4* k0 = tile + j * 32 + sub * 4;
        const float4* k1 = tile + (j + 1) * 32 + sub * 4;
        const float s0 = idx4_key_dot(qr, wh, k0, sub);
        const float s1 = idx4_key_dot(qr, wh, k1, sub);
        if (lane == 0) {
            out[j] = s0;
            out[j + 1] = s1;
        }
    }
    if (j < lim) {
        const float s = idx4_key_dot(qr, wh, tile + j * 32 + sub * 4, sub);
        if (lane == 0) out[j] = s;
    }
}

__global__ void idx_score4_decode_kernel(const float* __restrict__ q, const float* __restrict__ w,
                                         const uint16_t* __restrict__ keys, float* __restrict__ score, long long pos,
                                         float wscale) {
    __shared__ float4 tile[kIdxTile * 32];
    const int lane = (int) threadIdx.x & 31, warp = (int) threadIdx.x >> 5;
    const int p0 = (int) blockIdx.x * kIdxTile;
    const int remaining = (int) (pos + 1) - p0;
    if (remaining <= 0) return;
    const int cnt = remaining < kIdxTile ? remaining : kIdxTile;
    idx4_load_tile(tile, keys, p0, cnt, (int) threadIdx.x, (int) blockDim.x);
    __syncthreads();
    const int grp = lane >> 3, sub = lane & 7;
    float qr[16];
    const float4* qv = reinterpret_cast<const float4*>(q + (size_t) grp * 128 + sub * 16);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 v = qv[i];
        qr[4 * i] = v.x; qr[4 * i + 1] = v.y; qr[4 * i + 2] = v.z; qr[4 * i + 3] = v.w;
    }
    const float wh = w[grp] * wscale;
    for (int j = warp; j < cnt; j += 8) {
        const float s = idx4_key_dot(qr, wh, tile + j * 32 + sub * 4, sub);
        if (lane == 0) score[p0 + j] = s;
    }
}

__global__ void idx_score_f16_kernel(const float* __restrict__ q, const float* __restrict__ w,
                                     const uint16_t* __restrict__ keys, float* __restrict__ score, int score_stride,
                                     int dim, int n_head, long long pos, int rows, float wscale) {
    const int tok = (int) blockIdx.y;
    const int p = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (tok >= rows) return;
    const int n_pool = (int) (pos + tok + 1);
    if (p >= n_pool) return;
    const __half* kp = reinterpret_cast<const __half*>(keys + (size_t) p * (size_t) dim);
    float s = 0.0f;
    for (int h = 0; h < n_head; ++h) {
        const float* qr = q + ((size_t) tok * n_head + (size_t) h) * (size_t) dim;
        float d = 0.0f;
        for (int j = 0; j < dim; j += 8) {
            float kf[8];
            load_half8(kp + j, kf);
#pragma unroll
            for (int u = 0; u < 8 && j + u < dim; ++u) d += qr[j + u] * kf[u];
        }
        s += fmaxf(d, 0.0f) * w[(size_t) tok * n_head + (size_t) h] * wscale;
    }
    score[(size_t) tok * (size_t) score_stride + (size_t) p] = s;
}

__global__ void i8_quantize_q8_kernel(const float* __restrict__ x, const int32_t* __restrict__ ids, long long ld,
                                     long long rows, int K, uint8_t* __restrict__ q, float* __restrict__ d) {
    const long long row = (long long) blockIdx.y * gridDim.x + blockIdx.x;
    if (row >= rows) return;
    const float* src = x + (ids ? (long long) ids[row] : row) * ld;
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int nw = (int) (blockDim.x >> 5), nb = K / 32;
    for (int b = warp; b < nb; b += nw) {
        const float v = src[(size_t) b * 32 + (size_t) lane];
        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float scale = amax / 127.0f;
        const float dhalf = __half2float(__float2half(scale));
        float code = 0.0f;
        if (amax != 0.0f) {
            code = nearbyintf(v * (127.0f / amax));
            code = fminf(127.0f, fmaxf(-127.0f, code));
        }
        q[(size_t) row * (size_t) K + (size_t) b * 32 + (size_t) lane] = (uint8_t) (int8_t) (int) code;
        if (lane == 0) d[(size_t) row * (size_t) nb + (size_t) b] = dhalf;
    }
}

__global__ void sqrelu_i8_quantize_q8_kernel(const float* __restrict__ x, long long rows, int K,
                                             uint8_t* __restrict__ q, float* __restrict__ d, float limit) {
    const long long row = (long long) blockIdx.y * gridDim.x + blockIdx.x;
    if (row >= rows) return;
    const float* src = x + row * (long long) K;
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int nw = (int) (blockDim.x >> 5), nb = K / 32;
    for (int b = warp; b < nb; b += nw) {
        const float xi = src[(size_t) b * 32 + (size_t) lane];
        const float t = tanhf(xi / limit);
        const float z = t > 0.0f ? t * limit : 0.0f;
        const float v = z * z;
        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float scale = amax / 127.0f;
        const float dhalf = __half2float(__float2half(scale));
        float code = 0.0f;
        if (amax != 0.0f) {
            code = nearbyintf(v * (127.0f / amax));
            code = fminf(127.0f, fmaxf(-127.0f, code));
        }
        q[(size_t) row * (size_t) K + (size_t) b * 32 + (size_t) lane] = (uint8_t) (int8_t) (int) code;
        if (lane == 0) d[(size_t) row * (size_t) nb + (size_t) b] = dhalf;
    }
}

__global__ void gqa_reduce_kernel(const float* __restrict__ delta, const int32_t* __restrict__ tok_off,
                                  const int32_t* __restrict__ idx, const float* __restrict__ w, int n_tokens,
                                  int latent, float* __restrict__ out) {
    const int t = (int) blockIdx.x;
    if (t >= n_tokens) return;
    const int b = tok_off[t], e = tok_off[t + 1];
    if (b >= e) return;
    for (int d = (int) threadIdx.x; d < latent; d += (int) blockDim.x) {
        float s = 0.0f;
        for (int i = b; i < e; ++i) s += w[i] * delta[(size_t) idx[i] * (size_t) latent + (size_t) d];
        out[(size_t) t * (size_t) latent + (size_t) d] += s;
    }
}


// ---- decode fusions -------------------------------------------------------
__global__ void gdp_conv3_silu_kernel(const float* __restrict__ qx, const float* __restrict__ kx,
                                      const float* __restrict__ vx, float* __restrict__ qs,
                                      float* __restrict__ ks, float* __restrict__ vs,
                                      const float* __restrict__ qw, const float* __restrict__ kw,
                                      const float* __restrict__ vw, float* __restrict__ qo,
                                      float* __restrict__ ko, float* __restrict__ vo, int qch, int kch, int vch) {
    const int c = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const float *x, *w;
    float *st, *out;
    int ch;
    if (c < qch) {
        ch = c;
        x = qx + c;
        st = qs + (size_t) c * 3;
        w = qw + (size_t) c * 4;
        out = qo + c;
    } else if (c < qch + kch) {
        ch = c - qch;
        x = kx + ch;
        st = ks + (size_t) ch * 3;
        w = kw + (size_t) ch * 4;
        out = ko + ch;
    } else if (c < qch + kch + vch) {
        ch = c - qch - kch;
        x = vx + ch;
        st = vs + (size_t) ch * 3;
        w = vw + (size_t) ch * 4;
        out = vo + ch;
    } else {
        return;
    }
    (void) ch;
    const float s0 = st[0], s1 = st[1], s2 = st[2], v = *x;
    const float y = s0 * w[0] + s1 * w[1] + s2 * w[2] + v * w[3];
    st[0] = s1;
    st[1] = s2;
    st[2] = v;
    *out = y * (1.0f / (1.0f + expf(-y)));
}

__global__ void l2_norm_qk_kernel(float* __restrict__ q, float* __restrict__ k, int q_rows, int width, float eps,
                                  float q_scale, float k_scale) {
    const int row = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const bool is_q = row < q_rows;
    float* p = is_q ? q + (size_t) row * width : k + (size_t) (row - q_rows) * width;
    const float extra_scale = is_q ? q_scale : k_scale;
    float v = 0.0f;
    for (int i = tid; i < width; i += (int) blockDim.x) {
        const float a = p[i];
        v += a * a;
    }
    __shared__ float part[kWarp];
    v = warp_sum(v);
    if ((tid & 31) == 0) part[tid >> 5] = v;
    __syncthreads();
    float total = 0.0f;
    const int nw = (int) (blockDim.x + 31) / 32;
    for (int w = 0; w < nw; ++w) total += part[w];
    const float scale = extra_scale / sqrtf(total + eps);
    for (int i = tid; i < width; i += (int) blockDim.x) p[i] *= scale;
}

__global__ void gdp_gate_norm_q8_kernel(const float* __restrict__ o, const float* __restrict__ gate,
                                        const float* __restrict__ norm_w, float* __restrict__ y,
                                        void* __restrict__ y_q8, int rows, int heads, int v_dim, float eps) {
    const int row = (int) blockIdx.x;
    const int h = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const size_t base = ((size_t) row * heads + (size_t) h) * (size_t) v_dim;
    float v = 0.0f;
    for (int i = tid; i < v_dim; i += (int) blockDim.x) {
        const float g = gate[base + (size_t) i];
        const float a = o[base + (size_t) i] * (g / (1.0f + expf(-g)));
        v += a * a;
    }
    __shared__ float part[kWarp];
    v = warp_sum(v);
    if ((tid & 31) == 0) part[tid >> 5] = v;
    __syncthreads();
    float total = 0.0f;
    const int nw = (int) (blockDim.x + 31) / 32;
    for (int w = 0; w < nw; ++w) total += part[w];
    const float inv = rsqrtf(total / (float) v_dim + eps);
    extern __shared__ float sh_g[];   // v_dim values of this head, for the Q8_1 image
    for (int i = tid; i < v_dim; i += (int) blockDim.x) {
        const float g = gate[base + (size_t) i];
        const float silu = g / (1.0f + expf(-g));
        const float val = o[base + (size_t) i] * silu * inv * norm_w[(size_t) h * v_dim + (size_t) i];
        y[base + (size_t) i] = val;
        sh_g[i] = val;
    }
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
    const int nb = v_dim / 32;
    for (int b = warp; b < nb; b += nw) {
        const float val = sh_g[b * 32 + lane];
        // q81_store expects the global index of the 32-value block in the output vector
        const int idx = (row * heads + h) * v_dim + b * 32 + lane;
        q81_store(val, idx, y_q8);
    }
}

__global__ void sqrelu_q8_kernel(const float* __restrict__ x, void* __restrict__ x_q8, int n, float limit) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i >= n) return;
    const float xi = x[i];
    const float t = tanhf(xi / limit);
    const float z = t > 0.0f ? t * limit : 0.0f;
    q81_store(z * z, i, x_q8);
}

struct DecodeMoeWeights {
    float w[16];
};

__global__ void decode_moe_combine_norm_f32_kernel(const float* __restrict__ gpu_out, DecodeMoeWeights w, int nc,
                                                   const float* __restrict__ cpu_out,
                                                   const float* __restrict__ norm_w, float* __restrict__ out,
                                                   int latent, float eps) {
    extern __shared__ float sh_x[];
    __shared__ float part[kWarp];
    const int tid = (int) threadIdx.x;
    float ss = 0.0f;
    for (int d = tid; d < latent; d += (int) blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < nc; ++j) acc += w.w[j] * gpu_out[(size_t) j * (size_t) latent + (size_t) d];
        if (cpu_out) acc = acc + cpu_out[d];
        sh_x[d] = acc;
        ss += acc * acc;
    }
    ss = block_sum_n(ss, part);
    const float scale = 1.0f / sqrtf(ss / (float) latent + eps);
    for (int d = tid; d < latent; d += (int) blockDim.x) out[d] = sh_x[d] * scale * norm_w[d];
}

__global__ void decode_moe_combine_norm_q8_kernel(const float* __restrict__ gpu_out, DecodeMoeWeights w, int nc,
                                                  const float* __restrict__ cpu_out,
                                                  const float* __restrict__ norm_w, void* __restrict__ out_q8,
                                                  int latent, float eps) {
    extern __shared__ float sh_x[];
    __shared__ float part[kWarp];
    const int tid = (int) threadIdx.x;
    float ss = 0.0f;
    for (int d = tid; d < latent; d += (int) blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < nc; ++j) acc += w.w[j] * gpu_out[(size_t) j * (size_t) latent + (size_t) d];
        if (cpu_out) acc = acc + cpu_out[d];
        sh_x[d] = acc;
        ss += acc * acc;
    }
    ss = block_sum_n(ss, part);
    const float scale = 1.0f / sqrtf(ss / (float) latent + eps);
    for (int d = tid; d < latent; d += (int) blockDim.x) sh_x[d] = sh_x[d] * scale * norm_w[d];
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
    const int nw = (int) (blockDim.x >> 5);
    const int nb = latent / 32;
    for (int b = warp; b < nb; b += nw) {
        const int i = b * 32 + lane;
        q81_store(sh_x[i], i, out_q8);
    }
}

__global__ void store_f16_3_kernel(const float* __restrict__ k, const float* __restrict__ v,
                                   const float* __restrict__ ik, uint16_t* __restrict__ kc,
                                   uint16_t* __restrict__ vc, uint16_t* __restrict__ ic, int kv_dim, int idx_dim,
                                   long long pos) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const int n0 = kv_dim, n1 = 2 * kv_dim, n2 = 2 * kv_dim + idx_dim;
    if (i < n0) kc[(size_t) pos * kv_dim + i] = __half_as_ushort(__float2half(k[i]));
    else if (i < n1) vc[(size_t) pos * kv_dim + (i - n0)] = __half_as_ushort(__float2half(v[i - n0]));
    else if (i < n2) ic[(size_t) pos * idx_dim + (i - n1)] = __half_as_ushort(__float2half(ik[i - n1]));
}

__global__ void layer_norm_q8_decode_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                            const float* __restrict__ b, float* __restrict__ y, void* __restrict__ y_q8,
                                            int n, float eps) {
    __shared__ float part[kWarp];
    extern __shared__ float sh_l[];
    const int tid = (int) threadIdx.x;
    float s = 0.0f;
    for (int i = tid; i < n; i += (int) blockDim.x) s += x[i];
    const float mean = block_sum_n(s, part) / (float) n;
    float v = 0.0f;
    for (int i = tid; i < n; i += (int) blockDim.x) {
        const float d = x[i] - mean;
        v += d * d;
    }
    const float scale = 1.0f / sqrtf(block_sum_n(v, part) / (float) n + eps);
    for (int i = tid; i < n; i += (int) blockDim.x) {
        const float val = (x[i] - mean) * scale * w[i] + b[i];
        y[i] = val;
        sh_l[i] = val;
    }
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
    const int nw = (int) (blockDim.x >> 5);
    const int nb = n / 32;
    for (int blk = warp; blk < nb; blk += nw) {
        const int i = blk * 32 + lane;
        q81_store(sh_l[i], i, y_q8);
    }
}


struct DecQ80Block {
    __half d;
    int8_t qs[32];
};
struct DecQ81Block {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(DecQ80Block) == 34 && sizeof(DecQ81Block) == 36, "Q8_0/Q8_1 block sizes");

__device__ __forceinline__ int warp_sum_i32(int x) {
#pragma unroll
    for (int o = kWarp / 2; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o, kWarp);
    return x;
}

__device__ __forceinline__ int load_i32_b2(const void* ptr, int i32) {
#if defined(__HIPCC__) && (defined(__gfx1200__) || defined(__gfx1201__))
    int value;
    __builtin_memcpy(&value, static_cast<const uint16_t*>(ptr) + 2 * i32, sizeof(int));
    return value;
#else
    const auto* x = static_cast<const uint16_t*>(ptr);
    int value = x[2 * i32];
    value |= x[2 * i32 + 1] << 16;
    return value;
#endif
}

// Helper: quantize one 32-value block held by a warp from xi, writing Q81BlockM at index block (shared or global
// pointer is fine since the pointer is typed).
__device__ __forceinline__ void q81_store_warp_typed(float xi, int lane, DecQ81Block* y, int block) {
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = strata::kernels::q8_1_finite(amax / 127.0f);
    const int8_t q = strata::kernels::q8_1_quant(xi, d, amax);
    y[block].qs[lane] = q;
    if (lane == 0) y[block].ds = strata::kernels::q8_1_ds(d, sum);
}

__global__ void decode_router_latent_kernel(const float* __restrict__ gate_f32,
                                            const DecQ80Block* __restrict__ latent_q8,
                                            const float* __restrict__ shortcut,
                                            const DecQ81Block* __restrict__ shortcut_q8, float* __restrict__ out,
                                            int n_embd, int n_expert, int latent) {
    const int row = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    if (row < n_expert) {
        const float4* wr = reinterpret_cast<const float4*>(gate_f32 + (size_t) row * (size_t) n_embd);
        const float4* x4 = reinterpret_cast<const float4*>(shortcut);
        const int nv = n_embd / 4;
        float acc = 0.0f;
        for (int i = tid; i < nv; i += (int) blockDim.x) {
            const float4 w = wr[i], x = x4[i];
            acc += w.x * x.x + w.y * x.y + w.z * x.z + w.w * x.w;
        }
        __shared__ float part[32];
        acc = block_sum_n(acc, part);
        if (tid == 0) out[row] = acc;
    } else {
        const int lr = row - n_expert;
        const int nb = n_embd / 32;
        const DecQ80Block* wrow = latent_q8 + (size_t) lr * (size_t) nb;
        const int kqs = 2 * (tid & 3);
        const int kbx0 = tid >> 2;
        const int step = (int) blockDim.x / 4;
        float acc = 0.0f;
        for (int b = kbx0; b < nb; b += step) {
            const int w0 = load_i32_b2(wrow[b].qs, kqs);
            const int w1 = load_i32_b2(wrow[b].qs, kqs + 1);
            const int* xq = reinterpret_cast<const int*>(shortcut_q8[b].qs);
            int sumi = STRATA_DP4A(w0, xq[kqs], 0);
            sumi = STRATA_DP4A(w1, xq[kqs + 1], sumi);
            acc += __half2float(wrow[b].d) * __low2float(shortcut_q8[b].ds) * (float) sumi;
        }
        acc = warp_sum(acc);
        __shared__ float wsum[8];
        const int warp = tid >> 5, lane = tid & 31;
        if (lane == 0) wsum[warp] = acc;
        __syncthreads();
        if (tid == 0) {
            const int nw = (int) (blockDim.x >> 5);
            float s = 0.0f;
            for (int i = 0; i < nw; ++i) s += wsum[i];
            out[row] = s;
        }
    }
}

__global__ void decode_moe_combine_latent_hc3_kernel(
    const float* __restrict__ gpu_out, DecodeMoeWeights w, int nc, const float* __restrict__ cpu_out,
    const float* __restrict__ norm_w, const DecQ80Block* __restrict__ latent_w, float* __restrict__ r,
    const float* __restrict__ fo, const float* __restrict__ mix, const float* __restrict__ wmix, int n_embd,
    int latent, float eps) {
    __shared__ float sx[1024];
    __shared__ DecQ81Block sq8[32];
    __shared__ float part[kWarp];
    const int tid = (int) threadIdx.x;
    const int nthreads = (int) blockDim.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int nw = nthreads >> 5;
    float ss = 0.0f;
    for (int d = tid; d < latent; d += nthreads) {
        float acc = 0.0f;
        for (int j = 0; j < nc; ++j) acc += w.w[j] * gpu_out[(size_t) j * (size_t) latent + (size_t) d];
        if (cpu_out) acc = acc + cpu_out[d];
        sx[d] = acc;
        ss += acc * acc;
    }
    ss = block_sum_n(ss, part);
    const float sc = 1.0f / sqrtf(ss / (float) latent + eps);
    for (int d = tid; d < latent; d += nthreads) sx[d] = sx[d] * sc * norm_w[d];
    __syncthreads();
    const int nbk = latent / 32;
    for (int b = warp; b < nbk; b += nw) {
        const float xi = sx[b * 32 + lane];
        const float amax = warp_max(fabsf(xi));
        const float sum = warp_sum(xi);
        const float dsc = strata::kernels::q8_1_finite(amax / 127.0f);
        const int8_t q = strata::kernels::q8_1_quant(xi, dsc, amax);
        sq8[b].qs[lane] = q;
        if (lane == 0) sq8[b].ds = strata::kernels::q8_1_ds(dsc, sum);
    }
    __syncthreads();
    const int rows_per_block = (n_embd + (int) gridDim.x - 1) / (int) gridDim.x;
    const int r0 = (int) blockIdx.x * rows_per_block;
    const int r1 = min(n_embd, r0 + rows_per_block);
    const int kqs = 2 * (lane & 3);
    const int b0 = lane >> 2;
    for (int row = r0 + warp; row < r1; row += nw) {
        const DecQ80Block* wr = latent_w + (size_t) row * (size_t) nbk;
        float acc = 0.0f;
        for (int b = b0; b < nbk; b += 8) {
            const int w0 = load_i32_b2(wr[b].qs, kqs);
            const int w1 = load_i32_b2(wr[b].qs, kqs + 1);
            const int* xq = reinterpret_cast<const int*>(sq8[b].qs);
            int sumi = STRATA_DP4A(w0, xq[kqs], 0);
            sumi = STRATA_DP4A(w1, xq[kqs + 1], sumi);
            acc += __half2float(wr[b].d) * __low2float(sq8[b].ds) * (float) sumi;
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            const float u = fo[row] + acc * 1.0f;
            float* p = r + (size_t) row;
            const float r0v = p[0], r1v = p[n_embd], r2v = p[2 * n_embd];
            p[0] = mix[0] * r0v + mix[1] * r1v + mix[2] * r2v + wmix[0] * u;
            p[n_embd] = mix[3] * r0v + mix[4] * r1v + mix[5] * r2v + wmix[1] * u;
            p[2 * n_embd] = mix[6] * r0v + mix[7] * r1v + mix[8] * r2v + wmix[2] * u;
        }
    }
}

}  // namespace

void gdp_conv3_silu_decode(const float* q_in, const float* k_in, const float* v_in, float* q_state, float* k_state,
                           float* v_state, const float* q_w, const float* k_w, const float* v_w, float* q_out,
                           float* k_out, float* v_out, int q_channels, int k_channels, int v_channels, void* stream) {
    const int total = q_channels + k_channels + v_channels;
    if (total <= 0) return;
    gdp_conv3_silu_kernel<<<(total + 255) / 256, 256, 0, (cudaStream_t) stream>>>(
        q_in, k_in, v_in, q_state, k_state, v_state, q_w, k_w, v_w, q_out, k_out, v_out, q_channels, k_channels,
        v_channels);
    check_launch("gdp_conv3_silu_decode");
}

void l2_norm_qk_decode(float* q, float* k, int q_rows, int k_rows, int width, float eps, float q_scale, float k_scale,
                       void* stream) {
    if (q_rows + k_rows <= 0) return;
    l2_norm_qk_kernel<<<q_rows + k_rows, 128, 0, (cudaStream_t) stream>>>(q, k, q_rows, width, eps, q_scale, k_scale);
    check_launch("l2_norm_qk_decode");
}

void gdp_gate_norm_q8(const float* o, const float* gate, const float* ssm_norm, float* y, void* y_q8, int rows,
                      int heads, int v_dim, float eps, void* stream) {
    if (rows <= 0 || heads <= 0) return;
    dim3 grid((unsigned) rows, (unsigned) heads);
    gdp_gate_norm_q8_kernel<<<grid, 128, (size_t) v_dim * sizeof(float), (cudaStream_t) stream>>>(
        o, gate, ssm_norm, y, y_q8, rows, heads, v_dim, eps);
    check_launch("gdp_gate_norm_q8");
}

void sqrelu_q8_1(const float* x, void* x_q8, int n, float limit, void* stream) {
    if (n <= 0) return;
    sqrelu_q8_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(x, x_q8, n, limit);
    check_launch("sqrelu_q8_1");
}

void decode_moe_combine_norm_q8(const float* gpu_out, const float* weights, int nc, const float* cpu_out,
                                const float* norm_w, void* out_q8, int latent, float eps, void* stream) {
    if (latent <= 0) return;
    DecodeMoeWeights w{};
    if (nc > 16) throw std::runtime_error("nemochonk decode_moe_combine_norm_q8: more than 16 experts");
    for (int j = 0; j < nc; ++j) w.w[j] = weights[j];
    decode_moe_combine_norm_q8_kernel<<<1, 256, (size_t) latent * sizeof(float), (cudaStream_t) stream>>>(
        gpu_out, w, nc, cpu_out, norm_w, out_q8, latent, eps);
    check_launch("decode_moe_combine_norm_q8");
}

void decode_moe_combine_norm(const float* gpu_out, const float* weights, int nc, const float* cpu_out,
                             const float* norm_w, float* out, int latent, float eps, void* stream) {
    if (latent <= 0) return;
    DecodeMoeWeights w{};
    if (nc > 16) throw std::runtime_error("nemochonk decode_moe_combine_norm: more than 16 experts");
    for (int j = 0; j < nc; ++j) w.w[j] = weights[j];
    decode_moe_combine_norm_f32_kernel<<<1, 256, (size_t) latent * sizeof(float), (cudaStream_t) stream>>>(
        gpu_out, w, nc, cpu_out, norm_w, out, latent, eps);
    check_launch("decode_moe_combine_norm");
}

bool decode_moe_combine_latent_hc3(const float* gpu_out, const float* weights, int nc, const float* cpu_out,
                                   const float* norm_w, const void* latent_up_w, float* r, const float* fo,
                                   const float* mix, const float* wmix, void* q8_scratch, int n_embd, int latent,
                                   float eps, void* stream) {
    (void) q8_scratch;
    if (n_embd <= 0 || latent <= 0 || latent > 1024 || (latent % 32) != 0 || (n_embd % 32) != 0 || nc > 16)
        return false;
    if (!gpu_out || !weights || !norm_w || !latent_up_w || !r || !fo || !mix || !wmix) return false;
    DecodeMoeWeights w{};
    for (int j = 0; j < nc; ++j) w.w[j] = weights[j];
    const int blocks = std::min(64, std::max(1, n_embd / 32));
    decode_moe_combine_latent_hc3_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(
        gpu_out, w, nc, cpu_out, norm_w, (const DecQ80Block*) latent_up_w, r, fo, mix, wmix, n_embd, latent, eps);
    check_launch("decode_moe_combine_latent_hc3");
    return true;
}

bool decode_router_latent(const void* gate_f32, const void* latent_q8, const float* shortcut,
                          const void* shortcut_q8, float* out, int n_embd, int n_expert, int latent, void* stream) {
    if (!gate_f32 || !latent_q8 || !shortcut || !shortcut_q8 || !out || n_embd <= 0 || (n_embd % 32) != 0 ||
        n_expert <= 0 || latent <= 0)
        return false;
    const int blocks = n_expert + latent;
    decode_router_latent_kernel<<<blocks, 128, 0, (cudaStream_t) stream>>>(
        (const float*) gate_f32, (const DecQ80Block*) latent_q8, shortcut, (const DecQ81Block*) shortcut_q8, out,
        n_embd, n_expert, latent);
    check_launch("decode_router_latent");
    return true;
}

void store_f16_3_decode(const float* k, const float* v, const float* idx_k, uint16_t* k_cache, uint16_t* v_cache,
                        uint16_t* idx_keys, int kv_dim, int idx_dim, int64_t pos, void* stream) {
    const int total = 2 * kv_dim + idx_dim;
    if (total <= 0) return;
    store_f16_3_kernel<<<(total + 255) / 256, 256, 0, (cudaStream_t) stream>>>(k, v, idx_k, k_cache, v_cache,
                                                                              idx_keys, kv_dim, idx_dim,
                                                                              (long long) pos);
    check_launch("store_f16_3_decode");
}

void layer_norm_q8_decode(const float* x, const float* w, const float* b, float* y, void* y_q8, int n, float eps,
                          void* stream) {
    if (n <= 0) return;
    layer_norm_q8_decode_kernel<<<1, 128, (size_t) n * sizeof(float), (cudaStream_t) stream>>>(x, w, b, y, y_q8, n, eps);
    check_launch("layer_norm_q8_decode");
}

void hc3_pre_norm(const float* r, const float* wa, const float* attn_norm, const float* wm, const float* moe_norm,
                  float* xn, float* shortcut, void* xq, int n_embd, int rows, float eps, void* stream,
                  void* xq_short) {
    if (rows <= 0) return;
    const int threads = sum_threads_n(n_embd);
    if (shortcut && wm) {
        hc3_pre_norm_kernel<true><<<rows, threads, 0, (cudaStream_t) stream>>>(r, wa, attn_norm, wm, moe_norm, xn,
                                                                              shortcut, xq, xq_short, n_embd, rows,
                                                                              eps);
    } else {
        hc3_pre_norm_kernel<false><<<rows, threads, 0, (cudaStream_t) stream>>>(r, wa, attn_norm, nullptr, nullptr,
                                                                               xn, nullptr, xq, nullptr, n_embd, rows,
                                                                               eps);
    }
    check_launch("hc3_pre_norm");
}

void hc3_write_ffn_norm(float* r, const float* mix, const float* w, const float* update, const float* w_ffn_read,
                        const float* ffn_norm, float* xn, void* xq, int n_embd, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    hc3_write_ffn_norm_kernel<<<rows, sum_threads_n(n_embd), 0, (cudaStream_t) stream>>>(
        r, mix, w, update, w_ffn_read, ffn_norm, xn, xq, n_embd, rows, eps);
    check_launch("hc3_write_ffn_norm");
}

void hc3_head_norm(const float* r, const float* w_head_read, const float* out_norm, float* h, int n_embd, int rows,
                   float eps, void* stream) {
    if (rows <= 0) return;
    hc3_head_norm_kernel<<<rows, sum_threads_n(n_embd), 0, (cudaStream_t) stream>>>(r, w_head_read, out_norm, h,
                                                                                   n_embd, rows, eps);
    check_launch("hc3_head_norm");
}

void hc3_sum(const float* r, const float* w, float* cur, int n_embd, int rows, void* stream) {
    if (rows <= 0) return;
    dim3 grid((n_embd + 255) / 256, (unsigned) rows);
    hc3_sum_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(r, w, cur, n_embd, rows);
    check_launch("hc3_sum");
}

void hc3_write(float* r, const float* mix, const float* w, const float* update, int n_embd, int rows, void* stream,
               const float* extra) {
    if (rows <= 0) return;
    dim3 grid((n_embd + 255) / 256, (unsigned) rows);
    hc3_write_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(r, mix, w, update, extra, n_embd, rows);
    check_launch("hc3_write");
}

void sqrelu_clamp(const float* x, float* y, int n, float limit, void* stream) {
    if (n <= 0) return;
    sqrelu_clamp_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(x, y, n, limit);
    check_launch("sqrelu_clamp");
}

void l2_norm_rows(float* x, int rows, int width, float eps, float extra_scale, void* stream) {
    if (rows <= 0) return;
    l2_norm_rows_kernel<<<rows, 128, 0, (cudaStream_t) stream>>>(x, width, eps, extra_scale);
    check_launch("l2_norm_rows");
}

void gdp_recurrence(const float* q_norm, const float* k_norm, const float* v_conv, const float* alpha,
                    const float* beta, const float* dt_bias, const float* ssm_a, float* state, float* out,
                    int rows, int heads, int dim, int v_dim, int r, float eps, void* stream) {
    (void) eps;
    const int nw = 8;
    const int cols_per_head = (v_dim + nw * 2 - 1) / (nw * 2);
    const unsigned blocks = (unsigned) (heads * cols_per_head);
    const size_t sh = (size_t) 2 * (size_t) dim * sizeof(float);
    if (dim == 32) gdp_recurrence_kernel<1><<<blocks, 256, sh, (cudaStream_t) stream>>>(q_norm, k_norm, v_conv, alpha, beta, dt_bias, ssm_a, state, out, rows, heads, dim, v_dim, r);
    else if (dim == 64) gdp_recurrence_kernel<2><<<blocks, 256, sh, (cudaStream_t) stream>>>(q_norm, k_norm, v_conv, alpha, beta, dt_bias, ssm_a, state, out, rows, heads, dim, v_dim, r);
    else if (dim == 128) gdp_recurrence_kernel<4><<<blocks, 256, sh, (cudaStream_t) stream>>>(q_norm, k_norm, v_conv, alpha, beta, dt_bias, ssm_a, state, out, rows, heads, dim, v_dim, r);
    else if (dim == 256) gdp_recurrence_kernel<8><<<blocks, 256, sh, (cudaStream_t) stream>>>(q_norm, k_norm, v_conv, alpha, beta, dt_bias, ssm_a, state, out, rows, heads, dim, v_dim, r);
    else throw std::runtime_error("nemochonk gdp_recurrence: unsupported state dim " + std::to_string(dim));
    check_launch("gdp_recurrence");
}

void idx_score_f16(const float* q, const float* w, const uint16_t* keys, float* score, int score_stride, int dim,
                   int n_head, int64_t pos, int rows, float wscale, void* stream) {
    if (rows <= 0) return;
    const long long n_pool = pos + rows;
    if (n_pool <= 0) return;
    const unsigned blocks = (unsigned) ((n_pool + 255) / 256);
    const dim3 grid(blocks, (unsigned) rows);
    idx_score_f16_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(q, w, keys, score, score_stride, dim, n_head,
                                                                  (long long) pos, rows, wscale);
    check_launch("idx_score_f16");
}

void idx_score4(const float* q, const float* w, const uint16_t* keys, float* score, int score_stride, int rows,
                int64_t pos, float wscale, void* stream) {
    if (rows <= 0) return;
    const long long n_pool = pos + rows;
    if (n_pool <= 0) return;
    const cudaStream_t s = (cudaStream_t) stream;
    if (rows == 1) {
        const unsigned blocks = (unsigned) ((n_pool + kIdxTile - 1) / kIdxTile);
        idx_score4_decode_kernel<<<blocks, 256, 0, s>>>(q, w, keys, score, (long long) pos, wscale);
        check_launch("idx_score4 decode");
        return;
    }
    int warps = rows < 16 ? rows : 16;
    const dim3 grid((unsigned) ((n_pool + kIdxTile - 1) / kIdxTile), (unsigned) ((rows + warps - 1) / warps));
    idx_score4_prompt_kernel<<<grid, (unsigned) warps * 32, 0, s>>>(q, w, keys, score, score_stride, rows,
                                                                   (long long) pos, wscale);
    check_launch("idx_score4 prompt");
}

void i8_quantize_q8(const float* x, const int32_t* ids, long long ld, int rows, int K, void* xq, void* stream) {
    if (rows <= 0) return;
    uint8_t* q = (uint8_t*) xq;
    float* d = (float*) (q + (size_t) rows * (size_t) K);
    const unsigned gx = (unsigned) (rows < 32768 ? rows : 32768);
    const dim3 grid(gx, (unsigned) ((rows + (int) gx - 1) / (int) gx));
    i8_quantize_q8_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(x, ids, ld, rows, K, q, d);
    check_launch("i8_quantize_q8");
}

void sqrelu_i8_quantize_q8(const float* x, int rows, int K, void* xq, float limit, void* stream) {
    if (rows <= 0) return;
    uint8_t* q = (uint8_t*) xq;
    float* d = (float*) (q + (size_t) rows * (size_t) K);
    const unsigned gx = (unsigned) (rows < 32768 ? rows : 32768);
    const dim3 grid(gx, (unsigned) ((rows + (int) gx - 1) / (int) gx));
    sqrelu_i8_quantize_q8_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(x, rows, K, q, d, limit);
    check_launch("sqrelu_i8_quantize_q8");
}

void gqa_reduce(const float* delta, const int32_t* tok_off, const int32_t* idx, const float* w, int n_tokens,
                int latent, float* out, void* stream) {
    if (n_tokens <= 0) return;
    gqa_reduce_kernel<<<(unsigned) n_tokens, 256, 0, (cudaStream_t) stream>>>(delta, tok_off, idx, w, n_tokens,
                                                                             latent, out);
    check_launch("gqa_reduce");
}

void gdp_gate_norm(const float* o, const float* gate, const float* ssm_norm, float* y, int rows, int heads,
                   int v_dim, float eps, void* stream) {
    if (rows <= 0) return;
    dim3 grid((unsigned) rows, (unsigned) heads);
    gdp_gate_norm_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(o, gate, ssm_norm, y, rows, heads, v_dim, eps);
    check_launch("gdp_gate_norm");
}

void attend(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, const int32_t* sel, int sel_stride,
            int top_k, int dense_rows, int64_t pos, int rows, int n_head, int head_dim, float scale, float* out,
            float* partial, void* stream) {
    if (rows <= 0) return;
    if (head_dim > 256) throw std::runtime_error("nemochonk attend: head_dim over 256");
    const cudaStream_t s = (cudaStream_t) stream;
    const long long at = (long long) pos;
    static const bool split_on = [] {
        const char* v = std::getenv("STRATA_NEMO_ATTN_SPLIT");
        return !(v && v[0] == '0');
    }();
    if (rows == 1 && head_dim == 256 && partial != nullptr && split_on) {
        const bool dense = dense_rows > 0;
        const int n_keys = dense ? (int) (pos + 1) : top_k;
        const int splits = std::max(1, std::min(kAttSplits, (n_keys + 63) / 64));
        const int per = (n_keys + splits - 1) / splits;
        float* pm = partial;
        float* pl = pm + (size_t) n_head * splits;
        float* pacc = pl + (size_t) n_head * splits;
        dim3 grid((unsigned) splits, (unsigned) n_head);
        attend_split_kernel<<<grid, kWarp, 0, s>>>(q, k_cache, v_cache, sel, n_keys, dense ? 1 : 0, at, n_head, scale,
                                                   splits, per, pm, pl, pacc);
        check_launch("attend split");
        attend_split_combine_kernel<<<(unsigned) n_head, 256, 0, s>>>(pm, pl, pacc, n_head, splits, head_dim, out);
        check_launch("attend combine");
        return;
    }
    dim3 grid((unsigned) rows, (unsigned) n_head);
    if (head_dim == 256) {
        if (dense_rows >= rows)
            attend_kernel_dense<<<grid, kWarp, 0, s>>>(q, k_cache, v_cache, sel, sel_stride, top_k, at, rows, n_head,
                                                       head_dim, scale, out);
        else if (dense_rows == 0)
            attend_kernel_sparse<<<grid, kWarp, 0, s>>>(q, k_cache, v_cache, sel, sel_stride, top_k, at, rows, n_head,
                                                        head_dim, scale, out);
        else {
            // Mixed dense/sparse rows: dispatch each row subset separately.
            if (dense_rows > 0) {
                dim3 gd((unsigned) dense_rows, (unsigned) n_head);
                attend_kernel_dense<<<gd, kWarp, 0, s>>>(q, k_cache, v_cache, sel, sel_stride, top_k, at, dense_rows,
                                                         n_head, head_dim, scale, out);
            }
            const int sparse_rows = rows - dense_rows;
            if (sparse_rows > 0) {
                dim3 gs((unsigned) sparse_rows, (unsigned) n_head);
                attend_kernel_sparse<<<gs, kWarp, 0, s>>>(
                    q + (size_t) dense_rows * (size_t) n_head * (size_t) head_dim, k_cache, v_cache,
                    sel + (size_t) dense_rows * (size_t) sel_stride, sel_stride, top_k, at + dense_rows, sparse_rows,
                    n_head, head_dim, scale, out + (size_t) dense_rows * (size_t) n_head * (size_t) head_dim);
            }
        }
    } else {
        attend_kernel_generic<<<grid, kWarp, 0, s>>>(q, k_cache, v_cache, sel, sel_stride, top_k, dense_rows, at,
                                                     rows, n_head, head_dim, scale, out);
    }
    check_launch("attend");
}

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
namespace {

struct NemoQ81 {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(NemoQ81) == 36);

__device__ __forceinline__ float nemo_wsum32_dpp(float v) {
#define NEMO_DPP6(val, c) __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(val), c, 0xf, 0xf, false))
    v += NEMO_DPP6(v, 0x161);
    v += NEMO_DPP6(v, 0x162);
    v += NEMO_DPP6(v, 0x164);
    v += NEMO_DPP6(v, 0x168);
    v += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
#undef NEMO_DPP6
    return v;
}

__device__ __forceinline__ int nemo_dot4_s8(int w, int a, int acc) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, w, true, a, acc, false);
#else
    return __builtin_amdgcn_sdot4(w, a, acc, false);
#endif
}

struct Q6kManyDev {
    const uint8_t* w[6];
    float* y[6];
    int first[7];
    int count;
};

__global__ void __launch_bounds__(256) decode_q6k_many_kernel(Q6kManyDev m, const NemoQ81* __restrict__ x, int n_in) {
    const int lane = threadIdx.x & 31;
    const int g = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (g >= m.first[m.count]) return;
    int mi = 0;
#pragma unroll
    for (int k = 1; k < 6; ++k)
        if (k < m.count && g >= m.first[k]) mi = k;
    const int row = g - m.first[mi];
    const uint8_t* w = m.w[mi];
    float* y = m.y[mi];
    constexpr int QK = 256;
    constexpr int BB_Q6K = 210;
    const int nsb = n_in / QK;
    const int n = lane >> 4, qd = (lane >> 2) & 3, l = (lane & 3) * 8;
    const int ql_off = n * 64 + (qd & 1) * 32 + l;
    const int qh_off = 128 + n * 32 + l;
    const int sc_off = 192 + n * 8 + (l >> 4) + 2 * qd;
    const int xb = n * 4 + qd, xi = l >> 2;
    const int hs = 2 * qd, ns = (qd >= 2) ? 4 : 0;
    float acc = 0.0f;
    const uint8_t* wr = w + (size_t) row * nsb * BB_Q6K;
#pragma unroll 4
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = wr + (size_t) sb * BB_Q6K;
        const uint32_t l0 = *reinterpret_cast<const uint32_t*>(b + ql_off);
        const uint32_t l1 = *reinterpret_cast<const uint32_t*>(b + ql_off + 4);
        const uint32_t h0 = *reinterpret_cast<const uint32_t*>(b + qh_off);
        const uint32_t h1 = *reinterpret_cast<const uint32_t*>(b + qh_off + 4);
        const int sc = (int) (int8_t) b[sc_off];
        const float d = __half2float(*reinterpret_cast<const __half*>(b + 208));
        const uint32_t lo0 = (l0 >> ns) & 0x0f0f0f0fu, lo1 = (l1 >> ns) & 0x0f0f0f0fu;
        const uint32_t hi0 = ((h0 >> hs) & 0x03030303u) << 4, hi1 = ((h1 >> hs) & 0x03030303u) << 4;
        const int w0 = (int) ((((lo0 | hi0) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        const int w1 = (int) ((((lo1 | hi1) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        const float ds = d * (float) sc;
        const NemoQ81* xb8 = x + sb * 8 + xb;
        const int* q = reinterpret_cast<const int*>(xb8->qs) + xi;
        int s = nemo_dot4_s8(w0, q[0], 0);
        s = nemo_dot4_s8(w1, q[1], s);
        acc = fmaf(ds * __low2float(xb8->ds), (float) s, acc);
    }
    const float v = nemo_wsum32_dpp(acc);
    if (lane == 0) y[row] = v;
}

__device__ __forceinline__ float nemo_wsum16_dpp(float v) {
#define NEMO_DPP16(val, c) __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(val), c, 0xf, 0xf, false))
    v += NEMO_DPP16(v, 0x161);
    v += NEMO_DPP16(v, 0x162);
    v += NEMO_DPP16(v, 0x164);
    v += NEMO_DPP16(v, 0x168);
#undef NEMO_DPP16
    return v;
}

__device__ __forceinline__ int nemo_q6k_pack4(uint32_t lo, uint32_t hi) {
    return (int) ((((lo | hi) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
}

__device__ __forceinline__ uint32_t nemo_ld32u(const uint8_t* p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

__device__ __forceinline__ uint64_t nemo_ld64u(const uint8_t* p) {
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
}

__device__ __forceinline__ float nemo_q6k_row_acc(const uint8_t* __restrict__ wr, const NemoQ81* __restrict__ sx,
                                                  int nsb, int tid16) {
    constexpr int BB_Q6K = 210;
    const int n = tid16 >> 3;
    const int l = (tid16 & 7) * 4;
    const int ql_a_off = n * 64 + l;
    const int ql_b_off = ql_a_off + 32;
    const int qh_off = 128 + n * 32 + l;
    const int sc_shift = (l >> 4) * 8;
    const int xi = l >> 2;
    const int xb_base = n * 4;
    float acc = 0.0f;
#pragma unroll 4
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = wr + (size_t) sb * BB_Q6K;
        const uint32_t qla = nemo_ld32u(b + ql_a_off);
        const uint32_t qlb = nemo_ld32u(b + ql_b_off);
        const uint32_t qhv = nemo_ld32u(b + qh_off);
        const uint64_t sc64 = nemo_ld64u(b + 192 + n * 8) >> sc_shift;
        const float d = __half2float(*reinterpret_cast<const __half*>(b + 208));
        const int sc0 = (int) (int8_t) (sc64 & 0xffu);
        const int sc1 = (int) (int8_t) ((sc64 >> 16) & 0xffu);
        const int sc2 = (int) (int8_t) ((sc64 >> 32) & 0xffu);
        const int sc3 = (int) (int8_t) ((sc64 >> 48) & 0xffu);
        const int w0 = nemo_q6k_pack4(qla & 0x0f0f0f0fu, (qhv & 0x03030303u) << 4);
        const int w1 = nemo_q6k_pack4(qlb & 0x0f0f0f0fu, ((qhv >> 2) & 0x03030303u) << 4);
        const int w2 = nemo_q6k_pack4((qla >> 4) & 0x0f0f0f0fu, ((qhv >> 4) & 0x03030303u) << 4);
        const int w3 = nemo_q6k_pack4((qlb >> 4) & 0x0f0f0f0fu, ((qhv >> 6) & 0x03030303u) << 4);
        const NemoQ81* xb0 = sx + sb * 8 + xb_base;
        const int q0 = reinterpret_cast<const int*>(xb0[0].qs)[xi];
        const int q1 = reinterpret_cast<const int*>(xb0[1].qs)[xi];
        const int q2 = reinterpret_cast<const int*>(xb0[2].qs)[xi];
        const int q3 = reinterpret_cast<const int*>(xb0[3].qs)[xi];
        const int s0 = nemo_dot4_s8(w0, q0, 0);
        const int s1 = nemo_dot4_s8(w1, q1, 0);
        const int s2 = nemo_dot4_s8(w2, q2, 0);
        const int s3 = nemo_dot4_s8(w3, q3, 0);
        float sb_acc = (float) (sc0 * s0) * __low2float(xb0[0].ds);
        sb_acc = fmaf((float) (sc1 * s1), __low2float(xb0[1].ds), sb_acc);
        sb_acc = fmaf((float) (sc2 * s2), __low2float(xb0[2].ds), sb_acc);
        sb_acc = fmaf((float) (sc3 * s3), __low2float(xb0[3].ds), sb_acc);
        acc = fmaf(d, sb_acc, acc);
    }
    return acc;
}

__device__ __forceinline__ void nemo_q5k_sc_min(int is, const uint8_t* s, int& sc, int& mn) {
    if (is < 4) {
        sc = (int) (s[is] & 63u);
        mn = (int) (s[is + 4] & 63u);
    } else {
        sc = (int) ((s[is + 4] & 0xFu) | ((s[is - 4] >> 6) << 4));
        mn = (int) ((s[is + 4] >> 4) | ((s[is] >> 6) << 4));
    }
}

__device__ __forceinline__ float nemo_q5k_row_acc(const uint8_t* __restrict__ wr, const NemoQ81* __restrict__ sx,
                                                  int nsb, int tid16) {
    constexpr int BB_Q5K = 176;
    const int g4 = tid16 >> 2;
    const int l4 = (tid16 & 3) * 8;
    const int is0 = 2 * g4;
    const int is1 = is0 + 1;
    const int sh0 = 2 * g4;
    const int sh1 = sh0 + 1;
    const int xi = l4 >> 2;
    float acc = 0.0f;
#pragma unroll 4
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = wr + (size_t) sb * BB_Q5K;
        const __half2 dm = *reinterpret_cast<const __half2*>(b);
        const float d = __low2float(dm);
        const float dmin = __high2float(dm);
        int sc0, m0, sc1, m1;
        nemo_q5k_sc_min(is0, b + 4, sc0, m0);
        nemo_q5k_sc_min(is1, b + 4, sc1, m1);
        const uint32_t ql0 = nemo_ld32u(b + 48 + g4 * 32 + l4);
        const uint32_t ql1 = nemo_ld32u(b + 48 + g4 * 32 + l4 + 4);
        const uint32_t qh0 = nemo_ld32u(b + 16 + l4);
        const uint32_t qh1 = nemo_ld32u(b + 16 + l4 + 4);
        const int w0_lo = (int) ((ql0 & 0x0f0f0f0fu) | (((qh0 >> sh0) & 0x01010101u) << 4));
        const int w1_lo = (int) ((ql1 & 0x0f0f0f0fu) | (((qh1 >> sh0) & 0x01010101u) << 4));
        const int w0_hi = (int) (((ql0 >> 4) & 0x0f0f0f0fu) | (((qh0 >> sh1) & 0x01010101u) << 4));
        const int w1_hi = (int) (((ql1 >> 4) & 0x0f0f0f0fu) | (((qh1 >> sh1) & 0x01010101u) << 4));
        const NemoQ81* xlo = sx + sb * 8 + is0;
        const NemoQ81* xhi = sx + sb * 8 + is1;
        const int* qlo = reinterpret_cast<const int*>(xlo->qs) + xi;
        const int* qhi = reinterpret_cast<const int*>(xhi->qs) + xi;
        const int slo = nemo_dot4_s8(w1_lo, qlo[1], nemo_dot4_s8(w0_lo, qlo[0], 0));
        const int shi = nemo_dot4_s8(w1_hi, qhi[1], nemo_dot4_s8(w0_hi, qhi[0], 0));
        float sb_acc = (float) (sc0 * slo) * __low2float(xlo->ds);
        sb_acc = fmaf((float) (sc1 * shi), __low2float(xhi->ds), sb_acc);
        acc = fmaf(d, sb_acc, acc);
        if (l4 == 0) {
            const float m_acc = fmaf((float) m0, __high2float(xlo->ds), (float) m1 * __high2float(xhi->ds));
            acc = fmaf(-dmin, m_acc, acc);
        }
    }
    return acc;
}

__device__ __forceinline__ float nemo_q80_row_acc(const uint8_t* __restrict__ wr, const NemoQ81* __restrict__ sx,
                                                  int nb, int tid16) {
    constexpr int BB_Q80 = 34;
    float acc = 0.0f;
    for (int blk = tid16; blk < nb; blk += 16) {
        const uint8_t* b = wr + (size_t) blk * BB_Q80;
        const float d = __half2float(*reinterpret_cast<const __half*>(b));
        const int* q = reinterpret_cast<const int*>(sx[blk].qs);
        int s = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int w = (int) nemo_ld32u(b + 2 + i * 4);
            s = nemo_dot4_s8(w, q[i], s);
        }
        acc = fmaf(d * __low2float(sx[blk].ds), (float) s, acc);
    }
    return acc;
}

__device__ __forceinline__ float nemo_bf16_row_acc(const uint8_t* __restrict__ wr, const float* __restrict__ xf,
                                                   int n_in, int tid16) {
    const uint16_t* wp = reinterpret_cast<const uint16_t*>(wr);
    float acc = 0.0f;
    for (int i = tid16 * 4; i < n_in; i += 64) {
        const uint64_t raw = nemo_ld64u(reinterpret_cast<const uint8_t*>(wp + i));
        const float4 xv = *reinterpret_cast<const float4*>(xf + i);
        const float w0 = __uint_as_float((uint32_t) (raw & 0xffffu) << 16);
        const float w1 = __uint_as_float((uint32_t) ((raw >> 16) & 0xffffu) << 16);
        const float w2 = __uint_as_float((uint32_t) ((raw >> 32) & 0xffffu) << 16);
        const float w3 = __uint_as_float((uint32_t) ((raw >> 48) & 0xffffu) << 16);
        acc = fmaf(w0, xv.x, acc);
        acc = fmaf(w1, xv.y, acc);
        acc = fmaf(w2, xv.z, acc);
        acc = fmaf(w3, xv.w, acc);
    }
    return acc;
}

// 16 lanes/row (2 rows/wave32, 4 waves = 8 rows/block) + LDS-cached Q8_1 input x:
// reads every byte of Q6_K ql (128 B) and qh (64 B) ONCE with zero redundant loads across lanes.
__global__ void __launch_bounds__(128) decode_q6k_many_v2_kernel(Q6kManyDev m, const NemoQ81* __restrict__ x, int n_in) {
    __shared__ NemoQ81 sx[128];
    const int tid = threadIdx.x;
    const int nb = n_in >> 5;
    if (tid < nb) sx[tid] = x[tid];
    __syncthreads();

    const int sub = tid >> 4;
    const int tid16 = tid & 15;
    const int g = blockIdx.x * 8 + sub;
    if (g >= m.first[m.count]) return;
    int mi = 0;
#pragma unroll
    for (int k = 1; k < 6; ++k)
        if (k < m.count && g >= m.first[k]) mi = k;
    const int row = g - m.first[mi];
    const int nsb = n_in >> 8;
    const uint8_t* wr = m.w[mi] + (size_t) row * (size_t) nsb * 210u;
    const float v = nemo_wsum16_dpp(nemo_q6k_row_acc(wr, sx, nsb, tid16));
    if (tid16 == 0) m.y[mi][row] = v;
}

struct MixedManyDev {
    const uint8_t* w[6];
    float* y[6];
    int first[7];
    int type[6];
    int count;
};

__global__ void __launch_bounds__(128)
    decode_mixed_many_kernel(MixedManyDev m, const NemoQ81* __restrict__ x, const float* __restrict__ xf, int n_in) {
    __shared__ NemoQ81 sx[128];
    const int tid = threadIdx.x;
    const int nb = n_in >> 5;
    if (tid < nb) sx[tid] = x[tid];
    __syncthreads();

    const int sub = tid >> 4;
    const int tid16 = tid & 15;
    const int g = blockIdx.x * 8 + sub;
    if (g >= m.first[m.count]) return;
    int mi = 0;
#pragma unroll
    for (int k = 1; k < 6; ++k)
        if (k < m.count && g >= m.first[k]) mi = k;
    const int row = g - m.first[mi];
    const int ty = m.type[mi];
    float acc = 0.0f;
    if (ty == 14) {
        const int nsb = n_in >> 8;
        acc = nemo_q6k_row_acc(m.w[mi] + (size_t) row * (size_t) nsb * 210u, sx, nsb, tid16);
    } else if (ty == 13) {
        const int nsb = n_in >> 8;
        acc = nemo_q5k_row_acc(m.w[mi] + (size_t) row * (size_t) nsb * 176u, sx, nsb, tid16);
    } else if (ty == 8) {
        acc = nemo_q80_row_acc(m.w[mi] + (size_t) row * (size_t) nb * 34u, sx, nb, tid16);
    } else if (ty == 30) {
        acc = nemo_bf16_row_acc(m.w[mi] + (size_t) row * (size_t) n_in * 2u, xf, n_in, tid16);
    }
    const float v = nemo_wsum16_dpp(acc);
    if (tid16 == 0) m.y[mi][row] = v;
}

}  // namespace
#endif

bool decode_q6k_many(const Q6kMany& m, const void* xq, int n_in, void* stream) {
#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
    if (m.count < 1 || m.count > 6 || !xq || n_in <= 0 || (n_in % 256) != 0) return false;
    Q6kManyDev d{};
    d.count = m.count;
    int total = 0;
    for (int i = 0; i < m.count; ++i) {
        if (!m.w[i] || !m.y[i] || m.n_out[i] <= 0) return false;
        d.w[i] = static_cast<const uint8_t*>(m.w[i]);
        d.y[i] = m.y[i];
        d.first[i] = total;
        total += m.n_out[i];
    }
    d.first[m.count] = total;
    const unsigned blocks = (unsigned) ((total + 7) / 8);
    static const bool q6k_v2 = [] {
        const char* v = std::getenv("STRATA_NEMO_Q6K_V2");
        return v == nullptr || v[0] != '0';
    }();
    if (q6k_v2 && n_in <= 4096) {
        decode_q6k_many_v2_kernel<<<blocks, 128, 0, static_cast<cudaStream_t>(stream)>>>(
            d, static_cast<const NemoQ81*>(xq), n_in);
    } else {
        decode_q6k_many_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
            d, static_cast<const NemoQ81*>(xq), n_in);
    }
    check_launch("decode_q6k_many");
    return true;
#else
    (void) m, (void) xq, (void) n_in, (void) stream;
    return false;
#endif
}

bool decode_mixed_many(const MixedMany& m, const void* xq, const float* xf, int n_in, void* stream) {
#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
    if (m.count < 1 || m.count > 6 || !xq || n_in <= 0 || n_in > 4096 || (n_in % 256) != 0) return false;
    MixedManyDev d{};
    d.count = m.count;
    int total = 0;
    for (int i = 0; i < m.count; ++i) {
        const int ty = m.type[i];
        if (!m.w[i] || !m.y[i] || m.n_out[i] <= 0) return false;
        if (ty != 14 && ty != 13 && ty != 8 && ty != 30) return false;
        if (ty == 30 && !xf) return false;
        d.w[i] = static_cast<const uint8_t*>(m.w[i]);
        d.y[i] = m.y[i];
        d.type[i] = ty;
        d.first[i] = total;
        total += m.n_out[i];
    }
    d.first[m.count] = total;
    const unsigned blocks = (unsigned) ((total + 7) / 8);
    decode_mixed_many_kernel<<<blocks, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        d, static_cast<const NemoQ81*>(xq), xf, n_in);
    check_launch("decode_mixed_many");
    return true;
#else
    (void) m, (void) xq, (void) xf, (void) n_in, (void) stream;
    return false;
#endif
}

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
namespace {

__device__ __forceinline__ float nemo_wsum8_dpp(float v) {
#define NEMO_DPP8(val, c) __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(val), c, 0xf, 0xf, false))
    v += NEMO_DPP8(v, 0x161);
    v += NEMO_DPP8(v, 0x162);
    v += NEMO_DPP8(v, 0x164);
#undef NEMO_DPP8
    return v;
}

__device__ __forceinline__ int nemo_neg_by_signbits4(uint32_t g, uint32_t nib) {
    const uint32_t b = __umul24(nib & 0xFu, 0x204081u) & 0x01010101u;
    const uint32_t m = (b << 8) - b;
    return (int) ((g ^ m) + b);
}

struct Iq3SlotsDev {
    const uint8_t* w[16];
    const NemoQ81* x[16];
    float* y[16];
};

// Up-projection (n_in == 768 = 3 superblocks): 8 lanes/row (4 rows/wave32, 16 rows/block) -> 100% wave utilization.
template <int TYPE>
__global__ void __launch_bounds__(128) decode_iq3_up_slots_kernel(Iq3SlotsDev s, int n_out) {
    __shared__ uint32_t s_grid[TYPE == 18 ? 256 : (TYPE == 21 ? 512 : 1)];
    __shared__ uint64_t s_grid2[TYPE == 16 ? 256 : 1];
    __shared__ uint8_t s_ksigns[(TYPE == 16 || TYPE == 18) ? 128 : 1];
    __shared__ NemoQ81 sx[24];
    const int tid = threadIdx.x;
    const int slot = blockIdx.y;
    if constexpr (TYPE == 16) {
        s_grid2[tid] = iq2xxs_grid[tid];
        s_grid2[tid + 128] = iq2xxs_grid[tid + 128];
        s_ksigns[tid] = ksigns_iq2xs[tid];
    } else if constexpr (TYPE == 18) {
        s_grid[tid] = iq3xxs_grid[tid];
        s_grid[tid + 128] = iq3xxs_grid[tid + 128];
        s_ksigns[tid] = ksigns_iq2xs[tid];
    } else {
        for (int i = tid; i < 512; i += 128) s_grid[i] = iq3s_grid[i];
    }
    if (tid < 24) sx[tid] = s.x[slot][tid];
    __syncthreads();

    const int row = blockIdx.x * 16 + (tid >> 3);
    if (row >= n_out) return;
    const int j = tid & 7;
    constexpr int BB = (TYPE == 16) ? 66 : ((TYPE == 18) ? 98 : 110);
    const uint8_t* wr = s.w[slot] + (size_t) row * 3u * BB;
    float acc = 0.0f;
#pragma unroll
    for (int sb = 0; sb < 3; ++sb) {
        const uint8_t* b = wr + (size_t) sb * BB;
        const int* q = reinterpret_cast<const int*>(sx[sb * 8 + j].qs);
        const float d8 = __low2float(sx[sb * 8 + j].ds);
        if constexpr (TYPE == 16) {
            const float d = __half2float(*reinterpret_cast<const __half*>(b)) * 0.125f;
            const uint32_t aux0 = nemo_ld32u(b + 2 + 8 * j);
            const uint32_t aux1 = nemo_ld32u(b + 6 + 8 * j);
            const float sc = d * (float) (1u + 2u * (aux1 >> 28));
            int sumi = 0;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint64_t g = s_grid2[(aux0 >> (8 * l)) & 0xFFu];
                const uint32_t sg = s_ksigns[(aux1 >> (7 * l)) & 127u];
                const int w0 = nemo_neg_by_signbits4((uint32_t) g, sg & 0xFu);
                const int w1 = nemo_neg_by_signbits4((uint32_t) (g >> 32), (sg >> 4) & 0xFu);
                sumi = nemo_dot4_s8(w0, q[2 * l], sumi);
                sumi = nemo_dot4_s8(w1, q[2 * l + 1], sumi);
            }
            acc = fmaf(sc * d8, (float) sumi, acc);
        } else if constexpr (TYPE == 18) {
            const float d = __half2float(*reinterpret_cast<const __half*>(b)) * 0.25f;
            const uint32_t aux32 = nemo_ld32u(b + 66 + 4 * j);
            const float sc = d * (float) (2u * (aux32 >> 28) + 1u);
            const uint8_t* qs = b + 2 + 8 * j;
            int sumi = 0;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t sg = s_ksigns[(aux32 >> (7 * l)) & 127u];
                const int w0 = nemo_neg_by_signbits4(s_grid[qs[2 * l]], sg & 0xFu);
                const int w1 = nemo_neg_by_signbits4(s_grid[qs[2 * l + 1]], (sg >> 4) & 0xFu);
                sumi = nemo_dot4_s8(w0, q[2 * l], sumi);
                sumi = nemo_dot4_s8(w1, q[2 * l + 1], sumi);
            }
            acc = fmaf(sc * d8, (float) sumi, acc);
        } else {
            const float d = __half2float(*reinterpret_cast<const __half*>(b));
            const int sc_i = (b[106 + (j >> 1)] >> (4 * (j & 1))) & 0xFu;
            const float sc = d * (float) (1 + 2 * sc_i);
            const int qh = b[66 + j];
            const uint8_t* qs = b + 2 + 8 * j;
            const uint8_t* sgp = b + 74 + 4 * j;
            int sumi = 0;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t sg = sgp[l];
                const uint32_t g0 = s_grid[qs[2 * l] | ((qh << (8 - 2 * l)) & 0x100)];
                const uint32_t g1 = s_grid[qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 0x100)];
                const int w0 = nemo_neg_by_signbits4(g0, sg & 0xFu);
                const int w1 = nemo_neg_by_signbits4(g1, (sg >> 4) & 0xFu);
                sumi = nemo_dot4_s8(w0, q[2 * l], sumi);
                sumi = nemo_dot4_s8(w1, q[2 * l + 1], sumi);
            }
            acc = fmaf(sc * d8, (float) sumi, acc);
        }
    }
    const float v = nemo_wsum8_dpp(acc);
    if (j == 0) s.y[slot][row] = v;
}

// Down-projection (n_in == 4096 = 16 superblocks): 32 lanes/row (4 rows/block) + LDS grid + LDS x.
template <int TYPE>
__global__ void __launch_bounds__(128) decode_iq3_down_slots_kernel(Iq3SlotsDev s, int n_out) {
    __shared__ uint32_t s_grid[TYPE == 18 ? 256 : (TYPE == 21 ? 512 : 1)];
    __shared__ uint64_t s_grid2[TYPE == 16 ? 256 : 1];
    __shared__ uint8_t s_ksigns[(TYPE == 16 || TYPE == 18) ? 128 : 1];
    __shared__ NemoQ81 sx[128];
    const int tid = threadIdx.x;
    const int slot = blockIdx.y;
    if constexpr (TYPE == 16) {
        s_grid2[tid] = iq2xxs_grid[tid];
        s_grid2[tid + 128] = iq2xxs_grid[tid + 128];
        s_ksigns[tid] = ksigns_iq2xs[tid];
    } else if constexpr (TYPE == 18) {
        s_grid[tid] = iq3xxs_grid[tid];
        s_grid[tid + 128] = iq3xxs_grid[tid + 128];
        s_ksigns[tid] = ksigns_iq2xs[tid];
    } else {
        for (int i = tid; i < 512; i += 128) s_grid[i] = iq3s_grid[i];
    }
    sx[tid] = s.x[slot][tid];
    __syncthreads();

    const int row = blockIdx.x * 4 + (tid >> 5);
    if (row >= n_out) return;
    const int lane = tid & 31;
    const int j = lane >> 2;
    const int l = lane & 3;
    constexpr int BB = (TYPE == 16) ? 66 : ((TYPE == 18) ? 98 : 110);
    const uint8_t* wr = s.w[slot] + (size_t) row * 16u * BB;
    float acc = 0.0f;
#pragma unroll 4
    for (int sb = 0; sb < 16; ++sb) {
        const uint8_t* b = wr + (size_t) sb * BB;
        const int* q = reinterpret_cast<const int*>(sx[sb * 8 + j].qs) + 2 * l;
        const float d8 = __low2float(sx[sb * 8 + j].ds);
        if constexpr (TYPE == 16) {
            const float d = __half2float(*reinterpret_cast<const __half*>(b)) * 0.125f;
            const uint32_t aux0 = nemo_ld32u(b + 2 + 8 * j);
            const uint32_t aux1 = nemo_ld32u(b + 6 + 8 * j);
            const float sc = d * (float) (1u + 2u * (aux1 >> 28));
            const uint64_t g = s_grid2[(aux0 >> (8 * l)) & 0xFFu];
            const uint32_t sg = s_ksigns[(aux1 >> (7 * l)) & 127u];
            const int w0 = nemo_neg_by_signbits4((uint32_t) g, sg & 0xFu);
            const int w1 = nemo_neg_by_signbits4((uint32_t) (g >> 32), (sg >> 4) & 0xFu);
            int sumi = nemo_dot4_s8(w0, q[0], 0);
            sumi = nemo_dot4_s8(w1, q[1], sumi);
            acc = fmaf(sc * d8, (float) sumi, acc);
        } else if constexpr (TYPE == 18) {
            const float d = __half2float(*reinterpret_cast<const __half*>(b)) * 0.25f;
            const uint32_t aux32 = nemo_ld32u(b + 66 + 4 * j);
            const float sc = d * (float) (2u * (aux32 >> 28) + 1u);
            const uint32_t sg = s_ksigns[(aux32 >> (7 * l)) & 127u];
            const uint8_t* qs = b + 2 + 8 * j + 2 * l;
            const int w0 = nemo_neg_by_signbits4(s_grid[qs[0]], sg & 0xFu);
            const int w1 = nemo_neg_by_signbits4(s_grid[qs[1]], (sg >> 4) & 0xFu);
            int sumi = nemo_dot4_s8(w0, q[0], 0);
            sumi = nemo_dot4_s8(w1, q[1], sumi);
            acc = fmaf(sc * d8, (float) sumi, acc);
        } else {
            const float d = __half2float(*reinterpret_cast<const __half*>(b));
            const int sc_i = (b[106 + (j >> 1)] >> (4 * (j & 1))) & 0xFu;
            const float sc = d * (float) (1 + 2 * sc_i);
            const int qh = b[66 + j];
            const uint8_t* qs = b + 2 + 8 * j + 2 * l;
            const uint32_t sg = b[74 + 4 * j + l];
            const uint32_t g0 = s_grid[qs[0] | ((qh << (8 - 2 * l)) & 0x100)];
            const uint32_t g1 = s_grid[qs[1] | ((qh << (7 - 2 * l)) & 0x100)];
            const int w0 = nemo_neg_by_signbits4(g0, sg & 0xFu);
            const int w1 = nemo_neg_by_signbits4(g1, (sg >> 4) & 0xFu);
            int sumi = nemo_dot4_s8(w0, q[0], 0);
            sumi = nemo_dot4_s8(w1, q[1], sumi);
            acc = fmaf(sc * d8, (float) sumi, acc);
        }
    }
    const float v = nemo_wsum32_dpp(acc);
    if (lane == 0) s.y[slot][row] = v;
}

// Down-projection for IQ2_S (type 22, 82 B/superblock, n_in == 4096 = 16 superblocks):
// 32 lanes/row (4 rows/block) + LDS iq2s_grid (8 KB) + LDS x (4.5 KB).
__global__ void __launch_bounds__(128) decode_iq2s_down_slots_kernel(Iq3SlotsDev s, int n_out) {
    __shared__ uint64_t s_grid2[1024];
    __shared__ NemoQ81 sx[128];
    const int tid = threadIdx.x;
    const int slot = blockIdx.y;
#pragma unroll
    for (int i = tid; i < 1024; i += 128) s_grid2[i] = iq2s_grid[i];
    sx[tid] = s.x[slot][tid];
    __syncthreads();

    const int row = blockIdx.x * 4 + (tid >> 5);
    if (row >= n_out) return;
    const int lane = tid & 31;
    const int j = lane >> 2;
    const int l = lane & 3;
    constexpr int BB = 82;
    const uint8_t* wr = s.w[slot] + (size_t) row * 16u * BB;
    float acc = 0.0f;
#pragma unroll 4
    for (int sb = 0; sb < 16; ++sb) {
        const uint8_t* b = wr + (size_t) sb * BB;
        const int* q = reinterpret_cast<const int*>(sx[sb * 8 + j].qs) + 2 * l;
        const float d8 = __low2float(sx[sb * 8 + j].ds);
        const float d = __half2float(*reinterpret_cast<const __half*>(b)) * 0.125f;
        const uint8_t sc_byte = b[74 + j];
        const int sc_i = (l >= 2) ? (sc_byte >> 4) : (sc_byte & 0xFu);
        const float sc = d * (float) (1 + 2 * sc_i);
        const int idx = (int) b[2 + 4 * j + l] | (((int) b[66 + j] << (8 - 2 * l)) & 0x300);
        const uint64_t g = s_grid2[idx];
        const uint32_t sg = b[34 + 4 * j + l];
        const int w0 = nemo_neg_by_signbits4((uint32_t) g, sg & 0xFu);
        const int w1 = nemo_neg_by_signbits4((uint32_t) (g >> 32), (sg >> 4) & 0xFu);
        int sumi = nemo_dot4_s8(w0, q[0], 0);
        sumi = nemo_dot4_s8(w1, q[1], sumi);
        acc = fmaf(sc * d8, (float) sumi, acc);
    }
    const float v = nemo_wsum32_dpp(acc);
    if (lane == 0) s.y[slot][row] = v;
}

}  // namespace
#endif

bool decode_iq3_slots(int ggml_type, const Iq3Slots& s, int n_in, int n_out, void* stream) {
#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
    if ((ggml_type != 16 && ggml_type != 18 && ggml_type != 21 && ggml_type != 22) || s.count < 1 || s.count > 16 ||
        n_out <= 0)
        return false;
    if (n_in != 768 && n_in != 4096) return false;
    if (ggml_type == 22 && n_in != 4096) return false;
    Iq3SlotsDev d{};
    for (int i = 0; i < s.count; ++i) {
        if (!s.w[i] || !s.x[i] || !s.y[i]) return false;
        d.w[i] = static_cast<const uint8_t*>(s.w[i]);
        d.x[i] = static_cast<const NemoQ81*>(s.x[i]);
        d.y[i] = s.y[i];
    }
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (n_in == 768) {
        dim3 grid((unsigned) ((n_out + 15) / 16), (unsigned) s.count);
        if (ggml_type == 16)
            decode_iq3_up_slots_kernel<16><<<grid, 128, 0, st>>>(d, n_out);
        else if (ggml_type == 18)
            decode_iq3_up_slots_kernel<18><<<grid, 128, 0, st>>>(d, n_out);
        else
            decode_iq3_up_slots_kernel<21><<<grid, 128, 0, st>>>(d, n_out);
    } else {
        dim3 grid((unsigned) ((n_out + 3) / 4), (unsigned) s.count);
        if (ggml_type == 16)
            decode_iq3_down_slots_kernel<16><<<grid, 128, 0, st>>>(d, n_out);
        else if (ggml_type == 18)
            decode_iq3_down_slots_kernel<18><<<grid, 128, 0, st>>>(d, n_out);
        else if (ggml_type == 21)
            decode_iq3_down_slots_kernel<21><<<grid, 128, 0, st>>>(d, n_out);
        else
            decode_iq2s_down_slots_kernel<<<grid, 128, 0, st>>>(d, n_out);
    }
    check_launch("decode_iq3_slots");
    return true;
#else
    (void) ggml_type, (void) s, (void) n_in, (void) n_out, (void) stream;
    return false;
#endif
}

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
namespace {

// Grouped up-projection (n_in == 768 = 3 superblocks, 1..4 routes/expert): 8 lanes/row, 16 rows/block.
template <int TYPE>
__global__ void __launch_bounds__(128) decode_iq3_up_grouped_kernel(
    const uint8_t* __restrict__ wbase, const int64_t* __restrict__ at, const NemoQ81* __restrict__ x_tok,
    const int32_t* __restrict__ rtok, const int32_t* __restrict__ bounds, int n_out, float* __restrict__ y_out) {
    const int m = blockIdx.y;
    const int r0 = bounds[m];
    const int cnt = bounds[m + 1] - r0;
    if (cnt <= 0 || cnt > 4) return;
    __shared__ uint32_t s_grid[TYPE == 18 ? 256 : (TYPE == 21 ? 512 : 1)];
    __shared__ uint64_t s_grid2[TYPE == 16 ? 256 : 1];
    __shared__ uint8_t s_ksigns[(TYPE == 16 || TYPE == 18) ? 128 : 1];
    __shared__ NemoQ81 sx[4][24];
    const int tid = threadIdx.x;
    if constexpr (TYPE == 16) {
        s_grid2[tid] = iq2xxs_grid[tid];
        s_grid2[tid + 128] = iq2xxs_grid[tid + 128];
        s_ksigns[tid] = ksigns_iq2xs[tid];
    } else if constexpr (TYPE == 18) {
        s_grid[tid] = iq3xxs_grid[tid];
        s_grid[tid + 128] = iq3xxs_grid[tid + 128];
        s_ksigns[tid] = ksigns_iq2xs[tid];
    } else {
        for (int i = tid; i < 512; i += 128) s_grid[i] = iq3s_grid[i];
    }
    if (tid < 24) {
        for (int k = 0; k < cnt; ++k) sx[k][tid] = x_tok[(size_t) rtok[r0 + k] * 24u + (size_t) tid];
    }
    __syncthreads();

    const int row = blockIdx.x * 16 + (tid >> 3);
    if (row >= n_out) return;
    const int j = tid & 7;
    constexpr int BB = (TYPE == 16) ? 66 : ((TYPE == 18) ? 98 : 110);
    const uint8_t* wr = wbase + at[m] + (size_t) row * 3u * BB;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int sb = 0; sb < 3; ++sb) {
        const uint8_t* b = wr + (size_t) sb * BB;
        int sumi[4] = {0, 0, 0, 0};
        float sc;
        if constexpr (TYPE == 16) {
            const float d = __half2float(*reinterpret_cast<const __half*>(b)) * 0.125f;
            const uint32_t aux0 = nemo_ld32u(b + 2 + 8 * j);
            const uint32_t aux1 = nemo_ld32u(b + 6 + 8 * j);
            sc = d * (float) (1u + 2u * (aux1 >> 28));
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint64_t g = s_grid2[(aux0 >> (8 * l)) & 0xFFu];
                const uint32_t sg = s_ksigns[(aux1 >> (7 * l)) & 127u];
                const int w0 = nemo_neg_by_signbits4((uint32_t) g, sg & 0xFu);
                const int w1 = nemo_neg_by_signbits4((uint32_t) (g >> 32), (sg >> 4) & 0xFu);
                for (int k = 0; k < cnt; ++k) {
                    const int* q = reinterpret_cast<const int*>(sx[k][sb * 8 + j].qs);
                    sumi[k] = nemo_dot4_s8(w0, q[2 * l], sumi[k]);
                    sumi[k] = nemo_dot4_s8(w1, q[2 * l + 1], sumi[k]);
                }
            }
        } else if constexpr (TYPE == 18) {
            const float d = __half2float(*reinterpret_cast<const __half*>(b)) * 0.25f;
            const uint32_t aux32 = nemo_ld32u(b + 66 + 4 * j);
            sc = d * (float) (2u * (aux32 >> 28) + 1u);
            const uint8_t* qs = b + 2 + 8 * j;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t sg = s_ksigns[(aux32 >> (7 * l)) & 127u];
                const int w0 = nemo_neg_by_signbits4(s_grid[qs[2 * l]], sg & 0xFu);
                const int w1 = nemo_neg_by_signbits4(s_grid[qs[2 * l + 1]], (sg >> 4) & 0xFu);
                for (int k = 0; k < cnt; ++k) {
                    const int* q = reinterpret_cast<const int*>(sx[k][sb * 8 + j].qs);
                    sumi[k] = nemo_dot4_s8(w0, q[2 * l], sumi[k]);
                    sumi[k] = nemo_dot4_s8(w1, q[2 * l + 1], sumi[k]);
                }
            }
        } else {
            const float d = __half2float(*reinterpret_cast<const __half*>(b));
            const int sc_i = (b[106 + (j >> 1)] >> (4 * (j & 1))) & 0xFu;
            sc = d * (float) (1 + 2 * sc_i);
            const int qh = b[66 + j];
            const uint8_t* qs = b + 2 + 8 * j;
            const uint8_t* sgp = b + 74 + 4 * j;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t sg = sgp[l];
                const uint32_t g0 = s_grid[qs[2 * l] | ((qh << (8 - 2 * l)) & 0x100)];
                const uint32_t g1 = s_grid[qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 0x100)];
                const int w0 = nemo_neg_by_signbits4(g0, sg & 0xFu);
                const int w1 = nemo_neg_by_signbits4(g1, (sg >> 4) & 0xFu);
                for (int k = 0; k < cnt; ++k) {
                    const int* q = reinterpret_cast<const int*>(sx[k][sb * 8 + j].qs);
                    sumi[k] = nemo_dot4_s8(w0, q[2 * l], sumi[k]);
                    sumi[k] = nemo_dot4_s8(w1, q[2 * l + 1], sumi[k]);
                }
            }
        }
        for (int k = 0; k < cnt; ++k) {
            const float d8 = __low2float(sx[k][sb * 8 + j].ds);
            acc[k] = fmaf(sc * d8, (float) sumi[k], acc[k]);
        }
    }
    for (int k = 0; k < cnt; ++k) {
        const float v = nemo_wsum8_dpp(acc[k]);
        if (j == 0) y_out[(size_t) (r0 + k) * (size_t) n_out + (size_t) row] = v;
    }
}

// Grouped down-projection (n_in == 4096 = 16 superblocks, 1..4 routes/expert): 32 lanes/row, 4 rows/block.
template <int TYPE>
__global__ void __launch_bounds__(128) decode_iq3_down_grouped_kernel(
    const uint8_t* __restrict__ wbase, const int64_t* __restrict__ at, const NemoQ81* __restrict__ x_hid,
    const int32_t* __restrict__ bounds, int n_out, float* __restrict__ y_out) {
    const int m = blockIdx.y;
    const int r0 = bounds[m];
    const int cnt = bounds[m + 1] - r0;
    if (cnt <= 0 || cnt > 4) return;
    __shared__ uint32_t s_grid[TYPE == 18 ? 256 : (TYPE == 21 ? 512 : 1)];
    __shared__ uint64_t s_grid2[TYPE == 22 ? 1024 : (TYPE == 16 ? 256 : 1)];
    __shared__ uint8_t s_ksigns[(TYPE == 16 || TYPE == 18) ? 128 : 1];
    __shared__ NemoQ81 sx[4][128];
    const int tid = threadIdx.x;
    if constexpr (TYPE == 16) {
        s_grid2[tid] = iq2xxs_grid[tid];
        s_grid2[tid + 128] = iq2xxs_grid[tid + 128];
        s_ksigns[tid] = ksigns_iq2xs[tid];
    } else if constexpr (TYPE == 18) {
        s_grid[tid] = iq3xxs_grid[tid];
        s_grid[tid + 128] = iq3xxs_grid[tid + 128];
        s_ksigns[tid] = ksigns_iq2xs[tid];
    } else if constexpr (TYPE == 21) {
        for (int i = tid; i < 512; i += 128) s_grid[i] = iq3s_grid[i];
    } else {
#pragma unroll
        for (int i = tid; i < 1024; i += 128) s_grid2[i] = iq2s_grid[i];
    }
    for (int k = 0; k < cnt; ++k) sx[k][tid] = x_hid[(size_t) (r0 + k) * 128u + (size_t) tid];
    __syncthreads();

    const int row = blockIdx.x * 4 + (tid >> 5);
    if (row >= n_out) return;
    const int lane = tid & 31;
    const int j = lane >> 2;
    const int l = lane & 3;
    constexpr int BB = (TYPE == 16) ? 66 : ((TYPE == 18) ? 98 : (TYPE == 21 ? 110 : 82));
    const uint8_t* wr = wbase + at[m] + (size_t) row * 16u * BB;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
    for (int sb = 0; sb < 16; ++sb) {
        const uint8_t* b = wr + (size_t) sb * BB;
        int w0, w1;
        float sc;
        if constexpr (TYPE == 16) {
            const float d = __half2float(*reinterpret_cast<const __half*>(b)) * 0.125f;
            const uint32_t aux0 = nemo_ld32u(b + 2 + 8 * j);
            const uint32_t aux1 = nemo_ld32u(b + 6 + 8 * j);
            sc = d * (float) (1u + 2u * (aux1 >> 28));
            const uint64_t g = s_grid2[(aux0 >> (8 * l)) & 0xFFu];
            const uint32_t sg = s_ksigns[(aux1 >> (7 * l)) & 127u];
            w0 = nemo_neg_by_signbits4((uint32_t) g, sg & 0xFu);
            w1 = nemo_neg_by_signbits4((uint32_t) (g >> 32), (sg >> 4) & 0xFu);
        } else if constexpr (TYPE == 18) {
            const float d = __half2float(*reinterpret_cast<const __half*>(b)) * 0.25f;
            const uint32_t aux32 = nemo_ld32u(b + 66 + 4 * j);
            sc = d * (float) (2u * (aux32 >> 28) + 1u);
            const uint32_t sg = s_ksigns[(aux32 >> (7 * l)) & 127u];
            const uint8_t* qs = b + 2 + 8 * j + 2 * l;
            w0 = nemo_neg_by_signbits4(s_grid[qs[0]], sg & 0xFu);
            w1 = nemo_neg_by_signbits4(s_grid[qs[1]], (sg >> 4) & 0xFu);
        } else if constexpr (TYPE == 21) {
            const float d = __half2float(*reinterpret_cast<const __half*>(b));
            const int sc_i = (b[106 + (j >> 1)] >> (4 * (j & 1))) & 0xFu;
            sc = d * (float) (1 + 2 * sc_i);
            const int qh = b[66 + j];
            const uint8_t* qs = b + 2 + 8 * j + 2 * l;
            const uint32_t sg = b[74 + 4 * j + l];
            const uint32_t g0 = s_grid[qs[0] | ((qh << (8 - 2 * l)) & 0x100)];
            const uint32_t g1 = s_grid[qs[1] | ((qh << (7 - 2 * l)) & 0x100)];
            w0 = nemo_neg_by_signbits4(g0, sg & 0xFu);
            w1 = nemo_neg_by_signbits4(g1, (sg >> 4) & 0xFu);
        } else {
            const float d = __half2float(*reinterpret_cast<const __half*>(b)) * 0.125f;
            const uint8_t sc_byte = b[74 + j];
            const int sc_i = (l >= 2) ? (sc_byte >> 4) : (sc_byte & 0xFu);
            sc = d * (float) (1 + 2 * sc_i);
            const int idx = (int) b[2 + 4 * j + l] | (((int) b[66 + j] << (8 - 2 * l)) & 0x300);
            const uint64_t g = s_grid2[idx];
            const uint32_t sg = b[34 + 4 * j + l];
            w0 = nemo_neg_by_signbits4((uint32_t) g, sg & 0xFu);
            w1 = nemo_neg_by_signbits4((uint32_t) (g >> 32), (sg >> 4) & 0xFu);
        }
        for (int k = 0; k < cnt; ++k) {
            const int* q = reinterpret_cast<const int*>(sx[k][sb * 8 + j].qs) + 2 * l;
            const float d8 = __low2float(sx[k][sb * 8 + j].ds);
            int sumi = nemo_dot4_s8(w0, q[0], 0);
            sumi = nemo_dot4_s8(w1, q[1], sumi);
            acc[k] = fmaf(sc * d8, (float) sumi, acc[k]);
        }
    }
    for (int k = 0; k < cnt; ++k) {
        const float v = nemo_wsum32_dpp(acc[k]);
        if (lane == 0) y_out[(size_t) (r0 + k) * (size_t) n_out + (size_t) row] = v;
    }
}

}  // namespace
#endif

bool decode_iq3_up_grouped(int ggml_type, const void* wbase, const int64_t* at, const void* x_tok_q8_1,
                           const int32_t* rtok, const int32_t* bounds, int n_mats, int n_in, int n_out,
                           float* y_out, void* stream) {
#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
    if ((ggml_type != 16 && ggml_type != 18 && ggml_type != 21) || !wbase || !at || !x_tok_q8_1 || !rtok || !bounds ||
        !y_out)
        return false;
    if (n_mats <= 0 || n_in != 768 || n_out <= 0) return false;
    const dim3 grid((unsigned) ((n_out + 15) / 16), (unsigned) n_mats);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (ggml_type == 16)
        decode_iq3_up_grouped_kernel<16><<<grid, 128, 0, st>>>(
            static_cast<const uint8_t*>(wbase), at, static_cast<const NemoQ81*>(x_tok_q8_1), rtok, bounds, n_out,
            y_out);
    else if (ggml_type == 18)
        decode_iq3_up_grouped_kernel<18><<<grid, 128, 0, st>>>(
            static_cast<const uint8_t*>(wbase), at, static_cast<const NemoQ81*>(x_tok_q8_1), rtok, bounds, n_out,
            y_out);
    else
        decode_iq3_up_grouped_kernel<21><<<grid, 128, 0, st>>>(
            static_cast<const uint8_t*>(wbase), at, static_cast<const NemoQ81*>(x_tok_q8_1), rtok, bounds, n_out,
            y_out);
    check_launch("decode_iq3_up_grouped");
    return true;
#else
    (void) ggml_type, (void) wbase, (void) at, (void) x_tok_q8_1, (void) rtok, (void) bounds, (void) n_mats,
        (void) n_in, (void) n_out, (void) y_out, (void) stream;
    return false;
#endif
}

bool decode_iq3_down_grouped(int ggml_type, const void* wbase, const int64_t* at, const void* x_hid_q8_1,
                             const int32_t* bounds, int n_mats, int n_in, int n_out, float* y_out, void* stream) {
#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
    if ((ggml_type != 16 && ggml_type != 18 && ggml_type != 21 && ggml_type != 22) || !wbase || !at || !x_hid_q8_1 ||
        !bounds || !y_out)
        return false;
    if (n_mats <= 0 || n_in != 4096 || n_out <= 0) return false;
    const dim3 grid((unsigned) ((n_out + 3) / 4), (unsigned) n_mats);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (ggml_type == 16)
        decode_iq3_down_grouped_kernel<16><<<grid, 128, 0, st>>>(
            static_cast<const uint8_t*>(wbase), at, static_cast<const NemoQ81*>(x_hid_q8_1), bounds, n_out, y_out);
    else if (ggml_type == 18)
        decode_iq3_down_grouped_kernel<18><<<grid, 128, 0, st>>>(
            static_cast<const uint8_t*>(wbase), at, static_cast<const NemoQ81*>(x_hid_q8_1), bounds, n_out, y_out);
    else if (ggml_type == 21)
        decode_iq3_down_grouped_kernel<21><<<grid, 128, 0, st>>>(
            static_cast<const uint8_t*>(wbase), at, static_cast<const NemoQ81*>(x_hid_q8_1), bounds, n_out, y_out);
    else
        decode_iq3_down_grouped_kernel<22><<<grid, 128, 0, st>>>(
            static_cast<const uint8_t*>(wbase), at, static_cast<const NemoQ81*>(x_hid_q8_1), bounds, n_out, y_out);
    check_launch("decode_iq3_down_grouped");
    return true;
#else
    (void) ggml_type, (void) wbase, (void) at, (void) x_hid_q8_1, (void) bounds, (void) n_mats, (void) n_in,
        (void) n_out, (void) y_out, (void) stream;
    return false;
#endif
}

}  // namespace strata::poly::nemochonk
