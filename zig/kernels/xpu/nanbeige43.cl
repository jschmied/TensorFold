// Nanbeige4.3-3B's projections and RoPE on Gen12LP (no DPAS); its norm, attention and SwiGLU are lfm3.cl's at GQ 6.
#pragma OPENCL FP_CONTRACT OFF
#define HD 128

inline float bf(ushort v) { return as_float((uint)v << 16); }
inline ushort to_bf(float f) {
    uint u = as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (ushort)((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (ushort)(u >> 16);
}
inline float bfr(float f) { return bf(to_bf(f)); }

// int4 g32 asymmetric weights k .. k + 3 of output o (k % 4 == 0) as decompressed: bf16((q - z) * scale) in fp32.
inline float4 w4_at(__global const uint *w, __global const ushort *s, __global const uint *z, uint o, uint k, uint K) {
    // codes [N][K/8] (nibble e = input 8w+e), scales [N][K/32], zeros [N/8][K/32] (nibble o%8); both stored +8
    const uint G = K / 32, g = k / 32;
    const uint word = w[(ulong)o * (K / 8) + k / 8] >> (4 * (k % 8));
    const int zp = (int)((z[(ulong)(o / 8) * G + g] >> (4 * (o % 8))) & 15u);
    const float sc = bf(s[(ulong)o * G + g]);
    return (float4)(bfr((float)((int)(word & 15u) - zp) * sc), bfr((float)((int)((word >> 4) & 15u) - zp) * sc),
                    bfr((float)((int)((word >> 8) & 15u) - zp) * sc), bfr((float)((int)((word >> 12) & 15u) - zp) * sc));
}

// int8 g128 symmetric: codes [N][K / 4], byte e of a word is input 4w + e (stored + 128); scales [N][K / 128].
inline float4 w8_at(__global const uint *w, __global const ushort *s, __global const uint *z, uint o, uint k, uint K) {
    const uint word = w[(ulong)o * (K / 4) + k / 4];
    const float sc = bf(s[(ulong)o * (K / 128) + k / 128]);
    return (float4)(bfr((float)((int)(word & 255u) - 128) * sc), bfr((float)((int)((word >> 8) & 255u) - 128) * sc),
                    bfr((float)((int)((word >> 16) & 255u) - 128) * sc), bfr((float)((int)(word >> 24) - 128) * sc));
}

// BF16 rows [N][K] (the head).
inline float4 bf_at(__global const uint *w, __global const ushort *s, __global const uint *z, uint o, uint k, uint K) {
    const ushort4 v = vload4(0, (__global const ushort *)w + (ulong)o * K + k);
    return (float4)(bf(v.s0), bf(v.s1), bf(v.s2), bf(v.s3));
}

// One lane's 64-wide block b of output o against x row xr, k in order, each a whole-block vector load (coalesced).
inline float w4v(uint word, uint e, int zp, float sc) {
    return bfr((float)((int)((word >> (4u * e)) & 15u) - zp) * sc);
}
inline float dot_w4(__global const uint *w, __global const ushort *s, __global const uint *z, uint o, uint b, uint K,
                    __global const ushort *xr) {
    const uint G = K / 32;
    const uint8 c8 = vload8(0, w + (ulong)o * (K / 8) + b * 8);
    const uint2 zw = vload2(0, z + (ulong)(o / 8) * G + b * 2);
    const ushort2 s2 = vload2(0, s + (ulong)o * G + b * 2);
    const uint cw[8] = {c8.s0, c8.s1, c8.s2, c8.s3, c8.s4, c8.s5, c8.s6, c8.s7};
    const int z0 = (int)((zw.s0 >> (4u * (o & 7u))) & 15u), z1 = (int)((zw.s1 >> (4u * (o & 7u))) & 15u);
    const float s0 = bf(s2.s0), s1 = bf(s2.s1);
    float part = 0.0f;
    _Pragma("unroll") for (uint i = 0; i < 8; i++) {
        const ushort8 xv = vload8(0, xr + b * 64 + i * 8);
        const ushort xs[8] = {xv.s0, xv.s1, xv.s2, xv.s3, xv.s4, xv.s5, xv.s6, xv.s7};
        const int zp = i < 4 ? z0 : z1;
        const float sc = i < 4 ? s0 : s1;
        _Pragma("unroll") for (uint e = 0; e < 8; e++) part = fma(bf(xs[e]), w4v(cw[i], e, zp, sc), part);
    }
    return part;
}

inline float dot_w8(__global const uint *w, __global const ushort *s, __global const uint *z, uint o, uint b, uint K,
                    __global const ushort *xr) {
    const uint16 c16 = vload16(0, w + (ulong)o * (K / 4) + b * 16);
    const uint cw[16] = {c16.s0, c16.s1, c16.s2, c16.s3, c16.s4, c16.s5, c16.s6, c16.s7,
                         c16.s8, c16.s9, c16.sa, c16.sb, c16.sc, c16.sd, c16.se, c16.sf};
    const float sc = bf(s[(ulong)o * (K / 128) + b / 2]);
    float part = 0.0f;
    _Pragma("unroll") for (uint i = 0; i < 16; i++) {
        const ushort4 xv = vload4(0, xr + b * 64 + i * 4);
        const ushort xs[4] = {xv.s0, xv.s1, xv.s2, xv.s3};
        _Pragma("unroll") for (uint e = 0; e < 4; e++)
            part = fma(bf(xs[e]), bfr((float)((int)((cw[i] >> (8u * e)) & 255u) - 128) * sc), part);
    }
    return part;
}

inline float dot_bf(__global const uint *w, __global const ushort *s, __global const uint *z, uint o, uint b, uint K,
                    __global const ushort *xr) {
    __global const ushort *wr = (__global const ushort *)w + (ulong)o * K + b * 64;
    float part = 0.0f;
    _Pragma("unroll") for (uint i = 0; i < 8; i++) {
        const ushort8 wv = vload8(i, wr), xv = vload8(0, xr + b * 64 + i * 8);
        const ushort ws[8] = {wv.s0, wv.s1, wv.s2, wv.s3, wv.s4, wv.s5, wv.s6, wv.s7};
        const ushort xs[8] = {xv.s0, xv.s1, xv.s2, xv.s3, xv.s4, xv.s5, xv.s6, xv.s7};
        _Pragma("unroll") for (uint e = 0; e < 8; e++) part = fma(bf(xs[e]), bf(ws[e]), part);
    }
    return part;
}

// Both kernels: an fma chain over each 64-wide k block, blocks added in order; a row's bits match in any window.

// y[r * ldy + y_off + o] = x[r] . W[o]; grid ((N + 3) / 4, rows), a sub-group an output, lane l blocks l, l + 16, ...
#define NB_MV(NAME, DOT, YT, ST)                                                                                        \
    __attribute__((reqd_work_group_size(64, 1, 1))) __attribute__((intel_reqd_sub_group_size(16))) __kernel void NAME( \
        __global const uint *w, __global const ushort *s, __global const uint *z, __global const ushort *x,           \
        __global YT *y, uint K, uint N, uint M, uint ldy, uint y_off) {                                                 \
        const uint o = get_group_id(0) * 4 + get_sub_group_id(), lane = get_sub_group_local_id(), r = get_group_id(1); \
        if (o >= N || r >= M) return;                                                                                   \
        __global const ushort *xr = x + (ulong)r * K;                                                                   \
        const uint blocks = K / 64;                                                                                     \
        float acc = 0.0f;                                                                                               \
        for (uint b0 = 0; b0 < blocks; b0 += 16) {                                                                      \
            const uint b = b0 + lane;                                                                                   \
            const float part = b < blocks ? DOT(w, s, z, o, b, K, xr) : 0.0f;                                           \
            const uint live = min(16u, blocks - b0);                                                                    \
            for (uint j = 0; j < live; j++) acc += sub_group_broadcast(part, j);                                        \
        }                                                                                                               \
        if (lane == 0) y[(ulong)r * ldy + y_off + o] = ST(acc);                                                         \
    }

// The same sums for a window: a 64 x 64 tile of y in 16 x 16 items of 4 x 4, 16 k a step through local memory.
#define NB_GEMM(NAME, AT, YT, ST)                                                                                       \
    __attribute__((reqd_work_group_size(16, 16, 1))) __kernel void NAME(                                               \
        __global const uint *w, __global const ushort *s, __global const uint *z, __global const ushort *x,           \
        __global YT *y, uint K, uint N, uint M, uint ldy, uint y_off) {                                                 \
        __local float xs[16][64];                                                                                       \
        __local float ws[16][64];                                                                                       \
        const uint lx = get_local_id(0), ly = get_local_id(1), t = ly * 16 + lx;                                        \
        const uint m0 = get_group_id(1) * 64, n0 = get_group_id(0) * 64, lr = t / 4, lk = (t % 4) * 4;                  \
        float acc[4][4], part[4][4];                                                                                    \
        for (uint i = 0; i < 4; i++)                                                                                    \
            for (uint j = 0; j < 4; j++) acc[i][j] = part[i][j] = 0.0f;                                                 \
        for (uint k0 = 0; k0 < K; k0 += 16) {                                                                           \
            const uint xr = m0 + lr, wr = n0 + lr, kk = k0 + lk;                                                        \
            float4 xv = (float4)(0.0f), wv = (float4)(0.0f);                                                            \
            if (xr < M) {                                                                                               \
                const ushort4 v = vload4(0, x + (ulong)xr * K + kk);                                                    \
                xv = (float4)(bf(v.s0), bf(v.s1), bf(v.s2), bf(v.s3));                                                  \
            }                                                                                                           \
            if (wr < N) wv = AT(w, s, z, wr, kk, K);                                                                    \
            xs[lk][lr] = xv.s0;                                                                                         \
            xs[lk + 1][lr] = xv.s1;                                                                                     \
            xs[lk + 2][lr] = xv.s2;                                                                                     \
            xs[lk + 3][lr] = xv.s3;                                                                                     \
            ws[lk][lr] = wv.s0;                                                                                         \
            ws[lk + 1][lr] = wv.s1;                                                                                     \
            ws[lk + 2][lr] = wv.s2;                                                                                     \
            ws[lk + 3][lr] = wv.s3;                                                                                     \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                               \
            if (k0 % 64 == 0)                                                                                           \
                for (uint i = 0; i < 4; i++)                                                                            \
                    for (uint j = 0; j < 4; j++) part[i][j] = 0.0f;                                                     \
            _Pragma("unroll 4") for (uint q = 0; q < 16; q++) {                                                         \
                const float4 a = vload4(ly, &xs[q][0]);                                                                 \
                const float4 b = vload4(lx, &ws[q][0]);                                                                 \
                const float av[4] = {a.s0, a.s1, a.s2, a.s3}, bv[4] = {b.s0, b.s1, b.s2, b.s3};                         \
                _Pragma("unroll") for (uint i = 0; i < 4; i++)                                                          \
                    _Pragma("unroll") for (uint j = 0; j < 4; j++) part[i][j] = fma(av[i], bv[j], part[i][j]);          \
            }                                                                                                           \
            if ((k0 + 16) % 64 == 0)                                                                                    \
                for (uint i = 0; i < 4; i++)                                                                            \
                    for (uint j = 0; j < 4; j++) acc[i][j] += part[i][j];                                               \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                               \
        }                                                                                                               \
        for (uint i = 0; i < 4; i++) {                                                                                  \
            const uint r = m0 + ly * 4 + i;                                                                             \
            if (r >= M) continue;                                                                                       \
            for (uint j = 0; j < 4; j++) {                                                                              \
                const uint o = n0 + lx * 4 + j;                                                                         \
                if (o < N) y[(ulong)r * ldy + y_off + o] = ST(acc[i][j]);                                               \
            }                                                                                                           \
        }                                                                                                               \
    }

// Projections out in bf16; the head's logits as the author's bf16 head gives them, in fp32 words.
NB_MV(nb_mv_w4, dot_w4, ushort, to_bf)
NB_MV(nb_mv_w8, dot_w8, ushort, to_bf)
NB_MV(nb_mv_head, dot_bf, float, bfr)
NB_GEMM(nb_gemm_w4, w4_at, ushort, to_bf)
NB_GEMM(nb_gemm_w8, w8_at, ushort, to_bf)
NB_GEMM(nb_gemm_head, bf_at, float, bfr)

// A head at position p, pairs (i, i + 64): each product, the sum and cos/sin of the fp32 angle in bf16, as the author.
inline void rope_head(__global const ushort *src, __global ushort *dst, __global const float *inv, uint p) {
    const uint i = get_local_id(0);
    const float a = bf(src[i]), b = bf(src[i + 64]);
    const float f = (float)p * inv[i];
    const float c = bfr(cos(f)), s = bfr(sin(f));
    dst[i] = to_bf(bfr(a * c) + bfr(-b * s));
    dst[i + 64] = to_bf(bfr(b * c) + bfr(a * s));
}

// Rows [q | k | v] at pos0 + r: q rotated to [r][nq][HD], k rotated and v to cache slot pos0 + r; grid (nq + 3nkv, r).
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void nb_rope_store(__global const ushort *qkv, uint stride, __global ushort *q, __global ushort *kc, __global ushort *vc,
                            __global const float *inv, uint nq, uint nkv, uint pos0) {
    const uint g = get_group_id(0), r = get_group_id(1), p = pos0 + r;
    __global const ushort *src = qkv + (ulong)r * stride;
    if (g < nq) {
        rope_head(src + g * HD, q + ((ulong)r * nq + g) * HD, inv, p);
    } else if (g < nq + nkv) {
        const uint h = g - nq;
        rope_head(src + (nq + h) * HD, kc + ((ulong)p * nkv + h) * HD, inv, p);
    } else {
        const uint e = (g - nq - nkv) * 64 + get_local_id(0);
        vc[(ulong)p * nkv * HD + e] = src[(nq + nkv) * HD + e];
    }
}
