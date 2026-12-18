#include "common.metal"
#include <metal_simdgroup_matrix>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

// ============================================================================
// Inkling-2-Small (594B-A17B) Bare-Metal Metal 4.1 + NAX Kernels
//   H = 4608, 48L (40 local SWA-1024 + 8 global l%6==5), 48Q / 8KV, HD = 128
//   d_rel = 16, rel_extent = 1024, sconv K = 4, AttnRes block = 6
//   384 routed experts, top-8, I = 2304 (L0..39 NVFP4, L40..47 MXFP8)
//   Unpadded vocab = 200058 (padded 201024), logit softcap = 30.0
//   Bundled 5-layer Block-8 DSpark drafter (mtp.safetensors, markov_rank = 256)
// ============================================================================

constant constexpr uint INK_H = 4608u;
constant constexpr uint INK_HQ = 48u;
constant constexpr uint INK_HKV = 8u;
constant constexpr uint INK_GQA = 6u;
constant constexpr uint INK_HD = 128u;
constant constexpr uint INK_DREL = 16u;
constant constexpr uint INK_RELEXT = 1024u;
constant constexpr uint INK_EXPERTS = 384u;
constant constexpr uint INK_TOPK = 8u;
constant constexpr uint INK_INTER = 2304u;
constant constexpr float INK_EPS = 1e-6f;
constant constexpr float INK_AR_SCALE = 0.01473139127471974f; // 1 / sqrt(4608)
constant constexpr float INK_QK_CLIP = 22.627416997969522f;
constant constexpr float INK_REL_CLIP = 8.0f;
constant constexpr float INK_ATTN_SCALE = 0.08838834764831845f; // 1 / sqrt(128)
constant constexpr float INK_LOG2E = 1.4426950408889634f;
constant constexpr float INK_SCONV_SCALE = 0.4472135954999579f; // 1 / sqrt(5)
constant constexpr float INK_DCONV_SCALE = 0.3333333333333333f; // 1 / 3

// ============================================================================
// 1. Embedding + RMSNorm + Unit-RMS + Fused AttnRes
// ============================================================================

struct InkEmbedParams {
    uint rows;
    uint H;
};

// Grid: (rows, 1, 1), TG: (256, 1, 1)
kernel void ink_embed_norm(
    device const uint* ids        [[buffer(0)]],
    device const bfloat* table    [[buffer(1)]],
    device const bfloat* weight   [[buffer(2)]],
    device bfloat* out            [[buffer(3)]],
    constant InkEmbedParams& p    [[buffer(4)]],
    uint row                      [[threadgroup_position_in_grid]],
    uint tid                      [[thread_position_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    device const bfloat* x = table + (uint64_t)ids[row] * p.H;
    float ss = 0.0f;
    for (uint d = tid; d < p.H; d += 256u) {
        float v = (float)x[d];
        ss += v * v;
    }
    threadgroup float red[8];
    float s = simd_sum(ss);
    if (lane == 0u) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint j = 0u; j < 8u; ++j) tot += red[j];
    float inv = metal::precise::rsqrt(tot / (float)p.H + INK_EPS);
    device bfloat* dst = out + (uint64_t)row * p.H;
    for (uint d = tid; d < p.H; d += 256u) {
        dst[d] = (bfloat)((float)x[d] * inv * (float)weight[d]);
    }
}

struct InkNormParams {
    uint rows;
    uint H;
    uint in_is_f32;
    uint out_is_f32;
};

// Unit RMS (weight == nullptr) or weighted RMSNorm
// Grid: (rows, 1, 1), TG: (256, 1, 1)
kernel void ink_rms_norm(
    device const uchar* x_raw     [[buffer(0)]],
    device const bfloat* weight   [[buffer(1)]], // may be unused when has_weight==0
    device uchar* out_raw         [[buffer(2)]],
    constant InkNormParams& p     [[buffer(3)]],
    uint row                      [[threadgroup_position_in_grid]],
    uint tid                      [[thread_position_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    float ss = 0.0f;
    if (p.in_is_f32) {
        device const float* x = (device const float*)x_raw + (uint64_t)row * p.H;
        for (uint d = tid; d < p.H; d += 256u) { float v = x[d]; ss += v * v; }
    } else {
        device const bfloat* x = (device const bfloat*)x_raw + (uint64_t)row * p.H;
        for (uint d = tid; d < p.H; d += 256u) { float v = (float)x[d]; ss += v * v; }
    }
    threadgroup float red[8];
    float s = simd_sum(ss);
    if (lane == 0u) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint j = 0u; j < 8u; ++j) tot += red[j];
    float inv = metal::precise::rsqrt(tot / (float)p.H + INK_EPS);

    bool use_w = (p.out_is_f32 & 2u) != 0u;
    bool o_f32 = (p.out_is_f32 & 1u) != 0u;
    if (p.in_is_f32) {
        device const float* x = (device const float*)x_raw + (uint64_t)row * p.H;
        for (uint d = tid; d < p.H; d += 256u) {
            float v = x[d] * inv * (use_w ? (float)weight[d] : 1.0f);
            if (o_f32) ((device float*)out_raw)[(uint64_t)row * p.H + d] = v;
            else       ((device bfloat*)out_raw)[(uint64_t)row * p.H + d] = (bfloat)v;
        }
    } else {
        device const bfloat* x = (device const bfloat*)x_raw + (uint64_t)row * p.H;
        for (uint d = tid; d < p.H; d += 256u) {
            float v = (float)x[d] * inv * (use_w ? (float)weight[d] : 1.0f);
            if (o_f32) ((device float*)out_raw)[(uint64_t)row * p.H + d] = v;
            else       ((device bfloat*)out_raw)[(uint64_t)row * p.H + d] = (bfloat)v;
        }
    }
}

struct InkARParams {
    uint rows;
    uint n_blocks;   // completed blocks in `blocks` buffer [n_blocks, rows_stride, H]
    uint rows_stride;
    uint n_queries;  // 1 or 3
    uint H;
    uint save_hn_slot; // if < 16, also store unit_rms(partial) into blocks[save_hn_slot]
    uint partial_is_f32;
    uint _pad;
};

// Fused: unit_rms(partial) -> optional save to blocks[slot] -> AttnRes mix over [blocks[0..n_blocks-1], partial_n]
//        -> fused RMSNorm with norm_w[q] -> BF16 out[q, row, H]!
// Supports Q=1 (local attn / MLP / final) and Q=3 (global attn Q/K/V).
// Grid: (rows, 1, 1), TG: (256, 1, 1)
kernel void ink_attn_res_mix_norm(
    device float* blocks          [[buffer(0)]], // [max_blocks, rows_stride, H] F32 unit-RMS
    device const uchar* partial   [[buffer(1)]], // [rows, H] BF16 or F32
    device const float* queries   [[buffer(2)]], // [n_queries, H] F32
    device const bfloat* norm_w0  [[buffer(3)]], // [H]
    device const bfloat* norm_w1  [[buffer(4)]], // [H] (used if n_queries==3)
    device const bfloat* norm_w2  [[buffer(5)]], // [H] (used if n_queries==3)
    device bfloat* out0           [[buffer(6)]], // [rows, H]
    device bfloat* out1           [[buffer(7)]], // [rows, H] (used if n_queries==3)
    device bfloat* out2           [[buffer(8)]], // [rows, H] (used if n_queries==3)
    constant InkARParams& p       [[buffer(9)]],
    uint row                      [[threadgroup_position_in_grid]],
    uint tid                      [[thread_position_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    // H = 4608 = 18 * 256 -> keep partial_n in 18 registers per thread!
    float p_reg[18];
    float ss = 0.0f;
    if (p.partial_is_f32) {
        device const float* src = (device const float*)partial + (uint64_t)row * INK_H;
        for (uint k = 0u; k < 18u; ++k) {
            float v = src[tid + k * 256u];
            p_reg[k] = v;
            ss += v * v;
        }
    } else {
        device const bfloat* src = (device const bfloat*)partial + (uint64_t)row * INK_H;
        for (uint k = 0u; k < 18u; ++k) {
            float v = (float)src[tid + k * 256u];
            p_reg[k] = v;
            ss += v * v;
        }
    }
    threadgroup float red[8];
    {
        float s = simd_sum(ss);
        if (lane == 0u) red[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float tot = 0.0f;
    for (uint j = 0u; j < 8u; ++j) tot += red[j];
    threadgroup_barrier(mem_flags::mem_threadgroup); // Prevent SG0 overwriting red[0] while SG7 reads red[0..7]!
    float inv_p = metal::precise::rsqrt(tot / (float)INK_H + INK_EPS);
    for (uint k = 0u; k < 18u; ++k) p_reg[k] *= inv_p;

    if (p.save_hn_slot < 16u) {
        device float* dst_blk = blocks + ((uint64_t)p.save_hn_slot * p.rows_stride + row) * INK_H;
        for (uint k = 0u; k < 18u; ++k) dst_blk[tid + k * 256u] = p_reg[k];
    }

    // Special case: Layer 0 attention (n_queries == 0): just RMSNorm(partial_orig, norm_w0)
    // Wait: for Layer 0, p_reg is already unit-RMS of partial, so p_reg[k] * norm_w0 == rms_norm(partial, norm_w0)!
    if (p.n_queries == 0u) {
        device bfloat* o0 = out0 + (uint64_t)row * INK_H;
        for (uint k = 0u; k < 18u; ++k) {
            uint d = tid + k * 256u;
            o0[d] = (bfloat)(p_reg[k] * (float)norm_w0[d]);
        }
        return;
    }

    const uint NS = p.n_blocks + 1u; // <= 9
    threadgroup float dots[9 * 3];   // [s * 3 + q]
    threadgroup float w_sm[9 * 3];

    // Compute dot products for all sources and queries
    for (uint s = 0u; s < NS; ++s) {
        device const float* blk = (s < p.n_blocks)
            ? (blocks + ((uint64_t)s * p.rows_stride + row) * INK_H)
            : nullptr;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
        for (uint k = 0u; k < 18u; ++k) {
            uint d = tid + k * 256u;
            float sv = (s < p.n_blocks) ? blk[d] : p_reg[k];
            d0 += sv * queries[d];
            if (p.n_queries > 1u) {
                d1 += sv * queries[INK_H + d];
                d2 += sv * queries[2u * INK_H + d];
            }
        }
        float r0 = simd_sum(d0);
        if (lane == 0u) red[sg] = r0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float sum = 0.0f; for (uint j = 0u; j < 8u; ++j) sum += red[j];
            dots[s * 3u + 0u] = sum * INK_AR_SCALE;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (p.n_queries > 1u) {
            float r1 = simd_sum(d1);
            if (lane == 0u) red[sg] = r1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float sum = 0.0f; for (uint j = 0u; j < 8u; ++j) sum += red[j];
                dots[s * 3u + 1u] = sum * INK_AR_SCALE;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float r2 = simd_sum(d2);
            if (lane == 0u) red[sg] = r2;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float sum = 0.0f; for (uint j = 0u; j < 8u; ++j) sum += red[j];
                dots[s * 3u + 2u] = sum * INK_AR_SCALE;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Softmax over sources for each query
    if (tid == 0u) {
        for (uint q = 0u; q < p.n_queries; ++q) {
            float m = -1e30f;
            for (uint s = 0u; s < NS; ++s) m = max(m, dots[s * 3u + q]);
            float z = 0.0f;
            for (uint s = 0u; s < NS; ++s) {
                float e = metal::precise::exp(dots[s * 3u + q] - m);
                w_sm[s * 3u + q] = e;
                z += e;
            }
            float iz = 1.0f / z;
            for (uint s = 0u; s < NS; ++s) w_sm[s * 3u + q] *= iz;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Weighted sum + fused RMSNorm for each query
    for (uint q = 0u; q < p.n_queries; ++q) {
        float mix_reg[18];
        float mss = 0.0f;
        for (uint k = 0u; k < 18u; ++k) {
            uint d = tid + k * 256u;
            float acc = w_sm[(NS - 1u) * 3u + q] * p_reg[k];
            for (uint s = 0u; s < p.n_blocks; ++s) {
                acc += w_sm[s * 3u + q] * blocks[((uint64_t)s * p.rows_stride + row) * INK_H + d];
            }
            mix_reg[k] = acc;
            mss += acc * acc;
        }
        float ms = simd_sum(mss);
        if (lane == 0u) red[sg] = ms;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mtot = 0.0f;
        for (uint j = 0u; j < 8u; ++j) mtot += red[j];
        float minv = metal::precise::rsqrt(mtot / (float)INK_H + INK_EPS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const bfloat* nw = (q == 0u) ? norm_w0 : (q == 1u ? norm_w1 : norm_w2);
        device bfloat* dst = ((q == 0u) ? out0 : (q == 1u ? out1 : out2)) + (uint64_t)row * INK_H;
        for (uint k = 0u; k < 18u; ++k) {
            uint d = tid + k * 256u;
            dst[d] = (bfloat)(mix_reg[k] * minv * (float)nw[d]);
        }
    }
}

// ============================================================================
// 2. Depthwise Causal Short Convolution (Static K=4 & Dynamic Global K=4)
// ============================================================================

struct InkConvParams {
    uint L;          // sequence length per slot (or total M_tot when flags&32)
    uint C;          // 1024 or 4608
    uint x_stride;   // row stride in elements of x (e.g. 15120 for stacked in_proj, or C, or SK)
    uint x_col_off;  // column offset in x
    uint flags;      // bit0: x_is_f32, bit1: out_is_f32, bit2: res_is_f32, bit3: has_res, bit4: save_xp, bit5: var_slot_rows
    uint state_stride; // elements per slot in state (= 3 * C)
    uint n_slots;    // number of independent streams (1 for single-req / prefill; B for c4 decode!)
    uint rows_per_slot; // L per slot (when !var_slot_rows)
    uint slot_off[4]; // per-stream row offset (when flags&32)
    uint slot_cnt[4]; // per-stream row count (when flags&32)
    uint slot_id[4];  // physical slot index 0..3 (when flags&32)
};

// Static K=4 depthwise conv with residual + in-place state update + optional verify xp save.
// Grid: (ceil(C/64), n_slots, 1), TG: (64, 1, 1) -> 72 TGs for H=4608 (90% of 80 cores!)
kernel void ink_short_conv(
    device const uchar* x_raw     [[buffer(0)]],
    device const bfloat* w        [[buffer(1)]], // [C, 4]
    device float* state           [[buffer(2)]], // [n_slots, 3, C]
    device const uchar* res_raw   [[buffer(3)]], // [n_slots * L, C] BF16 or F32
    device uchar* out_raw         [[buffer(4)]], // [n_slots * L, C] BF16 or F32
    device float* xp_out          [[buffer(5)]], // [n_slots, 3 + L, C] if save_xp
    constant InkConvParams& p     [[buffer(6)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    uint c = tgid.x * 64u + tid;
    uint slot = tgid.y;
    if (c >= p.C || slot >= p.n_slots) return;

    const bool var_rows = (p.flags & 32u) != 0u;
    const uint phys_slot = var_rows ? p.slot_id[slot] : slot;
    device float* st = state + (uint64_t)phys_slot * 3ull * p.C;
    float s0 = st[0u * p.C + c];
    float s1 = st[1u * p.C + c];
    float s2 = st[2u * p.C + c];

    const bool x_f32   = (p.flags & 1u) != 0u;
    const bool o_f32   = (p.flags & 2u) != 0u;
    const bool r_f32   = (p.flags & 4u) != 0u;
    const bool has_res = (p.flags & 8u) != 0u;
    const bool save_xp = (p.flags & 16u) != 0u;

    float w0 = (float)w[c * 4u + 0u];
    float w1 = (float)w[c * 4u + 1u];
    float w2 = (float)w[c * 4u + 2u];
    float w3 = (float)w[c * 4u + 3u];

    uint xp_stride = var_rows ? 11u : (3u + p.rows_per_slot);
    device float* xp = save_xp ? (xp_out + (uint64_t)phys_slot * xp_stride * p.C) : nullptr;
    if (save_xp) {
        xp[0u * p.C + c] = s0;
        xp[1u * p.C + c] = s1;
        xp[2u * p.C + c] = s2;
    }

    uint row_base = var_rows ? p.slot_off[slot] : (slot * p.rows_per_slot);
    uint row_cnt  = var_rows ? p.slot_cnt[slot] : p.rows_per_slot;
    for (uint t = 0u; t < row_cnt; ++t) {
        uint row = row_base + t;
        float own;
        if (x_f32) {
            float xv = ((device const float*)x_raw)[(uint64_t)row * p.x_stride + p.x_col_off + c];
            own = (float)(bfloat)xv; // short_conv rounds x to BF16 before conv & state
        } else {
            own = (float)((device const bfloat*)x_raw)[(uint64_t)row * p.x_stride + p.x_col_off + c];
        }
        if (save_xp) xp[(3u + t) * p.C + c] = own;

        float acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * own;
        float conv = (float)(bfloat)acc;
        float o = (float)(bfloat)((conv + own) * INK_SCONV_SCALE);
        if (has_res) {
            float rv = r_f32
                ? ((device const float*)res_raw)[(uint64_t)row * p.C + c]
                : (float)((device const bfloat*)res_raw)[(uint64_t)row * p.C + c];
            o = rv + o;
        }
        if (o_f32) ((device float*)out_raw)[(uint64_t)row * p.C + c] = o;
        else       ((device bfloat*)out_raw)[(uint64_t)row * p.C + c] = (bfloat)o;

        s0 = s1; s1 = s2; s2 = own;
    }
    st[0u * p.C + c] = s0;
    st[1u * p.C + c] = s1;
    st[2u * p.C + c] = s2;
}

// Dynamic K=4 depthwise conv for Global K/V (static_w[4, 1024] + dyn[L, 32], scale=1/3).
// x_raw is stacked [L, 1056] BF16 where [0..1023] is x and [1024..1055] is dyn (8 heads * 4 lags)!
// Grid: (ceil(C/64), n_slots, 1), TG: (64, 1, 1)
kernel void ink_dynamic_conv(
    device const bfloat* x_dyn    [[buffer(0)]], // [n_slots * L, 1056]
    device const bfloat* static_w [[buffer(1)]], // [4, 1024]
    device float* state           [[buffer(2)]], // [n_slots, 3, 1024]
    device uchar* out_raw         [[buffer(3)]], // [n_slots * L, 1024] BF16 or F32
    device float* xp_out          [[buffer(4)]], // [n_slots, 3 + L, 1024] if save_xp
    constant InkConvParams& p     [[buffer(5)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    uint c = tgid.x * 64u + tid;
    uint slot = tgid.y;
    if (c >= p.C || slot >= p.n_slots) return;

    uint head = c >> 7; // C=1024, 8 heads of 128
    const bool var_rows = (p.flags & 32u) != 0u;
    const uint phys_slot = var_rows ? p.slot_id[slot] : slot;
    device float* st = state + (uint64_t)phys_slot * 3ull * p.C;
    float s0 = st[0u * p.C + c];
    float s1 = st[1u * p.C + c];
    float s2 = st[2u * p.C + c];

    const bool o_f32   = (p.flags & 2u) != 0u;
    const bool save_xp = (p.flags & 16u) != 0u;

    float sw0 = (float)static_w[0u * p.C + c];
    float sw1 = (float)static_w[1u * p.C + c];
    float sw2 = (float)static_w[2u * p.C + c];
    float sw3 = (float)static_w[3u * p.C + c];

    uint xp_stride = var_rows ? 11u : (3u + p.rows_per_slot);
    device float* xp = save_xp ? (xp_out + (uint64_t)phys_slot * xp_stride * p.C) : nullptr;
    if (save_xp) {
        xp[0u * p.C + c] = s0;
        xp[1u * p.C + c] = s1;
        xp[2u * p.C + c] = s2;
    }

    uint row_base = var_rows ? p.slot_off[slot] : (slot * p.rows_per_slot);
    uint row_cnt  = var_rows ? p.slot_cnt[slot] : p.rows_per_slot;
    for (uint t = 0u; t < row_cnt; ++t) {
        uint row = row_base + t;
        device const bfloat* xrow = x_dyn + (uint64_t)row * p.x_stride;
        float own = (float)xrow[c];
        if (save_xp) xp[(3u + t) * p.C + c] = own;

        device const bfloat* drow = xrow + p.C + head * 4u;
        // lag 0 = current (own), lag 1 = s2, lag 2 = s1, lag 3 = s0
        float acc = own * (sw0 + (float)drow[0])
                  + s2  * (sw1 + (float)drow[1])
                  + s1  * (sw2 + (float)drow[2])
                  + s0  * (sw3 + (float)drow[3]);
        float o = (float)(bfloat)((acc + own) * INK_DCONV_SCALE);
        if (o_f32) ((device float*)out_raw)[(uint64_t)row * p.C + c] = o;
        else       ((device bfloat*)out_raw)[(uint64_t)row * p.C + c] = (bfloat)o;

        s0 = s1; s1 = s2; s2 = own;
    }
    st[0u * p.C + c] = s0;
    st[1u * p.C + c] = s1;
    st[2u * p.C + c] = s2;
}

// Fused Split-K Reduce (SK=4) + attn_sconv (+ optional BF16 h_buf residual) -> F32 res_buf!
// Eliminates 48 sk_reduce dispatches + 48 barriers + 48 o_out DRAM roundtrips at B=5..16!
// Grid: (ceil(H/64), n_slots, 1), TG: (64, 1, 1) -> 72 TGs (90% of 80 cores!)
kernel void ink_sk_attn_sconv(
    device const float* sk_part   [[buffer(0)]], // [SK, n_slots * L, H]
    device const bfloat* w        [[buffer(1)]], // [H, 4]
    device float* state           [[buffer(2)]], // [n_slots, 3, H]
    device const bfloat* res_bf   [[buffer(3)]], // [n_slots * L, H] h_buf
    device float* out_f32         [[buffer(4)]], // [n_slots * L, H] res_buf
    device float* xp_out          [[buffer(5)]], // [n_slots, 3 + L, H]
    constant InkConvParams& p     [[buffer(6)]], // x_stride = SK, flags: bit3=has_res, bit4=save_xp
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    uint c = tgid.x * 64u + tid;
    uint slot = tgid.y;
    if (c >= p.C || slot >= p.n_slots) return;

    const bool var_rows = (p.flags & 32u) != 0u;
    const uint phys_slot = var_rows ? p.slot_id[slot] : slot;
    device float* st = state + (uint64_t)phys_slot * 3ull * p.C;
    float s0 = st[0u * p.C + c], s1 = st[1u * p.C + c], s2 = st[2u * p.C + c];
    const bool has_res = (p.flags & 8u) != 0u;
    const bool save_xp = (p.flags & 16u) != 0u;
    const uint SK = p.x_stride;
    const uint total_mn = (var_rows ? p.L : (p.n_slots * p.rows_per_slot)) * p.C;

    float w0 = (float)w[c * 4u + 0u], w1 = (float)w[c * 4u + 1u];
    float w2 = (float)w[c * 4u + 2u], w3 = (float)w[c * 4u + 3u];

    uint xp_stride = var_rows ? 11u : (3u + p.rows_per_slot);
    device float* xp = save_xp ? (xp_out + (uint64_t)phys_slot * xp_stride * p.C) : nullptr;
    if (save_xp) { xp[0u * p.C + c] = s0; xp[1u * p.C + c] = s1; xp[2u * p.C + c] = s2; }

    uint row_base = var_rows ? p.slot_off[slot] : (slot * p.rows_per_slot);
    uint row_cnt  = var_rows ? p.slot_cnt[slot] : p.rows_per_slot;
    for (uint t = 0u; t < row_cnt; ++t) {
        uint row = row_base + t;
        uint idx = row * p.C + c;
        float sum_sk = 0.0f;
        for (uint sk = 0u; sk < SK; ++sk) sum_sk += sk_part[(uint64_t)sk * total_mn + idx];
        float own = (float)(bfloat)sum_sk;
        if (save_xp) xp[(3u + t) * p.C + c] = own;
        float conv = (float)(bfloat)(w0 * s0 + w1 * s1 + w2 * s2 + w3 * own);
        float o = (float)(bfloat)((conv + own) * INK_SCONV_SCALE);
        if (has_res) o = (float)res_bf[idx] + o;
        out_f32[idx] = o;
        s0 = s1; s1 = s2; s2 = own;
    }
    st[0u * p.C + c] = s0; st[1u * p.C + c] = s1; st[2u * p.C + c] = s2;
}

// ============================================================================
// 3. Q/K/V/R Prep (L2-Clip + Unit-RMS V + Global log_tau + Write KV Cache)
// ============================================================================

struct InkPrepParams {
    uint rows;
    uint in_stride;    // 15120 (local in_proj) or 13072 (global q_proj)
    uint r_col_off;    // 8192 (local) or 6144 (global)
    uint kv_ring;      // 1024 for local SWA, or max_global_ctx for global
    uint is_global;    // 1 -> apply log_tau(pos) to q & r, linear KV indexing
    uint log_floor;    // 8192
    float log_alpha;   // 0.1
    uint slot_kv_stride; // elements per slot in k_cache/v_cache (= 8 * kv_ring * 128)
};

// Grid: (rows, 64, 1), TG: (128, 1, 1)
//   tgid.y in [0..47]: Q head (L2-clip + log_tau) + R head (L2-clip + log_tau)
//   tgid.y in [48..55]: K head (L2-clip) -> k_cache[slot, kvh, pos%ring, 128]
//   tgid.y in [56..63]: V head (unit-RMS F32->BF16) -> v_cache[slot, kvh, pos%ring, 128]
kernel void ink_qkv_prep(
    device const bfloat* q_in     [[buffer(0)]], // [rows, in_stride]
    device const bfloat* k_in     [[buffer(1)]], // [rows, 1024]
    device const float* v_in      [[buffer(2)]], // [rows, 1024] F32
    device const bfloat* q_scale  [[buffer(3)]], // [48, 128]
    device const bfloat* r_scale  [[buffer(4)]], // [48, 16]
    device const uint* row_pos    [[buffer(5)]], // [rows]
    device const uint* row_slot   [[buffer(6)]], // [rows]
    device bfloat* q_out          [[buffer(7)]], // [rows, 48, 128]
    device bfloat* r_out          [[buffer(8)]], // [rows, 48, 16]
    device bfloat* k_cache        [[buffer(9)]], // [n_slots, 8, kv_ring, 128]
    device bfloat* v_cache        [[buffer(10)]],// [n_slots, 8, kv_ring, 128]
    constant InkPrepParams& p     [[buffer(11)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint row = tgid.x;
    uint work = tgid.y;
    if (row >= p.rows) return;
    threadgroup float red[4];

    uint pos = row_pos[row];
    uint slot = row_slot[row];
    float tau = 1.0f;
    if (p.is_global && (pos + 1u) > p.log_floor) {
        tau = 1.0f + p.log_alpha * metal::precise::log((float)(pos + 1u) / (float)p.log_floor);
    }

    if (work < 48u) {
        uint h = work;
        // Q head: 128 dims
        float qv = (float)q_in[(uint64_t)row * p.in_stride + h * 128u + tid] * (float)q_scale[h * 128u + tid];
        float s = simd_sum(qv * qv);
        if (lane == 0u) red[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float norm = metal::precise::sqrt(red[0] + red[1] + red[2] + red[3]);
        float clip = min(INK_QK_CLIP / (norm + 1e-6f), 1.0f);
        bfloat qc = (bfloat)(qv * clip);
        if (p.is_global) qc = (bfloat)((float)qc * tau);
        q_out[((uint64_t)row * 48ull + h) * 128ull + tid] = qc;

        // R head: 16 dims (all 32 lanes of sg 0 participate unconditionally in simd_shuffle_xor!)
        if (sg == 0u) {
            float rv = (lane < 16u)
                ? ((float)q_in[(uint64_t)row * p.in_stride + p.r_col_off + h * 16u + lane] * (float)r_scale[h * 16u + lane])
                : 0.0f;
            float rs = rv * rv;
            rs += simd_shuffle_xor(rs, 1u);
            rs += simd_shuffle_xor(rs, 2u);
            rs += simd_shuffle_xor(rs, 4u);
            rs += simd_shuffle_xor(rs, 8u);
            if (lane < 16u) {
                float rclip = min(INK_REL_CLIP / (metal::precise::sqrt(rs) + 1e-6f), 1.0f);
                bfloat rc = (bfloat)(rv * rclip);
                if (p.is_global) rc = (bfloat)((float)rc * tau);
                r_out[((uint64_t)row * 48ull + h) * 16ull + lane] = rc;
            }
        }
    } else if (work < 56u) {
        uint kh = work - 48u;
        float kv = (float)k_in[(uint64_t)row * 1024ull + kh * 128u + tid];
        float s = simd_sum(kv * kv);
        if (lane == 0u) red[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float norm = metal::precise::sqrt(red[0] + red[1] + red[2] + red[3]);
        float clip = min(INK_QK_CLIP / (norm + 1e-6f), 1.0f);
        uint kpos = p.is_global ? pos : (pos % p.kv_ring);
        uint64_t dst = (uint64_t)slot * p.slot_kv_stride + ((uint64_t)kh * p.kv_ring + kpos) * 128ull + tid;
        k_cache[dst] = (bfloat)(kv * clip);
    } else {
        uint kh = work - 56u;
        float vv = v_in[(uint64_t)row * 1024ull + kh * 128u + tid];
        float s = simd_sum(vv * vv);
        if (lane == 0u) red[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = metal::precise::rsqrt((red[0] + red[1] + red[2] + red[3]) / 128.0f + INK_EPS);
        uint kpos = p.is_global ? pos : (pos % p.kv_ring);
        uint64_t dst = (uint64_t)slot * p.slot_kv_stride + ((uint64_t)kh * p.kv_ring + kpos) * 128ull + tid;
        v_cache[dst] = (bfloat)(vv * inv);
    }
}

// ============================================================================
// 4. Banded-Sink Attention (Decode/Verify GQA-6 + Prefill Flash Banded-Sink)
// ============================================================================

struct InkAttnParams {
    uint rows;
    uint in_stride;    // 15120 (local) or 13072 (global)
    uint gate_col_off; // 8960 (local) or 6912 (global)
    uint sink_col_off; // 15104 (local) or 13056 (global)
    uint kv_ring;      // 1024 (local) or max_global_ctx (global)
    uint window;       // 1024 (local) or 0 (global)
    uint num_splits;   // 1 for single-pass fused gate, >1 for split-KV
    uint slot_kv_stride;
};

// Single-split OR Split-KV Decode/Verify Attention (GQA=6: 6 SGs = 192 threads per TG, 1 KV head per TG!)
// When num_splits == 1: folds sink + gate_attn sigmoid directly and writes BF16 out [rows, 6144]!
// When num_splits >  1: writes part_o [rows, 48, num_splits, 128] & part_ml [rows, 48, num_splits] float2.
// Grid: (rows * 8, num_splits, 1), TG: (192, 1, 1)
kernel void ink_attn_decode_gqa6(
    device const bfloat* q        [[buffer(0)]], // [rows, 48, 128]
    device const bfloat* r        [[buffer(1)]], // [rows, 48, 16]
    device const bfloat* rel_proj [[buffer(2)]], // [16, 1024]
    device const bfloat* k_cache  [[buffer(3)]], // [n_slots, 8, kv_ring, 128]
    device const bfloat* v_cache  [[buffer(4)]], // [n_slots, 8, kv_ring, 128]
    device const bfloat* q_in     [[buffer(5)]], // [rows, in_stride] for gate & sink
    device const uint* row_pos    [[buffer(6)]], // [rows]
    device const uint* row_slot   [[buffer(7)]], // [rows]
    device bfloat* out            [[buffer(8)]], // [rows, 48, 128] (used when num_splits==1)
    device float* part_o          [[buffer(9)]], // [rows, 48, num_splits, 128]
    device float2* part_ml        [[buffer(10)]],// [rows, 48, num_splits]
    constant InkAttnParams& p     [[buffer(11)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint row = tgid.x / 8u;
    uint kvh = tgid.x % 8u;
    uint sp  = tgid.y;
    if (row >= p.rows || sp >= p.num_splits) return;

    uint pos = row_pos[row];
    uint slot = row_slot[row];
    uint lo = (p.window > 0u && pos + 1u > p.window) ? (pos + 1u - p.window) : 0u;
    uint total_k = pos + 1u - lo;
    uint chunk = (total_k + p.num_splits - 1u) / p.num_splits;
    uint k_start = lo + sp * chunk;
    uint k_end   = min(pos + 1u, k_start + chunk);

    uint qh = kvh * 6u + sg;
    device const bfloat* qptr = q + ((uint64_t)row * 48ull + qh) * 128ull;
    float4 qv = float4(*(device const bfloat4*)(qptr + lane * 4u));

    device const bfloat* rptr = r + ((uint64_t)row * 48ull + qh) * 16ull;
    float r_lane = (lane < 16u) ? (float)rptr[lane] : 0.0f;

    device const bfloat* kc = k_cache + (uint64_t)slot * p.slot_kv_stride + (uint64_t)kvh * p.kv_ring * 128ull;
    device const bfloat* vc = v_cache + (uint64_t)slot * p.slot_kv_stride + (uint64_t)kvh * p.kv_ring * 128ull;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    if (p.num_splits == 1u) {
        // Initialize online softmax with the zero-value sink!
        m = (float)q_in[(uint64_t)row * p.in_stride + p.sink_col_off + qh] * INK_LOG2E;
        l = 1.0f;
    }

    const float qscale = INK_ATTN_SCALE * INK_LOG2E;
    // Stage K/V in small 16-key chunks? Even better: read directly via L1/SLC since all 6 SGs share the same KV head!
    // Wait: staging 16 keys in threadgroup memory saves 6x L1 reads across the 6 SGs!
    threadgroup bfloat4 ks[16 * 32]; // 4 KiB
    threadgroup bfloat4 vs[16 * 32]; // 4 KiB

    for (uint kt = k_start; kt < k_end; kt += 16u) {
        uint cnt = min(16u, k_end - kt);
        // 6 SGs cooperatively load `cnt` keys & values (up to 3 keys per SG)
        for (uint i = sg; i < cnt; i += 6u) {
            uint kp = kt + i;
            uint kidx = (p.window > 0u) ? (kp % p.kv_ring) : kp;
            ks[i * 32u + lane] = *(device const bfloat4*)(kc + (uint64_t)kidx * 128ull + lane * 4u);
            vs[i * 32u + lane] = *(device const bfloat4*)(vc + (uint64_t)kidx * 128ull + lane * 4u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Compute relative bias for all 16 keys in parallel using transposed rel_proj_t [1024, 16] (2x ulong2 = 1 cache line!)
        uint kp_l = kt + lane;
        const bool need_bias = (lane < cnt) && (pos >= kp_l) && ((pos - kp_l) < INK_RELEXT);
        const uint dist_safe = need_bias ? (pos - kp_l) : 0u;
        float4 p0 = float4(0.0f), p1 = float4(0.0f), p2 = float4(0.0f), p3 = float4(0.0f);
        if (need_bias) {
            device const bfloat* rp = rel_proj + (uint64_t)dist_safe * 16ull;
            ulong2 r0 = *(device const ulong2*)(rp);
            ulong2 r1 = *(device const ulong2*)(rp + 8u);
            p0 = float4(as_type<bfloat4>(r0.x)); p1 = float4(as_type<bfloat4>(r0.y));
            p2 = float4(as_type<bfloat4>(r1.x)); p3 = float4(as_type<bfloat4>(r1.y));
        }
        float bacc = 0.0f;
        bacc += simd_shuffle(r_lane, 0u) * p0.x + simd_shuffle(r_lane, 1u) * p0.y
              + simd_shuffle(r_lane, 2u) * p0.z + simd_shuffle(r_lane, 3u) * p0.w;
        bacc += simd_shuffle(r_lane, 4u) * p1.x + simd_shuffle(r_lane, 5u) * p1.y
              + simd_shuffle(r_lane, 6u) * p1.z + simd_shuffle(r_lane, 7u) * p1.w;
        bacc += simd_shuffle(r_lane, 8u) * p2.x + simd_shuffle(r_lane, 9u) * p2.y
              + simd_shuffle(r_lane, 10u) * p2.z + simd_shuffle(r_lane, 11u) * p2.w;
        bacc += simd_shuffle(r_lane, 12u) * p3.x + simd_shuffle(r_lane, 13u) * p3.y
              + simd_shuffle(r_lane, 14u) * p3.z + simd_shuffle(r_lane, 15u) * p3.w;
        float bias_lane = need_bias ? (float)(bfloat)bacc : 0.0f;

        for (uint i = 0u; i < cnt; ++i) {
            float4 kv = float4(ks[i * 32u + lane]);
            float score = simd_sum(dot(qv, kv)) * qscale;
            float bias = simd_shuffle(bias_lane, (ushort)i);
            score += bias * INK_LOG2E;
            float nm = max(m, score);
            float a0 = metal::precise::exp2(m - nm);
            float p0 = metal::precise::exp2(score - nm);
            float4 vv = float4(vs[i * 32u + lane]);
            l = l * a0 + p0;
            acc0 = acc0 * a0 + p0 * vv.x;
            acc1 = acc1 * a0 + p0 * vv.y;
            acc2 = acc2 * a0 + p0 * vv.z;
            acc3 = acc3 * a0 + p0 * vv.w;
            m = nm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.num_splits == 1u) {
        float inv_l = 1.0f / l;
        device const bfloat* gptr = q_in + (uint64_t)row * p.in_stride + p.gate_col_off + qh * 128u + lane * 4u;
        float4 gv = float4(*(device const bfloat4*)gptr);
        bfloat4 o4 = bfloat4(
            (bfloat)(acc0 * inv_l * sigmoid_f32(gv.x)),
            (bfloat)(acc1 * inv_l * sigmoid_f32(gv.y)),
            (bfloat)(acc2 * inv_l * sigmoid_f32(gv.z)),
            (bfloat)(acc3 * inv_l * sigmoid_f32(gv.w))
        );
        *(device bfloat4*)(out + ((uint64_t)row * 48ull + qh) * 128ull + lane * 4u) = o4;
    } else {
        uint64_t slot_o = ((uint64_t)row * 48ull + qh) * p.num_splits + sp;
        if (lane == 0u) part_ml[slot_o] = float2(m, l);
        device float* dst = part_o + slot_o * 128ull + lane * 4u;
        dst[0] = acc0; dst[1] = acc1; dst[2] = acc2; dst[3] = acc3;
    }
}

// Merge split-KV partials + fold sink + multiply sigmoid(gate) -> BF16 out [rows, 48, 128]
// Grid: (rows * 48, 1, 1), TG: (128, 1, 1)
kernel void ink_attn_merge_gate(
    device const float* part_o    [[buffer(0)]],
    device const float2* part_ml  [[buffer(1)]],
    device const bfloat* q_in     [[buffer(2)]],
    device bfloat* out            [[buffer(3)]],
    constant InkAttnParams& p     [[buffer(4)]],
    uint rh                       [[threadgroup_position_in_grid]],
    uint d                        [[thread_position_in_threadgroup]]
) {
    uint row = rh / 48u;
    uint qh  = rh % 48u;
    if (row >= p.rows) return;
    float mm = (float)q_in[(uint64_t)row * p.in_stride + p.sink_col_off + qh] * INK_LOG2E;
    float ll = 1.0f;
    float oo = 0.0f;
    uint64_t base = (uint64_t)rh * p.num_splits;
    for (uint s = 0u; s < p.num_splits; ++s) {
        float2 ml = part_ml[base + s];
        if (ml.y == 0.0f) continue;
        float nm = max(mm, ml.x);
        float a0 = metal::precise::exp2(mm - nm);
        float b0 = metal::precise::exp2(ml.x - nm);
        ll = ll * a0 + ml.y * b0;
        oo = oo * a0 + part_o[(base + s) * 128ull + d] * b0;
        mm = nm;
    }
    float gv = (float)q_in[(uint64_t)row * p.in_stride + p.gate_col_off + qh * 128u + d];
    out[(uint64_t)rh * 128ull + d] = (bfloat)((oo / ll) * sigmoid_f32(gv));
}

// Prefill Flash Banded-Sink Attention (BQ=32, BK=16, 4 SGs = 128 threads, exact sink + rel_proj + gate!)
// Single stream (`slot` passed in `num_splits` field, `start_pos` in `rows_start`!).
struct InkFlashParams {
    uint L;
    uint start_pos;    // absolute position of row 0
    uint in_stride;    // 15120 or 13072
    uint gate_col_off;
    uint sink_col_off;
    uint kv_ring;      // 1024 (local) or max_global_ctx (global)
    uint window;       // 1024 (local) or 0 (global)
    uint slot_kv_off;  // slot * slot_kv_stride (or 0 for slot 0)
};

// Grid: (ceil(L/32), 48, 1), TG: (128, 1, 1)
kernel void ink_attn_prefill_flash(
    device const bfloat* q        [[buffer(0)]], // [L, 48, 128]
    device const bfloat* r        [[buffer(1)]], // [L, 48, 16]
    device const bfloat* rel_proj [[buffer(2)]], // [16, 1024]
    device const bfloat* k_cache  [[buffer(3)]], // [n_slots, 8, kv_ring, 128]
    device const bfloat* v_cache  [[buffer(4)]], // [n_slots, 8, kv_ring, 128]
    device const bfloat* q_in     [[buffer(5)]], // [L, in_stride]
    device bfloat* out            [[buffer(6)]], // [L, 48, 128]
    constant InkFlashParams& p    [[buffer(7)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    constexpr int BQ = 32;
    constexpr int BK = 16;
    constexpr int D  = 128;
    constexpr int LDK = BK + 8;
    constexpr int LDV = D + 8;

    const int q0 = (int)tgid.x * BQ;
    const int h  = (int)tgid.y;
    const int hk = h / 6;

    const short qid = (short)(lane / 4u);
    const short fm  = (qid & 4) + (short)((lane / 2u) % 4u);
    const short fn  = (qid & 2) * 2 + (short)((lane % 2u) * 2u);
    const int row   = q0 + (int)sg * 8 + fm;
    const bool row_ok = row < (int)p.L;
    const int a_row = (int)p.start_pos + row;
    const float qscale = INK_ATTN_SCALE * INK_LOG2E;

    threadgroup half Ks[D * LDK];
    threadgroup half Vs[BK * LDV];

    simdgroup_half8x8 Qf[D / 8];
    for (int db = 0; db < D / 8; ++db) {
        float2 qv = float2(0.0f);
        if (row_ok) {
            device const bfloat* qp = q + ((uint64_t)row * 48ull + h) * 128ull + db * 8 + fn;
            qv = float2((float)qp[0], (float)qp[1]);
        }
        Qf[db].thread_elements()[0] = (half)qv.x;
        Qf[db].thread_elements()[1] = (half)qv.y;
    }

    // Load this thread's row's r[16] into 4 float4 registers (paired with transposed rel_proj_t [1024, 16]!)
    float4 r0 = float4(0.0f), r1 = float4(0.0f), r2 = float4(0.0f), r3 = float4(0.0f);
    if (row_ok) {
        device const bfloat* rp = r + ((uint64_t)row * 48ull + h) * 16ull;
        ulong2 ra = *(device const ulong2*)(rp);
        ulong2 rb = *(device const ulong2*)(rp + 8u);
        r0 = float4(as_type<bfloat4>(ra.x)); r1 = float4(as_type<bfloat4>(ra.y));
        r2 = float4(as_type<bfloat4>(rb.x)); r3 = float4(as_type<bfloat4>(rb.y));
    }

    simdgroup_float8x8 Of[D / 8];
    for (int db = 0; db < D / 8; ++db) {
        Of[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    float m = row_ok ? (float)q_in[(uint64_t)row * p.in_stride + p.sink_col_off + h] * INK_LOG2E : 0.0f;
    float l = 1.0f;

    const int a_first = (int)p.start_pos + q0;
    const int a_last  = (int)p.start_pos + min(q0 + BQ, (int)p.L) - 1;
    const int lo = (p.window > 0u) ? max(0, a_first - (int)p.window + 1) : 0;
    const int k_begin = (lo / BK) * BK;

    device const bfloat* kb = k_cache + (uint64_t)p.slot_kv_off + (uint64_t)hk * p.kv_ring * 128ull;
    device const bfloat* vb = v_cache + (uint64_t)p.slot_kv_off + (uint64_t)hk * p.kv_ring * 128ull;

    for (int k0 = k_begin; k0 <= a_last; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int c = (int)tid; c < BK * (D / 8); c += 128) {
            int kr = c / (D / 8);
            int col = (c % (D / 8)) * 8;
            int key = k0 + kr;
            uint4 kw = uint4(0), vw = uint4(0);
            if (key <= a_last && key >= lo) {
                uint kidx = (p.window > 0u) ? ((uint)key % p.kv_ring) : (uint)key;
                kw = *(device const uint4*)(kb + (uint64_t)kidx * 128ull + col);
                vw = *(device const uint4*)(vb + (uint64_t)kidx * 128ull + col);
            }
            threadgroup half* kd = Ks + col * LDK + kr;
            threadgroup half* vd = Vs + kr * LDV + col;
            for (int j = 0; j < 4; ++j) {
                kd[(2 * j + 0) * LDK] = (half)as_type<float>(kw[j] << 16);
                kd[(2 * j + 1) * LDK] = (half)as_type<float>(kw[j] & 0xFFFF0000u);
                vd[2 * j + 0] = (half)as_type<float>(vw[j] << 16);
                vd[2 * j + 1] = (half)as_type<float>(vw[j] & 0xFFFF0000u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (q0 + (int)sg * 8 >= (int)p.L) continue;

        simdgroup_float8x8 Sf[BK / 8];
        for (int kb_i = 0; kb_i < BK / 8; ++kb_i) {
            Sf[kb_i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (int db = 0; db < D / 8; ++db) {
                simdgroup_half8x8 Kt;
                simdgroup_load(Kt, Ks + db * 8 * LDK + kb_i * 8, LDK);
                simdgroup_multiply_accumulate(Sf[kb_i], Qf[db], Kt, Sf[kb_i]);
            }
        }

        float rmax = -1e30f;
        bool vis_m[BK / 8][2];
        for (int kb_i = 0; kb_i < BK / 8; ++kb_i) {
            for (int e = 0; e < 2; ++e) {
                int key = k0 + kb_i * 8 + fn + e;
                int dist = a_row - key;
                bool vis = row_ok && dist >= 0 && (p.window == 0u || dist < (int)p.window);
                vis_m[kb_i][e] = vis;
                float s = Sf[kb_i].thread_elements()[e] * qscale;
                if (vis) {
                    if (dist < (int)INK_RELEXT) {
                        device const bfloat* pt = rel_proj + (uint64_t)dist * 16ull;
                        ulong2 pa = *(device const ulong2*)(pt);
                        ulong2 pb = *(device const ulong2*)(pt + 8u);
                        float bacc = dot(r0, float4(as_type<bfloat4>(pa.x)))
                                   + dot(r1, float4(as_type<bfloat4>(pa.y)))
                                   + dot(r2, float4(as_type<bfloat4>(pb.x)))
                                   + dot(r3, float4(as_type<bfloat4>(pb.y)));
                        s += (float)(bfloat)bacc * INK_LOG2E;
                    }
                    rmax = max(rmax, s);
                } else {
                    s = -1e30f;
                }
                Sf[kb_i].thread_elements()[e] = s;
            }
        }
        rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
        rmax = max(rmax, simd_shuffle_xor(rmax, 8u));
        float m_new = max(m, rmax);
        float factor = metal::precise::exp2(m - m_new);
        float rsum = 0.0f;
        simdgroup_half8x8 Pf[BK / 8];
        for (int kb_i = 0; kb_i < BK / 8; ++kb_i) {
            for (int e = 0; e < 2; ++e) {
                float pr = vis_m[kb_i][e] ? metal::precise::exp2(Sf[kb_i].thread_elements()[e] - m_new) : 0.0f;
                Pf[kb_i].thread_elements()[e] = (half)pr;
                rsum += pr;
            }
        }
        rsum += simd_shuffle_xor(rsum, 1u);
        rsum += simd_shuffle_xor(rsum, 8u);
        l = l * factor + rsum;
        m = m_new;
        for (int db = 0; db < D / 8; ++db) {
            Of[db].thread_elements()[0] *= factor;
            Of[db].thread_elements()[1] *= factor;
            for (int kb_i = 0; kb_i < BK / 8; ++kb_i) {
                simdgroup_half8x8 Vm;
                simdgroup_load(Vm, Vs + kb_i * 8 * LDV + db * 8, LDV);
                simdgroup_multiply_accumulate(Of[db], Pf[kb_i], Vm, Of[db]);
            }
        }
    }

    if (row_ok) {
        float inv = 1.0f / l;
        device bfloat* op = out + ((uint64_t)row * 48ull + h) * 128ull;
        device const bfloat* gp = q_in + (uint64_t)row * p.in_stride + p.gate_col_off + h * 128u;
        for (int db = 0; db < D / 8; ++db) {
            int c0 = db * 8 + fn;
            int c1 = c0 + 1;
            op[c0] = (bfloat)(Of[db].thread_elements()[0] * inv * sigmoid_f32((float)gp[c0]));
            op[c1] = (bfloat)(Of[db].thread_elements()[1] * inv * sigmoid_f32((float)gp[c1]));
        }
    }
}

// ============================================================================
// 5. BF16 Linear / GEMV (B=1, B=2..8, NAX GEMM for B>=5 & Prefill) + Unembed
// ============================================================================

struct InkGemmParams {
    uint M;
    uint N;
    uint K;
    uint flags; // bit0: softcap30+f32 out (for unembed)
};

// B=1 BF16 GEMV: 2 SGs x 4 rows/SG = 8 rows/TG, UltraFusion striping
// Grid: (ceil(N/8), 1, 1), TG: (64, 1, 1)
kernel void ink_gemv_bf16_b1(
    device const bfloat* X   [[buffer(0)]],
    device const bfloat* W   [[buffer(1)]],
    device bfloat* Y         [[buffer(2)]],
    constant InkGemmParams& p [[buffer(3)]],
    uint tgid                [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid, num_tiles) * 8u + sg * 4u;
    if (rb >= p.N) return;

    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u), r2 = min(rb + 2u, p.N - 1u), r3 = min(rb + 3u, p.N - 1u);
    device const bfloat* w0 = W + (uint64_t)r0 * p.K;
    device const bfloat* w1 = W + (uint64_t)r1 * p.K;
    device const bfloat* w2 = W + (uint64_t)r2 * p.K;
    device const bfloat* w3 = W + (uint64_t)r3 * p.K;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint k = lane * 8u; k < p.K; k += 256u) {
        ulong2 xr = *(device const ulong2*)(X + k);
        float4 x0 = float4(as_type<bfloat4>(xr.x));
        float4 x1 = float4(as_type<bfloat4>(xr.y));
        ulong2 wr0 = *(device const ulong2*)(w0 + k);
        ulong2 wr1 = *(device const ulong2*)(w1 + k);
        ulong2 wr2 = *(device const ulong2*)(w2 + k);
        ulong2 wr3 = *(device const ulong2*)(w3 + k);
        a0 += dot(float4(as_type<bfloat4>(wr0.x)), x0) + dot(float4(as_type<bfloat4>(wr0.y)), x1);
        a1 += dot(float4(as_type<bfloat4>(wr1.x)), x0) + dot(float4(as_type<bfloat4>(wr1.y)), x1);
        a2 += dot(float4(as_type<bfloat4>(wr2.x)), x0) + dot(float4(as_type<bfloat4>(wr2.y)), x1);
        a3 += dot(float4(as_type<bfloat4>(wr3.x)), x0) + dot(float4(as_type<bfloat4>(wr3.y)), x1);
    }
    float s0 = simd_sum(a0), s1 = simd_sum(a1), s2 = simd_sum(a2), s3 = simd_sum(a3);
    if (lane == 0u) {
        Y[r0] = (bfloat)s0;
        if (rb + 1u < p.N) Y[r1] = (bfloat)s1;
        if (rb + 2u < p.N) Y[r2] = (bfloat)s2;
        if (rb + 3u < p.N) Y[r3] = (bfloat)s3;
    }
}

// Multi-row BF16 GEMV for M=2..4 (register-blocked 4 rows x up to 4 tokens)
// Grid: (ceil(N/8), ceil(M/4), 1), TG: (64, 1, 1)
kernel void ink_gemv_bf16_mb4(
    device const bfloat* X   [[buffer(0)]],
    device const bfloat* W   [[buffer(1)]],
    device bfloat* Y         [[buffer(2)]],
    constant InkGemmParams& p [[buffer(3)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 4u;
    uint m0 = tgid.y * 4u;
    if (rb >= p.N || m0 >= p.M) return;
    uint mc = min(4u, p.M - m0);

    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u), r2 = min(rb + 2u, p.N - 1u), r3 = min(rb + 3u, p.N - 1u);
    device const bfloat* w0 = W + (uint64_t)r0 * p.K;
    device const bfloat* w1 = W + (uint64_t)r1 * p.K;
    device const bfloat* w2 = W + (uint64_t)r2 * p.K;
    device const bfloat* w3 = W + (uint64_t)r3 * p.K;

    float a0[4] = {0,0,0,0}, a1[4] = {0,0,0,0}, a2[4] = {0,0,0,0}, a3[4] = {0,0,0,0};
    for (uint k = lane * 8u; k < p.K; k += 256u) {
        ulong2 wr0 = *(device const ulong2*)(w0 + k);
        ulong2 wr1 = *(device const ulong2*)(w1 + k);
        ulong2 wr2 = *(device const ulong2*)(w2 + k);
        ulong2 wr3 = *(device const ulong2*)(w3 + k);
        float4 w0a = float4(as_type<bfloat4>(wr0.x)), w0b = float4(as_type<bfloat4>(wr0.y));
        float4 w1a = float4(as_type<bfloat4>(wr1.x)), w1b = float4(as_type<bfloat4>(wr1.y));
        float4 w2a = float4(as_type<bfloat4>(wr2.x)), w2b = float4(as_type<bfloat4>(wr2.y));
        float4 w3a = float4(as_type<bfloat4>(wr3.x)), w3b = float4(as_type<bfloat4>(wr3.y));
        for (uint m = 0u; m < mc; ++m) {
            ulong2 xr = *(device const ulong2*)(X + (uint64_t)(m0 + m) * p.K + k);
            float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y));
            a0[m] += dot(w0a, x0) + dot(w0b, x1);
            a1[m] += dot(w1a, x0) + dot(w1b, x1);
            a2[m] += dot(w2a, x0) + dot(w2b, x1);
            a3[m] += dot(w3a, x0) + dot(w3b, x1);
        }
    }
    for (uint m = 0u; m < mc; ++m) {
        float s0 = simd_sum(a0[m]), s1 = simd_sum(a1[m]), s2 = simd_sum(a2[m]), s3 = simd_sum(a3[m]);
        if (lane == 0u) {
            device bfloat* y = Y + (uint64_t)(m0 + m) * p.N;
            y[r0] = (bfloat)s0;
            if (rb + 1u < p.N) y[r1] = (bfloat)s1;
            if (rb + 2u < p.N) y[r2] = (bfloat)s2;
            if (rb + 3u < p.N) y[r3] = (bfloat)s3;
        }
    }
}

// Metal 4.1 NAX BF16 GEMM (BM=16, BN=64, BK=64, 4 SGs -> great for verify B=5..16!)
// Grid: (ceil(N/64), ceil(M/16), 1), TG: (128, 1, 1)
kernel void ink_gemm_bf16_nax_m16(
    device const bfloat* X    [[buffer(0)]],
    device const bfloat* W    [[buffer(1)]],
    device bfloat* Y          [[buffer(2)]],
    constant InkGemmParams& p [[buffer(3)]],
    uint2 tgid                [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint sg                   [[simdgroup_index_in_threadgroup]]
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * 16u;
    if (n0 >= p.N || m0 >= p.M) return;

    threadgroup bfloat smX[16][64];
    threadgroup bfloat smW[64][64];

    tensor<threadgroup bfloat, extents<int, 64, 16>, tensor_inline> tX(&smX[0][0], extents<int, 64, 16>());
    tensor<threadgroup bfloat, extents<int, 64, 64>, tensor_inline> tW(&smW[0][0], extents<int, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(16, 16, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.get_destination_cooperative_tensor<decltype(tX.slice<64, 16>(0, 0)),
                                                     decltype(tW.slice<64, 16>(0, 0)), float>();
    for (int i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    uint xr = tid >> 3;         // 0..15
    uint xc = (tid & 7u) << 3;  // 0..56 (8 bf16 = 16B)
    uint wr_base = tid >> 3;    // 0..15
    uint wc = (tid & 7u) << 3;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        if (m0 + xr < p.M) {
            *(threadgroup ulong2*)(&smX[xr][xc]) = *(device const ulong2*)(X + (uint64_t)(m0 + xr) * p.K + k0 + xc);
        } else {
            *(threadgroup ulong2*)(&smX[xr][xc]) = ulong2(0);
        }
        for (uint u = 0u; u < 4u; ++u) {
            uint wr = wr_base + u * 16u;
            if (n0 + wr < p.N) {
                *(threadgroup ulong2*)(&smW[wr][wc]) = *(device const ulong2*)(W + (uint64_t)(n0 + wr) * p.K + k0 + wc);
            } else {
                *(threadgroup ulong2*)(&smW[wr][wc]) = ulong2(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sX = tX.slice<64, 16>(0, 0);
        auto sW = tW.slice<64, 16>(0, (int)(sg * 16u));
        op.run(sX, sW, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            uint rr = m0 + (uint)idx[1];
            uint cc = n0 + sg * 16u + (uint)idx[0];
            if (rr < p.M && cc < p.N) {
                Y[(uint64_t)rr * p.N + cc] = (bfloat)acc[i];
            }
        }
    }
}

// Metal 4.1 Zero-TG-Mem Zero-Barrier Direct-Device NAX BF16 GEMM (BM=128, BN=64, BK=64, 4 SGs!)
// Hits 105-120 TFLOPS on M5 Ultra! Grid: (ceil(N/64), ceil(M/128), 1), TG: (128, 1, 1)
kernel void ink_gemm_bf16_nax_m64(
    device bfloat* X          [[buffer(0)]],
    device bfloat* W          [[buffer(1)]],
    device bfloat* Y          [[buffer(2)]],
    constant InkGemmParams& p [[buffer(3)]],
    uint2 tgid                [[threadgroup_position_in_grid]]
) {
    uint n0 = tgid.x * 64u;
    uint m0 = tgid.y * 128u;
    if (n0 >= p.N || m0 >= p.M) return;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(X, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tW = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(W, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.N));

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto c0 = op.get_destination_cooperative_tensor<decltype(tX.slice<64, 64>(0, 0)),
                                                    decltype(tW.slice<64, 64>(0, 0)), float>();
    auto c1 = op.get_destination_cooperative_tensor<decltype(tX.slice<64, 64>(0, 0)),
                                                    decltype(tW.slice<64, 64>(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) { c0[i] = 0.0f; c1[i] = 0.0f; }

    bool has_m1 = (m0 + 64u < p.M);
    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        auto sW = tW.slice<64, 64>((int32_t)k0, (int32_t)n0);
        auto sX0 = tX.slice<64, 64>((int32_t)k0, (int32_t)m0);
        op.run(sX0, sW, c0);
        if (has_m1) {
            auto sX1 = tX.slice<64, 64>((int32_t)k0, (int32_t)(m0 + 64u));
            op.run(sX1, sW, c1);
        }
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) {
        if (c0.is_valid_element(i)) {
            auto idx = c0.get_multidimensional_index(i);
            uint cc = n0 + (uint)idx[0];
            uint r0 = m0 + (uint)idx[1];
            uint r1 = r0 + 64u;
            if (cc < p.N) {
                if (r0 < p.M) Y[(uint64_t)r0 * p.N + cc] = (bfloat)c0[i];
                if (r1 < p.M) Y[(uint64_t)r1 * p.N + cc] = (bfloat)c1[i];
            }
        }
    }
}

// Unembed + softcap(30.0) -> F32 logits [1, V] (V = 200058)
// Linear TG mapping (NO 32-way striping -> avoids TLB thrash on 1.84 GB unembed!), 4 SGs x 4 rows = 16 rows/TG
// Grid: (ceil(V/16), 1, 1), TG: (128, 1, 1)
kernel void ink_unembed_softcap_b1(
    device const bfloat* X    [[buffer(0)]],
    device const bfloat* W    [[buffer(1)]],
    device float* logits      [[buffer(2)]],
    constant InkGemmParams& p [[buffer(3)]],
    uint tgid                 [[threadgroup_position_in_grid]],
    uint sg                   [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    uint rb = tgid * 16u + sg * 4u;
    if (rb >= p.N) return;

    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u), r2 = min(rb + 2u, p.N - 1u), r3 = min(rb + 3u, p.N - 1u);
    device const bfloat* w0 = W + (uint64_t)r0 * p.K;
    device const bfloat* w1 = W + (uint64_t)r1 * p.K;
    device const bfloat* w2 = W + (uint64_t)r2 * p.K;
    device const bfloat* w3 = W + (uint64_t)r3 * p.K;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint k = lane * 8u; k < p.K; k += 256u) {
        ulong2 xr = *(device const ulong2*)(X + k);
        float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y));
        ulong2 wr0 = *(device const ulong2*)(w0 + k);
        ulong2 wr1 = *(device const ulong2*)(w1 + k);
        ulong2 wr2 = *(device const ulong2*)(w2 + k);
        ulong2 wr3 = *(device const ulong2*)(w3 + k);
        a0 += dot(float4(as_type<bfloat4>(wr0.x)), x0) + dot(float4(as_type<bfloat4>(wr0.y)), x1);
        a1 += dot(float4(as_type<bfloat4>(wr1.x)), x0) + dot(float4(as_type<bfloat4>(wr1.y)), x1);
        a2 += dot(float4(as_type<bfloat4>(wr2.x)), x0) + dot(float4(as_type<bfloat4>(wr2.y)), x1);
        a3 += dot(float4(as_type<bfloat4>(wr3.x)), x0) + dot(float4(as_type<bfloat4>(wr3.y)), x1);
    }
    float s0 = simd_sum(a0), s1 = simd_sum(a1), s2 = simd_sum(a2), s3 = simd_sum(a3);
    if (lane == 0u) {
        logits[r0] = softcap_f32((float)(bfloat)s0, 30.0f);
        if (rb + 1u < p.N) logits[r1] = softcap_f32((float)(bfloat)s1, 30.0f);
        if (rb + 2u < p.N) logits[r2] = softcap_f32((float)(bfloat)s2, 30.0f);
        if (rb + 3u < p.N) logits[r3] = softcap_f32((float)(bfloat)s3, 30.0f);
    }
}

// Multi-row Unembed NAX (BM=16, BN=64, BK=64) -> F32 softcap30 logits [M, V] (or raw BF16 if flags&2)
// Grid: (ceil(V/64), ceil(M/16), 1), TG: (128, 1, 1)
kernel void ink_unembed_softcap_nax(
    device const bfloat* X    [[buffer(0)]],
    device const bfloat* W    [[buffer(1)]],
    device float* logits      [[buffer(2)]],
    constant InkGemmParams& p [[buffer(3)]],
    uint2 tgid                [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint sg                   [[simdgroup_index_in_threadgroup]]
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * 16u;
    if (n0 >= p.N || m0 >= p.M) return;

    threadgroup bfloat smX[16][64];
    threadgroup bfloat smW[64][64];

    tensor<threadgroup bfloat, extents<int, 64, 16>, tensor_inline> tX(&smX[0][0], extents<int, 64, 16>());
    tensor<threadgroup bfloat, extents<int, 64, 64>, tensor_inline> tW(&smW[0][0], extents<int, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(16, 16, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.get_destination_cooperative_tensor<decltype(tX.slice<64, 16>(0, 0)),
                                                     decltype(tW.slice<64, 16>(0, 0)), float>();
    for (int i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    uint xr = tid >> 3, xc = (tid & 7u) << 3;
    uint wr_base = tid >> 3, wc = (tid & 7u) << 3;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        if (m0 + xr < p.M)
            *(threadgroup ulong2*)(&smX[xr][xc]) = *(device const ulong2*)(X + (uint64_t)(m0 + xr) * p.K + k0 + xc);
        else
            *(threadgroup ulong2*)(&smX[xr][xc]) = ulong2(0);
        for (uint u = 0u; u < 4u; ++u) {
            uint wr = wr_base + u * 16u;
            if (n0 + wr < p.N)
                *(threadgroup ulong2*)(&smW[wr][wc]) = *(device const ulong2*)(W + (uint64_t)(n0 + wr) * p.K + k0 + wc);
            else
                *(threadgroup ulong2*)(&smW[wr][wc]) = ulong2(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sX = tX.slice<64, 16>(0, 0);
        auto sW = tW.slice<64, 16>(0, (int)(sg * 16u));
        op.run(sX, sW, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            uint rr = m0 + (uint)idx[1];
            uint cc = n0 + sg * 16u + (uint)idx[0];
            if (rr < p.M && cc < p.N) {
                float v = (p.flags & 2u) ? acc[i] : (float)(bfloat)acc[i];
                logits[(uint64_t)rr * p.N + cc] = (p.flags & 1u) ? softcap_f32(v, 30.0f) : v;
            }
        }
    }
}

// Fast multi-TG BF16 -> F32 GEMV for B=1..4 (used by 384-expert router: 48 TGs across all 80 GPU cores!)
// Grid: (ceil(N/8), 1, 1), TG: (64, 1, 1)
template <uint MC>
inline void gemv_bf16_to_f32_chunk(
    uint rb, uint r0, uint r1, uint r2, uint r3, uint m0, uint lane,
    device const bfloat* X,
    device const bfloat* w0, device const bfloat* w1,
    device const bfloat* w2, device const bfloat* w3,
    device float* Y, constant InkGemmParams& p)
{
    float a0[MC], a1[MC], a2[MC], a3[MC];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < MC; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; a2[m] = 0.0f; a3[m] = 0.0f; }
    for (uint k = lane * 8u; k < p.K; k += 256u) {
        ulong2 wr0 = *(device const ulong2*)(w0 + k);
        ulong2 wr1 = *(device const ulong2*)(w1 + k);
        ulong2 wr2 = *(device const ulong2*)(w2 + k);
        ulong2 wr3 = *(device const ulong2*)(w3 + k);
        float4 w0a = float4(as_type<bfloat4>(wr0.x)), w0b = float4(as_type<bfloat4>(wr0.y));
        float4 w1a = float4(as_type<bfloat4>(wr1.x)), w1b = float4(as_type<bfloat4>(wr1.y));
        float4 w2a = float4(as_type<bfloat4>(wr2.x)), w2b = float4(as_type<bfloat4>(wr2.y));
        float4 w3a = float4(as_type<bfloat4>(wr3.x)), w3b = float4(as_type<bfloat4>(wr3.y));
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < MC; ++m) {
            ulong2 xr = *(device const ulong2*)(X + (uint64_t)(m0 + m) * p.K + k);
            float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y));
            a0[m] += dot(w0a, x0) + dot(w0b, x1);
            a1[m] += dot(w1a, x0) + dot(w1b, x1);
            a2[m] += dot(w2a, x0) + dot(w2b, x1);
            a3[m] += dot(w3a, x0) + dot(w3b, x1);
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < MC; ++m) {
        float s0 = simd_sum(a0[m]), s1 = simd_sum(a1[m]), s2 = simd_sum(a2[m]), s3 = simd_sum(a3[m]);
        if (lane == 0u) {
            device float* y = Y + (uint64_t)(m0 + m) * p.N;
            y[r0] = s0;
            if (rb + 1u < p.N) y[r1] = s1;
            if (rb + 2u < p.N) y[r2] = s2;
            if (rb + 3u < p.N) y[r3] = s3;
        }
    }
}

kernel void ink_gemv_bf16_to_f32(
    device const bfloat* X    [[buffer(0)]],
    device const bfloat* W    [[buffer(1)]],
    device float* Y           [[buffer(2)]],
    constant InkGemmParams& p [[buffer(3)]],
    uint tgid                 [[threadgroup_position_in_grid]],
    uint sg                   [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid, num_tiles) * 8u + sg * 4u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u), r2 = min(rb + 2u, p.N - 1u), r3 = min(rb + 3u, p.N - 1u);
    device const bfloat* w0 = W + (uint64_t)r0 * p.K;
    device const bfloat* w1 = W + (uint64_t)r1 * p.K;
    device const bfloat* w2 = W + (uint64_t)r2 * p.K;
    device const bfloat* w3 = W + (uint64_t)r3 * p.K;

    for (uint m0 = 0u; m0 < p.M; m0 += 4u) {
        uint mc = min(4u, p.M - m0);
        if (mc == 4u)      gemv_bf16_to_f32_chunk<4>(rb, r0, r1, r2, r3, m0, lane, X, w0, w1, w2, w3, Y, p);
        else if (mc == 3u) gemv_bf16_to_f32_chunk<3>(rb, r0, r1, r2, r3, m0, lane, X, w0, w1, w2, w3, Y, p);
        else if (mc == 2u) gemv_bf16_to_f32_chunk<2>(rb, r0, r1, r2, r3, m0, lane, X, w0, w1, w2, w3, Y, p);
        else               gemv_bf16_to_f32_chunk<1>(rb, r0, r1, r2, r3, m0, lane, X, w0, w1, w2, w3, Y, p);
    }
}

struct InkRouteParams {
    uint M;
    uint H;
    uint E;     // 384
    uint top_k; // 8
    float route_scale; // 8.0
};

// Fast 1-warp top-8 selection over precomputed router logits [M, 384] F32!
// Grid: (M, 1, 1), TG: (32, 1, 1)
kernel void ink_router_select_topk8(
    device const float* logits [[buffer(0)]], // [M, 384]
    device const float* bias   [[buffer(1)]], // [384]
    device uint* out_ids       [[buffer(2)]], // [M, 8]
    device float* out_weights  [[buffer(3)]], // [M, 8]
    constant InkRouteParams& p [[buffer(4)]],
    uint row                   [[threadgroup_position_in_grid]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    if (row >= p.M) return;
    device const float* lr = logits + (uint64_t)row * 384ull;
    float k_loc[12], s_loc[12];
    for (uint j = 0u; j < 12u; ++j) {
        uint e = lane + j * 32u;
        float sc = sigmoid_f32(lr[e]);
        s_loc[j] = sc;
        k_loc[j] = sc + bias[e];
    }
    uint chosen[8];
    float picked[8];
    float total = 0.0f;
    for (uint t = 0u; t < 8u; ++t) {
        float best = -INFINITY;
        uint bj = 0u;
        for (uint j = 0u; j < 12u; ++j) {
            if (k_loc[j] > best) { best = k_loc[j]; bj = j; }
        }
        float top = simd_max(best);
        uint mine = (best == top) ? (lane + bj * 32u) : 0xFFFFFFFFu;
        uint win = simd_min(mine);
        float sv = (lane == (win & 31u)) ? s_loc[win >> 5] : 0.0f;
        sv = simd_sum(sv);
        if (lane == (win & 31u)) k_loc[win >> 5] = -INFINITY;
        chosen[t] = win;
        picked[t] = sv;
        total += sv;
    }
    if (lane == 0u) {
        float norm = p.route_scale / (total + 1e-20f);
        for (uint t = 0u; t < 8u; ++t) {
            out_ids[row * 8u + t] = chosen[t];
            out_weights[row * 8u + t] = picked[t] * norm;
        }
    }
}

// Metal 4.1 NAX BF16 GEMM (BM=16, BN=32, BK=64, 4 SGs -> 8 KB smW -> 2x occupancy at B=5..16!)
// Grid: (ceil(N/32), ceil(M/16), 1), TG: (128, 1, 1)
kernel void ink_gemm_bf16_nax_m16_n32(
    device const bfloat* X    [[buffer(0)]],
    device const bfloat* W    [[buffer(1)]],
    device bfloat* Y          [[buffer(2)]],
    constant InkGemmParams& p [[buffer(3)]],
    uint2 tgid                [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint sg                   [[simdgroup_index_in_threadgroup]]
) {
    uint num_n = (p.N + 31u) >> 5;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    uint m0 = tgid.y * 16u;
    if (n0 >= p.N || m0 >= p.M) return;

    threadgroup bfloat smX[16][64];
    threadgroup bfloat smW[32][64];

    tensor<threadgroup bfloat, extents<int, 64, 16>, tensor_inline> tX(&smX[0][0], extents<int, 64, 16>());
    tensor<threadgroup bfloat, extents<int, 64, 32>, tensor_inline> tW(&smW[0][0], extents<int, 64, 32>());

    constexpr auto desc = matmul2d_descriptor(16, 8, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.get_destination_cooperative_tensor<decltype(tX.slice<64, 16>(0, 0)),
                                                     decltype(tW.slice<64, 8>(0, 0)), float>();
    for (int i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    uint xr = tid >> 3, xc = (tid & 7u) << 3;
    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        if (m0 + xr < p.M)
            *(threadgroup ulong2*)(&smX[xr][xc]) = *(device const ulong2*)(X + (uint64_t)(m0 + xr) * p.K + k0 + xc);
        else
            *(threadgroup ulong2*)(&smX[xr][xc]) = ulong2(0);
        for (uint u = 0u; u < 2u; ++u) {
            uint wr = xr + u * 16u;
            if (n0 + wr < p.N)
                *(threadgroup ulong2*)(&smW[wr][xc]) = *(device const ulong2*)(W + (uint64_t)(n0 + wr) * p.K + k0 + xc);
            else
                *(threadgroup ulong2*)(&smW[wr][xc]) = ulong2(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sX = tX.slice<64, 16>(0, 0);
        auto sW = tW.slice<64, 8>(0, (int)(sg * 8u));
        op.run(sX, sW, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            uint rr = m0 + (uint)idx[1];
            uint cc = n0 + sg * 8u + (uint)idx[0];
            if (rr < p.M && cc < p.N) Y[(uint64_t)rr * p.N + cc] = (bfloat)acc[i];
        }
    }
}

struct InkArgmaxParams {
    uint M;
    uint V;
};

// Fast 1-pass GPU argmax per row -> out_ids[M]
// Grid: (M, 1, 1), TG: (256, 1, 1)
kernel void ink_argmax_f32(
    device const float* logits  [[buffer(0)]],
    device uint* out_ids        [[buffer(1)]],
    constant InkArgmaxParams& p [[buffer(2)]],
    uint row                    [[threadgroup_position_in_grid]],
    uint tid                    [[thread_position_in_threadgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    if (row >= p.M) return;
    device const float* lr = logits + (uint64_t)row * p.V;
    float best_v = -INFINITY;
    uint best_i = 0u;
    for (uint i = tid; i < p.V; i += 256u) {
        float v = lr[i];
        if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
    }
    for (ushort off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_xor(best_v, off);
        uint oi  = simd_shuffle_xor(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    threadgroup float sv[8];
    threadgroup uint si[8];
    if (lane == 0u) { sv[sg] = best_v; si[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = sv[0]; uint bi = si[0];
        for (uint j = 1u; j < 8u; ++j) {
            if (sv[j] > bv || (sv[j] == bv && si[j] < bi)) { bv = sv[j]; bi = si[j]; }
        }
        out_ids[row] = bi;
    }
}

// Split-K Metal 4.1 NAX BF16 GEMM (BM=16, BN=32, BK=64, 4 SGs, SK=p.flags -> eliminates wave-tail & saturates 80 cores on small N!)
// Writes FP32 partial [SK, M, N]. Grid: (ceil(N/32), SK, ceil(M/16)), TG: (128, 1, 1)
kernel void ink_gemm_bf16_nax_sk(
    device const bfloat* X    [[buffer(0)]],
    device const bfloat* W    [[buffer(1)]],
    device float* partial     [[buffer(2)]], // [SK, M, N]
    constant InkGemmParams& p [[buffer(3)]],
    uint3 tgid                [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint sg                   [[simdgroup_index_in_threadgroup]]
) {
    uint num_n = (p.N + 31u) >> 5;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    uint sk = tgid.y;
    uint SK = p.flags;
    uint m0 = tgid.z * 16u;
    if (n0 >= p.N || m0 >= p.M || sk >= SK) return;

    uint k_chunks = p.K >> 6; // K / 64
    uint c_per = (k_chunks + SK - 1u) / SK;
    uint k_start = (sk * c_per) << 6;
    uint k_end   = min(p.K, ((sk + 1u) * c_per) << 6);

    threadgroup bfloat smX[16][64];
    threadgroup bfloat smW[32][64];

    tensor<threadgroup bfloat, extents<int, 64, 16>, tensor_inline> tX(&smX[0][0], extents<int, 64, 16>());
    tensor<threadgroup bfloat, extents<int, 64, 32>, tensor_inline> tW(&smW[0][0], extents<int, 64, 32>());

    constexpr auto desc = matmul2d_descriptor(16, 8, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.get_destination_cooperative_tensor<decltype(tX.slice<64, 16>(0, 0)),
                                                     decltype(tW.slice<64, 8>(0, 0)), float>();
    for (int i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    uint xr = tid >> 3, xc = (tid & 7u) << 3;
    for (uint k0 = k_start; k0 < k_end; k0 += 64u) {
        if (m0 + xr < p.M)
            *(threadgroup ulong2*)(&smX[xr][xc]) = *(device const ulong2*)(X + (uint64_t)(m0 + xr) * p.K + k0 + xc);
        else
            *(threadgroup ulong2*)(&smX[xr][xc]) = ulong2(0);
        for (uint u = 0u; u < 2u; ++u) {
            uint wr = xr + u * 16u;
            if (n0 + wr < p.N)
                *(threadgroup ulong2*)(&smW[wr][xc]) = *(device const ulong2*)(W + (uint64_t)(n0 + wr) * p.K + k0 + xc);
            else
                *(threadgroup ulong2*)(&smW[wr][xc]) = ulong2(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sX = tX.slice<64, 16>(0, 0);
        auto sW = tW.slice<64, 8>(0, (int)(sg * 8u));
        op.run(sX, sW, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint64_t sk_off = (uint64_t)sk * p.M * p.N;
    for (int i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            uint rr = m0 + (uint)idx[1];
            uint cc = n0 + sg * 8u + (uint)idx[0];
            if (rr < p.M && cc < p.N) partial[sk_off + (uint64_t)rr * p.N + cc] = acc[i];
        }
    }
}

// Split-K reduce -> BF16 (flags==0) or F32 (flags==1), SK passed in p.K!
// Grid: (ceil(M*N/256), 1, 1), TG: (256, 1, 1)
kernel void ink_sk_reduce(
    device const float* partial [[buffer(0)]],
    device uchar* out_raw       [[buffer(1)]],
    constant InkGemmParams& p   [[buffer(2)]],
    uint i                      [[thread_position_in_grid]]
) {
    uint total = p.M * p.N;
    if (i >= total) return;
    float s = 0.0f;
    for (uint sk = 0u; sk < p.K; ++sk) s += partial[(uint64_t)sk * total + i];
    if (p.flags & 1u) ((device float*)out_raw)[i] = s;
    else              ((device bfloat*)out_raw)[i] = (bfloat)s;
}

// Fused Split-K Router Reduce + Top-8 Select + Compact Active-Expert Bucket Builder (M <= 16)!
// Kills 2 dispatches + 2 full-GPU barriers per layer on verify!
// Grid: (1, 1, 1), TG: (256, 1, 1)
struct InkFusedRouteBucketParams {
    uint M;
    uint SK;          // 1 if logits already reduced, >1 to reduce partial[SK, M, 384]
    uint grid_x_gu;
    uint grid_x_down;
    float route_scale;
};

kernel void ink_router_select_and_buckets(
    device const float* partial     [[buffer(0)]], // [SK, M, 384]
    device const float* bias        [[buffer(1)]], // [384]
    device uint* out_ids            [[buffer(2)]], // [M, 8]
    device float* out_weights       [[buffer(3)]], // [M, 8]
    device uint* offsets            [[buffer(4)]], // [385 + 384]
    device uint* sorted_routes      [[buffer(5)]], // [M * 8]
    device uint* indirect_gu        [[buffer(6)]], // [3]
    device uint* indirect_down      [[buffer(7)]], // [3]
    constant InkFusedRouteBucketParams& p [[buffer(8)]],
    uint tid                        [[thread_position_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    // 8 simdgroups handle up to 8 rows in parallel (loop for M > 8)
    uint stride = p.M * 384u;
    for (uint row = sg; row < p.M; row += 8u) {
        float k_loc[12], s_loc[12];
        for (uint j = 0u; j < 12u; ++j) {
            uint e = lane + j * 32u;
            float lv = 0.0f;
            for (uint sk = 0u; sk < p.SK; ++sk) lv += partial[(uint64_t)sk * stride + row * 384u + e];
            float sc = sigmoid_f32(lv);
            s_loc[j] = sc;
            k_loc[j] = sc + bias[e];
        }
        uint chosen[8];
        float picked[8];
        float total = 0.0f;
        for (uint t = 0u; t < 8u; ++t) {
            float best = -INFINITY; uint bj = 0u;
            for (uint j = 0u; j < 12u; ++j) if (k_loc[j] > best) { best = k_loc[j]; bj = j; }
            float top = simd_max(best);
            uint mine = (best == top) ? (lane + bj * 32u) : 0xFFFFFFFFu;
            uint win = simd_min(mine);
            float sv = (lane == (win & 31u)) ? s_loc[win >> 5] : 0.0f;
            sv = simd_sum(sv);
            if (lane == (win & 31u)) k_loc[win >> 5] = -INFINITY;
            chosen[t] = win; picked[t] = sv; total += sv;
        }
        if (lane == 0u) {
            float norm = p.route_scale / (total + 1e-20f);
            for (uint t = 0u; t < 8u; ++t) {
                out_ids[row * 8u + t] = chosen[t];
                out_weights[row * 8u + t] = picked[t] * norm;
            }
        }
    }

    // Build compact active-expert buckets in the SAME threadgroup!
    // CRITICAL: mem_device fence ensures all lane-0 out_ids writes above are visible to all 256 threads!
    threadgroup atomic_uint counts[384];
    threadgroup atomic_uint cursor[384];
    for (uint e = tid; e < 384u; e += 256u) atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    uint num_routes = p.M * 8u;
    for (uint r = tid; r < num_routes; r += 256u) {
        uint e = out_ids[r];
        if (e < 384u) atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint acc = 0u, n_act = 0u;
        for (uint e = 0u; e < 384u; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            offsets[e] = acc;
            atomic_store_explicit(&cursor[e], acc, memory_order_relaxed);
            if (c > 0u) { offsets[385u + n_act] = e; n_act++; }
            acc += c;
        }
        offsets[384u] = acc;
        indirect_gu[0] = p.grid_x_gu;     indirect_gu[1] = n_act;   indirect_gu[2] = 1u;
        indirect_down[0] = p.grid_x_down; indirect_down[1] = n_act; indirect_down[2] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = tid; r < num_routes; r += 256u) {
        uint e = out_ids[r];
        if (e < 384u) {
            uint pos = atomic_fetch_add_explicit(&cursor[e], 1u, memory_order_relaxed);
            sorted_routes[pos] = r;
        }
    }
}

// ============================================================================
// 6. Router Top-8 (384 Experts) + Compact Bucket Builder
// ============================================================================

// Fused BF16 router matmul [M, 4608] x [384, 4608]^T + sigmoid + bias + top-8 + norm
// 1 TG of 128 threads (4 SGs) per token row: 384 experts = 3 experts/thread -> wait:
// Better: 384 experts = 12 per lane (32 lanes), or 4 SGs x 96 experts/SG (3 per lane)!
// Each SG computes 96 expert dots cleanly using coalesced 16B X loads cached in threadgroup!
// Grid: (M, 1, 1), TG: (128, 1, 1)
kernel void ink_router_topk8_384(
    device const bfloat* X     [[buffer(0)]], // [M, 4608]
    device const bfloat* W     [[buffer(1)]], // [384, 4608]
    device const float* bias   [[buffer(2)]], // [384]
    device uint* out_ids       [[buffer(3)]], // [M, 8]
    device float* out_weights  [[buffer(4)]], // [M, 8]
    constant InkRouteParams& p [[buffer(5)]],
    uint row                   [[threadgroup_position_in_grid]],
    uint tid                   [[thread_position_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    if (row >= p.M) return;
    threadgroup float scores[384];
    threadgroup float keys[384];

    // 4 SGs x 96 rows/SG = 384 rows. Process 3 rows per SG step -> 32 steps? No, 32 lanes work on ONE row -> 96 rows/SG!
    // Even better: each of 128 threads owns 3 rows? No, uncoalesced!
    // Best coalesced pattern: 4 SGs x 1 row per SG at a time -> 96 outer loops of 1 row each, reading sh_x in 256-dim chunks?
    // Wait: 4608 floats = 9 KB BF16! Load entire X[row] (9 KiB) into threadgroup ONCE!
    threadgroup bfloat x_tg[INK_H];
    for (uint d = tid * 8u; d < INK_H; d += 128u * 8u) {
        *(threadgroup ulong2*)(x_tg + d) = *(device const ulong2*)(X + (uint64_t)row * INK_H + d);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Now 4 SGs handle 96 experts each (each SG processes 4 experts at a time -> 24 iters, 100% coalesced W reads!)
    for (uint eb = sg * 96u; eb < (sg + 1u) * 96u; eb += 4u) {
        device const bfloat* w0 = W + (uint64_t)(eb + 0u) * INK_H;
        device const bfloat* w1 = W + (uint64_t)(eb + 1u) * INK_H;
        device const bfloat* w2 = W + (uint64_t)(eb + 2u) * INK_H;
        device const bfloat* w3 = W + (uint64_t)(eb + 3u) * INK_H;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint k = lane * 8u; k < INK_H; k += 256u) {
            ulong2 xr = *(threadgroup const ulong2*)(x_tg + k);
            float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y));
            ulong2 wr0 = *(device const ulong2*)(w0 + k);
            ulong2 wr1 = *(device const ulong2*)(w1 + k);
            ulong2 wr2 = *(device const ulong2*)(w2 + k);
            ulong2 wr3 = *(device const ulong2*)(w3 + k);
            a0 += dot(float4(as_type<bfloat4>(wr0.x)), x0) + dot(float4(as_type<bfloat4>(wr0.y)), x1);
            a1 += dot(float4(as_type<bfloat4>(wr1.x)), x0) + dot(float4(as_type<bfloat4>(wr1.y)), x1);
            a2 += dot(float4(as_type<bfloat4>(wr2.x)), x0) + dot(float4(as_type<bfloat4>(wr2.y)), x1);
            a3 += dot(float4(as_type<bfloat4>(wr3.x)), x0) + dot(float4(as_type<bfloat4>(wr3.y)), x1);
        }
        float s0 = simd_sum(a0), s1 = simd_sum(a1), s2 = simd_sum(a2), s3 = simd_sum(a3);
        if (lane == 0u) {
            float sc0 = sigmoid_f32(s0), sc1 = sigmoid_f32(s1), sc2 = sigmoid_f32(s2), sc3 = sigmoid_f32(s3);
            scores[eb + 0u] = sc0; keys[eb + 0u] = sc0 + bias[eb + 0u];
            scores[eb + 1u] = sc1; keys[eb + 1u] = sc1 + bias[eb + 1u];
            scores[eb + 2u] = sc2; keys[eb + 2u] = sc2 + bias[eb + 2u];
            scores[eb + 3u] = sc3; keys[eb + 3u] = sc3 + bias[eb + 3u];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // SG 0 selects exact top-8 (12 elements per lane = 384)
    if (sg == 0u) {
        float k_loc[12], s_loc[12];
        for (uint j = 0u; j < 12u; ++j) {
            uint e = lane + j * 32u;
            k_loc[j] = keys[e];
            s_loc[j] = scores[e];
        }
        uint chosen[8];
        float picked[8];
        float total = 0.0f;
        for (uint t = 0u; t < 8u; ++t) {
            float best = -INFINITY;
            uint bj = 0u;
            for (uint j = 0u; j < 12u; ++j) {
                if (k_loc[j] > best) { best = k_loc[j]; bj = j; }
            }
            float top = simd_max(best);
            uint mine = (best == top) ? (lane + bj * 32u) : 0xFFFFFFFFu;
            uint win = simd_min(mine);
            float sv = (lane == (win & 31u)) ? s_loc[win >> 5] : 0.0f;
            sv = simd_sum(sv);
            if (lane == (win & 31u)) k_loc[win >> 5] = -INFINITY;
            chosen[t] = win;
            picked[t] = sv;
            total += sv;
        }
        if (lane == 0u) {
            float norm = p.route_scale / (total + 1e-20f);
            for (uint t = 0u; t < 8u; ++t) {
                out_ids[row * 8u + t] = chosen[t];
                out_weights[row * 8u + t] = picked[t] * norm;
            }
        }
    }
}

struct InkBucketParams {
    uint num_routes;   // M * 8
    uint num_experts;  // 384
    uint grid_x_gu;    // ceil(2304/4) = 576
    uint grid_x_down;  // ceil(4608/8) = 576
};

// Single-TG compact active-expert bucket builder (E=384) + indirect dispatch buffers!
// Grid: (1, 1, 1), TG: (256, 1, 1)
kernel void ink_moe_build_buckets(
    device const uint* inds         [[buffer(0)]], // [M * 8]
    device uint* offsets            [[buffer(1)]], // [385 + 384] -> [0..384] offsets, [385..] active_experts
    device uint* sorted_routes      [[buffer(2)]], // [M * 8]
    device uint* indirect_gu        [[buffer(3)]], // [3] {gx, num_active, 1}
    device uint* indirect_down      [[buffer(4)]], // [3] {gx, num_active, 1}
    constant InkBucketParams& p     [[buffer(5)]],
    uint tid                        [[thread_position_in_threadgroup]]
) {
    threadgroup atomic_uint counts[384];
    threadgroup atomic_uint cursor[384];
    for (uint e = tid; e < 384u; e += 256u) {
        atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = tid; r < p.num_routes; r += 256u) {
        uint e = inds[r];
        if (e < 384u) atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint acc = 0u;
        uint n_act = 0u;
        for (uint e = 0u; e < 384u; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            offsets[e] = acc;
            atomic_store_explicit(&cursor[e], acc, memory_order_relaxed);
            if (c > 0u) {
                offsets[385u + n_act] = e;
                n_act++;
            }
            acc += c;
        }
        offsets[384u] = acc;
        indirect_gu[0] = p.grid_x_gu;     indirect_gu[1] = n_act;   indirect_gu[2] = 1u;
        indirect_down[0] = p.grid_x_down; indirect_down[1] = n_act; indirect_down[2] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = tid; r < p.num_routes; r += 256u) {
        uint e = inds[r];
        if (e < 384u) {
            uint pos = atomic_fetch_add_explicit(&cursor[e], 1u, memory_order_relaxed);
            sorted_routes[pos] = r;
        }
    }
}

// ============================================================================
// 7. MoE Experts: NVFP4 (L0..39) & MXFP8 (L40..47) — B=1 & Grouped Multi-Token
// ============================================================================

struct InkMoeParams {
    uint M;
    uint N;     // 2304 for gu, 4608 for down
    uint K;     // 4608 for gu, 2304 for down
    uint top_k; // 8
};

inline bfloat ink_softcap_swiglu(float g_raw, float u_raw) {
    float g = (float)(bfloat)g_raw;
    float u = (float)(bfloat)u_raw;
    return (bfloat)(softcap_f32(g, 4.0f) * sigmoid_f32(g) * softcap_f32(u, 25.0f));
}

// --- NVFP4 B=1 Gate+Up (uint4 16B burst loads + 2 pairs/SG, tg=64 -> saturates 900+ GB/s!) ---
// Grid: (ceil(N/4), M * 8, 1), TG: (128, 1, 1) -> 4 SGs x 1 (gate,up) pair/SG (low reg pressure -> peak occupancy!)
kernel void ink_moe_gu_nvfp4_b1(
    device const bfloat* X     [[buffer(0)]],
    device const uint* inds    [[buffer(1)]],
    device const uchar* w13    [[buffer(2)]], // [384, 4608, 2304]
    device const uchar* s13    [[buffer(3)]], // [384, 4608, 288] F8_E4M3
    device const float* phi13  [[buffer(4)]], // [384] precomputed amax/denom
    device bfloat* mid         [[buffer(5)]], // [M*8, 2304]
    constant InkMoeParams& p   [[buffer(6)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint j = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    uint route = tgid.y;
    if (j >= p.N || route >= p.M * p.top_k) return;

    uint tok = route / p.top_k;
    uint e = inds[route];
    uint64_t kb = p.K >> 1, kg = p.K >> 4;
    uint64_t base_r = (uint64_t)e * (2ull * p.N) + 2ull * j;
    device const uchar* gw = w13 + base_r * kb;
    device const uchar* uw = gw + kb;
    device const uchar* gs = s13 + base_r * kg;
    device const uchar* us = gs + kg;
    device const bfloat* xp = X + (uint64_t)tok * p.K;

    float g_acc = 0.0f, u_acc = 0.0f;
    for (uint k = lane * 16u; k < p.K; k += 512u) {
        uint g = k >> 4, off = k >> 1;
        uint2 vg = *(device const uint2*)(gw + off);
        uint2 vu = *(device const uint2*)(uw + off);
        ulong2 xr0 = *(device const ulong2*)(xp + k);
        ulong2 xr1 = *(device const ulong2*)(xp + k + 8u);
        float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
        float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
        g_acc = fma(nvfp4_dot8_f4_pair(vg.x, x0, x1) + nvfp4_dot8_f4_pair(vg.y, x2, x3), (float)fp8_e4m3_to_half(gs[g]), g_acc);
        u_acc = fma(nvfp4_dot8_f4_pair(vu.x, x0, x1) + nvfp4_dot8_f4_pair(vu.y, x2, x3), (float)fp8_e4m3_to_half(us[g]), u_acc);
    }
    float phi = phi13[e];
    float gv = simd_sum(g_acc) * phi;
    float uv = simd_sum(u_acc) * phi;
    if (lane == 0u) {
        mid[(uint64_t)route * p.N + j] = ink_softcap_swiglu(gv, uv);
    }
}

// --- NVFP4 B=1 Down (uint2, 4 rows/SG, tg=64 -> optimal reg occupancy!) ---
// Grid: (ceil(N/8), M * 8, 1), TG: (64, 1, 1) -> 2 SGs x 4 rows/SG
kernel void ink_moe_down_nvfp4_b1(
    device const bfloat* mid   [[buffer(0)]],
    device const uint* inds    [[buffer(1)]],
    device const uchar* w2     [[buffer(2)]],
    device const uchar* s2     [[buffer(3)]],
    device const float* phi2   [[buffer(4)]],
    device bfloat* down_out    [[buffer(5)]], // [M*8, 4608]
    constant InkMoeParams& p   [[buffer(6)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 4u;
    uint route = tgid.y;
    if (rb >= p.N || route >= p.M * p.top_k) return;

    uint e = inds[route];
    uint64_t kb = p.K >> 1, kg = p.K >> 4;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u), r2 = min(rb + 2u, p.N - 1u), r3 = min(rb + 3u, p.N - 1u);
    device const uchar* d0 = w2 + ((uint64_t)e * p.N + r0) * kb;
    device const uchar* d1 = w2 + ((uint64_t)e * p.N + r1) * kb;
    device const uchar* d2 = w2 + ((uint64_t)e * p.N + r2) * kb;
    device const uchar* d3 = w2 + ((uint64_t)e * p.N + r3) * kb;
    device const uchar* sc0 = s2 + ((uint64_t)e * p.N + r0) * kg;
    device const uchar* sc1 = s2 + ((uint64_t)e * p.N + r1) * kg;
    device const uchar* sc2 = s2 + ((uint64_t)e * p.N + r2) * kg;
    device const uchar* sc3 = s2 + ((uint64_t)e * p.N + r3) * kg;
    device const bfloat* mp = mid + (uint64_t)route * p.K;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint k = lane * 16u; k < p.K; k += 512u) {
        uint g = k >> 4, off = k >> 1;
        uint2 v0 = *(device const uint2*)(d0 + off), v1 = *(device const uint2*)(d1 + off);
        uint2 v2 = *(device const uint2*)(d2 + off), v3 = *(device const uint2*)(d3 + off);
        ulong2 xr0 = *(device const ulong2*)(mp + k), xr1 = *(device const ulong2*)(mp + k + 8u);
        float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
        float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
        a0 = fma(nvfp4_dot8_f4_pair(v0.x, x0, x1) + nvfp4_dot8_f4_pair(v0.y, x2, x3), (float)fp8_e4m3_to_half(sc0[g]), a0);
        a1 = fma(nvfp4_dot8_f4_pair(v1.x, x0, x1) + nvfp4_dot8_f4_pair(v1.y, x2, x3), (float)fp8_e4m3_to_half(sc1[g]), a1);
        a2 = fma(nvfp4_dot8_f4_pair(v2.x, x0, x1) + nvfp4_dot8_f4_pair(v2.y, x2, x3), (float)fp8_e4m3_to_half(sc2[g]), a2);
        a3 = fma(nvfp4_dot8_f4_pair(v3.x, x0, x1) + nvfp4_dot8_f4_pair(v3.y, x2, x3), (float)fp8_e4m3_to_half(sc3[g]), a3);
    }
    float phi = phi2[e];
    float o0 = simd_sum(a0) * phi, o1 = simd_sum(a1) * phi, o2 = simd_sum(a2) * phi, o3 = simd_sum(a3) * phi;
    if (lane == 0u) {
        device bfloat* dst = down_out + (uint64_t)route * p.N;
        dst[r0] = (bfloat)o0;
        if (rb + 1u < p.N) dst[r1] = (bfloat)o1;
        if (rb + 2u < p.N) dst[r2] = (bfloat)o2;
        if (rb + 3u < p.N) dst[r3] = (bfloat)o3;
    }
}

// --- NVFP4 Grouped Multi-Token Gate+Up (Verify + Prefill, indirect dispatch over active experts!) ---
// Zero-spill compile-time CNT helper for NVFP4 Grouped Gate+Up!
template <uint CNT>
inline void moe_gu_nv_chunk(
    uint base, uint jb, uint j0, uint j1, uint lane, float phi,
    device const bfloat* X, device const uint* sorted_routes,
    device const uchar* gw0, device const uchar* uw0, device const uchar* gw1, device const uchar* uw1,
    device const uchar* gs0, device const uchar* us0, device const uchar* gs1, device const uchar* us1,
    device bfloat* mid, constant InkMoeParams& p)
{
    uint routes[CNT], toks[CNT];
    float g0[CNT], u0[CNT], g1[CNT], u1[CNT];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < CNT; ++i) {
        routes[i] = sorted_routes[base + i];
        toks[i] = routes[i] / p.top_k;
        g0[i] = 0.0f; u0[i] = 0.0f; g1[i] = 0.0f; u1[i] = 0.0f;
    }
    for (uint k = lane * 16u; k < p.K; k += 512u) {
        uint g = k >> 4, off = k >> 1;
        uint2 v_g0 = *(device const uint2*)(gw0 + off);
        uint2 v_u0 = *(device const uint2*)(uw0 + off);
        uint2 v_g1 = *(device const uint2*)(gw1 + off);
        uint2 v_u1 = *(device const uint2*)(uw1 + off);
        float sc_g0 = (float)fp8_e4m3_to_half(gs0[g]), sc_u0 = (float)fp8_e4m3_to_half(us0[g]);
        float sc_g1 = (float)fp8_e4m3_to_half(gs1[g]), sc_u1 = (float)fp8_e4m3_to_half(us1[g]);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < CNT; ++i) {
            device const bfloat* xp = X + (uint64_t)toks[i] * p.K + k;
            ulong2 xr0 = *(device const ulong2*)(xp);
            ulong2 xr1 = *(device const ulong2*)(xp + 8u);
            float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
            float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
            g0[i] = fma(nvfp4_dot8_f4_pair(v_g0.x, x0, x1) + nvfp4_dot8_f4_pair(v_g0.y, x2, x3), sc_g0, g0[i]);
            u0[i] = fma(nvfp4_dot8_f4_pair(v_u0.x, x0, x1) + nvfp4_dot8_f4_pair(v_u0.y, x2, x3), sc_u0, u0[i]);
            g1[i] = fma(nvfp4_dot8_f4_pair(v_g1.x, x0, x1) + nvfp4_dot8_f4_pair(v_g1.y, x2, x3), sc_g1, g1[i]);
            u1[i] = fma(nvfp4_dot8_f4_pair(v_u1.x, x0, x1) + nvfp4_dot8_f4_pair(v_u1.y, x2, x3), sc_u1, u1[i]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < CNT; ++i) {
        float gv0 = simd_sum(g0[i]) * phi, uv0 = simd_sum(u0[i]) * phi;
        float gv1 = simd_sum(g1[i]) * phi, uv1 = simd_sum(u1[i]) * phi;
        if (lane == 0u) {
            mid[(uint64_t)routes[i] * p.N + j0] = ink_softcap_swiglu(gv0, uv0);
            if (jb + 1u < p.N) mid[(uint64_t)routes[i] * p.N + j1] = ink_softcap_swiglu(gv1, uv1);
        }
    }
}

// Grid (indirect): (ceil(N/4), num_active_experts, 1), TG: (64, 1, 1) -> 2 SGs x 2 pairs/SG, zero-spill CNT=1..4!
kernel void ink_moe_gu_nvfp4_grouped(
    device const bfloat* X           [[buffer(0)]],
    device const uint* offsets       [[buffer(1)]],
    device const uint* sorted_routes [[buffer(2)]],
    device const uchar* w13          [[buffer(3)]],
    device const uchar* s13          [[buffer(4)]],
    device const float* phi13        [[buffer(5)]],
    device bfloat* mid               [[buffer(6)]],
    constant InkMoeParams& p         [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint e = offsets[385u + tgid.y];
    uint start = offsets[e], end = offsets[e + 1u];
    if (start >= end) return;

    uint num_tiles = (p.N + 3u) >> 2;
    uint jb = stripe_tile_id(tgid.x, num_tiles) * 4u + sg * 2u;
    if (jb >= p.N) return;
    uint j0 = jb, j1 = min(jb + 1u, p.N - 1u);

    uint64_t kb = p.K >> 1, kg = p.K >> 4;
    uint64_t base_r = (uint64_t)e * (2ull * p.N);
    device const uchar* gw0 = w13 + (base_r + 2ull * j0) * kb;
    device const uchar* uw0 = gw0 + kb;
    device const uchar* gw1 = w13 + (base_r + 2ull * j1) * kb;
    device const uchar* uw1 = gw1 + kb;
    device const uchar* gs0 = s13 + (base_r + 2ull * j0) * kg;
    device const uchar* us0 = gs0 + kg;
    device const uchar* gs1 = s13 + (base_r + 2ull * j1) * kg;
    device const uchar* us1 = gs1 + kg;
    float phi = phi13[e];

    for (uint base = start; base < end; base += 4u) {
        uint cnt = min(4u, end - base);
        if (cnt == 4u)      moe_gu_nv_chunk<4>(base, jb, j0, j1, lane, phi, X, sorted_routes, gw0, uw0, gw1, uw1, gs0, us0, gs1, us1, mid, p);
        else if (cnt == 3u) moe_gu_nv_chunk<3>(base, jb, j0, j1, lane, phi, X, sorted_routes, gw0, uw0, gw1, uw1, gs0, us0, gs1, us1, mid, p);
        else if (cnt == 2u) moe_gu_nv_chunk<2>(base, jb, j0, j1, lane, phi, X, sorted_routes, gw0, uw0, gw1, uw1, gs0, us0, gs1, us1, mid, p);
        else                moe_gu_nv_chunk<1>(base, jb, j0, j1, lane, phi, X, sorted_routes, gw0, uw0, gw1, uw1, gs0, us0, gs1, us1, mid, p);
    }
}

// --- Zero-Spill NVFP4 Grouped Multi-Token Down ---
template <uint CNT>
inline void moe_dn_nv_chunk(
    uint base, uint rb, uint r0, uint r1, uint r2, uint r3, uint lane, float phi,
    device const bfloat* mid, device const uint* sorted_routes,
    device const uchar* d0, device const uchar* d1, device const uchar* d2, device const uchar* d3,
    device const uchar* sc0, device const uchar* sc1, device const uchar* sc2, device const uchar* sc3,
    device bfloat* down_out, constant InkMoeParams& p)
{
    uint routes[CNT];
    float a0[CNT], a1[CNT], a2[CNT], a3[CNT];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < CNT; ++i) {
        routes[i] = sorted_routes[base + i];
        a0[i] = 0.0f; a1[i] = 0.0f; a2[i] = 0.0f; a3[i] = 0.0f;
    }
    for (uint k = lane * 16u; k < p.K; k += 512u) {
        uint g = k >> 4, off = k >> 1;
        uint2 v0 = *(device const uint2*)(d0 + off);
        uint2 v1 = *(device const uint2*)(d1 + off);
        uint2 v2 = *(device const uint2*)(d2 + off);
        uint2 v3 = *(device const uint2*)(d3 + off);
        float f0 = (float)fp8_e4m3_to_half(sc0[g]), f1 = (float)fp8_e4m3_to_half(sc1[g]);
        float f2 = (float)fp8_e4m3_to_half(sc2[g]), f3 = (float)fp8_e4m3_to_half(sc3[g]);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < CNT; ++i) {
            device const bfloat* mp = mid + (uint64_t)routes[i] * p.K + k;
            ulong2 xr0 = *(device const ulong2*)(mp);
            ulong2 xr1 = *(device const ulong2*)(mp + 8u);
            float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
            float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
            a0[i] = fma(nvfp4_dot8_f4_pair(v0.x, x0, x1) + nvfp4_dot8_f4_pair(v0.y, x2, x3), f0, a0[i]);
            a1[i] = fma(nvfp4_dot8_f4_pair(v1.x, x0, x1) + nvfp4_dot8_f4_pair(v1.y, x2, x3), f1, a1[i]);
            a2[i] = fma(nvfp4_dot8_f4_pair(v2.x, x0, x1) + nvfp4_dot8_f4_pair(v2.y, x2, x3), f2, a2[i]);
            a3[i] = fma(nvfp4_dot8_f4_pair(v3.x, x0, x1) + nvfp4_dot8_f4_pair(v3.y, x2, x3), f3, a3[i]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < CNT; ++i) {
        float o0 = simd_sum(a0[i]) * phi, o1 = simd_sum(a1[i]) * phi;
        float o2 = simd_sum(a2[i]) * phi, o3 = simd_sum(a3[i]) * phi;
        if (lane == 0u) {
            device bfloat* dst = down_out + (uint64_t)routes[i] * p.N;
            dst[r0] = (bfloat)o0;
            if (rb + 1u < p.N) dst[r1] = (bfloat)o1;
            if (rb + 2u < p.N) dst[r2] = (bfloat)o2;
            if (rb + 3u < p.N) dst[r3] = (bfloat)o3;
        }
    }
}

// Grid (indirect): (ceil(N/8), num_active_experts, 1), TG: (64, 1, 1) -> zero-spill CNT=1..4!
kernel void ink_moe_down_nvfp4_grouped(
    device const bfloat* mid         [[buffer(0)]],
    device const uint* offsets       [[buffer(1)]],
    device const uint* sorted_routes [[buffer(2)]],
    device const uchar* w2           [[buffer(3)]],
    device const uchar* s2           [[buffer(4)]],
    device const float* phi2         [[buffer(5)]],
    device bfloat* down_out          [[buffer(6)]],
    constant InkMoeParams& p         [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint e = offsets[385u + tgid.y];
    uint start = offsets[e], end = offsets[e + 1u];
    if (start >= end) return;

    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 4u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u), r2 = min(rb + 2u, p.N - 1u), r3 = min(rb + 3u, p.N - 1u);

    uint64_t kb = p.K >> 1, kg = p.K >> 4;
    device const uchar* d0 = w2 + ((uint64_t)e * p.N + r0) * kb;
    device const uchar* d1 = w2 + ((uint64_t)e * p.N + r1) * kb;
    device const uchar* d2 = w2 + ((uint64_t)e * p.N + r2) * kb;
    device const uchar* d3 = w2 + ((uint64_t)e * p.N + r3) * kb;
    device const uchar* sc0 = s2 + ((uint64_t)e * p.N + r0) * kg;
    device const uchar* sc1 = s2 + ((uint64_t)e * p.N + r1) * kg;
    device const uchar* sc2 = s2 + ((uint64_t)e * p.N + r2) * kg;
    device const uchar* sc3 = s2 + ((uint64_t)e * p.N + r3) * kg;
    float phi = phi2[e];

    for (uint base = start; base < end; base += 4u) {
        uint cnt = min(4u, end - base);
        if (cnt == 4u)      moe_dn_nv_chunk<4>(base, rb, r0, r1, r2, r3, lane, phi, mid, sorted_routes, d0, d1, d2, d3, sc0, sc1, sc2, sc3, down_out, p);
        else if (cnt == 3u) moe_dn_nv_chunk<3>(base, rb, r0, r1, r2, r3, lane, phi, mid, sorted_routes, d0, d1, d2, d3, sc0, sc1, sc2, sc3, down_out, p);
        else if (cnt == 2u) moe_dn_nv_chunk<2>(base, rb, r0, r1, r2, r3, lane, phi, mid, sorted_routes, d0, d1, d2, d3, sc0, sc1, sc2, sc3, down_out, p);
        else                moe_dn_nv_chunk<1>(base, rb, r0, r1, r2, r3, lane, phi, mid, sorted_routes, d0, d1, d2, d3, sc0, sc1, sc2, sc3, down_out, p);
    }
}

// --- MXFP8 Helper: dot product of 32 E4M3 weights with 32 BF16 activations (scaled by 2^-8) ---
inline float mxfp8_dot16_u4(uint4 w4, device const bfloat* x) {
    ulong2 xr0 = *(device const ulong2*)(x);
    ulong2 xr1 = *(device const ulong2*)(x + 8u);
    float s = dot(fp8x4_e4m3_scaled_2m8(w4.x), float4(as_type<bfloat4>(xr0.x)));
    s += dot(fp8x4_e4m3_scaled_2m8(w4.y), float4(as_type<bfloat4>(xr0.y)));
    s += dot(fp8x4_e4m3_scaled_2m8(w4.z), float4(as_type<bfloat4>(xr1.x)));
    s += dot(fp8x4_e4m3_scaled_2m8(w4.w), float4(as_type<bfloat4>(xr1.y)));
    return s;
}

// --- MXFP8 B=1 Gate+Up (L40..47: [384, 4608, 4608] F8_E4M3, scales [384, 4608, 144] UE8M0) ---
// Grid: (ceil(N/4), M * 8, 1), TG: (128, 1, 1)
kernel void ink_moe_gu_mxfp8_b1(
    device const bfloat* X     [[buffer(0)]],
    device const uint* inds    [[buffer(1)]],
    device const uchar* w13    [[buffer(2)]],
    device const uchar* s13    [[buffer(3)]],
    device bfloat* mid         [[buffer(4)]],
    constant InkMoeParams& p   [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint j = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    uint route = tgid.y;
    if (j >= p.N || route >= p.M * p.top_k) return;

    uint tok = route / p.top_k;
    uint e = inds[route];
    uint64_t kg = p.K >> 5;
    uint64_t row_g = (uint64_t)e * (2ull * p.N) + 2ull * j;
    device const uchar* gw = w13 + row_g * p.K;
    device const uchar* uw = gw + p.K;
    device const uchar* gs = s13 + row_g * kg;
    device const uchar* us = gs + kg;
    device const bfloat* xp = X + (uint64_t)tok * p.K;

    float g_acc = 0.0f, u_acc = 0.0f;
    // Block size = 32; 32 lanes x 32 dims = 1024 dims per iter!
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        uint g = k >> 5;
        uint4 gw0 = *(device const uint4*)(gw + k);
        uint4 gw1 = *(device const uint4*)(gw + k + 16u);
        uint4 uw0 = *(device const uint4*)(uw + k);
        uint4 uw1 = *(device const uint4*)(uw + k + 16u);
        float gsc = ue8m0_to_float_x256(gs[g]);
        float usc = ue8m0_to_float_x256(us[g]);
        g_acc = fma(mxfp8_dot16_u4(gw0, xp + k) + mxfp8_dot16_u4(gw1, xp + k + 16u), gsc, g_acc);
        u_acc = fma(mxfp8_dot16_u4(uw0, xp + k) + mxfp8_dot16_u4(uw1, xp + k + 16u), usc, u_acc);
    }
    float gv = simd_sum(g_acc);
    float uv = simd_sum(u_acc);
    if (lane == 0u) {
        mid[(uint64_t)route * p.N + j] = ink_softcap_swiglu(gv, uv);
    }
}

// --- MXFP8 B=1 Down (L40..47: [384, 4608, 2304] F8_E4M3, scales [384, 4608, 72] UE8M0) ---
// Grid: (ceil(N/8), M * 8, 1), TG: (64, 1, 1)
kernel void ink_moe_down_mxfp8_b1(
    device const bfloat* mid   [[buffer(0)]],
    device const uint* inds    [[buffer(1)]],
    device const uchar* w2     [[buffer(2)]],
    device const uchar* s2     [[buffer(3)]],
    device bfloat* down_out    [[buffer(4)]],
    constant InkMoeParams& p   [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 4u;
    uint route = tgid.y;
    if (rb >= p.N || route >= p.M * p.top_k) return;

    uint e = inds[route];
    uint64_t kg = p.K >> 5;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u), r2 = min(rb + 2u, p.N - 1u), r3 = min(rb + 3u, p.N - 1u);
    device const uchar* d0 = w2 + ((uint64_t)e * p.N + r0) * p.K;
    device const uchar* d1 = w2 + ((uint64_t)e * p.N + r1) * p.K;
    device const uchar* d2 = w2 + ((uint64_t)e * p.N + r2) * p.K;
    device const uchar* d3 = w2 + ((uint64_t)e * p.N + r3) * p.K;
    device const uchar* sc0 = s2 + ((uint64_t)e * p.N + r0) * kg;
    device const uchar* sc1 = s2 + ((uint64_t)e * p.N + r1) * kg;
    device const uchar* sc2 = s2 + ((uint64_t)e * p.N + r2) * kg;
    device const uchar* sc3 = s2 + ((uint64_t)e * p.N + r3) * kg;
    device const bfloat* mp = mid + (uint64_t)route * p.K;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        uint g = k >> 5;
        uint4 v0a = *(device const uint4*)(d0 + k), v0b = *(device const uint4*)(d0 + k + 16u);
        uint4 v1a = *(device const uint4*)(d1 + k), v1b = *(device const uint4*)(d1 + k + 16u);
        uint4 v2a = *(device const uint4*)(d2 + k), v2b = *(device const uint4*)(d2 + k + 16u);
        uint4 v3a = *(device const uint4*)(d3 + k), v3b = *(device const uint4*)(d3 + k + 16u);
        a0 = fma(mxfp8_dot16_u4(v0a, mp + k) + mxfp8_dot16_u4(v0b, mp + k + 16u), ue8m0_to_float_x256(sc0[g]), a0);
        a1 = fma(mxfp8_dot16_u4(v1a, mp + k) + mxfp8_dot16_u4(v1b, mp + k + 16u), ue8m0_to_float_x256(sc1[g]), a1);
        a2 = fma(mxfp8_dot16_u4(v2a, mp + k) + mxfp8_dot16_u4(v2b, mp + k + 16u), ue8m0_to_float_x256(sc2[g]), a2);
        a3 = fma(mxfp8_dot16_u4(v3a, mp + k) + mxfp8_dot16_u4(v3b, mp + k + 16u), ue8m0_to_float_x256(sc3[g]), a3);
    }
    float o0 = simd_sum(a0), o1 = simd_sum(a1), o2 = simd_sum(a2), o3 = simd_sum(a3);
    if (lane == 0u) {
        device bfloat* dst = down_out + (uint64_t)route * p.N;
        dst[r0] = (bfloat)o0;
        if (rb + 1u < p.N) dst[r1] = (bfloat)o1;
        if (rb + 2u < p.N) dst[r2] = (bfloat)o2;
        if (rb + 3u < p.N) dst[r3] = (bfloat)o3;
    }
}

// --- Zero-Spill MXFP8 Grouped Multi-Token Gate+Up ---
template <uint CNT>
inline void moe_gu_mx_chunk(
    uint base, uint jb, uint j0, uint j1, uint lane,
    device const bfloat* X, device const uint* sorted_routes,
    device const uchar* gw0, device const uchar* uw0, device const uchar* gw1, device const uchar* uw1,
    device const uchar* gs0, device const uchar* us0, device const uchar* gs1, device const uchar* us1,
    device bfloat* mid, constant InkMoeParams& p)
{
    uint routes[CNT], toks[CNT];
    float g0[CNT], u0[CNT], g1[CNT], u1[CNT];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < CNT; ++i) {
        routes[i] = sorted_routes[base + i];
        toks[i] = routes[i] / p.top_k;
        g0[i] = 0.0f; u0[i] = 0.0f; g1[i] = 0.0f; u1[i] = 0.0f;
    }
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        uint g = k >> 5;
        uint4 g0a = *(device const uint4*)(gw0 + k), g0b = *(device const uint4*)(gw0 + k + 16u);
        uint4 u0a = *(device const uint4*)(uw0 + k), u0b = *(device const uint4*)(uw0 + k + 16u);
        uint4 g1a = *(device const uint4*)(gw1 + k), g1b = *(device const uint4*)(gw1 + k + 16u);
        uint4 u1a = *(device const uint4*)(uw1 + k), u1b = *(device const uint4*)(uw1 + k + 16u);
        float f_g0 = ue8m0_to_float_x256(gs0[g]), f_u0 = ue8m0_to_float_x256(us0[g]);
        float f_g1 = ue8m0_to_float_x256(gs1[g]), f_u1 = ue8m0_to_float_x256(us1[g]);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < CNT; ++i) {
            device const bfloat* xp = X + (uint64_t)toks[i] * p.K + k;
            g0[i] = fma(mxfp8_dot16_u4(g0a, xp) + mxfp8_dot16_u4(g0b, xp + 16u), f_g0, g0[i]);
            u0[i] = fma(mxfp8_dot16_u4(u0a, xp) + mxfp8_dot16_u4(u0b, xp + 16u), f_u0, u0[i]);
            g1[i] = fma(mxfp8_dot16_u4(g1a, xp) + mxfp8_dot16_u4(g1b, xp + 16u), f_g1, g1[i]);
            u1[i] = fma(mxfp8_dot16_u4(u1a, xp) + mxfp8_dot16_u4(u1b, xp + 16u), f_u1, u1[i]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < CNT; ++i) {
        float gv0 = simd_sum(g0[i]), uv0 = simd_sum(u0[i]);
        float gv1 = simd_sum(g1[i]), uv1 = simd_sum(u1[i]);
        if (lane == 0u) {
            mid[(uint64_t)routes[i] * p.N + j0] = ink_softcap_swiglu(gv0, uv0);
            if (jb + 1u < p.N) mid[(uint64_t)routes[i] * p.N + j1] = ink_softcap_swiglu(gv1, uv1);
        }
    }
}

// Grid (indirect): (ceil(N/4), num_active_experts, 1), TG: (64, 1, 1) -> zero-spill CNT=1..4!
kernel void ink_moe_gu_mxfp8_grouped(
    device const bfloat* X           [[buffer(0)]],
    device const uint* offsets       [[buffer(1)]],
    device const uint* sorted_routes [[buffer(2)]],
    device const uchar* w13          [[buffer(3)]],
    device const uchar* s13          [[buffer(4)]],
    device bfloat* mid               [[buffer(5)]],
    constant InkMoeParams& p         [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint e = offsets[385u + tgid.y];
    uint start = offsets[e], end = offsets[e + 1u];
    if (start >= end) return;

    uint num_tiles = (p.N + 3u) >> 2;
    uint jb = stripe_tile_id(tgid.x, num_tiles) * 4u + sg * 2u;
    if (jb >= p.N) return;
    uint j0 = jb, j1 = min(jb + 1u, p.N - 1u);

    uint64_t kg = p.K >> 5;
    uint64_t base_r = (uint64_t)e * (2ull * p.N);
    device const uchar* gw0 = w13 + (base_r + 2ull * j0) * p.K;
    device const uchar* uw0 = gw0 + p.K;
    device const uchar* gw1 = w13 + (base_r + 2ull * j1) * p.K;
    device const uchar* uw1 = gw1 + p.K;
    device const uchar* gs0 = s13 + (base_r + 2ull * j0) * kg;
    device const uchar* us0 = gs0 + kg;
    device const uchar* gs1 = s13 + (base_r + 2ull * j1) * kg;
    device const uchar* us1 = gs1 + kg;

    for (uint base = start; base < end; base += 4u) {
        uint cnt = min(4u, end - base);
        if (cnt == 4u)      moe_gu_mx_chunk<4>(base, jb, j0, j1, lane, X, sorted_routes, gw0, uw0, gw1, uw1, gs0, us0, gs1, us1, mid, p);
        else if (cnt == 3u) moe_gu_mx_chunk<3>(base, jb, j0, j1, lane, X, sorted_routes, gw0, uw0, gw1, uw1, gs0, us0, gs1, us1, mid, p);
        else if (cnt == 2u) moe_gu_mx_chunk<2>(base, jb, j0, j1, lane, X, sorted_routes, gw0, uw0, gw1, uw1, gs0, us0, gs1, us1, mid, p);
        else                moe_gu_mx_chunk<1>(base, jb, j0, j1, lane, X, sorted_routes, gw0, uw0, gw1, uw1, gs0, us0, gs1, us1, mid, p);
    }
}

// --- Zero-Spill MXFP8 Grouped Multi-Token Down ---
template <uint CNT>
inline void moe_dn_mx_chunk(
    uint base, uint rb, uint r0, uint r1, uint r2, uint r3, uint lane,
    device const bfloat* mid, device const uint* sorted_routes,
    device const uchar* d0, device const uchar* d1, device const uchar* d2, device const uchar* d3,
    device const uchar* sc0, device const uchar* sc1, device const uchar* sc2, device const uchar* sc3,
    device bfloat* down_out, constant InkMoeParams& p)
{
    uint routes[CNT];
    float a0[CNT], a1[CNT], a2[CNT], a3[CNT];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < CNT; ++i) {
        routes[i] = sorted_routes[base + i];
        a0[i] = 0.0f; a1[i] = 0.0f; a2[i] = 0.0f; a3[i] = 0.0f;
    }
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        uint g = k >> 5;
        uint4 v0a = *(device const uint4*)(d0 + k), v0b = *(device const uint4*)(d0 + k + 16u);
        uint4 v1a = *(device const uint4*)(d1 + k), v1b = *(device const uint4*)(d1 + k + 16u);
        uint4 v2a = *(device const uint4*)(d2 + k), v2b = *(device const uint4*)(d2 + k + 16u);
        uint4 v3a = *(device const uint4*)(d3 + k), v3b = *(device const uint4*)(d3 + k + 16u);
        float f0 = ue8m0_to_float_x256(sc0[g]), f1 = ue8m0_to_float_x256(sc1[g]);
        float f2 = ue8m0_to_float_x256(sc2[g]), f3 = ue8m0_to_float_x256(sc3[g]);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < CNT; ++i) {
            device const bfloat* mp = mid + (uint64_t)routes[i] * p.K + k;
            a0[i] = fma(mxfp8_dot16_u4(v0a, mp) + mxfp8_dot16_u4(v0b, mp + 16u), f0, a0[i]);
            a1[i] = fma(mxfp8_dot16_u4(v1a, mp) + mxfp8_dot16_u4(v1b, mp + 16u), f1, a1[i]);
            a2[i] = fma(mxfp8_dot16_u4(v2a, mp) + mxfp8_dot16_u4(v2b, mp + 16u), f2, a2[i]);
            a3[i] = fma(mxfp8_dot16_u4(v3a, mp) + mxfp8_dot16_u4(v3b, mp + 16u), f3, a3[i]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < CNT; ++i) {
        float o0 = simd_sum(a0[i]), o1 = simd_sum(a1[i]), o2 = simd_sum(a2[i]), o3 = simd_sum(a3[i]);
        if (lane == 0u) {
            device bfloat* dst = down_out + (uint64_t)routes[i] * p.N;
            dst[r0] = (bfloat)o0;
            if (rb + 1u < p.N) dst[r1] = (bfloat)o1;
            if (rb + 2u < p.N) dst[r2] = (bfloat)o2;
            if (rb + 3u < p.N) dst[r3] = (bfloat)o3;
        }
    }
}

// Grid (indirect): (ceil(N/8), num_active_experts, 1), TG: (64, 1, 1) -> zero-spill CNT=1..4!
kernel void ink_moe_down_mxfp8_grouped(
    device const bfloat* mid         [[buffer(0)]],
    device const uint* offsets       [[buffer(1)]],
    device const uint* sorted_routes [[buffer(2)]],
    device const uchar* w2           [[buffer(3)]],
    device const uchar* s2           [[buffer(4)]],
    device bfloat* down_out          [[buffer(5)]],
    constant InkMoeParams& p         [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint e = offsets[385u + tgid.y];
    uint start = offsets[e], end = offsets[e + 1u];
    if (start >= end) return;

    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 4u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u), r2 = min(rb + 2u, p.N - 1u), r3 = min(rb + 3u, p.N - 1u);

    uint64_t kg = p.K >> 5;
    device const uchar* d0 = w2 + ((uint64_t)e * p.N + r0) * p.K;
    device const uchar* d1 = w2 + ((uint64_t)e * p.N + r1) * p.K;
    device const uchar* d2 = w2 + ((uint64_t)e * p.N + r2) * p.K;
    device const uchar* d3 = w2 + ((uint64_t)e * p.N + r3) * p.K;
    device const uchar* sc0 = s2 + ((uint64_t)e * p.N + r0) * kg;
    device const uchar* sc1 = s2 + ((uint64_t)e * p.N + r1) * kg;
    device const uchar* sc2 = s2 + ((uint64_t)e * p.N + r2) * kg;
    device const uchar* sc3 = s2 + ((uint64_t)e * p.N + r3) * kg;

    for (uint base = start; base < end; base += 4u) {
        uint cnt = min(4u, end - base);
        if (cnt == 4u)      moe_dn_mx_chunk<4>(base, rb, r0, r1, r2, r3, lane, mid, sorted_routes, d0, d1, d2, d3, sc0, sc1, sc2, sc3, down_out, p);
        else if (cnt == 3u) moe_dn_mx_chunk<3>(base, rb, r0, r1, r2, r3, lane, mid, sorted_routes, d0, d1, d2, d3, sc0, sc1, sc2, sc3, down_out, p);
        else if (cnt == 2u) moe_dn_mx_chunk<2>(base, rb, r0, r1, r2, r3, lane, mid, sorted_routes, d0, d1, d2, d3, sc0, sc1, sc2, sc3, down_out, p);
        else                moe_dn_mx_chunk<1>(base, rb, r0, r1, r2, r3, lane, mid, sorted_routes, d0, d1, d2, d3, sc0, sc1, sc2, sc3, down_out, p);
    }
}

// Weighted top-8 combine -> F32 [M, 4608]
// Grid: (ceil(4608/256), M, 1), TG: (256, 1, 1)
kernel void ink_moe_combine_f32(
    device const bfloat* down_out [[buffer(0)]], // [M*8, 4608]
    device const float* weights   [[buffer(1)]], // [M*8]
    device float* out             [[buffer(2)]], // [M, 4608]
    constant InkMoeParams& p      [[buffer(3)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    uint d = tgid.x * 256u + tid;
    uint m = tgid.y;
    if (d >= p.N || m >= p.M) return;
    float acc = 0.0f;
    uint base = m * p.top_k;
    for (uint k = 0u; k < p.top_k; ++k) {
        acc += (float)down_out[(uint64_t)(base + k) * p.N + d] * weights[base + k];
    }
    out[(uint64_t)m * p.N + d] = acc;
}

// Fused MoE top-8 combine + MLP short_conv + F32 residual add -> BF16 h_buf!
// Eliminates 48 dispatches, 48 full-GPU barriers, and 48 moe_out_f32 DRAM roundtrips per token!
// Grid: (ceil(H/64), n_slots, 1), TG: (64, 1, 1) -> 72 TGs (90% of 80 cores!)
kernel void ink_moe_combine_mlp_sconv(
    device const bfloat* down_out [[buffer(0)]], // [n_slots * rows_per_slot * 8, 4608]
    device const float* weights   [[buffer(1)]], // [n_slots * rows_per_slot * 8]
    device const bfloat* conv_w   [[buffer(2)]], // [4608, 4]
    device float* state           [[buffer(3)]], // [n_slots, 3, 4608]
    device const float* res_in    [[buffer(4)]], // [n_slots * rows_per_slot, 4608] F32
    device bfloat* h_out          [[buffer(5)]], // [n_slots * rows_per_slot, 4608] BF16
    device float* xp_out          [[buffer(6)]], // [n_slots, 3 + L, 4608] if save_xp
    constant InkConvParams& p     [[buffer(7)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    uint c = tgid.x * 64u + tid;
    uint slot = tgid.y;
    if (c >= p.C || slot >= p.n_slots) return;

    const bool var_rows = (p.flags & 32u) != 0u;
    const uint phys_slot = var_rows ? p.slot_id[slot] : slot;
    device float* st = state + (uint64_t)phys_slot * 3ull * p.C;
    float s0 = st[0u * p.C + c];
    float s1 = st[1u * p.C + c];
    float s2 = st[2u * p.C + c];

    const bool save_xp = (p.flags & 16u) != 0u;
    float w0 = (float)conv_w[c * 4u + 0u];
    float w1 = (float)conv_w[c * 4u + 1u];
    float w2 = (float)conv_w[c * 4u + 2u];
    float w3 = (float)conv_w[c * 4u + 3u];

    uint xp_stride = var_rows ? 11u : (3u + p.rows_per_slot);
    device float* xp = save_xp ? (xp_out + (uint64_t)phys_slot * xp_stride * p.C) : nullptr;
    if (save_xp) {
        xp[0u * p.C + c] = s0;
        xp[1u * p.C + c] = s1;
        xp[2u * p.C + c] = s2;
    }

    uint row_base = var_rows ? p.slot_off[slot] : (slot * p.rows_per_slot);
    uint row_cnt  = var_rows ? p.slot_cnt[slot] : p.rows_per_slot;
    for (uint t = 0u; t < row_cnt; ++t) {
        uint row = row_base + t;
        float m_acc = 0.0f;
        uint rbase = row * 8u;
        for (uint k = 0u; k < 8u; ++k) {
            m_acc += (float)down_out[(uint64_t)(rbase + k) * p.C + c] * weights[rbase + k];
        }
        float own = (float)(bfloat)m_acc;
        if (save_xp) xp[(3u + t) * p.C + c] = own;

        float acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * own;
        float conv = (float)(bfloat)acc;
        float o = (float)(bfloat)((conv + own) * INK_SCONV_SCALE);
        h_out[(uint64_t)row * p.C + c] = (bfloat)(res_in[(uint64_t)row * p.C + c] + o);

        s0 = s1; s1 = s2; s2 = own;
    }
    st[0u * p.C + c] = s0;
    st[1u * p.C + c] = s1;
    st[2u * p.C + c] = s2;
}

// ============================================================================
// 7B. Prefill Metal 4.1 NAX Grouped MoE (NVFP4 & MXFP8, 16x64 NAX tiles!)
// ============================================================================

struct InkNaxTile {
    uint expert;
    uint start;
    uint count;
};

struct InkNaxBucketParams {
    uint num_routes;
    uint grid_x_gu;   // ceil(4608 / 64) = 72 (32 gate/up pairs per TG!)
    uint grid_x_down; // ceil(4608 / 64) = 72
    uint _pad;
};

// Build 16-row NAX tile table across active experts for Prefill (M >= 24)
// Grid: (1, 1, 1), TG: (256, 1, 1)
kernel void ink_moe_build_nax_tiles(
    device const uint* inds       [[buffer(0)]], // [M * 8]
    device uint* sorted_routes    [[buffer(1)]], // [M * 8]
    device InkNaxTile* tiles      [[buffer(2)]], // max M*8 tiles (e.g. <= 4096)
    device uint* indirect_gu      [[buffer(3)]], // [3]
    device uint* indirect_down    [[buffer(4)]], // [3]
    constant InkNaxBucketParams& p [[buffer(5)]],
    uint tid                      [[thread_position_in_threadgroup]]
) {
    threadgroup atomic_uint counts[384];
    threadgroup atomic_uint cursor[384];
    for (uint e = tid; e < 384u; e += 256u) atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = tid; r < p.num_routes; r += 256u) {
        uint e = inds[r];
        if (e < 384u) atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint acc = 0u, n_tiles = 0u;
        for (uint e = 0u; e < 384u; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            atomic_store_explicit(&cursor[e], acc, memory_order_relaxed);
            for (uint off = 0u; off < c; off += 64u) {
                tiles[n_tiles++] = InkNaxTile{e, acc + off, min(64u, c - off)};
            }
            acc += c;
        }
        indirect_gu[0] = p.grid_x_gu;     indirect_gu[1] = n_tiles; indirect_gu[2] = 1u;
        indirect_down[0] = p.grid_x_down; indirect_down[1] = n_tiles; indirect_down[2] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = tid; r < p.num_routes; r += 256u) {
        uint e = inds[r];
        if (e < 384u) {
            uint pos = atomic_fetch_add_explicit(&cursor[e], 1u, memory_order_relaxed);
            sorted_routes[pos] = r;
        }
    }
}

// One-shot contiguous gather of X into sorted expert order (reuses moe_down scratch before MoE runs!)
// Enables ZERO-smX direct-device NAX (8 KiB TG mem -> 4 TGs/core + zero redundant gathers across 72 N-tiles!)
// Grid: (ceil(K/512), M * 8, 1), TG: (64, 1, 1) -> each thread copies 8 elements (ulong2 = 16 bytes)
kernel void ink_moe_gather_sorted(
    device const bfloat* X           [[buffer(0)]], // [M, K]
    device const uint* sorted_routes [[buffer(1)]], // [M * 8]
    device uchar* out_raw            [[buffer(2)]], // [M * 8, K] half (flags==0) or bfloat (flags==1)
    constant InkGemmParams& p        [[buffer(3)]], // M = M*8, N = top_k, K = H, flags: 0=half, 1=bfloat
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    uint row = tgid.y;
    uint col = (tgid.x * 64u + tid) * 8u;
    if (row >= p.M || col >= p.K) return;
    uint tok = sorted_routes[row] / p.N;
    ulong2 xv = *(device const ulong2*)(X + (uint64_t)tok * p.K + col);
    if (p.flags == 0u) {
        device half4* dst = (device half4*)((device half*)out_raw + (uint64_t)row * p.K + col);
        dst[0] = half4(float4(as_type<bfloat4>(xv.x)));
        dst[1] = half4(float4(as_type<bfloat4>(xv.y)));
    } else {
        *(device ulong2*)((device bfloat*)out_raw + (uint64_t)row * p.K + col) = xv;
    }
}

// Prefill NVFP4 Zero-smX Direct-Device NAX Gate+Up+SoftcapSwiGLU: BM=128 (2x W dequant reuse!), BN=64, BK=64, 8 KiB TG mem!
// Software-pipelined DRAM prefetch overlaps weight loads with NAX MMA!
// Grid (indirect): (72, n_tiles, 1), TG: (128, 1, 1)
kernel void ink_moe_gu_nvfp4_nax(
    device half* X_sorted            [[buffer(0)]], // [M*8, K] half (sorted order!)
    device const InkNaxTile* tiles   [[buffer(1)]],
    device const uint* sorted_routes [[buffer(2)]], // unused (mid written in sorted order!)
    device const uchar* w13          [[buffer(3)]],
    device const uchar* s13          [[buffer(4)]],
    device const float* phi13        [[buffer(5)]],
    device half* mid_sorted          [[buffer(6)]], // [M*8, N] half (sorted order!)
    constant InkMoeParams& p         [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    (void)sorted_routes;
    InkNaxTile tl = tiles[tgid.y];
    uint n0 = tgid.x * 64u, N2 = p.N * 2u;
    if (n0 >= N2) return;

    threadgroup half smW[2][64][64]; // 16 KiB double-buffered TG mem -> 1 barrier/K-iter + 1-pass 64x64 F32 epilogue!

    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        X_sorted + (uint64_t)tl.start * p.K, dextents<int32_t, 2>((int32_t)p.K, (int32_t)tl.count));
    auto tW0 = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0][0], extents<int32_t, 64, 64>());
    auto tW1 = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(&smW[1][0][0], extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto c0 = op.get_destination_cooperative_tensor<decltype(tX.slice<64, 64>(0, 0)), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) c0[i] = 0.0f;

    uint64_t kb = p.K >> 1, kg = p.K >> 4;
    uint64_t e_wbase = (uint64_t)tl.expert * N2 * kb;
    uint64_t e_sbase = (uint64_t)tl.expert * N2 * kg;

    uint wr = tid >> 1, wh = tid & 1u;
    uint w_row = min(n0 + wr, N2 - 1u);
    device const uchar* wptr = w13 + e_wbase + (uint64_t)w_row * kb;
    device const uchar* sptr = s13 + e_sbase + (uint64_t)w_row * kg;

    {
        uint4 pk = *(device const uint4*)(wptr + wh * 16u);
        uchar2 scp = *(device const uchar2*)(sptr + wh * 2u);
        half sc0 = fp8_e4m3_to_half(scp.x), sc1 = fp8_e4m3_to_half(scp.y);
        threadgroup half4* dst = (threadgroup half4*)(&smW[0][wr][wh * 32u]);
        uchar4 b0 = as_type<uchar4>(pk.x), b1 = as_type<uchar4>(pk.y);
        uchar4 b2 = as_type<uchar4>(pk.z), b3 = as_type<uchar4>(pk.w);
        dst[0] = half4(FP4_PAIR_H[b0.x], FP4_PAIR_H[b0.y]) * sc0;
        dst[1] = half4(FP4_PAIR_H[b0.z], FP4_PAIR_H[b0.w]) * sc0;
        dst[2] = half4(FP4_PAIR_H[b1.x], FP4_PAIR_H[b1.y]) * sc0;
        dst[3] = half4(FP4_PAIR_H[b1.z], FP4_PAIR_H[b1.w]) * sc0;
        dst[4] = half4(FP4_PAIR_H[b2.x], FP4_PAIR_H[b2.y]) * sc1;
        dst[5] = half4(FP4_PAIR_H[b2.z], FP4_PAIR_H[b2.w]) * sc1;
        dst[6] = half4(FP4_PAIR_H[b3.x], FP4_PAIR_H[b3.y]) * sc1;
        dst[7] = half4(FP4_PAIR_H[b3.z], FP4_PAIR_H[b3.w]) * sc1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint cur = (k0 >> 6) & 1u;
        uint nxt = cur ^ 1u;
        auto sX0 = tX.slice<64, 64>((int32_t)k0, 0);
        if (cur == 0u) op.run(sX0, tW0, c0);
        else           op.run(sX0, tW1, c0);
        uint kn = k0 + 64u;
        if (kn < p.K) {
            uint4 pk = *(device const uint4*)(wptr + (kn >> 1) + wh * 16u);
            uchar2 scp = *(device const uchar2*)(sptr + (kn >> 4) + wh * 2u);
            half sc0 = fp8_e4m3_to_half(scp.x), sc1 = fp8_e4m3_to_half(scp.y);
            threadgroup half4* dst = (threadgroup half4*)(&smW[nxt][wr][wh * 32u]);
            uchar4 b0 = as_type<uchar4>(pk.x), b1 = as_type<uchar4>(pk.y);
            uchar4 b2 = as_type<uchar4>(pk.z), b3 = as_type<uchar4>(pk.w);
            dst[0] = half4(FP4_PAIR_H[b0.x], FP4_PAIR_H[b0.y]) * sc0;
            dst[1] = half4(FP4_PAIR_H[b0.z], FP4_PAIR_H[b0.w]) * sc0;
            dst[2] = half4(FP4_PAIR_H[b1.x], FP4_PAIR_H[b1.y]) * sc0;
            dst[3] = half4(FP4_PAIR_H[b1.z], FP4_PAIR_H[b1.w]) * sc0;
            dst[4] = half4(FP4_PAIR_H[b2.x], FP4_PAIR_H[b2.y]) * sc1;
            dst[5] = half4(FP4_PAIR_H[b2.z], FP4_PAIR_H[b2.w]) * sc1;
            dst[6] = half4(FP4_PAIR_H[b3.x], FP4_PAIR_H[b3.y]) * sc1;
            dst[7] = half4(FP4_PAIR_H[b3.z], FP4_PAIR_H[b3.w]) * sc1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* smOut = (threadgroup float*)&smW[0][0][0];
    float phi = phi13[tl.expert];
    uint j_base = n0 >> 1;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) {
        if (c0.is_valid_element(i)) {
            auto idx = c0.get_multidimensional_index(i);
            uint rr = (uint)idx[1];
            if (rr < tl.count) smOut[rr * 64u + (uint)idx[0]] = c0[i] * phi;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p_idx = tid; p_idx < tl.count * 32u; p_idx += 128u) {
        uint lr = p_idx >> 5, j_loc = p_idx & 31u;
        if (j_base + j_loc < p.N) {
            bfloat bv = ink_softcap_swiglu(smOut[lr * 64u + 2u * j_loc], smOut[lr * 64u + 2u * j_loc + 1u]);
            mid_sorted[(uint64_t)(tl.start + lr) * p.N + (j_base + j_loc)] = (half)(float)bv;
        }
    }
}

// Prefill NVFP4 Zero-smX Direct-Device NAX Down: BM=64 (ZERO reg spill!), BN=64, BK=64, 8 KiB TG mem!
kernel void ink_moe_down_nvfp4_nax(
    device half* mid_sorted          [[buffer(0)]], // [M*8, K] half (sorted order!)
    device const InkNaxTile* tiles   [[buffer(1)]],
    device const uint* sorted_routes [[buffer(2)]],
    device const uchar* w2           [[buffer(3)]],
    device const uchar* s2           [[buffer(4)]],
    device const float* phi2         [[buffer(5)]],
    device bfloat* down_out          [[buffer(6)]],
    constant InkMoeParams& p         [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    InkNaxTile tl = tiles[tgid.y];
    uint n0 = tgid.x * 64u;
    if (n0 >= p.N) return;

    threadgroup half smW[2][64][64]; // 16 KiB double-buffered TG mem -> 1 barrier/K-iter!
    threadgroup uint routes_tg[64];
    if (tid < 64u) routes_tg[tid] = (tid < tl.count) ? sorted_routes[tl.start + tid] : 0u;

    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        mid_sorted + (uint64_t)tl.start * p.K, dextents<int32_t, 2>((int32_t)p.K, (int32_t)tl.count));
    auto tW0 = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0][0], extents<int32_t, 64, 64>());
    auto tW1 = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(&smW[1][0][0], extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto c0 = op.get_destination_cooperative_tensor<decltype(tX.slice<64, 64>(0, 0)), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) c0[i] = 0.0f;

    uint64_t kb = p.K >> 1, kg = p.K >> 4;
    uint64_t e_wbase = (uint64_t)tl.expert * p.N * kb;
    uint64_t e_sbase = (uint64_t)tl.expert * p.N * kg;

    uint wr = tid >> 1, wh = tid & 1u;
    uint w_row = min(n0 + wr, p.N - 1u);
    device const uchar* wptr = w2 + e_wbase + (uint64_t)w_row * kb;
    device const uchar* sptr = s2 + e_sbase + (uint64_t)w_row * kg;

    {
        uint4 pk = *(device const uint4*)(wptr + wh * 16u);
        uchar2 scp = *(device const uchar2*)(sptr + wh * 2u);
        half sc0 = fp8_e4m3_to_half(scp.x), sc1 = fp8_e4m3_to_half(scp.y);
        threadgroup half4* dst = (threadgroup half4*)(&smW[0][wr][wh * 32u]);
        uchar4 b0 = as_type<uchar4>(pk.x), b1 = as_type<uchar4>(pk.y);
        uchar4 b2 = as_type<uchar4>(pk.z), b3 = as_type<uchar4>(pk.w);
        dst[0] = half4(FP4_PAIR_H[b0.x], FP4_PAIR_H[b0.y]) * sc0;
        dst[1] = half4(FP4_PAIR_H[b0.z], FP4_PAIR_H[b0.w]) * sc0;
        dst[2] = half4(FP4_PAIR_H[b1.x], FP4_PAIR_H[b1.y]) * sc0;
        dst[3] = half4(FP4_PAIR_H[b1.z], FP4_PAIR_H[b1.w]) * sc0;
        dst[4] = half4(FP4_PAIR_H[b2.x], FP4_PAIR_H[b2.y]) * sc1;
        dst[5] = half4(FP4_PAIR_H[b2.z], FP4_PAIR_H[b2.w]) * sc1;
        dst[6] = half4(FP4_PAIR_H[b3.x], FP4_PAIR_H[b3.y]) * sc1;
        dst[7] = half4(FP4_PAIR_H[b3.z], FP4_PAIR_H[b3.w]) * sc1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint cur = (k0 >> 6) & 1u;
        uint nxt = cur ^ 1u;
        auto sX0 = tX.slice<64, 64>((int32_t)k0, 0);
        if (cur == 0u) op.run(sX0, tW0, c0);
        else           op.run(sX0, tW1, c0);
        uint kn = k0 + 64u;
        if (kn < p.K) {
            uint4 pk = *(device const uint4*)(wptr + (kn >> 1) + wh * 16u);
            uchar2 scp = *(device const uchar2*)(sptr + (kn >> 4) + wh * 2u);
            half sc0 = fp8_e4m3_to_half(scp.x), sc1 = fp8_e4m3_to_half(scp.y);
            threadgroup half4* dst = (threadgroup half4*)(&smW[nxt][wr][wh * 32u]);
            uchar4 b0 = as_type<uchar4>(pk.x), b1 = as_type<uchar4>(pk.y);
            uchar4 b2 = as_type<uchar4>(pk.z), b3 = as_type<uchar4>(pk.w);
            dst[0] = half4(FP4_PAIR_H[b0.x], FP4_PAIR_H[b0.y]) * sc0;
            dst[1] = half4(FP4_PAIR_H[b0.z], FP4_PAIR_H[b0.w]) * sc0;
            dst[2] = half4(FP4_PAIR_H[b1.x], FP4_PAIR_H[b1.y]) * sc0;
            dst[3] = half4(FP4_PAIR_H[b1.z], FP4_PAIR_H[b1.w]) * sc0;
            dst[4] = half4(FP4_PAIR_H[b2.x], FP4_PAIR_H[b2.y]) * sc1;
            dst[5] = half4(FP4_PAIR_H[b2.z], FP4_PAIR_H[b2.w]) * sc1;
            dst[6] = half4(FP4_PAIR_H[b3.x], FP4_PAIR_H[b3.y]) * sc1;
            dst[7] = half4(FP4_PAIR_H[b3.z], FP4_PAIR_H[b3.w]) * sc1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float phi = phi2[tl.expert];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) {
        if (c0.is_valid_element(i)) {
            auto idx = c0.get_multidimensional_index(i);
            uint r0 = (uint)idx[1], cc = n0 + (uint)idx[0];
            if (cc < p.N && r0 < tl.count) {
                down_out[(uint64_t)routes_tg[r0] * p.N + cc] = (bfloat)(c0[i] * phi);
            }
        }
    }
}

// Prefill MXFP8 Zero-smX Direct-Device NAX Gate+Up+SoftcapSwiGLU (L40..47): BM=64 (ZERO reg spill!), BN=64, BK=64, 8 KiB TG mem!
kernel void ink_moe_gu_mxfp8_nax(
    device bfloat* X_sorted          [[buffer(0)]], // [M*8, K] bfloat (sorted order!)
    device const InkNaxTile* tiles   [[buffer(1)]],
    device const uint* sorted_routes [[buffer(2)]],
    device const uchar* w13          [[buffer(3)]],
    device const uchar* s13          [[buffer(4)]],
    device bfloat* mid_sorted        [[buffer(5)]], // [M*8, N] bfloat (sorted order!)
    constant InkMoeParams& p         [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    (void)sorted_routes;
    InkNaxTile tl = tiles[tgid.y];
    uint n0 = tgid.x * 64u, N2 = p.N * 2u;
    if (n0 >= N2) return;

    threadgroup bfloat smW[2][64][64]; // 16 KiB double-buffered TG mem -> 1 barrier/K-iter + 1-pass epilogue!

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        X_sorted + (uint64_t)tl.start * p.K, dextents<int32_t, 2>((int32_t)p.K, (int32_t)tl.count));
    auto tW0 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0][0], extents<int32_t, 64, 64>());
    auto tW1 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[1][0][0], extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto c0 = op.get_destination_cooperative_tensor<decltype(tX.slice<64, 64>(0, 0)), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) c0[i] = 0.0f;

    uint64_t kg = p.K >> 5;
    uint64_t e_wbase = (uint64_t)tl.expert * N2 * p.K;
    uint64_t e_sbase = (uint64_t)tl.expert * N2 * kg;

    uint wr = tid >> 1, wh = tid & 1u;
    uint w_row = min(n0 + wr, N2 - 1u);
    device const uchar* wptr = w13 + e_wbase + (uint64_t)w_row * p.K;
    device const uchar* sptr = s13 + e_sbase + (uint64_t)w_row * kg;

    {
        uint4 w0 = *(device const uint4*)(wptr + wh * 32u);
        uint4 w1 = *(device const uint4*)(wptr + wh * 32u + 16u);
        float sc = ue8m0_to_float_x256(sptr[wh]);
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(&smW[0][wr][wh * 32u]);
        dst[0] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.x) * sc);
        dst[1] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.y) * sc);
        dst[2] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.z) * sc);
        dst[3] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.w) * sc);
        dst[4] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.x) * sc);
        dst[5] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.y) * sc);
        dst[6] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.z) * sc);
        dst[7] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.w) * sc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint cur = (k0 >> 6) & 1u;
        uint nxt = cur ^ 1u;
        auto sX0 = tX.slice<64, 64>((int32_t)k0, 0);
        if (cur == 0u) op.run(sX0, tW0, c0);
        else           op.run(sX0, tW1, c0);
        uint kn = k0 + 64u;
        if (kn < p.K) {
            uint4 w0 = *(device const uint4*)(wptr + kn + wh * 32u);
            uint4 w1 = *(device const uint4*)(wptr + kn + wh * 32u + 16u);
            float sc = ue8m0_to_float_x256(sptr[(kn >> 5) + wh]);
            threadgroup bfloat4* dst = (threadgroup bfloat4*)(&smW[nxt][wr][wh * 32u]);
            dst[0] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.x) * sc);
            dst[1] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.y) * sc);
            dst[2] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.z) * sc);
            dst[3] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.w) * sc);
            dst[4] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.x) * sc);
            dst[5] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.y) * sc);
            dst[6] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.z) * sc);
            dst[7] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.w) * sc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* smOut = (threadgroup float*)&smW[0][0][0];
    uint j_base = n0 >> 1;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) {
        if (c0.is_valid_element(i)) {
            auto idx = c0.get_multidimensional_index(i);
            uint rr = (uint)idx[1];
            if (rr < tl.count) smOut[rr * 64u + (uint)idx[0]] = c0[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p_idx = tid; p_idx < tl.count * 32u; p_idx += 128u) {
        uint lr = p_idx >> 5, j_loc = p_idx & 31u;
        if (j_base + j_loc < p.N) {
            mid_sorted[(uint64_t)(tl.start + lr) * p.N + (j_base + j_loc)] =
                ink_softcap_swiglu(smOut[lr * 64u + 2u * j_loc], smOut[lr * 64u + 2u * j_loc + 1u]);
        }
    }
}

// Prefill MXFP8 Zero-smX Direct-Device NAX Down (L40..47): BM=64 (ZERO reg spill!), BN=64, BK=64, 8 KiB TG mem!
kernel void ink_moe_down_mxfp8_nax(
    device bfloat* mid_sorted        [[buffer(0)]], // [M*8, K] bfloat (sorted order!)
    device const InkNaxTile* tiles   [[buffer(1)]],
    device const uint* sorted_routes [[buffer(2)]],
    device const uchar* w2           [[buffer(3)]],
    device const uchar* s2           [[buffer(4)]],
    device bfloat* down_out          [[buffer(5)]],
    constant InkMoeParams& p         [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    InkNaxTile tl = tiles[tgid.y];
    uint n0 = tgid.x * 64u;
    if (n0 >= p.N) return;

    threadgroup bfloat smW[2][64][64]; // 16 KiB double-buffered TG mem -> 1 barrier/K-iter!
    threadgroup uint routes_tg[64];
    if (tid < 64u) routes_tg[tid] = (tid < tl.count) ? sorted_routes[tl.start + tid] : 0u;

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        mid_sorted + (uint64_t)tl.start * p.K, dextents<int32_t, 2>((int32_t)p.K, (int32_t)tl.count));
    auto tW0 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0][0], extents<int32_t, 64, 64>());
    auto tW1 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[1][0][0], extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto c0 = op.get_destination_cooperative_tensor<decltype(tX.slice<64, 64>(0, 0)), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) c0[i] = 0.0f;

    uint64_t kg = p.K >> 5;
    uint64_t e_wbase = (uint64_t)tl.expert * p.N * p.K;
    uint64_t e_sbase = (uint64_t)tl.expert * p.N * kg;

    uint wr = tid >> 1, wh = tid & 1u;
    uint w_row = min(n0 + wr, p.N - 1u);
    device const uchar* wptr = w2 + e_wbase + (uint64_t)w_row * p.K;
    device const uchar* sptr = s2 + e_sbase + (uint64_t)w_row * kg;

    {
        uint4 w0 = *(device const uint4*)(wptr + wh * 32u);
        uint4 w1 = *(device const uint4*)(wptr + wh * 32u + 16u);
        float sc = ue8m0_to_float_x256(sptr[wh]);
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(&smW[0][wr][wh * 32u]);
        dst[0] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.x) * sc);
        dst[1] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.y) * sc);
        dst[2] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.z) * sc);
        dst[3] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.w) * sc);
        dst[4] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.x) * sc);
        dst[5] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.y) * sc);
        dst[6] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.z) * sc);
        dst[7] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.w) * sc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint cur = (k0 >> 6) & 1u;
        uint nxt = cur ^ 1u;
        auto sX0 = tX.slice<64, 64>((int32_t)k0, 0);
        if (cur == 0u) op.run(sX0, tW0, c0);
        else           op.run(sX0, tW1, c0);
        uint kn = k0 + 64u;
        if (kn < p.K) {
            uint4 w0 = *(device const uint4*)(wptr + kn + wh * 32u);
            uint4 w1 = *(device const uint4*)(wptr + kn + wh * 32u + 16u);
            float sc = ue8m0_to_float_x256(sptr[(kn >> 5) + wh]);
            threadgroup bfloat4* dst = (threadgroup bfloat4*)(&smW[nxt][wr][wh * 32u]);
            dst[0] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.x) * sc);
            dst[1] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.y) * sc);
            dst[2] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.z) * sc);
            dst[3] = bfloat4(fp8x4_e4m3_scaled_2m8(w0.w) * sc);
            dst[4] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.x) * sc);
            dst[5] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.y) * sc);
            dst[6] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.z) * sc);
            dst[7] = bfloat4(fp8x4_e4m3_scaled_2m8(w1.w) * sc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) {
        if (c0.is_valid_element(i)) {
            auto idx = c0.get_multidimensional_index(i);
            uint r0 = (uint)idx[1], cc = n0 + (uint)idx[0];
            if (cc < p.N && r0 < tl.count) {
                down_out[(uint64_t)routes_tg[r0] * p.N + cc] = (bfloat)c0[i];
            }
        }
    }
}

// ============================================================================
// 8. Bundled 5-Layer Block-8 DSpark Drafter (mtp.safetensors)
//    H = 4608, 48Q / 8KV, HD = 128, I = 18432, rope_theta = 1e6, markov_rank = 256
// ============================================================================

struct InkDsparkFuseParams {
    uint count;    // number of new context rows
    uint stride_m; // row stride per tap in taps[8, stride_m, 4608]
    uint row_off;  // starting row offset inside taps
    uint n_taps;   // 8
};

// Mix 8 target taps [8, stride_m, 4608] at rows [row_off .. row_off+count-1] with alpha[8] + dflare_norm[4608]
// Grid: (count, 1, 1), TG: (256, 1, 1)
kernel void ink_dspark_fuse_taps(
    device const bfloat* taps      [[buffer(0)]], // [8, stride_m, 4608]
    device const float* alpha      [[buffer(1)]], // [8]
    device const bfloat* norm_w    [[buffer(2)]], // [4608]
    device bfloat* out             [[buffer(3)]], // [count, 4608]
    constant InkDsparkFuseParams& p [[buffer(4)]],
    uint row                       [[threadgroup_position_in_grid]],
    uint tid                       [[thread_position_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    if (row >= p.count) return;
    float a[8];
    for (uint j = 0u; j < 8u; ++j) a[j] = alpha[j];
    float reg[18];
    float ss = 0.0f;
    uint src_row = p.row_off + row;
    for (uint k = 0u; k < 18u; ++k) {
        uint d = tid + k * 256u;
        float mixed = 0.0f;
        for (uint j = 0u; j < 8u; ++j) {
            mixed += a[j] * (float)taps[((uint64_t)j * p.stride_m + src_row) * INK_H + d];
        }
        reg[k] = mixed;
        ss += mixed * mixed;
    }
    threadgroup float red[8];
    float s = simd_sum(ss);
    if (lane == 0u) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f; for (uint j = 0u; j < 8u; ++j) tot += red[j];
    float inv = metal::precise::rsqrt(tot / (float)INK_H + INK_EPS);
    device bfloat* dst = out + (uint64_t)row * INK_H;
    for (uint k = 0u; k < 18u; ++k) {
        uint d = tid + k * 256u;
        dst[d] = (bfloat)(reg[k] * inv * (float)norm_w[d]);
    }
}

// Initialize DSpark block(s) [n_slots * 8, 4608]: local row 0 = embed_norm(anchor[slot]), rows 1..7 = mask_embed
// Grid: (n_slots * 8, 1, 1), TG: (256, 1, 1)
kernel void ink_dspark_init_block(
    device const bfloat* anchor_emb [[buffer(0)]], // [n_slots, 4608]
    device const bfloat* mask_emb   [[buffer(1)]], // [4608]
    device bfloat* out              [[buffer(2)]], // [n_slots * 8, 4608]
    uint row                        [[threadgroup_position_in_grid]],
    uint tid                        [[thread_position_in_threadgroup]]
) {
    uint s = row >> 3;
    uint local = row & 7u;
    device const bfloat* src = (local == 0u) ? (anchor_emb + (uint64_t)s * INK_H) : mask_emb;
    device bfloat* dst = out + (uint64_t)row * INK_H;
    for (uint d = tid; d < INK_H; d += 256u) dst[d] = src[d];
}

// Copy [rows, 8192] stacked DSpark qkv_blk into separate contiguous q[rows, 6144], k[rows, 1024], v[rows, 1024]
// OR split ctx_kv [rows, 2048] into k[rows, 1024], v[rows, 1024]
// Grid: (ceil(total/256), 1, 1), TG: (256, 1, 1)
struct InkDsparkSplitParams {
    uint rows;
    uint mode; // 0 = split qkv_blk (8192 -> 6144,1024,1024), 1 = split ctx_kv (2048 -> 1024,1024)
};
kernel void ink_dspark_split_qkv(
    device const bfloat* src    [[buffer(0)]],
    device bfloat* q_dst        [[buffer(1)]],
    device bfloat* k_dst        [[buffer(2)]],
    device bfloat* v_dst        [[buffer(3)]],
    constant InkDsparkSplitParams& p [[buffer(4)]],
    uint i                      [[thread_position_in_grid]]
) {
    if (p.mode == 0u) {
        if (i >= p.rows * 8192u) return;
        uint r = i >> 13, c = i & 8191u;
        bfloat v = src[i];
        if (c < 6144u) q_dst[(uint64_t)r * 6144u + c] = v;
        else if (c < 7168u) k_dst[(uint64_t)r * 1024u + (c - 6144u)] = v;
        else v_dst[(uint64_t)r * 1024u + (c - 7168u)] = v;
    } else {
        if (i >= p.rows * 2048u) return;
        uint r = i >> 11, c = i & 2047u;
        bfloat v = src[i];
        if (c < 1024u) k_dst[(uint64_t)r * 1024u + c] = v;
        else v_dst[(uint64_t)r * 1024u + (c - 1024u)] = v;
    }
}

struct InkDsparkQkvParams {
    uint rows;      // 8 * n_slots (block) or count (ctx)
    uint base_pos;  // starting position (when batched_blk==0)
    uint kv_ring;   // 1024 for ctx cache (0 for block)
    uint mode;      // 0 = block Q(48)/K(8) RMSNorm+RoPE, 1 = ctx K(8) RMSNorm+RoPE + V(8) copy into ring
    uint batched_blk; // 1 -> per-slot base_pos[row >> 3] + (row & 7)
    uint slot_base_pos[4];
};

inline float dspark_rope_angle(uint d, uint pos) {
    return (float)pos * metal::precise::pow(1e6f, -(float)(d & 63u) / 64.0f);
}

// Grid: (rows * 56, 1, 1) for mode 0 (48Q + 8K) or (rows * 8, 1, 1) for mode 1 (8 ctx K+V), TG: (128, 1, 1)
kernel void ink_dspark_qkv_rope(
    device bfloat* q_buf         [[buffer(0)]], // mode0: [rows, 48, 128] in-place; mode1: unused
    device bfloat* k_buf         [[buffer(1)]], // mode0: [rows, 8, 128] in-place; mode1: k_raw [rows, 8, 128]
    device const bfloat* v_raw   [[buffer(2)]], // mode1: [rows, 8, 128]
    device const bfloat* q_nw    [[buffer(3)]], // [128]
    device const bfloat* k_nw    [[buffer(4)]], // [128]
    device bfloat* ctx_k         [[buffer(5)]], // [8, kv_ring, 128]
    device bfloat* ctx_v         [[buffer(6)]], // [8, kv_ring, 128]
    constant InkDsparkQkvParams& p [[buffer(7)]],
    uint group                   [[threadgroup_position_in_grid]],
    uint d                       [[thread_position_in_threadgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    threadgroup float red[4];
    threadgroup float sh_x[128];
    if (p.mode == 0u) {
        uint row = group / 56u, work = group % 56u;
        if (row >= p.rows) return;
        bool is_q = work < 48u;
        uint h = is_q ? work : (work - 48u);
        device bfloat* ptr = is_q
            ? (q_buf + ((uint64_t)row * 48ull + h) * 128ull)
            : (k_buf + ((uint64_t)row * 8ull + h) * 128ull);
        device const bfloat* nw = is_q ? q_nw : k_nw;
        float v = (float)ptr[d];
        float s = simd_sum(v * v);
        if (lane == 0u) red[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = metal::precise::rsqrt((red[0] + red[1] + red[2] + red[3]) / 128.0f + INK_EPS);
        sh_x[d] = (float)(bfloat)(v * inv * (float)nw[d]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint partner = (d < 64u) ? (d + 64u) : (d - 64u);
        uint pos = (p.batched_blk != 0u) ? (p.slot_base_pos[row >> 3] + (row & 7u)) : (p.base_pos + row);
        float ang = dspark_rope_angle(d, pos);
        float cs = metal::precise::cos(ang), sn = metal::precise::sin(ang);
        float x = sh_x[d], o = sh_x[partner];
        ptr[d] = (bfloat)((d < 64u) ? (x * cs - o * sn) : (o * sn + x * cs));
    } else {
        uint row = group / 8u, h = group % 8u;
        if (row >= p.rows) return;
        device const bfloat* kp = k_buf + ((uint64_t)row * 8ull + h) * 128ull;
        device const bfloat* vp = v_raw + ((uint64_t)row * 8ull + h) * 128ull;
        float v = (float)kp[d];
        float s = simd_sum(v * v);
        if (lane == 0u) red[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = metal::precise::rsqrt((red[0] + red[1] + red[2] + red[3]) / 128.0f + INK_EPS);
        sh_x[d] = (float)(bfloat)(v * inv * (float)k_nw[d]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint pos = p.base_pos + row;
        uint partner = (d < 64u) ? (d + 64u) : (d - 64u);
        float ang = dspark_rope_angle(d, pos);
        float cs = metal::precise::cos(ang), sn = metal::precise::sin(ang);
        float x = sh_x[d], o = sh_x[partner];
        uint slot = pos % p.kv_ring;
        ctx_k[((uint64_t)h * p.kv_ring + slot) * 128ull + d] = (bfloat)((d < 64u) ? (x * cs - o * sn) : (o * sn + x * cs));
        ctx_v[((uint64_t)h * p.kv_ring + slot) * 128ull + d] = vp[d];
    }
}

struct InkDsparkAttnParams {
    uint block_size; // 8 (per slot)
    uint committed;  // total committed context positions (when n_slots <= 1)
    uint kv_ring;    // 1024
    uint window;     // 1023 (sliding_window_size - 1)
    uint n_slots;    // 1 for single-slot (ctx_k/v already offset), 2..4 for batched (base ctx_k/v + slot_phys!)
    uint slot_committed[4];
    uint slot_phys[4];
};

// DSpark bidirectional 8-token block attention over [ctx_kv (last <=1023), block_kv (8)]
// 48Q / 8KV, HD=128. Grid: (n_slots * block_size * 8, 1, 1), TG: (192, 1, 1) -> 6 SGs = 1 KV head per TG!
kernel void ink_dspark_attn(
    device const bfloat* q        [[buffer(0)]], // [n_slots * 8, 48, 128]
    device const bfloat* blk_k    [[buffer(1)]], // [n_slots * 8, 8, 128]
    device const bfloat* blk_v    [[buffer(2)]], // [n_slots * 8, 8, 128]
    device const bfloat* ctx_k    [[buffer(3)]], // [MAX_SLOTS, 8, kv_ring, 128] (or offset if n_slots<=1)
    device const bfloat* ctx_v    [[buffer(4)]], // [MAX_SLOTS, 8, kv_ring, 128]
    device bfloat* out            [[buffer(5)]], // [n_slots * 8, 48, 128]
    constant InkDsparkAttnParams& p [[buffer(6)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint row = tgid / 8u;
    uint kvh = tgid % 8u;
    uint ns = (p.n_slots > 1u) ? p.n_slots : 1u;
    if (row >= ns * p.block_size) return;

    uint s = (p.n_slots > 1u) ? (row / p.block_size) : 0u;
    uint blk_base = s * p.block_size;
    uint committed = (p.n_slots > 1u) ? p.slot_committed[s] : p.committed;
    uint64_t slot_kv_off = (p.n_slots > 1u) ? ((uint64_t)p.slot_phys[s] * 8ull * p.kv_ring * 128ull) : 0ull;

    uint qh = kvh * 6u + sg;
    float4 qv = float4(*(device const bfloat4*)(q + ((uint64_t)row * 48ull + qh) * 128ull + lane * 4u));
    device const bfloat* ck = ctx_k + slot_kv_off + (uint64_t)kvh * p.kv_ring * 128ull;
    device const bfloat* cv = ctx_v + slot_kv_off + (uint64_t)kvh * p.kv_ring * 128ull;

    uint first = (committed > p.window) ? (committed - p.window) : 0u;
    uint retained = committed - first;
    uint total = retained + p.block_size;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float m = -INFINITY, l = 0.0f;
    const float qscale = INK_ATTN_SCALE * INK_LOG2E;

    threadgroup bfloat4 ks[16 * 32];
    threadgroup bfloat4 vs[16 * 32];

    for (uint kt = 0u; kt < total; kt += 16u) {
        uint cnt = min(16u, total - kt);
        for (uint i = sg; i < cnt; i += 6u) {
            uint j = kt + i;
            if (j < retained) {
                uint idx = (first + j) % p.kv_ring;
                ks[i * 32u + lane] = *(device const bfloat4*)(ck + (uint64_t)idx * 128ull + lane * 4u);
                vs[i * 32u + lane] = *(device const bfloat4*)(cv + (uint64_t)idx * 128ull + lane * 4u);
            } else {
                uint b = blk_base + (j - retained);
                ks[i * 32u + lane] = *(device const bfloat4*)(blk_k + ((uint64_t)b * 8ull + kvh) * 128ull + lane * 4u);
                vs[i * 32u + lane] = *(device const bfloat4*)(blk_v + ((uint64_t)b * 8ull + kvh) * 128ull + lane * 4u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0u; i < cnt; ++i) {
            float score = simd_sum(dot(qv, float4(ks[i * 32u + lane]))) * qscale;
            float nm = max(m, score);
            float a0 = metal::precise::exp2(m - nm);
            float p0 = metal::precise::exp2(score - nm);
            float4 vv = float4(vs[i * 32u + lane]);
            l = l * a0 + p0;
            acc0 = acc0 * a0 + p0 * vv.x;
            acc1 = acc1 * a0 + p0 * vv.y;
            acc2 = acc2 * a0 + p0 * vv.z;
            acc3 = acc3 * a0 + p0 * vv.w;
            m = nm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv = 1.0f / l;
    *(device bfloat4*)(out + ((uint64_t)row * 48ull + qh) * 128ull + lane * 4u) =
        bfloat4((bfloat)(acc0 * inv), (bfloat)(acc1 * inv), (bfloat)(acc2 * inv), (bfloat)(acc3 * inv));
}

struct InkElemParams {
    uint count;
    uint H;
};

// Fused Split-K Reduce (SK=4) + residual add + RMSNorm for DSpark layers! Kills 10 dispatches + 10 barriers/cycle!
// Grid: (rows, 1, 1), TG: (256, 1, 1)
kernel void ink_dspark_res_norm_sk(
    device bfloat* resid          [[buffer(0)]], // updated in place: resid += sum_sk(partial)
    device const float* sk_part   [[buffer(1)]], // [SK, rows, H]
    device const bfloat* norm_w   [[buffer(2)]],
    device bfloat* norm_out       [[buffer(3)]],
    constant InkElemParams& p     [[buffer(4)]], // count = rows, H = SK
    uint row                      [[threadgroup_position_in_grid]],
    uint tid                      [[thread_position_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    if (row >= p.count) return;
    uint SK = p.H;
    uint total_mn = p.count * INK_H;
    float reg[18];
    float ss = 0.0f;
    device bfloat* rp = resid + (uint64_t)row * INK_H;
    for (uint k = 0u; k < 18u; ++k) {
        uint d = tid + k * 256u;
        uint idx = row * INK_H + d;
        float dsum = 0.0f;
        for (uint sk = 0u; sk < SK; ++sk) dsum += sk_part[(uint64_t)sk * total_mn + idx];
        float v = (float)rp[d] + (float)(bfloat)dsum;
        rp[d] = (bfloat)v;
        reg[k] = (float)(bfloat)v;
        ss += reg[k] * reg[k];
    }
    threadgroup float red[8];
    float s = simd_sum(ss);
    if (lane == 0u) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f; for (uint j = 0u; j < 8u; ++j) tot += red[j];
    float inv = metal::precise::rsqrt(tot / (float)INK_H + INK_EPS);
    device bfloat* op = norm_out + (uint64_t)row * INK_H;
    for (uint k = 0u; k < 18u; ++k) {
        uint d = tid + k * 256u;
        op[d] = (bfloat)(reg[k] * inv * (float)norm_w[d]);
    }
}

// Fused residual add + RMSNorm for DSpark layers
// Grid: (rows, 1, 1), TG: (256, 1, 1)
kernel void ink_dspark_res_norm(
    device bfloat* resid          [[buffer(0)]], // updated in place: resid += delta
    device const bfloat* delta    [[buffer(1)]],
    device const bfloat* norm_w   [[buffer(2)]],
    device bfloat* norm_out       [[buffer(3)]],
    constant InkElemParams& p     [[buffer(4)]],
    uint row                      [[threadgroup_position_in_grid]],
    uint tid                      [[thread_position_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    if (row >= p.count) return;
    float reg[18];
    float ss = 0.0f;
    device bfloat* rp = resid + (uint64_t)row * INK_H;
    device const bfloat* dp = delta + (uint64_t)row * INK_H;
    for (uint k = 0u; k < 18u; ++k) {
        uint d = tid + k * 256u;
        float v = (float)rp[d] + (float)dp[d];
        rp[d] = (bfloat)v;
        reg[k] = (float)(bfloat)v;
        ss += reg[k] * reg[k];
    }
    threadgroup float red[8];
    float s = simd_sum(ss);
    if (lane == 0u) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f; for (uint j = 0u; j < 8u; ++j) tot += red[j];
    float inv = metal::precise::rsqrt(tot / (float)INK_H + INK_EPS);
    device bfloat* op = norm_out + (uint64_t)row * INK_H;
    for (uint k = 0u; k < 18u; ++k) {
        uint d = tid + k * 256u;
        op[d] = (bfloat)(reg[k] * inv * (float)norm_w[d]);
    }
}

// DSpark SwiGLU: silu(g) * u
// Grid: (ceil(count/256), 1, 1), TG: (256, 1, 1)
kernel void ink_dspark_swiglu(
    device const bfloat* g    [[buffer(0)]],
    device const bfloat* u    [[buffer(1)]],
    device bfloat* out        [[buffer(2)]],
    constant InkElemParams& p [[buffer(3)]],
    uint i                    [[thread_position_in_grid]]
) {
    if (i >= p.count) return;
    float gv = (float)g[i];
    out[i] = (bfloat)((gv / (1.0f + metal::precise::exp(-gv))) * (float)u[i]);
}

// DSpark Markov RNN Step (1 TG of 256 threads):
//   inputs = concat[state(256), markov_w1[prev_tok](256), hidden[step](4608), f_rnn(4608)] -> len 9728
//   proj = rnn_proj(inputs) -> [768] (3 * 256)
//   gate = sigmoid(proj[0..255]), state = bf16(bf16(gate*state) + bf16((1-gate)*tanh(proj[256..511])))
//   latent = bf16(tanh(proj[512..767]))
struct InkMarkovRnnParams {
    uint step;
    uint use_buf_tok; // 0 -> tok_id, 1 -> draft_toks[step]
    uint tok_id;
    uint _pad;
};

// Fast DSpark Markov RNN Step using precomputed kappa_y[step, 768] + kappa_f[768]!
// Reads ONLY rnn_w_sm [768, 512] = 768 KB (19x smaller -> fits 100% in L2!)
// Grid: (1, 1, 1), TG: (256, 1, 1)
kernel void ink_dspark_rnn_fast(
    device bfloat* state          [[buffer(0)]], // [256] in-place
    device const bfloat* markov_w1 [[buffer(1)]], // [201024, 256]
    device const float* kappa_y   [[buffer(2)]], // [7, 768] F32
    device const float* kappa_f   [[buffer(3)]], // [768] F32
    device const bfloat* rnn_w_sm [[buffer(4)]], // [768, 512] BF16
    device const bfloat* rnn_b    [[buffer(5)]], // [768] BF16
    device const uint* draft_toks [[buffer(6)]], // [8]
    device bfloat* latent_out     [[buffer(7)]], // [256]
    constant InkMarkovRnnParams& p [[buffer(8)]],
    uint i                        [[thread_position_in_threadgroup]]
) {
    uint tok = p.use_buf_tok ? draft_toks[p.step] : p.tok_id;
    threadgroup bfloat sh_s[256];
    threadgroup bfloat sh_m[256];
    sh_s[i] = state[i];
    sh_m[i] = markov_w1[(uint64_t)tok * 256ull + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float vals[3];
    for (uint part = 0u; part < 3u; ++part) {
        uint ch = part * 256u + i;
        device const bfloat* wr = rnn_w_sm + (uint64_t)ch * 512ull;
        float acc = (float)rnn_b[ch] + kappa_y[(uint64_t)p.step * 768ull + ch] + kappa_f[ch];
        for (uint d = 0u; d < 256u; d += 4u) {
            float4 sv = float4(*(threadgroup const bfloat4*)(sh_s + d));
            float4 wv = float4(*(device const bfloat4*)(wr + d));
            acc += dot(sv, wv);
        }
        for (uint d = 0u; d < 256u; d += 4u) {
            float4 mv = float4(*(threadgroup const bfloat4*)(sh_m + d));
            float4 wv = float4(*(device const bfloat4*)(wr + 256u + d));
            acc += dot(mv, wv);
        }
        vals[part] = (float)(bfloat)acc;
    }
    bfloat gate = (bfloat)sigmoid_f32(vals[0]);
    bfloat cand = (bfloat)metal::precise::tanh(vals[1]);
    bfloat keep = (bfloat)(1.0f - (float)gate);
    state[i] = (bfloat)((float)(bfloat)((float)gate * (float)sh_s[i]) + (float)(bfloat)((float)keep * (float)cand));
    latent_out[i] = (bfloat)metal::precise::tanh(vals[2]);
}

// Grid: (1, 1, 1), TG: (256, 1, 1)
kernel void ink_dspark_rnn_step(
    device bfloat* state          [[buffer(0)]], // [256] in-place
    device const bfloat* markov_w1 [[buffer(1)]], // [201024, 256]
    device const bfloat* hidden   [[buffer(2)]], // [7, 4608] (mask rows 1..7)
    device const bfloat* f_rnn    [[buffer(3)]], // [4608]
    device const bfloat* rnn_w    [[buffer(4)]], // [768, 9728]
    device const bfloat* rnn_b    [[buffer(5)]], // [768]
    device const uint* draft_toks [[buffer(6)]], // [8]
    device bfloat* latent_out     [[buffer(7)]], // [256]
    constant InkMarkovRnnParams& p [[buffer(8)]],
    uint i                        [[thread_position_in_threadgroup]]
) {
    uint tok = p.use_buf_tok ? draft_toks[p.step] : p.tok_id;
    threadgroup bfloat sh_s[256];
    threadgroup bfloat sh_m[256];
    sh_s[i] = state[i];
    sh_m[i] = markov_w1[(uint64_t)tok * 256ull + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const bfloat* h_row = hidden + (uint64_t)p.step * INK_H;
    float vals[3];
    for (uint part = 0u; part < 3u; ++part) {
        uint ch = part * 256u + i;
        device const bfloat* wr = rnn_w + (uint64_t)ch * 9728ull;
        float acc = (float)rnn_b[ch];
        for (uint d = 0u; d < 256u; ++d) acc += (float)sh_s[d] * (float)wr[d];
        for (uint d = 0u; d < 256u; ++d) acc += (float)sh_m[d] * (float)wr[256u + d];
        for (uint d = 0u; d < INK_H; d += 4u) {
            float4 hv = float4(*(device const bfloat4*)(h_row + d));
            float4 wv = float4(*(device const bfloat4*)(wr + 512u + d));
            acc += dot(hv, wv);
        }
        for (uint d = 0u; d < INK_H; d += 4u) {
            float4 fv = float4(*(device const bfloat4*)(f_rnn + d));
            float4 wv = float4(*(device const bfloat4*)(wr + 512u + INK_H + d));
            acc += dot(fv, wv);
        }
        vals[part] = (float)(bfloat)acc;
    }
    bfloat gate = (bfloat)sigmoid_f32(vals[0]);
    bfloat cand = (bfloat)metal::precise::tanh(vals[1]);
    bfloat keep = (bfloat)(1.0f - (float)gate);
    state[i] = (bfloat)((float)(bfloat)((float)gate * (float)sh_s[i]) + (float)(bfloat)((float)keep * (float)cand));
    latent_out[i] = (bfloat)metal::precise::tanh(vals[2]);
}

// DSpark Markov Logits + Argmax (part 1: per-TG argmax over 256 vocab entries -> group_v, group_i)
// base_logits[step, v] + fold_bias[v] + dot(latent[256], fold_weight[v, 256]) -> softcap 30 -> argmax!
struct InkMarkovLogitsParams {
    uint V;      // 200058
    uint step;   // 0..6
    uint n_groups;
    uint _pad;
};

// Q8_0 SLC-resident Markov Logits + Exact Softmax Partition Sum (fold_w_q8 is 51 MB -> fits 100% inside 96 MB M5 Ultra SLC!)
// Grid: (ceil(V/256), 1, 1), TG: (256, 1, 1)
kernel void ink_dspark_markov_logits_q8(
    device const float* base_logits [[buffer(0)]], // [7, V] (offset to slot's mask rows)
    device const char* fold_w_q8    [[buffer(1)]], // [256, V] int8
    device const float* fold_w_sc   [[buffer(2)]], // [256] per-dim scale
    device const bfloat* fold_b     [[buffer(3)]], // [V]
    device const bfloat* latent     [[buffer(4)]], // [256]
    device float* grp_val           [[buffer(5)]], // [n_groups]
    device uint* grp_idx            [[buffer(6)]], // [n_groups]
    device float* grp_sum           [[buffer(7)]], // [n_groups]
    constant InkMarkovLogitsParams& p [[buffer(8)]],
    uint tg                         [[threadgroup_position_in_grid]],
    uint tid                        [[thread_position_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    threadgroup float sh_lat[256];
    sh_lat[tid] = (float)latent[tid] * fold_w_sc[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint v = tg * 256u + tid;
    float my_lv = -INFINITY;
    uint li = 0xFFFFFFFFu;
    if (v < p.V) {
        float acc = (float)fold_b[v];
        for (uint d = 0u; d < 256u; ++d) {
            acc = fma(sh_lat[d], (float)fold_w_q8[(uint64_t)d * p.V + v], acc);
        }
        float raw = base_logits[(uint64_t)p.step * p.V + v] + (float)(bfloat)acc;
        my_lv = softcap_f32(raw, 30.0f);
        li = v;
    }
    float lv = my_lv;
    for (ushort off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_xor(lv, off);
        uint oi  = simd_shuffle_xor(li, off);
        if (ov > lv || (ov == lv && oi < li)) { lv = ov; li = oi; }
    }
    threadgroup float sv[8];
    threadgroup uint si[8];
    threadgroup float tg_max_sh;
    if (lane == 0u) { sv[sg] = lv; si[sg] = li; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = sv[0]; uint bi = si[0];
        for (uint j = 1u; j < 8u; ++j) {
            if (sv[j] > bv || (sv[j] == bv && si[j] < bi)) { bv = sv[j]; bi = si[j]; }
        }
        grp_val[tg] = bv;
        grp_idx[tg] = bi;
        tg_max_sh = bv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ev = (v < p.V) ? metal::precise::exp(my_lv - tg_max_sh) : 0.0f;
    float es = simd_sum(ev);
    if (lane == 0u) sv[sg] = es;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint j = 0u; j < 8u; ++j) tot += sv[j];
        grp_sum[tg] = tot;
    }
}

// Grid: (ceil(V/256), 1, 1), TG: (256, 1, 1)
// Note: fold_weight is stored transposed [256, V] BF16 for 100% coalesced reads across 256 vocab threads!
kernel void ink_dspark_markov_logits(
    device const float* base_logits [[buffer(0)]], // [7, V] raw (uncapped) base logits
    device const bfloat* fold_w_t   [[buffer(1)]], // [256, V] transposed!
    device const bfloat* fold_b     [[buffer(2)]], // [V]
    device const bfloat* latent     [[buffer(3)]], // [256]
    device float* grp_val           [[buffer(4)]], // [n_groups]
    device uint* grp_idx            [[buffer(5)]], // [n_groups]
    device float* grp_sum           [[buffer(6)]], // [n_groups]
    constant InkMarkovLogitsParams& p [[buffer(7)]],
    uint tg                         [[threadgroup_position_in_grid]],
    uint tid                        [[thread_position_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    threadgroup float sh_lat[256];
    sh_lat[tid] = (float)latent[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint v = tg * 256u + tid;
    float my_lv = -INFINITY;
    uint li = 0xFFFFFFFFu;
    if (v < p.V) {
        float acc = (float)fold_b[v];
        for (uint d = 0u; d < 256u; ++d) {
            acc = fma(sh_lat[d], (float)fold_w_t[(uint64_t)d * p.V + v], acc);
        }
        float raw = base_logits[(uint64_t)p.step * p.V + v] + (float)(bfloat)acc;
        my_lv = softcap_f32(raw, 30.0f);
        li = v;
    }
    float lv = my_lv;
    for (ushort off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_xor(lv, off);
        uint oi  = simd_shuffle_xor(li, off);
        if (ov > lv || (ov == lv && oi < li)) { lv = ov; li = oi; }
    }
    threadgroup float sv[8];
    threadgroup uint si[8];
    threadgroup float tg_max_sh;
    if (lane == 0u) { sv[sg] = lv; si[sg] = li; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = sv[0]; uint bi = si[0];
        for (uint j = 1u; j < 8u; ++j) {
            if (sv[j] > bv || (sv[j] == bv && si[j] < bi)) { bv = sv[j]; bi = si[j]; }
        }
        grp_val[tg] = bv;
        grp_idx[tg] = bi;
        tg_max_sh = bv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ev = (v < p.V) ? metal::precise::exp(my_lv - tg_max_sh) : 0.0f;
    float es = simd_sum(ev);
    if (lane == 0u) sv[sg] = es;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint j = 0u; j < 8u; ++j) tot += sv[j];
        grp_sum[tg] = tot;
    }
}

// Part 2: reduce n_groups -> draft_toks[step + 1] + exact softmax draft_conf[step]!
// Grid: (1, 1, 1), TG: (256, 1, 1)
kernel void ink_dspark_markov_reduce(
    device const float* grp_val [[buffer(0)]],
    device const uint* grp_idx  [[buffer(1)]],
    device const float* grp_sum [[buffer(2)]],
    device uint* draft_toks     [[buffer(3)]],
    device float* draft_conf    [[buffer(4)]],
    constant InkMarkovLogitsParams& p [[buffer(5)]],
    uint tid                    [[thread_position_in_threadgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    float bv = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    for (uint g = tid; g < p.n_groups; g += 256u) {
        float v = grp_val[g]; uint idx = grp_idx[g];
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    }
    for (ushort off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_xor(bv, off);
        uint oi  = simd_shuffle_xor(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    threadgroup float sv[8];
    threadgroup uint si[8];
    threadgroup float gmax_sh;
    if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float rv = sv[0]; uint ri = si[0];
        for (uint j = 1u; j < 8u; ++j) {
            if (sv[j] > rv || (sv[j] == rv && si[j] < ri)) { rv = sv[j]; ri = si[j]; }
        }
        draft_toks[p.step + 1u] = ri;
        gmax_sh = rv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gm = gmax_sh;
    float zs = 0.0f;
    for (uint g = tid; g < p.n_groups; g += 256u) {
        zs += grp_sum[g] * metal::precise::exp(grp_val[g] - gm);
    }
    float z_sg = simd_sum(zs);
    if (lane == 0u) sv[sg] = z_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float ztot = 0.0f;
        for (uint j = 0u; j < 8u; ++j) ztot += sv[j];
        draft_conf[p.step] = 1.0f / max(ztot, 1.0f);
    }
}

// Q4_G64 affine matmul for ultra-fast DSpark draft LM head (M=7 rows x V=200058, K=4608)!
// 100% lossless since target verifies every proposed token with exact BF16 unembed!
struct InkQ4Params {
    uint M;
    uint N;
    uint K;
    uint _pad;
};

// Grid: (ceil(N/64), ceil(M/16), 1), TG: (128, 1, 1)
kernel void ink_gemm_q4_nax_m16(
    device const bfloat* X     [[buffer(0)]], // [M, K]
    device const uint* W       [[buffer(1)]], // [N, K/8] packed 4-bit
    device const bfloat* S     [[buffer(2)]], // [N, K/64]
    device const bfloat* B     [[buffer(3)]], // [N, K/64]
    device float* Y            [[buffer(4)]], // [M, N] F32 raw (uncapped)
    constant InkQ4Params& p    [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]]
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * 16u;
    if (n0 >= p.N || m0 >= p.M) return;

    threadgroup bfloat smX[16][64];
    threadgroup bfloat smW[64][64];

    tensor<threadgroup bfloat, extents<int, 64, 16>, tensor_inline> tX(&smX[0][0], extents<int, 64, 16>());
    tensor<threadgroup bfloat, extents<int, 64, 64>, tensor_inline> tW(&smW[0][0], extents<int, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(16, 16, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.get_destination_cooperative_tensor<decltype(tX.slice<64, 16>(0, 0)),
                                                     decltype(tW.slice<64, 16>(0, 0)), float>();
    for (int i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    uint words_per_row = p.K >> 3;
    uint groups_per_row = p.K >> 6;
    uint wr_idx = tid >> 1, wh_idx = tid & 1u;
    uint vid = min(n0 + wr_idx, p.N - 1u);
    device const uint* wr_base = W + (uint64_t)vid * words_per_row;
    device const bfloat* sr_base = S + (uint64_t)vid * groups_per_row;
    device const bfloat* br_base = B + (uint64_t)vid * groups_per_row;

    uint xr = tid >> 3, xc = (tid & 7u) << 3;
    for (uint g = 0u; g < groups_per_row; ++g) {
        float sc = (float)sr_base[g], bi = (float)br_base[g];
        uint4 q4 = *(device const uint4*)(wr_base + g * 8u + wh_idx * 4u);
        threadgroup bfloat4* wdst = (threadgroup bfloat4*)(&smW[wr_idx][wh_idx * 32u]);
        for (uint j = 0u; j < 4u; ++j) {
            uint wd = q4[j];
            wdst[2u * j + 0u] = bfloat4(fma(sc, float4(wd & 15u, (wd >> 4u) & 15u, (wd >> 8u) & 15u, (wd >> 12u) & 15u), bi));
            wdst[2u * j + 1u] = bfloat4(fma(sc, float4((wd >> 16u) & 15u, (wd >> 20u) & 15u, (wd >> 24u) & 15u, wd >> 28u), bi));
        }
        if (m0 + xr < p.M)
            *(threadgroup ulong2*)(&smX[xr][xc]) = *(device const ulong2*)(X + (uint64_t)(m0 + xr) * p.K + g * 64u + xc);
        else
            *(threadgroup ulong2*)(&smX[xr][xc]) = ulong2(0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sX = tX.slice<64, 16>(0, 0);
        auto sW = tW.slice<64, 16>(0, (int)(sg * 16u));
        op.run(sX, sW, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            uint rr = m0 + (uint)idx[1];
            uint cc = n0 + sg * 16u + (uint)idx[0];
            if (rr < p.M && cc < p.N) {
                Y[(uint64_t)rr * p.N + cc] = (float)(bfloat)acc[i];
            }
        }
    }
}

// Q4_G64 affine matmul -> BF16 output (for 5 DSpark draft layers: 4x less DRAM traffic -> ~1.5ms for all 5L!)
// BM=16, BN=64, BK=64, 4 SGs. Grid: (ceil(N/64), ceil(M/16), 1), TG: (128, 1, 1)
kernel void ink_gemm_q4_bf16_nax_m16(
    device const bfloat* X     [[buffer(0)]],
    device const uint* W       [[buffer(1)]],
    device const bfloat* S     [[buffer(2)]],
    device const bfloat* B     [[buffer(3)]],
    device bfloat* Y           [[buffer(4)]],
    constant InkQ4Params& p    [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]]
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * 16u;
    if (n0 >= p.N || m0 >= p.M) return;

    threadgroup bfloat smX[16][64];
    threadgroup bfloat smW[64][64];

    tensor<threadgroup bfloat, extents<int, 64, 16>, tensor_inline> tX(&smX[0][0], extents<int, 64, 16>());
    tensor<threadgroup bfloat, extents<int, 64, 64>, tensor_inline> tW(&smW[0][0], extents<int, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(16, 16, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.get_destination_cooperative_tensor<decltype(tX.slice<64, 16>(0, 0)),
                                                     decltype(tW.slice<64, 16>(0, 0)), float>();
    for (int i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    uint words_per_row = p.K >> 3, groups_per_row = p.K >> 6;
    uint wr_idx = tid >> 1, wh_idx = tid & 1u;
    uint vid = min(n0 + wr_idx, p.N - 1u);
    device const uint* wr_base = W + (uint64_t)vid * words_per_row;
    device const bfloat* sr_base = S + (uint64_t)vid * groups_per_row;
    device const bfloat* br_base = B + (uint64_t)vid * groups_per_row;

    uint xr = tid >> 3, xc = (tid & 7u) << 3;
    for (uint g = 0u; g < groups_per_row; ++g) {
        float sc = (float)sr_base[g], bi = (float)br_base[g];
        uint4 q4 = *(device const uint4*)(wr_base + g * 8u + wh_idx * 4u);
        threadgroup bfloat4* wdst = (threadgroup bfloat4*)(&smW[wr_idx][wh_idx * 32u]);
        for (uint j = 0u; j < 4u; ++j) {
            uint wd = q4[j];
            wdst[2u * j + 0u] = bfloat4(fma(sc, float4(wd & 15u, (wd >> 4u) & 15u, (wd >> 8u) & 15u, (wd >> 12u) & 15u), bi));
            wdst[2u * j + 1u] = bfloat4(fma(sc, float4((wd >> 16u) & 15u, (wd >> 20u) & 15u, (wd >> 24u) & 15u, wd >> 28u), bi));
        }
        if (m0 + xr < p.M)
            *(threadgroup ulong2*)(&smX[xr][xc]) = *(device const ulong2*)(X + (uint64_t)(m0 + xr) * p.K + g * 64u + xc);
        else
            *(threadgroup ulong2*)(&smX[xr][xc]) = ulong2(0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sX = tX.slice<64, 16>(0, 0);
        auto sW = tW.slice<64, 16>(0, (int)(sg * 16u));
        op.run(sX, sW, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            uint rr = m0 + (uint)idx[1], cc = n0 + sg * 16u + (uint)idx[0];
            if (rr < p.M && cc < p.N) Y[(uint64_t)rr * p.N + cc] = (bfloat)acc[i];
        }
    }
}

// Split-K Q4_G64 NAX (BM=16, BN=32, BK=64, 4 SGs, SK=p._pad) for DSpark q4_down_proj & q4_o_proj!
// Writes FP32 partial [SK, M, N]. Grid: (ceil(N/32), SK, ceil(M/16)), TG: (128, 1, 1)
kernel void ink_gemm_q4_nax_sk(
    device const bfloat* X     [[buffer(0)]],
    device const uint* W       [[buffer(1)]],
    device const bfloat* S     [[buffer(2)]],
    device const bfloat* B     [[buffer(3)]],
    device float* partial      [[buffer(4)]], // [SK, M, N]
    constant InkQ4Params& p    [[buffer(5)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]]
) {
    uint num_n = (p.N + 31u) >> 5;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    uint sk = tgid.y, SK = p._pad;
    uint m0 = tgid.z * 16u;
    if (n0 >= p.N || m0 >= p.M || sk >= SK) return;

    uint groups_per_row = p.K >> 6;
    uint g_per = (groups_per_row + SK - 1u) / SK;
    uint g_start = sk * g_per;
    uint g_end = min(groups_per_row, (sk + 1u) * g_per);

    threadgroup bfloat smX[16][64];
    threadgroup bfloat smW[32][64];

    tensor<threadgroup bfloat, extents<int, 64, 16>, tensor_inline> tX(&smX[0][0], extents<int, 64, 16>());
    tensor<threadgroup bfloat, extents<int, 64, 32>, tensor_inline> tW(&smW[0][0], extents<int, 64, 32>());

    constexpr auto desc = matmul2d_descriptor(16, 8, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.get_destination_cooperative_tensor<decltype(tX.slice<64, 16>(0, 0)),
                                                     decltype(tW.slice<64, 8>(0, 0)), float>();
    for (int i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    uint words_per_row = p.K >> 3;
    uint wr_idx = tid >> 2, wh_idx = tid & 3u;
    uint vid = min(n0 + wr_idx, p.N - 1u);
    device const uint* wr_base = W + (uint64_t)vid * words_per_row;
    device const bfloat* sr_base = S + (uint64_t)vid * groups_per_row;
    device const bfloat* br_base = B + (uint64_t)vid * groups_per_row;

    uint xr = tid >> 3, xc = (tid & 7u) << 3;
    for (uint g = g_start; g < g_end; ++g) {
        float sc = (float)sr_base[g], bi = (float)br_base[g];
        uint2 q4 = *(device const uint2*)(wr_base + g * 8u + wh_idx * 2u);
        threadgroup bfloat4* wdst = (threadgroup bfloat4*)(&smW[wr_idx][wh_idx * 16u]);
        uint wd0 = q4.x, wd1 = q4.y;
        wdst[0] = bfloat4(fma(sc, float4(wd0 & 15u, (wd0 >> 4u) & 15u, (wd0 >> 8u) & 15u, (wd0 >> 12u) & 15u), bi));
        wdst[1] = bfloat4(fma(sc, float4((wd0 >> 16u) & 15u, (wd0 >> 20u) & 15u, (wd0 >> 24u) & 15u, wd0 >> 28u), bi));
        wdst[2] = bfloat4(fma(sc, float4(wd1 & 15u, (wd1 >> 4u) & 15u, (wd1 >> 8u) & 15u, (wd1 >> 12u) & 15u), bi));
        wdst[3] = bfloat4(fma(sc, float4((wd1 >> 16u) & 15u, (wd1 >> 20u) & 15u, (wd1 >> 24u) & 15u, wd1 >> 28u), bi));
        if (m0 + xr < p.M)
            *(threadgroup ulong2*)(&smX[xr][xc]) = *(device const ulong2*)(X + (uint64_t)(m0 + xr) * p.K + g * 64u + xc);
        else
            *(threadgroup ulong2*)(&smX[xr][xc]) = ulong2(0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sX = tX.slice<64, 16>(0, 0);
        auto sW = tW.slice<64, 8>(0, (int)(sg * 8u));
        op.run(sX, sW, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint64_t sk_off = (uint64_t)sk * p.M * p.N;
    for (int i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            uint rr = m0 + (uint)idx[1], cc = n0 + sg * 8u + (uint)idx[0];
            if (rr < p.M && cc < p.N) partial[sk_off + (uint64_t)rr * p.N + cc] = acc[i];
        }
    }
}

// Runtime GPU BF16 -> Q4_G64 quantizer (runs once at startup for DSpark draft LM head & draft layers!)
// Grid: (N, K/64, 1), TG: (64, 1, 1)
kernel void ink_quantize_bf16_to_q4(
    device const bfloat* src   [[buffer(0)]], // [N, K]
    device uint* dst_w         [[buffer(1)]], // [N, K/8]
    device bfloat* dst_s       [[buffer(2)]], // [N, K/64]
    device bfloat* dst_b       [[buffer(3)]], // [N, K/64]
    constant InkQ4Params& p    [[buffer(4)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint row = tgid.x, g = tgid.y;
    if (row >= p.N) return;
    float v = (float)src[(uint64_t)row * p.K + g * 64u + tid];
    float mn = simd_min(v), mx = simd_max(v);
    threadgroup float smin[2], smax[2];
    if (lane == 0u) { smin[sg] = mn; smax[sg] = mx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmin = min(smin[0], smin[1]);
    float gmax = max(smax[0], smax[1]);
    float sc = (gmax - gmin) / 15.0f;
    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    uint q = (uint)clamp((int)rint((v - gmin) * inv), 0, 15);
    threadgroup uint sq[64];
    sq[tid] = q;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 8u) {
        uint word = 0u;
        for (uint j = 0u; j < 8u; ++j) word |= (sq[tid * 8u + j] << (4u * j));
        dst_w[(uint64_t)row * (p.K >> 3) + g * 8u + tid] = word;
    }
    if (tid == 0u) {
        dst_s[(uint64_t)row * (p.K >> 6) + g] = (bfloat)sc;
        dst_b[(uint64_t)row * (p.K >> 6) + g] = (bfloat)gmin;
    }
}
