#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "arena.hpp"
#include "metal_bridge.h"
#include "weights.hpp"

namespace ink2 {

struct ProfileStats {
    double total_ms = 0.0;
    double bank0_ms = 0.0;
    double bank1_ms = 0.0;
    double dspark_obs_ms = 0.0;
    double dspark_prop_ms = 0.0;
    uint64_t calls = 0;
    uint64_t tokens_emitted = 0;
    uint64_t draft_proposed = 0;
    uint64_t draft_accepted = 0;
    uint64_t spec_cycles = 0;
    void reset() {
        total_ms = bank0_ms = bank1_ms = dspark_obs_ms = dspark_prop_ms = 0.0;
        calls = tokens_emitted = draft_proposed = draft_accepted = spec_cycles = 0;
    }
};

struct LayerDiag {
    double l2[8] = {};
    uint32_t layer_ids[8] = {0, 1, 5, 6, 11, 40, 47, 48};
};

class Inkling2Engine {
public:
    static constexpr uint32_t MAX_SLOTS = 4;
    static constexpr uint32_t MAX_GLOBAL_CTX = 32768;
    static constexpr uint32_t MAX_M = 4096; // prefill chunk size (1 chunk for 4K -> 1x MoE weight reads!)
    static constexpr uint32_t MAX_VERIFY_B = 8; // 1 anchor + 7 drafts
    static constexpr uint32_t MAX_SPLITS = 16;

    MMContext* ctx = nullptr;
    ModelWeights weights;
    std::unique_ptr<ergo::MetalArena> kv_arena;
    std::unique_ptr<ergo::MetalArena> scratch_arena;
    MMArgTable* at = nullptr;

    // Pipelines
    MMPipeline* p_first_touch = nullptr;
    MMPipeline* p_embed_norm = nullptr;
    MMPipeline* p_rms_norm = nullptr;
    MMPipeline* p_attn_res_mix_norm = nullptr;
    MMPipeline* p_short_conv = nullptr;
    MMPipeline* p_dynamic_conv = nullptr;
    MMPipeline* p_sk_attn_sconv = nullptr;
    MMPipeline* p_qkv_prep = nullptr;
    MMPipeline* p_attn_decode_gqa6 = nullptr;
    MMPipeline* p_attn_merge_gate = nullptr;
    MMPipeline* p_attn_prefill_flash = nullptr;
    MMPipeline* p_gemv_bf16_b1 = nullptr;
    MMPipeline* p_gemv_bf16_mb4 = nullptr;
    MMPipeline* p_gemv_bf16_to_f32 = nullptr;
    MMPipeline* p_gemm_bf16_nax_m16 = nullptr;
    MMPipeline* p_gemm_bf16_nax_m16_n32 = nullptr;
    MMPipeline* p_gemm_bf16_nax_m64 = nullptr;
    MMPipeline* p_gemm_bf16_nax_sk = nullptr;
    MMPipeline* p_sk_reduce = nullptr;
    MMPipeline* p_unembed_b1 = nullptr;
    MMPipeline* p_unembed_nax = nullptr;
    MMPipeline* p_argmax_f32 = nullptr;
    MMPipeline* p_router = nullptr;
    MMPipeline* p_router_select = nullptr;
    MMPipeline* p_router_select_buckets = nullptr;
    MMPipeline* p_buckets = nullptr;
    MMPipeline* p_nax_tiles = nullptr;
    MMPipeline* p_moe_gather = nullptr;
    MMPipeline* p_moe_gu_nv_b1 = nullptr;
    MMPipeline* p_moe_dn_nv_b1 = nullptr;
    MMPipeline* p_moe_gu_nv_grp = nullptr;
    MMPipeline* p_moe_dn_nv_grp = nullptr;
    MMPipeline* p_moe_gu_nv_nax = nullptr;
    MMPipeline* p_moe_dn_nv_nax = nullptr;
    MMPipeline* p_moe_gu_mx_b1 = nullptr;
    MMPipeline* p_moe_dn_mx_b1 = nullptr;
    MMPipeline* p_moe_gu_mx_grp = nullptr;
    MMPipeline* p_moe_dn_mx_grp = nullptr;
    MMPipeline* p_moe_gu_mx_nax = nullptr;
    MMPipeline* p_moe_dn_mx_nax = nullptr;
    MMPipeline* p_moe_combine = nullptr;
    MMPipeline* p_moe_combine_sconv = nullptr;
    // DSpark pipelines
    MMPipeline* p_dsp_fuse = nullptr;
    MMPipeline* p_dsp_init_blk = nullptr;
    MMPipeline* p_dsp_split_qkv = nullptr;
    MMPipeline* p_dsp_qkv_rope = nullptr;
    MMPipeline* p_dsp_attn = nullptr;
    MMPipeline* p_dsp_res_norm = nullptr;
    MMPipeline* p_dsp_res_norm_sk = nullptr;
    MMPipeline* p_dsp_swiglu = nullptr;
    MMPipeline* p_dsp_rnn = nullptr;
    MMPipeline* p_dsp_rnn_fast = nullptr;
    MMPipeline* p_dsp_mk_logits = nullptr;
    MMPipeline* p_dsp_mk_logits_q8 = nullptr;
    MMPipeline* p_dsp_mk_reduce = nullptr;
    MMPipeline* p_gemm_q4_nax = nullptr;
    MMPipeline* p_gemm_q4_bf16_nax = nullptr;
    MMPipeline* p_gemm_q4_nax_sk = nullptr;
    MMPipeline* p_quant_q4 = nullptr;

    // KV caches & conv states (in shared kv_arena -> visible to all 3 banks!)
    ergo::Slice k_cache[N_LAYERS];
    ergo::Slice v_cache[N_LAYERS];
    ergo::Slice k_conv_st[N_LAYERS];    // [MAX_SLOTS, 3, 1024] F32
    ergo::Slice v_conv_st[N_LAYERS];    // [MAX_SLOTS, 3, 1024] F32
    ergo::Slice attn_conv_st[N_LAYERS]; // [MAX_SLOTS, 3, 4608] F32
    ergo::Slice mlp_conv_st[N_LAYERS];  // [MAX_SLOTS, 3, 4608] F32

    // Verify rollback windows (per-slot, up to 3 + MAX_VERIFY_B = 11 rows per slot!)
    ergo::Slice xp_k[N_LAYERS];    // [MAX_SLOTS, 11, 1024] F32
    ergo::Slice xp_v[N_LAYERS];    // [MAX_SLOTS, 11, 1024] F32
    ergo::Slice xp_attn[N_LAYERS]; // [MAX_SLOTS, 11, 4608] F32
    ergo::Slice xp_mlp[N_LAYERS];  // [MAX_SLOTS, 11, 4608] F32

    // DSpark per-slot context KV cache & f_rnn state
    ergo::Slice dsp_ctx_k[DSP_LAYERS]; // [MAX_SLOTS, 8, 1024, 128] BF16
    ergo::Slice dsp_ctx_v[DSP_LAYERS]; // [MAX_SLOTS, 8, 1024, 128] BF16
    ergo::Slice dsp_f_rnn[MAX_SLOTS];  // [4608] BF16
    uint32_t dsp_committed[MAX_SLOTS] = {};

    // Per-slot token position, Martingale calibration, & live timing model for Bayes-Optimal Pruner
    uint32_t slot_pos[MAX_SLOTS] = {};
    float slot_acc_ema[MAX_SLOTS] = {0.65f, 0.65f, 0.65f, 0.65f};
    float slot_cal[MAX_SLOTS] = {1.0f, 1.0f, 1.0f, 1.0f};
    float verify_ms_ema[9] = {29.0f, 29.0f, 34.0f, 39.0f, 44.0f, 49.0f, 54.0f, 58.0f, 62.0f};
    float prop_c1_ms_ema = 4.8f;
    float batch_base_ms_ema = 38.0f;
    float batch_per_tok_ms_ema = 2.6f;
    float prop_batch_ms_ema = 8.8f;
    bool enable_bayes_pruner = true;

    // Scratch buffers (in shared scratch_arena)
    ergo::Slice h_buf;         // [MAX_M, 4608] BF16
    ergo::Slice res_buf;       // [MAX_M, 4608] F32
    ergo::Slice norm_q;        // [MAX_M, 4608] BF16
    ergo::Slice norm_k;        // [MAX_M, 4608] BF16
    ergo::Slice norm_v;        // [MAX_M, 4608] BF16
    ergo::Slice blocks_buf;    // [8, MAX_M, 4608] F32
    ergo::Slice in_proj_out;   // [MAX_M, 15120] BF16
    ergo::Slice k_proj_out;    // [MAX_M, 1056] BF16
    ergo::Slice v_proj_out;    // [MAX_M, 1056] BF16
    ergo::Slice k_conv_out;    // [MAX_M, 1024] BF16
    ergo::Slice v_conv_out;    // [MAX_M, 1024] F32
    ergo::Slice q_buf;         // [MAX_M, 48, 128] BF16
    ergo::Slice r_buf;         // [MAX_M, 48, 16] BF16
    ergo::Slice attn_out;      // [MAX_M, 6144] BF16
    ergo::Slice o_out;         // [MAX_M, 4608] BF16
    ergo::Slice part_o;        // [32, 48, MAX_SPLITS, 128] F32
    ergo::Slice part_ml;       // [32, 48, MAX_SPLITS] float2
    ergo::Slice router_logits; // [MAX_M, 384] F32
    ergo::Slice router_ids;    // [MAX_M, 8] u32
    ergo::Slice router_w;      // [MAX_M, 8] F32
    ergo::Slice sk_partial;    // [8, 16, 4608] F32 for Split-K NAX
    ergo::Slice nax_tiles_buf; // [MAX_M * 8] InkNaxTile (12B each)
    ergo::Slice moe_offsets;   // [385 + 384] u32
    ergo::Slice moe_sorted;    // [MAX_M, 8] u32
    ergo::Slice ind_gu;        // [3] u32
    ergo::Slice ind_down;      // [3] u32
    ergo::Slice moe_mid;       // [MAX_M * 8, 2304] BF16
    ergo::Slice moe_down;      // [MAX_M * 8, 4608] BF16
    ergo::Slice moe_out_f32;   // [MAX_M, 4608] F32
    ergo::Slice logits_buf;    // [16, VOCAB] F32
    ergo::Slice argmax_buf;    // [16] u32
    ergo::Slice tok_ids_buf;   // [MAX_M] u32
    ergo::Slice row_pos_buf;   // [MAX_M] u32
    ergo::Slice row_slot_buf;  // [MAX_M] u32
    ergo::Slice capture_taps;  // [8, MAX_M, 4608] BF16
    ergo::Slice diag_buf;      // [8, 4608] BF16 for layer norm diagnostics

    // DSpark scratch
    ergo::Slice dsp_ctx_mixed; // [MAX_M, 4608] BF16
    ergo::Slice dsp_ctx_kv_raw;// [MAX_M, 2048] BF16
    ergo::Slice dsp_ctx_k_tmp; // [MAX_M, 1024] BF16
    ergo::Slice dsp_ctx_v_tmp; // [MAX_M, 1024] BF16
    ergo::Slice dsp_anchor_emb;// [4608] BF16
    ergo::Slice dsp_x;         // [8, 4608] BF16
    ergo::Slice dsp_norm;      // [8, 4608] BF16
    ergo::Slice dsp_qkv_raw;   // [8, 8192] BF16
    ergo::Slice dsp_q;         // [8, 6144] BF16
    ergo::Slice dsp_k;         // [8, 1024] BF16
    ergo::Slice dsp_v;         // [8, 1024] BF16
    ergo::Slice dsp_attn_out;  // [8, 6144] BF16
    ergo::Slice dsp_delta;     // [8, 4608] BF16
    ergo::Slice dsp_gate;      // [8, 18432] BF16
    ergo::Slice dsp_up;        // [8, 18432] BF16
    ergo::Slice dsp_swiglu;    // [8, 18432] BF16
    ergo::Slice dsp_base_logits;// [7, VOCAB] F32
    ergo::Slice dsp_rnn_state; // [256] BF16
    ergo::Slice dsp_kappa_y;   // [7, 768] F32
    ergo::Slice dsp_kappa_f;   // [768] F32
    ergo::Slice dsp_latent;    // [256] BF16
    ergo::Slice dsp_draft_toks;// [MAX_SLOTS * 8] u32
    ergo::Slice dsp_draft_conf;// [MAX_SLOTS * 8] F32
    ergo::Slice dsp_grp_val;   // [1024] F32
    ergo::Slice dsp_grp_idx;   // [1024] u32
    ergo::Slice dsp_grp_sum;   // [1024] F32

    bool use_q4_draft_head = true;
    bool use_q4_dspark_layers = true;
    bool use_q8_markov = true;
    int draft_k = 7; // max 7 (block_size - 1)
    struct PendingObs {
        bool valid = false;
        uint32_t slot = 0, base_pos = 0, stride_m = 0, row_off = 0, count = 0;
    } pending_obs_list[MAX_SLOTS];
    ProfileStats stats;
    std::mt19937 rng{42};

    ~Inkling2Engine() { shutdown(); }

    void shutdown() {
        if (!ctx) return;
        mm_residency_release(ctx);
        scratch_arena.reset();
        kv_arena.reset();
        weights.weight_arena.reset();
        weights.shared_arena.reset();
        if (at) { mm_argtable_destroy(at); at = nullptr; }
        auto dp = [&](MMPipeline*& p) { if (p) { mm_pipeline_destroy(p); p = nullptr; } };
        dp(p_first_touch); dp(p_embed_norm); dp(p_rms_norm); dp(p_attn_res_mix_norm);
        dp(p_short_conv); dp(p_dynamic_conv); dp(p_sk_attn_sconv); dp(p_qkv_prep);
        dp(p_attn_decode_gqa6); dp(p_attn_merge_gate); dp(p_attn_prefill_flash);
        dp(p_gemv_bf16_b1); dp(p_gemv_bf16_mb4); dp(p_gemv_bf16_to_f32);
        dp(p_gemm_bf16_nax_m16); dp(p_gemm_bf16_nax_m16_n32); dp(p_gemm_bf16_nax_m64);
        dp(p_gemm_bf16_nax_sk); dp(p_sk_reduce);
        dp(p_unembed_b1); dp(p_unembed_nax); dp(p_argmax_f32);
        dp(p_router); dp(p_router_select); dp(p_router_select_buckets); dp(p_buckets); dp(p_nax_tiles); dp(p_moe_gather);
        dp(p_moe_gu_nv_b1); dp(p_moe_dn_nv_b1); dp(p_moe_gu_nv_grp); dp(p_moe_dn_nv_grp); dp(p_moe_gu_nv_nax); dp(p_moe_dn_nv_nax);
        dp(p_moe_gu_mx_b1); dp(p_moe_dn_mx_b1); dp(p_moe_gu_mx_grp); dp(p_moe_dn_mx_grp); dp(p_moe_gu_mx_nax); dp(p_moe_dn_mx_nax);
        dp(p_moe_combine); dp(p_moe_combine_sconv);
        dp(p_dsp_fuse); dp(p_dsp_init_blk); dp(p_dsp_split_qkv); dp(p_dsp_qkv_rope);
        dp(p_dsp_attn); dp(p_dsp_res_norm); dp(p_dsp_res_norm_sk); dp(p_dsp_swiglu);
        dp(p_dsp_rnn); dp(p_dsp_rnn_fast); dp(p_dsp_mk_logits); dp(p_dsp_mk_logits_q8); dp(p_dsp_mk_reduce);
        dp(p_gemm_q4_nax); dp(p_gemm_q4_bf16_nax); dp(p_gemm_q4_nax_sk); dp(p_quant_q4);
        mm_destroy(ctx);
        ctx = nullptr;
    }

    bool init(const std::string& model_dir, const std::string& metallib_path, bool enable_dspark = true) {
        mm_set_qos_interactive();
        ctx = mm_init(metallib_path.c_str());
        if (!ctx) return false;

        MMDeviceInfo di{};
        mm_get_device_info(ctx, &di);
        fprintf(stderr, "[engine] Device: %s (%.1f GiB RAM, maxWS=%.1f GiB)\n",
                di.device_name, di.memory_size / (1024.0 * 1024.0 * 1024.0),
                di.max_recommended_working_set_size / (1024.0 * 1024.0 * 1024.0));

        auto mp = [&](const char* name) -> MMPipeline* {
            MMPipeline* p = mm_pipeline_create(ctx, name);
            if (!p) { fprintf(stderr, "[engine] FATAL: missing pipeline %s\n", name); std::abort(); }
            return p;
        };
        p_first_touch       = mp("gpu_first_touch_pages");
        p_embed_norm        = mp("ink_embed_norm");
        p_rms_norm          = mp("ink_rms_norm");
        p_attn_res_mix_norm = mp("ink_attn_res_mix_norm");
        p_short_conv        = mp("ink_short_conv");
        p_dynamic_conv      = mp("ink_dynamic_conv");
        p_sk_attn_sconv     = mp("ink_sk_attn_sconv");
        p_qkv_prep          = mp("ink_qkv_prep");
        p_attn_decode_gqa6  = mp("ink_attn_decode_gqa6");
        p_attn_merge_gate   = mp("ink_attn_merge_gate");
        p_attn_prefill_flash= mp("ink_attn_prefill_flash");
        p_gemv_bf16_b1      = mp("ink_gemv_bf16_b1");
        p_gemv_bf16_mb4     = mp("ink_gemv_bf16_mb4");
        p_gemv_bf16_to_f32  = mp("ink_gemv_bf16_to_f32");
        p_gemm_bf16_nax_m16 = mp("ink_gemm_bf16_nax_m16");
        p_gemm_bf16_nax_m16_n32 = mp("ink_gemm_bf16_nax_m16_n32");
        p_gemm_bf16_nax_m64 = mp("ink_gemm_bf16_nax_m64");
        p_gemm_bf16_nax_sk  = mp("ink_gemm_bf16_nax_sk");
        p_sk_reduce         = mp("ink_sk_reduce");
        p_unembed_b1        = mp("ink_unembed_softcap_b1");
        p_unembed_nax       = mp("ink_unembed_softcap_nax");
        p_argmax_f32        = mp("ink_argmax_f32");
        p_router            = mp("ink_router_topk8_384");
        p_router_select     = mp("ink_router_select_topk8");
        p_router_select_buckets = mp("ink_router_select_and_buckets");
        p_buckets           = mp("ink_moe_build_buckets");
        p_nax_tiles         = mp("ink_moe_build_nax_tiles");
        p_moe_gather        = mp("ink_moe_gather_sorted");
        p_moe_gu_nv_b1      = mp("ink_moe_gu_nvfp4_b1");
        p_moe_dn_nv_b1      = mp("ink_moe_down_nvfp4_b1");
        p_moe_gu_nv_grp     = mp("ink_moe_gu_nvfp4_grouped");
        p_moe_dn_nv_grp     = mp("ink_moe_down_nvfp4_grouped");
        p_moe_gu_nv_nax     = mp("ink_moe_gu_nvfp4_nax");
        p_moe_dn_nv_nax     = mp("ink_moe_down_nvfp4_nax");
        p_moe_gu_mx_b1      = mp("ink_moe_gu_mxfp8_b1");
        p_moe_dn_mx_b1      = mp("ink_moe_down_mxfp8_b1");
        p_moe_gu_mx_grp     = mp("ink_moe_gu_mxfp8_grouped");
        p_moe_dn_mx_grp     = mp("ink_moe_down_mxfp8_grouped");
        p_moe_gu_mx_nax     = mp("ink_moe_gu_mxfp8_nax");
        p_moe_dn_mx_nax     = mp("ink_moe_down_mxfp8_nax");
        p_moe_combine       = mp("ink_moe_combine_f32");
        p_moe_combine_sconv = mp("ink_moe_combine_mlp_sconv");

        p_dsp_fuse          = mp("ink_dspark_fuse_taps");
        p_dsp_init_blk      = mp("ink_dspark_init_block");
        p_dsp_split_qkv     = mp("ink_dspark_split_qkv");
        p_dsp_qkv_rope      = mp("ink_dspark_qkv_rope");
        p_dsp_attn          = mp("ink_dspark_attn");
        p_dsp_res_norm      = mp("ink_dspark_res_norm");
        p_dsp_res_norm_sk   = mp("ink_dspark_res_norm_sk");
        p_dsp_swiglu        = mp("ink_dspark_swiglu");
        p_dsp_rnn           = mp("ink_dspark_rnn_step");
        p_dsp_rnn_fast      = mp("ink_dspark_rnn_fast");
        p_dsp_mk_logits     = mp("ink_dspark_markov_logits");
        p_dsp_mk_logits_q8  = mp("ink_dspark_markov_logits_q8");
        p_dsp_mk_reduce     = mp("ink_dspark_markov_reduce");
        p_gemm_q4_nax       = mp("ink_gemm_q4_nax_m16");
        p_gemm_q4_bf16_nax  = mp("ink_gemm_q4_bf16_nax_m16");
        p_gemm_q4_nax_sk    = mp("ink_gemm_q4_nax_sk");
        p_quant_q4          = mp("ink_quantize_bf16_to_q4");

        at = mm_argtable_create(ctx, 16);

        auto t0 = std::chrono::steady_clock::now();
        if (!weights.load(ctx, model_dir, enable_dspark, p_first_touch, p_quant_q4)) {
            return false;
        }
        double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[engine] Weights loaded in %.2fs\n", load_s);

        // Allocate shared KV cache & conv states (~8.5 GiB with collision-free SWA_RING=5120 + per-slot xp!)
        kv_arena = std::make_unique<ergo::MetalArena>(ctx, 2ull << 30, 9472ull << 20, false, false);
        for (uint32_t l = 0; l < N_LAYERS; ++l) {
            uint32_t ring = weights.layers[l].is_global ? MAX_GLOBAL_CTX : SWA_RING;
            size_t kv_bytes = (size_t)MAX_SLOTS * HKV * ring * HD * 2ull;
            k_cache[l]      = kv_arena->alloc(kv_bytes);
            v_cache[l]      = kv_arena->alloc(kv_bytes);
            k_conv_st[l]    = kv_arena->alloc((size_t)MAX_SLOTS * 3u * 1024u * 4ull);
            v_conv_st[l]    = kv_arena->alloc((size_t)MAX_SLOTS * 3u * 1024u * 4ull);
            attn_conv_st[l] = kv_arena->alloc((size_t)MAX_SLOTS * 3u * H * 4ull);
            mlp_conv_st[l]  = kv_arena->alloc((size_t)MAX_SLOTS * 3u * H * 4ull);
            xp_k[l]         = kv_arena->alloc((size_t)MAX_SLOTS * (3u + MAX_VERIFY_B) * 1024u * 4ull);
            xp_v[l]         = kv_arena->alloc((size_t)MAX_SLOTS * (3u + MAX_VERIFY_B) * 1024u * 4ull);
            xp_attn[l]      = kv_arena->alloc((size_t)MAX_SLOTS * (3u + MAX_VERIFY_B) * H * 4ull);
            xp_mlp[l]       = kv_arena->alloc((size_t)MAX_SLOTS * (3u + MAX_VERIFY_B) * H * 4ull);
        }
        for (uint32_t dl = 0; dl < DSP_LAYERS; ++dl) {
            size_t dkv_b = (size_t)MAX_SLOTS * HKV * SWA_WIN * HD * 2ull;
            dsp_ctx_k[dl] = kv_arena->alloc(dkv_b);
            dsp_ctx_v[dl] = kv_arena->alloc(dkv_b);
        }
        for (uint32_t s = 0; s < MAX_SLOTS; ++s) {
            dsp_f_rnn[s] = kv_arena->alloc((size_t)H * 2ull);
        }

        // Allocate shared scratch arena (~2.38 GiB for MAX_M=4096 + batched 4-stream DSpark!)
        scratch_arena = std::make_unique<ergo::MetalArena>(ctx, 1024ull << 20, 2432ull << 20, false, false);
        h_buf         = scratch_arena->alloc((size_t)MAX_M * H * 2ull);
        res_buf       = scratch_arena->alloc((size_t)MAX_M * H * 4ull);
        norm_q        = scratch_arena->alloc((size_t)MAX_M * H * 2ull);
        norm_k        = scratch_arena->alloc((size_t)MAX_M * H * 2ull);
        norm_v        = scratch_arena->alloc((size_t)MAX_M * H * 2ull);
        blocks_buf    = scratch_arena->alloc((size_t)8u * MAX_M * H * 4ull);
        in_proj_out   = scratch_arena->alloc((size_t)MAX_M * 15152ull * 2ull);
        k_proj_out    = scratch_arena->alloc((size_t)MAX_M * 1056ull * 2ull);
        v_proj_out    = scratch_arena->alloc((size_t)MAX_M * 1056ull * 2ull);
        k_conv_out    = scratch_arena->alloc((size_t)MAX_M * 1024ull * 2ull);
        v_conv_out    = scratch_arena->alloc((size_t)MAX_M * 1024ull * 4ull);
        q_buf         = scratch_arena->alloc((size_t)MAX_M * 6144ull * 2ull);
        r_buf         = scratch_arena->alloc((size_t)MAX_M * 768ull * 2ull);
        attn_out      = scratch_arena->alloc((size_t)MAX_M * 6144ull * 2ull);
        o_out         = scratch_arena->alloc((size_t)MAX_M * H * 2ull);
        part_o        = scratch_arena->alloc((size_t)32u * HQ * MAX_SPLITS * HD * 4ull);
        part_ml       = scratch_arena->alloc((size_t)32u * HQ * MAX_SPLITS * 8ull);
        router_logits = scratch_arena->alloc((size_t)MAX_M * N_EXPERTS * 4ull);
        router_ids    = scratch_arena->alloc((size_t)MAX_M * TOP_K * 4ull);
        router_w      = scratch_arena->alloc((size_t)MAX_M * TOP_K * 4ull);
        sk_partial    = scratch_arena->alloc(8ull * 32ull * H * 4ull);
        nax_tiles_buf = scratch_arena->alloc((size_t)MAX_M * TOP_K * 12ull);
        moe_offsets   = scratch_arena->alloc((size_t)(385u + 384u) * 4ull);
        moe_sorted    = scratch_arena->alloc((size_t)MAX_M * TOP_K * 4ull);
        ind_gu        = scratch_arena->alloc(16ull);
        ind_down      = scratch_arena->alloc(16ull);
        moe_mid       = scratch_arena->alloc((size_t)MAX_M * TOP_K * INTER * 2ull);
        moe_down      = scratch_arena->alloc((size_t)MAX_M * TOP_K * H * 2ull);
        moe_out_f32   = scratch_arena->alloc((size_t)MAX_M * H * 4ull);
        logits_buf    = scratch_arena->alloc((size_t)32u * VOCAB * 4ull);
        argmax_buf    = scratch_arena->alloc(128ull);
        tok_ids_buf   = scratch_arena->alloc((size_t)MAX_M * 4ull);
        row_pos_buf   = scratch_arena->alloc((size_t)MAX_M * 4ull);
        row_slot_buf  = scratch_arena->alloc((size_t)MAX_M * 4ull);
        capture_taps  = scratch_arena->alloc((size_t)8u * MAX_M * H * 2ull);
        diag_buf      = scratch_arena->alloc((size_t)8u * H * 2ull);

        constexpr uint32_t MAX_DSP_M = MAX_SLOTS * DSP_BLOCK; // 32
        dsp_ctx_mixed  = scratch_arena->alloc((size_t)MAX_M * H * 2ull);
        dsp_ctx_kv_raw = scratch_arena->alloc((size_t)MAX_M * 2048ull * 2ull);
        dsp_ctx_k_tmp  = scratch_arena->alloc((size_t)MAX_M * 1024ull * 2ull);
        dsp_ctx_v_tmp  = scratch_arena->alloc((size_t)MAX_M * 1024ull * 2ull);
        dsp_anchor_emb = scratch_arena->alloc((size_t)MAX_SLOTS * H * 2ull);
        dsp_x          = scratch_arena->alloc((size_t)MAX_DSP_M * H * 2ull);
        dsp_norm       = scratch_arena->alloc((size_t)MAX_DSP_M * H * 2ull);
        dsp_qkv_raw    = scratch_arena->alloc((size_t)MAX_DSP_M * 8192ull * 2ull);
        dsp_q          = scratch_arena->alloc((size_t)MAX_DSP_M * 6144ull * 2ull);
        dsp_k          = scratch_arena->alloc((size_t)MAX_DSP_M * 1024ull * 2ull);
        dsp_v          = scratch_arena->alloc((size_t)MAX_DSP_M * 1024ull * 2ull);
        dsp_attn_out   = scratch_arena->alloc((size_t)MAX_DSP_M * 6144ull * 2ull);
        dsp_delta      = scratch_arena->alloc((size_t)MAX_DSP_M * H * 2ull);
        dsp_gate       = scratch_arena->alloc((size_t)MAX_DSP_M * DSP_INTER * 2ull);
        dsp_up         = scratch_arena->alloc((size_t)MAX_DSP_M * DSP_INTER * 2ull);
        dsp_swiglu     = scratch_arena->alloc((size_t)MAX_DSP_M * DSP_INTER * 2ull);
        dsp_base_logits= scratch_arena->alloc((size_t)MAX_DSP_M * VOCAB * 4ull);
        dsp_rnn_state  = scratch_arena->alloc((size_t)MAX_SLOTS * DSP_RANK * 2ull);
        dsp_kappa_y    = scratch_arena->alloc((size_t)MAX_DSP_M * 768ull * 4ull);
        dsp_kappa_f    = scratch_arena->alloc((size_t)MAX_SLOTS * 768ull * 4ull);
        dsp_latent     = scratch_arena->alloc((size_t)DSP_RANK * 2ull);
        dsp_draft_toks = scratch_arena->alloc((size_t)MAX_SLOTS * 8ull * 4ull);
        dsp_draft_conf = scratch_arena->alloc((size_t)MAX_SLOTS * 8ull * 4ull);
        dsp_grp_val    = scratch_arena->alloc(1024ull * 4ull);
        dsp_grp_idx    = scratch_arena->alloc(1024ull * 4ull);
        dsp_grp_sum    = scratch_arena->alloc(1024ull * 4ull);

        mm_residency_commit(ctx);
        for (uint32_t s = 0; s < MAX_SLOTS; ++s) reset_slot(s);
        return true;
    }

    void reset_slot(uint32_t slot) {
        if (slot >= MAX_SLOTS) return;
        pending_obs_list[slot].valid = false;
        slot_pos[slot] = 0;
        slot_acc_ema[slot] = 0.65f;
        slot_cal[slot] = 1.0f;
        dsp_committed[slot] = 0;
        for (uint32_t l = 0; l < N_LAYERS; ++l) {
            std::memset((float*)k_conv_st[l].cpu_ptr    + (size_t)slot * 3u * 1024u, 0, 3u * 1024u * 4u);
            std::memset((float*)v_conv_st[l].cpu_ptr    + (size_t)slot * 3u * 1024u, 0, 3u * 1024u * 4u);
            std::memset((float*)attn_conv_st[l].cpu_ptr + (size_t)slot * 3u * H,     0, 3u * H * 4u);
            std::memset((float*)mlp_conv_st[l].cpu_ptr  + (size_t)slot * 3u * H,     0, 3u * H * 4u);
        }
        std::memset(dsp_f_rnn[slot].cpu_ptr, 0, H * 2u);
    }

    // Copy KV + conv + DSpark state from src_slot to dst_slot (for prefix cache restore!)
    void copy_slot_state(uint32_t src_slot, uint32_t dst_slot, uint32_t prefix_len) {
        if (src_slot == dst_slot || src_slot >= MAX_SLOTS || dst_slot >= MAX_SLOTS) return;
        flush_pending_observe();
        slot_pos[dst_slot] = prefix_len;
        slot_acc_ema[dst_slot] = 0.65f;
        slot_cal[dst_slot] = 1.0f;
        dsp_committed[dst_slot] = prefix_len;
        for (uint32_t l = 0; l < N_LAYERS; ++l) {
            uint32_t ring = weights.layers[l].is_global ? MAX_GLOBAL_CTX : SWA_RING;
            uint32_t copy_n = weights.layers[l].is_global ? std::min(prefix_len, ring) : SWA_RING;
            for (uint32_t kh = 0; kh < HKV; ++kh) {
                size_t src_off = ((size_t)src_slot * HKV + kh) * ring * HD;
                size_t dst_off = ((size_t)dst_slot * HKV + kh) * ring * HD;
                std::memcpy((uint16_t*)k_cache[l].cpu_ptr + dst_off, (uint16_t*)k_cache[l].cpu_ptr + src_off, (size_t)copy_n * HD * 2u);
                std::memcpy((uint16_t*)v_cache[l].cpu_ptr + dst_off, (uint16_t*)v_cache[l].cpu_ptr + src_off, (size_t)copy_n * HD * 2u);
            }
            std::memcpy((float*)k_conv_st[l].cpu_ptr    + (size_t)dst_slot * 3u * 1024u, (float*)k_conv_st[l].cpu_ptr    + (size_t)src_slot * 3u * 1024u, 3u * 1024u * 4u);
            std::memcpy((float*)v_conv_st[l].cpu_ptr    + (size_t)dst_slot * 3u * 1024u, (float*)v_conv_st[l].cpu_ptr    + (size_t)src_slot * 3u * 1024u, 3u * 1024u * 4u);
            std::memcpy((float*)attn_conv_st[l].cpu_ptr + (size_t)dst_slot * 3u * H,     (float*)attn_conv_st[l].cpu_ptr + (size_t)src_slot * 3u * H,     3u * H * 4u);
            std::memcpy((float*)mlp_conv_st[l].cpu_ptr  + (size_t)dst_slot * 3u * H,     (float*)mlp_conv_st[l].cpu_ptr  + (size_t)src_slot * 3u * H,     3u * H * 4u);
        }
        for (uint32_t dl = 0; dl < DSP_LAYERS; ++dl) {
            size_t sz = (size_t)HKV * SWA_WIN * HD * 2ull;
            std::memcpy((uint8_t*)dsp_ctx_k[dl].cpu_ptr + dst_slot * sz, (uint8_t*)dsp_ctx_k[dl].cpu_ptr + src_slot * sz, sz);
            std::memcpy((uint8_t*)dsp_ctx_v[dl].cpu_ptr + dst_slot * sz, (uint8_t*)dsp_ctx_v[dl].cpu_ptr + src_slot * sz, sz);
        }
        std::memcpy(dsp_f_rnn[dst_slot].cpu_ptr, dsp_f_rnn[src_slot].cpu_ptr, H * 2u);
    }

    void rollback_slot_conv(uint32_t slot, uint32_t accepted, uint32_t n_drafts, bool var_xp = false) {
        uint32_t rejected = n_drafts - accepted;
        if (rejected == 0) return;
        slot_pos[slot] -= rejected;
        uint32_t keep = (var_xp ? (slot * 11u) : 0u) + accepted + 1u; // index into xp[slot, 0..10]
        for (uint32_t l = 0; l < N_LAYERS; ++l) {
            std::memcpy((float*)k_conv_st[l].cpu_ptr    + (size_t)slot * 3u * 1024u, (float*)xp_k[l].cpu_ptr    + (size_t)keep * 1024u, 3u * 1024u * 4u);
            std::memcpy((float*)v_conv_st[l].cpu_ptr    + (size_t)slot * 3u * 1024u, (float*)xp_v[l].cpu_ptr    + (size_t)keep * 1024u, 3u * 1024u * 4u);
            std::memcpy((float*)attn_conv_st[l].cpu_ptr + (size_t)slot * 3u * H,     (float*)xp_attn[l].cpu_ptr + (size_t)keep * H,     3u * H * 4u);
            std::memcpy((float*)mlp_conv_st[l].cpu_ptr  + (size_t)slot * 3u * H,     (float*)xp_mlp[l].cpu_ptr  + (size_t)keep * H,     3u * H * 4u);
        }
    }

private:
    struct VarSlotLayout {
        bool enabled = false;
        uint32_t off[4] = {};
        uint32_t cnt[4] = {};
        uint32_t id[4] = {};
    };
    struct InkEmbedParams { uint32_t rows, H; };
    struct InkNormParams { uint32_t rows, H, in_is_f32, out_is_f32; };
    struct InkARParams { uint32_t rows, n_blocks, rows_stride, n_queries, H, save_hn_slot, partial_is_f32, _pad; };
    struct InkConvParams {
        uint32_t L, C, x_stride, x_col_off, flags, state_stride, n_slots, rows_per_slot;
        uint32_t slot_off[4];
        uint32_t slot_cnt[4];
        uint32_t slot_id[4];
    };
    struct InkPrepParams { uint32_t rows, in_stride, r_col_off, kv_ring, is_global, log_floor; float log_alpha; uint32_t slot_kv_stride; };
    struct InkAttnParams { uint32_t rows, in_stride, gate_col_off, sink_col_off, kv_ring, window, num_splits, slot_kv_stride; };
    struct InkFlashParams { uint32_t L, start_pos, in_stride, gate_col_off, sink_col_off, kv_ring, window, slot_kv_off; };
    struct InkGemmParams { uint32_t M, N, K, flags; };
    struct InkArgmaxParams { uint32_t M, V; };
    struct InkRouteParams { uint32_t M, H, E, top_k; float route_scale; };
    struct InkFusedRouteBucketParams { uint32_t M, SK, grid_x_gu, grid_x_down; float route_scale; };
    struct InkBucketParams { uint32_t num_routes, num_experts, grid_x_gu, grid_x_down; };
    struct InkNaxBucketParams { uint32_t num_routes, grid_x_gu, grid_x_down, _pad; };
    struct InkMoeParams { uint32_t M, N, K, top_k; };
    struct InkDsparkFuseParams { uint32_t count, stride_m, row_off, n_taps; };
    struct InkDsparkSplitParams { uint32_t rows, mode; };
    struct InkDsparkQkvParams { uint32_t rows, base_pos, kv_ring, mode, batched_blk; uint32_t slot_base_pos[4]; };
    struct InkDsparkAttnParams { uint32_t block_size, committed, kv_ring, window, n_slots; uint32_t slot_committed[4]; uint32_t slot_phys[4]; };
    struct InkElemParams { uint32_t count, H; };
    struct InkMarkovRnnParams { uint32_t step, use_buf_tok, tok_id, _pad; };
    struct InkMarkovLogitsParams { uint32_t V, step, n_groups, _pad; };
    struct InkQ4Params { uint32_t M, N, K, _pad; };

    InkConvParams make_conv_params(uint32_t M, uint32_t rows_per_slot, uint32_t C, uint32_t x_stride,
                                   uint32_t x_col_off, uint32_t flags, uint32_t n_slots,
                                   const VarSlotLayout* var_lay) const {
        InkConvParams cp{};
        cp.L = (var_lay && var_lay->enabled) ? M : rows_per_slot;
        cp.C = C; cp.x_stride = x_stride; cp.x_col_off = x_col_off;
        cp.flags = flags | ((var_lay && var_lay->enabled) ? 32u : 0u);
        cp.state_stride = 3u * C; cp.n_slots = n_slots; cp.rows_per_slot = rows_per_slot;
        if (var_lay && var_lay->enabled) {
            for (uint32_t i = 0; i < 4u; ++i) {
                cp.slot_off[i] = var_lay->off[i];
                cp.slot_cnt[i] = var_lay->cnt[i];
                cp.slot_id[i]  = var_lay->id[i];
            }
        }
        return cp;
    }

    void encode_bf16_linear(uint64_t x_addr, uint64_t w_addr, uint64_t y_addr, uint32_t M, uint32_t N, uint32_t K) {
        InkGemmParams gp{M, N, K, 0};
        uint64_t pa = mm_push_constants(ctx, &gp, sizeof(gp));
        mm_argtable_set_addr(at, 0, x_addr);
        mm_argtable_set_addr(at, 1, w_addr);
        mm_argtable_set_addr(at, 2, y_addr);
        mm_argtable_set_addr(at, 3, pa);
        mm_enc_set_argtable(ctx, at);
        if (M == 1u) {
            mm_enc_set_pipeline(ctx, p_gemv_bf16_b1);
            mm_enc_dispatch_tg(ctx, (N + 7u) >> 3, 1, 1, 64, 1, 1);
        } else if (M <= 3u) {
            mm_enc_set_pipeline(ctx, p_gemv_bf16_mb4);
            mm_enc_dispatch_tg(ctx, (N + 7u) >> 3, 1, 1, 64, 1, 1);
        } else if (M <= 32u) {
            // Use Split-K NAX (SK=4) when N <= 4608 and K >= 4608 to eliminate 80-core wave tail!
            if (N <= 4608u && K >= 4608u) {
                uint32_t SK = (N <= 1024u) ? 8u : 4u;
                InkGemmParams skp{M, N, K, SK};
                uint64_t psk = mm_push_constants(ctx, &skp, sizeof(skp));
                mm_enc_set_pipeline(ctx, p_gemm_bf16_nax_sk);
                mm_argtable_set_addr(at, 0, x_addr);
                mm_argtable_set_addr(at, 1, w_addr);
                mm_argtable_set_addr(at, 2, sk_partial.gpu_addr);
                mm_argtable_set_addr(at, 3, psk);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (N + 31u) >> 5, SK, (M + 15u) >> 4, 128, 1, 1);
                mm_enc_barrier(ctx);

                InkGemmParams rp{M, N, SK, 0u /*bf16 out*/};
                uint64_t pr = mm_push_constants(ctx, &rp, sizeof(rp));
                mm_enc_set_pipeline(ctx, p_sk_reduce);
                mm_argtable_set_addr(at, 0, sk_partial.gpu_addr);
                mm_argtable_set_addr(at, 1, y_addr);
                mm_argtable_set_addr(at, 2, pr);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (M * N + 255u) >> 8, 1, 1, 256, 1, 1);
            } else {
                mm_enc_set_pipeline(ctx, p_gemm_bf16_nax_m16_n32);
                mm_enc_dispatch_tg(ctx, (N + 31u) >> 5, (M + 15u) >> 4, 1, 128, 1, 1);
            }
        } else {
            mm_enc_set_pipeline(ctx, p_gemm_bf16_nax_m64);
            mm_enc_dispatch_tg(ctx, (N + 63u) >> 6, (M + 127u) >> 7, 1, 128, 1, 1);
        }
    }

    void encode_layer(uint32_t l, uint32_t M, uint32_t n_slots, uint32_t rows_per_slot,
                      uint32_t base_slot, bool is_prefill, uint32_t prefill_start_pos,
                      bool save_xp, bool capture_dspark, bool capture_diag, uint32_t max_pos_in_batch,
                      const VarSlotLayout* var_lay = nullptr) {
        const auto& lw = weights.layers[l];
        const bool is_boundary = (l % ATTN_RES_BLOCK == 0u);
        const uint32_t blocks_in = (l + ATTN_RES_BLOCK - 1u) / ATTN_RES_BLOCK;

        // DSpark tap capture before layers {5, 11, 17, 23, 29, 35, 41} (tight stride = M for L1/L2 locality!)
        if (capture_dspark) {
            for (uint32_t ti = 0; ti < 7u; ++ti) {
                if (DSP_TAPS[ti] == l) {
                    mm_enc_copy_buf(ctx, h_buf.buf, h_buf.offset,
                                    capture_taps.buf, capture_taps.offset + (size_t)ti * M * H * 2ull,
                                    (size_t)M * H * 2ull);
                }
            }
        }
        // Layer diagnostic capture (last row h_buf[M-1] entering layers 0,1,5,6,11,40,47)
        if (capture_diag) {
            static constexpr uint32_t dlids[7] = {0, 1, 5, 6, 11, 40, 47};
            for (uint32_t di = 0; di < 7u; ++di) {
                if (dlids[di] == l) {
                    mm_enc_copy_buf(ctx, h_buf.buf, h_buf.offset + (size_t)(M - 1u) * H * 2ull,
                                    diag_buf.buf, diag_buf.offset + (size_t)di * H * 2ull,
                                    (size_t)H * 2ull);
                }
            }
        }

        // 1. Attention input AttnRes + fused RMSNorm (tight rows_stride=M -> 147 KB L1-resident at B=1!)
        {
            uint32_t nq = (l == 0u) ? 0u : (lw.is_global ? 3u : 1u);
            InkARParams arp{M, blocks_in, M, nq, H, is_boundary ? blocks_in : 99u, 0u, 0u};
            uint64_t pa = mm_push_constants(ctx, &arp, sizeof(arp));
            mm_enc_set_pipeline(ctx, p_attn_res_mix_norm);
            mm_argtable_set_addr(at, 0, blocks_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, h_buf.gpu_addr);
            mm_argtable_set_addr(at, 2, (l > 0u) ? lw.attn_query.gpu_addr : lw.mlp_query.gpu_addr);
            mm_argtable_set_addr(at, 3, lw.is_global ? lw.q_input_norm.gpu_addr : lw.attn_norm.gpu_addr);
            mm_argtable_set_addr(at, 4, lw.is_global ? lw.k_input_norm.gpu_addr : lw.attn_norm.gpu_addr);
            mm_argtable_set_addr(at, 5, lw.is_global ? lw.v_input_norm.gpu_addr : lw.attn_norm.gpu_addr);
            mm_argtable_set_addr(at, 6, norm_q.gpu_addr);
            mm_argtable_set_addr(at, 7, norm_k.gpu_addr);
            mm_argtable_set_addr(at, 8, norm_v.gpu_addr);
            mm_argtable_set_addr(at, 9, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, M, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);
        }

        // 2. QKV/R/Gate/Sink projections + K/V short/dynamic conv
        const bool use_var = (var_lay && var_lay->enabled);
        uint32_t in_stride, r_off, gate_off, sink_off;
        size_t conv_st_off = use_var ? 0ull : ((size_t)base_slot * 3u * 1024u * 4ull);
        if (!lw.is_global) {
            in_stride = 15152u; r_off = 8192u; gate_off = 8960u; sink_off = 15104u;
            encode_bf16_linear(norm_q.gpu_addr, lw.in_proj.gpu_addr, in_proj_out.gpu_addr, M, 15152u, H);
            mm_enc_barrier(ctx);

            // k_sconv (BF16 out) & v_sconv (F32 out)
            InkConvParams cp_k = make_conv_params(M, rows_per_slot, 1024u, in_stride, 6144u, (save_xp ? 16u : 0u), n_slots, var_lay);
            uint64_t pk = mm_push_constants(ctx, &cp_k, sizeof(cp_k));
            mm_enc_set_pipeline(ctx, p_short_conv);
            mm_argtable_set_addr(at, 0, in_proj_out.gpu_addr);
            mm_argtable_set_addr(at, 1, lw.k_sconv.gpu_addr);
            mm_argtable_set_addr(at, 2, k_conv_st[l].gpu_addr + conv_st_off);
            mm_argtable_set_addr(at, 3, in_proj_out.gpu_addr);
            mm_argtable_set_addr(at, 4, k_conv_out.gpu_addr);
            mm_argtable_set_addr(at, 5, xp_k[l].gpu_addr);
            mm_argtable_set_addr(at, 6, pk);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, 1024u / 64u, n_slots, 1, 64, 1, 1);

            InkConvParams cp_v = make_conv_params(M, rows_per_slot, 1024u, in_stride, 7168u, 2u | (save_xp ? 16u : 0u), n_slots, var_lay);
            uint64_t pv = mm_push_constants(ctx, &cp_v, sizeof(cp_v));
            mm_argtable_set_addr(at, 1, lw.v_sconv.gpu_addr);
            mm_argtable_set_addr(at, 2, v_conv_st[l].gpu_addr + conv_st_off);
            mm_argtable_set_addr(at, 4, v_conv_out.gpu_addr);
            mm_argtable_set_addr(at, 5, xp_v[l].gpu_addr);
            mm_argtable_set_addr(at, 6, pv);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, 1024u / 64u, n_slots, 1, 64, 1, 1);
            mm_enc_barrier(ctx);
        } else {
            in_stride = 13104u; r_off = 6144u; gate_off = 6912u; sink_off = 13056u;
            encode_bf16_linear(norm_q.gpu_addr, lw.q_proj.gpu_addr, in_proj_out.gpu_addr, M, 13104u, H);
            encode_bf16_linear(norm_k.gpu_addr, lw.k_proj.gpu_addr, k_proj_out.gpu_addr, M, 1056u, H);
            encode_bf16_linear(norm_v.gpu_addr, lw.v_proj.gpu_addr, v_proj_out.gpu_addr, M, 1056u, H);
            mm_enc_barrier(ctx);

            InkConvParams cp_k = make_conv_params(M, rows_per_slot, 1024u, 1056u, 0u, (save_xp ? 16u : 0u), n_slots, var_lay);
            uint64_t pk = mm_push_constants(ctx, &cp_k, sizeof(cp_k));
            mm_enc_set_pipeline(ctx, p_dynamic_conv);
            mm_argtable_set_addr(at, 0, k_proj_out.gpu_addr);
            mm_argtable_set_addr(at, 1, lw.k_sconv.gpu_addr);
            mm_argtable_set_addr(at, 2, k_conv_st[l].gpu_addr + conv_st_off);
            mm_argtable_set_addr(at, 3, k_conv_out.gpu_addr);
            mm_argtable_set_addr(at, 4, xp_k[l].gpu_addr);
            mm_argtable_set_addr(at, 5, pk);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, 1024u / 64u, n_slots, 1, 64, 1, 1);

            InkConvParams cp_v = make_conv_params(M, rows_per_slot, 1024u, 1056u, 0u, 2u | (save_xp ? 16u : 0u), n_slots, var_lay);
            uint64_t pv = mm_push_constants(ctx, &cp_v, sizeof(cp_v));
            mm_argtable_set_addr(at, 0, v_proj_out.gpu_addr);
            mm_argtable_set_addr(at, 1, lw.v_sconv.gpu_addr);
            mm_argtable_set_addr(at, 2, v_conv_st[l].gpu_addr + conv_st_off);
            mm_argtable_set_addr(at, 3, v_conv_out.gpu_addr);
            mm_argtable_set_addr(at, 4, xp_v[l].gpu_addr);
            mm_argtable_set_addr(at, 5, pv);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, 1024u / 64u, n_slots, 1, 64, 1, 1);
            mm_enc_barrier(ctx);
        }

        // 3. Q/K/V/R L2-clip + Unit-RMS V + Global log_tau + Write KV cache
        uint32_t kv_ring = lw.is_global ? MAX_GLOBAL_CTX : SWA_RING;
        uint32_t slot_kv_stride = HKV * kv_ring * HD;
        {
            InkPrepParams pp{M, in_stride, r_off, kv_ring, lw.is_global ? 1u : 0u, 8192u, 0.1f, slot_kv_stride};
            uint64_t pa = mm_push_constants(ctx, &pp, sizeof(pp));
            mm_enc_set_pipeline(ctx, p_qkv_prep);
            mm_argtable_set_addr(at, 0, in_proj_out.gpu_addr);
            mm_argtable_set_addr(at, 1, k_conv_out.gpu_addr);
            mm_argtable_set_addr(at, 2, v_conv_out.gpu_addr);
            mm_argtable_set_addr(at, 3, lw.q_scale.gpu_addr);
            mm_argtable_set_addr(at, 4, lw.r_scale.gpu_addr);
            mm_argtable_set_addr(at, 5, row_pos_buf.gpu_addr);
            mm_argtable_set_addr(at, 6, row_slot_buf.gpu_addr);
            mm_argtable_set_addr(at, 7, q_buf.gpu_addr);
            mm_argtable_set_addr(at, 8, r_buf.gpu_addr);
            mm_argtable_set_addr(at, 9, k_cache[l].gpu_addr);
            mm_argtable_set_addr(at, 10, v_cache[l].gpu_addr);
            mm_argtable_set_addr(at, 11, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, M, 64, 1, 128, 1, 1);
            mm_enc_barrier(ctx);
        }

        // 4. Banded-Sink Attention + fused sigmoid(gate_attn)
        if (is_prefill && M >= 16u) {
            InkFlashParams fp{M, prefill_start_pos, in_stride, gate_off, sink_off, kv_ring,
                              lw.is_global ? 0u : SWA_WIN, base_slot * slot_kv_stride};
            uint64_t pa = mm_push_constants(ctx, &fp, sizeof(fp));
            mm_enc_set_pipeline(ctx, p_attn_prefill_flash);
            mm_argtable_set_addr(at, 0, q_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, r_buf.gpu_addr);
            mm_argtable_set_addr(at, 2, lw.rel_proj.gpu_addr);
            mm_argtable_set_addr(at, 3, k_cache[l].gpu_addr);
            mm_argtable_set_addr(at, 4, v_cache[l].gpu_addr);
            mm_argtable_set_addr(at, 5, in_proj_out.gpu_addr);
            mm_argtable_set_addr(at, 6, attn_out.gpu_addr);
            mm_argtable_set_addr(at, 7, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (M + 31u) / 32u, HQ, 1, 128, 1, 1);
            mm_enc_barrier(ctx);
        } else {
            uint32_t eff_ctx = lw.is_global ? (max_pos_in_batch + 1u) : std::min(max_pos_in_batch + 1u, SWA_WIN);
            uint32_t n_splits = 1u;
            if (eff_ctx >= 1024u && M <= 16u) {
                n_splits = std::min<uint32_t>(MAX_SPLITS, std::max<uint32_t>(2u, eff_ctx / 512u));
                if (M * 8u * n_splits > 128u) n_splits = std::max<uint32_t>(1u, 128u / (M * 8u));
            }
            InkAttnParams ap{M, in_stride, gate_off, sink_off, kv_ring, lw.is_global ? 0u : SWA_WIN, n_splits, slot_kv_stride};
            uint64_t pa = mm_push_constants(ctx, &ap, sizeof(ap));
            mm_enc_set_pipeline(ctx, p_attn_decode_gqa6);
            mm_argtable_set_addr(at, 0, q_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, r_buf.gpu_addr);
            mm_argtable_set_addr(at, 2, lw.rel_proj.gpu_addr);
            mm_argtable_set_addr(at, 3, k_cache[l].gpu_addr);
            mm_argtable_set_addr(at, 4, v_cache[l].gpu_addr);
            mm_argtable_set_addr(at, 5, in_proj_out.gpu_addr);
            mm_argtable_set_addr(at, 6, row_pos_buf.gpu_addr);
            mm_argtable_set_addr(at, 7, row_slot_buf.gpu_addr);
            mm_argtable_set_addr(at, 8, attn_out.gpu_addr);
            mm_argtable_set_addr(at, 9, part_o.gpu_addr);
            mm_argtable_set_addr(at, 10, part_ml.gpu_addr);
            mm_argtable_set_addr(at, 11, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, M * 8u, n_splits, 1, 192, 1, 1);
            mm_enc_barrier(ctx);

            if (n_splits > 1u) {
                mm_enc_set_pipeline(ctx, p_attn_merge_gate);
                mm_argtable_set_addr(at, 0, part_o.gpu_addr);
                mm_argtable_set_addr(at, 1, part_ml.gpu_addr);
                mm_argtable_set_addr(at, 2, in_proj_out.gpu_addr);
                mm_argtable_set_addr(at, 3, attn_out.gpu_addr);
                mm_argtable_set_addr(at, 4, pa);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, M * 48u, 1, 1, 128, 1, 1);
                mm_enc_barrier(ctx);
            }
        }

        // 5. O_proj + attn_sconv (+ residual h if !is_boundary) -> res_buf (F32)
        // At M=4..32: fuse Split-K reduce (SK=4) + attn_sconv directly into res_buf (kills 48 dispatches & 48 barriers!)
        if (M >= 4u && M <= 32u) {
            constexpr uint32_t SK = 4u;
            InkGemmParams skp{M, H, 6144u, SK};
            uint64_t psk = mm_push_constants(ctx, &skp, sizeof(skp));
            mm_enc_set_pipeline(ctx, p_gemm_bf16_nax_sk);
            mm_argtable_set_addr(at, 0, attn_out.gpu_addr);
            mm_argtable_set_addr(at, 1, lw.o_proj.gpu_addr);
            mm_argtable_set_addr(at, 2, sk_partial.gpu_addr);
            mm_argtable_set_addr(at, 3, psk);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (H + 31u) >> 5, SK, (M + 15u) >> 4, 128, 1, 1);
            mm_enc_barrier(ctx);

            uint32_t flags = (is_boundary ? 0u : 8u) | (save_xp ? 16u : 0u);
            size_t st_off = use_var ? 0ull : ((size_t)base_slot * 3u * H * 4ull);
            InkConvParams cp = make_conv_params(M, rows_per_slot, H, SK, 0u, flags, n_slots, var_lay);
            uint64_t pa = mm_push_constants(ctx, &cp, sizeof(cp));
            mm_enc_set_pipeline(ctx, p_sk_attn_sconv);
            mm_argtable_set_addr(at, 0, sk_partial.gpu_addr);
            mm_argtable_set_addr(at, 1, lw.attn_sconv.gpu_addr);
            mm_argtable_set_addr(at, 2, attn_conv_st[l].gpu_addr + st_off);
            mm_argtable_set_addr(at, 3, h_buf.gpu_addr);
            mm_argtable_set_addr(at, 4, res_buf.gpu_addr);
            mm_argtable_set_addr(at, 5, xp_attn[l].gpu_addr);
            mm_argtable_set_addr(at, 6, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (H + 63u) / 64u, n_slots, 1, 64, 1, 1);
            mm_enc_barrier(ctx);
        } else {
            encode_bf16_linear(attn_out.gpu_addr, lw.o_proj.gpu_addr, o_out.gpu_addr, M, H, 6144u);
            mm_enc_barrier(ctx);
            uint32_t flags = 2u | (is_boundary ? 0u : 8u) | (save_xp ? 16u : 0u); // out=f32, res=bf16 if !boundary
            size_t st_off = use_var ? 0ull : ((size_t)base_slot * 3u * H * 4ull);
            InkConvParams cp = make_conv_params(M, rows_per_slot, H, H, 0u, flags, n_slots, var_lay);
            uint64_t pa = mm_push_constants(ctx, &cp, sizeof(cp));
            mm_enc_set_pipeline(ctx, p_short_conv);
            mm_argtable_set_addr(at, 0, o_out.gpu_addr);
            mm_argtable_set_addr(at, 1, lw.attn_sconv.gpu_addr);
            mm_argtable_set_addr(at, 2, attn_conv_st[l].gpu_addr + st_off);
            mm_argtable_set_addr(at, 3, h_buf.gpu_addr);
            mm_argtable_set_addr(at, 4, res_buf.gpu_addr);
            mm_argtable_set_addr(at, 5, xp_attn[l].gpu_addr);
            mm_argtable_set_addr(at, 6, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (H + 63u) / 64u, n_slots, 1, 64, 1, 1);
            mm_enc_barrier(ctx);
        }

        // 6. MLP AttnRes (tight rows_stride=M -> L1/L2 resident!)
        {
            uint32_t mlp_blocks = blocks_in + (is_boundary ? 1u : 0u);
            InkARParams arp{M, mlp_blocks, M, 1u, H, 99u, 1u /*partial_is_f32*/, 0u};
            uint64_t pa = mm_push_constants(ctx, &arp, sizeof(arp));
            mm_enc_set_pipeline(ctx, p_attn_res_mix_norm);
            mm_argtable_set_addr(at, 0, blocks_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, res_buf.gpu_addr);
            mm_argtable_set_addr(at, 2, lw.mlp_query.gpu_addr);
            mm_argtable_set_addr(at, 3, lw.mlp_norm.gpu_addr);
            mm_argtable_set_addr(at, 4, lw.mlp_norm.gpu_addr);
            mm_argtable_set_addr(at, 5, lw.mlp_norm.gpu_addr);
            mm_argtable_set_addr(at, 6, norm_q.gpu_addr);
            mm_argtable_set_addr(at, 7, norm_k.gpu_addr);
            mm_argtable_set_addr(at, 8, norm_v.gpu_addr);
            mm_argtable_set_addr(at, 9, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, M, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);
        }
        // 7 & 8. Router + MoE Experts (B=1, Verify B=2..23 fused router+buckets, Prefill M>=24 NAX Grouped MoE!)
        InkMoeParams mp_gu{M, INTER, H, TOP_K};
        InkMoeParams mp_dn{M, H, INTER, TOP_K};
        uint64_t p_gu = mm_push_constants(ctx, &mp_gu, sizeof(mp_gu));
        uint64_t p_dn = mm_push_constants(ctx, &mp_dn, sizeof(mp_dn));

        if (M == 1u) {
            InkGemmParams gp{1u, N_EXPERTS, H, 2u};
            uint64_t pg = mm_push_constants(ctx, &gp, sizeof(gp));
            mm_enc_set_pipeline(ctx, p_gemv_bf16_to_f32);
            mm_argtable_set_addr(at, 0, norm_q.gpu_addr);
            mm_argtable_set_addr(at, 1, lw.router_w.gpu_addr);
            mm_argtable_set_addr(at, 2, router_logits.gpu_addr);
            mm_argtable_set_addr(at, 3, pg);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (N_EXPERTS + 7u) >> 3, 1, 1, 64, 1, 1);
            mm_enc_barrier(ctx);

            InkRouteParams rp{1u, H, N_EXPERTS, TOP_K, 8.0f};
            uint64_t pa = mm_push_constants(ctx, &rp, sizeof(rp));
            mm_enc_set_pipeline(ctx, p_router_select);
            mm_argtable_set_addr(at, 0, router_logits.gpu_addr);
            mm_argtable_set_addr(at, 1, lw.router_b.gpu_addr);
            mm_argtable_set_addr(at, 2, router_ids.gpu_addr);
            mm_argtable_set_addr(at, 3, router_w.gpu_addr);
            mm_argtable_set_addr(at, 4, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, 1, 1, 1, 32, 1, 1);
            mm_enc_barrier(ctx);

            if (!lw.is_mxfp8) {
                mm_enc_set_pipeline(ctx, p_moe_gu_nv_b1);
                mm_argtable_set_addr(at, 0, norm_q.gpu_addr);
                mm_argtable_set_addr(at, 1, router_ids.gpu_addr);
                mm_argtable_set_addr(at, 2, lw.w13_w.gpu_addr);
                mm_argtable_set_addr(at, 3, lw.w13_s.gpu_addr);
                mm_argtable_set_addr(at, 4, lw.phi13.gpu_addr);
                mm_argtable_set_addr(at, 5, moe_mid.gpu_addr);
                mm_argtable_set_addr(at, 6, p_gu);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (INTER + 3u) >> 2, TOP_K, 1, 128, 1, 1);
                mm_enc_barrier(ctx);

                mm_enc_set_pipeline(ctx, p_moe_dn_nv_b1);
                mm_argtable_set_addr(at, 0, moe_mid.gpu_addr);
                mm_argtable_set_addr(at, 1, router_ids.gpu_addr);
                mm_argtable_set_addr(at, 2, lw.w2_w.gpu_addr);
                mm_argtable_set_addr(at, 3, lw.w2_s.gpu_addr);
                mm_argtable_set_addr(at, 4, lw.phi2.gpu_addr);
                mm_argtable_set_addr(at, 5, moe_down.gpu_addr);
                mm_argtable_set_addr(at, 6, p_dn);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (H + 7u) >> 3, TOP_K, 1, 64, 1, 1);
                mm_enc_barrier(ctx);
            } else {
                mm_enc_set_pipeline(ctx, p_moe_gu_mx_b1);
                mm_argtable_set_addr(at, 0, norm_q.gpu_addr);
                mm_argtable_set_addr(at, 1, router_ids.gpu_addr);
                mm_argtable_set_addr(at, 2, lw.w13_w.gpu_addr);
                mm_argtable_set_addr(at, 3, lw.w13_s.gpu_addr);
                mm_argtable_set_addr(at, 4, moe_mid.gpu_addr);
                mm_argtable_set_addr(at, 5, p_gu);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (INTER + 3u) >> 2, TOP_K, 1, 128, 1, 1);
                mm_enc_barrier(ctx);

                mm_enc_set_pipeline(ctx, p_moe_dn_mx_b1);
                mm_argtable_set_addr(at, 0, moe_mid.gpu_addr);
                mm_argtable_set_addr(at, 1, router_ids.gpu_addr);
                mm_argtable_set_addr(at, 2, lw.w2_w.gpu_addr);
                mm_argtable_set_addr(at, 3, lw.w2_s.gpu_addr);
                mm_argtable_set_addr(at, 4, moe_down.gpu_addr);
                mm_argtable_set_addr(at, 5, p_dn);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (H + 7u) >> 3, TOP_K, 1, 64, 1, 1);
                mm_enc_barrier(ctx);
            }
        } else if (M <= 32u) {
            // Zero-spill multi-row BF16 GEMV router for all M<=32 (exact same rounding as B=1..8 & 3x faster than sk=8 NAX!)
            uint32_t sk_used = 1u;
            uint64_t rtr_src = router_logits.gpu_addr;
            {
                InkGemmParams gp{M, N_EXPERTS, H, 2u};
                uint64_t pg = mm_push_constants(ctx, &gp, sizeof(gp));
                mm_enc_set_pipeline(ctx, p_gemv_bf16_to_f32);
                mm_argtable_set_addr(at, 0, norm_q.gpu_addr);
                mm_argtable_set_addr(at, 1, lw.router_w.gpu_addr);
                mm_argtable_set_addr(at, 2, router_logits.gpu_addr);
                mm_argtable_set_addr(at, 3, pg);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (N_EXPERTS + 7u) >> 3, 1, 1, 64, 1, 1);
            }
            mm_enc_barrier(ctx);

            InkFusedRouteBucketParams fp{M, sk_used, (INTER + 3u) >> 2, (H + 7u) >> 3, 8.0f};
            uint64_t pf = mm_push_constants(ctx, &fp, sizeof(fp));
            mm_enc_set_pipeline(ctx, p_router_select_buckets);
            mm_argtable_set_addr(at, 0, rtr_src);
            mm_argtable_set_addr(at, 1, lw.router_b.gpu_addr);
            mm_argtable_set_addr(at, 2, router_ids.gpu_addr);
            mm_argtable_set_addr(at, 3, router_w.gpu_addr);
            mm_argtable_set_addr(at, 4, moe_offsets.gpu_addr);
            mm_argtable_set_addr(at, 5, moe_sorted.gpu_addr);
            mm_argtable_set_addr(at, 6, ind_gu.gpu_addr);
            mm_argtable_set_addr(at, 7, ind_down.gpu_addr);
            mm_argtable_set_addr(at, 8, pf);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);

            if (!lw.is_mxfp8) {
                mm_enc_set_pipeline(ctx, p_moe_gu_nv_grp);
                mm_argtable_set_addr(at, 0, norm_q.gpu_addr);
                mm_argtable_set_addr(at, 1, moe_offsets.gpu_addr);
                mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr);
                mm_argtable_set_addr(at, 3, lw.w13_w.gpu_addr);
                mm_argtable_set_addr(at, 4, lw.w13_s.gpu_addr);
                mm_argtable_set_addr(at, 5, lw.phi13.gpu_addr);
                mm_argtable_set_addr(at, 6, moe_mid.gpu_addr);
                mm_argtable_set_addr(at, 7, p_gu);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg_indirect(ctx, ind_gu.gpu_addr, 64, 1, 1);
                mm_enc_barrier(ctx);

                mm_enc_set_pipeline(ctx, p_moe_dn_nv_grp);
                mm_argtable_set_addr(at, 0, moe_mid.gpu_addr);
                mm_argtable_set_addr(at, 1, moe_offsets.gpu_addr);
                mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr);
                mm_argtable_set_addr(at, 3, lw.w2_w.gpu_addr);
                mm_argtable_set_addr(at, 4, lw.w2_s.gpu_addr);
                mm_argtable_set_addr(at, 5, lw.phi2.gpu_addr);
                mm_argtable_set_addr(at, 6, moe_down.gpu_addr);
                mm_argtable_set_addr(at, 7, p_dn);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg_indirect(ctx, ind_down.gpu_addr, 64, 1, 1);
                mm_enc_barrier(ctx);
            } else {
                mm_enc_set_pipeline(ctx, p_moe_gu_mx_grp);
                mm_argtable_set_addr(at, 0, norm_q.gpu_addr);
                mm_argtable_set_addr(at, 1, moe_offsets.gpu_addr);
                mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr);
                mm_argtable_set_addr(at, 3, lw.w13_w.gpu_addr);
                mm_argtable_set_addr(at, 4, lw.w13_s.gpu_addr);
                mm_argtable_set_addr(at, 5, moe_mid.gpu_addr);
                mm_argtable_set_addr(at, 6, p_gu);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg_indirect(ctx, ind_gu.gpu_addr, 64, 1, 1);
                mm_enc_barrier(ctx);

                mm_enc_set_pipeline(ctx, p_moe_dn_mx_grp);
                mm_argtable_set_addr(at, 0, moe_mid.gpu_addr);
                mm_argtable_set_addr(at, 1, moe_offsets.gpu_addr);
                mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr);
                mm_argtable_set_addr(at, 3, lw.w2_w.gpu_addr);
                mm_argtable_set_addr(at, 4, lw.w2_s.gpu_addr);
                mm_argtable_set_addr(at, 5, moe_down.gpu_addr);
                mm_argtable_set_addr(at, 6, p_dn);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg_indirect(ctx, ind_down.gpu_addr, 64, 1, 1);
                mm_enc_barrier(ctx);
            }
        } else {
            // Prefill (M > 16): NAX router + 16x64 Metal 4.1 NAX Grouped MoE!
            InkGemmParams gp{M, N_EXPERTS, H, 2u};
            uint64_t pg = mm_push_constants(ctx, &gp, sizeof(gp));
            mm_enc_set_pipeline(ctx, p_unembed_nax);
            mm_argtable_set_addr(at, 0, norm_q.gpu_addr);
            mm_argtable_set_addr(at, 1, lw.router_w.gpu_addr);
            mm_argtable_set_addr(at, 2, router_logits.gpu_addr);
            mm_argtable_set_addr(at, 3, pg);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (N_EXPERTS + 63u) >> 6, (M + 15u) >> 4, 1, 128, 1, 1);
            mm_enc_barrier(ctx);

            InkRouteParams rp{M, H, N_EXPERTS, TOP_K, 8.0f};
            uint64_t pa = mm_push_constants(ctx, &rp, sizeof(rp));
            mm_enc_set_pipeline(ctx, p_router_select);
            mm_argtable_set_addr(at, 0, router_logits.gpu_addr);
            mm_argtable_set_addr(at, 1, lw.router_b.gpu_addr);
            mm_argtable_set_addr(at, 2, router_ids.gpu_addr);
            mm_argtable_set_addr(at, 3, router_w.gpu_addr);
            mm_argtable_set_addr(at, 4, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, M, 1, 1, 32, 1, 1);
            mm_enc_barrier(ctx);

            InkNaxBucketParams nbp{M * TOP_K, (2u * INTER + 63u) >> 6, (H + 63u) >> 6, 0u};
            uint64_t pnb = mm_push_constants(ctx, &nbp, sizeof(nbp));
            mm_enc_set_pipeline(ctx, p_nax_tiles);
            mm_argtable_set_addr(at, 0, router_ids.gpu_addr);
            mm_argtable_set_addr(at, 1, moe_sorted.gpu_addr);
            mm_argtable_set_addr(at, 2, nax_tiles_buf.gpu_addr);
            mm_argtable_set_addr(at, 3, ind_gu.gpu_addr);
            mm_argtable_set_addr(at, 4, ind_down.gpu_addr);
            mm_argtable_set_addr(at, 5, pnb);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);

            // One-shot contiguous gather of X -> moe_down scratch (half for NVFP4, bfloat for MXFP8!)
            {
                InkGemmParams gp_g{M * TOP_K, TOP_K, H, lw.is_mxfp8 ? 1u : 0u};
                uint64_t pg_g = mm_push_constants(ctx, &gp_g, sizeof(gp_g));
                mm_enc_set_pipeline(ctx, p_moe_gather);
                mm_argtable_set_addr(at, 0, norm_q.gpu_addr);
                mm_argtable_set_addr(at, 1, moe_sorted.gpu_addr);
                mm_argtable_set_addr(at, 2, moe_down.gpu_addr);
                mm_argtable_set_addr(at, 3, pg_g);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (H + 511u) >> 9, M * TOP_K, 1, 64, 1, 1);
                mm_enc_barrier(ctx);
            }

            if (!lw.is_mxfp8) {
                mm_enc_set_pipeline(ctx, p_moe_gu_nv_nax);
                mm_argtable_set_addr(at, 0, moe_down.gpu_addr);
                mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr);
                mm_argtable_set_addr(at, 3, lw.w13_w.gpu_addr);
                mm_argtable_set_addr(at, 4, lw.w13_s.gpu_addr);
                mm_argtable_set_addr(at, 5, lw.phi13.gpu_addr);
                mm_argtable_set_addr(at, 6, moe_mid.gpu_addr);
                mm_argtable_set_addr(at, 7, p_gu);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg_indirect(ctx, ind_gu.gpu_addr, 128, 1, 1);
                mm_enc_barrier(ctx);

                mm_enc_set_pipeline(ctx, p_moe_dn_nv_nax);
                mm_argtable_set_addr(at, 0, moe_mid.gpu_addr);
                mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr);
                mm_argtable_set_addr(at, 3, lw.w2_w.gpu_addr);
                mm_argtable_set_addr(at, 4, lw.w2_s.gpu_addr);
                mm_argtable_set_addr(at, 5, lw.phi2.gpu_addr);
                mm_argtable_set_addr(at, 6, moe_down.gpu_addr);
                mm_argtable_set_addr(at, 7, p_dn);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg_indirect(ctx, ind_down.gpu_addr, 128, 1, 1);
                mm_enc_barrier(ctx);
            } else {
                mm_enc_set_pipeline(ctx, p_moe_gu_mx_nax);
                mm_argtable_set_addr(at, 0, moe_down.gpu_addr);
                mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr);
                mm_argtable_set_addr(at, 3, lw.w13_w.gpu_addr);
                mm_argtable_set_addr(at, 4, lw.w13_s.gpu_addr);
                mm_argtable_set_addr(at, 5, moe_mid.gpu_addr);
                mm_argtable_set_addr(at, 6, p_gu);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg_indirect(ctx, ind_gu.gpu_addr, 128, 1, 1);
                mm_enc_barrier(ctx);

                mm_enc_set_pipeline(ctx, p_moe_dn_mx_nax);
                mm_argtable_set_addr(at, 0, moe_mid.gpu_addr);
                mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr);
                mm_argtable_set_addr(at, 3, lw.w2_w.gpu_addr);
                mm_argtable_set_addr(at, 4, lw.w2_s.gpu_addr);
                mm_argtable_set_addr(at, 5, moe_down.gpu_addr);
                mm_argtable_set_addr(at, 6, p_dn);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg_indirect(ctx, ind_down.gpu_addr, 128, 1, 1);
                mm_enc_barrier(ctx);
            }
        }

        // 9. Top-8 combine + mlp_sconv + F32 residual add -> BF16 h_buf
        // For M >= 64 (prefill): 2D-parallel p_moe_combine_f32 (36K TGs!) + p_short_conv -> 4x faster than serial!
        // For M < 64 (decode/verify): fused p_moe_combine_sconv kills 48 dispatches & 48 barriers!
        if (M >= 64u) {
            mm_enc_set_pipeline(ctx, p_moe_combine);
            mm_argtable_set_addr(at, 0, moe_down.gpu_addr);
            mm_argtable_set_addr(at, 1, router_w.gpu_addr);
            mm_argtable_set_addr(at, 2, moe_out_f32.gpu_addr);
            mm_argtable_set_addr(at, 3, p_dn);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (H + 255u) / 256u, M, 1, 256, 1, 1);
            mm_enc_barrier(ctx);

            uint32_t flags = 1u | 4u | 8u | (save_xp ? 16u : 0u); // x=f32, res=f32, has_res, out=bf16
            size_t st_off = use_var ? 0ull : ((size_t)base_slot * 3u * H * 4ull);
            InkConvParams cp = make_conv_params(M, rows_per_slot, H, H, 0u, flags, n_slots, var_lay);
            uint64_t pa = mm_push_constants(ctx, &cp, sizeof(cp));
            mm_enc_set_pipeline(ctx, p_short_conv);
            mm_argtable_set_addr(at, 0, moe_out_f32.gpu_addr);
            mm_argtable_set_addr(at, 1, lw.mlp_sconv.gpu_addr);
            mm_argtable_set_addr(at, 2, mlp_conv_st[l].gpu_addr + st_off);
            mm_argtable_set_addr(at, 3, res_buf.gpu_addr);
            mm_argtable_set_addr(at, 4, h_buf.gpu_addr);
            mm_argtable_set_addr(at, 5, xp_mlp[l].gpu_addr);
            mm_argtable_set_addr(at, 6, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (H + 63u) / 64u, n_slots, 1, 64, 1, 1);
            mm_enc_barrier(ctx);
        } else {
            uint32_t flags = (save_xp ? 16u : 0u);
            size_t st_off = use_var ? 0ull : ((size_t)base_slot * 3u * H * 4ull);
            InkConvParams cp = make_conv_params(M, rows_per_slot, H, H, 0u, flags, n_slots, var_lay);
            uint64_t pa = mm_push_constants(ctx, &cp, sizeof(cp));
            mm_enc_set_pipeline(ctx, p_moe_combine_sconv);
            mm_argtable_set_addr(at, 0, moe_down.gpu_addr);
            mm_argtable_set_addr(at, 1, router_w.gpu_addr);
            mm_argtable_set_addr(at, 2, lw.mlp_sconv.gpu_addr);
            mm_argtable_set_addr(at, 3, mlp_conv_st[l].gpu_addr + st_off);
            mm_argtable_set_addr(at, 4, res_buf.gpu_addr);
            mm_argtable_set_addr(at, 5, h_buf.gpu_addr);
            mm_argtable_set_addr(at, 6, xp_mlp[l].gpu_addr);
            mm_argtable_set_addr(at, 7, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (H + 63u) / 64u, n_slots, 1, 64, 1, 1);
            mm_enc_barrier(ctx);
        }
    }

public:
    // Core target forward pass in single unified CB; returns wall latency in ms.
    // `logits_mode`: 0 = none (prefill intermediate chunk), 1 = last row only, 2 = all M rows (verify/c4!)
    double forward_batch(const uint32_t* tok_ids, const uint32_t* positions, const uint32_t* slots,
                         uint32_t M, uint32_t n_slots, uint32_t rows_per_slot, uint32_t base_slot,
                         bool is_prefill, uint32_t prefill_start_pos, bool save_xp,
                         bool capture_dspark, uint32_t logits_mode, LayerDiag* out_diag = nullptr,
                         const VarSlotLayout* var_lay = nullptr) {
        std::memcpy(tok_ids_buf.cpu_ptr, tok_ids, M * sizeof(uint32_t));
        std::memcpy(row_pos_buf.cpu_ptr, positions, M * sizeof(uint32_t));
        std::memcpy(row_slot_buf.cpu_ptr, slots, M * sizeof(uint32_t));
        uint32_t max_pos = 0;
        for (uint32_t i = 0; i < M; ++i) max_pos = std::max(max_pos, positions[i]);

        auto t0 = std::chrono::steady_clock::now();

        // --- SINGLE UNIFIED COMMAND BUFFER: embed_norm + all 48 layers + final norm + unembed + argmax ---
        mm_cmd_begin(ctx);
        mm_enc_begin(ctx);
        {
            InkEmbedParams ep{M, H};
            uint64_t pa = mm_push_constants(ctx, &ep, sizeof(ep));
            mm_enc_set_pipeline(ctx, p_embed_norm);
            mm_argtable_set_addr(at, 0, tok_ids_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, weights.embed.gpu_addr);
            mm_argtable_set_addr(at, 2, weights.embed_norm.gpu_addr);
            mm_argtable_set_addr(at, 3, h_buf.gpu_addr);
            mm_argtable_set_addr(at, 4, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, M, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);
        }
        for (uint32_t l = 0; l < N_LAYERS; ++l) {
            encode_layer(l, M, n_slots, rows_per_slot, base_slot, is_prefill, prefill_start_pos,
                         save_xp, capture_dspark, out_diag != nullptr, max_pos, var_lay);
        }

        // Final AttnRes (8 completed blocks + h_buf) + fused final_norm -> norm_q [M, 4608] BF16
        {
            InkARParams arp{M, 8u, M, 1u, H, 99u, 0u, 0u};
            uint64_t pa = mm_push_constants(ctx, &arp, sizeof(arp));
            mm_enc_set_pipeline(ctx, p_attn_res_mix_norm);
            mm_argtable_set_addr(at, 0, blocks_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, h_buf.gpu_addr);
            mm_argtable_set_addr(at, 2, weights.output_query.gpu_addr);
            mm_argtable_set_addr(at, 3, weights.final_norm.gpu_addr);
            mm_argtable_set_addr(at, 4, weights.final_norm.gpu_addr);
            mm_argtable_set_addr(at, 5, weights.final_norm.gpu_addr);
            mm_argtable_set_addr(at, 6, norm_q.gpu_addr);
            mm_argtable_set_addr(at, 7, norm_k.gpu_addr);
            mm_argtable_set_addr(at, 8, norm_v.gpu_addr);
            mm_argtable_set_addr(at, 9, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, M, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);
        }

        if (capture_dspark) {
            mm_enc_copy_buf(ctx, norm_q.buf, norm_q.offset,
                            capture_taps.buf, capture_taps.offset + 7ull * M * H * 2ull,
                            (size_t)M * H * 2ull);
        }
        if (out_diag) {
            mm_enc_copy_buf(ctx, norm_q.buf, norm_q.offset + (size_t)(M - 1u) * H * 2ull,
                            diag_buf.buf, diag_buf.offset + 7ull * H * 2ull,
                            (size_t)H * 2ull);
        }

        if (logits_mode > 0u) {
            uint32_t lm_rows = (logits_mode == 1u) ? 1u : M;
            uint64_t x_addr = norm_q.gpu_addr + ((logits_mode == 1u) ? (uint64_t)(M - 1u) * H * 2ull : 0ull);
            InkGemmParams gp{lm_rows, VOCAB, H, 1u /*softcap30*/};
            uint64_t pa = mm_push_constants(ctx, &gp, sizeof(gp));
            mm_argtable_set_addr(at, 0, x_addr);
            mm_argtable_set_addr(at, 1, weights.unembed.gpu_addr);
            mm_argtable_set_addr(at, 2, logits_buf.gpu_addr);
            mm_argtable_set_addr(at, 3, pa);
            mm_enc_set_argtable(ctx, at);
            // NAX unembed hits 963 GB/s (1.92 ms) even at B=1 (vs 4.44 ms for scalar GEMV!)
            mm_enc_set_pipeline(ctx, p_unembed_nax);
            mm_enc_dispatch_tg(ctx, (VOCAB + 63u) >> 6, (lm_rows + 15u) >> 4, 1, 128, 1, 1);
            mm_enc_barrier(ctx);

            InkArgmaxParams ap{lm_rows, VOCAB};
            uint64_t paa = mm_push_constants(ctx, &ap, sizeof(ap));
            mm_enc_set_pipeline(ctx, p_argmax_f32);
            mm_argtable_set_addr(at, 0, logits_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, argmax_buf.gpu_addr);
            mm_argtable_set_addr(at, 2, paa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, lm_rows, 1, 1, 256, 1, 1);
        }
        mm_enc_end(ctx);
        mm_cmd_submit_and_wait(ctx, nullptr);
        auto t2 = std::chrono::steady_clock::now();

        double ms = std::chrono::duration<double, std::milli>(t2 - t0).count();
        stats.bank0_ms += ms * 0.5;
        stats.bank1_ms += ms * 0.5;
        stats.total_ms += ms;
        stats.calls++;

        if (out_diag) {
            const uint16_t* db = (const uint16_t*)diag_buf.cpu_ptr;
            for (uint32_t i = 0; i < 8u; ++i) {
                double ss = 0.0;
                for (uint32_t d = 0; d < H; ++d) {
                    double v = bf16_to_f32(db[(size_t)i * H + d]);
                    ss += v * v;
                }
                out_diag->l2[i] = std::sqrt(ss);
            }
        }
        return ms;
    }

    // Encode DSpark observe inside an already-open command encoder!
    void encode_dspark_observe(uint32_t slot, uint32_t base_pos, uint32_t stride_m, uint32_t row_off, uint32_t count) {
        size_t slot_off = (size_t)slot * HKV * SWA_WIN * HD * 2ull;
        for (uint32_t dl = 0; dl < DSP_LAYERS; ++dl) {
            const auto& lw = weights.dspark.layers[dl];
            // 1. Mix 8 taps -> dsp_ctx_mixed [count, 4608]
            InkDsparkFuseParams fp{count, stride_m, row_off, 8u};
            uint64_t p_f = mm_push_constants(ctx, &fp, sizeof(fp));
            mm_enc_set_pipeline(ctx, p_dsp_fuse);
            mm_argtable_set_addr(at, 0, capture_taps.gpu_addr);
            mm_argtable_set_addr(at, 1, weights.dspark.alpha[dl].gpu_addr);
            mm_argtable_set_addr(at, 2, lw.dflare_norm.gpu_addr);
            mm_argtable_set_addr(at, 3, dsp_ctx_mixed.gpu_addr);
            mm_argtable_set_addr(at, 4, p_f);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, count, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);

            // 2. Project kv_ctx [count, 2048]
            encode_bf16_linear(dsp_ctx_mixed.gpu_addr, lw.kv_ctx.gpu_addr, dsp_ctx_kv_raw.gpu_addr, count, 2048u, H);
            mm_enc_barrier(ctx);

            // 3. Split -> k_tmp [count, 1024], v_tmp [count, 1024]
            InkDsparkSplitParams sp{count, 1u};
            uint64_t p_s = mm_push_constants(ctx, &sp, sizeof(sp));
            mm_enc_set_pipeline(ctx, p_dsp_split_qkv);
            mm_argtable_set_addr(at, 0, dsp_ctx_kv_raw.gpu_addr);
            mm_argtable_set_addr(at, 1, dsp_ctx_k_tmp.gpu_addr);
            mm_argtable_set_addr(at, 2, dsp_ctx_k_tmp.gpu_addr);
            mm_argtable_set_addr(at, 3, dsp_ctx_v_tmp.gpu_addr);
            mm_argtable_set_addr(at, 4, p_s);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (count * 2048u + 255u) / 256u, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);

            // 4. k_norm_ctx + RoPE + write into ring-1024 dsp_ctx_k/v[dl]
            InkDsparkQkvParams qp{count, base_pos, SWA_WIN, 1u, 0u, {0,0,0,0}};
            uint64_t p_q = mm_push_constants(ctx, &qp, sizeof(qp));
            mm_enc_set_pipeline(ctx, p_dsp_qkv_rope);
            mm_argtable_set_addr(at, 0, dsp_q.gpu_addr);
            mm_argtable_set_addr(at, 1, dsp_ctx_k_tmp.gpu_addr);
            mm_argtable_set_addr(at, 2, dsp_ctx_v_tmp.gpu_addr);
            mm_argtable_set_addr(at, 3, lw.q_norm.gpu_addr);
            mm_argtable_set_addr(at, 4, lw.k_norm_ctx.gpu_addr);
            mm_argtable_set_addr(at, 5, dsp_ctx_k[dl].gpu_addr + slot_off);
            mm_argtable_set_addr(at, 6, dsp_ctx_v[dl].gpu_addr + slot_off);
            mm_argtable_set_addr(at, 7, p_q);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, count * 8u, 1, 1, 128, 1, 1);
            mm_enc_barrier(ctx);
        }

        // 5. Update dsp_f_rnn[slot] from the LAST observed row (row_off + count - 1)
        {
            InkDsparkFuseParams fp{1u, stride_m, row_off + count - 1u, 8u};
            uint64_t p_f = mm_push_constants(ctx, &fp, sizeof(fp));
            mm_enc_set_pipeline(ctx, p_dsp_fuse);
            mm_argtable_set_addr(at, 0, capture_taps.gpu_addr);
            mm_argtable_set_addr(at, 1, weights.dspark.alpha[5].gpu_addr);
            mm_argtable_set_addr(at, 2, weights.dspark.mk_dflare_norm.gpu_addr);
            mm_argtable_set_addr(at, 3, dsp_f_rnn[slot].gpu_addr);
            mm_argtable_set_addr(at, 4, p_f);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
        }
        dsp_committed[slot] = base_pos + count;
    }

    void flush_pending_observe() {
        bool any = false;
        for (uint32_t s = 0; s < MAX_SLOTS; ++s) if (pending_obs_list[s].valid) any = true;
        if (!any) return;
        auto t0 = std::chrono::steady_clock::now();
        mm_cmd_begin(ctx);
        mm_enc_begin(ctx);
        for (uint32_t s = 0; s < MAX_SLOTS; ++s) {
            if (!pending_obs_list[s].valid) continue;
            PendingObs po = pending_obs_list[s];
            pending_obs_list[s].valid = false;
            encode_dspark_observe(po.slot, po.base_pos, po.stride_m, po.row_off, po.count);
            mm_enc_barrier(ctx);
        }
        mm_enc_end(ctx);
        mm_cmd_submit_and_wait(ctx, nullptr);
        stats.dspark_obs_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    // Observe `count` rows (starting at `row_off` inside `capture_taps[8, stride_m, H]`) into DSpark ctx KV cache & f_rnn!
    void dspark_observe(uint32_t slot, uint32_t base_pos, uint32_t stride_m, uint32_t row_off, uint32_t count) {
        if (!weights.dspark.loaded || count == 0u) return;
        auto t0 = std::chrono::steady_clock::now();
        mm_cmd_begin(ctx);
        mm_enc_begin(ctx);
        encode_dspark_observe(slot, base_pos, stride_m, row_off, count);
        mm_enc_end(ctx);
        mm_cmd_submit_and_wait(ctx, nullptr);
        stats.dspark_obs_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    // Unified Single-CB Batched DSpark Propose for 1..4 active streams!
    // Shares 1 weight read of all 5 Q4 DSpark layers + 1 weight read of Q4 unembed across ALL active streams,
    // plus returns exact softmax draft_conf[s][0..n_drafts-1] for Bayes-Optimal Depth Pruning!
    double dspark_propose_batch(const uint32_t* active_slots, const uint32_t* anchor_toks,
                                const uint32_t* anchor_pos, uint32_t n_active, uint32_t n_drafts,
                                uint32_t out_drafts[MAX_SLOTS][8], float out_confs[MAX_SLOTS][8]) {
        auto t0 = std::chrono::steady_clock::now();
        uint32_t M_dsp = n_active * DSP_BLOCK;
        for (uint32_t s = 0; s < n_active; ++s) {
            ((uint32_t*)tok_ids_buf.cpu_ptr)[s] = anchor_toks[s];
            std::memset((uint8_t*)dsp_rnn_state.cpu_ptr + (size_t)s * DSP_RANK * 2ull, 0, DSP_RANK * 2u);
            ((uint32_t*)dsp_draft_toks.cpu_ptr)[s * 8u] = anchor_toks[s];
        }

        mm_cmd_begin(ctx);
        mm_enc_begin(ctx);

        // Pipelined observe from previous verify cycle inside the SAME command buffer (kills 1 GPU submit+wait/cycle!)
        for (uint32_t ps = 0; ps < MAX_SLOTS; ++ps) {
            if (!pending_obs_list[ps].valid) continue;
            PendingObs po = pending_obs_list[ps];
            pending_obs_list[ps].valid = false;
            encode_dspark_observe(po.slot, po.base_pos, po.stride_m, po.row_off, po.count);
            mm_enc_barrier(ctx);
        }

        // 1. Embed anchor token(s) + init n_active x 8-row block(s) [anchor_emb[s], mask, ...]
        {
            InkEmbedParams ep{n_active, H};
            uint64_t pa = mm_push_constants(ctx, &ep, sizeof(ep));
            mm_enc_set_pipeline(ctx, p_embed_norm);
            mm_argtable_set_addr(at, 0, tok_ids_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, weights.embed.gpu_addr);
            mm_argtable_set_addr(at, 2, weights.embed_norm.gpu_addr);
            mm_argtable_set_addr(at, 3, dsp_anchor_emb.gpu_addr);
            mm_argtable_set_addr(at, 4, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, n_active, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);

            mm_enc_set_pipeline(ctx, p_dsp_init_blk);
            mm_argtable_set_addr(at, 0, dsp_anchor_emb.gpu_addr);
            mm_argtable_set_addr(at, 1, weights.dspark.mask_embed.gpu_addr);
            mm_argtable_set_addr(at, 2, dsp_x.gpu_addr);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, M_dsp, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);
        }

        // 2. 5 DSpark Transformer layers (ONE weight pass for ALL n_active streams!)
        uint32_t m_tiles = (M_dsp + 15u) >> 4;
        auto enc_dsp_lin = [&](uint64_t x_addr, const ergo::Slice& bf_w, const Q4Mat& q4_w, uint64_t y_addr, uint32_t N, uint32_t K) {
            if (use_q4_dspark_layers) {
                if (N <= 4608u && K >= 6144u) {
                    uint32_t SK = 4u;
                    InkQ4Params qp{M_dsp, N, K, SK};
                    uint64_t pq = mm_push_constants(ctx, &qp, sizeof(qp));
                    mm_enc_set_pipeline(ctx, p_gemm_q4_nax_sk);
                    mm_argtable_set_addr(at, 0, x_addr);
                    mm_argtable_set_addr(at, 1, q4_w.w.gpu_addr);
                    mm_argtable_set_addr(at, 2, q4_w.s.gpu_addr);
                    mm_argtable_set_addr(at, 3, q4_w.b.gpu_addr);
                    mm_argtable_set_addr(at, 4, sk_partial.gpu_addr);
                    mm_argtable_set_addr(at, 5, pq);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, (N + 31u) >> 5, SK, m_tiles, 128, 1, 1);
                    mm_enc_barrier(ctx);

                    InkGemmParams rp{M_dsp, N, SK, 0u};
                    uint64_t pr = mm_push_constants(ctx, &rp, sizeof(rp));
                    mm_enc_set_pipeline(ctx, p_sk_reduce);
                    mm_argtable_set_addr(at, 0, sk_partial.gpu_addr);
                    mm_argtable_set_addr(at, 1, y_addr);
                    mm_argtable_set_addr(at, 2, pr);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, (M_dsp * N + 255u) >> 8, 1, 1, 256, 1, 1);
                } else {
                    InkQ4Params qp{M_dsp, N, K, 0};
                    uint64_t pq = mm_push_constants(ctx, &qp, sizeof(qp));
                    mm_enc_set_pipeline(ctx, p_gemm_q4_bf16_nax);
                    mm_argtable_set_addr(at, 0, x_addr);
                    mm_argtable_set_addr(at, 1, q4_w.w.gpu_addr);
                    mm_argtable_set_addr(at, 2, q4_w.s.gpu_addr);
                    mm_argtable_set_addr(at, 3, q4_w.b.gpu_addr);
                    mm_argtable_set_addr(at, 4, y_addr);
                    mm_argtable_set_addr(at, 5, pq);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, (N + 63u) >> 6, m_tiles, 1, 128, 1, 1);
                }
            } else {
                encode_bf16_linear(x_addr, bf_w.gpu_addr, y_addr, M_dsp, N, K);
            }
        };

        size_t slot0_off = (n_active == 1u) ? ((size_t)active_slots[0] * HKV * SWA_WIN * HD * 2ull) : 0ull;
        InkDsparkQkvParams qp_blk{M_dsp, anchor_pos[0], 0u, 0u, (n_active > 1u) ? 1u : 0u, {0,0,0,0}};
        InkDsparkAttnParams ap_blk{DSP_BLOCK, dsp_committed[active_slots[0]], SWA_WIN, SWA_WIN - 1u, n_active, {0,0,0,0}, {0,0,0,0}};
        for (uint32_t s = 0; s < n_active; ++s) {
            qp_blk.slot_base_pos[s] = anchor_pos[s];
            ap_blk.slot_committed[s] = dsp_committed[active_slots[s]];
            ap_blk.slot_phys[s] = active_slots[s];
        }

        for (uint32_t dl = 0; dl < DSP_LAYERS; ++dl) {
            const auto& lw = weights.dspark.layers[dl];
            if (dl == 0u) {
                InkNormParams np{M_dsp, H, 0u, 2u /*use_w, bf16 out*/};
                uint64_t pn = mm_push_constants(ctx, &np, sizeof(np));
                mm_enc_set_pipeline(ctx, p_rms_norm);
                mm_argtable_set_addr(at, 0, dsp_x.gpu_addr);
                mm_argtable_set_addr(at, 1, lw.input_layernorm.gpu_addr);
                mm_argtable_set_addr(at, 2, dsp_norm.gpu_addr);
                mm_argtable_set_addr(at, 3, pn);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, M_dsp, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }

            // qkv_blk [M_dsp, 8192] -> split -> Q/K RMSNorm+RoPE
            enc_dsp_lin(dsp_norm.gpu_addr, lw.qkv_blk, lw.q4_qkv_blk, dsp_qkv_raw.gpu_addr, 8192u, H);
            mm_enc_barrier(ctx);
            {
                InkDsparkSplitParams sp{M_dsp, 0u};
                uint64_t ps = mm_push_constants(ctx, &sp, sizeof(sp));
                mm_enc_set_pipeline(ctx, p_dsp_split_qkv);
                mm_argtable_set_addr(at, 0, dsp_qkv_raw.gpu_addr);
                mm_argtable_set_addr(at, 1, dsp_q.gpu_addr);
                mm_argtable_set_addr(at, 2, dsp_k.gpu_addr);
                mm_argtable_set_addr(at, 3, dsp_v.gpu_addr);
                mm_argtable_set_addr(at, 4, ps);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (M_dsp * 8192u + 255u) / 256u, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);

                uint64_t pq = mm_push_constants(ctx, &qp_blk, sizeof(qp_blk));
                mm_enc_set_pipeline(ctx, p_dsp_qkv_rope);
                mm_argtable_set_addr(at, 0, dsp_q.gpu_addr);
                mm_argtable_set_addr(at, 1, dsp_k.gpu_addr);
                mm_argtable_set_addr(at, 2, dsp_v.gpu_addr);
                mm_argtable_set_addr(at, 3, lw.q_norm.gpu_addr);
                mm_argtable_set_addr(at, 4, lw.k_norm.gpu_addr);
                mm_argtable_set_addr(at, 5, dsp_ctx_k[dl].gpu_addr + slot0_off);
                mm_argtable_set_addr(at, 6, dsp_ctx_v[dl].gpu_addr + slot0_off);
                mm_argtable_set_addr(at, 7, pq);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, M_dsp * 56u, 1, 1, 128, 1, 1);
                mm_enc_barrier(ctx);
            }

            // Bidirectional block attention over [ctx_kv (window 1023), block_kv (8)] for ALL n_active slots!
            {
                uint64_t pa = mm_push_constants(ctx, &ap_blk, sizeof(ap_blk));
                mm_enc_set_pipeline(ctx, p_dsp_attn);
                mm_argtable_set_addr(at, 0, dsp_q.gpu_addr);
                mm_argtable_set_addr(at, 1, dsp_k.gpu_addr);
                mm_argtable_set_addr(at, 2, dsp_v.gpu_addr);
                mm_argtable_set_addr(at, 3, dsp_ctx_k[dl].gpu_addr + slot0_off);
                mm_argtable_set_addr(at, 4, dsp_ctx_v[dl].gpu_addr + slot0_off);
                mm_argtable_set_addr(at, 5, dsp_attn_out.gpu_addr);
                mm_argtable_set_addr(at, 6, pa);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, M_dsp * 8u, 1, 1, 192, 1, 1);
                mm_enc_barrier(ctx);
            }

            // o_proj -> resid += delta + post_attention_layernorm
            if (use_q4_dspark_layers) {
                constexpr uint32_t SK = 4u;
                InkQ4Params qp{M_dsp, H, 6144u, SK};
                uint64_t pq = mm_push_constants(ctx, &qp, sizeof(qp));
                mm_enc_set_pipeline(ctx, p_gemm_q4_nax_sk);
                mm_argtable_set_addr(at, 0, dsp_attn_out.gpu_addr);
                mm_argtable_set_addr(at, 1, lw.q4_o_proj.w.gpu_addr);
                mm_argtable_set_addr(at, 2, lw.q4_o_proj.s.gpu_addr);
                mm_argtable_set_addr(at, 3, lw.q4_o_proj.b.gpu_addr);
                mm_argtable_set_addr(at, 4, sk_partial.gpu_addr);
                mm_argtable_set_addr(at, 5, pq);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (H + 31u) >> 5, SK, m_tiles, 128, 1, 1);
                mm_enc_barrier(ctx);

                InkElemParams ep{M_dsp, SK};
                uint64_t pe = mm_push_constants(ctx, &ep, sizeof(ep));
                mm_enc_set_pipeline(ctx, p_dsp_res_norm_sk);
                mm_argtable_set_addr(at, 0, dsp_x.gpu_addr);
                mm_argtable_set_addr(at, 1, sk_partial.gpu_addr);
                mm_argtable_set_addr(at, 2, lw.post_attention_layernorm.gpu_addr);
                mm_argtable_set_addr(at, 3, dsp_norm.gpu_addr);
                mm_argtable_set_addr(at, 4, pe);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, M_dsp, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            } else {
                enc_dsp_lin(dsp_attn_out.gpu_addr, lw.o_proj, lw.q4_o_proj, dsp_delta.gpu_addr, H, 6144u);
                mm_enc_barrier(ctx);
                InkElemParams ep{M_dsp, H};
                uint64_t pe = mm_push_constants(ctx, &ep, sizeof(ep));
                mm_enc_set_pipeline(ctx, p_dsp_res_norm);
                mm_argtable_set_addr(at, 0, dsp_x.gpu_addr);
                mm_argtable_set_addr(at, 1, dsp_delta.gpu_addr);
                mm_argtable_set_addr(at, 2, lw.post_attention_layernorm.gpu_addr);
                mm_argtable_set_addr(at, 3, dsp_norm.gpu_addr);
                mm_argtable_set_addr(at, 4, pe);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, M_dsp, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }

            // MLP: gate, up -> swiglu -> down -> resid += delta + next norm
            enc_dsp_lin(dsp_norm.gpu_addr, lw.gate_proj, lw.q4_gate_proj, dsp_gate.gpu_addr, DSP_INTER, H);
            enc_dsp_lin(dsp_norm.gpu_addr, lw.up_proj, lw.q4_up_proj, dsp_up.gpu_addr, DSP_INTER, H);
            mm_enc_barrier(ctx);
            {
                uint32_t cnt = M_dsp * DSP_INTER;
                InkElemParams ep{cnt, H};
                uint64_t pe = mm_push_constants(ctx, &ep, sizeof(ep));
                mm_enc_set_pipeline(ctx, p_dsp_swiglu);
                mm_argtable_set_addr(at, 0, dsp_gate.gpu_addr);
                mm_argtable_set_addr(at, 1, dsp_up.gpu_addr);
                mm_argtable_set_addr(at, 2, dsp_swiglu.gpu_addr);
                mm_argtable_set_addr(at, 3, pe);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (cnt + 255u) / 256u, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
            uint64_t next_norm_addr = (dl + 1u < DSP_LAYERS)
                                          ? weights.dspark.layers[dl + 1u].input_layernorm.gpu_addr
                                          : weights.dspark.norm.gpu_addr;
            if (use_q4_dspark_layers) {
                constexpr uint32_t SK = 4u;
                InkQ4Params qp{M_dsp, H, DSP_INTER, SK};
                uint64_t pq = mm_push_constants(ctx, &qp, sizeof(qp));
                mm_enc_set_pipeline(ctx, p_gemm_q4_nax_sk);
                mm_argtable_set_addr(at, 0, dsp_swiglu.gpu_addr);
                mm_argtable_set_addr(at, 1, lw.q4_down_proj.w.gpu_addr);
                mm_argtable_set_addr(at, 2, lw.q4_down_proj.s.gpu_addr);
                mm_argtable_set_addr(at, 3, lw.q4_down_proj.b.gpu_addr);
                mm_argtable_set_addr(at, 4, sk_partial.gpu_addr);
                mm_argtable_set_addr(at, 5, pq);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (H + 31u) >> 5, SK, m_tiles, 128, 1, 1);
                mm_enc_barrier(ctx);

                InkElemParams ep{M_dsp, SK};
                uint64_t pe = mm_push_constants(ctx, &ep, sizeof(ep));
                mm_enc_set_pipeline(ctx, p_dsp_res_norm_sk);
                mm_argtable_set_addr(at, 0, dsp_x.gpu_addr);
                mm_argtable_set_addr(at, 1, sk_partial.gpu_addr);
                mm_argtable_set_addr(at, 2, next_norm_addr);
                mm_argtable_set_addr(at, 3, dsp_norm.gpu_addr);
                mm_argtable_set_addr(at, 4, pe);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, M_dsp, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            } else {
                enc_dsp_lin(dsp_swiglu.gpu_addr, lw.down_proj, lw.q4_down_proj, dsp_delta.gpu_addr, H, DSP_INTER);
                mm_enc_barrier(ctx);
                InkElemParams ep{M_dsp, H};
                uint64_t pe = mm_push_constants(ctx, &ep, sizeof(ep));
                mm_enc_set_pipeline(ctx, p_dsp_res_norm);
                mm_argtable_set_addr(at, 0, dsp_x.gpu_addr);
                mm_argtable_set_addr(at, 1, dsp_delta.gpu_addr);
                mm_argtable_set_addr(at, 2, next_norm_addr);
                mm_argtable_set_addr(at, 3, dsp_norm.gpu_addr);
                mm_argtable_set_addr(at, 4, pe);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, M_dsp, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
        }

        // 3. Base logits (n_active==1: rows [1..n_drafts]; n_active>1: all M_dsp rows in 1-2 NAX tiles!)
        uint64_t head_in_addr = (n_active == 1u) ? (dsp_norm.gpu_addr + (uint64_t)H * 2ull) : dsp_norm.gpu_addr;
        uint32_t head_rows    = (n_active == 1u) ? n_drafts : M_dsp;
        if (use_q4_draft_head) {
            InkQ4Params qp{head_rows, VOCAB, H, 0};
            uint64_t pq = mm_push_constants(ctx, &qp, sizeof(qp));
            mm_enc_set_pipeline(ctx, p_gemm_q4_nax);
            mm_argtable_set_addr(at, 0, head_in_addr);
            mm_argtable_set_addr(at, 1, weights.dspark.q4_unembed_w.gpu_addr);
            mm_argtable_set_addr(at, 2, weights.dspark.q4_unembed_s.gpu_addr);
            mm_argtable_set_addr(at, 3, weights.dspark.q4_unembed_b.gpu_addr);
            mm_argtable_set_addr(at, 4, dsp_base_logits.gpu_addr);
            mm_argtable_set_addr(at, 5, pq);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (VOCAB + 63u) >> 6, (head_rows + 15u) >> 4, 1, 128, 1, 1);
            mm_enc_barrier(ctx);
        } else {
            InkGemmParams gp{head_rows, VOCAB, H, 0u /*raw uncapped*/};
            uint64_t pg = mm_push_constants(ctx, &gp, sizeof(gp));
            mm_enc_set_pipeline(ctx, p_unembed_nax);
            mm_argtable_set_addr(at, 0, head_in_addr);
            mm_argtable_set_addr(at, 1, weights.unembed.gpu_addr);
            mm_argtable_set_addr(at, 2, dsp_base_logits.gpu_addr);
            mm_argtable_set_addr(at, 3, pg);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (VOCAB + 63u) >> 6, (head_rows + 15u) >> 4, 1, 128, 1, 1);
            mm_enc_barrier(ctx);
        }

        // 4. Precompute kappa_y & kappa_f for all active streams
        {
            InkGemmParams gpy{head_rows, 768u, H, 2u /*pure F32*/};
            uint64_t pgy = mm_push_constants(ctx, &gpy, sizeof(gpy));
            mm_enc_set_pipeline(ctx, p_unembed_nax);
            mm_argtable_set_addr(at, 0, head_in_addr);
            mm_argtable_set_addr(at, 1, weights.dspark.mk_rnn_w_y.gpu_addr);
            mm_argtable_set_addr(at, 2, dsp_kappa_y.gpu_addr);
            mm_argtable_set_addr(at, 3, pgy);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (768u + 63u) >> 6, (head_rows + 15u) >> 4, 1, 128, 1, 1);

            for (uint32_t s = 0; s < n_active; ++s) {
                InkGemmParams gpf{1u, 768u, H, 2u};
                uint64_t pgf = mm_push_constants(ctx, &gpf, sizeof(gpf));
                mm_enc_set_pipeline(ctx, p_gemv_bf16_to_f32);
                mm_argtable_set_addr(at, 0, dsp_f_rnn[active_slots[s]].gpu_addr);
                mm_argtable_set_addr(at, 1, weights.dspark.mk_rnn_w_f.gpu_addr);
                mm_argtable_set_addr(at, 2, dsp_kappa_f.gpu_addr + (uint64_t)s * 768ull * 4ull);
                mm_argtable_set_addr(at, 3, pgf);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (768u + 7u) >> 3, 1, 1, 64, 1, 1);
            }
            mm_enc_barrier(ctx);
        }

        // 5. Fast Autoregressive Markov RNN + Q8_0 SLC Logits + Exact Softmax Confidence per active stream!
        uint32_t n_groups = (VOCAB + 255u) / 256u;
        for (uint32_t s = 0; s < n_active; ++s) {
            uint64_t row_skip = (n_active == 1u) ? 0ull : ((uint64_t)s * DSP_BLOCK + 1ull);
            uint64_t bl_s   = dsp_base_logits.gpu_addr + row_skip * VOCAB * 4ull;
            uint64_t ky_s   = dsp_kappa_y.gpu_addr + row_skip * 768ull * 4ull;
            uint64_t kf_s   = dsp_kappa_f.gpu_addr + (uint64_t)s * 768ull * 4ull;
            uint64_t st_s   = dsp_rnn_state.gpu_addr + (uint64_t)s * DSP_RANK * 2ull;
            uint64_t dt_s   = dsp_draft_toks.gpu_addr + (uint64_t)s * 8ull * 4ull;
            uint64_t dc_s   = dsp_draft_conf.gpu_addr + (uint64_t)s * 8ull * 4ull;

            for (uint32_t step = 0u; step < n_drafts; ++step) {
                InkMarkovRnnParams rp{step, 1u /*read draft_toks[step]*/, 0u, 0u};
                uint64_t pr = mm_push_constants(ctx, &rp, sizeof(rp));
                mm_enc_set_pipeline(ctx, p_dsp_rnn_fast);
                mm_argtable_set_addr(at, 0, st_s);
                mm_argtable_set_addr(at, 1, weights.dspark.mk_w1.gpu_addr);
                mm_argtable_set_addr(at, 2, ky_s);
                mm_argtable_set_addr(at, 3, kf_s);
                mm_argtable_set_addr(at, 4, weights.dspark.mk_rnn_w_sm.gpu_addr);
                mm_argtable_set_addr(at, 5, weights.dspark.mk_rnn_b.gpu_addr);
                mm_argtable_set_addr(at, 6, dt_s);
                mm_argtable_set_addr(at, 7, dsp_latent.gpu_addr);
                mm_argtable_set_addr(at, 8, pr);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);

                InkMarkovLogitsParams lp{VOCAB, step, n_groups, 0u};
                uint64_t pl = mm_push_constants(ctx, &lp, sizeof(lp));
                if (use_q8_markov) {
                    mm_enc_set_pipeline(ctx, p_dsp_mk_logits_q8);
                    mm_argtable_set_addr(at, 0, bl_s);
                    mm_argtable_set_addr(at, 1, weights.dspark.fold_w_q8.gpu_addr);
                    mm_argtable_set_addr(at, 2, weights.dspark.fold_w_sc.gpu_addr);
                    mm_argtable_set_addr(at, 3, weights.dspark.fold_b.gpu_addr);
                    mm_argtable_set_addr(at, 4, dsp_latent.gpu_addr);
                    mm_argtable_set_addr(at, 5, dsp_grp_val.gpu_addr);
                    mm_argtable_set_addr(at, 6, dsp_grp_idx.gpu_addr);
                    mm_argtable_set_addr(at, 7, dsp_grp_sum.gpu_addr);
                    mm_argtable_set_addr(at, 8, pl);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, n_groups, 1, 1, 256, 1, 1);
                } else {
                    mm_enc_set_pipeline(ctx, p_dsp_mk_logits);
                    mm_argtable_set_addr(at, 0, bl_s);
                    mm_argtable_set_addr(at, 1, weights.dspark.fold_w_t.gpu_addr);
                    mm_argtable_set_addr(at, 2, weights.dspark.fold_b.gpu_addr);
                    mm_argtable_set_addr(at, 3, dsp_latent.gpu_addr);
                    mm_argtable_set_addr(at, 4, dsp_grp_val.gpu_addr);
                    mm_argtable_set_addr(at, 5, dsp_grp_idx.gpu_addr);
                    mm_argtable_set_addr(at, 6, dsp_grp_sum.gpu_addr);
                    mm_argtable_set_addr(at, 7, pl);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, n_groups, 1, 1, 256, 1, 1);
                }
                mm_enc_barrier(ctx);

                mm_enc_set_pipeline(ctx, p_dsp_mk_reduce);
                mm_argtable_set_addr(at, 0, dsp_grp_val.gpu_addr);
                mm_argtable_set_addr(at, 1, dsp_grp_idx.gpu_addr);
                mm_argtable_set_addr(at, 2, dsp_grp_sum.gpu_addr);
                mm_argtable_set_addr(at, 3, dt_s);
                mm_argtable_set_addr(at, 4, dc_s);
                mm_argtable_set_addr(at, 5, pl);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
        }

        mm_enc_end(ctx);
        mm_cmd_submit_and_wait(ctx, nullptr);
        const uint32_t* dt = (const uint32_t*)dsp_draft_toks.cpu_ptr;
        const float* dc    = (const float*)dsp_draft_conf.cpu_ptr;
        for (uint32_t s = 0; s < n_active; ++s) {
            for (uint32_t i = 0; i < n_drafts; ++i) {
                out_drafts[s][i] = dt[s * 8u + i + 1u];
                out_confs[s][i]  = dc[s * 8u + i];
            }
        }
        double prop_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        stats.dspark_prop_ms += prop_ms;
        return prop_ms;
    }

    // Convenience single-slot wrapper
    double dspark_propose(uint32_t slot, uint32_t anchor_tok, uint32_t anchor_pos, uint32_t n_drafts,
                          uint32_t* out_drafts, float* out_confs = nullptr) {
        uint32_t tmp_d[MAX_SLOTS][8] = {};
        float tmp_c[MAX_SLOTS][8] = {};
        double ms = dspark_propose_batch(&slot, &anchor_tok, &anchor_pos, 1u, n_drafts, tmp_d, tmp_c);
        for (uint32_t i = 0; i < n_drafts; ++i) {
            out_drafts[i] = tmp_d[0][i];
            if (out_confs) out_confs[i] = tmp_c[0][i];
        }
        return ms;
    }

    // Sampling helper (T=0 greedy, T>0 exact top-p/top-k/temp)
    uint32_t sample_row(uint32_t row_idx, float temperature, float top_p, int top_k,
                        float* out_prob_of_tok = nullptr, uint32_t query_tok = 0) {
        const float* lg = (const float*)logits_buf.cpu_ptr + (size_t)row_idx * VOCAB;
        if (temperature <= 0.0f) {
            uint32_t tok = ((const uint32_t*)argmax_buf.cpu_ptr)[row_idx];
            if (out_prob_of_tok) *out_prob_of_tok = (tok == query_tok) ? 1.0f : 0.0f;
            return tok;
        }
        float inv_t = 1.0f / temperature;
        float mx = -1e30f;
        for (uint32_t i = 0; i < VOCAB; ++i) mx = std::max(mx, lg[i]);
        // Fast filtered top-k/top-p softmax
        std::vector<std::pair<float, uint32_t>> cand;
        cand.reserve(256);
        float thresh = mx - 18.0f * temperature;
        for (uint32_t i = 0; i < VOCAB; ++i) {
            if (lg[i] >= thresh) cand.push_back({lg[i], i});
        }
        std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
        if (top_k > 0 && (int)cand.size() > top_k) cand.resize((size_t)top_k);
        double sum = 0.0;
        std::vector<double> probs(cand.size());
        for (size_t i = 0; i < cand.size(); ++i) {
            probs[i] = std::exp((double)(cand[i].first - mx) * inv_t);
            sum += probs[i];
        }
        double inv_s = 1.0 / sum;
        for (size_t i = 0; i < cand.size(); ++i) probs[i] *= inv_s;
        if (top_p > 0.0f && top_p < 1.0f) {
            double cum = 0.0;
            size_t cut = cand.size();
            for (size_t i = 0; i < cand.size(); ++i) {
                cum += probs[i];
                if (cum >= top_p) { cut = i + 1; break; }
            }
            cand.resize(cut);
            probs.resize(cut);
            double s2 = 0.0;
            for (double p : probs) s2 += p;
            for (double& p : probs) p /= s2;
        }
        if (out_prob_of_tok) {
            float pq = 0.0f;
            for (size_t i = 0; i < cand.size(); ++i) {
                if (cand[i].second == query_tok) { pq = (float)probs[i]; break; }
            }
            *out_prob_of_tok = pq;
        }
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        double r = uni(rng), cum = 0.0;
        for (size_t i = 0; i < cand.size(); ++i) {
            cum += probs[i];
            if (r <= cum) return cand[i].second;
        }
        return cand.back().second;
    }

    // Residual sample from (p - 1_{reject_tok})_+ / (1 - p(reject_tok)) for lossless Leviathan-Chen T>0!
    uint32_t sample_row_excluding(uint32_t row_idx, uint32_t exclude_tok, float temperature, float top_p, int top_k) {
        const float* lg = (const float*)logits_buf.cpu_ptr + (size_t)row_idx * VOCAB;
        float inv_t = 1.0f / temperature;
        float mx = -1e30f;
        for (uint32_t i = 0; i < VOCAB; ++i) mx = std::max(mx, lg[i]);
        std::vector<std::pair<float, uint32_t>> cand;
        cand.reserve(256);
        float thresh = mx - 18.0f * temperature;
        for (uint32_t i = 0; i < VOCAB; ++i) {
            if (lg[i] >= thresh) cand.push_back({lg[i], i});
        }
        std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
        if (top_k > 0 && (int)cand.size() > top_k) cand.resize((size_t)top_k);
        double sum = 0.0;
        std::vector<double> probs(cand.size());
        for (size_t i = 0; i < cand.size(); ++i) {
            probs[i] = std::exp((double)(cand[i].first - mx) * inv_t);
            sum += probs[i];
        }
        for (double& p : probs) p /= sum;
        if (top_p > 0.0f && top_p < 1.0f) {
            double cum = 0.0;
            size_t cut = cand.size();
            for (size_t i = 0; i < cand.size(); ++i) {
                cum += probs[i];
                if (cum >= top_p) { cut = i + 1; break; }
            }
            cand.resize(cut);
            probs.resize(cut);
        }
        double rem = 0.0;
        for (size_t i = 0; i < cand.size(); ++i) {
            if (cand[i].second == exclude_tok) probs[i] = 0.0;
            rem += probs[i];
        }
        if (rem <= 1e-12) return exclude_tok;
        std::uniform_real_distribution<double> uni(0.0, rem);
        double r = uni(rng), cum = 0.0;
        for (size_t i = 0; i < cand.size(); ++i) {
            cum += probs[i];
            if (probs[i] > 0.0 && r <= cum) return cand[i].second;
        }
        return cand.back().second;
    }

    // Prefill prompt tokens into `slot` (starting from current `slot_pos[slot]`), returns first sampled token!
    uint32_t prefill(uint32_t slot, const uint32_t* tokens, uint32_t n_tokens,
                     float temperature = 0.0f, float top_p = 1.0f, int top_k = 0,
                     bool observe_dspark = true, LayerDiag* out_diag = nullptr) {
        if (n_tokens == 0u) return 0u;
        flush_pending_observe();
        uint32_t start = slot_pos[slot];
        uint32_t total_end = start + n_tokens;
        // Only observe the last min(n_tokens, 1024) tokens into DSpark sliding-1023 ctx cache!
        uint32_t dsp_start_idx = (n_tokens > SWA_WIN) ? (n_tokens - SWA_WIN) : 0u;

        std::vector<uint32_t> pos_v(MAX_M), sl_v(MAX_M, slot);
        for (uint32_t off = 0; off < n_tokens; off += MAX_M) {
            uint32_t cnt = std::min(MAX_M, n_tokens - off);
            uint32_t c_start = start + off;
            for (uint32_t i = 0; i < cnt; ++i) pos_v[i] = c_start + i;
            bool is_last = (off + cnt == n_tokens);
            bool need_cap = observe_dspark && weights.dspark.loaded && (off + cnt > dsp_start_idx);
            forward_batch(tokens + off, pos_v.data(), sl_v.data(), cnt, 1u, cnt, slot,
                          cnt >= 16u, c_start, false, need_cap, is_last ? 1u : 0u,
                          is_last ? out_diag : nullptr);
            slot_pos[slot] = c_start + cnt;
            if (need_cap) {
                uint32_t obs_local = (off < dsp_start_idx) ? (dsp_start_idx - off) : 0u;
                dspark_observe(slot, c_start + obs_local, cnt, obs_local, cnt - obs_local);
            }
        }
        return sample_row(0, temperature, top_p, top_k);
    }

    // Pure AR 1-token decode step on `slot`
    uint32_t decode_step_ar(uint32_t slot, uint32_t tok, float temperature = 0.0f, float top_p = 1.0f, int top_k = 0,
                            bool observe_dspark = false, LayerDiag* out_diag = nullptr) {
        flush_pending_observe();
        uint32_t p = slot_pos[slot];
        forward_batch(&tok, &p, &slot, 1u, 1u, 1u, slot, false, p, false,
                      observe_dspark && weights.dspark.loaded, 1u, out_diag);
        slot_pos[slot] = p + 1u;
        if (observe_dspark && weights.dspark.loaded) {
            dspark_observe(slot, p, 1u, 0u, 1u);
        }
        stats.tokens_emitted++;
        return sample_row(0, temperature, top_p, top_k);
    }

    // Concurrent multi-slot AR decode step (`n_active <= MAX_SLOTS`, slots 0..n_active-1!)
    void decode_step_batch(const uint32_t* active_slots, const uint32_t* toks, uint32_t n_active,
                           const float* temps, const float* top_ps, const int* top_ks, uint32_t* out_toks) {
        flush_pending_observe();
        uint32_t pos[MAX_SLOTS];
        for (uint32_t i = 0; i < n_active; ++i) pos[i] = slot_pos[active_slots[i]];
        // Note: ink_short_conv expects contiguous slots starting at base_slot=0 when active_slots = {0..n_active-1}!
        // If active_slots are contiguous 0..n_active-1, run 1 batched call; else loop.
        bool contig = true;
        for (uint32_t i = 0; i < n_active; ++i) if (active_slots[i] != i) contig = false;
        if (contig && n_active > 1u) {
            forward_batch(toks, pos, active_slots, n_active, n_active, 1u, 0u, false, 0u, false, false, 2u);
            for (uint32_t i = 0; i < n_active; ++i) {
                slot_pos[i] = pos[i] + 1u;
                out_toks[i] = sample_row(i, temps[i], top_ps[i], top_ks[i]);
                stats.tokens_emitted++;
            }
        } else {
            for (uint32_t i = 0; i < n_active; ++i) {
                out_toks[i] = decode_step_ar(active_slots[i], toks[i], temps[i], top_ps[i], top_ks[i], false);
            }
        }
    }

    // Speculative DSpark Block-8 cycle on `slot` with Unbiased Martingale Bayes-Optimal Verify Depth Pruner!
    std::vector<uint32_t> decode_step_dspark(uint32_t slot, uint32_t anchor_tok,
                                             float temperature = 0.0f, float top_p = 1.0f, int top_k = 0) {
        if (!weights.dspark.loaded || draft_k <= 0) {
            return {decode_step_ar(slot, anchor_tok, temperature, top_p, top_k, false)};
        }
        uint32_t max_k = (uint32_t)std::clamp(draft_k, 1, 7);
        uint32_t p0 = slot_pos[slot];
        uint32_t drafts[8] = {};
        float confs[8] = {};
        double prop_ms = dspark_propose(slot, anchor_tok, p0, max_k, drafts, confs);
        prop_c1_ms_ema = 0.85f * prop_c1_ms_ema + 0.15f * (float)prop_ms;

        // Unbiased Martingale / Wald's-Identity Bayes-Optimal Verify Depth Pruner:
        // Pick k in [0..max_k] maximizing E[emitted(k)] / (T_verify(k+1) + T_prop) — 100% lossless!
        uint32_t k = max_k;
        float e_acc_chosen = 0.0f;
        if (enable_bayes_pruner) {
            float cal = slot_cal[slot];
            float best_score = 1.0f / (verify_ms_ema[1] + prop_c1_ms_ema);
            uint32_t best_k = 0u;
            float best_e = 0.0f;
            float surv = 1.0f, e_acc = 0.0f;
            for (uint32_t j = 0; j < max_k; ++j) {
                float qj = std::clamp(cal * confs[j], 0.02f, 0.995f);
                surv *= qj;
                e_acc += surv;
                float score = (1.0f + e_acc) / (verify_ms_ema[j + 2u] + prop_c1_ms_ema);
                if (score > best_score) {
                    best_score = score;
                    best_k = j + 1u;
                    best_e = e_acc;
                }
            }
            k = best_k;
            e_acc_chosen = best_e;
        }

        uint32_t B = k + 1u;
        uint32_t toks[8], pos[8], sl[8];
        toks[0] = anchor_tok;
        for (uint32_t i = 0; i < k; ++i) toks[i + 1u] = drafts[i];
        for (uint32_t i = 0; i < B; ++i) { pos[i] = p0 + i; sl[i] = slot; }

        double ver_ms = forward_batch(toks, pos, sl, B, 1u, B, slot, false, p0, true /*save_xp*/,
                                      true /*capture_dspark*/, 2u /*all B logits*/);
        verify_ms_ema[B] = 0.80f * verify_ms_ema[B] + 0.20f * (float)ver_ms;
        slot_pos[slot] = p0 + B;

        std::vector<uint32_t> emitted;
        emitted.reserve(B);
        uint32_t accepted = 0;
        if (temperature <= 0.0f) {
            const uint32_t* am = (const uint32_t*)argmax_buf.cpu_ptr;
            for (uint32_t i = 0; i < k; ++i) {
                if (am[i] == drafts[i]) {
                    emitted.push_back(drafts[i]);
                    accepted++;
                } else {
                    emitted.push_back(am[i]);
                    break;
                }
            }
            if (accepted == k) {
                emitted.push_back(am[k]);
            }
        } else {
            // Exact Leviathan-Chen lossless rejection sampling (Dirac delta q = 1_{drafts[i]}):
            std::uniform_real_distribution<float> uni(0.0f, 1.0f);
            bool rejected = false;
            for (uint32_t i = 0; i < k; ++i) {
                float p_d = 0.0f;
                (void)sample_row(i, temperature, top_p, top_k, &p_d, drafts[i]);
                if (uni(rng) < p_d) {
                    emitted.push_back(drafts[i]);
                    accepted++;
                } else {
                    emitted.push_back(sample_row_excluding(i, drafts[i], temperature, top_p, top_k));
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                emitted.push_back(sample_row(k, temperature, top_p, top_k));
            }
        }

        if (accepted < k) {
            rollback_slot_conv(slot, accepted, k, false);
        }
        // Unbiased Martingale calibration update (zero-mean innovation under calibrated q_j!)
        if (k > 0u) {
            slot_acc_ema[slot] = 0.65f * slot_acc_ema[slot] + 0.35f * ((float)accepted / (float)k);
            float innov = ((float)accepted - e_acc_chosen) / std::max(1.0f, (float)k);
            slot_cal[slot] = std::clamp(slot_cal[slot] + 0.08f * innov, 0.35f, 1.45f);
        }
        // Defer DSpark observe into the START of the next dspark_propose command buffer!
        pending_obs_list[slot] = {true, slot, p0, B, 0u, accepted + 1u};

        stats.draft_proposed += k;
        stats.draft_accepted += accepted;
        stats.spec_cycles++;
        stats.tokens_emitted += emitted.size();
        return emitted;
    }

    // Batched Multi-Stream Speculative DSpark (`n_active = 2..4`) with Multi-Stream Marginal-Cost Bayes-Optimal R* Pruner!
    // 100% lossless for both T=0 (greedy) and T>0 (exact Leviathan-Chen per stream), handles arbitrary active slot subsets!
    void decode_step_dspark_batch(const uint32_t* active_slots, const uint32_t* anchor_toks, uint32_t n_active,
                                  const float* temps, const float* top_ps, const int* top_ks,
                                  uint32_t out_emitted[MAX_SLOTS][8], uint32_t out_counts[MAX_SLOTS]) {
        if (n_active == 0u) return;
        if (!weights.dspark.loaded || draft_k <= 0) {
            uint32_t out1[MAX_SLOTS];
            decode_step_batch(active_slots, anchor_toks, n_active, temps, top_ps, top_ks, out1);
            for (uint32_t r = 0; r < n_active; ++r) { out_emitted[r][0] = out1[r]; out_counts[r] = 1u; }
            return;
        }
        if (n_active == 1u) {
            auto v = decode_step_dspark(active_slots[0], anchor_toks[0], temps[0], top_ps[0], top_ks[0]);
            out_counts[0] = (uint32_t)v.size();
            for (size_t i = 0; i < v.size(); ++i) out_emitted[0][i] = v[i];
            return;
        }

        uint32_t max_k = (uint32_t)std::clamp(draft_k, 1, 7);
        uint32_t p0[MAX_SLOTS] = {};
        for (uint32_t r = 0; r < n_active; ++r) p0[r] = slot_pos[active_slots[r]];

        uint32_t drafts[MAX_SLOTS][8] = {};
        float confs[MAX_SLOTS][8] = {};
        double prop_ms = dspark_propose_batch(active_slots, anchor_toks, p0, n_active, max_k, drafts, confs);
        prop_batch_ms_ema = 0.85f * prop_batch_ms_ema + 0.15f * (float)prop_ms;

        // Multi-Stream Marginal-Cost Bayes-Optimal R* Pruner (Exact Concavity Theorem!):
        // Greedily allocate extra draft tokens to whichever stream has highest cumulative survival prob cum_p[r][k_r]!
        float cum_p[MAX_SLOTS][8] = {};
        for (uint32_t r = 0; r < n_active; ++r) {
            float cal = slot_cal[active_slots[r]];
            float surv = 1.0f;
            for (uint32_t j = 0; j < max_k; ++j) {
                float qj = std::clamp(cal * confs[r][j], 0.02f, 0.995f);
                surv *= qj;
                cum_p[r][j] = surv;
            }
        }
        uint32_t kr[MAX_SLOTS] = {};
        float e_acc_r[MAX_SLOTS] = {};
        uint32_t M_tot = n_active;
        float E_tot = (float)n_active;
        const uint32_t MAX_BATCH_VERIFY_M = 32u;
        auto pred_ms = [&](uint32_t m) -> float {
            return batch_base_ms_ema + batch_per_tok_ms_ema * (float)m + prop_batch_ms_ema;
        };
        while (M_tot < MAX_BATCH_VERIFY_M) {
            int best_r = -1;
            float best_gain = -1.0f;
            for (uint32_t r = 0; r < n_active; ++r) {
                if (kr[r] < max_k && cum_p[r][kr[r]] > best_gain) {
                    best_gain = cum_p[r][kr[r]];
                    best_r = (int)r;
                }
            }
            if (best_r < 0) break;
            float cur_tps = E_tot / pred_ms(M_tot);
            float nxt_tps = (E_tot + best_gain) / pred_ms(M_tot + 1u);
            if (nxt_tps > cur_tps) {
                e_acc_r[best_r] += best_gain;
                kr[best_r]++;
                M_tot++;
                E_tot += best_gain;
            } else {
                break;
            }
        }

        // Pack variable per-slot rows into contiguous [0 .. M_tot-1] batch!
        VarSlotLayout vlay{};
        vlay.enabled = true;
        uint32_t toks[32], pos[32], sl[32];
        uint32_t cur = 0u;
        for (uint32_t r = 0; r < n_active; ++r) {
            uint32_t s = active_slots[r];
            uint32_t B_r = kr[r] + 1u;
            vlay.off[r] = cur;
            vlay.cnt[r] = B_r;
            vlay.id[r]  = s;
            toks[cur] = anchor_toks[r];
            pos[cur]  = p0[r];
            sl[cur]   = s;
            for (uint32_t i = 0; i < kr[r]; ++i) {
                toks[cur + 1u + i] = drafts[r][i];
                pos[cur + 1u + i]  = p0[r] + 1u + i;
                sl[cur + 1u + i]   = s;
            }
            cur += B_r;
        }

        double ver_ms = forward_batch(toks, pos, sl, M_tot, n_active, 0u, 0u, false, 0u,
                                      true /*save_xp*/, true /*capture_dspark*/, 2u /*all M_tot logits*/,
                                      nullptr, &vlay);
        // Online linear latency update for batch_per_tok_ms_ema (tracks actual M_tot verify latency!)
        float pred_ver = batch_base_ms_ema + batch_per_tok_ms_ema * (float)M_tot;
        float err_ms = (float)ver_ms - pred_ver;
        batch_base_ms_ema = std::clamp(batch_base_ms_ema + 0.04f * err_ms, 18.0f, 50.0f);
        batch_per_tok_ms_ema = std::clamp(batch_per_tok_ms_ema + 0.008f * err_ms, 1.5f, 8.0f);

        // Verify each stream independently (greedy or exact Leviathan-Chen) + rollback rejected slots!
        const uint32_t* am = (const uint32_t*)argmax_buf.cpu_ptr;
        std::uniform_real_distribution<float> uni(0.0f, 1.0f);
        for (uint32_t r = 0; r < n_active; ++r) {
            uint32_t s = active_slots[r];
            uint32_t k = kr[r];
            uint32_t B_r = k + 1u;
            uint32_t off = vlay.off[r];
            slot_pos[s] = p0[r] + B_r;

            uint32_t accepted = 0u;
            uint32_t n_emit = 0u;
            if (temps[r] <= 0.0f) {
                for (uint32_t i = 0; i < k; ++i) {
                    if (am[off + i] == drafts[r][i]) {
                        out_emitted[r][n_emit++] = drafts[r][i];
                        accepted++;
                    } else {
                        out_emitted[r][n_emit++] = am[off + i];
                        break;
                    }
                }
                if (accepted == k) out_emitted[r][n_emit++] = am[off + k];
            } else {
                bool rejected = false;
                for (uint32_t i = 0; i < k; ++i) {
                    float p_d = 0.0f;
                    (void)sample_row(off + i, temps[r], top_ps[r], top_ks[r], &p_d, drafts[r][i]);
                    if (uni(rng) < p_d) {
                        out_emitted[r][n_emit++] = drafts[r][i];
                        accepted++;
                    } else {
                        out_emitted[r][n_emit++] = sample_row_excluding(off + i, drafts[r][i], temps[r], top_ps[r], top_ks[r]);
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) out_emitted[r][n_emit++] = sample_row(off + k, temps[r], top_ps[r], top_ks[r]);
            }
            out_counts[r] = n_emit;

            if (accepted < k) {
                rollback_slot_conv(s, accepted, k, true /*var_xp*/);
            }
            if (k > 0u) {
                slot_acc_ema[s] = 0.65f * slot_acc_ema[s] + 0.35f * ((float)accepted / (float)k);
                float innov = ((float)accepted - e_acc_r[r]) / std::max(1.0f, (float)k);
                slot_cal[s] = std::clamp(slot_cal[s] + 0.08f * innov, 0.35f, 1.45f);
            }
            pending_obs_list[s] = {true, s, p0[r], M_tot, off, accepted + 1u};

            stats.draft_proposed += k;
            stats.draft_accepted += accepted;
            stats.tokens_emitted += n_emit;
        }
        stats.spec_cycles++;
    }

    // Debug: run 1 layer at a time for M tokens and pinpoint the EXACT layer & substep where NaN first appears!
    void debug_nan_trace(const uint32_t* toks, uint32_t M) {
        reset_slot(0);
        std::vector<uint32_t> pos(M), sl(M, 0);
        for (uint32_t i = 0; i < M; ++i) pos[i] = i;
        std::memcpy(tok_ids_buf.cpu_ptr, toks, M * 4u);
        std::memcpy(row_pos_buf.cpu_ptr, pos.data(), M * 4u);
        std::memcpy(row_slot_buf.cpu_ptr, sl.data(), M * 4u);

        auto count_nan_bf16 = [&](const ergo::Slice& s, uint32_t n_elem, uint32_t& first_idx) -> uint32_t {
            const uint16_t* p = (const uint16_t*)s.cpu_ptr;
            uint32_t cnt = 0; first_idx = 0xFFFFFFFFu;
            for (uint32_t i = 0; i < n_elem; ++i) {
                float v = bf16_to_f32(p[i]);
                if (!std::isfinite(v)) { if (cnt == 0) first_idx = i; cnt++; }
            }
            return cnt;
        };
        auto count_nan_f32 = [&](const ergo::Slice& s, uint32_t n_elem, uint32_t& first_idx) -> uint32_t {
            const float* p = (const float*)s.cpu_ptr;
            uint32_t cnt = 0; first_idx = 0xFFFFFFFFu;
            for (uint32_t i = 0; i < n_elem; ++i) {
                if (!std::isfinite(p[i])) { if (cnt == 0) first_idx = i; cnt++; }
            }
            return cnt;
        };

        mm_cmd_begin(ctx); mm_enc_begin(ctx);
        InkEmbedParams ep{M, H};
        uint64_t pa = mm_push_constants(ctx, &ep, sizeof(ep));
        mm_enc_set_pipeline(ctx, p_embed_norm);
        mm_argtable_set_addr(at, 0, tok_ids_buf.gpu_addr); mm_argtable_set_addr(at, 1, weights.embed.gpu_addr);
        mm_argtable_set_addr(at, 2, weights.embed_norm.gpu_addr); mm_argtable_set_addr(at, 3, h_buf.gpu_addr);
        mm_argtable_set_addr(at, 4, pa); mm_enc_set_argtable(ctx, at);
        mm_enc_dispatch_tg(ctx, M, 1, 1, 256, 1, 1);
        mm_enc_end(ctx); mm_cmd_submit_and_wait(ctx, nullptr);

        for (uint32_t l = 0; l < N_LAYERS; ++l) {
            mm_cmd_begin(ctx); mm_enc_begin(ctx);
            encode_layer(l, M, 1u, M, 0u, true, 0u, false, false, false, M - 1u);
            mm_enc_end(ctx); mm_cmd_submit_and_wait(ctx, nullptr);
            uint32_t fi = 0;
            uint32_t nb = count_nan_bf16(h_buf, M * H, fi);
            if (nb > 0) {
                uint32_t f_in = 0, f_ao = 0, f_oo = 0, f_rb = 0, f_nq = 0, f_rl = 0, f_md = 0, f_mf = 0;
                uint32_t n_in = count_nan_bf16(in_proj_out, M * (weights.layers[l].is_global ? 13104u : 15152u), f_in);
                uint32_t n_ao = count_nan_bf16(attn_out, M * 6144u, f_ao);
                uint32_t n_oo = count_nan_bf16(o_out, M * H, f_oo);
                uint32_t n_rb = count_nan_f32(res_buf, M * H, f_rb);
                uint32_t n_nq = count_nan_bf16(norm_q, M * H, f_nq);
                uint32_t n_rl = count_nan_f32(router_logits, M * N_EXPERTS, f_rl);
                uint32_t n_md = count_nan_bf16(moe_down, M * TOP_K * H, f_md);
                uint32_t n_mf = count_nan_f32(moe_out_f32, M * H, f_mf);
                printf("[NAN-TRACE M=%u] FIRST NON-FINITE AT L%u (%s, %s): h_buf=%u(row=%u,col=%u) | in_proj=%u attn_out=%u o_out=%u res_buf=%u mlp_nq=%u rtr=%u moe_down=%u(r=%u) moe_f32=%u\n",
                       M, l, weights.layers[l].is_global ? "GLOBAL" : "LOCAL", weights.layers[l].is_mxfp8 ? "MXFP8" : "NVFP4",
                       nb, fi / H, fi % H, n_in, n_ao, n_oo, n_rb, n_nq, n_rl, n_md, f_md / H, n_mf);
                return;
            }
        }
        printf("[NAN-TRACE M=%u] ALL 48 LAYERS 100%% FINITE!\n", M);
    }

    // Microsecond GPU profile of every major kernel at B=1 and B=8 (using MMCommitTiming GPU timestamps!)
    void profile_breakdown() {
        auto time_gpu = [&](int iters, auto&& fn) -> double {
            // Warmup 2 iters
            for (int w = 0; w < 2; ++w) {
                mm_cmd_begin(ctx); mm_enc_begin(ctx); fn(); mm_enc_end(ctx);
                mm_cmd_submit_and_wait(ctx, nullptr);
            }
            double sum_ms = 0.0;
            for (int it = 0; it < iters; ++it) {
                MMCommitTiming tm{};
                mm_cmd_begin(ctx); mm_enc_begin(ctx); fn(); mm_enc_end(ctx);
                mm_cmd_submit_and_wait(ctx, &tm);
                sum_ms += (double)(tm.gpu_end_ns - tm.gpu_start_ns) * 1e-6;
            }
            return sum_ms / iters;
        };

        // Ensure router_ids & buckets are valid for B=1 and B=8
        const auto& l0 = weights.layers[0];
        const auto& l40 = weights.layers[40];
        uint32_t ids_host[64];
        for (int i = 0; i < 64; ++i) ids_host[i] = (uint32_t)((i * 7) % N_EXPERTS);
        // Simulate ~45 unique experts across 8 tokens (realistic temporal locality)
        for (int t = 0; t < 8; ++t) for (int k = 0; k < 8; ++k) ids_host[t * 8 + k] = (uint32_t)((k * 13 + (t / 2) * 11) % N_EXPERTS);
        std::memcpy(router_ids.cpu_ptr, ids_host, sizeof(ids_host));

        printf("\n=== SILICON KERNEL PROFILE (M5 Ultra GPU timestamps) ===\n");
        for (uint32_t B : {1u, 8u}) {
            if (B > 1u) {
                InkBucketParams bp{B * TOP_K, N_EXPERTS, (INTER + 3u) >> 2, (H + 7u) >> 3};
                mm_cmd_begin(ctx); mm_enc_begin(ctx);
                uint64_t pb = mm_push_constants(ctx, &bp, sizeof(bp));
                mm_enc_set_pipeline(ctx, p_buckets);
                mm_argtable_set_addr(at, 0, router_ids.gpu_addr);
                mm_argtable_set_addr(at, 1, moe_offsets.gpu_addr);
                mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr);
                mm_argtable_set_addr(at, 3, ind_gu.gpu_addr);
                mm_argtable_set_addr(at, 4, ind_down.gpu_addr);
                mm_argtable_set_addr(at, 5, pb);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
                mm_enc_end(ctx); mm_cmd_submit_and_wait(ctx, nullptr);
            }
            double t_in   = time_gpu(5, [&]{ encode_bf16_linear(norm_q.gpu_addr, l0.in_proj.gpu_addr, in_proj_out.gpu_addr, B, 15152u, H); });
            double t_o    = time_gpu(5, [&]{ encode_bf16_linear(attn_out.gpu_addr, l0.o_proj.gpu_addr, o_out.gpu_addr, B, H, 6144u); });
            double t_rtr  = time_gpu(5, [&]{
                InkGemmParams gp{B, N_EXPERTS, H, 2u};
                uint64_t pg = mm_push_constants(ctx, &gp, sizeof(gp));
                mm_argtable_set_addr(at, 0, norm_q.gpu_addr);
                mm_argtable_set_addr(at, 1, l0.router_w.gpu_addr);
                mm_argtable_set_addr(at, 2, router_logits.gpu_addr);
                mm_argtable_set_addr(at, 3, pg);
                mm_enc_set_argtable(ctx, at);
                if (B <= 4u) { mm_enc_set_pipeline(ctx, p_gemv_bf16_to_f32); mm_enc_dispatch_tg(ctx, (N_EXPERTS + 7u) >> 3, 1, 1, 64, 1, 1); }
                else         { mm_enc_set_pipeline(ctx, p_unembed_nax); mm_enc_dispatch_tg(ctx, (N_EXPERTS + 63u) >> 6, (B + 15u) >> 4, 1, 128, 1, 1); }
            });
            InkMoeParams mp_gu{B, INTER, H, TOP_K}, mp_dn{B, H, INTER, TOP_K};
            double t_nv_gu = time_gpu(5, [&]{
                uint64_t p = mm_push_constants(ctx, &mp_gu, sizeof(mp_gu));
                if (B == 1u) {
                    mm_enc_set_pipeline(ctx, p_moe_gu_nv_b1);
                    mm_argtable_set_addr(at, 0, norm_q.gpu_addr); mm_argtable_set_addr(at, 1, router_ids.gpu_addr);
                    mm_argtable_set_addr(at, 2, l0.w13_w.gpu_addr); mm_argtable_set_addr(at, 3, l0.w13_s.gpu_addr);
                    mm_argtable_set_addr(at, 4, l0.phi13.gpu_addr); mm_argtable_set_addr(at, 5, moe_mid.gpu_addr);
                    mm_argtable_set_addr(at, 6, p); mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, (INTER + 3u) >> 2, TOP_K, 1, 128, 1, 1);
                } else {
                    mm_enc_set_pipeline(ctx, p_moe_gu_nv_grp);
                    mm_argtable_set_addr(at, 0, norm_q.gpu_addr); mm_argtable_set_addr(at, 1, moe_offsets.gpu_addr);
                    mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, l0.w13_w.gpu_addr);
                    mm_argtable_set_addr(at, 4, l0.w13_s.gpu_addr); mm_argtable_set_addr(at, 5, l0.phi13.gpu_addr);
                    mm_argtable_set_addr(at, 6, moe_mid.gpu_addr); mm_argtable_set_addr(at, 7, p);
                    mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg_indirect(ctx, ind_gu.gpu_addr, 64, 1, 1);
                }
            });
            double t_nv_dn = time_gpu(5, [&]{
                uint64_t p = mm_push_constants(ctx, &mp_dn, sizeof(mp_dn));
                if (B == 1u) {
                    mm_enc_set_pipeline(ctx, p_moe_dn_nv_b1);
                    mm_argtable_set_addr(at, 0, moe_mid.gpu_addr); mm_argtable_set_addr(at, 1, router_ids.gpu_addr);
                    mm_argtable_set_addr(at, 2, l0.w2_w.gpu_addr); mm_argtable_set_addr(at, 3, l0.w2_s.gpu_addr);
                    mm_argtable_set_addr(at, 4, l0.phi2.gpu_addr); mm_argtable_set_addr(at, 5, moe_down.gpu_addr);
                    mm_argtable_set_addr(at, 6, p); mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, (H + 7u) >> 3, TOP_K, 1, 64, 1, 1);
                } else {
                    mm_enc_set_pipeline(ctx, p_moe_dn_nv_grp);
                    mm_argtable_set_addr(at, 0, moe_mid.gpu_addr); mm_argtable_set_addr(at, 1, moe_offsets.gpu_addr);
                    mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, l0.w2_w.gpu_addr);
                    mm_argtable_set_addr(at, 4, l0.w2_s.gpu_addr); mm_argtable_set_addr(at, 5, l0.phi2.gpu_addr);
                    mm_argtable_set_addr(at, 6, moe_down.gpu_addr); mm_argtable_set_addr(at, 7, p);
                    mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg_indirect(ctx, ind_down.gpu_addr, 64, 1, 1);
                }
            });
            double t_mx_gu = time_gpu(5, [&]{
                uint64_t p = mm_push_constants(ctx, &mp_gu, sizeof(mp_gu));
                if (B == 1u) {
                    mm_enc_set_pipeline(ctx, p_moe_gu_mx_b1);
                    mm_argtable_set_addr(at, 0, norm_q.gpu_addr); mm_argtable_set_addr(at, 1, router_ids.gpu_addr);
                    mm_argtable_set_addr(at, 2, l40.w13_w.gpu_addr); mm_argtable_set_addr(at, 3, l40.w13_s.gpu_addr);
                    mm_argtable_set_addr(at, 4, moe_mid.gpu_addr); mm_argtable_set_addr(at, 5, p);
                    mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, (INTER + 3u) >> 2, TOP_K, 1, 128, 1, 1);
                } else {
                    mm_enc_set_pipeline(ctx, p_moe_gu_mx_grp);
                    mm_argtable_set_addr(at, 0, norm_q.gpu_addr); mm_argtable_set_addr(at, 1, moe_offsets.gpu_addr);
                    mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, l40.w13_w.gpu_addr);
                    mm_argtable_set_addr(at, 4, l40.w13_s.gpu_addr); mm_argtable_set_addr(at, 5, moe_mid.gpu_addr);
                    mm_argtable_set_addr(at, 6, p); mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg_indirect(ctx, ind_gu.gpu_addr, 64, 1, 1);
                }
            });
            double t_mx_dn = time_gpu(5, [&]{
                uint64_t p = mm_push_constants(ctx, &mp_dn, sizeof(mp_dn));
                if (B == 1u) {
                    mm_enc_set_pipeline(ctx, p_moe_dn_mx_b1);
                    mm_argtable_set_addr(at, 0, moe_mid.gpu_addr); mm_argtable_set_addr(at, 1, router_ids.gpu_addr);
                    mm_argtable_set_addr(at, 2, l40.w2_w.gpu_addr); mm_argtable_set_addr(at, 3, l40.w2_s.gpu_addr);
                    mm_argtable_set_addr(at, 4, moe_down.gpu_addr); mm_argtable_set_addr(at, 5, p);
                    mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, (H + 7u) >> 3, TOP_K, 1, 64, 1, 1);
                } else {
                    mm_enc_set_pipeline(ctx, p_moe_dn_mx_grp);
                    mm_argtable_set_addr(at, 0, moe_mid.gpu_addr); mm_argtable_set_addr(at, 1, moe_offsets.gpu_addr);
                    mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, l40.w2_w.gpu_addr);
                    mm_argtable_set_addr(at, 4, l40.w2_s.gpu_addr); mm_argtable_set_addr(at, 5, moe_down.gpu_addr);
                    mm_argtable_set_addr(at, 6, p); mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg_indirect(ctx, ind_down.gpu_addr, 64, 1, 1);
                }
            });
            double t_unemb = time_gpu(5, [&]{
                InkGemmParams gp{B, VOCAB, H, 1u};
                uint64_t pg = mm_push_constants(ctx, &gp, sizeof(gp));
                mm_argtable_set_addr(at, 0, norm_q.gpu_addr); mm_argtable_set_addr(at, 1, weights.unembed.gpu_addr);
                mm_argtable_set_addr(at, 2, logits_buf.gpu_addr); mm_argtable_set_addr(at, 3, pg);
                mm_enc_set_argtable(ctx, at);
                mm_enc_set_pipeline(ctx, p_unembed_nax); mm_enc_dispatch_tg(ctx, (VOCAB + 63u) >> 6, (B + 15u) >> 4, 1, 128, 1, 1);
            });
            double t_ar = time_gpu(5, [&]{
                InkARParams arp{B, 4u, B, 1u, H, 99u, 0u, 0u};
                uint64_t pa = mm_push_constants(ctx, &arp, sizeof(arp));
                mm_enc_set_pipeline(ctx, p_attn_res_mix_norm);
                mm_argtable_set_addr(at, 0, blocks_buf.gpu_addr); mm_argtable_set_addr(at, 1, h_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, l0.mlp_query.gpu_addr); mm_argtable_set_addr(at, 3, l0.mlp_norm.gpu_addr);
                mm_argtable_set_addr(at, 4, l0.mlp_norm.gpu_addr); mm_argtable_set_addr(at, 5, l0.mlp_norm.gpu_addr);
                mm_argtable_set_addr(at, 6, norm_q.gpu_addr); mm_argtable_set_addr(at, 7, norm_k.gpu_addr);
                mm_argtable_set_addr(at, 8, norm_v.gpu_addr); mm_argtable_set_addr(at, 9, pa);
                mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, B, 1, 1, 256, 1, 1);
            });
            double t_attn = time_gpu(5, [&]{
                uint32_t ps[8] = {127,128,129,130,131,132,133,134}, sl[8] = {0,0,0,0,0,0,0,0};
                std::memcpy(row_pos_buf.cpu_ptr, ps, 32); std::memcpy(row_slot_buf.cpu_ptr, sl, 32);
                InkAttnParams ap{B, 15152u, 8960u, 15104u, SWA_RING, SWA_WIN, 1u, HKV * SWA_RING * HD};
                uint64_t pa = mm_push_constants(ctx, &ap, sizeof(ap));
                mm_enc_set_pipeline(ctx, p_attn_decode_gqa6);
                mm_argtable_set_addr(at, 0, q_buf.gpu_addr); mm_argtable_set_addr(at, 1, r_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, l0.rel_proj.gpu_addr); mm_argtable_set_addr(at, 3, k_cache[0].gpu_addr);
                mm_argtable_set_addr(at, 4, v_cache[0].gpu_addr); mm_argtable_set_addr(at, 5, in_proj_out.gpu_addr);
                mm_argtable_set_addr(at, 6, row_pos_buf.gpu_addr); mm_argtable_set_addr(at, 7, row_slot_buf.gpu_addr);
                mm_argtable_set_addr(at, 8, attn_out.gpu_addr); mm_argtable_set_addr(at, 9, part_o.gpu_addr);
                mm_argtable_set_addr(at, 10, part_ml.gpu_addr); mm_argtable_set_addr(at, 11, pa);
                mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, B * 8u, 1, 1, 192, 1, 1);
            });
            uint32_t n_act = (B == 1u) ? 8u : ((const uint32_t*)ind_gu.cpu_ptr)[1];
            double proj_tot = 48.0 * (t_in + t_o + t_rtr + 2.0 * t_ar + t_attn) + 40.0 * (t_nv_gu + t_nv_dn) + 8.0 * (t_mx_gu + t_mx_dn) + t_unemb;
            printf("[B=%u act=%u] in=%.3f o=%.3f rtr=%.3f ar=%.3f attn=%.3f | nv=%.3f+%.3f | mx=%.3f+%.3f | unemb=%.3f | sum=%.2fms\n",
                   B, n_act, t_in, t_o, t_rtr, t_ar, t_attn, t_nv_gu, t_nv_dn, t_mx_gu, t_mx_dn, t_unemb, proj_tot);
        }
        // DSpark breakdown
        if (weights.dspark.loaded) {
            const auto& dl0 = weights.dspark.layers[0];
            double t_dqkv = time_gpu(5, [&]{ encode_bf16_linear(dsp_norm.gpu_addr, dl0.qkv_blk.gpu_addr, dsp_qkv_raw.gpu_addr, 8u, 8192u, H); });
            double t_do   = time_gpu(5, [&]{ encode_bf16_linear(dsp_attn_out.gpu_addr, dl0.o_proj.gpu_addr, dsp_delta.gpu_addr, 8u, H, 6144u); });
            double t_dgu  = time_gpu(5, [&]{ encode_bf16_linear(dsp_norm.gpu_addr, dl0.gate_proj.gpu_addr, dsp_gate.gpu_addr, 8u, DSP_INTER, H); });
            double t_ddn  = time_gpu(5, [&]{ encode_bf16_linear(dsp_swiglu.gpu_addr, dl0.down_proj.gpu_addr, dsp_delta.gpu_addr, 8u, H, DSP_INTER); });
            double t_q4h  = time_gpu(5, [&]{
                InkQ4Params qp{7u, VOCAB, H, 0};
                uint64_t pq = mm_push_constants(ctx, &qp, sizeof(qp));
                mm_enc_set_pipeline(ctx, p_gemm_q4_nax);
                mm_argtable_set_addr(at, 0, dsp_norm.gpu_addr); mm_argtable_set_addr(at, 1, weights.dspark.q4_unembed_w.gpu_addr);
                mm_argtable_set_addr(at, 2, weights.dspark.q4_unembed_s.gpu_addr); mm_argtable_set_addr(at, 3, weights.dspark.q4_unembed_b.gpu_addr);
                mm_argtable_set_addr(at, 4, dsp_base_logits.gpu_addr); mm_argtable_set_addr(at, 5, pq);
                mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, (VOCAB + 63u) >> 6, 1, 1, 128, 1, 1);
            });
            double t_mk   = time_gpu(5, [&]{
                uint32_t ng = (VOCAB + 255u) / 256u;
                InkMarkovLogitsParams lp{VOCAB, 0u, ng, 0u};
                uint64_t pl = mm_push_constants(ctx, &lp, sizeof(lp));
                mm_enc_set_pipeline(ctx, p_dsp_mk_logits_q8);
                mm_argtable_set_addr(at, 0, dsp_base_logits.gpu_addr); mm_argtable_set_addr(at, 1, weights.dspark.fold_w_q8.gpu_addr);
                mm_argtable_set_addr(at, 2, weights.dspark.fold_w_sc.gpu_addr); mm_argtable_set_addr(at, 3, weights.dspark.fold_b.gpu_addr);
                mm_argtable_set_addr(at, 4, dsp_latent.gpu_addr); mm_argtable_set_addr(at, 5, dsp_grp_val.gpu_addr);
                mm_argtable_set_addr(at, 6, dsp_grp_idx.gpu_addr); mm_argtable_set_addr(at, 7, dsp_grp_sum.gpu_addr);
                mm_argtable_set_addr(at, 8, pl);
                mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, ng, 1, 1, 256, 1, 1);
            });
            printf("[DSpark B=8] 1L: qkv=%.3f o=%.3f gate=%.3f(x2) down=%.3f -> 5L=%.2fms | q4_head=%.3fms | mk_logits=%.3fms(x7=%.2fms)\n",
                   t_dqkv, t_do, t_dgu, t_ddn, 5.0 * (t_dqkv + t_do + 2.0 * t_dgu + t_ddn), t_q4h, t_mk, 7.0 * t_mk);
        }
        // Prefill M=2048 per-stage breakdown!
        {
            const uint32_t PM = 2048u;
            std::vector<uint32_t> rids(PM * TOP_K);
            for (uint32_t i = 0; i < PM * TOP_K; ++i) rids[i] = (i * 13u + (i / 8u) * 7u) % N_EXPERTS;
            std::memcpy(router_ids.cpu_ptr, rids.data(), rids.size() * 4u);
            InkNaxBucketParams nbp{PM * TOP_K, (2u * INTER + 63u) >> 6, (H + 63u) >> 6, 0u};
            mm_cmd_begin(ctx); mm_enc_begin(ctx);
            uint64_t pnb = mm_push_constants(ctx, &nbp, sizeof(nbp));
            mm_enc_set_pipeline(ctx, p_nax_tiles);
            mm_argtable_set_addr(at, 0, router_ids.gpu_addr); mm_argtable_set_addr(at, 1, moe_sorted.gpu_addr);
            mm_argtable_set_addr(at, 2, nax_tiles_buf.gpu_addr); mm_argtable_set_addr(at, 3, ind_gu.gpu_addr);
            mm_argtable_set_addr(at, 4, ind_down.gpu_addr); mm_argtable_set_addr(at, 5, pnb);
            mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
            mm_enc_end(ctx); mm_cmd_submit_and_wait(ctx, nullptr);

            double p_in = time_gpu(2, [&]{ encode_bf16_linear(norm_q.gpu_addr, l0.in_proj.gpu_addr, in_proj_out.gpu_addr, PM, 15152u, H); });
            double p_o  = time_gpu(2, [&]{ encode_bf16_linear(attn_out.gpu_addr, l0.o_proj.gpu_addr, o_out.gpu_addr, PM, H, 6144u); });
            double p_fl = time_gpu(2, [&]{
                InkFlashParams fp{PM, 0u, 15152u, 8960u, 15104u, SWA_RING, SWA_WIN, 0u};
                uint64_t pa = mm_push_constants(ctx, &fp, sizeof(fp));
                mm_enc_set_pipeline(ctx, p_attn_prefill_flash);
                mm_argtable_set_addr(at, 0, q_buf.gpu_addr); mm_argtable_set_addr(at, 1, r_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, l0.rel_proj.gpu_addr); mm_argtable_set_addr(at, 3, k_cache[0].gpu_addr);
                mm_argtable_set_addr(at, 4, v_cache[0].gpu_addr); mm_argtable_set_addr(at, 5, in_proj_out.gpu_addr);
                mm_argtable_set_addr(at, 6, attn_out.gpu_addr); mm_argtable_set_addr(at, 7, pa);
                mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, (PM + 31u) / 32u, HQ, 1, 128, 1, 1);
            });
            InkMoeParams mp_gu{PM, INTER, H, TOP_K}, mp_dn{PM, H, INTER, TOP_K};
            double p_nv_gu = time_gpu(2, [&]{
                uint64_t p = mm_push_constants(ctx, &mp_gu, sizeof(mp_gu));
                mm_enc_set_pipeline(ctx, p_moe_gu_nv_nax);
                mm_argtable_set_addr(at, 0, moe_down.gpu_addr); mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, l0.w13_w.gpu_addr);
                mm_argtable_set_addr(at, 4, l0.w13_s.gpu_addr); mm_argtable_set_addr(at, 5, l0.phi13.gpu_addr);
                mm_argtable_set_addr(at, 6, moe_mid.gpu_addr); mm_argtable_set_addr(at, 7, p);
                mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg_indirect(ctx, ind_gu.gpu_addr, 128, 1, 1);
            });
            double p_nv_dn = time_gpu(2, [&]{
                uint64_t p = mm_push_constants(ctx, &mp_dn, sizeof(mp_dn));
                mm_enc_set_pipeline(ctx, p_moe_dn_nv_nax);
                mm_argtable_set_addr(at, 0, moe_mid.gpu_addr); mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, l0.w2_w.gpu_addr);
                mm_argtable_set_addr(at, 4, l0.w2_s.gpu_addr); mm_argtable_set_addr(at, 5, l0.phi2.gpu_addr);
                mm_argtable_set_addr(at, 6, moe_down.gpu_addr); mm_argtable_set_addr(at, 7, p);
                mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg_indirect(ctx, ind_down.gpu_addr, 128, 1, 1);
            });
            double p_mx_gu = time_gpu(2, [&]{
                uint64_t p = mm_push_constants(ctx, &mp_gu, sizeof(mp_gu));
                mm_enc_set_pipeline(ctx, p_moe_gu_mx_nax);
                mm_argtable_set_addr(at, 0, moe_down.gpu_addr); mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, l40.w13_w.gpu_addr);
                mm_argtable_set_addr(at, 4, l40.w13_s.gpu_addr); mm_argtable_set_addr(at, 5, moe_mid.gpu_addr);
                mm_argtable_set_addr(at, 6, p);
                mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg_indirect(ctx, ind_gu.gpu_addr, 128, 1, 1);
            });
            double p_mx_dn = time_gpu(2, [&]{
                uint64_t p = mm_push_constants(ctx, &mp_dn, sizeof(mp_dn));
                mm_enc_set_pipeline(ctx, p_moe_dn_mx_nax);
                mm_argtable_set_addr(at, 0, moe_mid.gpu_addr); mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, l40.w2_w.gpu_addr);
                mm_argtable_set_addr(at, 4, l40.w2_s.gpu_addr); mm_argtable_set_addr(at, 5, moe_down.gpu_addr);
                mm_argtable_set_addr(at, 6, p);
                mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg_indirect(ctx, ind_down.gpu_addr, 128, 1, 1);
            });
            double p_comb = time_gpu(2, [&]{
                InkConvParams cp = make_conv_params(PM, PM, H, H, 0u, 0u, 1u, nullptr);
                uint64_t pa = mm_push_constants(ctx, &cp, sizeof(cp));
                mm_enc_set_pipeline(ctx, p_moe_combine_sconv);
                mm_argtable_set_addr(at, 0, moe_down.gpu_addr); mm_argtable_set_addr(at, 1, router_w.gpu_addr);
                mm_argtable_set_addr(at, 2, l0.mlp_sconv.gpu_addr); mm_argtable_set_addr(at, 3, mlp_conv_st[0].gpu_addr);
                mm_argtable_set_addr(at, 4, res_buf.gpu_addr); mm_argtable_set_addr(at, 5, h_buf.gpu_addr);
                mm_argtable_set_addr(at, 6, xp_mlp[0].gpu_addr); mm_argtable_set_addr(at, 7, pa);
                mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, (H + 63u) / 64u, 1, 1, 64, 1, 1);
            });
            printf("[Prefill M=2048] in=%.2f o=%.2f flash=%.2f comb=%.2f | nv=%.2f+%.2f | mx=%.2f+%.2f | 48L=%.0fms (%.0f tok/s)\n",
                   p_in, p_o, p_fl, p_comb, p_nv_gu, p_nv_dn, p_mx_gu, p_mx_dn,
                   48.0 * (p_in + p_o + p_fl + p_comb) + 40.0 * (p_nv_gu + p_nv_dn) + 8.0 * (p_mx_gu + p_mx_dn),
                   2048000.0 / (48.0 * (p_in + p_o + p_fl + p_comb) + 40.0 * (p_nv_gu + p_nv_dn) + 8.0 * (p_mx_gu + p_mx_dn)));
        }
        printf("=========================================================\n");
    }

    // Helper: read top-5 logits from row 0 of logits_buf
    void get_top5(uint32_t row_idx, uint32_t out_ids[5], float out_vals[5]) const {
        const float* lg = (const float*)logits_buf.cpu_ptr + (size_t)row_idx * VOCAB;
        for (int k = 0; k < 5; ++k) { out_ids[k] = 0; out_vals[k] = -1e30f; }
        for (uint32_t i = 0; i < VOCAB; ++i) {
            float v = lg[i];
            if (v > out_vals[4]) {
                int pos = 4;
                while (pos > 0 && v > out_vals[pos - 1]) {
                    out_vals[pos] = out_vals[pos - 1];
                    out_ids[pos]  = out_ids[pos - 1];
                    --pos;
                }
                out_vals[pos] = v;
                out_ids[pos]  = i;
            }
        }
    }
};

} // namespace ink2
