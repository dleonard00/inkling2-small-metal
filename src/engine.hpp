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
    static constexpr uint32_t MAX_SLOTS = 8;
    static constexpr uint32_t MAX_GLOBAL_CTX = 32768;
    static constexpr uint32_t MAX_M = 6144; // prefill chunk size (1 chunk for 4K+sys4 -> 1x MoE weight read, 3 chunks for 16K!)
    static constexpr uint32_t MAX_VERIFY_B = 16; // up to 16 nodes for multi-branch speculative tree!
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
    MMPipeline* p_short_conv_prefill = nullptr;
    MMPipeline* p_dynamic_conv = nullptr;
    MMPipeline* p_dynamic_conv_prefill = nullptr;
    MMPipeline* p_sk_attn_sconv = nullptr;
    MMPipeline* p_qkv_prep = nullptr;
    MMPipeline* p_attn_decode_gqa6 = nullptr;
    MMPipeline* p_attn_merge_gate = nullptr;
    MMPipeline* p_attn_prefill_flash = nullptr;
    MMPipeline* p_attn_prefill_flash_nax = nullptr;
    MMPipeline* p_attn_prefill_flash_v4 = nullptr;
    MMPipeline* p_gemv_bf16_b1 = nullptr;
    MMPipeline* p_gemv_bf16_mb4 = nullptr;
    MMPipeline* p_gemv_bf16_mb58 = nullptr;
    MMPipeline* p_gemv_bf16_to_f32 = nullptr;
    MMPipeline* p_gemm_bf16_nax_m16 = nullptr;
    MMPipeline* p_gemm_bf16_nax_m16_n32 = nullptr;
    MMPipeline* p_gemm_bf16_nax_m32 = nullptr;
    MMPipeline* p_gemm_bf16_nax_m64 = nullptr;
    MMPipeline* p_gemm_bf16_nax_sk = nullptr;
    MMPipeline* p_gemm_bf16_nax_sk_m32 = nullptr;
    MMPipeline* p_sk_reduce = nullptr;
    MMPipeline* p_unembed_b1 = nullptr;
    MMPipeline* p_unembed_nax = nullptr;
    MMPipeline* p_unembed_nax_m32 = nullptr;
    MMPipeline* p_argmax_f32 = nullptr;
    MMPipeline* p_router = nullptr;
    MMPipeline* p_router_select = nullptr;
    MMPipeline* p_router_select_buckets = nullptr;
    MMPipeline* p_buckets = nullptr;
    MMPipeline* p_nax_tiles = nullptr;
    MMPipeline* p_nax_tiles128 = nullptr;
    MMPipeline* p_moe_gather = nullptr;
    MMPipeline* p_moe_gu_nv_seg128 = nullptr;
    MMPipeline* p_moe_dn_nv_seg128 = nullptr;
    MMPipeline* p_moe_gu_mx_seg128 = nullptr;
    MMPipeline* p_moe_dn_mx_seg128 = nullptr;
    MMPipeline* p_moe_gu_nv_seg128_swiz = nullptr;
    MMPipeline* p_moe_dn_nv_seg128_swiz = nullptr;
    MMPipeline* p_moe_gu_mx_seg128_swiz = nullptr;
    MMPipeline* p_moe_dn_mx_seg128_swiz = nullptr;
    MMPipeline* p_moe_gu_nv_seg128_k64 = nullptr;
    MMPipeline* p_moe_dn_nv_seg128_k64 = nullptr;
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
    // Wave 2 High-Occupancy Fused & Single-Buffered Pipelines
    MMPipeline* p_conv_qkv_prep = nullptr;
    MMPipeline* p_o_sconv_b1 = nullptr;
    MMPipeline* p_o_sconv_mb = nullptr;
    MMPipeline* p_moe_combine_sconv_prefill = nullptr;
    MMPipeline* p_moe_gu_nv_nax64_sb = nullptr;
    MMPipeline* p_moe_dn_nv_nax64_sb = nullptr;
    MMPipeline* p_moe_gu_mx_nax64_sb = nullptr;
    MMPipeline* p_moe_dn_mx_nax64_sb = nullptr;
    MMPipeline* p_router_select_tiles4 = nullptr;
    MMPipeline* p_moe_gu_nv_grp4 = nullptr;
    MMPipeline* p_moe_dn_nv_grp4 = nullptr;
    MMPipeline* p_moe_gu_mx_grp4 = nullptr;
    MMPipeline* p_moe_dn_mx_grp4 = nullptr;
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
    MMPipeline* p_dsp_rnn_fast_batch = nullptr;
    MMPipeline* p_dsp_mk_logits = nullptr;
    MMPipeline* p_dsp_mk_logits_q8 = nullptr;
    MMPipeline* p_dsp_mk_logits_q8_batch = nullptr;
    MMPipeline* p_dsp_mk_logits_q8_top4 = nullptr;
    MMPipeline* p_dsp_mk_reduce = nullptr;
    MMPipeline* p_dsp_mk_reduce_batch = nullptr;
    MMPipeline* p_dsp_mk_reduce_top4 = nullptr;
    MMPipeline* p_gemm_q4_nax = nullptr;
    MMPipeline* p_gemm_q4_nax_n32 = nullptr;
    MMPipeline* p_gemm_q4_nax_m32 = nullptr;
    MMPipeline* p_gemm_q4_bf16_nax = nullptr;
    MMPipeline* p_gemm_q4_bf16_nax_n32 = nullptr;
    MMPipeline* p_gemm_q4_bf16_nax_m32 = nullptr;
    MMPipeline* p_gemm_q4_nax_sk = nullptr;
    MMPipeline* p_gemm_q4_nax_sk_m32 = nullptr;
    MMPipeline* p_quant_q4 = nullptr;

    // KV caches & conv states (in shared kv_arena -> visible to all 3 banks!)
    ergo::Slice k_cache[N_LAYERS];
    ergo::Slice v_cache[N_LAYERS];
    ergo::Slice k_conv_st[N_LAYERS];    // [MAX_SLOTS, 3, 1024] F32
    ergo::Slice v_conv_st[N_LAYERS];    // [MAX_SLOTS, 3, 1024] F32
    ergo::Slice attn_conv_st[N_LAYERS]; // [MAX_SLOTS, 3, 4608] F32
    ergo::Slice mlp_conv_st[N_LAYERS];  // [MAX_SLOTS, 3, 4608] F32

    // Verify rollback windows (per-slot, up to 3 + MAX_VERIFY_B = 19 rows per slot!)
    ergo::Slice xp_k[N_LAYERS];    // [MAX_SLOTS, 19, 1024] F32
    ergo::Slice xp_v[N_LAYERS];    // [MAX_SLOTS, 19, 1024] F32
    ergo::Slice xp_attn[N_LAYERS]; // [MAX_SLOTS, 19, 4608] F32
    ergo::Slice xp_mlp[N_LAYERS];  // [MAX_SLOTS, 19, 4608] F32

    // Zero-extra-pass prefix checkpoint conv states (3 rows/layer + 1 f_rnn row = ~6.6 MB total!)
    ergo::Slice ckpt_k[N_LAYERS];    // [3, 1024] F32
    ergo::Slice ckpt_v[N_LAYERS];    // [3, 1024] F32
    ergo::Slice ckpt_attn[N_LAYERS]; // [3, 4608] F32
    ergo::Slice ckpt_mlp[N_LAYERS];  // [3, 4608] F32
    ergo::Slice ckpt_dsp_f_rnn;      // [4608] BF16

    // DSpark per-slot context KV cache & f_rnn state
    ergo::Slice dsp_ctx_k[DSP_LAYERS]; // [MAX_SLOTS, 8, DSP_CTX_RING, 128] BF16
    ergo::Slice dsp_ctx_v[DSP_LAYERS]; // [MAX_SLOTS, 8, DSP_CTX_RING, 128] BF16
    ergo::Slice dsp_f_rnn[MAX_SLOTS];  // [4608] BF16
    uint32_t dsp_committed[MAX_SLOTS] = {};

    // Per-slot token position, Martingale calibration, PLD history & live timing model for Bayes-Optimal Pruner
    uint32_t slot_pos[MAX_SLOTS] = {};
    float slot_acc_ema[MAX_SLOTS] = {};
    float slot_acc_num[MAX_SLOTS] = {};
    float slot_conf_den[MAX_SLOTS] = {};
    float slot_cal[MAX_SLOTS] = {};
    std::vector<uint32_t> slot_hist[MAX_SLOTS];
    uint32_t slot_prompt_len[MAX_SLOTS] = {};
    int slot_ngram_cd[MAX_SLOTS] = {};
    uint64_t ngram_hits = 0;
    uint64_t ngram_accepted = 0;
    // Online self-calibrating verify latency table (ms) for B = 1..16 (auto-scales on first verify!)
    float verify_ms_ema[17] = {
        0.0f,
        34.0f, 38.0f, 41.5f, 45.0f, 48.5f, 52.0f, 55.0f, 58.0f,
        62.0f, 66.0f, 70.0f, 74.0f, 78.0f, 82.0f, 85.0f, 88.0f
    };
    bool verify_ms_scaled = false;
    uint32_t verify_ms_samples = 0;
    float verify_ms_first_ratio = 1.0f;
    float prop_c1_ms_ema = 4.4f;
    float batch_base_ms_ema = 44.0f;
    float batch_per_tok_ms_ema = 2.6f;
    bool batch_ms_scaled = false;
    uint32_t batch_ms_samples = 0;
    float batch_ms_first_ratio = 1.0f;
    float prop_batch_ms_ema = 5.5f;
    bool enable_bayes_pruner = true;
    int max_tree_br = 2;             // Move 37 R3: BR=2 Bayes-Optimal Tree inside B<=8 (env INK_MAX_TREE_BR=0..4)
    int max_tree_b  = 8;             // Max verify batch B for tree verify (stays in zero-spill GEMV B<=8! env INK_MAX_TREE_B=8..16)
    int c4_max_m    = 24;            // Move 37 R5 HETERO_BATCH winner (BM=32 Q4 head -> k=7 drafts packed up to 24 rows! env INK_C4_MAX_M=8..32)
    int c8_max_m    = 32;            // Move 37 R5: c8 max verify rows = 32 (1 BM=32 unembed tile! env INK_C8_MAX_M=16..32)
    float tree_moe_penalty_ms = 1.2f; // MoE extra-expert verify penalty when n_br >= 2 (env INK_TREE_PENALTY_MS)
    // Wave 2 & R5 runtime A/B toggles (M5 Ultra A/B winners set as defaults)
    bool use_fuse_conv_qkv = true;         // INK_FUSE_CONV_QKV (+0.18 tok/s, -48 barriers)
    bool use_fuse_o_sconv = true;          // INK_FUSE_O_SCONV (+0.10 tok/s, -48 barriers)
    bool use_fuse_comb_prefill = true;     // INK_FUSE_COMB_PREFILL (-48 barriers + checkpoint)
    bool use_nax64_sb = false;             // INK_NAX64_SB (DB16K wins +14 tok/s on 4K prefill)
    bool use_moe_seg128 = true;            // INK_MOE_SEG128 (R5 Direct-Gather BM=128 NAX MoE: 2,399 tok/s 4K!)
    int  moe_seg128_mode = 1;              // INK_MOE_SEG128_MODE: 1=17KB(winner 2399), 2=16KB_swiz(2369), 3=9KB_k64(2312)
    bool use_flash_v4 = false;             // INK_FLASH_V4 (R5 A/B: dropped, -18ms on 4K SWA)
    bool use_split_warm_tail = false;      // INK_SPLIT_WARM (R5 A/B: dropped, -3ms on 4K SWA)
    bool use_grp4 = true;                  // INK_USE_GRP4 (R5 A/B WINNER: +0.40 c1, +1.12 c4, exact AR!)
    bool use_hetero_batch = true;          // INK_HETERO_BATCH (BM=32 Q4 head -> c4 prop_k=7 & c8 prop_k=4 in 1 pass!)
    bool use_ngram = true;                 // INK_NGRAM (Move 37 6/8-gram PLD hybrid, greedy-only, cooldown=4!)
    bool use_dsp_sb = true;                // INK_DSP_SB (-0.09 ms/propose)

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
        dp(p_short_conv); dp(p_short_conv_prefill); dp(p_dynamic_conv); dp(p_dynamic_conv_prefill);
        dp(p_sk_attn_sconv); dp(p_qkv_prep);
        dp(p_attn_decode_gqa6); dp(p_attn_merge_gate); dp(p_attn_prefill_flash); dp(p_attn_prefill_flash_nax); dp(p_attn_prefill_flash_v4);
        dp(p_gemv_bf16_b1); dp(p_gemv_bf16_mb4); dp(p_gemv_bf16_mb58); dp(p_gemv_bf16_to_f32);
        dp(p_gemm_bf16_nax_m16); dp(p_gemm_bf16_nax_m16_n32); dp(p_gemm_bf16_nax_m32); dp(p_gemm_bf16_nax_m64);
        dp(p_gemm_bf16_nax_sk); dp(p_gemm_bf16_nax_sk_m32); dp(p_sk_reduce);
        dp(p_unembed_b1); dp(p_unembed_nax); dp(p_unembed_nax_m32); dp(p_argmax_f32);
        dp(p_router); dp(p_router_select); dp(p_router_select_buckets); dp(p_buckets); dp(p_nax_tiles); dp(p_nax_tiles128); dp(p_moe_gather);
        dp(p_moe_gu_nv_seg128); dp(p_moe_dn_nv_seg128); dp(p_moe_gu_mx_seg128); dp(p_moe_dn_mx_seg128);
        dp(p_moe_gu_nv_seg128_swiz); dp(p_moe_dn_nv_seg128_swiz); dp(p_moe_gu_mx_seg128_swiz); dp(p_moe_dn_mx_seg128_swiz);
        dp(p_moe_gu_nv_seg128_k64); dp(p_moe_dn_nv_seg128_k64);
        dp(p_moe_gu_nv_b1); dp(p_moe_dn_nv_b1); dp(p_moe_gu_nv_grp); dp(p_moe_dn_nv_grp); dp(p_moe_gu_nv_nax); dp(p_moe_dn_nv_nax);
        dp(p_moe_gu_mx_b1); dp(p_moe_dn_mx_b1); dp(p_moe_gu_mx_grp); dp(p_moe_dn_mx_grp); dp(p_moe_gu_mx_nax); dp(p_moe_dn_mx_nax);
        dp(p_moe_combine); dp(p_moe_combine_sconv);
        dp(p_conv_qkv_prep); dp(p_o_sconv_b1); dp(p_o_sconv_mb); dp(p_moe_combine_sconv_prefill);
        dp(p_moe_gu_nv_nax64_sb); dp(p_moe_dn_nv_nax64_sb); dp(p_moe_gu_mx_nax64_sb); dp(p_moe_dn_mx_nax64_sb);
        dp(p_router_select_tiles4); dp(p_moe_gu_nv_grp4); dp(p_moe_dn_nv_grp4); dp(p_moe_gu_mx_grp4); dp(p_moe_dn_mx_grp4);
        dp(p_dsp_fuse); dp(p_dsp_init_blk); dp(p_dsp_split_qkv); dp(p_dsp_qkv_rope);
        dp(p_dsp_attn); dp(p_dsp_res_norm); dp(p_dsp_res_norm_sk); dp(p_dsp_swiglu);
        dp(p_dsp_rnn); dp(p_dsp_rnn_fast); dp(p_dsp_rnn_fast_batch);
        dp(p_dsp_mk_logits); dp(p_dsp_mk_logits_q8); dp(p_dsp_mk_logits_q8_batch); dp(p_dsp_mk_logits_q8_top4);
        dp(p_dsp_mk_reduce); dp(p_dsp_mk_reduce_batch); dp(p_dsp_mk_reduce_top4);
        dp(p_gemm_q4_nax); dp(p_gemm_q4_nax_n32); dp(p_gemm_q4_nax_m32); dp(p_gemm_q4_bf16_nax); dp(p_gemm_q4_bf16_nax_n32);
        dp(p_gemm_q4_bf16_nax_m32); dp(p_gemm_q4_nax_sk); dp(p_gemm_q4_nax_sk_m32); dp(p_quant_q4);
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
        p_short_conv_prefill= mp("ink_short_conv_prefill");
        p_dynamic_conv      = mp("ink_dynamic_conv");
        p_dynamic_conv_prefill = mp("ink_dynamic_conv_prefill");
        p_sk_attn_sconv     = mp("ink_sk_attn_sconv");
        p_qkv_prep          = mp("ink_qkv_prep");
        p_attn_decode_gqa6  = mp("ink_attn_decode_gqa6");
        p_attn_merge_gate   = mp("ink_attn_merge_gate");
        p_attn_prefill_flash= mp("ink_attn_prefill_flash");
        p_attn_prefill_flash_nax = mp("ink_attn_prefill_flash_nax");
        p_attn_prefill_flash_v4  = mp("ink_attn_prefill_flash_v4");
        p_gemv_bf16_b1      = mp("ink_gemv_bf16_b1");
        p_gemv_bf16_mb4     = mp("ink_gemv_bf16_mb4");
        p_gemv_bf16_mb58    = mp("ink_gemv_bf16_mb58");
        p_gemv_bf16_to_f32  = mp("ink_gemv_bf16_to_f32");
        p_gemm_bf16_nax_m16 = mp("ink_gemm_bf16_nax_m16");
        p_gemm_bf16_nax_m16_n32 = mp("ink_gemm_bf16_nax_m16_n32");
        p_gemm_bf16_nax_m32 = mp("ink_gemm_bf16_nax_m32");
        p_gemm_bf16_nax_m64 = mp("ink_gemm_bf16_nax_m64");
        p_gemm_bf16_nax_sk  = mp("ink_gemm_bf16_nax_sk");
        p_gemm_bf16_nax_sk_m32 = mp("ink_gemm_bf16_nax_sk_m32");
        p_sk_reduce         = mp("ink_sk_reduce");
        p_unembed_b1        = mp("ink_unembed_softcap_b1");
        p_unembed_nax       = mp("ink_unembed_softcap_nax");
        p_unembed_nax_m32   = mp("ink_unembed_softcap_nax_m32");
        p_argmax_f32        = mp("ink_argmax_f32");
        p_router            = mp("ink_router_topk8_384");
        p_router_select     = mp("ink_router_select_topk8");
        p_router_select_buckets = mp("ink_router_select_and_buckets");
        p_buckets           = mp("ink_moe_build_buckets");
        p_nax_tiles         = mp("ink_moe_build_nax_tiles");
        p_nax_tiles128      = mp("ink_moe_build_nax_tiles128");
        p_moe_gather        = mp("ink_moe_gather_sorted");
        p_moe_gu_nv_seg128  = mp("ink_moe_gu_nvfp4_seg128");
        p_moe_dn_nv_seg128  = mp("ink_moe_down_nvfp4_seg128");
        p_moe_gu_mx_seg128  = mp("ink_moe_gu_mxfp8_seg128");
        p_moe_dn_mx_seg128  = mp("ink_moe_down_mxfp8_seg128");
        p_moe_gu_nv_seg128_swiz = mp("ink_moe_gu_nvfp4_seg128_swiz");
        p_moe_dn_nv_seg128_swiz = mp("ink_moe_down_nvfp4_seg128_swiz");
        p_moe_gu_mx_seg128_swiz = mp("ink_moe_gu_mxfp8_seg128_swiz");
        p_moe_dn_mx_seg128_swiz = mp("ink_moe_down_mxfp8_seg128_swiz");
        p_moe_gu_nv_seg128_k64  = mp("ink_moe_gu_nvfp4_seg128_k64");
        p_moe_dn_nv_seg128_k64  = mp("ink_moe_down_nvfp4_seg128_k64");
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
        p_conv_qkv_prep     = mp("ink_conv_qkv_prep");
        p_o_sconv_b1        = mp("ink_gemv_bf16_o_sconv_b1");
        p_o_sconv_mb        = mp("ink_gemv_bf16_o_sconv_mb");
        p_moe_combine_sconv_prefill = mp("ink_moe_combine_mlp_sconv_prefill");
        p_moe_gu_nv_nax64_sb = mp("ink_moe_gu_nvfp4_nax64_sb");
        p_moe_dn_nv_nax64_sb = mp("ink_moe_down_nvfp4_nax64_sb");
        p_moe_gu_mx_nax64_sb = mp("ink_moe_gu_mxfp8_nax64_sb");
        p_moe_dn_mx_nax64_sb = mp("ink_moe_down_mxfp8_nax64_sb");
        p_router_select_tiles4 = mp("ink_router_select_and_tiles4");
        p_moe_gu_nv_grp4    = mp("ink_moe_gu_nvfp4_grp4");
        p_moe_dn_nv_grp4    = mp("ink_moe_down_nvfp4_grp4");
        p_moe_gu_mx_grp4    = mp("ink_moe_gu_mxfp8_grp4");
        p_moe_dn_mx_grp4    = mp("ink_moe_down_mxfp8_grp4");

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
        p_dsp_rnn_fast_batch= mp("ink_dspark_rnn_fast_batch");
        p_dsp_mk_logits     = mp("ink_dspark_markov_logits");
        p_dsp_mk_logits_q8  = mp("ink_dspark_markov_logits_q8");
        p_dsp_mk_logits_q8_batch = mp("ink_dspark_markov_logits_q8_batch");
        p_dsp_mk_logits_q8_top4  = mp("ink_dspark_markov_logits_q8_top4");
        p_dsp_mk_reduce     = mp("ink_dspark_markov_reduce");
        p_dsp_mk_reduce_batch = mp("ink_dspark_markov_reduce_batch");
        p_dsp_mk_reduce_top4  = mp("ink_dspark_markov_reduce_top4");
        if (const char* e = std::getenv("INK_MAX_TREE_BR")) max_tree_br = std::clamp(std::atoi(e), 0, 4);
        if (const char* e = std::getenv("INK_MAX_TREE_B"))  max_tree_b  = std::clamp(std::atoi(e), 8, 16);
        if (const char* e = std::getenv("INK_C4_MAX_M"))    c4_max_m    = std::clamp(std::atoi(e), 8, 32);
        if (const char* e = std::getenv("INK_C8_MAX_M"))    c8_max_m    = std::clamp(std::atoi(e), 8, 32);
        if (const char* e = std::getenv("INK_TREE_PENALTY_MS")) tree_moe_penalty_ms = std::clamp((float)std::atof(e), 0.0f, 10.0f);
        if (const char* e = std::getenv("INK_FUSE_CONV_QKV")) use_fuse_conv_qkv = (std::atoi(e) != 0);
        if (const char* e = std::getenv("INK_FUSE_O_SCONV"))  use_fuse_o_sconv  = (std::atoi(e) != 0);
        if (const char* e = std::getenv("INK_FUSE_COMB_PREFILL")) use_fuse_comb_prefill = (std::atoi(e) != 0);
        if (const char* e = std::getenv("INK_NAX64_SB"))      use_nax64_sb      = (std::atoi(e) != 0);
        if (const char* e = std::getenv("INK_MOE_SEG128"))    use_moe_seg128    = (std::atoi(e) != 0);
        if (const char* e = std::getenv("INK_MOE_SEG128_MODE")) moe_seg128_mode = std::clamp(std::atoi(e), 1, 3);
        if (const char* e = std::getenv("INK_FLASH_V4"))      use_flash_v4      = (std::atoi(e) != 0);
        if (const char* e = std::getenv("INK_SPLIT_WARM"))    use_split_warm_tail = (std::atoi(e) != 0);
        if (const char* e = std::getenv("INK_USE_GRP4"))      use_grp4          = (std::atoi(e) != 0);
        if (const char* e = std::getenv("INK_HETERO_BATCH"))  use_hetero_batch  = (std::atoi(e) != 0);
        if (const char* e = std::getenv("INK_NGRAM"))         use_ngram         = (std::atoi(e) != 0);
        if (const char* e = std::getenv("INK_DSP_SB"))        use_dsp_sb        = (std::atoi(e) != 0);
        p_gemm_q4_nax       = mp("ink_gemm_q4_nax_m16");
        p_gemm_q4_nax_n32   = mp("ink_gemm_q4_nax_m16_sb");
        p_gemm_q4_nax_m32   = mp("ink_gemm_q4_nax_m32_sb");
        p_gemm_q4_bf16_nax  = mp("ink_gemm_q4_bf16_nax_m16");
        p_gemm_q4_bf16_nax_n32 = mp("ink_gemm_q4_bf16_nax_m16_sb");
        p_gemm_q4_bf16_nax_m32 = mp("ink_gemm_q4_bf16_nax_m32_sb");
        p_gemm_q4_nax_sk    = mp("ink_gemm_q4_nax_sk");
        p_gemm_q4_nax_sk_m32 = mp("ink_gemm_q4_nax_sk_m32");
        p_quant_q4          = mp("ink_quantize_bf16_to_q4");

        at = mm_argtable_create(ctx, 24);

        auto t0 = std::chrono::steady_clock::now();
        if (!weights.load(ctx, model_dir, enable_dspark, p_first_touch, p_quant_q4)) {
            return false;
        }
        double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[engine] Weights loaded in %.2fs\n", load_s);

        // Allocate LAZY shared KV cache & conv states (MAX_SLOTS=8, ~17.4 GiB virtual, zero physical touch on unused slots!)
        kv_arena = std::make_unique<ergo::MetalArena>(ctx, 2ull << 30, 18432ull << 20, false, false);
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
            ckpt_k[l]       = kv_arena->alloc(3ull * 1024u * 4ull);
            ckpt_v[l]       = kv_arena->alloc(3ull * 1024u * 4ull);
            ckpt_attn[l]    = kv_arena->alloc(3ull * H * 4ull);
            ckpt_mlp[l]     = kv_arena->alloc(3ull * H * 4ull);
        }
        for (uint32_t dl = 0; dl < DSP_LAYERS; ++dl) {
            size_t dkv_b = (size_t)MAX_SLOTS * HKV * DSP_CTX_RING * HD * 2ull;
            dsp_ctx_k[dl] = kv_arena->alloc(dkv_b);
            dsp_ctx_v[dl] = kv_arena->alloc(dkv_b);
        }
        for (uint32_t s = 0; s < MAX_SLOTS; ++s) {
            dsp_f_rnn[s] = kv_arena->alloc((size_t)H * 2ull);
        }
        ckpt_dsp_f_rnn = kv_arena->alloc((size_t)H * 2ull);

        // Allocate shared scratch arena (~3.02 GiB for MAX_M=6144 & MAX_SLOTS=8!)
        scratch_arena = std::make_unique<ergo::MetalArena>(ctx, 1024ull << 20, 3328ull << 20, false, false);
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
        sk_partial    = scratch_arena->alloc(8ull * 64ull * H * 4ull);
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
        dsp_latent     = scratch_arena->alloc((size_t)MAX_SLOTS * DSP_RANK * 2ull);
        dsp_draft_toks = scratch_arena->alloc((size_t)MAX_SLOTS * 8ull * 4ull);
        dsp_draft_conf = scratch_arena->alloc((size_t)MAX_SLOTS * 8ull * 4ull);
        dsp_grp_val    = scratch_arena->alloc((size_t)MAX_SLOTS * 1024ull * 4ull);
        dsp_grp_idx    = scratch_arena->alloc((size_t)MAX_SLOTS * 1024ull * 4ull);
        dsp_grp_sum    = scratch_arena->alloc((size_t)MAX_SLOTS * 1024ull * 4ull);

        mm_residency_commit(ctx);
        fprintf(stderr, "[engine] Arenas: kv=%.2f/%.2f GiB, scratch=%.2f/%.2f GiB\n",
                (double)kv_arena->total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0),
                (double)kv_arena->total_slab_bytes() / (1024.0 * 1024.0 * 1024.0),
                (double)scratch_arena->total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0),
                (double)scratch_arena->total_slab_bytes() / (1024.0 * 1024.0 * 1024.0));
        for (uint32_t s = 0; s < MAX_SLOTS; ++s) reset_slot(s);
        return true;
    }

    void reset_slot(uint32_t slot) {
        if (slot >= MAX_SLOTS) return;
        pending_obs_list[slot].valid = false;
        slot_pos[slot] = 0;
        slot_acc_ema[slot] = 0.65f;
        slot_acc_num[slot] = 3.0f;
        slot_conf_den[slot] = 3.1f;
        slot_cal[slot] = 0.97f;
        dsp_committed[slot] = 0;
        slot_hist[slot].clear();
        slot_prompt_len[slot] = 0;
        slot_ngram_cd[slot] = 0;
        for (uint32_t l = 0; l < N_LAYERS; ++l) {
            std::memset((float*)k_conv_st[l].cpu_ptr    + (size_t)slot * 3u * 1024u, 0, 3u * 1024u * 4u);
            std::memset((float*)v_conv_st[l].cpu_ptr    + (size_t)slot * 3u * 1024u, 0, 3u * 1024u * 4u);
            std::memset((float*)attn_conv_st[l].cpu_ptr + (size_t)slot * 3u * H,     0, 3u * H * 4u);
            std::memset((float*)mlp_conv_st[l].cpu_ptr  + (size_t)slot * 3u * H,     0, 3u * H * 4u);
        }
        std::memset(dsp_f_rnn[slot].cpu_ptr, 0, H * 2u);
    }

    // Move 37 R3: GPU-Accelerated Active-Window Slot Copy (copies ONLY active SWA-1024 wrapped ring + global prefix + convs + DSpark KV!)
    // Replaces ~850 MB single-thread CPU memcpy (~200 ms) with single-CB GPU copy (~1 ms = 200x faster!)
    void copy_slot_state(uint32_t src_slot, uint32_t dst_slot, uint32_t prefix_len) {
        if (src_slot == dst_slot || src_slot >= MAX_SLOTS || dst_slot >= MAX_SLOTS) return;
        flush_pending_observe();
        slot_pos[dst_slot] = prefix_len;
        slot_acc_ema[dst_slot] = 0.65f;
        slot_acc_num[dst_slot] = 3.0f;
        slot_conf_den[dst_slot] = 3.1f;
        slot_cal[dst_slot] = 0.97f;
        dsp_committed[dst_slot] = prefix_len;
        slot_ngram_cd[dst_slot] = 0;
        slot_prompt_len[dst_slot] = prefix_len;
        if (slot_hist[src_slot].size() >= prefix_len) {
            slot_hist[dst_slot].assign(slot_hist[src_slot].begin(), slot_hist[src_slot].begin() + prefix_len);
        } else {
            slot_hist[dst_slot] = slot_hist[src_slot];
        }

        mm_cmd_begin(ctx);
        mm_enc_begin(ctx);
        for (uint32_t l = 0; l < N_LAYERS; ++l) {
            bool is_glob = weights.layers[l].is_global;
            uint32_t ring = is_glob ? MAX_GLOBAL_CTX : SWA_RING;
            if (prefix_len > 0u) {
                if (is_glob) {
                    uint32_t copy_n = std::min(prefix_len, ring);
                    size_t nbytes = (size_t)copy_n * HD * 2ull;
                    for (uint32_t kh = 0; kh < HKV; ++kh) {
                        size_t src_b = ((size_t)src_slot * HKV + kh) * ring * HD * 2ull;
                        size_t dst_b = ((size_t)dst_slot * HKV + kh) * ring * HD * 2ull;
                        mm_enc_copy_buf(ctx, k_cache[l].buf, k_cache[l].offset + src_b, k_cache[l].buf, k_cache[l].offset + dst_b, nbytes);
                        mm_enc_copy_buf(ctx, v_cache[l].buf, v_cache[l].offset + src_b, v_cache[l].buf, v_cache[l].offset + dst_b, nbytes);
                    }
                } else {
                    uint32_t win = std::min(prefix_len, SWA_WIN);
                    uint32_t lo = (prefix_len > SWA_WIN) ? ((prefix_len - SWA_WIN) % SWA_RING) : 0u;
                    uint32_t n1 = std::min(win, SWA_RING - lo);
                    uint32_t n2 = win - n1;
                    size_t b1 = (size_t)n1 * HD * 2ull;
                    size_t b2 = (size_t)n2 * HD * 2ull;
                    size_t lo_b = (size_t)lo * HD * 2ull;
                    for (uint32_t kh = 0; kh < HKV; ++kh) {
                        size_t src_h = ((size_t)src_slot * HKV + kh) * SWA_RING * HD * 2ull;
                        size_t dst_h = ((size_t)dst_slot * HKV + kh) * SWA_RING * HD * 2ull;
                        mm_enc_copy_buf(ctx, k_cache[l].buf, k_cache[l].offset + src_h + lo_b, k_cache[l].buf, k_cache[l].offset + dst_h + lo_b, b1);
                        mm_enc_copy_buf(ctx, v_cache[l].buf, v_cache[l].offset + src_h + lo_b, v_cache[l].buf, v_cache[l].offset + dst_h + lo_b, b1);
                        if (n2 > 0u) {
                            mm_enc_copy_buf(ctx, k_cache[l].buf, k_cache[l].offset + src_h, k_cache[l].buf, k_cache[l].offset + dst_h, b2);
                            mm_enc_copy_buf(ctx, v_cache[l].buf, v_cache[l].offset + src_h, v_cache[l].buf, v_cache[l].offset + dst_h, b2);
                        }
                    }
                }
            }
            size_t kv_csz = 3ull * 1024ull * 4ull;
            size_t h_csz  = 3ull * H * 4ull;
            mm_enc_copy_buf(ctx, k_conv_st[l].buf,    k_conv_st[l].offset    + src_slot * kv_csz, k_conv_st[l].buf,    k_conv_st[l].offset    + dst_slot * kv_csz, kv_csz);
            mm_enc_copy_buf(ctx, v_conv_st[l].buf,    v_conv_st[l].offset    + src_slot * kv_csz, v_conv_st[l].buf,    v_conv_st[l].offset    + dst_slot * kv_csz, kv_csz);
            mm_enc_copy_buf(ctx, attn_conv_st[l].buf, attn_conv_st[l].offset + src_slot * h_csz,  attn_conv_st[l].buf, attn_conv_st[l].offset + dst_slot * h_csz,  h_csz);
            mm_enc_copy_buf(ctx, mlp_conv_st[l].buf,  mlp_conv_st[l].offset  + src_slot * h_csz,  mlp_conv_st[l].buf,  mlp_conv_st[l].offset  + dst_slot * h_csz,  h_csz);
        }
        for (uint32_t dl = 0; dl < DSP_LAYERS; ++dl) {
            size_t sz = (size_t)HKV * DSP_CTX_RING * HD * 2ull;
            mm_enc_copy_buf(ctx, dsp_ctx_k[dl].buf, dsp_ctx_k[dl].offset + src_slot * sz, dsp_ctx_k[dl].buf, dsp_ctx_k[dl].offset + dst_slot * sz, sz);
            mm_enc_copy_buf(ctx, dsp_ctx_v[dl].buf, dsp_ctx_v[dl].offset + src_slot * sz, dsp_ctx_v[dl].buf, dsp_ctx_v[dl].offset + dst_slot * sz, sz);
        }
        mm_enc_copy_buf(ctx, dsp_f_rnn[src_slot].buf, dsp_f_rnn[src_slot].offset, dsp_f_rnn[dst_slot].buf, dsp_f_rnn[dst_slot].offset, (size_t)H * 2ull);
        mm_enc_end(ctx);
        mm_cmd_submit_and_wait(ctx, nullptr);
    }

    // Zero-Extra-Pass Deferred Prefix Checkpoint Commit: called AFTER streaming token 0 to HTTP SSE!
    // Copies active KV [0..prefix_len), saved checkpoint conv states, and DSpark ctx KV/f_rnn in ONE ~1.5ms GPU CB!
    void commit_prefix_checkpoint(uint32_t src_slot, uint32_t dst_slot, uint32_t prefix_len) {
        if (src_slot == dst_slot || src_slot >= MAX_SLOTS || dst_slot >= MAX_SLOTS || prefix_len == 0u) return;
        flush_pending_observe();
        slot_pos[dst_slot] = prefix_len;
        slot_acc_ema[dst_slot] = 0.65f;
        slot_acc_num[dst_slot] = 3.0f;
        slot_conf_den[dst_slot] = 3.1f;
        slot_cal[dst_slot] = 0.97f;
        dsp_committed[dst_slot] = prefix_len;
        slot_ngram_cd[dst_slot] = 0;
        slot_prompt_len[dst_slot] = prefix_len;
        if (slot_hist[src_slot].size() >= prefix_len) {
            slot_hist[dst_slot].assign(slot_hist[src_slot].begin(), slot_hist[src_slot].begin() + prefix_len);
        } else {
            slot_hist[dst_slot] = slot_hist[src_slot];
        }

        mm_cmd_begin(ctx);
        mm_enc_begin(ctx);
        for (uint32_t l = 0; l < N_LAYERS; ++l) {
            bool is_glob = weights.layers[l].is_global;
            uint32_t ring = is_glob ? MAX_GLOBAL_CTX : SWA_RING;
            if (is_glob) {
                uint32_t copy_n = std::min(prefix_len, ring);
                size_t nbytes = (size_t)copy_n * HD * 2ull;
                for (uint32_t kh = 0; kh < HKV; ++kh) {
                    size_t src_b = ((size_t)src_slot * HKV + kh) * ring * HD * 2ull;
                    size_t dst_b = ((size_t)dst_slot * HKV + kh) * ring * HD * 2ull;
                    mm_enc_copy_buf(ctx, k_cache[l].buf, k_cache[l].offset + src_b, k_cache[l].buf, k_cache[l].offset + dst_b, nbytes);
                    mm_enc_copy_buf(ctx, v_cache[l].buf, v_cache[l].offset + src_b, v_cache[l].buf, v_cache[l].offset + dst_b, nbytes);
                }
            } else {
                uint32_t win = std::min(prefix_len, SWA_WIN);
                uint32_t lo = (prefix_len > SWA_WIN) ? ((prefix_len - SWA_WIN) % SWA_RING) : 0u;
                uint32_t n1 = std::min(win, SWA_RING - lo);
                uint32_t n2 = win - n1;
                size_t b1 = (size_t)n1 * HD * 2ull;
                size_t b2 = (size_t)n2 * HD * 2ull;
                size_t lo_b = (size_t)lo * HD * 2ull;
                for (uint32_t kh = 0; kh < HKV; ++kh) {
                    size_t src_h = ((size_t)src_slot * HKV + kh) * SWA_RING * HD * 2ull;
                    size_t dst_h = ((size_t)dst_slot * HKV + kh) * SWA_RING * HD * 2ull;
                    mm_enc_copy_buf(ctx, k_cache[l].buf, k_cache[l].offset + src_h + lo_b, k_cache[l].buf, k_cache[l].offset + dst_h + lo_b, b1);
                    mm_enc_copy_buf(ctx, v_cache[l].buf, v_cache[l].offset + src_h + lo_b, v_cache[l].buf, v_cache[l].offset + dst_h + lo_b, b1);
                    if (n2 > 0u) {
                        mm_enc_copy_buf(ctx, k_cache[l].buf, k_cache[l].offset + src_h, k_cache[l].buf, k_cache[l].offset + dst_h, b2);
                        mm_enc_copy_buf(ctx, v_cache[l].buf, v_cache[l].offset + src_h, v_cache[l].buf, v_cache[l].offset + dst_h, b2);
                    }
                }
            }
            size_t kv_csz = 3ull * 1024ull * 4ull;
            size_t h_csz  = 3ull * H * 4ull;
            mm_enc_copy_buf(ctx, ckpt_k[l].buf,    ckpt_k[l].offset,    k_conv_st[l].buf,    k_conv_st[l].offset    + dst_slot * kv_csz, kv_csz);
            mm_enc_copy_buf(ctx, ckpt_v[l].buf,    ckpt_v[l].offset,    v_conv_st[l].buf,    v_conv_st[l].offset    + dst_slot * kv_csz, kv_csz);
            mm_enc_copy_buf(ctx, ckpt_attn[l].buf, ckpt_attn[l].offset, attn_conv_st[l].buf, attn_conv_st[l].offset + dst_slot * h_csz,  h_csz);
            mm_enc_copy_buf(ctx, ckpt_mlp[l].buf,  ckpt_mlp[l].offset,  mlp_conv_st[l].buf,  mlp_conv_st[l].offset  + dst_slot * h_csz,  h_csz);
        }
        for (uint32_t dl = 0; dl < DSP_LAYERS; ++dl) {
            size_t sz = (size_t)HKV * DSP_CTX_RING * HD * 2ull;
            mm_enc_copy_buf(ctx, dsp_ctx_k[dl].buf, dsp_ctx_k[dl].offset + src_slot * sz, dsp_ctx_k[dl].buf, dsp_ctx_k[dl].offset + dst_slot * sz, sz);
            mm_enc_copy_buf(ctx, dsp_ctx_v[dl].buf, dsp_ctx_v[dl].offset + src_slot * sz, dsp_ctx_v[dl].buf, dsp_ctx_v[dl].offset + dst_slot * sz, sz);
        }
        mm_enc_copy_buf(ctx, ckpt_dsp_f_rnn.buf, ckpt_dsp_f_rnn.offset, dsp_f_rnn[dst_slot].buf, dsp_f_rnn[dst_slot].offset, (size_t)H * 2ull);
        mm_enc_end(ctx);
        mm_cmd_submit_and_wait(ctx, nullptr);
    }

    void hist_append(uint32_t slot, const uint32_t* toks, uint32_t n) {
        if (slot >= MAX_SLOTS || n == 0u) return;
        auto& hv = slot_hist[slot];
        if (n >= 16384u) {
            hv.assign(toks + (n - 16384u), toks + n);
            return;
        }
        hv.insert(hv.end(), toks, toks + n);
        if (hv.size() > 20480u) {
            hv.erase(hv.begin(), hv.begin() + (hv.size() - 16384u));
        }
    }

    // Move 37 R5: True Prompt-Lookup 8-Gram Drafter (only searches prompt tokens when prompt_len >= 128 -> zero false triggers on short math/logic tables!)
    uint32_t try_ngram_lookup(uint32_t slot, uint32_t anchor_tok, uint32_t max_k, uint32_t* out_drafts) const {
        if (slot >= MAX_SLOTS) return 0u;
        const uint32_t plen = slot_prompt_len[slot];
        const auto& hv = slot_hist[slot];
        constexpr size_t N = 8u;
        if (plen < 128u || hv.size() < N + 12u) return 0u;
        uint32_t key[N];
        size_t search_lim = 0u;
        if (hv.back() == anchor_tok) {
            for (size_t i = 0; i < N; ++i) key[i] = hv[hv.size() - N + i];
            search_lim = std::min<size_t>(hv.size() - N, plen);
        } else {
            for (size_t i = 0; i + 1 < N; ++i) key[i] = hv[hv.size() - (N - 1) + i];
            key[N - 1] = anchor_tok;
            search_lim = std::min<size_t>(hv.size() - (N - 1), plen);
        }
        if (search_lim <= N + 4u) return 0u;
        const uint32_t* p = hv.data();
        const uint32_t k_last = key[N - 1];
        const uint32_t k_prev = key[N - 2];
        size_t min_start = (search_lim > 16384u) ? (search_lim - 16384u) : 0u;
        for (size_t pos = search_lim; pos-- > min_start + N; ) {
            if (p[pos] == k_last && p[pos - 1] == k_prev) {
                bool ok = true;
                for (size_t j = 0; j + 2 < N; ++j) {
                    if (p[pos - (N - 1) + j] != key[j]) { ok = false; break; }
                }
                if (ok) {
                    size_t avail = search_lim - pos;
                    if (avail >= 4u) {
                        uint32_t cnt = (uint32_t)std::min<size_t>(avail, max_k);
                        for (uint32_t i = 0; i < cnt; ++i) out_drafts[i] = p[pos + 1u + i];
                        return cnt;
                    }
                }
            }
        }
        return 0u;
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

    // Move 37 R3: Bit-exact multi-branch tree conv rollback + unified-memory KV/taps commit (<0.03 ms, zero extra GPU CB!)
    void commit_tree_branch_state(uint32_t slot, uint32_t p0, uint32_t B, uint32_t br_off, uint32_t accepted, bool need_kv_blit) {
        uint32_t idx[3];
        if (accepted == 0u)      { idx[0] = 1u; idx[1] = 2u; idx[2] = 3u; }
        else if (accepted == 1u) { idx[0] = 2u; idx[1] = 3u; idx[2] = 3u + br_off; }
        else if (accepted == 2u) { idx[0] = 3u; idx[1] = 3u + br_off; idx[2] = 3u + br_off + 1u; }
        else                     { idx[0] = 3u + br_off + accepted - 3u; idx[1] = idx[0] + 1u; idx[2] = idx[0] + 2u; }

        for (uint32_t l = 0; l < N_LAYERS; ++l) {
            float* kc = (float*)k_conv_st[l].cpu_ptr    + (size_t)slot * 3u * 1024u;
            float* vc = (float*)v_conv_st[l].cpu_ptr    + (size_t)slot * 3u * 1024u;
            float* ac = (float*)attn_conv_st[l].cpu_ptr + (size_t)slot * 3u * H;
            float* mc = (float*)mlp_conv_st[l].cpu_ptr  + (size_t)slot * 3u * H;
            const float* xk = (const float*)xp_k[l].cpu_ptr;
            const float* xv = (const float*)xp_v[l].cpu_ptr;
            const float* xa = (const float*)xp_attn[l].cpu_ptr;
            const float* xm = (const float*)xp_mlp[l].cpu_ptr;
            for (uint32_t j = 0; j < 3u; ++j) {
                std::memcpy(kc + j * 1024u, xk + (size_t)idx[j] * 1024u, 1024u * 4u);
                std::memcpy(vc + j * 1024u, xv + (size_t)idx[j] * 1024u, 1024u * 4u);
                std::memcpy(ac + j * H,     xa + (size_t)idx[j] * H,     H * 4u);
                std::memcpy(mc + j * H,     xm + (size_t)idx[j] * H,     H * 4u);
            }
            if (need_kv_blit && accepted > 0u) {
                const bool is_glob = weights.layers[l].is_global;
                const uint32_t ring = is_glob ? MAX_GLOBAL_CTX : SWA_RING;
                const size_t slot_off = (size_t)slot * HKV * ring * HD;
                uint16_t* kbuf = (uint16_t*)k_cache[l].cpu_ptr + slot_off;
                uint16_t* vbuf = (uint16_t*)v_cache[l].cpu_ptr + slot_off;
                for (uint32_t kh = 0; kh < HKV; ++kh) {
                    size_t hoff = (size_t)kh * ring * HD;
                    for (uint32_t i = 0; i < accepted; ++i) {
                        uint32_t sp = p0 + br_off + i;
                        uint32_t dp = p0 + 1u + i;
                        uint32_t si = is_glob ? sp : (sp % ring);
                        uint32_t di = is_glob ? dp : (dp % ring);
                        std::memcpy(kbuf + hoff + (size_t)di * HD, kbuf + hoff + (size_t)si * HD, HD * 2u);
                        std::memcpy(vbuf + hoff + (size_t)di * HD, vbuf + hoff + (size_t)si * HD, HD * 2u);
                    }
                }
            }
        }
        if (need_kv_blit && accepted > 0u) {
            uint16_t* ct = (uint16_t*)capture_taps.cpu_ptr;
            for (uint32_t ti = 0; ti < 8u; ++ti) {
                size_t tbase = (size_t)ti * B * H;
                std::memmove(ct + tbase + H, ct + tbase + (size_t)br_off * H, (size_t)accepted * H * 2u);
            }
        }
    }

private:
    struct VarSlotLayout {
        bool enabled = false;
        uint32_t off[8] = {};
        uint32_t cnt[8] = {};
        uint32_t id[8] = {};
        uint32_t start_pos[8] = {};
    };
    struct TreeVerifyLayout {
        bool enabled = false;
        uint32_t base_pos = 0;
        uint32_t br_off[4] = {0, 0, 0, 0};
    };
    struct InkEmbedParams { uint32_t rows, H; };
    struct InkNormParams { uint32_t rows, H, in_is_f32, out_is_f32; };
    struct InkARParams { uint32_t rows, n_blocks, rows_stride, n_queries, H, save_hn_slot, partial_is_f32, _pad; };
    struct InkConvParams {
        uint32_t L, C, x_stride, x_col_off, flags, state_stride, n_slots, rows_per_slot;
        uint32_t slot_off[8];
        uint32_t slot_cnt[8];
        uint32_t slot_id[8];
    };
    struct InkPrepParams { uint32_t rows, in_stride, r_col_off, kv_ring, is_global, log_floor; float log_alpha; uint32_t slot_kv_stride, tree_base_pos; };
    struct InkFusedConvPrepParams {
        uint32_t rows, in_stride, r_col_off, kv_ring, prep_flags, log_floor;
        float log_alpha;
        uint32_t slot_kv_stride, tree_base_pos;
        uint32_t k_stride, k_col_off, v_stride, v_col_off;
        uint32_t conv_flags, n_slots, rows_per_slot;
        uint32_t slot_off[8], slot_cnt[8], slot_id[8];
    };
    struct InkAttnParams { uint32_t rows, in_stride, gate_col_off, sink_col_off, kv_ring, window, num_splits, slot_kv_stride, tree_base_pos, tree_br_off[4]; };
    struct InkFlashParams { uint32_t L, start_pos, in_stride, gate_col_off, sink_col_off, kv_ring, window, slot_kv_off, q_stride_rows, q_row_off; };
    struct InkGemmParams { uint32_t M, N, K, flags; };
    struct InkArgmaxParams { uint32_t M, V; };
    struct InkRouteParams { uint32_t M, H, E, top_k; float route_scale; };
    struct InkFusedRouteBucketParams { uint32_t M, SK, grid_x_gu, grid_x_down; float route_scale; };
    struct InkBucketParams { uint32_t num_routes, num_experts, grid_x_gu, grid_x_down; };
    struct InkNaxBucketParams { uint32_t num_routes, grid_x_gu, grid_x_down, _pad; };
    struct InkMoeParams { uint32_t M, N, K, top_k; };
    struct InkDsparkFuseParams { uint32_t count, stride_m, row_off, n_taps; };
    struct InkDsparkSplitParams { uint32_t rows, mode; };
    struct InkDsparkQkvParams { uint32_t rows, base_pos, kv_ring, mode, batched_blk; uint32_t slot_base_pos[8]; };
    struct InkDsparkAttnParams { uint32_t block_size, committed, kv_ring, window, n_slots; uint32_t slot_committed[8]; uint32_t slot_phys[8]; };
    struct InkElemParams { uint32_t count, H; };
    struct InkMarkovRnnParams { uint32_t step, use_buf_tok, tok_id, _pad; };
    struct InkMarkovLogitsParams { uint32_t V, step, n_groups, _pad; };
    struct InkQ4Params { uint32_t M, N, K, _pad; };

    InkConvParams make_conv_params(uint32_t M, uint32_t rows_per_slot, uint32_t C, uint32_t x_stride,
                                   uint32_t x_col_off, uint32_t flags, uint32_t n_slots,
                                   const VarSlotLayout* var_lay, const TreeVerifyLayout* tree_lay = nullptr) const {
        const bool use_var  = (var_lay && var_lay->enabled);
        const bool use_tree = (!use_var && tree_lay && tree_lay->enabled);
        InkConvParams cp{};
        cp.L = use_var ? M : rows_per_slot;
        cp.C = C; cp.x_stride = x_stride; cp.x_col_off = x_col_off;
        cp.flags = flags | (use_var ? 32u : 0u) | (use_tree ? 64u : 0u);
        cp.state_stride = 3u * C; cp.n_slots = n_slots; cp.rows_per_slot = rows_per_slot;
        if (use_var) {
            for (uint32_t i = 0; i < 8u; ++i) {
                cp.slot_off[i] = var_lay->off[i];
                cp.slot_cnt[i] = var_lay->cnt[i];
                cp.slot_id[i]  = var_lay->id[i];
            }
        } else if (use_tree) {
            for (uint32_t i = 0; i < 4u; ++i) cp.slot_off[i] = tree_lay->br_off[i];
        }
        return cp;
    }

    void encode_bf16_linear(uint64_t x_addr, uint64_t w_addr, uint64_t y_addr, uint32_t M, uint32_t N, uint32_t K, bool allow_sk = true, bool force_nax = false) {
        InkGemmParams gp{M, N, K, 0};
        uint64_t pa = mm_push_constants(ctx, &gp, sizeof(gp));
        mm_argtable_set_addr(at, 0, x_addr);
        mm_argtable_set_addr(at, 1, w_addr);
        mm_argtable_set_addr(at, 2, y_addr);
        mm_argtable_set_addr(at, 3, pa);
        mm_enc_set_argtable(ctx, at);
        if (!force_nax && M == 1u) {
            mm_enc_set_pipeline(ctx, p_gemv_bf16_b1);
            mm_enc_dispatch_tg(ctx, (N + 7u) >> 3, 1, 1, 128, 1, 1);
        } else if (!force_nax && M <= 4u) {
            mm_enc_set_pipeline(ctx, p_gemv_bf16_mb4);
            mm_enc_dispatch_tg(ctx, (N + 7u) >> 3, 1, 1, 128, 1, 1);
        } else if (!force_nax && M <= 8u) {
            mm_enc_set_pipeline(ctx, p_gemv_bf16_mb58);
            mm_enc_dispatch_tg(ctx, (N + 3u) >> 2, 1, 1, 128, 1, 1);
        } else if (M <= 16u) {
            if (allow_sk && N <= 4608u && K >= 4608u) {
                uint32_t SK = (N <= 1056u) ? 8u : 4u;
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

                InkGemmParams rp{M, N, SK, 0u};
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
        } else if (M <= 32u) {
            if (allow_sk && N <= 4608u && K >= 4608u) {
                uint32_t SK = (N <= 1056u) ? 8u : 4u;
                InkGemmParams skp{M, N, K, SK};
                uint64_t psk = mm_push_constants(ctx, &skp, sizeof(skp));
                mm_enc_set_pipeline(ctx, p_gemm_bf16_nax_sk_m32);
                mm_argtable_set_addr(at, 0, x_addr);
                mm_argtable_set_addr(at, 1, w_addr);
                mm_argtable_set_addr(at, 2, sk_partial.gpu_addr);
                mm_argtable_set_addr(at, 3, psk);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (N + 31u) >> 5, SK, (M + 31u) >> 5, 128, 1, 1);
                mm_enc_barrier(ctx);

                InkGemmParams rp{M, N, SK, 0u};
                uint64_t pr = mm_push_constants(ctx, &rp, sizeof(rp));
                mm_enc_set_pipeline(ctx, p_sk_reduce);
                mm_argtable_set_addr(at, 0, sk_partial.gpu_addr);
                mm_argtable_set_addr(at, 1, y_addr);
                mm_argtable_set_addr(at, 2, pr);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (M * N + 255u) >> 8, 1, 1, 256, 1, 1);
            } else {
                mm_enc_set_pipeline(ctx, p_gemm_bf16_nax_m32);
                mm_enc_dispatch_tg(ctx, (N + 63u) >> 6, (M + 31u) >> 5, 1, 128, 1, 1);
            }
        } else {
            mm_enc_set_pipeline(ctx, p_gemm_bf16_nax_m64);
            mm_enc_dispatch_tg(ctx, (N + 63u) >> 6, (M + 127u) >> 7, 1, 128, 1, 1);
        }
    }

    void encode_layer(uint32_t l, uint32_t M, uint32_t n_slots, uint32_t rows_per_slot,
                      uint32_t base_slot, bool is_prefill, uint32_t prefill_start_pos,
                      bool save_xp, bool capture_dspark, bool capture_diag, uint32_t max_pos_in_batch,
                      const VarSlotLayout* var_lay = nullptr, const TreeVerifyLayout* tree_lay = nullptr,
                      uint32_t ckpt_local = 0u) {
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

        // 2 & 3. QKV/R/Gate/Sink projections + K/V short/dynamic conv + Q/K/V/R L2-clip & KV write
        // Wave 2: Fused ink_conv_qkv_prep (64..512 TGs) kills 48 barriers + 96 dispatches + k/v_conv_out DRAM!
        const bool use_var   = (var_lay && var_lay->enabled);
        const bool tree_mode = (!use_var && tree_lay && tree_lay->enabled);
        const bool par_conv  = (!use_var && !save_xp && n_slots == 1u && rows_per_slot >= 64u);
        const bool c4_nax    = (n_slots > 1u && M >= 2u && M <= 32u);
        uint32_t in_stride, r_off, gate_off, sink_off;
        size_t conv_st_off = use_var ? 0ull : ((size_t)base_slot * 3u * 1024u * 4ull);
        uint32_t kv_ring = lw.is_global ? MAX_GLOBAL_CTX : SWA_RING;
        uint32_t slot_kv_stride = HKV * kv_ring * HD;
        const bool use_var_pf = (is_prefill && use_var);
        const bool use_flash_attn = (is_prefill && !use_var && M >= 16u) && !(use_split_warm_tail && M <= 32u && prefill_start_pos >= 1024u);
        uint32_t prep_flags = (lw.is_global ? 1u : 0u) | ((use_flash_attn || use_var_pf) ? 2u : 0u) | (tree_mode ? 4u : 0u);

        if (!lw.is_global) {
            in_stride = 15152u; r_off = 8192u; gate_off = 8960u; sink_off = 15104u;
            encode_bf16_linear(norm_q.gpu_addr, lw.in_proj.gpu_addr, in_proj_out.gpu_addr, M, 15152u, H, true, c4_nax);
            mm_enc_barrier(ctx);
        } else {
            in_stride = 13104u; r_off = 6144u; gate_off = 6912u; sink_off = 13056u;
            encode_bf16_linear(norm_q.gpu_addr, lw.q_proj.gpu_addr, in_proj_out.gpu_addr, M, 13104u, H, false, c4_nax);
            encode_bf16_linear(norm_k.gpu_addr, lw.k_proj.gpu_addr, k_proj_out.gpu_addr, M, 1056u, H, false, c4_nax);
            encode_bf16_linear(norm_v.gpu_addr, lw.v_proj.gpu_addr, v_proj_out.gpu_addr, M, 1056u, H, false, c4_nax);
            mm_enc_barrier(ctx);
        }

        if (use_fuse_conv_qkv && !par_conv) {
            InkFusedConvPrepParams fp{};
            fp.rows = M; fp.in_stride = in_stride; fp.r_col_off = r_off;
            fp.kv_ring = kv_ring; fp.prep_flags = prep_flags;
            fp.log_floor = 8192u; fp.log_alpha = 0.1f;
            fp.slot_kv_stride = slot_kv_stride;
            fp.tree_base_pos = tree_mode ? tree_lay->base_pos : 0u;
            if (!lw.is_global) {
                fp.k_stride = in_stride; fp.k_col_off = 6144u;
                fp.v_stride = in_stride; fp.v_col_off = 7168u;
            } else {
                fp.k_stride = 1056u; fp.k_col_off = 0u;
                fp.v_stride = 1056u; fp.v_col_off = 0u;
            }
            fp.conv_flags = (save_xp ? 16u : 0u) | (use_var ? 32u : 0u) | (tree_mode ? 64u : 0u);
            fp.n_slots = n_slots; fp.rows_per_slot = rows_per_slot;
            if (use_var) {
                for (uint32_t i = 0; i < 8u; ++i) {
                    fp.slot_off[i] = var_lay->off[i];
                    fp.slot_cnt[i] = var_lay->cnt[i];
                    fp.slot_id[i]  = var_lay->id[i];
                }
            } else if (tree_mode) {
                for (uint32_t i = 0; i < 4u; ++i) fp.slot_off[i] = tree_lay->br_off[i];
            }
            uint64_t pa = mm_push_constants(ctx, &fp, sizeof(fp));
            mm_enc_set_pipeline(ctx, p_conv_qkv_prep);
            mm_argtable_set_addr(at, 0, in_proj_out.gpu_addr);
            mm_argtable_set_addr(at, 1, lw.is_global ? k_proj_out.gpu_addr : in_proj_out.gpu_addr);
            mm_argtable_set_addr(at, 2, lw.is_global ? v_proj_out.gpu_addr : in_proj_out.gpu_addr);
            mm_argtable_set_addr(at, 3, lw.k_sconv.gpu_addr);
            mm_argtable_set_addr(at, 4, lw.v_sconv.gpu_addr);
            mm_argtable_set_addr(at, 5, k_conv_st[l].gpu_addr + conv_st_off);
            mm_argtable_set_addr(at, 6, v_conv_st[l].gpu_addr + conv_st_off);
            mm_argtable_set_addr(at, 7, xp_k[l].gpu_addr);
            mm_argtable_set_addr(at, 8, xp_v[l].gpu_addr);
            mm_argtable_set_addr(at, 9, lw.q_scale.gpu_addr);
            mm_argtable_set_addr(at, 10, lw.r_scale.gpu_addr);
            mm_argtable_set_addr(at, 11, row_pos_buf.gpu_addr);
            mm_argtable_set_addr(at, 12, row_slot_buf.gpu_addr);
            mm_argtable_set_addr(at, 13, q_buf.gpu_addr);
            mm_argtable_set_addr(at, 14, r_buf.gpu_addr);
            mm_argtable_set_addr(at, 15, k_cache[l].gpu_addr);
            mm_argtable_set_addr(at, 16, v_cache[l].gpu_addr);
            mm_argtable_set_addr(at, 17, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, std::max(M, n_slots), 64, 1, 128, 1, 1);
            mm_enc_barrier(ctx);
        } else {
            if (!lw.is_global) {
                InkConvParams cp_k = make_conv_params(M, rows_per_slot, 1024u, in_stride, 6144u, (save_xp ? 16u : 0u), n_slots, var_lay, tree_lay);
                if (par_conv) cp_k.slot_off[0] = ckpt_local;
                uint64_t pk = mm_push_constants(ctx, &cp_k, sizeof(cp_k));
                mm_enc_set_pipeline(ctx, par_conv ? p_short_conv_prefill : p_short_conv);
                mm_argtable_set_addr(at, 0, in_proj_out.gpu_addr);
                mm_argtable_set_addr(at, 1, lw.k_sconv.gpu_addr);
                mm_argtable_set_addr(at, 2, k_conv_st[l].gpu_addr + conv_st_off);
                mm_argtable_set_addr(at, 3, in_proj_out.gpu_addr);
                mm_argtable_set_addr(at, 4, k_conv_out.gpu_addr);
                mm_argtable_set_addr(at, 5, xp_k[l].gpu_addr);
                mm_argtable_set_addr(at, 6, pk);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 1024u / 64u, par_conv ? ((rows_per_slot + 63u) >> 6) : n_slots, 1, 64, 1, 1);

                InkConvParams cp_v = make_conv_params(M, rows_per_slot, 1024u, in_stride, 7168u, 2u | (save_xp ? 16u : 0u), n_slots, var_lay, tree_lay);
                if (par_conv) cp_v.slot_off[0] = ckpt_local;
                uint64_t pv = mm_push_constants(ctx, &cp_v, sizeof(cp_v));
                mm_argtable_set_addr(at, 1, lw.v_sconv.gpu_addr);
                mm_argtable_set_addr(at, 2, v_conv_st[l].gpu_addr + conv_st_off);
                mm_argtable_set_addr(at, 4, v_conv_out.gpu_addr);
                mm_argtable_set_addr(at, 5, xp_v[l].gpu_addr);
                mm_argtable_set_addr(at, 6, pv);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 1024u / 64u, par_conv ? ((rows_per_slot + 63u) >> 6) : n_slots, 1, 64, 1, 1);
                mm_enc_barrier(ctx);
            } else {
                InkConvParams cp_k = make_conv_params(M, rows_per_slot, 1024u, 1056u, 0u, (save_xp ? 16u : 0u), n_slots, var_lay, tree_lay);
                if (par_conv) cp_k.slot_off[0] = ckpt_local;
                uint64_t pk = mm_push_constants(ctx, &cp_k, sizeof(cp_k));
                mm_enc_set_pipeline(ctx, par_conv ? p_dynamic_conv_prefill : p_dynamic_conv);
                mm_argtable_set_addr(at, 0, k_proj_out.gpu_addr);
                mm_argtable_set_addr(at, 1, lw.k_sconv.gpu_addr);
                mm_argtable_set_addr(at, 2, k_conv_st[l].gpu_addr + conv_st_off);
                mm_argtable_set_addr(at, 3, k_conv_out.gpu_addr);
                mm_argtable_set_addr(at, 4, xp_k[l].gpu_addr);
                mm_argtable_set_addr(at, 5, pk);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 1024u / 64u, par_conv ? ((rows_per_slot + 63u) >> 6) : n_slots, 1, 64, 1, 1);

                InkConvParams cp_v = make_conv_params(M, rows_per_slot, 1024u, 1056u, 0u, 2u | (save_xp ? 16u : 0u), n_slots, var_lay, tree_lay);
                if (par_conv) cp_v.slot_off[0] = ckpt_local;
                uint64_t pv = mm_push_constants(ctx, &cp_v, sizeof(cp_v));
                mm_argtable_set_addr(at, 0, v_proj_out.gpu_addr);
                mm_argtable_set_addr(at, 1, lw.v_sconv.gpu_addr);
                mm_argtable_set_addr(at, 2, v_conv_st[l].gpu_addr + conv_st_off);
                mm_argtable_set_addr(at, 3, v_conv_out.gpu_addr);
                mm_argtable_set_addr(at, 4, xp_v[l].gpu_addr);
                mm_argtable_set_addr(at, 5, pv);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 1024u / 64u, par_conv ? ((rows_per_slot + 63u) >> 6) : n_slots, 1, 64, 1, 1);
                mm_enc_barrier(ctx);
            }
            if (par_conv) {
                mm_enc_copy_buf(ctx, xp_k[l].buf, xp_k[l].offset, k_conv_st[l].buf, k_conv_st[l].offset + conv_st_off, 3ull * 1024ull * 4ull);
                mm_enc_copy_buf(ctx, xp_v[l].buf, xp_v[l].offset, v_conv_st[l].buf, v_conv_st[l].offset + conv_st_off, 3ull * 1024ull * 4ull);
                if (ckpt_local > 0u) {
                    mm_enc_copy_buf(ctx, xp_k[l].buf, xp_k[l].offset + 3ull * 1024ull * 4ull, ckpt_k[l].buf, ckpt_k[l].offset, 3ull * 1024ull * 4ull);
                    mm_enc_copy_buf(ctx, xp_v[l].buf, xp_v[l].offset + 3ull * 1024ull * 4ull, ckpt_v[l].buf, ckpt_v[l].offset, 3ull * 1024ull * 4ull);
                }
            }
            InkPrepParams pp{M, in_stride, r_off, kv_ring, prep_flags, 8192u, 0.1f, slot_kv_stride, tree_mode ? tree_lay->base_pos : 0u};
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
        if (use_var_pf) {
            for (uint32_t r = 0u; r < n_slots; ++r) {
                uint32_t r_off = var_lay->off[r];
                uint32_t r_cnt = var_lay->cnt[r];
                uint32_t r_sid = var_lay->id[r];
                uint32_t r_sp  = var_lay->start_pos[r];
                InkFlashParams fp{r_cnt, r_sp, in_stride, gate_off, sink_off, kv_ring,
                                  lw.is_global ? 0u : SWA_WIN, r_sid * slot_kv_stride, M, r_off};
                uint64_t pa = mm_push_constants(ctx, &fp, sizeof(fp));
                mm_enc_set_pipeline(ctx, p_attn_prefill_flash_nax);
                mm_argtable_set_addr(at, 0, q_buf.gpu_addr);
                mm_argtable_set_addr(at, 1, r_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, lw.rel_proj.gpu_addr);
                mm_argtable_set_addr(at, 3, k_cache[l].gpu_addr);
                mm_argtable_set_addr(at, 4, v_cache[l].gpu_addr);
                mm_argtable_set_addr(at, 5, in_proj_out.gpu_addr + (uint64_t)r_off * in_stride * 2ull);
                mm_argtable_set_addr(at, 6, attn_out.gpu_addr + (uint64_t)r_off * 6144ull * 2ull);
                mm_argtable_set_addr(at, 7, pa);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (r_cnt + 31u) / 32u, HQ, 1, 128, 1, 1);
            }
            mm_enc_barrier(ctx);
        } else if (use_flash_attn) {
            const bool v4 = (use_flash_v4 && M >= 64u);
            InkFlashParams fp{M, prefill_start_pos, in_stride, gate_off, sink_off, kv_ring,
                              lw.is_global ? 0u : SWA_WIN, base_slot * slot_kv_stride, 0u, 0u};
            uint64_t pa = mm_push_constants(ctx, &fp, sizeof(fp));
            mm_enc_set_pipeline(ctx, v4 ? p_attn_prefill_flash_v4 : p_attn_prefill_flash_nax);
            mm_argtable_set_addr(at, 0, q_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, r_buf.gpu_addr);
            mm_argtable_set_addr(at, 2, lw.rel_proj.gpu_addr);
            mm_argtable_set_addr(at, 3, k_cache[l].gpu_addr);
            mm_argtable_set_addr(at, 4, v_cache[l].gpu_addr);
            mm_argtable_set_addr(at, 5, in_proj_out.gpu_addr);
            mm_argtable_set_addr(at, 6, attn_out.gpu_addr);
            mm_argtable_set_addr(at, 7, pa);
            mm_enc_set_argtable(ctx, at);
            if (v4) mm_enc_dispatch_tg(ctx, (M + 63u) / 64u, HQ, 1, 256, 1, 1);
            else    mm_enc_dispatch_tg(ctx, (M + 31u) / 32u, HQ, 1, 128, 1, 1);
            mm_enc_barrier(ctx);
        } else {
            uint32_t eff_ctx = lw.is_global ? (max_pos_in_batch + 1u) : std::min(max_pos_in_batch + 1u, SWA_WIN);
            uint32_t n_splits = 1u;
            if (eff_ctx >= 1024u && M <= 32u) {
                n_splits = std::min<uint32_t>(MAX_SPLITS, std::max<uint32_t>(2u, eff_ctx / 512u));
                uint32_t max_tg = (M <= 16u) ? 128u : 512u;
                if (M * 8u * n_splits > max_tg) n_splits = std::max<uint32_t>(1u, max_tg / (M * 8u));
            }
            InkAttnParams ap{M, in_stride, gate_off, sink_off, kv_ring, lw.is_global ? 0u : SWA_WIN, n_splits, slot_kv_stride,
                             tree_mode ? tree_lay->base_pos : 0u,
                             {tree_mode ? tree_lay->br_off[0] : 0u, tree_mode ? tree_lay->br_off[1] : 0u,
                              tree_mode ? tree_lay->br_off[2] : 0u, tree_mode ? tree_lay->br_off[3] : 0u}};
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
        // Wave 2: Fused o_proj + attn_sconv (1152 TGs, -48 barriers) for M<=8 (!c4_nax); Split-K NAX for M=9..32 or c4_nax!
        if ((M >= 9u && M <= 32u) || c4_nax) {
            constexpr uint32_t SK = 4u;
            InkGemmParams skp{M, H, 6144u, SK};
            uint64_t psk = mm_push_constants(ctx, &skp, sizeof(skp));
            mm_enc_set_pipeline(ctx, (M > 16u) ? p_gemm_bf16_nax_sk_m32 : p_gemm_bf16_nax_sk);
            mm_argtable_set_addr(at, 0, attn_out.gpu_addr);
            mm_argtable_set_addr(at, 1, lw.o_proj.gpu_addr);
            mm_argtable_set_addr(at, 2, sk_partial.gpu_addr);
            mm_argtable_set_addr(at, 3, psk);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (H + 31u) >> 5, SK, (M > 16u) ? ((M + 31u) >> 5) : ((M + 15u) >> 4), 128, 1, 1);
            mm_enc_barrier(ctx);

            uint32_t flags = (is_boundary ? 0u : 8u) | (save_xp ? 16u : 0u);
            size_t st_off = use_var ? 0ull : ((size_t)base_slot * 3u * H * 4ull);
            InkConvParams cp = make_conv_params(M, rows_per_slot, H, SK, 0u, flags, n_slots, var_lay, tree_lay);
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
        } else if (use_fuse_o_sconv && M <= 8u) {
            uint32_t flags = (is_boundary ? 0u : 8u) | (save_xp ? 16u : 0u);
            size_t st_off = use_var ? 0ull : ((size_t)base_slot * 3u * H * 4ull);
            InkConvParams cp = make_conv_params(M, rows_per_slot, H, H, 0u, flags, n_slots, var_lay, tree_lay);
            uint64_t pa = mm_push_constants(ctx, &cp, sizeof(cp));
            mm_enc_set_pipeline(ctx, (M == 1u) ? p_o_sconv_b1 : p_o_sconv_mb);
            mm_argtable_set_addr(at, 0, attn_out.gpu_addr);
            mm_argtable_set_addr(at, 1, lw.o_proj.gpu_addr);
            mm_argtable_set_addr(at, 2, lw.attn_sconv.gpu_addr);
            mm_argtable_set_addr(at, 3, attn_conv_st[l].gpu_addr + st_off);
            mm_argtable_set_addr(at, 4, h_buf.gpu_addr);
            mm_argtable_set_addr(at, 5, res_buf.gpu_addr);
            mm_argtable_set_addr(at, 6, xp_attn[l].gpu_addr);
            mm_argtable_set_addr(at, 7, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (H + 3u) >> 2, 1, 1, 128, 1, 1);
            mm_enc_barrier(ctx);
        } else {
            encode_bf16_linear(attn_out.gpu_addr, lw.o_proj.gpu_addr, o_out.gpu_addr, M, H, 6144u);
            mm_enc_barrier(ctx);
            uint32_t flags = 2u | (is_boundary ? 0u : 8u) | (save_xp ? 16u : 0u); // out=f32, res=bf16 if !boundary
            size_t st_off = use_var ? 0ull : ((size_t)base_slot * 3u * H * 4ull);
            InkConvParams cp = make_conv_params(M, rows_per_slot, H, H, 0u, flags, n_slots, var_lay, tree_lay);
            if (par_conv) cp.slot_off[0] = ckpt_local;
            uint64_t pa = mm_push_constants(ctx, &cp, sizeof(cp));
            mm_enc_set_pipeline(ctx, par_conv ? p_short_conv_prefill : p_short_conv);
            mm_argtable_set_addr(at, 0, o_out.gpu_addr);
            mm_argtable_set_addr(at, 1, lw.attn_sconv.gpu_addr);
            mm_argtable_set_addr(at, 2, attn_conv_st[l].gpu_addr + st_off);
            mm_argtable_set_addr(at, 3, h_buf.gpu_addr);
            mm_argtable_set_addr(at, 4, res_buf.gpu_addr);
            mm_argtable_set_addr(at, 5, xp_attn[l].gpu_addr);
            mm_argtable_set_addr(at, 6, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (H + 63u) / 64u, par_conv ? ((rows_per_slot + 63u) >> 6) : n_slots, 1, 64, 1, 1);
            mm_enc_barrier(ctx);
            if (par_conv) {
                mm_enc_copy_buf(ctx, xp_attn[l].buf, xp_attn[l].offset, attn_conv_st[l].buf, attn_conv_st[l].offset + st_off, 3ull * H * 4ull);
                if (ckpt_local > 0u) {
                    mm_enc_copy_buf(ctx, xp_attn[l].buf, xp_attn[l].offset + 3ull * H * 4ull, ckpt_attn[l].buf, ckpt_attn[l].offset, 3ull * H * 4ull);
                }
            }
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
                mm_enc_dispatch_tg(ctx, (H + 7u) >> 3, TOP_K, 1, 128, 1, 1);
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
                mm_enc_dispatch_tg(ctx, (H + 7u) >> 3, TOP_K, 1, 128, 1, 1);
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
            mm_enc_set_pipeline(ctx, use_grp4 ? p_router_select_tiles4 : p_router_select_buckets);
            mm_argtable_set_addr(at, 0, rtr_src);
            mm_argtable_set_addr(at, 1, lw.router_b.gpu_addr);
            mm_argtable_set_addr(at, 2, router_ids.gpu_addr);
            mm_argtable_set_addr(at, 3, router_w.gpu_addr);
            mm_argtable_set_addr(at, 4, use_grp4 ? nax_tiles_buf.gpu_addr : moe_offsets.gpu_addr);
            mm_argtable_set_addr(at, 5, moe_sorted.gpu_addr);
            mm_argtable_set_addr(at, 6, ind_gu.gpu_addr);
            mm_argtable_set_addr(at, 7, ind_down.gpu_addr);
            mm_argtable_set_addr(at, 8, pf);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);

            if (!lw.is_mxfp8) {
                mm_enc_set_pipeline(ctx, use_grp4 ? p_moe_gu_nv_grp4 : p_moe_gu_nv_grp);
                mm_argtable_set_addr(at, 0, norm_q.gpu_addr);
                mm_argtable_set_addr(at, 1, use_grp4 ? nax_tiles_buf.gpu_addr : moe_offsets.gpu_addr);
                mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr);
                mm_argtable_set_addr(at, 3, lw.w13_w.gpu_addr);
                mm_argtable_set_addr(at, 4, lw.w13_s.gpu_addr);
                mm_argtable_set_addr(at, 5, lw.phi13.gpu_addr);
                mm_argtable_set_addr(at, 6, moe_mid.gpu_addr);
                mm_argtable_set_addr(at, 7, p_gu);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg_indirect(ctx, ind_gu.gpu_addr, 128, 1, 1);
                mm_enc_barrier(ctx);

                mm_enc_set_pipeline(ctx, use_grp4 ? p_moe_dn_nv_grp4 : p_moe_dn_nv_grp);
                mm_argtable_set_addr(at, 0, moe_mid.gpu_addr);
                mm_argtable_set_addr(at, 1, use_grp4 ? nax_tiles_buf.gpu_addr : moe_offsets.gpu_addr);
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
                mm_enc_set_pipeline(ctx, use_grp4 ? p_moe_gu_mx_grp4 : p_moe_gu_mx_grp);
                mm_argtable_set_addr(at, 0, norm_q.gpu_addr);
                mm_argtable_set_addr(at, 1, use_grp4 ? nax_tiles_buf.gpu_addr : moe_offsets.gpu_addr);
                mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr);
                mm_argtable_set_addr(at, 3, lw.w13_w.gpu_addr);
                mm_argtable_set_addr(at, 4, lw.w13_s.gpu_addr);
                mm_argtable_set_addr(at, 5, moe_mid.gpu_addr);
                mm_argtable_set_addr(at, 6, p_gu);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg_indirect(ctx, ind_gu.gpu_addr, 128, 1, 1);
                mm_enc_barrier(ctx);

                mm_enc_set_pipeline(ctx, use_grp4 ? p_moe_dn_mx_grp4 : p_moe_dn_mx_grp);
                mm_argtable_set_addr(at, 0, moe_mid.gpu_addr);
                mm_argtable_set_addr(at, 1, use_grp4 ? nax_tiles_buf.gpu_addr : moe_offsets.gpu_addr);
                mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr);
                mm_argtable_set_addr(at, 3, lw.w2_w.gpu_addr);
                mm_argtable_set_addr(at, 4, lw.w2_s.gpu_addr);
                mm_argtable_set_addr(at, 5, moe_down.gpu_addr);
                mm_argtable_set_addr(at, 6, p_dn);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg_indirect(ctx, ind_down.gpu_addr, 128, 1, 1);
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

            if (use_moe_seg128) {
                // Move 37 R5: Direct-Gather BM=128 BN=64 BK=128 Ws[64*136] 8-SG NAX MoE (ZERO gather pass!)
                InkNaxBucketParams nbp{M * TOP_K, (INTER + 31u) >> 5, (H + 63u) >> 6, 0u};
                uint64_t pnb = mm_push_constants(ctx, &nbp, sizeof(nbp));
                mm_enc_set_pipeline(ctx, p_nax_tiles128);
                mm_argtable_set_addr(at, 0, router_ids.gpu_addr);
                mm_argtable_set_addr(at, 1, moe_sorted.gpu_addr);
                mm_argtable_set_addr(at, 2, nax_tiles_buf.gpu_addr);
                mm_argtable_set_addr(at, 3, ind_gu.gpu_addr);
                mm_argtable_set_addr(at, 4, ind_down.gpu_addr);
                mm_argtable_set_addr(at, 5, pnb);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);

                if (!lw.is_mxfp8) {
                    MMPipeline* p_gu_s = (moe_seg128_mode == 3) ? p_moe_gu_nv_seg128_k64
                                       : (moe_seg128_mode == 2) ? p_moe_gu_nv_seg128_swiz : p_moe_gu_nv_seg128;
                    MMPipeline* p_dn_s = (moe_seg128_mode == 3) ? p_moe_dn_nv_seg128_k64
                                       : (moe_seg128_mode == 2) ? p_moe_dn_nv_seg128_swiz : p_moe_dn_nv_seg128;
                    mm_enc_set_pipeline(ctx, p_gu_s);
                    mm_argtable_set_addr(at, 0, norm_q.gpu_addr);
                    mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                    mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr);
                    mm_argtable_set_addr(at, 3, lw.w13_w.gpu_addr);
                    mm_argtable_set_addr(at, 4, lw.w13_s.gpu_addr);
                    mm_argtable_set_addr(at, 5, lw.phi13.gpu_addr);
                    mm_argtable_set_addr(at, 6, moe_mid.gpu_addr);
                    mm_argtable_set_addr(at, 7, p_gu);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg_indirect(ctx, ind_gu.gpu_addr, 256, 1, 1);
                    mm_enc_barrier(ctx);

                    mm_enc_set_pipeline(ctx, p_dn_s);
                    mm_argtable_set_addr(at, 0, moe_mid.gpu_addr);
                    mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                    mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr);
                    mm_argtable_set_addr(at, 3, lw.w2_w.gpu_addr);
                    mm_argtable_set_addr(at, 4, lw.w2_s.gpu_addr);
                    mm_argtable_set_addr(at, 5, lw.phi2.gpu_addr);
                    mm_argtable_set_addr(at, 6, moe_down.gpu_addr);
                    mm_argtable_set_addr(at, 7, p_dn);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg_indirect(ctx, ind_down.gpu_addr, 256, 1, 1);
                    mm_enc_barrier(ctx);
                } else {
                    MMPipeline* p_gu_m = (moe_seg128_mode >= 2) ? p_moe_gu_mx_seg128_swiz : p_moe_gu_mx_seg128;
                    MMPipeline* p_dn_m = (moe_seg128_mode >= 2) ? p_moe_dn_mx_seg128_swiz : p_moe_dn_mx_seg128;
                    mm_enc_set_pipeline(ctx, p_gu_m);
                    mm_argtable_set_addr(at, 0, norm_q.gpu_addr);
                    mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                    mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr);
                    mm_argtable_set_addr(at, 3, lw.w13_w.gpu_addr);
                    mm_argtable_set_addr(at, 4, lw.w13_s.gpu_addr);
                    mm_argtable_set_addr(at, 5, moe_mid.gpu_addr);
                    mm_argtable_set_addr(at, 6, p_gu);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg_indirect(ctx, ind_gu.gpu_addr, 256, 1, 1);
                    mm_enc_barrier(ctx);

                    mm_enc_set_pipeline(ctx, p_dn_m);
                    mm_argtable_set_addr(at, 0, moe_mid.gpu_addr);
                    mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                    mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr);
                    mm_argtable_set_addr(at, 3, lw.w2_w.gpu_addr);
                    mm_argtable_set_addr(at, 4, lw.w2_s.gpu_addr);
                    mm_argtable_set_addr(at, 5, moe_down.gpu_addr);
                    mm_argtable_set_addr(at, 6, p_dn);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg_indirect(ctx, ind_down.gpu_addr, 256, 1, 1);
                    mm_enc_barrier(ctx);
                }
            } else {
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
                    mm_enc_set_pipeline(ctx, use_nax64_sb ? p_moe_gu_nv_nax64_sb : p_moe_gu_nv_nax);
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

                    mm_enc_set_pipeline(ctx, use_nax64_sb ? p_moe_dn_nv_nax64_sb : p_moe_dn_nv_nax);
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
                    mm_enc_set_pipeline(ctx, use_nax64_sb ? p_moe_gu_mx_nax64_sb : p_moe_gu_mx_nax);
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

                    mm_enc_set_pipeline(ctx, use_nax64_sb ? p_moe_dn_mx_nax64_sb : p_moe_dn_mx_nax);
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
        }

        // 9. Top-8 combine + mlp_sconv + F32 residual add -> BF16 h_buf
        // Wave 2: Fused p_moe_combine_sconv_prefill for M>=64 && par_conv kills 48 barriers + moe_out_f32 DRAM traffic!
        if (M >= 64u && par_conv && use_fuse_comb_prefill) {
            size_t st_off = (size_t)base_slot * 3u * H * 4ull;
            InkConvParams cp = make_conv_params(M, rows_per_slot, H, H, 0u, 0u, n_slots, var_lay, tree_lay);
            cp.slot_off[0] = ckpt_local;
            uint64_t pa = mm_push_constants(ctx, &cp, sizeof(cp));
            mm_enc_set_pipeline(ctx, p_moe_combine_sconv_prefill);
            mm_argtable_set_addr(at, 0, moe_down.gpu_addr);
            mm_argtable_set_addr(at, 1, router_w.gpu_addr);
            mm_argtable_set_addr(at, 2, lw.mlp_sconv.gpu_addr);
            mm_argtable_set_addr(at, 3, mlp_conv_st[l].gpu_addr + st_off);
            mm_argtable_set_addr(at, 4, res_buf.gpu_addr);
            mm_argtable_set_addr(at, 5, h_buf.gpu_addr);
            mm_argtable_set_addr(at, 6, xp_mlp[l].gpu_addr);
            mm_argtable_set_addr(at, 7, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (H + 63u) / 64u, (rows_per_slot + 63u) >> 6, 1, 64, 1, 1);
            mm_enc_barrier(ctx);
            mm_enc_copy_buf(ctx, xp_mlp[l].buf, xp_mlp[l].offset, mlp_conv_st[l].buf, mlp_conv_st[l].offset + st_off, 3ull * H * 4ull);
            if (ckpt_local > 0u) {
                mm_enc_copy_buf(ctx, xp_mlp[l].buf, xp_mlp[l].offset + 3ull * H * 4ull, ckpt_mlp[l].buf, ckpt_mlp[l].offset, 3ull * H * 4ull);
            }
        } else if (M >= 64u) {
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
            InkConvParams cp = make_conv_params(M, rows_per_slot, H, H, 0u, flags, n_slots, var_lay, tree_lay);
            if (par_conv) cp.slot_off[0] = ckpt_local;
            uint64_t pa = mm_push_constants(ctx, &cp, sizeof(cp));
            mm_enc_set_pipeline(ctx, par_conv ? p_short_conv_prefill : p_short_conv);
            mm_argtable_set_addr(at, 0, moe_out_f32.gpu_addr);
            mm_argtable_set_addr(at, 1, lw.mlp_sconv.gpu_addr);
            mm_argtable_set_addr(at, 2, mlp_conv_st[l].gpu_addr + st_off);
            mm_argtable_set_addr(at, 3, res_buf.gpu_addr);
            mm_argtable_set_addr(at, 4, h_buf.gpu_addr);
            mm_argtable_set_addr(at, 5, xp_mlp[l].gpu_addr);
            mm_argtable_set_addr(at, 6, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (H + 63u) / 64u, par_conv ? ((rows_per_slot + 63u) >> 6) : n_slots, 1, 64, 1, 1);
            mm_enc_barrier(ctx);
            if (par_conv) {
                mm_enc_copy_buf(ctx, xp_mlp[l].buf, xp_mlp[l].offset, mlp_conv_st[l].buf, mlp_conv_st[l].offset + st_off, 3ull * H * 4ull);
                if (ckpt_local > 0u) {
                    mm_enc_copy_buf(ctx, xp_mlp[l].buf, xp_mlp[l].offset + 3ull * H * 4ull, ckpt_mlp[l].buf, ckpt_mlp[l].offset, 3ull * H * 4ull);
                }
            }
        } else {
            uint32_t flags = (save_xp ? 16u : 0u);
            size_t st_off = use_var ? 0ull : ((size_t)base_slot * 3u * H * 4ull);
            InkConvParams cp = make_conv_params(M, rows_per_slot, H, H, 0u, flags, n_slots, var_lay, tree_lay);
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
    // `logits_mode`: 0 = none, 1 = last row only, 2 = all M rows, 3 = gather last row per slot (prefill_batch!)
    double forward_batch(const uint32_t* tok_ids, const uint32_t* positions, const uint32_t* slots,
                         uint32_t M, uint32_t n_slots, uint32_t rows_per_slot, uint32_t base_slot,
                         bool is_prefill, uint32_t prefill_start_pos, bool save_xp,
                         bool capture_dspark, uint32_t logits_mode, LayerDiag* out_diag = nullptr,
                         const VarSlotLayout* var_lay = nullptr, const TreeVerifyLayout* tree_lay = nullptr,
                         uint32_t ckpt_local = 0u, bool inline_flush_obs = false) {
        std::memcpy(tok_ids_buf.cpu_ptr, tok_ids, M * sizeof(uint32_t));
        std::memcpy(row_pos_buf.cpu_ptr, positions, M * sizeof(uint32_t));
        std::memcpy(row_slot_buf.cpu_ptr, slots, M * sizeof(uint32_t));
        uint32_t max_pos = 0;
        for (uint32_t i = 0; i < M; ++i) max_pos = std::max(max_pos, positions[i]);

        auto t0 = std::chrono::steady_clock::now();

        // --- SINGLE UNIFIED COMMAND BUFFER: [optional inline obs flush] + embed_norm + 48 layers + final norm + unembed + argmax ---
        mm_cmd_begin(ctx);
        mm_enc_begin(ctx);
        if (inline_flush_obs) {
            bool any_obs = false;
            for (uint32_t ps = 0; ps < MAX_SLOTS; ++ps) {
                if (!pending_obs_list[ps].valid) continue;
                PendingObs po = pending_obs_list[ps];
                pending_obs_list[ps].valid = false;
                encode_dspark_observe(po.slot, po.base_pos, po.stride_m, po.row_off, po.count);
                any_obs = true;
            }
            if (any_obs) mm_enc_barrier(ctx);
        }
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
                         save_xp, capture_dspark, out_diag != nullptr, max_pos, var_lay, tree_lay, ckpt_local);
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
            if (ckpt_local > 0u && weights.dspark.loaded) {
                mm_enc_barrier(ctx);
                InkDsparkFuseParams fp{1u, M, ckpt_local - 1u, 8u};
                uint64_t p_f = mm_push_constants(ctx, &fp, sizeof(fp));
                mm_enc_set_pipeline(ctx, p_dsp_fuse);
                mm_argtable_set_addr(at, 0, capture_taps.gpu_addr);
                mm_argtable_set_addr(at, 1, weights.dspark.alpha[5].gpu_addr);
                mm_argtable_set_addr(at, 2, weights.dspark.mk_dflare_norm.gpu_addr);
                mm_argtable_set_addr(at, 3, ckpt_dsp_f_rnn.gpu_addr);
                mm_argtable_set_addr(at, 4, p_f);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
            }
        }
        if (out_diag) {
            mm_enc_copy_buf(ctx, norm_q.buf, norm_q.offset + (size_t)(M - 1u) * H * 2ull,
                            diag_buf.buf, diag_buf.offset + 7ull * H * 2ull,
                            (size_t)H * 2ull);
        }

        if (logits_mode > 0u) {
            uint32_t lm_rows = (logits_mode == 1u) ? 1u : ((logits_mode == 3u && var_lay) ? n_slots : M);
            uint64_t x_addr = norm_q.gpu_addr + ((logits_mode == 1u) ? (uint64_t)(M - 1u) * H * 2ull : 0ull);
            if (logits_mode == 3u && var_lay) {
                for (uint32_t r = 0u; r < n_slots; ++r) {
                    uint32_t last_row = var_lay->off[r] + var_lay->cnt[r] - 1u;
                    mm_enc_copy_buf(ctx, norm_q.buf, norm_q.offset + (size_t)last_row * H * 2ull,
                                    norm_k.buf, norm_k.offset + (size_t)r * H * 2ull,
                                    (size_t)H * 2ull);
                }
                mm_enc_barrier(ctx);
                x_addr = norm_k.gpu_addr;
            }
            InkGemmParams gp{lm_rows, VOCAB, H, 1u /*softcap30*/};
            uint64_t pa = mm_push_constants(ctx, &gp, sizeof(gp));
            mm_argtable_set_addr(at, 0, x_addr);
            mm_argtable_set_addr(at, 1, weights.unembed.gpu_addr);
            mm_argtable_set_addr(at, 2, logits_buf.gpu_addr);
            mm_argtable_set_addr(at, 3, pa);
            mm_enc_set_argtable(ctx, at);
            // Move 37 R3: BM=32 unembed for lm_rows>16 reads 1.844 GB ONCE across M=17..32!
            if (lm_rows > 16u) {
                mm_enc_set_pipeline(ctx, p_unembed_nax_m32);
                mm_enc_dispatch_tg(ctx, (VOCAB + 63u) >> 6, (lm_rows + 31u) >> 5, 1, 128, 1, 1);
            } else {
                mm_enc_set_pipeline(ctx, p_unembed_nax);
                mm_enc_dispatch_tg(ctx, (VOCAB + 63u) >> 6, (lm_rows + 15u) >> 4, 1, 128, 1, 1);
            }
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
        size_t slot_off = (size_t)slot * HKV * DSP_CTX_RING * HD * 2ull;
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

            // 3+4. Fused Split-KV + k_norm_ctx + RoPE + write into ring-2048 dsp_ctx_k/v[dl] (-5 barriers!)
            InkDsparkQkvParams qp{count, base_pos, DSP_CTX_RING, 3u, 0u, {}};
            uint64_t p_q = mm_push_constants(ctx, &qp, sizeof(qp));
            mm_enc_set_pipeline(ctx, p_dsp_qkv_rope);
            mm_argtable_set_addr(at, 0, dsp_q.gpu_addr);
            mm_argtable_set_addr(at, 1, dsp_ctx_k_tmp.gpu_addr);
            mm_argtable_set_addr(at, 2, dsp_ctx_kv_raw.gpu_addr);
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

    // Unified Single-CB Batched DSpark Propose for 1..4 active streams (or 2..4 Tree Branches)!
    // Shares 1 weight read of all 5 Q4 DSpark layers + 1 weight read of Q4 unembed across ALL active streams!
    double dspark_propose_batch(const uint32_t* active_slots, const uint32_t* anchor_toks,
                                const uint32_t* anchor_pos, uint32_t n_active, uint32_t n_drafts,
                                uint32_t out_drafts[MAX_SLOTS][8], float out_confs[MAX_SLOTS][8],
                                uint32_t tree_br = 1u) {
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
        uint32_t m_tiles32 = (M_dsp + 31u) >> 5;
        auto enc_dsp_lin = [&](uint64_t x_addr, const ergo::Slice& bf_w, const Q4Mat& q4_w, uint64_t y_addr, uint32_t N, uint32_t K) {
            if (use_q4_dspark_layers) {
                if (N <= 4608u && K >= 6144u) {
                    uint32_t SK = 4u;
                    InkQ4Params qp{M_dsp, N, K, SK};
                    uint64_t pq = mm_push_constants(ctx, &qp, sizeof(qp));
                    mm_enc_set_pipeline(ctx, (M_dsp > 16u) ? p_gemm_q4_nax_sk_m32 : p_gemm_q4_nax_sk);
                    mm_argtable_set_addr(at, 0, x_addr);
                    mm_argtable_set_addr(at, 1, q4_w.w.gpu_addr);
                    mm_argtable_set_addr(at, 2, q4_w.s.gpu_addr);
                    mm_argtable_set_addr(at, 3, q4_w.b.gpu_addr);
                    mm_argtable_set_addr(at, 4, sk_partial.gpu_addr);
                    mm_argtable_set_addr(at, 5, pq);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, (N + 31u) >> 5, SK, (M_dsp > 16u) ? m_tiles32 : m_tiles, 128, 1, 1);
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
                    if (M_dsp > 16u) {
                        mm_enc_set_pipeline(ctx, p_gemm_q4_bf16_nax_m32);
                    } else {
                        mm_enc_set_pipeline(ctx, use_dsp_sb ? p_gemm_q4_bf16_nax_n32 : p_gemm_q4_bf16_nax);
                    }
                    mm_argtable_set_addr(at, 0, x_addr);
                    mm_argtable_set_addr(at, 1, q4_w.w.gpu_addr);
                    mm_argtable_set_addr(at, 2, q4_w.s.gpu_addr);
                    mm_argtable_set_addr(at, 3, q4_w.b.gpu_addr);
                    mm_argtable_set_addr(at, 4, y_addr);
                    mm_argtable_set_addr(at, 5, pq);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, (N + 63u) >> 6, (M_dsp > 16u) ? m_tiles32 : m_tiles, 1, 128, 1, 1);
                }
            } else {
                encode_bf16_linear(x_addr, bf_w.gpu_addr, y_addr, M_dsp, N, K);
            }
        };

        size_t slot0_off = (n_active == 1u) ? ((size_t)active_slots[0] * HKV * DSP_CTX_RING * HD * 2ull) : 0ull;
        InkDsparkQkvParams qp_blk{M_dsp, anchor_pos[0], 0u, 0u, (n_active > 1u) ? 1u : 0u, {}};
        InkDsparkAttnParams ap_blk{DSP_BLOCK, dsp_committed[active_slots[0]], DSP_CTX_RING, SWA_WIN - 1u, n_active, {}, {}};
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

            // qkv_blk [M_dsp, 8192] -> Move 37 R3: Fused Split-QKV + Q/K RMSNorm+RoPE + V copy in 1 dispatch!
            enc_dsp_lin(dsp_norm.gpu_addr, lw.qkv_blk, lw.q4_qkv_blk, dsp_qkv_raw.gpu_addr, 8192u, H);
            mm_enc_barrier(ctx);
            {
                InkDsparkQkvParams qp_fused = qp_blk;
                qp_fused.mode = 2u;
                uint64_t pq = mm_push_constants(ctx, &qp_fused, sizeof(qp_fused));
                mm_enc_set_pipeline(ctx, p_dsp_qkv_rope);
                mm_argtable_set_addr(at, 0, dsp_q.gpu_addr);
                mm_argtable_set_addr(at, 1, dsp_k.gpu_addr);
                mm_argtable_set_addr(at, 2, dsp_qkv_raw.gpu_addr);
                mm_argtable_set_addr(at, 3, lw.q_norm.gpu_addr);
                mm_argtable_set_addr(at, 4, lw.k_norm.gpu_addr);
                mm_argtable_set_addr(at, 5, dsp_ctx_k[dl].gpu_addr + slot0_off);
                mm_argtable_set_addr(at, 6, dsp_v.gpu_addr);
                mm_argtable_set_addr(at, 7, pq);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, M_dsp * 64u, 1, 1, 128, 1, 1);
                mm_enc_barrier(ctx);
            }

            // Move 37 R3: Block-Shared bidirectional attention (8 SGs = all 8 block rows share ONE KV load!)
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
                mm_enc_dispatch_tg(ctx, n_active * 48u, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }

            // o_proj -> resid += delta + post_attention_layernorm
            if (use_q4_dspark_layers) {
                constexpr uint32_t SK = 4u;
                InkQ4Params qp{M_dsp, H, 6144u, SK};
                uint64_t pq = mm_push_constants(ctx, &qp, sizeof(qp));
                mm_enc_set_pipeline(ctx, (M_dsp > 16u) ? p_gemm_q4_nax_sk_m32 : p_gemm_q4_nax_sk);
                mm_argtable_set_addr(at, 0, dsp_attn_out.gpu_addr);
                mm_argtable_set_addr(at, 1, lw.q4_o_proj.w.gpu_addr);
                mm_argtable_set_addr(at, 2, lw.q4_o_proj.s.gpu_addr);
                mm_argtable_set_addr(at, 3, lw.q4_o_proj.b.gpu_addr);
                mm_argtable_set_addr(at, 4, sk_partial.gpu_addr);
                mm_argtable_set_addr(at, 5, pq);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (H + 31u) >> 5, SK, (M_dsp > 16u) ? m_tiles32 : m_tiles, 128, 1, 1);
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
                mm_enc_set_pipeline(ctx, (M_dsp > 16u) ? p_gemm_q4_nax_sk_m32 : p_gemm_q4_nax_sk);
                mm_argtable_set_addr(at, 0, dsp_swiglu.gpu_addr);
                mm_argtable_set_addr(at, 1, lw.q4_down_proj.w.gpu_addr);
                mm_argtable_set_addr(at, 2, lw.q4_down_proj.s.gpu_addr);
                mm_argtable_set_addr(at, 3, lw.q4_down_proj.b.gpu_addr);
                mm_argtable_set_addr(at, 4, sk_partial.gpu_addr);
                mm_argtable_set_addr(at, 5, pq);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (H + 31u) >> 5, SK, (M_dsp > 16u) ? m_tiles32 : m_tiles, 128, 1, 1);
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

        // 3. Base logits: compact active draft rows [s*8 + 1 .. s*8 + n_drafts] into dsp_x when n_active > 1!
        // For c4 k=4: 4*4 = 16 rows -> 1 SINGLE BM=16 NAX tile on 518 MB q4_unembed (2x less DRAM than 32 rows!)
        uint64_t head_in_addr = (n_active == 1u) ? (dsp_norm.gpu_addr + (uint64_t)H * 2ull) : dsp_x.gpu_addr;
        uint32_t head_rows    = n_active * n_drafts;
        if (n_active > 1u) {
            for (uint32_t s = 0; s < n_active; ++s) {
                mm_enc_copy_buf(ctx, dsp_norm.buf, dsp_norm.offset + ((size_t)s * DSP_BLOCK + 1ull) * H * 2ull,
                                dsp_x.buf, dsp_x.offset + (size_t)s * n_drafts * H * 2ull,
                                (size_t)n_drafts * H * 2ull);
            }
            mm_enc_barrier(ctx);
        }
        if (use_q4_draft_head) {
            InkQ4Params qp{head_rows, VOCAB, H, 0};
            uint64_t pq = mm_push_constants(ctx, &qp, sizeof(qp));
            if (head_rows > 16u) {
                // Move 37 R5: BM=32 Q4 head reads 518 MB ONCE for c4 k=7 (28 rows) AND c8 k=4 (32 rows)!
                mm_enc_set_pipeline(ctx, p_gemm_q4_nax_m32);
                mm_argtable_set_addr(at, 0, head_in_addr);
                mm_argtable_set_addr(at, 1, weights.dspark.q4_unembed_w.gpu_addr);
                mm_argtable_set_addr(at, 2, weights.dspark.q4_unembed_s.gpu_addr);
                mm_argtable_set_addr(at, 3, weights.dspark.q4_unembed_b.gpu_addr);
                mm_argtable_set_addr(at, 4, dsp_base_logits.gpu_addr);
                mm_argtable_set_addr(at, 5, pq);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (VOCAB + 63u) >> 6, (head_rows + 31u) >> 5, 1, 128, 1, 1);
            } else {
                mm_enc_set_pipeline(ctx, use_dsp_sb ? p_gemm_q4_nax_n32 : p_gemm_q4_nax);
                mm_argtable_set_addr(at, 0, head_in_addr);
                mm_argtable_set_addr(at, 1, weights.dspark.q4_unembed_w.gpu_addr);
                mm_argtable_set_addr(at, 2, weights.dspark.q4_unembed_s.gpu_addr);
                mm_argtable_set_addr(at, 3, weights.dspark.q4_unembed_b.gpu_addr);
                mm_argtable_set_addr(at, 4, dsp_base_logits.gpu_addr);
                mm_argtable_set_addr(at, 5, pq);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (VOCAB + 63u) >> 6, (head_rows + 15u) >> 4, 1, 128, 1, 1);
            }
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

        // 5. Move 37 R3: Coalesced 64-TG Markov RNN + Batched Multi-Stream / Multi-Branch Top-4 Q8_0 Markov!
        uint32_t n_groups = (VOCAB + 255u) / 256u;
        const bool do_tree = (n_active == 1u && tree_br >= 2u && use_q8_markov);
        if (do_tree) {
            {
                InkMarkovRnnParams rp{0u, 1u, 0u, 0u};
                uint64_t pr = mm_push_constants(ctx, &rp, sizeof(rp));
                mm_enc_set_pipeline(ctx, p_dsp_rnn_fast);
                mm_argtable_set_addr(at, 0, dsp_rnn_state.gpu_addr);
                mm_argtable_set_addr(at, 1, weights.dspark.mk_w1.gpu_addr);
                mm_argtable_set_addr(at, 2, dsp_kappa_y.gpu_addr);
                mm_argtable_set_addr(at, 3, dsp_kappa_f.gpu_addr);
                mm_argtable_set_addr(at, 4, weights.dspark.mk_rnn_w_sm.gpu_addr);
                mm_argtable_set_addr(at, 5, weights.dspark.mk_rnn_b.gpu_addr);
                mm_argtable_set_addr(at, 6, dsp_draft_toks.gpu_addr);
                mm_argtable_set_addr(at, 7, dsp_latent.gpu_addr);
                mm_argtable_set_addr(at, 8, pr);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 64, 1, 1, 128, 1, 1);
                mm_enc_barrier(ctx);

                InkMarkovLogitsParams lp{VOCAB, 0u, n_groups, 0u};
                uint64_t pl = mm_push_constants(ctx, &lp, sizeof(lp));
                mm_enc_set_pipeline(ctx, p_dsp_mk_logits_q8_top4);
                mm_argtable_set_addr(at, 0, dsp_base_logits.gpu_addr);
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
                mm_enc_barrier(ctx);

                mm_enc_set_pipeline(ctx, p_dsp_mk_reduce_top4);
                mm_argtable_set_addr(at, 0, dsp_grp_val.gpu_addr);
                mm_argtable_set_addr(at, 1, dsp_grp_idx.gpu_addr);
                mm_argtable_set_addr(at, 2, dsp_grp_sum.gpu_addr);
                mm_argtable_set_addr(at, 3, dsp_draft_toks.gpu_addr);
                mm_argtable_set_addr(at, 4, dsp_draft_conf.gpu_addr);
                mm_argtable_set_addr(at, 5, dsp_rnn_state.gpu_addr);
                mm_argtable_set_addr(at, 6, pl);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
            uint32_t packed_pad = (tree_br & 0xFu) | 0x1000u;
            uint32_t br_steps = std::min<uint32_t>(n_drafts, 4u);
            for (uint32_t step = 1u; step < br_steps; ++step) {
                InkMarkovRnnParams rp{step, 1u, 0u, packed_pad};
                uint64_t pr = mm_push_constants(ctx, &rp, sizeof(rp));
                mm_enc_set_pipeline(ctx, p_dsp_rnn_fast_batch);
                mm_argtable_set_addr(at, 0, dsp_rnn_state.gpu_addr);
                mm_argtable_set_addr(at, 1, weights.dspark.mk_w1.gpu_addr);
                mm_argtable_set_addr(at, 2, dsp_kappa_y.gpu_addr);
                mm_argtable_set_addr(at, 3, dsp_kappa_f.gpu_addr);
                mm_argtable_set_addr(at, 4, weights.dspark.mk_rnn_w_sm.gpu_addr);
                mm_argtable_set_addr(at, 5, weights.dspark.mk_rnn_b.gpu_addr);
                mm_argtable_set_addr(at, 6, dsp_draft_toks.gpu_addr);
                mm_argtable_set_addr(at, 7, dsp_latent.gpu_addr);
                mm_argtable_set_addr(at, 8, pr);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 64, tree_br, 1, 128, 1, 1);
                mm_enc_barrier(ctx);

                InkMarkovLogitsParams lp{VOCAB, step, n_groups, packed_pad};
                uint64_t pl = mm_push_constants(ctx, &lp, sizeof(lp));
                mm_enc_set_pipeline(ctx, p_dsp_mk_logits_q8_batch);
                mm_argtable_set_addr(at, 0, dsp_base_logits.gpu_addr);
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
                mm_enc_barrier(ctx);

                mm_enc_set_pipeline(ctx, p_dsp_mk_reduce_batch);
                mm_argtable_set_addr(at, 0, dsp_grp_val.gpu_addr);
                mm_argtable_set_addr(at, 1, dsp_grp_idx.gpu_addr);
                mm_argtable_set_addr(at, 2, dsp_grp_sum.gpu_addr);
                mm_argtable_set_addr(at, 3, dsp_draft_toks.gpu_addr);
                mm_argtable_set_addr(at, 4, dsp_draft_conf.gpu_addr);
                mm_argtable_set_addr(at, 5, pl);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, tree_br, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
            for (uint32_t step = br_steps; step < n_drafts; ++step) {
                InkMarkovRnnParams rp{step, 1u, 0u, 0u};
                uint64_t pr = mm_push_constants(ctx, &rp, sizeof(rp));
                mm_enc_set_pipeline(ctx, p_dsp_rnn_fast);
                mm_argtable_set_addr(at, 0, dsp_rnn_state.gpu_addr);
                mm_argtable_set_addr(at, 1, weights.dspark.mk_w1.gpu_addr);
                mm_argtable_set_addr(at, 2, dsp_kappa_y.gpu_addr);
                mm_argtable_set_addr(at, 3, dsp_kappa_f.gpu_addr);
                mm_argtable_set_addr(at, 4, weights.dspark.mk_rnn_w_sm.gpu_addr);
                mm_argtable_set_addr(at, 5, weights.dspark.mk_rnn_b.gpu_addr);
                mm_argtable_set_addr(at, 6, dsp_draft_toks.gpu_addr);
                mm_argtable_set_addr(at, 7, dsp_latent.gpu_addr);
                mm_argtable_set_addr(at, 8, pr);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 64, 1, 1, 128, 1, 1);
                mm_enc_barrier(ctx);

                InkMarkovLogitsParams lp{VOCAB, step, n_groups, 0u};
                uint64_t pl = mm_push_constants(ctx, &lp, sizeof(lp));
                mm_enc_set_pipeline(ctx, p_dsp_mk_logits_q8);
                mm_argtable_set_addr(at, 0, dsp_base_logits.gpu_addr);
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
                mm_enc_barrier(ctx);

                mm_enc_set_pipeline(ctx, p_dsp_mk_reduce);
                mm_argtable_set_addr(at, 0, dsp_grp_val.gpu_addr);
                mm_argtable_set_addr(at, 1, dsp_grp_idx.gpu_addr);
                mm_argtable_set_addr(at, 2, dsp_grp_sum.gpu_addr);
                mm_argtable_set_addr(at, 3, dsp_draft_toks.gpu_addr);
                mm_argtable_set_addr(at, 4, dsp_draft_conf.gpu_addr);
                mm_argtable_set_addr(at, 5, pl);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
        } else if (n_active > 1u && use_q8_markov) {
            uint32_t packed_pad = (n_active & 0xFu) | (n_drafts << 4);
            for (uint32_t step = 0u; step < n_drafts; ++step) {
                InkMarkovRnnParams rp{step, 1u, n_drafts, n_active};
                uint64_t pr = mm_push_constants(ctx, &rp, sizeof(rp));
                mm_enc_set_pipeline(ctx, p_dsp_rnn_fast_batch);
                mm_argtable_set_addr(at, 0, dsp_rnn_state.gpu_addr);
                mm_argtable_set_addr(at, 1, weights.dspark.mk_w1.gpu_addr);
                mm_argtable_set_addr(at, 2, dsp_kappa_y.gpu_addr);
                mm_argtable_set_addr(at, 3, dsp_kappa_f.gpu_addr);
                mm_argtable_set_addr(at, 4, weights.dspark.mk_rnn_w_sm.gpu_addr);
                mm_argtable_set_addr(at, 5, weights.dspark.mk_rnn_b.gpu_addr);
                mm_argtable_set_addr(at, 6, dsp_draft_toks.gpu_addr);
                mm_argtable_set_addr(at, 7, dsp_latent.gpu_addr);
                mm_argtable_set_addr(at, 8, pr);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 64, n_active, 1, 128, 1, 1);
                mm_enc_barrier(ctx);

                InkMarkovLogitsParams lp{VOCAB, step, n_groups, packed_pad};
                uint64_t pl = mm_push_constants(ctx, &lp, sizeof(lp));
                mm_enc_set_pipeline(ctx, p_dsp_mk_logits_q8_batch);
                mm_argtable_set_addr(at, 0, dsp_base_logits.gpu_addr);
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
                mm_enc_barrier(ctx);

                mm_enc_set_pipeline(ctx, p_dsp_mk_reduce_batch);
                mm_argtable_set_addr(at, 0, dsp_grp_val.gpu_addr);
                mm_argtable_set_addr(at, 1, dsp_grp_idx.gpu_addr);
                mm_argtable_set_addr(at, 2, dsp_grp_sum.gpu_addr);
                mm_argtable_set_addr(at, 3, dsp_draft_toks.gpu_addr);
                mm_argtable_set_addr(at, 4, dsp_draft_conf.gpu_addr);
                mm_argtable_set_addr(at, 5, pl);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, n_active, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
        } else for (uint32_t s = 0; s < n_active; ++s) {
            uint64_t row_skip = (uint64_t)s * n_drafts;
            uint64_t bl_s   = dsp_base_logits.gpu_addr + row_skip * VOCAB * 4ull;
            uint64_t ky_s   = dsp_kappa_y.gpu_addr + row_skip * 768ull * 4ull;
            uint64_t kf_s   = dsp_kappa_f.gpu_addr + (uint64_t)s * 768ull * 4ull;
            uint64_t st_s   = dsp_rnn_state.gpu_addr + (uint64_t)s * DSP_RANK * 2ull;
            uint64_t dt_s   = dsp_draft_toks.gpu_addr + (uint64_t)s * 8ull * 4ull;
            uint64_t dc_s   = dsp_draft_conf.gpu_addr + (uint64_t)s * 8ull * 4ull;

            for (uint32_t step = 0u; step < n_drafts; ++step) {
                InkMarkovRnnParams rp{step, 1u, 0u, 0u};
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
                mm_enc_dispatch_tg(ctx, 64, 1, 1, 128, 1, 1);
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
        uint32_t n_out = do_tree ? tree_br : n_active;
        for (uint32_t s = 0; s < n_out; ++s) {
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

    // Move 37 R3: Single-pass 4-wide max + fused multi-candidate exact Leviathan-Chen T>0 verifier!
    // Eliminates double 200K CPU scans on every rejection AND supports 1..4 distinct draft branches losslessly!
    int verify_sample_t(uint32_t row_idx, const uint32_t* cands, uint32_t n_cands,
                        float temperature, float top_p, int top_k, uint32_t* out_tok) {
        const float* lg = (const float*)logits_buf.cpu_ptr + (size_t)row_idx * VOCAB;
        float inv_t = 1.0f / temperature;
        float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
        uint32_t i = 0u;
        for (; i + 4u <= VOCAB; i += 4u) {
            if (lg[i]     > m0) m0 = lg[i];
            if (lg[i + 1] > m1) m1 = lg[i + 1];
            if (lg[i + 2] > m2) m2 = lg[i + 2];
            if (lg[i + 3] > m3) m3 = lg[i + 3];
        }
        float mx = std::max(std::max(m0, m1), std::max(m2, m3));
        for (; i < VOCAB; ++i) if (lg[i] > mx) mx = lg[i];

        std::vector<std::pair<float, uint32_t>> cand;
        cand.reserve(128);
        float thresh = mx - 18.0f * temperature;
        for (uint32_t v = 0; v < VOCAB; ++v) {
            if (lg[v] >= thresh) cand.push_back({lg[v], v});
        }
        std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
        if (top_k > 0 && (int)cand.size() > top_k) cand.resize((size_t)top_k);
        double sum = 0.0;
        std::vector<double> probs(cand.size());
        for (size_t k = 0; k < cand.size(); ++k) {
            probs[k] = std::exp((double)(cand[k].first - mx) * inv_t);
            sum += probs[k];
        }
        double inv_s = 1.0 / sum;
        for (size_t k = 0; k < cand.size(); ++k) probs[k] *= inv_s;
        if (top_p > 0.0f && top_p < 1.0f) {
            double cum = 0.0;
            size_t cut = cand.size();
            for (size_t k = 0; k < cand.size(); ++k) {
                cum += probs[k];
                if (cum >= top_p) { cut = k + 1; break; }
            }
            cand.resize(cut);
            probs.resize(cut);
            double s2 = 0.0;
            for (double p : probs) s2 += p;
            for (double& p : probs) p /= s2;
        }

        std::uniform_real_distribution<double> uni(0.0, 1.0);
        double rem_mass = 1.0;
        for (uint32_t c = 0u; c < n_cands; ++c) {
            uint32_t dtok = cands[c];
            size_t match_idx = cand.size();
            for (size_t k = 0; k < cand.size(); ++k) {
                if (cand[k].second == dtok) { match_idx = k; break; }
            }
            double pd = (match_idx < cand.size()) ? probs[match_idx] : 0.0;
            double acc_p = (rem_mass > 1e-12) ? std::min(1.0, pd / rem_mass) : 0.0;
            if (uni(rng) < acc_p) {
                *out_tok = dtok;
                return (int)c;
            }
            if (match_idx < cand.size()) {
                rem_mass -= probs[match_idx];
                probs[match_idx] = 0.0;
            }
        }

        if (rem_mass <= 1e-12) {
            *out_tok = (n_cands > 0u) ? cands[0] : cand[0].second;
            return -1;
        }
        double r = uni(rng) * rem_mass, cum = 0.0;
        for (size_t k = 0; k < cand.size(); ++k) {
            if (probs[k] <= 0.0) continue;
            cum += probs[k];
            if (r <= cum) { *out_tok = cand[k].second; return -1; }
        }
        for (size_t k = cand.size(); k-- > 0;) {
            if (probs[k] > 0.0) { *out_tok = cand[k].second; return -1; }
        }
        *out_tok = cand[0].second;
        return -1;
    }

    // Sampling helper (T=0 greedy, T>0 exact top-p/top-k/temp)
    uint32_t sample_row(uint32_t row_idx, float temperature, float top_p, int top_k,
                        float* out_prob_of_tok = nullptr, uint32_t query_tok = 0) {
        if (temperature <= 0.0f) {
            uint32_t tok = ((const uint32_t*)argmax_buf.cpu_ptr)[row_idx];
            if (out_prob_of_tok) *out_prob_of_tok = (tok == query_tok) ? 1.0f : 0.0f;
            return tok;
        }
        if (!out_prob_of_tok) {
            uint32_t tok = 0u;
            verify_sample_t(row_idx, nullptr, 0u, temperature, top_p, top_k, &tok);
            return tok;
        }
        const float* lg = (const float*)logits_buf.cpu_ptr + (size_t)row_idx * VOCAB;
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
    // Optional `save_prefix_len` captures exact conv + DSpark f_rnn checkpoint at absolute position `save_prefix_len` in ZERO extra passes!
    uint32_t prefill(uint32_t slot, const uint32_t* tokens, uint32_t n_tokens,
                     float temperature = 0.0f, float top_p = 1.0f, int top_k = 0,
                     bool observe_dspark = true, LayerDiag* out_diag = nullptr,
                     uint32_t save_prefix_len = 0u) {
        if (n_tokens == 0u) return 0u;
        flush_pending_observe();
        uint32_t start = slot_pos[slot];
        uint32_t win_keep = (save_prefix_len > 0u) ? (SWA_WIN + 64u) : SWA_WIN;
        uint32_t dsp_start_idx = (n_tokens > win_keep) ? (n_tokens - win_keep) : 0u;

        bool skip_unembed = (top_k == -2);
        std::vector<uint32_t> pos_v(MAX_M), sl_v(MAX_M, slot);
        // Balanced multi-chunk prefill: avoids tiny-tail MoE NAX padding cliffs!
        uint32_t n_chunks = (n_tokens + MAX_M - 1u) / MAX_M;
        uint32_t chunk_lim = (n_tokens + n_chunks - 1u) / n_chunks;
        for (uint32_t off = 0; off < n_tokens; off += chunk_lim) {
            uint32_t cnt = std::min(chunk_lim, n_tokens - off);
            uint32_t c_start = start + off;
            for (uint32_t i = 0; i < cnt; ++i) pos_v[i] = c_start + i;
            bool is_last = (off + cnt == n_tokens);
            uint32_t ckpt_local = (save_prefix_len > c_start && save_prefix_len <= c_start + cnt)
                                      ? (save_prefix_len - c_start) : 0u;
            bool need_cap = observe_dspark && weights.dspark.loaded && ((off + cnt > dsp_start_idx) || ckpt_local > 0u);
            forward_batch(tokens + off, pos_v.data(), sl_v.data(), cnt, 1u, cnt, slot,
                          cnt >= 16u, c_start, false, need_cap, (is_last && !skip_unembed) ? 1u : 0u,
                          is_last ? out_diag : nullptr, nullptr, nullptr, ckpt_local);
            slot_pos[slot] = c_start + cnt;
            if (need_cap && (off + cnt > dsp_start_idx)) {
                uint32_t obs_local = (off < dsp_start_idx) ? (dsp_start_idx - off) : 0u;
                if (is_last && !skip_unembed) {
                    // Move 37 R3: Defer last-chunk DSpark observe into first propose CB (0.00ms standalone obs, emits first token immediately!)
                    pending_obs_list[slot] = {true, slot, c_start + obs_local, cnt, obs_local, cnt - obs_local};
                } else {
                    dspark_observe(slot, c_start + obs_local, cnt, obs_local, cnt - obs_local);
                }
            }
        }
        hist_append(slot, tokens, n_tokens);
        slot_prompt_len[slot] = (uint32_t)slot_hist[slot].size();
        if (skip_unembed) return 0u;
        uint32_t first = sample_row(0, temperature, top_p, top_k);
        hist_append(slot, &first, 1u);
        return first;
    }

    // Move 37 R5: Multi-Slot Batched Cold Prefill (1x 366 GiB weight read for all n_req concurrent prompts!)
    // Requires n_req in [2..MAX_SLOTS] and sum(lens) <= MAX_M. 100% lossless exact parity with single prefill!
    void prefill_batch(const uint32_t* slots_in, const uint32_t* const* tok_ptrs, const uint32_t* lens,
                       uint32_t n_req, const float* temps, const float* top_ps, const int* top_ks,
                       bool observe_dspark, uint32_t* out_first_toks) {
        if (n_req == 0u) return;
        if (n_req == 1u) {
            out_first_toks[0] = prefill(slots_in[0], tok_ptrs[0], lens[0], temps[0], top_ps[0], top_ks[0], observe_dspark, nullptr);
            return;
        }
        flush_pending_observe();
        VarSlotLayout vlay{};
        vlay.enabled = true;
        uint32_t M_tot = 0u;
        for (uint32_t r = 0u; r < n_req; ++r) M_tot += lens[r];
        std::vector<uint32_t> tok_v(M_tot), pos_v(M_tot), sl_v(M_tot);
        uint32_t cur = 0u;
        for (uint32_t r = 0u; r < n_req; ++r) {
            uint32_t sid = slots_in[r];
            uint32_t len = lens[r];
            uint32_t sp  = slot_pos[sid];
            vlay.off[r]       = cur;
            vlay.cnt[r]       = len;
            vlay.id[r]        = sid;
            vlay.start_pos[r] = sp;
            for (uint32_t i = 0u; i < len; ++i) {
                tok_v[cur + i] = tok_ptrs[r][i];
                pos_v[cur + i] = sp + i;
                sl_v[cur + i]  = sid;
            }
            cur += len;
        }
        bool need_cap = observe_dspark && weights.dspark.loaded;
        forward_batch(tok_v.data(), pos_v.data(), sl_v.data(), M_tot, n_req, 0u, 0u,
                      true /*is_prefill*/, 0u, false /*save_xp*/, need_cap, 3u /*gather last row/slot*/,
                      nullptr, &vlay);
        for (uint32_t r = 0u; r < n_req; ++r) {
            uint32_t sid = slots_in[r];
            uint32_t len = lens[r];
            uint32_t sp  = vlay.start_pos[r];
            slot_pos[sid] = sp + len;
            if (need_cap) {
                uint32_t obs_local = (len > SWA_WIN) ? (len - SWA_WIN) : 0u;
                pending_obs_list[sid] = {true, sid, sp + obs_local, M_tot, vlay.off[r] + obs_local, len - obs_local};
            }
            out_first_toks[r] = sample_row(r, temps[r], top_ps[r], top_ks[r]);
            hist_append(sid, tok_ptrs[r], len);
            slot_prompt_len[sid] = (uint32_t)slot_hist[sid].size();
            hist_append(sid, &out_first_toks[r], 1u);
        }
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
        uint32_t nt = sample_row(0, temperature, top_p, top_k);
        hist_append(slot, &nt, 1u);
        return nt;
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
                hist_append(i, &out_toks[i], 1u);
                stats.tokens_emitted++;
            }
        } else {
            for (uint32_t i = 0; i < n_active; ++i) {
                out_toks[i] = decode_step_ar(active_slots[i], toks[i], temps[i], top_ps[i], top_ks[i], false);
            }
        }
    }

    // Move 37 R5: Speculative DSpark Block-8 + 6/8-Gram PLD Hybrid + Zero-Extra-Pass Multi-Branch Tree + Concavity Bayes Pruner!
    std::vector<uint32_t> decode_step_dspark(uint32_t slot, uint32_t anchor_tok,
                                             float temperature = 0.0f, float top_p = 1.0f, int top_k = 0) {
        if (!weights.dspark.loaded || draft_k <= 0) {
            return {decode_step_ar(slot, anchor_tok, temperature, top_p, top_k, false)};
        }
        // Move 37 R5: Zero-Cost 6/8-Gram Prompt-Lookup Hybrid (greedy-only, 100% lossless exact verify, inline obs flush!)
        if (use_ngram && temperature <= 0.0f) {
            if (slot_ngram_cd[slot] > 0) {
                slot_ngram_cd[slot]--;
            } else {
                uint32_t ng_drafts[8] = {};
                uint32_t ng_max_k = (uint32_t)std::clamp(draft_k, 1, 7);
                uint32_t ng_k = try_ngram_lookup(slot, anchor_tok, ng_max_k, ng_drafts);
                if (ng_k >= 4u) {
                    uint32_t p0 = slot_pos[slot];
                    uint32_t B = ng_k + 1u;
                    uint32_t toks[8], pos[8], sl[8];
                    toks[0] = anchor_tok; pos[0] = p0; sl[0] = slot;
                    for (uint32_t i = 0; i < ng_k; ++i) {
                        toks[1u + i] = ng_drafts[i];
                        pos[1u + i]  = p0 + 1u + i;
                        sl[1u + i]   = slot;
                    }
                    forward_batch(toks, pos, sl, B, 1u, B, slot, false, p0, true, true, 2u,
                                  nullptr, nullptr, nullptr, 0u, true /*inline_flush_obs*/);
                    const uint32_t* am = (const uint32_t*)argmax_buf.cpu_ptr;
                    std::vector<uint32_t> emitted;
                    emitted.reserve(8);
                    uint32_t accepted = 0u;
                    for (uint32_t i = 0; i < ng_k; ++i) {
                        if (am[i] == ng_drafts[i]) {
                            emitted.push_back(ng_drafts[i]);
                            accepted++;
                        } else {
                            emitted.push_back(am[i]);
                            break;
                        }
                    }
                    if (accepted == ng_k) emitted.push_back(am[ng_k]);
                    slot_pos[slot] = p0 + B;
                    if (accepted < ng_k) rollback_slot_conv(slot, accepted, ng_k, false);
                    pending_obs_list[slot] = {true, slot, p0, B, 0u, accepted + 1u};
                    hist_append(slot, emitted.data(), (uint32_t)emitted.size());
                    ngram_hits++;
                    ngram_accepted += accepted;
                    if (accepted < 4u) slot_ngram_cd[slot] = 6;
                    stats.draft_proposed += ng_k;
                    stats.draft_accepted += accepted;
                    stats.spec_cycles++;
                    stats.tokens_emitted += emitted.size();
                    return emitted;
                }
            }
        }
        uint32_t max_k = (uint32_t)std::clamp(draft_k, 1, 7);
        uint32_t p0 = slot_pos[slot];
        uint32_t want_br = (max_tree_br > 0) ? (uint32_t)max_tree_br : ((temperature > 0.0f) ? 2u : 1u);
        uint32_t tree_br = (enable_bayes_pruner && use_q8_markov && want_br >= 2u)
            ? std::clamp(want_br, 1u, 4u) : 1u;

        uint32_t br_drafts[MAX_SLOTS][8] = {};
        float    br_confs[MAX_SLOTS][8]  = {};
        double prop_ms = dspark_propose_batch(&slot, &anchor_tok, &p0, 1u, max_k, br_drafts, br_confs, tree_br);
        prop_c1_ms_ema = 0.85f * prop_c1_ms_ema + 0.15f * (float)prop_ms;

        // Exact Concavity Marginal-Cost Bayes-Optimal Multi-Branch Speculative Tree Pruner!
        uint32_t kb[4] = {0u, 0u, 0u, 0u};
        uint32_t B = 1u;
        if (!enable_bayes_pruner) {
            kb[0] = max_k;
            B = max_k + 1u;
        } else {
            float cal = slot_cal[slot];
            float raw_sum0 = 0.0f;
            for (uint32_t b = 0u; b < tree_br; ++b) raw_sum0 += std::max(br_confs[b][0], 0.0f);
            float cal0 = std::min(cal, 0.98f / std::max(raw_sum0, 1e-4f));
            float gain[4][8] = {};
            for (uint32_t b = 0u; b < tree_br; ++b) {
                bool dup = false;
                for (uint32_t pb = 0u; pb < b; ++pb) if (br_drafts[b][0] == br_drafts[pb][0]) dup = true;
                if (dup) continue;
                float g = std::clamp(br_confs[b][0] * cal0, 0.0f, 0.98f);
                gain[b][0] = g;
                uint32_t b_lim = (b == 0u) ? max_k : std::min<uint32_t>(max_k, 4u);
                for (uint32_t j = 1u; j < b_lim; ++j) {
                    g *= std::clamp(br_confs[b][j] * cal, 0.02f, 0.99f);
                    gain[b][j] = g;
                }
            }
            uint32_t max_b = (uint32_t)std::clamp(max_tree_b, 8, 16);
            uint32_t cur_k[4] = {0u, 0u, 0u, 0u};
            float cur_emit = 1.0f;
            float best_rate = 1.0f / (verify_ms_ema[1] + prop_c1_ms_ema);
            uint32_t best_k[4] = {0u, 0u, 0u, 0u};
            uint32_t best_B = 1u;
            for (uint32_t nb = 2u; nb <= max_b; ++nb) {
                int pick_b = -1;
                float pick_g = 0.0f;
                for (uint32_t b = 0u; b < tree_br; ++b) {
                    if (cur_k[b] < max_k && gain[b][cur_k[b]] > pick_g) {
                        pick_g = gain[b][cur_k[b]];
                        pick_b = (int)b;
                    }
                }
                if (pick_b < 0 || pick_g <= 1e-4f) break;
                cur_k[pick_b]++;
                cur_emit += pick_g;
                uint32_t cur_nbr = 0u;
                for (uint32_t b = 0u; b < tree_br; ++b) if (cur_k[b] > 0u) cur_nbr++;
                float extra_ms = (cur_nbr >= 2u) ? (tree_moe_penalty_ms * (float)(cur_nbr - 1u)) : 0.0f;
                float rate = cur_emit / (verify_ms_ema[nb] + prop_c1_ms_ema + extra_ms);
                if (rate > best_rate) {
                    best_rate = rate;
                    best_B = nb;
                    for (uint32_t b = 0u; b < 4u; ++b) best_k[b] = cur_k[b];
                }
            }
            for (uint32_t b = 0u; b < 4u; ++b) kb[b] = best_k[b];
            B = best_B;
        }

        uint32_t act_br_idx[4] = {}, act_br_k[4] = {}, act_br_off[4] = {};
        uint32_t n_br = 0u;
        uint32_t toks[16], pos[16], sl[16];
        toks[0] = anchor_tok; pos[0] = p0; sl[0] = slot;
        uint32_t cur_row = 1u;
        for (uint32_t b = 0u; b < tree_br; ++b) {
            if (kb[b] == 0u) continue;
            act_br_idx[n_br] = b;
            act_br_k[n_br]   = kb[b];
            act_br_off[n_br] = cur_row;
            for (uint32_t i = 0u; i < kb[b]; ++i) {
                toks[cur_row] = br_drafts[b][i];
                pos[cur_row]  = p0 + 1u + i;
                sl[cur_row]   = slot;
                cur_row++;
            }
            n_br++;
        }
        B = cur_row;

        TreeVerifyLayout tlay{};
        if (n_br >= 2u) {
            tlay.enabled = true;
            tlay.base_pos = p0;
            for (uint32_t i = 0u; i < 4u; ++i) tlay.br_off[i] = (i < n_br) ? act_br_off[i] : 9999u;
        }

        double ver_ms = forward_batch(toks, pos, sl, B, 1u, B, slot, false, p0, (B > 1u), true, (B > 1u) ? 2u : 1u,
                                      nullptr, nullptr, tlay.enabled ? &tlay : nullptr);
        if (B >= 1u && B <= 16u && ver_ms > 15.0 && ver_ms < 120.0) {
            float ratio = (float)ver_ms / std::max(verify_ms_ema[B], 1.0f);
            if (!verify_ms_scaled) {
                // Cold-spike-proof calibration: require 2 samples and rescale using min(r0, r1) so a cold JIT/cache spike never poisons the table!
                if (verify_ms_samples == 0u) {
                    verify_ms_first_ratio = std::clamp(ratio, 0.35f, 2.2f);
                    verify_ms_samples = 1u;
                } else {
                    float scale = std::min(verify_ms_first_ratio, std::clamp(ratio, 0.35f, 2.2f));
                    if (std::fabs(scale - 1.0f) > 0.12f) {
                        for (uint32_t bi = 1u; bi <= 16u; ++bi) verify_ms_ema[bi] *= scale;
                    } else {
                        verify_ms_ema[B] = 0.85f * verify_ms_ema[B] + 0.15f * (float)ver_ms;
                    }
                    verify_ms_scaled = true;
                }
            } else if (ratio > 0.60f && ratio < 1.35f) {
                verify_ms_ema[B] = 0.85f * verify_ms_ema[B] + 0.15f * (float)ver_ms;
            }
        }

        std::vector<uint32_t> emitted;
        emitted.reserve(8);
        uint32_t accepted = 0u;
        uint32_t win_br = 0u;
        if (n_br == 0u) {
            emitted.push_back(sample_row(0, temperature, top_p, top_k));
        } else if (temperature <= 0.0f) {
            const uint32_t* am = (const uint32_t*)argmax_buf.cpu_ptr;
            uint32_t tok0 = am[0];
            int hit_br = -1;
            for (uint32_t b = 0u; b < n_br; ++b) {
                if (br_drafts[act_br_idx[b]][0] == tok0) { hit_br = (int)b; break; }
            }
            if (hit_br < 0) {
                emitted.push_back(tok0);
            } else {
                win_br = (uint32_t)hit_br;
                uint32_t bi = act_br_idx[win_br], bk = act_br_k[win_br], bo = act_br_off[win_br];
                emitted.push_back(tok0);
                accepted = 1u;
                for (uint32_t i = 1u; i < bk; ++i) {
                    uint32_t row_pred = bo + i - 1u;
                    if (am[row_pred] == br_drafts[bi][i]) {
                        emitted.push_back(br_drafts[bi][i]);
                        accepted++;
                    } else {
                        emitted.push_back(am[row_pred]);
                        break;
                    }
                }
                if (accepted == bk) emitted.push_back(am[bo + bk - 1u]);
            }
        } else {
            uint32_t cands0[4];
            for (uint32_t b = 0u; b < n_br; ++b) cands0[b] = br_drafts[act_br_idx[b]][0];
            uint32_t tok0 = 0u;
            int hit_br = verify_sample_t(0u, cands0, n_br, temperature, top_p, top_k, &tok0);
            emitted.push_back(tok0);
            if (hit_br >= 0) {
                win_br = (uint32_t)hit_br;
                uint32_t bi = act_br_idx[win_br], bk = act_br_k[win_br], bo = act_br_off[win_br];
                accepted = 1u;
                bool rejected = false;
                for (uint32_t i = 1u; i < bk; ++i) {
                    uint32_t row_pred = bo + i - 1u;
                    uint32_t tok = 0u;
                    int hit = verify_sample_t(row_pred, &br_drafts[bi][i], 1u, temperature, top_p, top_k, &tok);
                    emitted.push_back(tok);
                    if (hit >= 0) {
                        accepted++;
                    } else {
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) emitted.push_back(sample_row(bo + bk - 1u, temperature, top_p, top_k));
            }
        }

        slot_pos[slot] = p0 + 1u + accepted;
        if (tlay.enabled) {
            commit_tree_branch_state(slot, p0, B, act_br_off[win_br], accepted, (win_br > 0u && accepted > 0u));
        } else if (n_br == 1u && accepted < act_br_k[0]) {
            slot_pos[slot] = p0 + B;
            rollback_slot_conv(slot, accepted, act_br_k[0], false);
        }

        if (n_br > 0u) {
            uint32_t total_drafts = B - 1u;
            slot_acc_ema[slot] = 0.65f * slot_acc_ema[slot] + 0.35f * ((float)accepted / (float)total_drafts);
            float sum_c = 0.0f;
            for (uint32_t b = 0u; b < n_br; ++b) sum_c += std::max(br_confs[act_br_idx[b]][0], 0.03f);
            if (accepted >= 1u) {
                uint32_t bi = act_br_idx[win_br], bk = act_br_k[win_br];
                uint32_t checked_tail = std::min(bk - 1u, accepted);
                for (uint32_t j = 1u; j <= checked_tail; ++j) sum_c += std::max(br_confs[bi][j], 0.05f);
            }
            slot_acc_num[slot]  = 0.85f * slot_acc_num[slot]  + (float)accepted;
            slot_conf_den[slot] = 0.85f * slot_conf_den[slot] + sum_c;
            slot_cal[slot] = std::clamp(slot_acc_num[slot] / std::max(slot_conf_den[slot], 0.5f), 0.50f, 1.40f);
        }
        pending_obs_list[slot] = {true, slot, p0, B, 0u, accepted + 1u};
        hist_append(slot, emitted.data(), (uint32_t)emitted.size());

        stats.draft_proposed += (B - 1u);
        stats.draft_accepted += accepted;
        stats.spec_cycles++;
        stats.tokens_emitted += emitted.size();
        return emitted;
    }

    // Batched Multi-Stream Speculative DSpark (`n_active = 2..4`) with Multi-Stream Marginal-Cost Bayes-Optimal R* Pruner!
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
        // Move 37 R5: With BM=32 Q4 head (use_hetero_batch), c4 proposes full k=7 (4*7=28<=32) & c8 proposes k=4 (8*4=32) in ONE 518 MB pass!
        uint32_t prop_k = max_k;
        if (use_hetero_batch) {
            if (n_active >= 7u)      prop_k = std::min<uint32_t>(max_k, 4u);
            else if (n_active == 6u) prop_k = std::min<uint32_t>(max_k, 5u);
            else if (n_active == 5u) prop_k = std::min<uint32_t>(max_k, 6u);
            else                     prop_k = max_k; // c2..c4: full k=7 in 1 BM=32 tile!
        } else {
            prop_k = (enable_bayes_pruner && n_active >= 4u) ? std::min<uint32_t>(max_k, 4u)
                   : (enable_bayes_pruner && n_active == 3u) ? std::min<uint32_t>(max_k, 5u)
                   : max_k;
        }
        uint32_t p0[MAX_SLOTS] = {};
        for (uint32_t r = 0; r < n_active; ++r) p0[r] = slot_pos[active_slots[r]];

        uint32_t drafts[MAX_SLOTS][8] = {};
        float confs[MAX_SLOTS][8] = {};
        double prop_ms = dspark_propose_batch(active_slots, anchor_toks, p0, n_active, prop_k, drafts, confs);
        max_k = prop_k;
        if (!batch_ms_scaled) prop_batch_ms_ema = (float)prop_ms;
        else                  prop_batch_ms_ema = 0.85f * prop_batch_ms_ema + 0.15f * (float)prop_ms;

        float cum_p[MAX_SLOTS][8] = {};
        for (uint32_t r = 0; r < n_active; ++r) {
            float cal = slot_cal[active_slots[r]];
            float surv = 1.0f;
            for (uint32_t j = 0; j < max_k; ++j) {
                float qj = std::clamp(cal * confs[r][j], 0.02f, 0.99f);
                surv *= qj;
                cum_p[r][j] = surv;
            }
        }
        uint32_t kr[MAX_SLOTS] = {};
        uint32_t M_tot = n_active;
        float E_tot = (float)n_active;
        const uint32_t MAX_BATCH_VERIFY_M = (uint32_t)std::clamp((n_active > 4u) ? c8_max_m : c4_max_m, (int)n_active, 32);
        auto pred_ms = [&](uint32_t m) -> float {
            return batch_base_ms_ema + batch_per_tok_ms_ema * (float)m + prop_batch_ms_ema;
        };
        if (enable_bayes_pruner) {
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
                    kr[best_r]++;
                    M_tot++;
                    E_tot += best_gain;
                } else {
                    break;
                }
            }
        } else {
            uint32_t per_k = std::min(max_k, (MAX_BATCH_VERIFY_M / n_active) - 1u);
            for (uint32_t r = 0; r < n_active; ++r) kr[r] = per_k;
            M_tot = n_active * (per_k + 1u);
        }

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
        if (ver_ms > 2.0 && ver_ms < 250.0) {
            float pred_ver = batch_base_ms_ema + batch_per_tok_ms_ema * (float)M_tot;
            float ratio = (float)ver_ms / std::max(pred_ver, 1.0f);
            if (!batch_ms_scaled) {
                if (batch_ms_samples == 0u) {
                    batch_ms_first_ratio = std::clamp(ratio, 0.35f, 2.2f);
                    batch_ms_samples = 1u;
                } else {
                    float sc = std::min(batch_ms_first_ratio, std::clamp(ratio, 0.35f, 2.2f));
                    batch_base_ms_ema    *= sc;
                    batch_per_tok_ms_ema *= sc;
                    batch_ms_scaled = true;
                }
            } else if (ratio > 0.60f && ratio < 1.35f) {
                float err_ms = (float)ver_ms - pred_ver;
                batch_base_ms_ema    = std::clamp(batch_base_ms_ema    + 0.04f  * err_ms, 10.0f, 60.0f);
                batch_per_tok_ms_ema = std::clamp(batch_per_tok_ms_ema + 0.008f * err_ms, 0.8f, 8.0f);
            }
        }

        const uint32_t* am = (const uint32_t*)argmax_buf.cpu_ptr;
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
                    uint32_t tok = 0u;
                    int hit = verify_sample_t(off + i, &drafts[r][i], 1u, temps[r], top_ps[r], top_ks[r], &tok);
                    out_emitted[r][n_emit++] = tok;
                    if (hit >= 0) {
                        accepted++;
                    } else {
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
                uint32_t checked = std::min(k, accepted + 1u);
                float sum_c = 0.0f;
                for (uint32_t j = 0; j < checked; ++j) sum_c += std::max(confs[r][j], 0.05f);
                slot_acc_num[s]  = 0.85f * slot_acc_num[s]  + (float)accepted;
                slot_conf_den[s] = 0.85f * slot_conf_den[s] + sum_c;
                slot_cal[s] = std::clamp(slot_acc_num[s] / std::max(slot_conf_den[s], 0.5f), 0.50f, 1.40f);
            }
            pending_obs_list[s] = {true, s, p0[r], M_tot, off, accepted + 1u};
            hist_append(s, out_emitted[r], n_emit);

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
                    mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg_indirect(ctx, ind_gu.gpu_addr, 128, 1, 1);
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
                    mm_enc_dispatch_tg(ctx, (H + 7u) >> 3, TOP_K, 1, 128, 1, 1);
                } else {
                    mm_enc_set_pipeline(ctx, p_moe_dn_nv_grp);
                    mm_argtable_set_addr(at, 0, moe_mid.gpu_addr); mm_argtable_set_addr(at, 1, moe_offsets.gpu_addr);
                    mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, l0.w2_w.gpu_addr);
                    mm_argtable_set_addr(at, 4, l0.w2_s.gpu_addr); mm_argtable_set_addr(at, 5, l0.phi2.gpu_addr);
                    mm_argtable_set_addr(at, 6, moe_down.gpu_addr); mm_argtable_set_addr(at, 7, p);
                    mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg_indirect(ctx, ind_down.gpu_addr, 128, 1, 1);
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
                    mm_enc_dispatch_tg_indirect(ctx, ind_gu.gpu_addr, 128, 1, 1);
                }
            });
            double t_mx_dn = time_gpu(5, [&]{
                uint64_t p = mm_push_constants(ctx, &mp_dn, sizeof(mp_dn));
                if (B == 1u) {
                    mm_enc_set_pipeline(ctx, p_moe_dn_mx_b1);
                    mm_argtable_set_addr(at, 0, moe_mid.gpu_addr); mm_argtable_set_addr(at, 1, router_ids.gpu_addr);
                    mm_argtable_set_addr(at, 2, l40.w2_w.gpu_addr); mm_argtable_set_addr(at, 3, l40.w2_s.gpu_addr);
                    mm_argtable_set_addr(at, 4, moe_down.gpu_addr); mm_argtable_set_addr(at, 5, p);
                    mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, (H + 7u) >> 3, TOP_K, 1, 128, 1, 1);
                } else {
                    mm_enc_set_pipeline(ctx, p_moe_dn_mx_grp);
                    mm_argtable_set_addr(at, 0, moe_mid.gpu_addr); mm_argtable_set_addr(at, 1, moe_offsets.gpu_addr);
                    mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, l40.w2_w.gpu_addr);
                    mm_argtable_set_addr(at, 4, l40.w2_s.gpu_addr); mm_argtable_set_addr(at, 5, moe_down.gpu_addr);
                    mm_argtable_set_addr(at, 6, p); mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg_indirect(ctx, ind_down.gpu_addr, 128, 1, 1);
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
            double t_q4h32 = time_gpu(5, [&]{
                InkQ4Params qp{7u, VOCAB, H, 0};
                uint64_t pq = mm_push_constants(ctx, &qp, sizeof(qp));
                mm_enc_set_pipeline(ctx, p_gemm_q4_nax_n32);
                mm_argtable_set_addr(at, 0, dsp_norm.gpu_addr); mm_argtable_set_addr(at, 1, weights.dspark.q4_unembed_w.gpu_addr);
                mm_argtable_set_addr(at, 2, weights.dspark.q4_unembed_s.gpu_addr); mm_argtable_set_addr(at, 3, weights.dspark.q4_unembed_b.gpu_addr);
                mm_argtable_set_addr(at, 4, dsp_base_logits.gpu_addr); mm_argtable_set_addr(at, 5, pq);
                mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, (VOCAB + 63u) >> 6, 1, 1, 128, 1, 1);
            });
            double t_q4g64 = time_gpu(5, [&]{
                InkQ4Params qp{8u, DSP_INTER, H, 0};
                uint64_t pq = mm_push_constants(ctx, &qp, sizeof(qp));
                mm_enc_set_pipeline(ctx, p_gemm_q4_bf16_nax);
                mm_argtable_set_addr(at, 0, dsp_norm.gpu_addr); mm_argtable_set_addr(at, 1, dl0.q4_gate_proj.w.gpu_addr);
                mm_argtable_set_addr(at, 2, dl0.q4_gate_proj.s.gpu_addr); mm_argtable_set_addr(at, 3, dl0.q4_gate_proj.b.gpu_addr);
                mm_argtable_set_addr(at, 4, dsp_gate.gpu_addr); mm_argtable_set_addr(at, 5, pq);
                mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, (DSP_INTER + 63u) >> 6, 1, 1, 128, 1, 1);
            });
            double t_q4g32 = time_gpu(5, [&]{
                InkQ4Params qp{8u, DSP_INTER, H, 0};
                uint64_t pq = mm_push_constants(ctx, &qp, sizeof(qp));
                mm_enc_set_pipeline(ctx, p_gemm_q4_bf16_nax_n32);
                mm_argtable_set_addr(at, 0, dsp_norm.gpu_addr); mm_argtable_set_addr(at, 1, dl0.q4_gate_proj.w.gpu_addr);
                mm_argtable_set_addr(at, 2, dl0.q4_gate_proj.s.gpu_addr); mm_argtable_set_addr(at, 3, dl0.q4_gate_proj.b.gpu_addr);
                mm_argtable_set_addr(at, 4, dsp_gate.gpu_addr); mm_argtable_set_addr(at, 5, pq);
                mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, (DSP_INTER + 63u) >> 6, 1, 1, 128, 1, 1);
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
            printf("[DSpark B=8] Q4_head: DB20K=%.3fms vs SB10K=%.3fms | Q4_gate: DB20K=%.3fms vs SB10K=%.3fms | mk=%.3fms(x7=%.2fms)\n",
                   t_q4h, t_q4h32, t_q4g64, t_q4g32, t_mk, 7.0 * t_mk);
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
                InkFlashParams fp{PM, 0u, 15152u, 8960u, 15104u, SWA_RING, SWA_WIN, 0u, 0u, 0u};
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
