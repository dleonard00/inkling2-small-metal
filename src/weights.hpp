#pragma once
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <thread>
#include <unordered_map>
#include <unistd.h>
#include <vector>

#include "arena.hpp"
#include "metal_bridge.h"
#include "safetensors.hpp"

namespace ink2 {

static constexpr uint32_t H = 4608;
static constexpr uint32_t N_LAYERS = 48;
static constexpr uint32_t BANK0_LAYERS = 24; // L0..23 in bank 0 (~173 GiB), L24..47 + unembed in bank 1 (~193 GiB)
static constexpr uint32_t HQ = 48;
static constexpr uint32_t HKV = 8;
static constexpr uint32_t HD = 128;
static constexpr uint32_t D_REL = 16;
static constexpr uint32_t REL_EXT = 1024;
static constexpr uint32_t SWA_WIN = 1024;
static constexpr uint32_t SWA_RING = 7168; // >= MAX_M(6144) + SWA_WIN(1024) -> zero SWA ring overwrite during 6K prefill!
static constexpr uint32_t DSP_CTX_RING = 2048; // >= SWA_WIN(1024) + tail(64) -> zero DSpark ctx ring overwrite on checkpoint prefill!
static constexpr uint32_t N_EXPERTS = 384;
static constexpr uint32_t TOP_K = 8;
static constexpr uint32_t INTER = 2304;
static constexpr uint32_t VOCAB_PAD = 201024;
static constexpr uint32_t VOCAB = 200058;
static constexpr uint32_t ATTN_RES_BLOCK = 6;
static constexpr uint32_t DSP_LAYERS = 5;
static constexpr uint32_t DSP_INTER = 18432;
static constexpr uint32_t DSP_BLOCK = 8;
static constexpr uint32_t DSP_RANK = 256;
static constexpr uint32_t DSP_TAPS[8] = {5, 11, 17, 23, 29, 35, 41, 48};

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

struct CopyJob {
    std::string file_path;
    uint64_t file_offset;
    uint64_t nbytes;
    uint8_t* dst;
};

struct LayerWeights {
    bool is_global = false;
    bool is_mxfp8 = false;
    int bank = 0;

    // AttnRes queries (in shared arena)
    ergo::Slice attn_query; // F32 [4608] (local l>0) or [3, 4608] (global)
    ergo::Slice mlp_query;  // F32 [4608]

    // Norms
    ergo::Slice attn_norm;    // local only
    ergo::Slice q_input_norm; // global only
    ergo::Slice k_input_norm; // global only
    ergo::Slice v_input_norm; // global only
    ergo::Slice mlp_norm;

    // Stacked attention projections
    ergo::Slice in_proj; // local: [15120, 4608] BF16 (q:6144, k:1024, v:1024, r:768, gate:6144, sink:48)
    ergo::Slice q_proj;  // global: [13072, 4608] BF16 (q:6144, r:768, gate:6144, sink:48)
    ergo::Slice k_proj;  // global: [1056, 4608] BF16 (k:1024, dyn:32)
    ergo::Slice v_proj;  // global: [1056, 4608] BF16 (v:1024, dyn:32)
    ergo::Slice o_proj;  // [4608, 6144] BF16

    // Convs & attention params
    ergo::Slice k_sconv;    // local: [1024, 4] BF16; global: static_w [4, 1024] BF16
    ergo::Slice v_sconv;    // local: [1024, 4] BF16; global: static_w [4, 1024] BF16
    ergo::Slice attn_sconv; // [4608, 4] BF16
    ergo::Slice mlp_sconv;  // [4608, 4] BF16
    ergo::Slice q_scale;    // [48, 128] BF16
    ergo::Slice r_scale;    // [48, 16] BF16
    ergo::Slice rel_proj;   // [16, 1024] BF16

    // MoE
    ergo::Slice router_w; // [384, 4608] BF16
    ergo::Slice router_b; // [384] F32
    ergo::Slice w13_w;    // NVFP4: U8 [384, 4608, 2304] | MXFP8: U8 [384, 4608, 4608]
    ergo::Slice w13_s;    // NVFP4: U8 [384, 4608, 288]  | MXFP8: U8 [384, 4608, 144]
    ergo::Slice w2_w;     // NVFP4: U8 [384, 4608, 1152] | MXFP8: U8 [384, 4608, 2304]
    ergo::Slice w2_s;     // NVFP4: U8 [384, 4608, 144]  | MXFP8: U8 [384, 4608, 72]
    ergo::Slice phi13;    // NVFP4 only: F32 [384]
    ergo::Slice phi2;     // NVFP4 only: F32 [384]
};

struct Q4Mat {
    ergo::Slice w; // [N, K/8] u32
    ergo::Slice s; // [N, K/64] bf16
    ergo::Slice b; // [N, K/64] bf16
};

struct DSparkLayerWeights {
    ergo::Slice dflare_norm;
    ergo::Slice input_layernorm;
    ergo::Slice post_attention_layernorm;
    ergo::Slice qkv_blk;    // [8192, 4608] BF16 (q:6144, k:1024, v:1024)
    ergo::Slice kv_ctx;     // [2048, 4608] BF16 (k_ctx:1024, v_ctx:1024)
    ergo::Slice o_proj;     // [4608, 6144] BF16
    ergo::Slice q_norm;     // [128] BF16
    ergo::Slice k_norm;     // [128] BF16
    ergo::Slice k_norm_ctx; // [128] BF16
    ergo::Slice gate_proj;  // [18432, 4608] BF16
    ergo::Slice up_proj;    // [18432, 4608] BF16
    ergo::Slice down_proj;  // [4608, 18432] BF16
    // Runtime Q4_G64 copies for ultra-fast lossless draft proposals (~4x faster!)
    Q4Mat q4_qkv_blk;
    Q4Mat q4_o_proj;
    Q4Mat q4_gate_proj;
    Q4Mat q4_up_proj;
    Q4Mat q4_down_proj;
};

struct DSparkWeights {
    bool loaded = false;
    ergo::Slice alpha[6];      // F32 [8] each (0..4 layers, 5 markov_head)
    DSparkLayerWeights layers[DSP_LAYERS];
    ergo::Slice norm;          // [4608] BF16
    ergo::Slice mask_embed;    // [4608] BF16
    ergo::Slice mk_dflare_norm;// [4608] BF16
    ergo::Slice mk_w1;         // [201024, 256] BF16
    ergo::Slice mk_rnn_w;      // [768, 9728] BF16
    ergo::Slice mk_rnn_w_sm;   // [768, 512] BF16 (state + markov_w1)
    ergo::Slice mk_rnn_w_y;    // [768, 4608] BF16 (draft hidden y)
    ergo::Slice mk_rnn_w_f;    // [768, 4608] BF16 (context f_rnn)
    ergo::Slice mk_rnn_b;      // [768] BF16
    ergo::Slice fold_w_t;      // [256, 200058] BF16 (transposed for coalesced Markov logits!)
    ergo::Slice fold_w_q8;     // [256, 200058] INT8 (51 MB -> fits 100% in 96 MB M5 Ultra SLC!)
    ergo::Slice fold_w_sc;     // [256] F32 per-row scale
    ergo::Slice fold_b;        // [200058] BF16
    // Runtime Q4_G64 copy of unembed[:200058] for ultra-fast draft base logits (100% lossless!)
    ergo::Slice q4_unembed_w;  // [200058, 576] u32
    ergo::Slice q4_unembed_s;  // [200058, 72] bf16
    ergo::Slice q4_unembed_b;  // [200058, 72] bf16
};

class ModelWeights {
public:
    MMContext* ctx = nullptr;
    std::unique_ptr<ergo::MetalArena> shared_arena; // shared across all banks
    std::unique_ptr<ergo::MetalArena> weight_arena; // split_banks = true (bank 0, 1, 2)

    ergo::Slice embed;        // [201024, 4608] BF16 (shared_arena)
    ergo::Slice embed_norm;   // [4608] BF16
    ergo::Slice final_norm;   // [4608] BF16
    ergo::Slice output_query; // [4608] F32
    ergo::Slice unembed;      // [200058, 4608] BF16 (bank 1)

    LayerWeights layers[N_LAYERS];
    DSparkWeights dspark;

    bool load(MMContext* c, const std::string& model_dir, bool load_dspark, MMPipeline* first_touch_pso,
              MMPipeline* q4_quant_pso) {
        ctx = c;
        ergo::SafetensorsIndex idx;
        if (!idx.load_directory(model_dir)) {
            fprintf(stderr, "[weights] Failed to index %s\n", model_dir.c_str());
            return false;
        }

        // Single unified pinned residency arena (~366 GiB < 480 GiB maxWS -> ZERO bank switching, trimmed tail slabs!)
        shared_arena = std::make_unique<ergo::MetalArena>(ctx, 1856ull << 20, 1856ull << 20, false, false);
        weight_arena = std::make_unique<ergo::MetalArena>(ctx, 16ull << 30, 374656ull << 20, false, false);

        std::vector<CopyJob> jobs;
        jobs.reserve(4096);

        auto req = [&](const std::string& name) -> const ergo::TensorInfo& {
            auto it = idx.tensors.find(name);
            if (it == idx.tensors.end()) {
                fprintf(stderr, "[weights] FATAL: missing tensor %s\n", name.c_str());
                std::abort();
            }
            return it->second;
        };
        auto alloc_copy = [&](ergo::MetalArena& arena, const std::string& name, size_t max_bytes = 0) -> ergo::Slice {
            const auto& ti = req(name);
            size_t nb = (max_bytes > 0 && max_bytes < ti.nbytes) ? max_bytes : ti.nbytes;
            auto sl = arena.alloc(nb);
            jobs.push_back({ti.file_path, ti.file_offset, nb, (uint8_t*)sl.cpu_ptr});
            return sl;
        };
        auto alloc_stack = [&](ergo::MetalArena& arena, const std::vector<std::string>& names) -> ergo::Slice {
            size_t total = 0;
            for (const auto& n : names) total += req(n).nbytes;
            auto sl = arena.alloc(total);
            size_t off = 0;
            for (const auto& n : names) {
                const auto& ti = req(n);
                jobs.push_back({ti.file_path, ti.file_offset, ti.nbytes, (uint8_t*)sl.cpu_ptr + off});
                off += ti.nbytes;
            }
            return sl;
        };

        // 1. Shared trunk tensors
        embed        = alloc_copy(*shared_arena, "model.llm.embed.weight");
        embed_norm   = alloc_copy(*shared_arena, "model.llm.embed_norm.weight");
        final_norm   = alloc_copy(*shared_arena, "model.llm.norm.weight");
        output_query = alloc_copy(*shared_arena, "model.llm.attn_res.output_query");

        for (uint32_t l = 0; l < N_LAYERS; ++l) {
            if (l > 0) {
                layers[l].attn_query = alloc_copy(*shared_arena, "model.llm.attn_res.attn_queries." + std::to_string(l - 1));
            }
            layers[l].mlp_query = alloc_copy(*shared_arena, "model.llm.attn_res.mlp_queries." + std::to_string(l));
        }

        // 2. Layers 0..23 in Bank 0, Layers 24..47 + unembed in Bank 1
        struct PhiJob {
            std::string amax_k, denom_k;
            float* dst;
        };
        std::vector<PhiJob> phi_jobs;

        for (uint32_t l = 0; l < N_LAYERS; ++l) {
            if (l == 0) {
                weight_arena->set_bank(0, 174ull << 30);
            } else if (l == BANK0_LAYERS) {
                weight_arena->set_bank(1, 195ull << 30);
            }
            auto& lw = layers[l];
            lw.bank = (l < BANK0_LAYERS) ? 0 : 1;
            lw.is_global = ((l + 1u) % 6u == 0u);
            std::string pre = "model.llm.layers." + std::to_string(l) + ".";
            lw.is_mxfp8 = (idx.tensors.find(pre + "mlp.experts.w13_weight_amax") == idx.tensors.end());

            if (!lw.is_global) {
                lw.attn_norm = alloc_copy(*weight_arena, pre + "attn_norm.weight");
                lw.in_proj = alloc_stack(*weight_arena, {
                    pre + "attn.wq_du.weight",
                    pre + "attn.wk_dv.weight",
                    pre + "attn.wv_dv.weight",
                    pre + "attn.wr_du.weight",
                    pre + "attn.gate_attn.weight",
                    pre + "attn.attn_sink_proj.weight"
                });
                lw.k_sconv = alloc_copy(*weight_arena, pre + "attn.k_sconv.weight");
                lw.v_sconv = alloc_copy(*weight_arena, pre + "attn.v_sconv.weight");
            } else {
                lw.q_input_norm = alloc_copy(*weight_arena, pre + "q_input_norm.weight");
                lw.k_input_norm = alloc_copy(*weight_arena, pre + "k_input_norm.weight");
                lw.v_input_norm = alloc_copy(*weight_arena, pre + "v_input_norm.weight");
                lw.q_proj = alloc_stack(*weight_arena, {
                    pre + "attn.wq_du.weight",
                    pre + "attn.wr_du.weight",
                    pre + "attn.gate_attn.weight",
                    pre + "attn.attn_sink_proj.weight"
                });
                lw.k_proj = alloc_stack(*weight_arena, {
                    pre + "attn.wk_dv.weight",
                    pre + "attn.k_sconv.weight_proj"
                });
                lw.v_proj = alloc_stack(*weight_arena, {
                    pre + "attn.wv_dv.weight",
                    pre + "attn.v_sconv.weight_proj"
                });
                lw.k_sconv = alloc_copy(*weight_arena, pre + "attn.k_sconv.static_w");
                lw.v_sconv = alloc_copy(*weight_arena, pre + "attn.v_sconv.static_w");
            }
            lw.o_proj     = alloc_copy(*weight_arena, pre + "attn.wo_ud.weight");
            lw.q_scale    = alloc_copy(*weight_arena, pre + "attn.q_l2_clip.scale");
            lw.r_scale    = alloc_copy(*weight_arena, pre + "attn.rel_l2_clip.scale");
            lw.rel_proj   = alloc_copy(*weight_arena, pre + "attn.rel_logits_proj.proj");
            lw.attn_sconv = alloc_copy(*weight_arena, pre + "attn_sconv.weight");
            lw.mlp_sconv  = alloc_copy(*weight_arena, pre + "mlp_sconv.weight");
            lw.mlp_norm   = alloc_copy(*weight_arena, pre + "mlp_norm.weight");

            lw.router_w   = alloc_copy(*weight_arena, pre + "mlp.gate.weight");
            lw.router_b   = alloc_copy(*weight_arena, pre + "mlp.gate.bias");
            lw.w13_w      = alloc_copy(*weight_arena, pre + "mlp.experts.w13_weight");
            lw.w13_s      = alloc_copy(*weight_arena, pre + "mlp.experts.w13_weight_scale");
            lw.w2_w       = alloc_copy(*weight_arena, pre + "mlp.experts.w2_weight");
            lw.w2_s       = alloc_copy(*weight_arena, pre + "mlp.experts.w2_weight_scale");

            if (!lw.is_mxfp8) {
                lw.phi13 = weight_arena->alloc(N_EXPERTS * sizeof(float));
                lw.phi2  = weight_arena->alloc(N_EXPERTS * sizeof(float));
                phi_jobs.push_back({pre + "mlp.experts.w13_weight_amax",
                                    pre + "mlp.experts.w13_weight_outer_scale_denominator",
                                    (float*)lw.phi13.cpu_ptr});
                phi_jobs.push_back({pre + "mlp.experts.w2_weight_amax",
                                    pre + "mlp.experts.w2_weight_outer_scale_denominator",
                                    (float*)lw.phi2.cpu_ptr});
            }
        }
        // Slice unembed to unpadded vocab (200058 rows x 4608 BF16)
        unembed = alloc_copy(*weight_arena, "model.llm.unembed.weight", (size_t)VOCAB * H * 2ull);

        // 3. Bundled DSpark (mtp.safetensors) in Bank 2
        ergo::SafetensorsIndex mtp_idx;
        std::string mtp_path = model_dir + "/mtp.safetensors";
        bool has_mtp = load_dspark && (::access(mtp_path.c_str(), R_OK) == 0) && mtp_idx.parse_shard_header(mtp_path);
        std::vector<uint16_t> fuse_w_host;
        std::vector<uint16_t> hidden_out_w_host;
        std::vector<uint16_t> hidden_out_b_host;

        if (has_mtp) {
            weight_arena->set_bank(2, 4600ull << 20);
            auto mreq = [&](const std::string& name) -> const ergo::TensorInfo& {
                auto it = mtp_idx.tensors.find(name);
                if (it == mtp_idx.tensors.end()) {
                    fprintf(stderr, "[weights] FATAL: missing mtp tensor %s\n", name.c_str());
                    std::abort();
                }
                return it->second;
            };
            auto malloc_copy = [&](const std::string& name) -> ergo::Slice {
                const auto& ti = mreq(name);
                auto sl = weight_arena->alloc(ti.nbytes);
                jobs.push_back({ti.file_path, ti.file_offset, ti.nbytes, (uint8_t*)sl.cpu_ptr});
                return sl;
            };
            auto malloc_stack = [&](const std::vector<std::string>& names) -> ergo::Slice {
                size_t total = 0;
                for (const auto& n : names) total += mreq(n).nbytes;
                auto sl = weight_arena->alloc(total);
                size_t off = 0;
                for (const auto& n : names) {
                    const auto& ti = mreq(n);
                    jobs.push_back({ti.file_path, ti.file_offset, ti.nbytes, (uint8_t*)sl.cpu_ptr + off});
                    off += ti.nbytes;
                }
                return sl;
            };

            for (uint32_t f = 0; f < 6; ++f) dspark.alpha[f] = weight_arena->alloc(8 * sizeof(float));
            for (uint32_t dl = 0; dl < DSP_LAYERS; ++dl) {
                std::string p = "layers." + std::to_string(dl) + ".";
                auto& lw = dspark.layers[dl];
                lw.dflare_norm              = malloc_copy(p + "dflare_norm.weight");
                lw.input_layernorm          = malloc_copy(p + "input_layernorm.weight");
                lw.post_attention_layernorm = malloc_copy(p + "post_attention_layernorm.weight");
                lw.qkv_blk = malloc_stack({p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"});
                lw.kv_ctx  = malloc_stack({p + "self_attn.k_proj_ctx.weight", p + "self_attn.v_proj_ctx.weight"});
                lw.o_proj     = malloc_copy(p + "self_attn.o_proj.weight");
                lw.q_norm     = malloc_copy(p + "self_attn.q_norm.weight");
                lw.k_norm     = malloc_copy(p + "self_attn.k_norm.weight");
                lw.k_norm_ctx = malloc_copy(p + "self_attn.k_norm_ctx.weight");
                lw.gate_proj  = malloc_copy(p + "mlp.gate_proj.weight");
                lw.up_proj    = malloc_copy(p + "mlp.up_proj.weight");
                lw.down_proj  = malloc_copy(p + "mlp.down_proj.weight");
                auto alloc_q4 = [&](uint32_t N, uint32_t K) -> Q4Mat {
                    Q4Mat q;
                    q.w = weight_arena->alloc((size_t)N * (K / 8u) * sizeof(uint32_t));
                    q.s = weight_arena->alloc((size_t)N * (K / 64u) * 2ull);
                    q.b = weight_arena->alloc((size_t)N * (K / 64u) * 2ull);
                    return q;
                };
                lw.q4_qkv_blk   = alloc_q4(8192u, H);
                lw.q4_o_proj    = alloc_q4(H, 6144u);
                lw.q4_gate_proj = alloc_q4(DSP_INTER, H);
                lw.q4_up_proj   = alloc_q4(DSP_INTER, H);
                lw.q4_down_proj = alloc_q4(H, DSP_INTER);
            }
            dspark.norm           = malloc_copy("norm.weight");
            dspark.mask_embed     = malloc_copy("mask_embed");
            dspark.mk_dflare_norm = malloc_copy("markov_head.dflare_norm.weight");
            dspark.mk_w1          = malloc_copy("markov_head.markov_w1.weight");
            dspark.mk_rnn_w       = malloc_copy("markov_head.rnn_proj.weight");
            dspark.mk_rnn_w_sm    = weight_arena->alloc(768ull * 512ull * 2ull);
            dspark.mk_rnn_w_y     = weight_arena->alloc(768ull * H * 2ull);
            dspark.mk_rnn_w_f     = weight_arena->alloc(768ull * H * 2ull);
            dspark.mk_rnn_b       = malloc_copy("markov_head.rnn_proj.bias");
            dspark.fold_w_t       = weight_arena->alloc((size_t)DSP_RANK * VOCAB * 2ull);
            dspark.fold_w_q8      = weight_arena->alloc((size_t)DSP_RANK * VOCAB);
            dspark.fold_w_sc      = weight_arena->alloc((size_t)DSP_RANK * sizeof(float));
            dspark.fold_b         = weight_arena->alloc((size_t)VOCAB * 2ull);
            dspark.q4_unembed_w   = weight_arena->alloc((size_t)VOCAB * (H / 8u) * sizeof(uint32_t));
            dspark.q4_unembed_s   = weight_arena->alloc((size_t)VOCAB * (H / 64u) * 2ull);
            dspark.q4_unembed_b   = weight_arena->alloc((size_t)VOCAB * (H / 64u) * 2ull);

            // Read tiny host tensors for fuse_weight & hidden_out
            auto read_host = [&](const std::string& name, std::vector<uint16_t>& vec) {
                const auto& ti = mreq(name);
                vec.resize(ti.nbytes / 2);
                int fd = ::open(ti.file_path.c_str(), O_RDONLY);
                ::pread(fd, vec.data(), ti.nbytes, (off_t)ti.file_offset);
                ::close(fd);
            };
            read_host("fuse_weight", fuse_w_host);
            read_host("markov_head.hidden_out.weight", hidden_out_w_host); // [4608, 256]
            read_host("markov_head.hidden_out.bias", hidden_out_b_host);   // [4608]
            dspark.loaded = true;
        }

        // 4. Commit residency & UltraFusion GPU first-touch BEFORE CPU pread!
        shared_arena->commit_and_first_touch(first_touch_pso);
        weight_arena->commit_and_first_touch(first_touch_pso);

        // 5. Parallel Direct-DMA (F_NOCACHE + F_RDAHEAD=0) pread grouped by file!
        std::unordered_map<std::string, std::vector<CopyJob>> by_file;
        uint64_t total_bytes = 0;
        for (auto& j : jobs) {
            total_bytes += j.nbytes;
            by_file[j.file_path].push_back(std::move(j));
        }
        std::vector<std::string> files;
        files.reserve(by_file.size());
        for (auto& kv : by_file) {
            std::sort(kv.second.begin(), kv.second.end(),
                      [](const CopyJob& a, const CopyJob& b) { return a.file_offset < b.file_offset; });
            files.push_back(kv.first);
        }

        std::atomic<size_t> next_file{0};
        const int n_threads = std::min<int>(16, (int)files.size());
        std::vector<std::thread> workers;
        for (int t = 0; t < n_threads; ++t) {
            workers.emplace_back([&]() {
                ergo::SafetensorsIndex::AlignedBounce bounce;
                while (true) {
                    size_t fi = next_file.fetch_add(1);
                    if (fi >= files.size()) break;
                    const std::string& fp = files[fi];
                    int fd = ::open(fp.c_str(), O_RDONLY);
                    if (fd < 0) {
                        fprintf(stderr, "[weights] open failed: %s\n", fp.c_str());
                        std::abort();
                    }
                    ergo::SafetensorsIndex::configure_direct_io(fd);
                    for (const auto& j : by_file[fp]) {
                        if (!ergo::SafetensorsIndex::pread_exact(fd, j.dst, j.nbytes, j.file_offset, bounce)) {
                            fprintf(stderr, "[weights] pread failed: %s off=%llu nb=%llu\n",
                                    fp.c_str(), (unsigned long long)j.file_offset, (unsigned long long)j.nbytes);
                            std::abort();
                        }
                    }
                    ::close(fd);
                }
            });
        }
        for (auto& th : workers) th.join();

        // 6. Compute NVFP4 phi[384] = amax / denom AND transpose rel_proj [16, 1024] -> [1024, 16] for 32B coalesced loads!
        for (uint32_t l = 0; l < N_LAYERS; ++l) {
            uint16_t* rp = (uint16_t*)layers[l].rel_proj.cpu_ptr;
            std::vector<uint16_t> tmp(D_REL * REL_EXT);
            std::memcpy(tmp.data(), rp, tmp.size() * 2u);
            for (uint32_t d = 0; d < REL_EXT; ++d) {
                for (uint32_t j = 0; j < D_REL; ++j) {
                    rp[d * D_REL + j] = tmp[j * REL_EXT + d];
                }
            }
        }
        for (const auto& pj : phi_jobs) {
            const auto& ta = req(pj.amax_k);
            const auto& td = req(pj.denom_k);
            float amax[N_EXPERTS], denom = 2688.0f;
            int fd = ::open(ta.file_path.c_str(), O_RDONLY);
            ::pread(fd, amax, sizeof(amax), (off_t)ta.file_offset);
            ::pread(fd, &denom, sizeof(float), (off_t)td.file_offset);
            ::close(fd);
            float inv_d = 1.0f / denom;
            for (uint32_t e = 0; e < N_EXPERTS; ++e) pj.dst[e] = amax[e] * inv_d;
        }

        // 7. Compute DSpark alphas, fold_w_t & fold_b (using Accelerate BLAS), and Q4 draft LM head!
        if (dspark.loaded) {
            for (uint32_t f = 0; f < 6; ++f) {
                float s[8], mx = -1e30f;
                for (uint32_t j = 0; j < 8; ++j) {
                    s[j] = bf16_to_f32(fuse_w_host[f * 8 + j]);
                    mx = std::max(mx, s[j]);
                }
                float sum = 0.0f;
                for (uint32_t j = 0; j < 8; ++j) { s[j] = std::exp(s[j] - mx); sum += s[j]; }
                float* dst = (float*)dspark.alpha[f].cpu_ptr;
                for (uint32_t j = 0; j < 8; ++j) dst[j] = bf16_to_f32(f32_to_bf16(s[j] / sum));
            }

            // Split mk_rnn_w [768, 9728] into contiguous [768, 512], [768, 4608], [768, 4608]
            {
                const uint16_t* src = (const uint16_t*)dspark.mk_rnn_w.cpu_ptr;
                uint16_t* d_sm = (uint16_t*)dspark.mk_rnn_w_sm.cpu_ptr;
                uint16_t* d_y  = (uint16_t*)dspark.mk_rnn_w_y.cpu_ptr;
                uint16_t* d_f  = (uint16_t*)dspark.mk_rnn_w_f.cpu_ptr;
                for (uint32_t r = 0; r < 768u; ++r) {
                    const uint16_t* row = src + (size_t)r * 9728u;
                    std::memcpy(d_sm + (size_t)r * 512u, row, 512u * 2u);
                    std::memcpy(d_y  + (size_t)r * H,    row + 512u, H * 2u);
                    std::memcpy(d_f  + (size_t)r * H,    row + 512u + H, H * 2u);
                }
            }

            // Fold unembed[:VOCAB, H] @ hidden_out.weight [H, 256] -> fold_w_t [256, VOCAB] BF16
            // and unembed[:VOCAB, H] @ hidden_out.bias [H] -> fold_b [VOCAB] BF16
            std::vector<float> proj_f32((size_t)H * DSP_RANK);
            for (size_t i = 0; i < (size_t)H * DSP_RANK; ++i) proj_f32[i] = bf16_to_f32(hidden_out_w_host[i]);
            std::vector<float> bias_f32(H);
            for (size_t i = 0; i < H; ++i) bias_f32[i] = bf16_to_f32(hidden_out_b_host[i]);

            const uint16_t* unemb = (const uint16_t*)unembed.cpu_ptr;
            uint16_t* fw_t = (uint16_t*)dspark.fold_w_t.cpu_ptr;
            uint16_t* fb   = (uint16_t*)dspark.fold_b.cpu_ptr;

            constexpr uint32_t CHUNK = 8192;
            std::vector<float> head_f32((size_t)CHUNK * H);
            std::vector<float> out_w((size_t)CHUNK * DSP_RANK);
            std::vector<float> out_b(CHUNK);

            for (uint32_t v0 = 0; v0 < VOCAB; v0 += CHUNK) {
                uint32_t vc = std::min(CHUNK, VOCAB - v0);
                // Convert chunk to F32
                for (uint32_t i = 0; i < vc; ++i) {
                    const uint16_t* src = unemb + (size_t)(v0 + i) * H;
                    float* dst = head_f32.data() + (size_t)i * H;
                    for (uint32_t k = 0; k < H; ++k) dst[k] = bf16_to_f32(src[k]);
                }
                // out_w [vc, 256] = head_f32 [vc, H] @ proj_f32 [H, 256]
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                            (int)vc, (int)DSP_RANK, (int)H,
                            1.0f, head_f32.data(), (int)H,
                            proj_f32.data(), (int)DSP_RANK,
                            0.0f, out_w.data(), (int)DSP_RANK);
                // out_b [vc] = head_f32 [vc, H] @ bias_f32 [H]
                cblas_sgemv(CblasRowMajor, CblasNoTrans,
                            (int)vc, (int)H, 1.0f, head_f32.data(), (int)H,
                            bias_f32.data(), 1, 0.0f, out_b.data(), 1);
                for (uint32_t i = 0; i < vc; ++i) {
                    fb[v0 + i] = f32_to_bf16(out_b[i]);
                    for (uint32_t r = 0; r < DSP_RANK; ++r) {
                        fw_t[(size_t)r * VOCAB + (v0 + i)] = f32_to_bf16(out_w[(size_t)i * DSP_RANK + r]);
                    }
                }
            }
            // Quantize fold_w_t [256, VOCAB] -> int8 fold_w_q8 (51 MB -> fits 100% inside M5 Ultra 96 MB SLC!)
            {
                int8_t* fq8 = (int8_t*)dspark.fold_w_q8.cpu_ptr;
                float*  fsc = (float*)dspark.fold_w_sc.cpu_ptr;
                for (uint32_t r = 0; r < DSP_RANK; ++r) {
                    const uint16_t* row = fw_t + (size_t)r * VOCAB;
                    float amax = 0.0f;
                    for (uint32_t v = 0; v < VOCAB; ++v) amax = std::max(amax, std::fabs(bf16_to_f32(row[v])));
                    float sc = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
                    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    fsc[r] = sc;
                    int8_t* dst = fq8 + (size_t)r * VOCAB;
                    for (uint32_t v = 0; v < VOCAB; ++v) {
                        int q = (int)std::lrint(bf16_to_f32(row[v]) * inv);
                        dst[v] = (int8_t)std::clamp(q, -127, 127);
                    }
                }
            }

            // Runtime GPU quantize unembed[:VOCAB] -> Q4_G64 for draft base logits!
            // Note: unembed is in bank 1, q4_unembed is in bank 2 -> attach unembed's slab to bank 2 briefly or quantize on CPU?
            // Wait: mm_buf_attach_bank(ctx, unembed.buf, 2) is literally 1 line and already in metal_bridge.h!!
            if (q4_quant_pso) {
                mm_residency_commit(ctx);
                struct InkQ4Params { uint32_t M, N, K, _pad; };
                MMArgTable* at = mm_argtable_create(ctx, 8);
                mm_cmd_begin(ctx);
                mm_enc_begin(ctx);
                mm_enc_set_pipeline(ctx, q4_quant_pso);
                auto enc_q4 = [&](const ergo::Slice& src, const ergo::Slice& dw, const ergo::Slice& ds, const ergo::Slice& db, uint32_t N, uint32_t K) {
                    InkQ4Params qp{1, N, K, 0};
                    uint64_t pa = mm_push_constants(ctx, &qp, sizeof(qp));
                    mm_argtable_set_addr(at, 0, src.gpu_addr);
                    mm_argtable_set_addr(at, 1, dw.gpu_addr);
                    mm_argtable_set_addr(at, 2, ds.gpu_addr);
                    mm_argtable_set_addr(at, 3, db.gpu_addr);
                    mm_argtable_set_addr(at, 4, pa);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, N, K / 64u, 1, 64, 1, 1);
                };
                enc_q4(unembed, dspark.q4_unembed_w, dspark.q4_unembed_s, dspark.q4_unembed_b, VOCAB, H);
                for (uint32_t dl = 0; dl < DSP_LAYERS; ++dl) {
                    const auto& lw = dspark.layers[dl];
                    enc_q4(lw.qkv_blk,   lw.q4_qkv_blk.w,   lw.q4_qkv_blk.s,   lw.q4_qkv_blk.b,   8192u, H);
                    enc_q4(lw.o_proj,    lw.q4_o_proj.w,    lw.q4_o_proj.s,    lw.q4_o_proj.b,    H, 6144u);
                    enc_q4(lw.gate_proj, lw.q4_gate_proj.w, lw.q4_gate_proj.s, lw.q4_gate_proj.b, DSP_INTER, H);
                    enc_q4(lw.up_proj,   lw.q4_up_proj.w,   lw.q4_up_proj.s,   lw.q4_up_proj.b,   DSP_INTER, H);
                    enc_q4(lw.down_proj, lw.q4_down_proj.w, lw.q4_down_proj.s, lw.q4_down_proj.b, H, DSP_INTER);
                }
                mm_enc_end(ctx);
                mm_cmd_submit_and_wait(ctx, nullptr);
                mm_argtable_destroy(at);
            }
        }

        fprintf(stderr, "[weights] Loaded %.2f GiB weights (shared=%.2f/%.2f GiB, banks=%.2f/%.2f GiB, dspark=%s)\n",
                (double)total_bytes / (1024.0 * 1024.0 * 1024.0),
                (double)shared_arena->total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0),
                (double)shared_arena->total_slab_bytes() / (1024.0 * 1024.0 * 1024.0),
                (double)weight_arena->total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0),
                (double)weight_arena->total_slab_bytes() / (1024.0 * 1024.0 * 1024.0),
                dspark.loaded ? "ON" : "OFF");
        return true;
    }
};

} // namespace ink2
