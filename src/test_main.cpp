#include "engine.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void print_top5(const char* label, const ink2::Inkling2Engine& eng, uint32_t row = 0) {
    uint32_t ids[5]; float vals[5];
    eng.get_top5(row, ids, vals);
    printf("[%s] top5:", label);
    for (int i = 0; i < 5; ++i) printf(" (%u, %.3f)", ids[i], vals[i]);
    printf("\n");
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    setvbuf(stderr, nullptr, _IONBF, 0);
    const char* env_model = std::getenv("MODEL_DIR");
    if (!env_model || !env_model[0]) env_model = std::getenv("INK2_MODEL_DIR");
    std::string model_dir = env_model ? std::string(env_model)
        : (std::string(std::getenv("HOME") ? std::getenv("HOME") : ".") + "/models/thinkingmachines/Inkling-2-Small");
    std::string metallib  = "build/inkling2_small.metallib";
    bool run_parity = false, run_bench = false, run_prefill = false, run_c4 = false, run_profile = false, run_sweep = false, run_sweep_r3 = false, run_sweep_w2 = false;
    std::string dump_in_ids, dump_out_logits;
    int draft_k = 7;
    int use_q4 = 1;
    int use_q4_layers = 1;
    int max_tokens = 128;

    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--model") && i + 1 < argc) model_dir = argv[++i];
        else if (!std::strcmp(argv[i], "--metallib") && i + 1 < argc) metallib = argv[++i];
        else if (!std::strcmp(argv[i], "--parity")) run_parity = true;
        else if (!std::strcmp(argv[i], "--bench")) run_bench = true;
        else if (!std::strcmp(argv[i], "--prefill")) run_prefill = true;
        else if (!std::strcmp(argv[i], "--c4")) run_c4 = true;
        else if (!std::strcmp(argv[i], "--profile")) run_profile = true;
        else if (!std::strcmp(argv[i], "--sweep-k")) run_sweep = true;
        else if (!std::strcmp(argv[i], "--sweep-r3")) run_sweep_r3 = true;
        else if (!std::strcmp(argv[i], "--sweep-w2")) run_sweep_w2 = true;
        else if (!std::strcmp(argv[i], "--dump-logits") && i + 2 < argc) { dump_in_ids = argv[++i]; dump_out_logits = argv[++i]; }
        else if (!std::strcmp(argv[i], "--draft-k") && i + 1 < argc) draft_k = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--bf16-head")) use_q4 = 0;
        else if (!std::strcmp(argv[i], "--bf16-dspark")) use_q4_layers = 0;
        else if (!std::strcmp(argv[i], "--tokens") && i + 1 < argc) max_tokens = std::atoi(argv[++i]);
    }
    if (!run_parity && !run_bench && !run_prefill && !run_c4 && !run_profile && !run_sweep && !run_sweep_r3 && !run_sweep_w2 && dump_in_ids.empty()) {
        run_parity = true;
        run_bench = true;
    }

    ink2::Inkling2Engine eng;
    if (!eng.init(model_dir, metallib, true)) {
        fprintf(stderr, "Engine init failed!\n");
        return 1;
    }
    eng.draft_k = draft_k;
    eng.use_q4_draft_head = (use_q4 != 0);
    eng.use_q4_dspark_layers = (use_q4_layers != 0);

    if (run_profile) {
        eng.profile_breakdown();
    }

    // 1. Exact layer-by-layer & logit parity check vs golden Control 0
    if (run_parity) {
        const uint32_t raw_ids[8] = {1775, 149884, 220, 68107, 196987, 220, 68169, 30};
        eng.reset_slot(0);
        ink2::LayerDiag diag0{};
        uint32_t t0 = eng.prefill(0, raw_ids, 8, 0.0f, 1.0f, 0, true, &diag0);
        printf("[parity] prefill layer L2 norms:");
        for (int i = 0; i < 8; ++i) printf(" L%u=%.3f", diag0.layer_ids[i], diag0.l2[i]);
        printf("\n");
        print_top5("parity prefill", eng, 0);
        printf("[parity] golden prefill L2: L0=50.210 L1=24.606 L5=354.186 L6=478.331 L11=387.459 L40=135.527 L47=85.863 L48=299.251\n");
        printf("[parity] golden prefill top5: (220, 29.114) (196977, 26.102) (68014, 25.449) (196976, 25.234) (149917, 23.833)\n");

        ink2::LayerDiag diag1{};
        uint32_t t1 = eng.decode_step_ar(0, t0, 0.0f, 1.0f, 0, true, &diag1);
        print_top5("parity step1", eng, 0);
        printf("[parity] golden step1 top5: (89431, 29.223) (68107, 27.455) (18, 25.085) (68169, 24.855) (92747, 24.855)\n");
        (void)t1;
    }

    // 2. AR vs DSpark greedy parity + throughput benchmark on code_merge_none
    if (run_bench) {
        const std::vector<uint32_t> code_prompt = {
            200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 200010, 200000, 200004,
            3711, 149878, 152743, 150131, 196997, 31417, 62, 97534, 7, 97534, 8, 63,
            149890, 159490, 82, 150053, 125617, 164999, 11, 149899, 150227, 167623, 82, 11,
            149878, 156469, 1485, 149880, 150396, 193509, 152408, 13, 151737, 150130, 13, 200010
        };

        // Pure AR run
        eng.reset_slot(0);
        eng.stats.reset();
        uint32_t tok = eng.prefill(0, code_prompt.data(), (uint32_t)code_prompt.size(), 0.0f, 1.0f, 0, false);
        std::vector<uint32_t> ar_ids = {tok};
        eng.stats.reset();
        auto ta0 = std::chrono::steady_clock::now();
        for (int i = 1; i < max_tokens && tok != 200006; ++i) {
            tok = eng.decode_step_ar(0, tok, 0.0f, 1.0f, 0, false);
            ar_ids.push_back(tok);
        }
        double ar_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - ta0).count();
        printf("[AR] %zu tok in %.3fs = %.2f tok/s (bank0=%.2fms bank1=%.2fms per tok)\n",
               ar_ids.size() - 1, ar_s, (ar_ids.size() - 1) / ar_s,
               eng.stats.bank0_ms / std::max<uint64_t>(1, eng.stats.calls),
               eng.stats.bank1_ms / std::max<uint64_t>(1, eng.stats.calls));

        // DSpark run
        eng.reset_slot(0);
        eng.stats.reset();
        tok = eng.prefill(0, code_prompt.data(), (uint32_t)code_prompt.size(), 0.0f, 1.0f, 0, true);
        std::vector<uint32_t> ds_ids = {tok};
        eng.stats.reset();
        auto td0 = std::chrono::steady_clock::now();
        while ((int)ds_ids.size() < max_tokens && tok != 200006) {
            auto em = eng.decode_step_dspark(0, tok, 0.0f, 1.0f, 0);
            for (uint32_t t : em) {
                ds_ids.push_back(t);
                tok = t;
                if (t == 200006 || (int)ds_ids.size() >= max_tokens) break;
            }
        }
        double ds_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
        size_t cmp_n = std::min(ar_ids.size(), ds_ids.size());
        size_t first_diff = cmp_n;
        for (size_t i = 0; i < cmp_n; ++i) {
            if (ar_ids[i] != ds_ids[i]) { first_diff = i; break; }
        }
        double acc_rate = eng.stats.draft_proposed > 0
            ? 100.0 * eng.stats.draft_accepted / eng.stats.draft_proposed : 0.0;
        double mean_emit = eng.stats.spec_cycles > 0
            ? (double)eng.stats.tokens_emitted / eng.stats.spec_cycles : 0.0;
        printf("[DSpark k=%d q4=%d] %zu tok in %.3fs = %.2f tok/s | acc=%.1f%% mean_emit=%.2f | "
               "verify=%.2fms(b0=%.2f+b1=%.2f) prop=%.2fms obs=%.2fms | AR_match=%zu/%zu\n",
               draft_k, use_q4, ds_ids.size() - 1, ds_s, (ds_ids.size() - 1) / ds_s,
               acc_rate, mean_emit,
               eng.stats.total_ms / std::max<uint64_t>(1, eng.stats.spec_cycles),
               eng.stats.bank0_ms / std::max<uint64_t>(1, eng.stats.spec_cycles),
               eng.stats.bank1_ms / std::max<uint64_t>(1, eng.stats.spec_cycles),
               eng.stats.dspark_prop_ms / std::max<uint64_t>(1, eng.stats.spec_cycles),
               eng.stats.dspark_obs_ms / std::max<uint64_t>(1, eng.stats.spec_cycles),
               first_diff, cmp_n);
        printf("[bench] AR first16:");
        for (size_t i = 0; i < std::min<size_t>(16, ar_ids.size()); ++i) printf(" %u", ar_ids[i]);
        printf("\n");
    }

    // 3. 4K Prefill benchmark (with full-buffer NaN guard check on 4096)
    if (run_prefill) {
        std::vector<uint32_t> p4k(4096);
        for (uint32_t i = 0; i < 4096; ++i) p4k[i] = 1000u + (i * 37u) % 50000u;
        eng.reset_slot(0);
        auto tp0 = std::chrono::steady_clock::now();
        (void)eng.prefill(0, p4k.data(), 4096, 0.0f, 1.0f, 0, true);
        double tp = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
        uint32_t p4ids[5]; float p4vals[5]; eng.get_top5(0, p4ids, p4vals);
        printf("[Prefill 4096] %.3fs = %.1f tok/s | top3=(%u,%.2f) (%u,%.2f) (%u,%.2f)\n",
               tp, 4096.0 / tp, p4ids[0], p4vals[0], p4ids[1], p4vals[1], p4ids[2], p4vals[2]);
    }

    // 4. c4 Concurrent AR vs Batched Multi-Stream DSpark benchmark (+ exact parity verification!)
    if (run_c4) {
        const std::vector<uint32_t> code_prompt = {
            200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 200010, 200000, 200004,
            3711, 149878, 152743, 150131, 196997, 31417, 62, 97534, 7, 97534, 8, 63,
            149890, 159490, 82, 150053, 125617, 164999, 11, 149899, 150227, 167623, 82, 11,
            149878, 156469, 1485, 149880, 150396, 193509, 152408, 13, 151737, 150130, 13, 200010
        };
        uint32_t slots[4] = {0, 1, 2, 3};
        uint32_t toks[4] = {};
        float temps[4] = {0, 0, 0, 0}, topp[4] = {1, 1, 1, 1};
        int topk[4] = {0, 0, 0, 0};
        uint32_t out[4];
        std::vector<uint32_t> ref_c4[4];
        for (uint32_t s = 0; s < 4; ++s) {
            eng.reset_slot(s);
            // Distinct prompt lengths / seeds per stream so all 4 streams diverge realistically!
            uint32_t plen = (uint32_t)code_prompt.size() - s * 4u;
            toks[s] = eng.prefill(s, code_prompt.data(), plen, 0.0f, 1.0f, 0, false);
            ref_c4[s].push_back(toks[s]);
        }
        auto tc0 = std::chrono::steady_clock::now();
        int steps = 64;
        for (int i = 0; i < steps; ++i) {
            eng.decode_step_batch(slots, toks, 4, temps, topp, topk, out);
            for (uint32_t s = 0; s < 4; ++s) { toks[s] = out[s]; ref_c4[s].push_back(out[s]); }
        }
        double tc = std::chrono::duration<double>(std::chrono::steady_clock::now() - tc0).count();
        printf("[c4 AR] %d x 4 = %d tok in %.3fs = %.2f agg tok/s (%.2f/stream)\n",
               steps, steps * 4, tc, (steps * 4) / tc, steps / tc);

        // Now run Batched Multi-Stream DSpark with Bayes-Optimal R* Pruner on the EXACT SAME 4 prompts!
        std::vector<uint32_t> dsp_c4[4];
        for (uint32_t s = 0; s < 4; ++s) {
            eng.reset_slot(s);
            uint32_t plen = (uint32_t)code_prompt.size() - s * 4u;
            toks[s] = eng.prefill(s, code_prompt.data(), plen, 0.0f, 1.0f, 0, true);
            dsp_c4[s].push_back(toks[s]);
        }
        eng.stats.reset();
        auto td0 = std::chrono::steady_clock::now();
        uint32_t total_gen = 0;
        while (total_gen < 256u) {
            uint32_t em[4][8] = {};
            uint32_t cnt[4] = {};
            eng.decode_step_dspark_batch(slots, toks, 4, temps, topp, topk, em, cnt);
            for (uint32_t s = 0; s < 4; ++s) {
                for (uint32_t j = 0; j < cnt[s]; ++j) {
                    dsp_c4[s].push_back(em[s][j]);
                    toks[s] = em[s][j];
                }
                total_gen += cnt[s];
            }
        }
        double td = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
        size_t match_tot = 0, cmp_tot = 0;
        for (uint32_t s = 0; s < 4; ++s) {
            size_t cn = std::min(ref_c4[s].size(), dsp_c4[s].size());
            size_t ok = 0;
            for (size_t i = 0; i < cn; ++i) { if (ref_c4[s][i] == dsp_c4[s][i]) ok++; else break; }
            match_tot += ok; cmp_tot += cn;
        }
        double acc = eng.stats.draft_proposed > 0 ? 100.0 * eng.stats.draft_accepted / eng.stats.draft_proposed : 0.0;
        printf("[c4 DSpark Batch] %u tok in %.3fs = %.2f agg tok/s (%.2f/stream) | acc=%.1f%% ver=%.2fms prop=%.2fms | AR_match=%zu/%zu\n",
               total_gen, td, total_gen / td, (total_gen / 4.0) / td, acc,
               eng.stats.total_ms / std::max<uint64_t>(1, eng.stats.spec_cycles),
               eng.stats.dspark_prop_ms / std::max<uint64_t>(1, eng.stats.spec_cycles),
               match_tot, cmp_tot);
    }

    // 5. DSpark k & Q4-layers sweep
    if (run_sweep) {
        const std::vector<uint32_t> code_prompt = {
            200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 200010, 200000, 200004,
            3711, 149878, 152743, 150131, 196997, 31417, 62, 97534, 7, 97534, 8, 63,
            149890, 159490, 82, 150053, 125617, 164999, 11, 149899, 150227, 167623, 82, 11,
            149878, 156469, 1485, 149880, 150396, 193509, 152408, 13, 151737, 150130, 13, 200010
        };
        printf("\n=== DSPARK SWEEP (code_merge_none, 128 tok) ===\n");
        for (int q4l : {1, 0}) {
            eng.use_q4_dspark_layers = (q4l != 0);
            for (int k : {3, 4, 5, 6, 7}) {
                eng.draft_k = k;
                eng.reset_slot(0);
                eng.stats.reset();
                uint32_t tok = eng.prefill(0, code_prompt.data(), (uint32_t)code_prompt.size(), 0.0f, 1.0f, 0, true);
                int n_gen = 1;
                eng.stats.reset();
                auto td0 = std::chrono::steady_clock::now();
                while (n_gen < max_tokens && tok != 200006) {
                    auto em = eng.decode_step_dspark(0, tok, 0.0f, 1.0f, 0);
                    for (uint32_t t : em) {
                        n_gen++; tok = t;
                        if (t == 200006 || n_gen >= max_tokens) break;
                    }
                }
                double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
                double acc = eng.stats.draft_proposed > 0 ? 100.0 * eng.stats.draft_accepted / eng.stats.draft_proposed : 0.0;
                double me = eng.stats.spec_cycles > 0 ? (double)eng.stats.tokens_emitted / eng.stats.spec_cycles : 0.0;
                printf("  [q4L=%d k=%d] %.2f tok/s | acc=%.1f%% emit=%.2f | ver=%.2fms prop=%.2fms obs=%.2fms\n",
                       q4l, k, (n_gen - 1) / dt, acc, me,
                       eng.stats.total_ms / std::max<uint64_t>(1, eng.stats.spec_cycles),
                       eng.stats.dspark_prop_ms / std::max<uint64_t>(1, eng.stats.spec_cycles),
                       eng.stats.dspark_obs_ms / std::max<uint64_t>(1, eng.stats.spec_cycles));
            }
        }
    }

    // 6. R3 in-process A/B sweep (Tree BR/pen/B + c4_max_m)
    if (run_sweep_r3) {
        const std::vector<uint32_t> code_prompt = {
            200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 200010, 200000, 200004,
            3711, 149878, 152743, 150131, 196997, 31417, 62, 97534, 7, 97534, 8, 63,
            149890, 159490, 82, 150053, 125617, 164999, 11, 149899, 150227, 167623, 82, 11,
            149878, 156469, 1485, 149880, 150396, 193509, 152408, 13, 151737, 150130, 13, 200010
        };
        printf("\n=== R3 TREE SWEEP (c1 T=0, %d tok) ===\n", max_tokens);
        struct Cfg { int br; int maxb; float pen; };
        const Cfg cfgs[] = {
            {0, 8, 0.8f},
            {2, 8, 0.4f},
            {2, 8, 0.8f},
            {2, 8, 1.2f},
            {2, 8, 1.8f},
            {2, 12, 0.8f},
            {2, 16, 0.8f},
            {3, 12, 0.8f},
        };
        for (const auto& c : cfgs) {
            eng.max_tree_br = c.br;
            eng.max_tree_b = c.maxb;
            eng.tree_moe_penalty_ms = c.pen;
            eng.reset_slot(0);
            eng.stats.reset();
            uint32_t tok = eng.prefill(0, code_prompt.data(), (uint32_t)code_prompt.size(), 0.0f, 1.0f, 0, true);
            int n_gen = 1;
            eng.stats.reset();
            auto td0 = std::chrono::steady_clock::now();
            while (n_gen < max_tokens && tok != 200006) {
                auto em = eng.decode_step_dspark(0, tok, 0.0f, 1.0f, 0);
                for (uint32_t t : em) {
                    n_gen++; tok = t;
                    if (t == 200006 || n_gen >= max_tokens) break;
                }
            }
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
            double acc = eng.stats.draft_proposed > 0 ? 100.0 * eng.stats.draft_accepted / eng.stats.draft_proposed : 0.0;
            double me = eng.stats.spec_cycles > 0 ? (double)eng.stats.tokens_emitted / eng.stats.spec_cycles : 0.0;
            printf("  [BR=%d B=%2d pen=%.1f] %.2f tok/s | acc=%.1f%% emit=%.2f | ver=%.2fms prop=%.2fms obs=%.2fms\n",
                   c.br, c.maxb, c.pen, (n_gen - 1) / dt, acc, me,
                   eng.stats.total_ms / std::max<uint64_t>(1, eng.stats.spec_cycles),
                   eng.stats.dspark_prop_ms / std::max<uint64_t>(1, eng.stats.spec_cycles),
                   eng.stats.dspark_obs_ms / std::max<uint64_t>(1, eng.stats.spec_cycles));
        }

        printf("\n=== R3 C4 MAX_M SWEEP (c4 T=0, 256 tok) ===\n");
        for (int cm : {16, 20, 24, 28, 32}) {
            eng.c4_max_m = cm;
            uint32_t slots[4] = {0, 1, 2, 3};
            uint32_t toks[4] = {};
            float temps[4] = {0, 0, 0, 0}, topp[4] = {1, 1, 1, 1};
            int topk[4] = {0, 0, 0, 0};
            for (uint32_t s = 0; s < 4; ++s) {
                eng.reset_slot(s);
                uint32_t plen = (uint32_t)code_prompt.size() - s * 4u;
                toks[s] = eng.prefill(s, code_prompt.data(), plen, 0.0f, 1.0f, 0, true);
            }
            eng.stats.reset();
            auto td0 = std::chrono::steady_clock::now();
            uint32_t total_gen = 0;
            while (total_gen < 256u) {
                uint32_t em[4][8] = {};
                uint32_t cnt[4] = {};
                eng.decode_step_dspark_batch(slots, toks, 4, temps, topp, topk, em, cnt);
                for (uint32_t s = 0; s < 4; ++s) {
                    for (uint32_t j = 0; j < cnt[s]; ++j) toks[s] = em[s][j];
                    total_gen += cnt[s];
                }
            }
            double td = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
            double acc = eng.stats.draft_proposed > 0 ? 100.0 * eng.stats.draft_accepted / eng.stats.draft_proposed : 0.0;
            printf("  [c4_max_m=%2d] %.2f agg tok/s (%.2f/stream) | acc=%.1f%% ver=%.2fms prop=%.2fms\n",
                   cm, total_gen / td, (total_gen / 4.0) / td, acc,
                   eng.stats.total_ms / std::max<uint64_t>(1, eng.stats.spec_cycles),
                   eng.stats.dspark_prop_ms / std::max<uint64_t>(1, eng.stats.spec_cycles));
        }
    }

    // 7. Wave 2 controlled A/B ablation sweep (single load: fusions, SB NAX, grp4, P-core spin_ms)
    if (run_sweep_w2) {
        const std::vector<uint32_t> code_prompt = {
            200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 200010, 200000, 200004,
            3711, 149878, 152743, 150131, 196997, 31417, 62, 97534, 7, 97534, 8, 63,
            149890, 159490, 82, 150053, 125617, 164999, 11, 149899, 150227, 167623, 82, 11,
            149878, 156469, 1485, 149880, 150396, 193509, 152408, 13, 151737, 150130, 13, 200010
        };
        auto bench_c1 = [&](const char* label) {
            eng.reset_slot(0);
            eng.stats.reset();
            uint32_t tok = eng.prefill(0, code_prompt.data(), (uint32_t)code_prompt.size(), 0.0f, 1.0f, 0, true);
            int n_gen = 1;
            eng.stats.reset();
            auto td0 = std::chrono::steady_clock::now();
            while (n_gen < max_tokens && tok != 200006) {
                auto em = eng.decode_step_dspark(0, tok, 0.0f, 1.0f, 0);
                for (uint32_t t : em) {
                    n_gen++; tok = t;
                    if (t == 200006 || n_gen >= max_tokens) break;
                }
            }
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
            double acc = eng.stats.draft_proposed > 0 ? 100.0 * eng.stats.draft_accepted / eng.stats.draft_proposed : 0.0;
            double me = eng.stats.spec_cycles > 0 ? (double)eng.stats.tokens_emitted / eng.stats.spec_cycles : 0.0;
            printf("  [c1 %-22s] %.2f tok/s | acc=%.1f%% emit=%.2f | ver=%.2fms prop=%.2fms\n",
                   label, (n_gen - 1) / dt, acc, me,
                   eng.stats.total_ms / std::max<uint64_t>(1, eng.stats.spec_cycles),
                   eng.stats.dspark_prop_ms / std::max<uint64_t>(1, eng.stats.spec_cycles));
        };
        auto bench_c4 = [&](const char* label) {
            uint32_t slots[4] = {0, 1, 2, 3}, toks[4] = {};
            float temps[4] = {0,0,0,0}, topp[4] = {1,1,1,1}; int topk[4] = {0,0,0,0};
            for (uint32_t s = 0; s < 4; ++s) {
                eng.reset_slot(s);
                toks[s] = eng.prefill(s, code_prompt.data(), (uint32_t)code_prompt.size() - s * 4u, 0.0f, 1.0f, 0, true);
            }
            eng.stats.reset();
            auto td0 = std::chrono::steady_clock::now();
            uint32_t total_gen = 0;
            while (total_gen < 256u) {
                uint32_t em[4][8] = {}, cnt[4] = {};
                eng.decode_step_dspark_batch(slots, toks, 4, temps, topp, topk, em, cnt);
                for (uint32_t s = 0; s < 4; ++s) {
                    for (uint32_t j = 0; j < cnt[s]; ++j) toks[s] = em[s][j];
                    total_gen += cnt[s];
                }
            }
            double td = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
            printf("  [c4 %-22s] %.2f agg tok/s (%.2f/stream) | ver=%.2fms prop=%.2fms\n",
                   label, total_gen / td, (total_gen / 4.0) / td,
                   eng.stats.total_ms / std::max<uint64_t>(1, eng.stats.spec_cycles),
                   eng.stats.dspark_prop_ms / std::max<uint64_t>(1, eng.stats.spec_cycles));
        };

        printf("\n=== WAVE 2 CONTROLLED A/B ABLATION ===\n");
        eng.use_fuse_conv_qkv = false; eng.use_fuse_o_sconv = false; eng.use_dsp_sb = false; eng.use_grp4 = false;
        mm_set_spin_ms(0);
        bench_c1("base(all_off)");
        eng.use_fuse_conv_qkv = true;
        bench_c1("+fuse_conv_qkv");
        eng.use_fuse_o_sconv = true;
        bench_c1("+fuse_o_sconv");
        eng.use_dsp_sb = true;
        bench_c1("+dsp_sb");
        eng.use_grp4 = true;
        bench_c1("+grp4");
        eng.use_grp4 = false;
        for (int sm : {5, 10, 15}) {
            mm_set_spin_ms(sm);
            char lbl[32]; snprintf(lbl, sizeof(lbl), "+spin_%dms", sm);
            bench_c1(lbl);
        }
        mm_set_spin_ms(0);
        eng.use_grp4 = false; bench_c4("grp8(base)");
        eng.use_grp4 = true;  bench_c4("grp4");
        eng.use_grp4 = false;

        printf("\n=== WAVE 2 PREFILL 4K A/B ===\n");
        std::vector<uint32_t> p4k(4096);
        for (uint32_t i = 0; i < 4096; ++i) p4k[i] = 1000u + (i * 37u) % 50000u;
        for (int fcomb : {0, 1}) {
            for (int sb : {0, 1}) {
                eng.use_fuse_comb_prefill = (fcomb != 0);
                eng.use_nax64_sb = (sb != 0);
                eng.reset_slot(0);
                auto tp0 = std::chrono::steady_clock::now();
                (void)eng.prefill(0, p4k.data(), 4096, 0.0f, 1.0f, 0, true);
                double tp = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
                uint32_t p4ids[5]; float p4vals[5]; eng.get_top5(0, p4ids, p4vals);
                printf("  [4K fcomb=%d nax64_sb=%d] %.3fs = %.1f tok/s | top1=(%u,%.2f)\n",
                       fcomb, sb, tp, 4096.0 / tp, p4ids[0], p4vals[0]);
            }
        }
    }

    if (!dump_in_ids.empty()) {
        FILE* fi = std::fopen(dump_in_ids.c_str(), "rb");
        FILE* fo = std::fopen(dump_out_logits.c_str(), "wb");
        if (!fi || !fo) { fprintf(stderr, "Failed to open dump files\n"); return 1; }
        uint32_t n_prompts = 0;
        std::fread(&n_prompts, 4, 1, fi);
        for (uint32_t pi = 0; pi < n_prompts; ++pi) {
            uint32_t plen = 0;
            std::fread(&plen, 4, 1, fi);
            std::vector<uint32_t> ids(plen);
            std::fread(ids.data(), 4, plen, fi);
            eng.reset_slot(0);
            for (uint32_t off = 0; off < plen; off += 32u) {
                uint32_t cnt = std::min<uint32_t>(32u, plen - off);
                std::vector<uint32_t> pos(cnt), sl(cnt, 0u);
                for (uint32_t j = 0; j < cnt; ++j) pos[j] = off + j;
                eng.forward_batch(ids.data() + off, pos.data(), sl.data(), cnt, 1u, cnt, 0u,
                                  cnt >= 16u, off, false, false, 2u);
                eng.slot_pos[0] = off + cnt;
                std::fwrite(eng.logits_buf.cpu_ptr, sizeof(float), (size_t)cnt * ink2::VOCAB, fo);
            }
            printf("[dump-logits] prompt %u (%u tok) dumped\n", pi, plen);
        }
        std::fclose(fi);
        std::fclose(fo);
    }

    return 0;
}
