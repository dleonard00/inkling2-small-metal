#include "engine.hpp"
#include <cstring>

extern "C" {

void* ink2_create(const char* model_dir, const char* metallib_path, int enable_dspark) {
    auto* eng = new ink2::Inkling2Engine();
    if (!eng->init(model_dir, metallib_path, enable_dspark != 0)) {
        delete eng;
        return nullptr;
    }
    return eng;
}

void ink2_destroy(void* handle) {
    if (!handle) return;
    auto* eng = static_cast<ink2::Inkling2Engine*>(handle);
    eng->shutdown();
    delete eng;
}

void ink2_set_dspark(void* handle, int draft_k, int use_q4_head) {
    if (!handle) return;
    auto* eng = static_cast<ink2::Inkling2Engine*>(handle);
    eng->draft_k = draft_k;
    eng->use_q4_draft_head = (use_q4_head != 0);
}

void ink2_set_opt(void* handle, int use_bayes_pruner) {
    if (!handle) return;
    auto* eng = static_cast<ink2::Inkling2Engine*>(handle);
    eng->enable_bayes_pruner = (use_bayes_pruner != 0);
}

void ink2_reset_slot(void* handle, uint32_t slot) {
    if (!handle) return;
    static_cast<ink2::Inkling2Engine*>(handle)->reset_slot(slot);
}

void ink2_copy_slot(void* handle, uint32_t src_slot, uint32_t dst_slot, uint32_t prefix_len) {
    if (!handle) return;
    static_cast<ink2::Inkling2Engine*>(handle)->copy_slot_state(src_slot, dst_slot, prefix_len);
}

uint32_t ink2_slot_pos(void* handle, uint32_t slot) {
    if (!handle || slot >= ink2::Inkling2Engine::MAX_SLOTS) return 0;
    return static_cast<ink2::Inkling2Engine*>(handle)->slot_pos[slot];
}

uint32_t ink2_prefill(void* handle, uint32_t slot, const uint32_t* tokens, uint32_t n_tokens,
                      float temperature, float top_p, int top_k, int observe_dspark) {
    if (!handle) return 0;
    return static_cast<ink2::Inkling2Engine*>(handle)->prefill(
        slot, tokens, n_tokens, temperature, top_p, top_k, observe_dspark != 0, nullptr);
}

uint32_t ink2_decode_ar(void* handle, uint32_t slot, uint32_t tok,
                        float temperature, float top_p, int top_k, int observe_dspark) {
    if (!handle) return 0;
    return static_cast<ink2::Inkling2Engine*>(handle)->decode_step_ar(
        slot, tok, temperature, top_p, top_k, observe_dspark != 0, nullptr);
}

void ink2_decode_batch(void* handle, const uint32_t* slots, const uint32_t* toks, uint32_t n_active,
                       const float* temps, const float* top_ps, const int* top_ks, uint32_t* out_toks) {
    if (!handle) return;
    static_cast<ink2::Inkling2Engine*>(handle)->decode_step_batch(
        slots, toks, n_active, temps, top_ps, top_ks, out_toks);
}

uint32_t ink2_decode_dspark(void* handle, uint32_t slot, uint32_t anchor_tok,
                            float temperature, float top_p, int top_k, uint32_t* out_emitted) {
    if (!handle) return 0;
    auto v = static_cast<ink2::Inkling2Engine*>(handle)->decode_step_dspark(
        slot, anchor_tok, temperature, top_p, top_k);
    for (size_t i = 0; i < v.size(); ++i) out_emitted[i] = v[i];
    return (uint32_t)v.size();
}

void ink2_decode_dspark_batch(void* handle, const uint32_t* slots, const uint32_t* anchor_toks, uint32_t n_active,
                              const float* temps, const float* top_ps, const int* top_ks,
                              uint32_t* out_emitted_flat, uint32_t* out_counts) {
    if (!handle || n_active == 0u) return;
    uint32_t em[ink2::Inkling2Engine::MAX_SLOTS][8] = {};
    uint32_t cnt[ink2::Inkling2Engine::MAX_SLOTS] = {};
    static_cast<ink2::Inkling2Engine*>(handle)->decode_step_dspark_batch(
        slots, anchor_toks, n_active, temps, top_ps, top_ks, em, cnt);
    for (uint32_t r = 0; r < n_active; ++r) {
        out_counts[r] = cnt[r];
        for (uint32_t j = 0; j < cnt[r]; ++j) out_emitted_flat[r * 8u + j] = em[r][j];
    }
}

void ink2_get_stats(void* handle, double* out_vals6) {
    if (!handle || !out_vals6) return;
    auto& st = static_cast<ink2::Inkling2Engine*>(handle)->stats;
    out_vals6[0] = st.total_ms;
    out_vals6[1] = st.bank0_ms;
    out_vals6[2] = st.bank1_ms;
    out_vals6[3] = st.dspark_prop_ms;
    out_vals6[4] = (double)st.draft_accepted;
    out_vals6[5] = (double)st.draft_proposed;
}

void ink2_reset_stats(void* handle) {
    if (!handle) return;
    static_cast<ink2::Inkling2Engine*>(handle)->stats.reset();
}

} // extern "C"
