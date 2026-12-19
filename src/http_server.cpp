// ============================================================================
// inkling2-http — Native C++20 Bare-Metal HTTP/1.1 + SSE Server for Inkling-2-Small
// Zero Python / Zero GIL / Zero ctypes in hot decode & SSE loop!
// O(1) Native ByteLevel BPE Detokenizer + Dedicated QOS_CLASS_USER_INTERACTIVE
// C++ GPU worker thread overlapped with per-connection TCP_NODELAY SSE threads.
// 100% OpenAI (/v1/chat/completions, /v1/completions, /v1/models, /health)
// and Anthropic (/v1/messages NS+SSE) compatible.
// ============================================================================
#include "engine.hpp"
#include "bpe_detok.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace ink2;

static constexpr uint32_t TOK_USER             = 200000u;
static constexpr uint32_t TOK_MODEL            = 200001u;
static constexpr uint32_t TOK_SYSTEM           = 200002u;
static constexpr uint32_t TOK_CONTENT_TEXT     = 200004u;
static constexpr uint32_t TOK_EOS              = 200006u;
static constexpr uint32_t TOK_CONTENT_THINK    = 200008u;
static constexpr uint32_t TOK_END_MESSAGE      = 200010u;
static constexpr uint32_t TOK_INVOKE_TOOL_JSON = 200049u;
static constexpr uint32_t TOK_INVOKE_TOOL_TEXT = 200057u;

static inline bool is_stop_id(uint32_t t) {
    return t == TOK_EOS;
}

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out.append("\\\""); break;
            case '\\': out.append("\\\\"); break;
            case '\b': out.append("\\b"); break;
            case '\f': out.append("\\f"); break;
            case '\n': out.append("\\n"); break;
            case '\r': out.append("\\r"); break;
            case '\t': out.append("\\t"); break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out.append(buf);
                } else {
                    out.push_back((char)c);
                }
        }
    }
    return out;
}

static std::string gen_hex_id(const char* prefix, size_t nhex) {
    static std::atomic<uint64_t> ctr{1};
    uint64_t x = (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count() ^
                 (ctr.fetch_add(1, std::memory_order_relaxed) * 0x9e3779b97f4a7c15ull);
    static const char hex[] = "0123456789abcdef";
    std::string s(prefix);
    for (size_t i = 0; i < nhex; ++i) {
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        s.push_back(hex[(x * 0x2545F4914F6CDD1Dull >> 60) & 0xF]);
    }
    return s;
}

// ============================================================================
// Prompt-Only Tokenizer Helper Pipe (called ONCE per request before prefill!)
// ============================================================================
struct ParsedPrompt {
    bool ok = false;
    std::string error;
    std::vector<uint32_t> ids;
    bool stream = false;
    bool include_usage = false;
    int max_tokens = 1024;
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    uint64_t seed = 42;
    std::vector<std::string> stop_strings;
    std::string model;
};

class TokenizerClient {
public:
    pid_t pid_ = -1;
    int to_child_ = -1;
    int from_child_ = -1;
    FILE* from_fp_ = nullptr;
    std::mutex mu_;

    ~TokenizerClient() { stop(); }

    bool start(const std::string& py_bin, const std::string& helper_script, const std::string& model_dir) {
        int p_in[2], p_out[2];
        if (pipe(p_in) != 0 || pipe(p_out) != 0) return false;
        pid_t pid = fork();
        if (pid < 0) return false;
        if (pid == 0) {
            dup2(p_in[0], STDIN_FILENO);
            dup2(p_out[1], STDOUT_FILENO);
            close(p_in[0]); close(p_in[1]);
            close(p_out[0]); close(p_out[1]);
            const char* argv[] = {py_bin.c_str(), helper_script.c_str(), model_dir.c_str(), nullptr};
            execv(py_bin.c_str(), (char* const*)argv);
            _exit(127);
        }
        close(p_in[0]);
        close(p_out[1]);
        pid_ = pid;
        to_child_ = p_in[1];
        from_child_ = p_out[0];
        from_fp_ = fdopen(from_child_, "r");
        if (!from_fp_) return false;
        char buf[256];
        if (!fgets(buf, sizeof(buf), from_fp_) || strncmp(buf, "READY", 5) != 0) {
            fprintf(stderr, "[http] tokenizer_helper failed to become READY\n");
            return false;
        }
        fprintf(stderr, "[http] Prompt tokenizer helper READY (pid=%d)\n", (int)pid_);
        return true;
    }

    void stop() {
        if (to_child_ >= 0) { close(to_child_); to_child_ = -1; }
        if (from_fp_) { fclose(from_fp_); from_fp_ = nullptr; from_child_ = -1; }
        if (pid_ > 0) {
            kill(pid_, SIGTERM);
            int st = 0;
            waitpid(pid_, &st, 0);
            pid_ = -1;
        }
    }

    static bool write_all(int fd, const char* data, size_t len) {
        size_t off = 0;
        while (off < len) {
            ssize_t w = ::write(fd, data + off, len - off);
            if (w <= 0) return false;
            off += (size_t)w;
        }
        return true;
    }

    ParsedPrompt parse_and_tokenize(const std::string& raw_body, const char* endpoint) {
        ParsedPrompt res;
        std::string line;
        line.reserve(raw_body.size() + 48);
        bool injected = false;
        for (char c : raw_body) {
            if (c == '\n' || c == '\r') {
                line.push_back(' ');
            } else {
                line.push_back(c);
                if (!injected && c == '{') {
                    line.append("\"_endpoint\":\"");
                    line.append(endpoint);
                    line.append("\",");
                    injected = true;
                }
            }
        }
        line.push_back('\n');

        std::string resp;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (to_child_ < 0 || !from_fp_) { res.error = "tokenizer helper unavailable"; return res; }
            if (!write_all(to_child_, line.data(), line.size())) { res.error = "pipe write failed"; return res; }
            char* lbuf = nullptr;
            size_t cap = 0;
            ssize_t n = getline(&lbuf, &cap, from_fp_);
            if (n > 0) resp.assign(lbuf, (size_t)n);
            free(lbuf);
        }
        if (resp.empty()) { res.error = "empty tokenizer response"; return res; }

        if (resp.find("\"error\"") != std::string::npos) {
            res.error = resp;
            return res;
        }

        auto find_val = [&](const char* key) -> size_t {
            std::string pat = std::string("\"") + key + "\"";
            size_t p = resp.find(pat);
            if (p == std::string::npos) return std::string::npos;
            p = resp.find(':', p + pat.size());
            if (p == std::string::npos) return std::string::npos;
            ++p;
            BpeDetokenizer::skip_ws(resp, p);
            return p;
        };

        size_t p = find_val("ids");
        if (p == std::string::npos || resp[p] != '[') { res.error = "missing ids"; return res; }
        ++p;
        while (p < resp.size()) {
            BpeDetokenizer::skip_ws(resp, p);
            if (p >= resp.size() || resp[p] == ']') break;
            if (resp[p] == ',') { ++p; continue; }
            char* endp = nullptr;
            unsigned long v = std::strtoul(resp.c_str() + p, &endp, 10);
            if (!endp || endp == resp.c_str() + p) break;
            res.ids.push_back((uint32_t)v);
            p = (size_t)(endp - resp.c_str());
        }
        if ((p = find_val("stream")) != std::string::npos) res.stream = (resp.compare(p, 4, "true") == 0);
        if ((p = find_val("include_usage")) != std::string::npos) res.include_usage = (resp.compare(p, 4, "true") == 0);
        if ((p = find_val("max_tokens")) != std::string::npos) res.max_tokens = std::max(1, (int)std::strtol(resp.c_str() + p, nullptr, 10));
        if ((p = find_val("temperature")) != std::string::npos) res.temperature = std::strtof(resp.c_str() + p, nullptr);
        if ((p = find_val("top_p")) != std::string::npos) res.top_p = std::strtof(resp.c_str() + p, nullptr);
        if ((p = find_val("top_k")) != std::string::npos) res.top_k = (int)std::strtol(resp.c_str() + p, nullptr, 10);
        if ((p = find_val("seed")) != std::string::npos && resp.compare(p, 4, "null") != 0) {
            res.seed = (uint64_t)std::strtoull(resp.c_str() + p, nullptr, 10);
        } else {
            res.seed = (res.temperature > 1e-6f)
                ? ((uint64_t)std::chrono::high_resolution_clock::now().time_since_epoch().count() & 0xFFFFFFFFull)
                : 42ull;
        }
        if ((p = find_val("model")) != std::string::npos && resp[p] == '"') {
            BpeDetokenizer::parse_json_string(resp, p, res.model);
        }
        if ((p = find_val("stop")) != std::string::npos && resp[p] == '[') {
            ++p;
            while (p < resp.size()) {
                BpeDetokenizer::skip_ws(resp, p);
                if (p >= resp.size() || resp[p] == ']') break;
                if (resp[p] == ',') { ++p; continue; }
                std::string st;
                if (!BpeDetokenizer::parse_json_string(resp, p, st)) break;
                if (!st.empty()) res.stop_strings.push_back(std::move(st));
            }
        }
        res.ok = !res.ids.empty();
        return res;
    }
};

// ============================================================================
// Inkling-2 O(1) Token-ID State Machine (Thinking / Text / Tool Call JSON)
// ============================================================================
struct InklingTokenState {
    enum Mode { IDLE, HEADER, THINKING, TEXT, TOOL_JSON, TOOL_TEXT };
    Mode mode = IDLE;
    StreamDetok think_detok;
    StreamDetok text_detok;
    StreamDetok tool_detok;
    std::string tool_buf;
    std::vector<std::string> completed_tool_jsons;

    // Feeds 1 token ID; appends any incremental thinking or text delta to out_think / out_text.
    void feed(uint32_t tid, const BpeDetokenizer& detok, std::string& out_think, std::string& out_text) {
        if (tid == TOK_MODEL) {
            flush_current(out_think, out_text);
            mode = HEADER; // Suppress pre-channel tool name until <|content_text|>/<|content_thinking|>/<|content_invoke_tool_json|>
            return;
        }
        if (tid == TOK_CONTENT_THINK) {
            flush_current(out_think, out_text);
            mode = THINKING;
            return;
        }
        if (tid == TOK_CONTENT_TEXT) {
            flush_current(out_think, out_text);
            mode = TEXT;
            return;
        }
        if (tid == TOK_INVOKE_TOOL_JSON) {
            flush_current(out_think, out_text);
            tool_buf.clear();
            tool_detok.clear();
            mode = TOOL_JSON;
            return;
        }
        if (tid == TOK_INVOKE_TOOL_TEXT) {
            flush_current(out_think, out_text);
            tool_buf.clear();
            tool_detok.clear();
            mode = TOOL_TEXT;
            return;
        }
        if (tid == TOK_END_MESSAGE) {
            flush_current(out_think, out_text);
            if (mode == TOOL_JSON && !tool_buf.empty()) {
                completed_tool_jsons.push_back(tool_buf);
                tool_buf.clear();
            }
            mode = IDLE;
            return;
        }
        if (tid >= 200000u) return;
        if (mode == HEADER) return;

        const std::string& raw = detok.bytes_of(tid);
        if (mode == THINKING) {
            out_think.append(think_detok.push_bytes(raw));
        } else if (mode == TOOL_JSON || mode == TOOL_TEXT) {
            tool_buf.append(tool_detok.push_bytes(raw));
        } else {
            if (mode == IDLE) mode = TEXT;
            out_text.append(text_detok.push_bytes(raw));
        }
    }

    void flush_current(std::string& out_think, std::string& out_text) {
        if (mode == THINKING) {
            out_think.append(think_detok.flush());
            think_detok.clear();
        } else if (mode == TEXT) {
            out_text.append(text_detok.flush());
            text_detok.clear();
        } else if (mode == TOOL_JSON || mode == TOOL_TEXT) {
            tool_buf.append(tool_detok.flush());
            tool_detok.clear();
        }
    }
};

// ============================================================================
// Request / Event Queue between HTTP I/O Threads and C++ GPU Worker Thread
// ============================================================================
struct StreamEvent {
    enum Type { TOKENS, DONE } type = TOKENS;
    uint32_t toks[8] = {};
    int n_toks = 0;
    uint32_t prompt_tokens = 0;
    uint32_t cached_tokens = 0;
    uint32_t gen_tokens = 0;
    bool finish_length = false;
};

struct GenRequest {
    std::vector<uint32_t> prompt_ids;
    int max_tokens = 1024;
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    uint64_t seed = 42;
    std::vector<std::string> stop_strings;
    std::atomic<bool> cancelled{false};

    std::mutex q_mu;
    std::condition_variable q_cv;
    std::deque<StreamEvent> q;

    void push_event(const StreamEvent& ev) {
        {
            std::lock_guard<std::mutex> lk(q_mu);
            q.push_back(ev);
        }
        q_cv.notify_one();
    }

    bool pop_event(StreamEvent& out) {
        std::unique_lock<std::mutex> lk(q_mu);
        q_cv.wait(lk, [&]() { return !q.empty(); });
        out = q.front();
        q.pop_front();
        return true;
    }
};

struct ActiveSlot {
    uint32_t slot_id = 0;
    std::shared_ptr<GenRequest> req;
    uint32_t prompt_tokens = 0;
    uint32_t cached_tokens = 0;
    uint32_t gen_tokens = 0;
    uint32_t last_tok = 0;
    bool dspark_ready = true;
};

class NativeEngineWorker {
public:
    static constexpr uint32_t MAX_ACTIVE = 8;
    static constexpr uint32_t PREFIX_SLOT = 7;

    Inkling2Engine* eng = nullptr;
    bool enable_dspark = true;

    std::mutex pend_mu;
    std::condition_variable pend_cv;
    std::deque<std::shared_ptr<GenRequest>> pending;
    std::atomic<bool> stop_flag{false};
    std::atomic<uint32_t> open_conns{0};
    std::atomic<uint32_t> inflight_tok{0};

    std::map<uint32_t, ActiveSlot> active;
    std::vector<uint32_t> prefix_tokens;
    std::thread worker_thread;

    // Lock-free atomic stats snapshots for /health
    std::atomic<double> st_total_ms{0.0}, st_bank0_ms{0.0}, st_bank1_ms{0.0}, st_prop_ms{0.0};
    std::atomic<uint64_t> st_acc{0}, st_prop{0}, st_emitted{0}, st_cycles{0}, st_ng_hits{0}, st_ng_acc{0};

    void start(Inkling2Engine* e, bool dspark) {
        eng = e;
        enable_dspark = dspark;
        worker_thread = std::thread([this]() { run(); });
    }

    void shutdown() {
        stop_flag.store(true);
        pend_cv.notify_all();
        if (worker_thread.joinable()) worker_thread.join();
    }

    void submit(const std::shared_ptr<GenRequest>& req) {
        {
            std::lock_guard<std::mutex> lk(pend_mu);
            pending.push_back(req);
        }
        pend_cv.notify_one();
    }

    void sync_stats() {
        st_total_ms.store(eng->stats.total_ms, std::memory_order_relaxed);
        st_bank0_ms.store(eng->stats.bank0_ms, std::memory_order_relaxed);
        st_bank1_ms.store(eng->stats.bank1_ms, std::memory_order_relaxed);
        st_prop_ms.store(eng->stats.dspark_prop_ms, std::memory_order_relaxed);
        st_acc.store(eng->stats.draft_accepted, std::memory_order_relaxed);
        st_prop.store(eng->stats.draft_proposed, std::memory_order_relaxed);
        st_emitted.store(eng->stats.tokens_emitted, std::memory_order_relaxed);
        st_cycles.store(eng->stats.spec_cycles, std::memory_order_relaxed);
        st_ng_hits.store(eng->ngram_hits, std::memory_order_relaxed);
        st_ng_acc.store(eng->ngram_accepted, std::memory_order_relaxed);
    }

    bool handle_tokens(ActiveSlot& sl, const uint32_t* toks, int n) {
        if (sl.req->cancelled.load(std::memory_order_relaxed)) {
            StreamEvent done;
            done.type = StreamEvent::DONE;
            done.prompt_tokens = sl.prompt_tokens;
            done.cached_tokens = sl.cached_tokens;
            done.gen_tokens = sl.gen_tokens;
            done.finish_length = false;
            sl.req->push_event(done);
            return true;
        }
        StreamEvent ev;
        ev.type = StreamEvent::TOKENS;
        ev.prompt_tokens = sl.prompt_tokens;
        ev.cached_tokens = sl.cached_tokens;
        bool finished = false;
        bool fin_len = false;
        for (int i = 0; i < n; ++i) {
            uint32_t t = toks[i];
            if (is_stop_id(t)) {
                finished = true;
                fin_len = false;
                break;
            }
            sl.gen_tokens++;
            sl.last_tok = t;
            ev.toks[ev.n_toks++] = t;
            if ((int)sl.gen_tokens >= sl.req->max_tokens) {
                finished = true;
                fin_len = true;
                break;
            }
        }
        ev.gen_tokens = sl.gen_tokens;
        if (ev.n_toks > 0) sl.req->push_event(ev);
        if (finished) {
            StreamEvent done;
            done.type = StreamEvent::DONE;
            done.prompt_tokens = sl.prompt_tokens;
            done.cached_tokens = sl.cached_tokens;
            done.gen_tokens = sl.gen_tokens;
            done.finish_length = fin_len;
            sl.req->push_event(done);
            return true;
        }
        return false;
    }

    int find_free_slot() const {
        for (uint32_t s = 0; s < MAX_ACTIVE; ++s) {
            if (active.find(s) == active.end()) return (int)s;
        }
        return -1;
    }

    void admit_pending() {
        while (active.size() < MAX_ACTIVE) {
            std::vector<std::shared_ptr<GenRequest>> batch;
            {
                std::unique_lock<std::mutex> lk(pend_mu);
                if (active.empty() && pending.empty() && !stop_flag.load()) {
                    // 10 ms P-core spin-then-wait: eliminates OS thread wakeup jitter on c4/c8 & warm bursts!
                    lk.unlock();
                    auto spin_t0 = std::chrono::steady_clock::now();
                    while (!stop_flag.load()) {
                        {
                            std::lock_guard<std::mutex> slk(pend_mu);
                            if (!pending.empty()) break;
                        }
                        if (std::chrono::steady_clock::now() - spin_t0 > std::chrono::milliseconds(10)) break;
                        std::this_thread::yield();
                    }
                    lk.lock();
                    if (pending.empty() && !stop_flag.load()) {
                        pend_cv.wait_for(lk, std::chrono::milliseconds(20), [&]() {
                            return !pending.empty() || stop_flag.load();
                        });
                    }
                }
                if (stop_flag.load()) return;
                if (pending.empty()) break;

                // Move 37 R5: Zero-Penalty TokGuard Burst Coalescing (0.00 ms on c1; packs ALL c2..c8 simultaneous bursts into ONE prefill_batch!)
                uint32_t free_cnt = MAX_ACTIVE - (uint32_t)active.size();
                uint32_t oc = open_conns.load(std::memory_order_acquire);
                uint32_t target_bat = std::min(free_cnt, std::max(oc, 1u));
                if (pending.size() < free_cnt &&
                    (inflight_tok.load(std::memory_order_acquire) > 0u || (active.empty() && pending.size() < target_bat))) {
                    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(
                        inflight_tok.load(std::memory_order_acquire) > 0u ? 28 : 4);
                    while (!stop_flag.load() && pending.size() < free_cnt) {
                        uint32_t itok = inflight_tok.load(std::memory_order_acquire);
                        uint32_t cur_oc = open_conns.load(std::memory_order_acquire);
                        uint32_t cur_tgt = std::min(free_cnt, std::max(cur_oc, 1u));
                        if (itok == 0u && pending.size() >= cur_tgt) break;
                        if (pend_cv.wait_until(lk, deadline) == std::cv_status::timeout) break;
                    }
                }
                if (stop_flag.load()) return;

                uint32_t avail = MAX_ACTIVE - (uint32_t)active.size();
                uint32_t sum_toks = 0u;
                while (!pending.empty() && batch.size() < avail) {
                    auto cand = pending.front();
                    if (cand->cancelled.load(std::memory_order_relaxed)) {
                        pending.pop_front();
                        continue;
                    }
                    uint32_t plen = (uint32_t)cand->prompt_ids.size();
                    if (batch.empty()) {
                        pending.pop_front();
                        batch.push_back(std::move(cand));
                        sum_toks += plen;
                        if (plen >= 512u) break; // long prompt needs prefix checkpointing -> solo
                    } else {
                        if (plen >= 512u || sum_toks + plen > Inkling2Engine::MAX_M) break;
                        pending.pop_front();
                        batch.push_back(std::move(cand));
                        sum_toks += plen;
                    }
                }
            }
            if (batch.empty()) break;

            if (batch.size() >= 2u) {
                // Move 37 R5: Multi-Slot Batched Cold Prefill (1x 366 GiB weight read for all concurrent prompts!)
                uint32_t n_b = (uint32_t)batch.size();
                uint32_t sids[MAX_ACTIVE] = {};
                const uint32_t* ptrs[MAX_ACTIVE] = {};
                uint32_t lens[MAX_ACTIVE] = {};
                uint32_t cached_arr[MAX_ACTIVE] = {};
                float temps[MAX_ACTIVE] = {}, topps[MAX_ACTIVE] = {};
                int topks[MAX_ACTIVE] = {};
                uint32_t first_toks[MAX_ACTIVE] = {};

                uint32_t reserved_mask = 0u;
                for (uint32_t r = 0u; r < n_b; ++r) {
                    uint32_t sid = 0u;
                    for (uint32_t s = 0u; s < MAX_ACTIVE; ++s) {
                        if (active.find(s) == active.end() && !(reserved_mask & (1u << s))) {
                            sid = s;
                            reserved_mask |= (1u << s);
                            break;
                        }
                    }
                    sids[r] = sid;
                    if (sid == PREFIX_SLOT) prefix_tokens.clear();
                    const auto& pids = batch[r]->prompt_ids;
                    uint32_t plen = (uint32_t)pids.size();
                    if (!prefix_tokens.empty() && sid != PREFIX_SLOT &&
                        plen > (uint32_t)prefix_tokens.size() &&
                        std::memcmp(pids.data(), prefix_tokens.data(), prefix_tokens.size() * sizeof(uint32_t)) == 0) {
                        cached_arr[r] = (uint32_t)prefix_tokens.size();
                        eng->copy_slot_state(PREFIX_SLOT, sid, cached_arr[r]);
                        ptrs[r] = pids.data() + cached_arr[r];
                        lens[r] = plen - cached_arr[r];
                    } else {
                        eng->reset_slot(sid);
                        ptrs[r] = pids.data();
                        lens[r] = plen;
                    }
                    temps[r] = batch[r]->temperature;
                    topps[r] = batch[r]->top_p;
                    topks[r] = batch[r]->top_k;
                    if (temps[r] > 0.0f) eng->rng.seed((uint32_t)batch[r]->seed);
                }

                eng->prefill_batch(sids, ptrs, lens, n_b, temps, topps, topks, enable_dspark, first_toks);

                for (uint32_t r = 0u; r < n_b; ++r) {
                    ActiveSlot sl;
                    sl.slot_id = sids[r];
                    sl.req = batch[r];
                    sl.prompt_tokens = (uint32_t)batch[r]->prompt_ids.size();
                    sl.cached_tokens = cached_arr[r];
                    sl.gen_tokens = 0;
                    sl.last_tok = first_toks[r];
                    sl.dspark_ready = enable_dspark;
                    if (!handle_tokens(sl, &first_toks[r], 1)) {
                        active[sids[r]] = std::move(sl);
                    }
                }
                sync_stats();
                continue;
            }

            auto req = std::move(batch[0]);
            int free_slot = find_free_slot();
            if (free_slot < 0) {
                std::lock_guard<std::mutex> lk(pend_mu);
                pending.push_front(req);
                break;
            }
            uint32_t sid = (uint32_t)free_slot;
            if (sid == PREFIX_SLOT) {
                prefix_tokens.clear();
            }

            const auto& pids = req->prompt_ids;
            uint32_t plen = (uint32_t)pids.size();
            uint32_t cached = 0;
            const uint32_t* rem_ptr = pids.data();
            uint32_t rem_len = plen;

            if (!prefix_tokens.empty() && sid != PREFIX_SLOT &&
                plen > (uint32_t)prefix_tokens.size() &&
                std::memcmp(pids.data(), prefix_tokens.data(), prefix_tokens.size() * sizeof(uint32_t)) == 0) {
                cached = (uint32_t)prefix_tokens.size();
                eng->copy_slot_state(PREFIX_SLOT, sid, cached);
                rem_ptr = pids.data() + cached;
                rem_len = plen - cached;
            } else {
                eng->reset_slot(sid);
            }

            uint32_t save_len = 0;
            if (cached == 0u && plen >= 512u && sid != PREFIX_SLOT && active.find(PREFIX_SLOT) == active.end()) {
                save_len = plen - 32u;
                if (save_len < 256u) save_len = 0u;
            }

            if (req->temperature > 0.0f) {
                eng->rng.seed((uint32_t)req->seed);
            }

            uint32_t first_tok = eng->prefill(
                sid, rem_ptr, rem_len,
                req->temperature, req->top_p, req->top_k,
                enable_dspark, nullptr, save_len
            );

            ActiveSlot sl;
            sl.slot_id = sid;
            sl.req = req;
            sl.prompt_tokens = plen;
            sl.cached_tokens = cached;
            sl.gen_tokens = 0;
            sl.last_tok = first_tok;
            sl.dspark_ready = enable_dspark;

            bool done_now = handle_tokens(sl, &first_tok, 1);

            if (save_len > 0u) {
                eng->commit_prefix_checkpoint(sid, PREFIX_SLOT, save_len);
                prefix_tokens.assign(pids.begin(), pids.begin() + save_len);
            }
            sync_stats();
            if (!done_now) {
                active[sid] = std::move(sl);
            }
        }
    }

    void run() {
        // Pin the C++ GPU worker thread directly to Apple Silicon P-Core USER_INTERACTIVE QoS!
        mm_set_qos_interactive();
        while (!stop_flag.load()) {
            admit_pending();
            if (stop_flag.load()) break;
            if (active.empty()) continue;

            // Reap cancelled streams
            std::vector<uint32_t> drop;
            for (auto& kv : active) {
                if (kv.second.req->cancelled.load(std::memory_order_relaxed)) {
                    StreamEvent done;
                    done.type = StreamEvent::DONE;
                    done.prompt_tokens = kv.second.prompt_tokens;
                    done.cached_tokens = kv.second.cached_tokens;
                    done.gen_tokens = kv.second.gen_tokens;
                    kv.second.req->push_event(done);
                    drop.push_back(kv.first);
                }
            }
            for (uint32_t sid : drop) active.erase(sid);
            if (active.empty()) continue;

            if (active.size() == 1) {
                auto it = active.begin();
                uint32_t sid = it->first;
                ActiveSlot& sl = it->second;
                if (enable_dspark && sl.dspark_ready) {
                    auto em = eng->decode_step_dspark(
                        sid, sl.last_tok, sl.req->temperature, sl.req->top_p, sl.req->top_k
                    );
                    sync_stats();
                    if (em.empty() || handle_tokens(sl, em.data(), (int)em.size())) {
                        active.erase(sid);
                    }
                } else {
                    uint32_t nt = eng->decode_step_ar(
                        sid, sl.last_tok, sl.req->temperature, sl.req->top_p, sl.req->top_k, false
                    );
                    sync_stats();
                    if (handle_tokens(sl, &nt, 1)) {
                        active.erase(sid);
                    }
                }
            } else {
                uint32_t sids[MAX_ACTIVE], toks[MAX_ACTIVE];
                float temps[MAX_ACTIVE], topps[MAX_ACTIVE];
                int topks[MAX_ACTIVE];
                uint32_t n_act = 0;
                bool all_dsp = enable_dspark;
                for (auto& kv : active) {
                    if (n_act >= MAX_ACTIVE) break;
                    sids[n_act]  = kv.first;
                    toks[n_act]  = kv.second.last_tok;
                    temps[n_act] = kv.second.req->temperature;
                    topps[n_act] = kv.second.req->top_p;
                    topks[n_act] = kv.second.req->top_k;
                    if (!kv.second.dspark_ready) all_dsp = false;
                    n_act++;
                }
                if (all_dsp) {
                    uint32_t em[MAX_ACTIVE][8] = {};
                    uint32_t cnt[MAX_ACTIVE] = {};
                    eng->decode_step_dspark_batch(sids, toks, n_act, temps, topps, topks, em, cnt);
                    sync_stats();
                    for (uint32_t i = 0; i < n_act; ++i) {
                        uint32_t sid = sids[i];
                        auto& sl = active[sid];
                        if (handle_tokens(sl, em[i], (int)cnt[i])) {
                            active.erase(sid);
                        }
                    }
                } else {
                    for (uint32_t i = 0; i < n_act; ++i) active[sids[i]].dspark_ready = false;
                    uint32_t out_toks[MAX_ACTIVE] = {};
                    eng->decode_step_batch(sids, toks, n_act, temps, topps, topks, out_toks);
                    sync_stats();
                    for (uint32_t i = 0; i < n_act; ++i) {
                        uint32_t sid = sids[i];
                        auto& sl = active[sid];
                        if (handle_tokens(sl, &out_toks[i], 1)) {
                            active.erase(sid);
                        }
                    }
                }
            }
        }
    }
};

// ============================================================================
// High-Performance HTTP/1.1 Keep-Alive + Chunked SSE Transport
// ============================================================================
struct ServerCtx {
    Inkling2Engine* eng = nullptr;
    NativeEngineWorker* worker = nullptr;
    BpeDetokenizer* detok = nullptr;
    TokenizerClient* tok_client = nullptr;
    std::string model_id = "Inkling-2-Small";
    bool enable_dspark = true;
};

static bool send_all(int fd, const char* data, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t w = ::send(fd, data + off, len - off, 0);
        if (w <= 0) return false;
        off += (size_t)w;
    }
    return true;
}

static bool send_http_json(int fd, int status, const char* status_text, const std::string& body, bool keep_alive) {
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json; charset=utf-8\r\n"
        "Content-Length: %zu\r\n"
        "Connection: %s\r\n"
        "\r\n",
        status, status_text, body.size(), keep_alive ? "keep-alive" : "close");
    if (!send_all(fd, hdr, (size_t)n)) return false;
    return send_all(fd, body.data(), body.size());
}

static bool send_sse_headers(int fd, bool keep_alive) {
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Transfer-Encoding: chunked\r\n"
        "Connection: %s\r\n"
        "\r\n",
        keep_alive ? "keep-alive" : "close");
    return send_all(fd, hdr, (size_t)n);
}

static bool send_chunk(int fd, const std::string& payload) {
    if (payload.empty()) return true;
    char pre[32];
    int n = snprintf(pre, sizeof(pre), "%zx\r\n", payload.size());
    std::string frame;
    frame.reserve((size_t)n + payload.size() + 2);
    frame.append(pre, (size_t)n);
    frame.append(payload);
    frame.append("\r\n");
    return send_all(fd, frame.data(), frame.size());
}

static bool send_chunk_end(int fd) {
    return send_all(fd, "0\r\n\r\n", 5);
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
    bool keep_alive = true;
};

static bool read_http_request(int fd, std::string& buf, HttpRequest& req) {
    size_t hdr_end = std::string::npos;
    char tmp[8192];
    while ((hdr_end = buf.find("\r\n\r\n")) == std::string::npos) {
        ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
        if (r <= 0) return false;
        buf.append(tmp, (size_t)r);
        if (buf.size() > 64 * 1024 * 1024) return false;
    }
    std::string hdrs = buf.substr(0, hdr_end);
    buf.erase(0, hdr_end + 4);

    size_t sp1 = hdrs.find(' ');
    if (sp1 == std::string::npos) return false;
    size_t sp2 = hdrs.find(' ', sp1 + 1);
    if (sp2 == std::string::npos) return false;
    req.method = hdrs.substr(0, sp1);
    req.path = hdrs.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t qpos = req.path.find('?');
    if (qpos != std::string::npos) req.path.resize(qpos);

    size_t content_length = 0;
    bool chunked = false;
    req.keep_alive = true;

    size_t pos = hdrs.find("\r\n");
    while (pos != std::string::npos) {
        pos += 2;
        size_t nxt = hdrs.find("\r\n", pos);
        std::string line = (nxt == std::string::npos) ? hdrs.substr(pos) : hdrs.substr(pos, nxt - pos);
        size_t col = line.find(':');
        if (col != std::string::npos) {
            std::string k = line.substr(0, col);
            for (char& c : k) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
            std::string v = line.substr(col + 1);
            while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.erase(v.begin());
            if (k == "content-length") {
                content_length = (size_t)std::strtoull(v.c_str(), nullptr, 10);
            } else if (k == "connection") {
                std::string vl = v;
                for (char& c : vl) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
                if (vl.find("close") != std::string::npos) req.keep_alive = false;
            } else if (k == "transfer-encoding") {
                std::string vl = v;
                for (char& c : vl) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
                if (vl.find("chunked") != std::string::npos) chunked = true;
            }
        }
        pos = nxt;
    }

    req.body.clear();
    if (chunked) {
        while (true) {
            size_t crlf = std::string::npos;
            while ((crlf = buf.find("\r\n")) == std::string::npos) {
                ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
                if (r <= 0) return false;
                buf.append(tmp, (size_t)r);
            }
            size_t csz = (size_t)std::strtoull(buf.substr(0, crlf).c_str(), nullptr, 16);
            buf.erase(0, crlf + 2);
            if (csz == 0) {
                while (buf.size() < 2) {
                    ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
                    if (r <= 0) return false;
                    buf.append(tmp, (size_t)r);
                }
                buf.erase(0, 2);
                break;
            }
            while (buf.size() < csz + 2) {
                ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
                if (r <= 0) return false;
                buf.append(tmp, (size_t)r);
            }
            req.body.append(buf, 0, csz);
            buf.erase(0, csz + 2);
        }
    } else if (content_length > 0) {
        while (buf.size() < content_length) {
            ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
            if (r <= 0) return false;
            buf.append(tmp, (size_t)r);
        }
        req.body.assign(buf, 0, content_length);
        buf.erase(0, content_length);
    }
    return true;
}

static std::string make_health_json(ServerCtx* sc) {
    double tot_ms = sc->worker->st_total_ms.load(std::memory_order_relaxed);
    double b0_ms  = sc->worker->st_bank0_ms.load(std::memory_order_relaxed);
    double b1_ms  = sc->worker->st_bank1_ms.load(std::memory_order_relaxed);
    double pr_ms  = sc->worker->st_prop_ms.load(std::memory_order_relaxed);
    uint64_t acc  = sc->worker->st_acc.load(std::memory_order_relaxed);
    uint64_t prop = sc->worker->st_prop.load(std::memory_order_relaxed);
    uint64_t ngh  = sc->worker->st_ng_hits.load(std::memory_order_relaxed);
    uint64_t nga  = sc->worker->st_ng_acc.load(std::memory_order_relaxed);
    double pct    = prop ? (100.0 * (double)acc / (double)prop) : 0.0;
    char buf[768];
    snprintf(buf, sizeof(buf),
        "{\"status\":\"ok\",\"model\":\"%s\",\"engine\":\"inkling2-small-metal\",\"dspark\":%s,\"max_slots\":%u,"
        "\"stats\":{\"total_ms\":%.2f,\"bank0_ms\":%.2f,\"bank1_ms\":%.2f,"
        "\"dspark_prop_ms\":%.2f,\"draft_accepted\":%llu,\"draft_proposed\":%llu,\"accept_pct\":%.2f,"
        "\"ngram_hits\":%llu,\"ngram_accepted\":%llu}}",
        json_escape(sc->model_id).c_str(), sc->enable_dspark ? "true" : "false", NativeEngineWorker::MAX_ACTIVE,
        tot_ms, b0_ms, b1_ms, pr_ms, (unsigned long long)acc, (unsigned long long)prop, pct,
        (unsigned long long)ngh, (unsigned long long)nga);
    return std::string(buf);
}

static std::string make_models_json(ServerCtx* sc) {
    long long now = (long long)time(nullptr);
    char buf[512];
    snprintf(buf, sizeof(buf),
        "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\",\"created\":%lld,\"owned_by\":\"inkling2-small-metal\"}]}",
        json_escape(sc->model_id).c_str(), now);
    return std::string(buf);
}

static bool check_stop_hit(const std::string& tail, const std::vector<std::string>& stops) {
    for (const auto& st : stops) {
        if (tail.size() >= st.size() && tail.compare(tail.size() - st.size(), st.size(), st) == 0) {
            return true;
        }
    }
    return false;
}

// Parse tool call JSON produced by Inkling-2: {"name":"...","args":{...}}
static std::string format_tool_calls_json(const std::vector<std::string>& raw_calls) {
    std::string out = "[";
    for (size_t i = 0; i < raw_calls.size(); ++i) {
        if (i > 0) out.push_back(',');
        const std::string& rc = raw_calls[i];
        std::string name;
        std::string args = "{}";
        size_t np = rc.find("\"name\"");
        if (np != std::string::npos) {
            size_t col = rc.find(':', np);
            if (col != std::string::npos) {
                size_t p = col + 1;
                BpeDetokenizer::skip_ws(rc, p);
                BpeDetokenizer::parse_json_string(rc, p, name);
            }
        }
        size_t ap = rc.find("\"args\"");
        if (ap != std::string::npos) {
            size_t col = rc.find(':', ap);
            if (col != std::string::npos) {
                size_t p = col + 1;
                BpeDetokenizer::skip_ws(rc, p);
                if (p < rc.size() && rc[p] == '{') {
                    int depth = 0;
                    bool in_s = false;
                    size_t end = p;
                    while (end < rc.size()) {
                        char c = rc[end++];
                        if (in_s) {
                            if (c == '\\' && end < rc.size()) ++end;
                            else if (c == '"') in_s = false;
                        } else {
                            if (c == '"') in_s = true;
                            else if (c == '{') ++depth;
                            else if (c == '}' && --depth == 0) break;
                        }
                    }
                    args = rc.substr(p, end - p);
                }
            }
        }
        out.append("{\"id\":\"").append(gen_hex_id("call_", 12))
           .append("\",\"type\":\"function\",\"function\":{\"name\":\"")
           .append(json_escape(name)).append("\",\"arguments\":\"")
           .append(json_escape(args)).append("\"}}");
    }
    out.push_back(']');
    return out;
}

struct TokGuard {
    NativeEngineWorker* w;
    explicit TokGuard(NativeEngineWorker* wk) : w(wk) {
        w->inflight_tok.fetch_add(1u, std::memory_order_acq_rel);
    }
    ~TokGuard() {
        if (w->inflight_tok.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
            w->pend_cv.notify_one();
        }
    }
};

static bool handle_openai_chat(int fd, ServerCtx* sc, const HttpRequest& req) {
    ParsedPrompt pp;
    {
        TokGuard tg(sc->worker);
        pp = sc->tok_client->parse_and_tokenize(req.body, "openai");
    }
    if (!pp.ok) {
        return send_http_json(fd, 400, "Bad Request", "{\"error\":\"" + json_escape(pp.error) + "\"}", req.keep_alive);
    }

    auto greq = std::make_shared<GenRequest>();
    greq->prompt_ids = std::move(pp.ids);
    greq->max_tokens = pp.max_tokens;
    greq->temperature = pp.temperature;
    greq->top_p = pp.top_p;
    greq->top_k = pp.top_k;
    greq->seed = pp.seed;
    greq->stop_strings = std::move(pp.stop_strings);
    sc->worker->submit(greq);

    std::string req_id = gen_hex_id("chatcmpl-", 16);
    long long created = (long long)time(nullptr);
    std::string esc_model = json_escape(pp.model.empty() ? sc->model_id : pp.model);

    InklingTokenState tstate;
    uint32_t pt = (uint32_t)greq->prompt_ids.size(), ct = 0, gt = 0;
    const char* finish_reason = "length";

    if (pp.stream) {
        if (!send_sse_headers(fd, req.keep_alive)) { greq->cancelled.store(true); return false; }
        std::string content_tail;
        bool first_delta = true;
        StreamEvent ev;
        while (greq->pop_event(ev)) {
            pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
            if (ev.type == StreamEvent::TOKENS) {
                std::string sse_batch;
                sse_batch.reserve(512);
                std::string dt, dc;
                bool hit_stop = false;
                for (int i = 0; i < ev.n_toks; ++i) {
                    dt.clear(); dc.clear();
                    tstate.feed(ev.toks[i], *sc->detok, dt, dc);
                    if (!dt.empty() || !dc.empty()) {
                        sse_batch.append("data: {\"id\":\"").append(req_id)
                                 .append("\",\"object\":\"chat.completion.chunk\",\"created\":")
                                 .append(std::to_string(created)).append(",\"model\":\"")
                                 .append(esc_model).append("\",\"choices\":[{\"index\":0,\"delta\":{");
                        bool need_comma = false;
                        if (first_delta) {
                            sse_batch.append("\"role\":\"assistant\"");
                            need_comma = true;
                            first_delta = false;
                        }
                        if (!dt.empty()) {
                            if (need_comma) sse_batch.push_back(',');
                            sse_batch.append("\"reasoning_content\":\"").append(json_escape(dt)).append("\"");
                            need_comma = true;
                        }
                        if (!dc.empty()) {
                            if (need_comma) sse_batch.push_back(',');
                            sse_batch.append("\"content\":\"").append(json_escape(dc)).append("\"");
                        }
                        sse_batch.append("},\"finish_reason\":null}]}\n\n");
                        if (!dc.empty() && !greq->stop_strings.empty()) {
                            content_tail.append(dc);
                            if (content_tail.size() > 256) content_tail.erase(0, content_tail.size() - 256);
                            if (check_stop_hit(content_tail, greq->stop_strings)) {
                                greq->cancelled.store(true);
                                hit_stop = true;
                                break;
                            }
                        }
                    }
                }
                if (!sse_batch.empty()) {
                    if (!send_chunk(fd, sse_batch)) { greq->cancelled.store(true); return false; }
                }
                if (hit_stop) { finish_reason = "stop"; break; }
            } else {
                finish_reason = ev.finish_length ? "length" : "stop";
                std::string dt, dc;
                tstate.flush_current(dt, dc);
                if (!dt.empty() || !dc.empty()) {
                    std::string f = "data: {\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                        std::to_string(created) + ",\"model\":\"" + esc_model + "\",\"choices\":[{\"index\":0,\"delta\":{";
                    if (!dt.empty()) f.append("\"reasoning_content\":\"").append(json_escape(dt)).append("\"");
                    if (!dt.empty() && !dc.empty()) f.push_back(',');
                    if (!dc.empty()) f.append("\"content\":\"").append(json_escape(dc)).append("\"");
                    f.append("},\"finish_reason\":null}]}\n\n");
                    if (!send_chunk(fd, f)) return false;
                }
                break;
            }
        }
        if (!tstate.completed_tool_jsons.empty()) {
            finish_reason = "tool_calls";
            std::string tc_chunk = "data: {\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                std::to_string(created) + ",\"model\":\"" + esc_model +
                "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":" +
                format_tool_calls_json(tstate.completed_tool_jsons) + "},\"finish_reason\":null}]}\n\n";
            if (!send_chunk(fd, tc_chunk)) return false;
        }
        std::string fin;
        fin.reserve(384);
        fin.append("data: {\"id\":\"").append(req_id)
           .append("\",\"object\":\"chat.completion.chunk\",\"created\":")
           .append(std::to_string(created)).append(",\"model\":\"").append(esc_model)
           .append("\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"")
           .append(finish_reason).append("\"}]");
        if (pp.include_usage) {
            fin.append(",\"usage\":{\"prompt_tokens\":").append(std::to_string(pt))
               .append(",\"completion_tokens\":").append(std::to_string(gt))
               .append(",\"total_tokens\":").append(std::to_string(pt + gt))
               .append(",\"prompt_tokens_details\":{\"cached_tokens\":").append(std::to_string(ct)).append("}}");
        }
        fin.append("}\n\ndata: [DONE]\n\n");
        if (!send_chunk(fd, fin)) return false;
        return send_chunk_end(fd);
    }

    // Non-streaming OpenAI
    std::string reasoning_acc, content_acc;
    StreamEvent ev;
    while (greq->pop_event(ev)) {
        pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
        if (ev.type == StreamEvent::TOKENS) {
            bool hit_stop = false;
            for (int i = 0; i < ev.n_toks; ++i) {
                tstate.feed(ev.toks[i], *sc->detok, reasoning_acc, content_acc);
                if (!greq->stop_strings.empty() && check_stop_hit(content_acc, greq->stop_strings)) {
                    greq->cancelled.store(true);
                    hit_stop = true;
                    break;
                }
            }
            if (hit_stop) { finish_reason = "stop"; break; }
        } else {
            finish_reason = ev.finish_length ? "length" : "stop";
            tstate.flush_current(reasoning_acc, content_acc);
            break;
        }
    }
    if (!tstate.completed_tool_jsons.empty()) finish_reason = "tool_calls";
    std::string body;
    body.reserve(content_acc.size() + reasoning_acc.size() + 512);
    body.append("{\"id\":\"").append(req_id).append("\",\"object\":\"chat.completion\",\"created\":")
        .append(std::to_string(created)).append(",\"model\":\"").append(esc_model)
        .append("\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"")
        .append(json_escape(content_acc)).append("\"");
    if (!reasoning_acc.empty()) {
        body.append(",\"reasoning_content\":\"").append(json_escape(reasoning_acc)).append("\"");
    }
    if (!tstate.completed_tool_jsons.empty()) {
        body.append(",\"tool_calls\":").append(format_tool_calls_json(tstate.completed_tool_jsons));
    }
    body.append("},\"finish_reason\":\"").append(finish_reason)
        .append("\"}],\"usage\":{\"prompt_tokens\":").append(std::to_string(pt))
        .append(",\"completion_tokens\":").append(std::to_string(gt))
        .append(",\"total_tokens\":").append(std::to_string(pt + gt))
        .append(",\"prompt_tokens_details\":{\"cached_tokens\":").append(std::to_string(ct)).append("}}}");
    return send_http_json(fd, 200, "OK", body, req.keep_alive);
}

static bool handle_openai_completions(int fd, ServerCtx* sc, const HttpRequest& req) {
    ParsedPrompt pp;
    {
        TokGuard tg(sc->worker);
        pp = sc->tok_client->parse_and_tokenize(req.body, "completions");
    }
    if (!pp.ok) {
        return send_http_json(fd, 400, "Bad Request", "{\"error\":\"" + json_escape(pp.error) + "\"}", req.keep_alive);
    }

    auto greq = std::make_shared<GenRequest>();
    greq->prompt_ids = std::move(pp.ids);
    greq->max_tokens = pp.max_tokens;
    greq->temperature = pp.temperature;
    greq->top_p = pp.top_p;
    greq->top_k = pp.top_k;
    greq->seed = pp.seed;
    greq->stop_strings = std::move(pp.stop_strings);
    sc->worker->submit(greq);

    std::string req_id = gen_hex_id("cmpl-", 16);
    long long created = (long long)time(nullptr);
    std::string esc_model = json_escape(pp.model.empty() ? sc->model_id : pp.model);

    StreamDetok detok;
    uint32_t pt = (uint32_t)greq->prompt_ids.size(), ct = 0, gt = 0;
    const char* finish_reason = "length";

    if (pp.stream) {
        if (!send_sse_headers(fd, req.keep_alive)) { greq->cancelled.store(true); return false; }
        std::string tail;
        StreamEvent ev;
        while (greq->pop_event(ev)) {
            pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
            if (ev.type == StreamEvent::TOKENS) {
                std::string sse_batch;
                bool hit_stop = false;
                for (int i = 0; i < ev.n_toks; ++i) {
                    if (ev.toks[i] >= 200000u) continue;
                    std::string d = detok.push_bytes(sc->detok->bytes_of(ev.toks[i]));
                    if (!d.empty()) {
                        sse_batch.append("data: {\"id\":\"").append(req_id)
                                 .append("\",\"object\":\"text_completion\",\"created\":")
                                 .append(std::to_string(created)).append(",\"model\":\"")
                                 .append(esc_model).append("\",\"choices\":[{\"index\":0,\"text\":\"")
                                 .append(json_escape(d)).append("\",\"finish_reason\":null}]}\n\n");
                        if (!greq->stop_strings.empty()) {
                            tail.append(d);
                            if (tail.size() > 256) tail.erase(0, tail.size() - 256);
                            if (check_stop_hit(tail, greq->stop_strings)) {
                                greq->cancelled.store(true);
                                hit_stop = true;
                                break;
                            }
                        }
                    }
                }
                if (!sse_batch.empty() && !send_chunk(fd, sse_batch)) { greq->cancelled.store(true); return false; }
                if (hit_stop) { finish_reason = "stop"; break; }
            } else {
                finish_reason = ev.finish_length ? "length" : "stop";
                std::string tail_d = detok.flush();
                if (!tail_d.empty()) {
                    std::string f = "data: {\"id\":\"" + req_id + "\",\"object\":\"text_completion\",\"created\":" +
                        std::to_string(created) + ",\"model\":\"" + esc_model + "\",\"choices\":[{\"index\":0,\"text\":\"" +
                        json_escape(tail_d) + "\",\"finish_reason\":null}]}\n\n";
                    if (!send_chunk(fd, f)) return false;
                }
                break;
            }
        }
        std::string fin = "data: {\"id\":\"" + req_id + "\",\"object\":\"text_completion\",\"created\":" +
            std::to_string(created) + ",\"model\":\"" + esc_model +
            "\",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"" + finish_reason +
            "\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(pt) +
            ",\"completion_tokens\":" + std::to_string(gt) +
            ",\"total_tokens\":" + std::to_string(pt + gt) + "}}\n\ndata: [DONE]\n\n";
        if (!send_chunk(fd, fin)) return false;
        return send_chunk_end(fd);
    }

    std::string text_acc;
    StreamEvent ev;
    while (greq->pop_event(ev)) {
        pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
        if (ev.type == StreamEvent::TOKENS) {
            bool hit_stop = false;
            for (int i = 0; i < ev.n_toks; ++i) {
                if (ev.toks[i] >= 200000u) continue;
                text_acc.append(detok.push_bytes(sc->detok->bytes_of(ev.toks[i])));
                if (!greq->stop_strings.empty() && check_stop_hit(text_acc, greq->stop_strings)) {
                    greq->cancelled.store(true);
                    hit_stop = true;
                    break;
                }
            }
            if (hit_stop) { finish_reason = "stop"; break; }
        } else {
            finish_reason = ev.finish_length ? "length" : "stop";
            text_acc.append(detok.flush());
            break;
        }
    }
    std::string body = "{\"id\":\"" + req_id + "\",\"object\":\"text_completion\",\"created\":" +
        std::to_string(created) + ",\"model\":\"" + esc_model +
        "\",\"choices\":[{\"index\":0,\"text\":\"" + json_escape(text_acc) +
        "\",\"finish_reason\":\"" + finish_reason +
        "\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(pt) +
        ",\"completion_tokens\":" + std::to_string(gt) +
        ",\"total_tokens\":" + std::to_string(pt + gt) + "}}";
    return send_http_json(fd, 200, "OK", body, req.keep_alive);
}

static bool handle_anthropic_messages(int fd, ServerCtx* sc, const HttpRequest& req) {
    ParsedPrompt pp;
    {
        TokGuard tg(sc->worker);
        pp = sc->tok_client->parse_and_tokenize(req.body, "anthropic");
    }
    if (!pp.ok) {
        return send_http_json(fd, 400, "Bad Request", "{\"error\":\"" + json_escape(pp.error) + "\"}", req.keep_alive);
    }

    auto greq = std::make_shared<GenRequest>();
    greq->prompt_ids = std::move(pp.ids);
    greq->max_tokens = pp.max_tokens;
    greq->temperature = pp.temperature;
    greq->top_p = pp.top_p;
    greq->top_k = pp.top_k;
    greq->seed = pp.seed;
    greq->stop_strings = std::move(pp.stop_strings);
    sc->worker->submit(greq);

    std::string msg_id = gen_hex_id("msg_", 16);
    std::string esc_model = json_escape(pp.model.empty() ? sc->model_id : pp.model);

    InklingTokenState tstate;
    uint32_t pt = (uint32_t)greq->prompt_ids.size(), ct = 0, gt = 0;
    const char* stop_reason = "max_tokens";

    if (pp.stream) {
        if (!send_sse_headers(fd, req.keep_alive)) { greq->cancelled.store(true); return false; }
        std::string start_ev = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"" +
            msg_id + "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" + esc_model +
            "\",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":" +
            std::to_string(pt) + ",\"output_tokens\":0}}}\n\n";
        if (!send_chunk(fd, start_ev)) { greq->cancelled.store(true); return false; }

        int blk_idx = -1;
        int cur_btype = -1; // 0 = thinking, 1 = text
        std::string content_tail;
        StreamEvent ev;
        while (greq->pop_event(ev)) {
            pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
            if (ev.type == StreamEvent::TOKENS) {
                std::string sse_batch;
                sse_batch.reserve(512);
                auto emit_block = [&](int btype, const std::string& delta_str) {
                    if (delta_str.empty()) return;
                    if (btype != cur_btype) {
                        if (blk_idx >= 0) {
                            sse_batch.append("event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":")
                                     .append(std::to_string(blk_idx)).append("}\n\n");
                        }
                        ++blk_idx;
                        cur_btype = btype;
                        const char* bt = (cur_btype == 0) ? "thinking" : "text";
                        sse_batch.append("event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":")
                                 .append(std::to_string(blk_idx))
                                 .append(",\"content_block\":{\"type\":\"").append(bt).append("\",\"")
                                 .append(bt).append("\":\"\"}}\n\n");
                    }
                    const char* dt = (cur_btype == 0) ? "thinking_delta" : "text_delta";
                    const char* dk = (cur_btype == 0) ? "thinking" : "text";
                    sse_batch.append("event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":")
                             .append(std::to_string(blk_idx))
                             .append(",\"delta\":{\"type\":\"").append(dt).append("\",\"")
                             .append(dk).append("\":\"").append(json_escape(delta_str)).append("\"}}\n\n");
                };
                bool hit_stop = false;
                for (int i = 0; i < ev.n_toks; ++i) {
                    std::string dt, dc;
                    tstate.feed(ev.toks[i], *sc->detok, dt, dc);
                    if (!dt.empty()) emit_block(0, dt);
                    if (!dc.empty()) {
                        emit_block(1, dc);
                        if (!greq->stop_strings.empty()) {
                            content_tail.append(dc);
                            if (content_tail.size() > 256) content_tail.erase(0, content_tail.size() - 256);
                            if (check_stop_hit(content_tail, greq->stop_strings)) {
                                greq->cancelled.store(true);
                                hit_stop = true;
                                break;
                            }
                        }
                    }
                }
                if (!sse_batch.empty()) {
                    if (!send_chunk(fd, sse_batch)) { greq->cancelled.store(true); return false; }
                }
                if (hit_stop) { stop_reason = "end_turn"; break; }
            } else {
                stop_reason = ev.finish_length ? "max_tokens" : "end_turn";
                break;
            }
        }
        std::string tail_ev;
        if (blk_idx >= 0) {
            tail_ev.append("event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":")
                   .append(std::to_string(blk_idx)).append("}\n\n");
        }
        tail_ev.append("event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"")
               .append(stop_reason).append("\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":")
               .append(std::to_string(gt)).append("}}\n\n")
               .append("event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n");
        if (!send_chunk(fd, tail_ev)) return false;
        return send_chunk_end(fd);
    }

    // Non-streaming Anthropic
    std::string reasoning_acc, content_acc;
    StreamEvent ev;
    while (greq->pop_event(ev)) {
        pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
        if (ev.type == StreamEvent::TOKENS) {
            bool hit_stop = false;
            for (int i = 0; i < ev.n_toks; ++i) {
                tstate.feed(ev.toks[i], *sc->detok, reasoning_acc, content_acc);
                if (!greq->stop_strings.empty() && check_stop_hit(content_acc, greq->stop_strings)) {
                    greq->cancelled.store(true);
                    hit_stop = true;
                    break;
                }
            }
            if (hit_stop) { stop_reason = "end_turn"; break; }
        } else {
            stop_reason = ev.finish_length ? "max_tokens" : "end_turn";
            tstate.flush_current(reasoning_acc, content_acc);
            break;
        }
    }
    std::string body;
    body.reserve(content_acc.size() + reasoning_acc.size() + 384);
    body.append("{\"id\":\"").append(msg_id).append("\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"")
        .append(esc_model).append("\",\"content\":[");
    if (!reasoning_acc.empty()) {
        body.append("{\"type\":\"thinking\",\"thinking\":\"").append(json_escape(reasoning_acc)).append("\"},");
    }
    body.append("{\"type\":\"text\",\"text\":\"").append(json_escape(content_acc))
        .append("\"}],\"stop_reason\":\"").append(stop_reason)
        .append("\",\"usage\":{\"input_tokens\":").append(std::to_string(pt))
        .append(",\"output_tokens\":").append(std::to_string(gt))
        .append(",\"cache_read_input_tokens\":").append(std::to_string(ct)).append("}}");
    return send_http_json(fd, 200, "OK", body, req.keep_alive);
}

static void handle_client(int fd, ServerCtx* sc) {
    sc->worker->open_conns.fetch_add(1u, std::memory_order_acq_rel);
    struct ConnGuard {
        NativeEngineWorker* w;
        ~ConnGuard() {
            w->open_conns.fetch_sub(1u, std::memory_order_acq_rel);
            w->pend_cv.notify_one();
        }
    } cg{sc->worker};
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    std::string rbuf;
    rbuf.reserve(16384);
    while (true) {
        HttpRequest req;
        if (!read_http_request(fd, rbuf, req)) break;
        bool ok = false;
        if (req.method == "GET" && (req.path == "/health" || req.path == "/stats")) {
            ok = send_http_json(fd, 200, "OK", make_health_json(sc), req.keep_alive);
        } else if (req.method == "GET" && req.path == "/v1/models") {
            ok = send_http_json(fd, 200, "OK", make_models_json(sc), req.keep_alive);
        } else if (req.method == "POST" && req.path == "/v1/chat/completions") {
            ok = handle_openai_chat(fd, sc, req);
        } else if (req.method == "POST" && req.path == "/v1/completions") {
            ok = handle_openai_completions(fd, sc, req);
        } else if (req.method == "POST" && req.path == "/v1/messages") {
            ok = handle_anthropic_messages(fd, sc, req);
        } else {
            ok = send_http_json(fd, 404, "Not Found", "{\"error\":\"not found\"}", req.keep_alive);
        }
        if (!ok || !req.keep_alive) break;
    }
    ::close(fd);
}

static std::atomic<int> g_listen_fd{-1};
static std::atomic<bool> g_shutdown{false};

static void on_signal(int) {
    g_shutdown.store(true);
    int fd = g_listen_fd.exchange(-1);
    if (fd >= 0) ::close(fd);
}

int main(int argc, char** argv) {
    signal(SIGPIPE, SIG_IGN);
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    setvbuf(stdout, nullptr, _IONBF, 0);
    setvbuf(stderr, nullptr, _IONBF, 0);

    const char* env_model = getenv("MODEL_DIR");
    if (!env_model || !env_model[0]) env_model = getenv("INK2_MODEL_DIR");
    std::string model_dir = env_model ? std::string(env_model)
        : (std::string(getenv("HOME") ? getenv("HOME") : ".") + "/apps/ai/models/thinking-machines/Inkling-2-Small");
    const char* env_mid = getenv("MODEL_ID");
    if (!env_mid || !env_mid[0]) env_mid = getenv("INK2_MODEL_ID");
    std::string model_id = env_mid ? std::string(env_mid) : "Inkling-2-Small";
    const char* env_host = getenv("HOST");
    if (!env_host || !env_host[0]) env_host = getenv("INK2_HOST");
    std::string host = env_host ? std::string(env_host) : "0.0.0.0";
    const char* env_port = getenv("PORT");
    if (!env_port || !env_port[0]) env_port = getenv("INK2_PORT");
    int port = env_port ? atoi(env_port) : 8116;
    const char* env_k = getenv("DRAFT_K");
    if (!env_k || !env_k[0]) env_k = getenv("INK2_DRAFT_K");
    int draft_k = env_k ? atoi(env_k) : 7;
    bool enable_dspark = !(getenv("INK2_NO_DSPARK") && atoi(getenv("INK2_NO_DSPARK")) != 0);
    bool use_q4_head   = !(getenv("INK2_BF16_HEAD") && atoi(getenv("INK2_BF16_HEAD")) != 0);
    std::string repo_dir = ".";
    std::string metallib;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? std::string(argv[++i]) : std::string{}; };
        if (a == "--model" || a == "--model-dir") model_dir = next();
        else if (a == "--model-id" || a == "--model-name") model_id = next();
        else if (a == "--host") host = next();
        else if (a == "--port") port = atoi(next().c_str());
        else if (a == "--draft-k") draft_k = atoi(next().c_str());
        else if (a == "--no-dspark") enable_dspark = false;
        else if (a == "--bf16-head") use_q4_head = false;
        else if (a == "--metallib") metallib = next();
        else if (a == "--repo-dir") repo_dir = next();
        else if (a == "--max-tree-br") setenv("INK_MAX_TREE_BR", next().c_str(), 1);
        else if (a == "--max-tree-b") setenv("INK_MAX_TREE_B", next().c_str(), 1);
        else if (a == "--c4-max-m") setenv("INK_C4_MAX_M", next().c_str(), 1);
        else if (a == "--tree-penalty-ms") setenv("INK_TREE_PENALTY_MS", next().c_str(), 1);
    }

    if (metallib.empty()) {
        metallib = repo_dir + "/build/inkling2_small.metallib";
    }

    auto t0 = std::chrono::steady_clock::now();

    BpeDetokenizer detok;
    if (!detok.load(model_dir + "/tokenizer.json")) {
        fprintf(stderr, "[http] FATAL: failed to load tokenizer.json from %s\n", model_dir.c_str());
        return 1;
    }

    TokenizerClient tok_client;
    std::string py_bin = repo_dir + "/.venv/bin/python";
    std::string helper_py = repo_dir + "/tokenizer_helper.py";
    if (!tok_client.start(py_bin, helper_py, model_dir)) {
        fprintf(stderr, "[http] FATAL: failed to start tokenizer_helper.py\n");
        return 1;
    }

    Inkling2Engine eng;
    if (!eng.init(model_dir, metallib, enable_dspark)) {
        fprintf(stderr, "[http] FATAL: engine init failed\n");
        return 1;
    }
    eng.draft_k = draft_k;
    eng.use_q4_draft_head = use_q4_head;

    NativeEngineWorker worker;
    worker.start(&eng, enable_dspark);

    ServerCtx sc;
    sc.eng = &eng;
    sc.worker = &worker;
    sc.detok = &detok;
    sc.tok_client = &tok_client;
    sc.model_id = model_id;
    sc.enable_dspark = enable_dspark;

    int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) { perror("socket"); return 1; }
    int yes = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
    if (::bind(lfd, (sockaddr*)&addr, sizeof(addr)) != 0) { perror("bind"); ::close(lfd); return 1; }
    if (::listen(lfd, 128) != 0) { perror("listen"); ::close(lfd); return 1; }
    g_listen_fd.store(lfd);

    double ready_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[inkling2-http] Ready on http://%s:%d in %.2fs (dspark=%d, draft_k=%d, q4_head=%d)\n",
            host.c_str(), port, ready_s, enable_dspark ? 1 : 0, draft_k, use_q4_head ? 1 : 0);

    while (!g_shutdown.load()) {
        sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        int cfd = ::accept(lfd, (sockaddr*)&cli, &clen);
        if (cfd < 0) {
            if (g_shutdown.load()) break;
            continue;
        }
        std::thread(handle_client, cfd, &sc).detach();
    }

    worker.shutdown();
    tok_client.stop();
    eng.shutdown();
    return 0;
}
