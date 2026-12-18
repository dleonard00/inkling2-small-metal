# inkling2-small-metal

Bare-metal **C++20 / Objective-C++ / Metal 4.1 + NAX** single-Mac inference engine and native C++20 HTTP/1.1 Keep-Alive + SSE server for **[`thinking-machines/Inkling-2-Small`](https://huggingface.co/thinking-machines/Inkling-2-Small)** (100% native `NVFP4` L0–39 + `MXFP8` L40–47 + `BF16` dense/unembed + `BF16` KV cache + bundled Block-8 DSpark speculative drafter, `366.6 GiB` RSS, hybrid sliding-window / full attention + short-conv + MoE).

Built and hill-climbed specifically for a **single 512 GB Apple M5 Ultra Mac Studio** on stock `iogpu.wired_limit_mb=0` with **`0.00 MB` swap growth** and **100% mathematically lossless** native precision (`5/5` exact Top-5 parity, `128/128` bit-exact `c1` `AR == DSpark`, and `251/251` bit-exact `c4` `AR == Batched DSpark`).

### Headline Verified Numbers (Single Apple M5 Ultra 512 GB, 100% Native NVFP4+MXFP8+BF16)

- **`83.01 tok/s` median / `103.90 tok/s` peak** (`c1 T=0.0` live HTTP SSE across 6 diverse prompts via native C++20 `inkling2-http`; `93.48–94.02 tok/s` raw C++ DSpark) — **`+19.5%` over prior Python `server.py` (`69.46 tok/s`)**, **`+29.6%` faster than stock `oMLX 0.8.3` on lossy `Inkling-2-Small-oQ4e` (`64.04 tok/s` med / `78.66` peak)**, and **`2.79×–3.50×` faster than MLX AR (`29.72 tok/s`)**.
- **`74.08 tok/s` median (`c1 T=0.6`, exact Leviathan-Chen) / `76.41 tok/s` (`thinking` mode)** lossless stochastic & reasoning decode.
- **`145.88 tok/s` sum-dec / `95.53 tok/s` agg-e2e** across 4 concurrent HTTP SSE streams (`150.39 tok/s` raw C++ diverse `c4` DSpark = **`+82.6%` over `c4` AR** at `82.36 tok/s`, with **`251/251` exact parity**).
- **`1,785.8 tok/s` (4K) / `1,883.8 tok/s` (16K)** cold live HTTP prefill (`1,963.5 tok/s` raw C++ 4K — **`+44.3%` over prior HTTP 4K `1,237.9 tok/s`** and **`+40.8%` over `oMLX 0.8.3` `oQ4e` `1,268.6 tok/s`**), **`255.9 ms` (4K) / `279.2 ms` (16K)** warm prefix cache TTFT (`30.7×` faster than cold 16K), **`3/3` 16K Needle-in-a-Haystack PASS**.
- **`34.86 s` cold start** (`3.26×` faster than `oMLX 0.8.3` `oQ4e` at `113.66 s`), **`366.33–366.57 GiB` RSS**, **`0.00 MB` swap delta**.
- **Full OpenAI + Anthropic Compatibility:** `/v1/chat/completions` (NS + SSE, thinking, clean `tool_calls`), `/v1/completions`, `/v1/messages` (Anthropic NS + SSE), `/v1/models`, `/health`.

---

## Target Hardware & Setup

| Component | Specification |
| :--- | :--- |
| **Machine** | Single **Apple M5 Ultra Mac Studio (512 GB unified memory)** |
| **GPU** | 80-core Apple Silicon GPU with **Metal 4.1 + NAX** (`120.8 TFLOPS` BF16/FP16 NAX) |
| **Memory Bandwidth** | `990.7 GB/s` unified memory bandwidth |
| **OS & Toolchain** | **macOS 26.2+ / 27+** with full **Xcode** (`xcrun metal -std=metal4.1`), **uv** for isolated Python `.venv` |
| **Kernel Memory Settings** | **Stock `iogpu.wired_limit_mb=0`** — no `sudo sysctl` tweaks required (`0.00 MB` swap growth) |

---

## Intended Model Weights

- **Hugging Face Repo:** [`thinking-machines/Inkling-2-Small`](https://huggingface.co/thinking-machines/Inkling-2-Small) (native NVFP4 L0–39 + MXFP8 L40–47 + BF16 dense/unembed + bundled `mtp.safetensors` DSpark drafter)

```bash
hf download thinking-machines/Inkling-2-Small --local-dir "$HOME/apps/ai/models/thinking-machines/Inkling-2-Small"
```

---

## What Changes Were Made & Metrics Optimized

### Key Architecture & Hill-Climb Breakthroughs (Move 37 R1–R3 + Native C++20 Wave 1–3)

1. **Zero-Python Hot-Loop Native C++20 HTTP/1.1 Keep-Alive + SSE Server (`build/inkling2-http`, `src/http_server.cpp`, `src/bpe_detok.hpp`):**
   - Eliminated the `uvicorn` / `FastAPI` / per-token `AutoTokenizer.decode` IPC bottleneck and fixed the Python scheduler QoS bug (`QOS_CLASS_USER_INTERACTIVE` now pinned directly on the C++ GPU worker thread).
   - Built an `O(1)` ByteLevel BPE detokenizer (`199,998` tokens, byte-exact against HF `AutoTokenizer`) and Inkling-2 token-ID state machine (`IDLE`/`HEADER`/`THINKING`/`TEXT`/`TOOL_JSON`) for zero-leak tool calling, thinking mode, OpenAI `/v1/chat/completions` + `/v1/completions`, and Anthropic `/v1/messages` (NS + SSE).
   - Recovered the full HTTP SSE decode gap (`69.46 -> 83.01 tok/s` median, `93.05` code, `103.90` JSON peak).
2. **Zero-Extra-Pass Checkpoint Prefill (`MAX_M=6144`, `SWA_RING=7168`, `DSP_CTX_RING=2048`):**
   - Fixed the 4K triple-pass prefill bug in `server.py` (which split `save_len = plen - 32` into two separate 366 GB weight passes + synchronous DSpark observe).
   - Now prefills 4K in a single `MAX_M=6144` chunk, captures exact conv + DSpark `f_rnn` prefix checkpoints in-flight, streams token 0 immediately to SSE, and commits the GPU prefix snapshot asynchronously after token 0 — pushing live HTTP 4K prefill from `1,237.9 -> 1,785.8 tok/s` (`+44.3%`), 16K prefill from `1,375.9 -> 1,883.8 tok/s` (`+36.9%`), and warm prefix TTFT down to `255.9 ms` (4K) / `279.2 ms` (16K).
3. **High-Occupancy Metal 4.1 Barrier-Wave Fusions (`-101` barriers/verify, `-48` barriers/prefill chunk, all `>=64–1,152` TGs):**
   - `ink_conv_qkv_prep` (`64–512` TGs): fuses K/V short/dynamic conv + Q/R L2-clip + V unit-RMS + global `log_tau` + KV cache write (`-48` barriers/pass).
   - `ink_gemv_bf16_o_sconv_{b1,mb}` (`1,152` TGs): fuses `o_proj` + `attn_sconv` + residual add for `M <= 8` (`-48` barriers/pass).
   - `ink_moe_combine_mlp_sconv_prefill`: fuses prefill top-8 MoE combine + parallel-L `mlp_sconv` + residual + checkpoint capture (`-48` barriers/chunk).
   - Fused DSpark `mode=3` observe (`-5` barriers/observe) + single-buffered 10 KB Q4 DSpark head/layers (`use_dsp_sb`, `-0.09 ms/propose`) + `BM=32` `c4` DSpark Q4 layers.
4. **P-Core DVFS Spin-Then-Wait (`INK_SPIN_MS=5`) & Adaptive Multi-Branch DSpark Trees (`BR=2, B=8, pen=1.2`, `c4_max_m=16`):**
   - Controlled A/B verified `INK_SPIN_MS=5` (`+0.16 tok/s` over `0 ms`, beating `10–15 ms`), `BR=2, B=8` multi-branch Bayes-optimal tree (`94.02 tok/s` vs `91.71` `BR=0`), `c4_max_m=16` (`150.39 agg tok/s`, `+5.0 tok/s` over `M=20..32`), and `c4_nax` consistency restoring **`251/251` bit-exact `c4` parity** (up from `188/251`).
   - Dropped losing/neutral A/B candidates strictly by measurement (`nax64_sb`: `-14 tok/s` vs DB16K; `grp4`: neutral vs `grp8`; `BR=3`: regressed `c1` vs `BR=2`; 1-row/SG 96-TG router: regressed `c1 AR`).

### Full Before / After Verified Benchmark Table (Single M5 Ultra 512 GB)

| Metric | Stock `oMLX 0.8.3` + `oQ4e` (Lossy 4.55 bpw) | Prior `server.py` (R2 Baseline, Native) | **New Native C++20 `inkling2-http` (100% Native)** | Gain vs `server.py` / `oMLX oQ4e` |
| :--- | :---: | :---: | :---: | :---: |
| **Weight / KV Precision** | Lossy `oQ4e` (`KLD=0.00155`, `98.79%` Top-1) | 100% Native NVFP4+MXFP8+BF16 | **100% Native NVFP4+MXFP8+BF16 (`KLD=0.0000`)** | **Zero quality loss** |
| **Cold Start (HTTP Ready)** | `113.66 s` | `38.20 s` | **`34.86 s`** | **`-8.7%` / `3.26×` vs `oMLX`** |
| **RSS / Swap Growth** | `322.6 GiB` / `0.00 MB` | `369.5 GiB` / `0.00 MB` | **`366.56 GiB` / `0.00 MB`** | **`0.00 MB` swap** |
| **Exact Parity (`Top-5` / `c1` / `c4`)** | `98.79%` Top-1 vs native | `5/5`, `128/128`, `250/250` | **`5/5`, `128/128` `c1`, `251/251` `c4`** | **100% Bit-Exact** |
| **`c1 T=0.0` HTTP SSE Median (6 prompts)** | `64.04 tok/s` (`51.79–78.66`) | `69.46 tok/s` (peak `94.78`) | **`83.01 tok/s` (peak `103.90`)** | **`+19.5%` / `+29.6%` vs `oQ4e`** |
| **`c1 T=0.0` Code / JSON (HTTP SSE)** | `69.68` / `78.66 tok/s` | — / `94.78` | **`93.05` / `103.90 tok/s`** | **`+33.5%` / `+32.1%` vs `oQ4e`** |
| **`c1 T=0.0` Raw C++ DSpark (`code`)** | — | `93.18 tok/s` (`ver=59.98ms`) | **`93.48–94.02 tok/s`** (`ver=56.69ms, prop=4.60ms`) | **`-3.3 ms/cycle`** |
| **`c1 T=0.6` HTTP SSE Median (exact LC)** | — | `62.55 tok/s` | **`74.08 tok/s`** | **`+18.4%`** |
| **`Thinking` Mode HTTP SSE** | `63.34 tok/s` | `61.43 tok/s` | **`76.41 tok/s`** (`PASS`) | **`+24.4%` / `+20.6%` vs `oQ4e`** |
| **`c4` Concurrent HTTP SSE (`T=0.0`)** | — | `144.6 sum / 89.8 agg` | **`145.88 sum / 95.53 agg tok/s`** | **`+6.4%` agg-e2e** |
| **`c4` Raw C++ Batched DSpark (`c4_max_m=16`)** | — | `142.74 tok/s` | **`150.39 agg tok/s`** (`37.60/stream`) | **`+5.4%` (`+82.6%` vs `c4` AR)** |
| **`4K` Cold Prefill (HTTP / Raw C++)** | `1,268.6 tok/s` (`3.256 s`) | `1,237.9 / 1,624.4 tok/s` | **`1,785.8 / 1,963.5 tok/s`** (`2.313 s`) | **`+44.3%` HTTP / `+40.8%` vs `oQ4e`** |
| **`4K` Warm Prefix Cache TTFT** | — | `414.5 ms` | **`255.9 ms`** (`4098/4125` cached, `PASS`) | **`-38.3%`** |
| **`16K` Cold Prefill + 3/3 Needle** | — | `1,375.9 tok/s` (`3/3` PASS) | **`1,883.8 tok/s`** (`3/3` PASS: `@10/50/90%`) | **`+36.9%`** |
| **`16K` Warm Prefix Cache TTFT** | — | `532.9 ms` | **`279.2 ms`** (`16109/16133` cached, `PASS`) | **`-47.6%` (`30.7×` vs cold)** |
| **APIs (`/v1/messages`, `/v1/completions`, tools)** | OpenAI | Anthropic PASS | **OpenAI + Anthropic NS/SSE + Clean Tool Calls PASS** | Verified |

> **Apples-to-Apples `Inkling-2-Small-oQ4e` Verification:** Evaluated [`mlx-community/Inkling-2-Small-oQ4e`](https://huggingface.co/mlx-community/Inkling-2-Small-oQ4e) (`4.553 bpw`, which keeps L0–39 NVFP4 but requantizes L40–47 MXFP8→4-bit and dense/unembed BF16→8-bit) on stock `oMLX 0.8.3` with bundled DSpark MTP enabled on the exact same M5 Ultra: `64.04 tok/s` 6-prompt median (`69.68` code, `78.66` JSON — consistent with `@iustintudor_`'s `70–90 tok/s` report on structured/code prompts), `1,268.6 tok/s` 4K prefill, and exact 248-position `KLD(P_native || P_oQ4e) = 0.001548` (`98.79%` Top-1 agreement, `100.0%` Top-5, `logit RMSE = 0.3202`). Our native Metal 4.1 engine delivers **+29.6% higher decode median** and **+40.8% faster 4K prefill** at **`KLD = 0.0000` (100% lossless native precision)**.

---

## Build & Run

### 1. Prerequisites & Build

```bash
# Build Metal 4.1 metallib, shared dylib, CLI test binary, and native C++20 HTTP server
make -j4

# Create isolated Python virtual environment with uv (used only by prompt tokenizer_helper.py & qual_gate.py)
uv sync
```

### 2. Start the Native C++20 Server (`build/inkling2-http`)

```bash
# Start native C++20 HTTP/SSE server (default via start.sh)
MODEL_DIR="$HOME/apps/ai/models/thinking-machines/Inkling-2-Small" ./start.sh start
./start.sh status
./start.sh restart
./start.sh stop

# Legacy Python server fallback (optional)
./start.sh start --python --port 8116
```

### 3. CLI Flags & Environment Variables

| CLI Flag (`inkling2-http` / `start.sh`) | Environment Variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `--model` / `--model-dir` | `MODEL_DIR` / `INK2_MODEL_DIR` | `$HOME/apps/ai/models/thinking-machines/Inkling-2-Small` | Path to Inkling-2-Small model directory |
| `--model-id` | `MODEL_ID` / `INK2_MODEL_ID` | `Inkling-2-Small` | Model ID advertised by `/v1/models` |
| `--host` | `HOST` / `INK2_HOST` | `0.0.0.0` | HTTP bind host |
| `--port` | `PORT` / `INK2_PORT` | `8116` | HTTP listen port |
| `--draft-k` | `DRAFT_K` / `INK2_DRAFT_K` | `7` | DSpark maximum draft depth `K` |
| `--no-dspark` | `INK2_NO_DSPARK` | `0` | Disable DSpark speculative decoding (pure AR) |
| `--bf16-head` | `INK2_BF16_HEAD` | `0` | Use BF16 draft head instead of Q4_0 draft head |
| `--python` (`start.sh`) | `INK2_USE_PYTHON` | `0` | Launch legacy `server.py` instead of `build/inkling2-http` |
| — | `INK_SPIN_MS` | `5` | P-core DVFS spin-then-wait window (ms, `0–25`) |
| — | `INK_MAX_TREE_BR` / `INK_MAX_TREE_B` | `2` / `8` | Multi-branch adaptive DSpark tree breadth / max verify batch |
| — | `INK_C4_MAX_M` | `16` | Max concurrent `c4` verify batch rows (`16` = 1 `BM=16` NAX tile) |
| — | `INK_FUSE_CONV_QKV` / `INK_FUSE_O_SCONV` / `INK_FUSE_COMB_PREFILL` / `INK_DSP_SB` | `1` | Runtime A/B toggles for Wave 2 high-occupancy Metal fusions |

---

## API Usage Examples

### OpenAI `/v1/chat/completions`

```bash
curl http://127.0.0.1:8116/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Inkling-2-Small",
    "messages": [{"role": "user", "content": "Write a Python merge_intervals function with type hints."}],
    "temperature": 0.6,
    "max_tokens": 512,
    "reasoning_effort": "high"
  }'
```

### Anthropic `/v1/messages`

```bash
curl http://127.0.0.1:8116/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Inkling-2-Small",
    "max_tokens": 256,
    "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}]
  }'
```

### Native C++ Parity & Speed Suite

```bash
./build/inkling2-small-test \
  --model "$HOME/apps/ai/models/thinking-machines/Inkling-2-Small" \
  --parity --bench --prefill --c4
```

---

## Acknowledgements & Credits

We gratefully acknowledge the community researchers, engineers, and open-source tools whose shared benchmarks, analyses, and methodologies informed this work:

- **Iustin Tudor (`@iustintudor_`)** — Shared Apple M5 Ultra MLX `70–90 tok/s` findings for `Inkling-2-Small-oQ4e` ([X post](https://x.com/iustintudor_/status/2133291577443234079) · [GitHub](https://github.com/tudor-22)), motivating our apples-to-apples `oQ4e` speed and exact token-level KLD comparison against native NVFP4+MXFP8.
- **VTX_Vortex (`@VTX_727`)** — Shared Metal 4 NAX barrier-wave reduction receipts on Apple M5 Ultra (`Inkling-2-Mini: 835 -> 513 waves`, [X post](https://x.com/VTX_727/status/2129959061118468563)), inspiring our high-occupancy Metal barrier-wave fusion audit (`ink_conv_qkv_prep`, `ink_gemv_bf16_o_sconv_{b1,mb}`, `ink_moe_combine_mlp_sconv_prefill`, and fused DSpark `mode=3` observe).
- **`oMLX` (`jundot/omlx`)** — Open-source Apple Silicon MLX inference server, `oQ` quantizer (`mlx-community/Inkling-2-Small-oQ4e`), and Inkling-2 Lightning DSpark reference ([GitHub](https://github.com/jundot/omlx)).
- **`inference-optimisation-skill`** — Roofline-first profiling, noise-controlled A/B benchmarking, JSONL ledgers, and end-to-end HTTP qualification methodology ([GitHub](https://github.com/sybil-solutions/inference-optimisation-skill)).
- **`move-37`** — Structural reframing methodology behind Zero-TG-Mem Direct-Device NAX, `BM=64` Register-Tile-Reuse Grouped MoE, Q8_0 SLC Markov logits, and Single-CB Multi-Stream Batched DSpark ([GitHub](https://github.com/DannyMac180/skills/tree/main/move-37) · [Attention Heads](https://www.attentionheads.ai/move-37)).

---

## License

MIT — see [LICENSE](LICENSE).
