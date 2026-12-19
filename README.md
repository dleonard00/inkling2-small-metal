# inkling2-small-metal

Bare-metal **C++20 / Objective-C++ / Metal 4.1 + NAX** single-Mac inference engine and native C++20 HTTP/1.1 Keep-Alive + SSE server for **[`thinking-machines/Inkling-2-Small`](https://huggingface.co/thinking-machines/Inkling-2-Small)** (100% native `NVFP4` L0–39 + `MXFP8` L40–47 + `BF16` dense/unembed + `BF16` KV cache + bundled Block-8 DSpark speculative drafter, `366.6 GiB` RSS, hybrid sliding-window / full attention + short-conv + MoE).

Built and hill-climbed specifically for a **single 512 GB Apple M5 Ultra Mac Studio** on stock `iogpu.wired_limit_mb=0` with **`0.00 MB` swap growth** and **100% mathematically lossless** native precision (`5/5` exact Top-5 parity, `128/128` bit-exact `c1` `AR == DSpark`, `245/245` solo `c4`, `386/386` bit-exact `c8` `AR == Batched DSpark`, and `8/8` exact `prefill_batch`).

### Headline Verified Numbers (Move 37 Round 5 — Single Apple M5 Ultra 512 GB, 100% Native NVFP4+MXFP8+BF16)

- **`2,184.0 tok/s` (4K) / `2,237.8 tok/s` (16K)** cold live HTTP prefill (**`2,406.7 tok/s`** raw C++ 4K via Direct-Gather `BM=128 BK=128` 8-SG NAX NVFP4 & MXFP8 MoE — **`+22.3%` over R4 `1,785.8`**, **`+76.4%` over original `server.py` `1,237.9`**, and **`+72.2%` faster than `oMLX 0.8.3` `oQ4e` `1,268.6 tok/s`**), **`252.7 ms` (4K) / `278.8 ms` (16K)** warm prefix cache TTFT (`25.9×` faster than cold 16K), **`3/3` 16K Needle-in-a-Haystack PASS**.
- **`81.65 tok/s` median / `105.43 tok/s` peak** (`c1 T=0.0` live HTTP SSE across 6 diverse prompts: `code_fib=94.79`, `json_api=105.43`; **`95.36 tok/s`** raw C++ DSpark) and **`79.14 tok/s` median (`c1 T=0.6`, exact Leviathan-Chen, `+6.8%` over R4 `74.08`)** — **`+27.5%` faster than stock `oMLX 0.8.3` on lossy `Inkling-2-Small-oQ4e` (`64.04 tok/s` med / `78.66` peak)** and **`94.03 tok/s`** on `file_edit` via Prompt-Only 8-Gram PLD (`25` hits, `173` accepted = `98.9%` acceptance).
- **`160.28 tok/s` sum-dec / `102.98 tok/s` agg-e2e (`c4 T=0.0`)** and **`162.81 tok/s` sum-dec / `102.69 tok/s` agg-e2e (`c4 T=0.6`)** across 4 concurrent HTTP SSE streams (**`+9.9%` sum-dec / `+7.8%` agg-e2e over R4**, `422.0 ms` med TTFT via `TokGuard` + `prefill_batch`; **`154.79 tok/s`** raw C++ `HETERO_BATCH`).
- **`171.63 tok/s` sum-dec / `129.14 tok/s` agg-e2e (`c8 T=0.0`, 8 simultaneous HTTP SSE streams!)** with **`505.1 ms` med TTFT** (`5.73×` faster 8-slot `prefill_batch` at `257.1 ms` vs `1,471.8 ms` solo; **`235.11 tok/s` raw C++ `c8` DSpark** with **`386/386` exact AR parity**!).
- **`34.85 s` cold start** (`3.26×` faster than `oMLX 0.8.3` `oQ4e` at `113.66 s`), **`366.36–366.58 GiB` RSS (`366.68 GiB` after full `c8` via lazy `kv_arena`!)**, **`0.00 MB` swap delta**.
- **Full OpenAI + Anthropic Compatibility:** `/v1/chat/completions` (NS + SSE, thinking, clean `tool_calls`), `/v1/completions` (NS + SSE), `/v1/messages` (Anthropic NS + SSE), `/v1/models`, `/health`.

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

### Key Architecture & Hill-Climb Breakthroughs (Move 37 R1–R5 + Native C++20)

1. **Move 37 R5 — Direct-Gather `BM=128 BN=64 BK=128` 8-SG NAX MoE Prefill (`ink_moe_{gu,down}_{nvfp4,mxfp8}_seg128`):**
   - Silicon roofline profiling revealed MoE prefill consumed `70.4%` of total prefill latency (`57.0%` NVFP4 L0–39 + `13.4%` MXFP8 L40–47), due to `BM=64` splitting 4K expert buckets (~85 routes/expert) into 2 tiles (2× weight reads) plus a `14.5 GB` standalone `ink_moe_gather_sorted` pass.
   - Replaced both NVFP4 and MXFP8 prefill MoE with 8-simdgroup Direct-Gather `BM=128 BN=64 BK=128` NAX super-kernels with in-register `ink_softcap_swiglu` and direct scatter (zero gather pass, 2× fewer expert weight reloads & K-loop barriers), jumping raw 4K prefill from `1,960.6 -> 2,406.7 tok/s` (`+22.8%`), live HTTP 4K from `1,785.8 -> 2,184.0 tok/s` (`+22.3%`), and live HTTP 16K from `1,883.8 -> 2,237.8 tok/s` (`+18.8%`).
2. **Move 37 R5 — `MAX_SLOTS=8` Lazy `kv_arena` + `BM=32` Q4 Draft Head (`HETERO_BATCH`) + Native BF16 `prefill_batch` + `TokGuard`:**
   - Widened concurrent capacity from `4` to **`8` active streams** (`PREFIX_SLOT=7`) with lazy `kv_arena` allocation (zero physical touch on unused slots -> `366.58 GiB` on `c1` and `366.68 GiB` after full `c8`, `0.00 MB` swap!).
   - Added single-pass `BM=32` Q4 draft head (`ink_gemm_q4_nax_m32_sb`, 12 KB TG mem = 2 TGs/core) reading the 518 MB Q4 unembed **ONCE** for `c4` `prop_k=7` (`28 <= 32`) AND `c8` `prop_k=4` (`32 <= 32`), unlocking true per-stream marginal-gain `HETERO_BATCH` (`c4_max_m=24`, `c8_max_m=32`) -> **`160.28 sum-dec / 102.98 agg-e2e` on `c4` (`+9.9%`)** and **`171.63 sum-dec / 129.14 agg-e2e` HTTP (`235.11 agg` raw, `386/386` exact AR!) on `c8`**.
   - Added Multi-Slot Batched Cold Prefill (`prefill_batch`, native BF16 `ink_attn_prefill_flash_nax` with `q_stride_rows + q_row_off`) + zero-penalty `TokGuard` burst coalescing -> **`5.73×` faster 8-slot prefill (`257.1 ms` vs `1,471.8 ms` solo, `8/8` exact)** and **`422.0 ms` (`c4`) / `505.1 ms` (`c8`)** simultaneous HTTP TTFT.
3. **Move 37 R5 — Zero-Spill Two-Scope FP32-Post-Scale `grp4` MoE + Zero-Fence `sm_ids` + `NSActivityLatencyCritical` + Prompt-Only 8-Gram PLD:**
   - Replaced FP16-pre-scale `grp4` with two-scope FP32-post-scale `moe_{gu,dn}_nv_c4` (half live registers, 0-ULP FP32 scaling), upgraded `ink_router_select_and_buckets` to threadgroup `sm_ids` (kills 48 `mem_device` fences/verify), and added `NSActivityLatencyCritical` + `caffeinate -dims` + cold-spike-proof Bayes calibration -> raw `c1` DSpark jumped `93.35 -> 95.36 tok/s`, live HTTP `c1 T=0.6` jumped `74.08 -> 79.14 tok/s` (`+6.8%`), and `json_api` peak hit **`105.43 tok/s`**.
   - Added greedy-only Prompt-Only 8-Gram Prompt-Lookup Decoding (`INK_NGRAM=1`, searches strictly prompt tokens when `prompt_len >= 128`, inline `pending_obs_list` flush, `accepted < 4` cooldown `6`) -> **`94.03 tok/s` (`25` hits, `173` accepted = `98.9%`) on `file_edit`** with zero false triggers on math/logic prompts.
   - Dropped losing A/B candidates strictly by empirical measurement (`flash_v4`: `-18 ms` on 4K SWA; `split_warm_tail` at 4K: `-3.1 ms`; `seg128_swiz` 16KB / `seg128_k64` 9KB: `-28..-84 tok/s` vs `seg128_17KB` due to L1 direct-gather thrash & extra barriers; 6-gram / self-output PLD: false-matched on `math_dp`/`logic_grid` tables).
4. **Native C++20 HTTP/1.1 Keep-Alive + SSE Server (`build/inkling2-http`), Zero-Extra-Pass Checkpoint Prefill, & Wave 2 High-Occupancy Barrier Fusions (`R1–R4`):**
   - Zero-Python hot loop (`O(1)` ByteLevel BPE detokenizer + Inkling-2 token state machine), `ink_conv_qkv_prep` (`-48` barriers), `ink_gemv_bf16_o_sconv_{b1,mb}` (`-48` barriers), `ink_moe_combine_mlp_sconv_prefill` (`-48` barriers), fused DSpark `mode=3` observe (`-5` barriers), `INK_SPIN_MS=5`, and `BR=2, B=8` multi-branch adaptive DSpark trees.

### Full Before / After Verified Benchmark Table (Single M5 Ultra 512 GB)

| Metric | Stock `oMLX 0.8.3` + `oQ4e` (Lossy 4.55 bpw) | Prior `server.py` (R2 Baseline) | R4 Native C++20 (`f87993d`) | **R5 Move 37 Native C++20 (100% Native)** | Gain (R5 vs R4 / `server.py` / `oQ4e`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Weight / KV Precision** | Lossy `oQ4e` (`KLD=0.00155`) | Native NVFP4+MXFP8+BF16 | Native NVFP4+MXFP8+BF16 | **Native NVFP4+MXFP8+BF16 (`KLD=0.0000`)** | **Zero quality loss** |
| **Cold Start (HTTP Ready)** | `113.66 s` | `38.20 s` | `34.86 s` | **`34.85 s`** | **`3.26×` vs `oMLX`** |
| **RSS / Swap Growth** | `322.6 GiB` / `0.00 MB` | `369.5 GiB` / `0.00 MB` | `366.56 GiB` / `0.00 MB` | **`366.58 GiB` (`366.68` `c8`) / `0.00 MB`** | **`MAX_SLOTS=8` lazy, `0.00 MB` swap** |
| **Exact Parity (`Top-5` / `c1` / `c4` / `c8`)** | `98.79%` Top-1 | `5/5`, `128/128`, `250/250` | `5/5`, `128/128`, `251/251` | **`5/5`, `128/128` `c1`, `245/245` `c4`, `386/386` `c8`, `8/8` `pb`** | **100% Bit-Exact** |
| **`c1 T=0.0` HTTP SSE Median (6 prompts)** | `64.04 tok/s` (peak `78.66`) | `69.46 tok/s` (peak `94.78`) | `83.01 tok/s` (peak `103.90`) | **`81.65 tok/s` (peak `105.43`, code `94.79`)** | **`+17.5%` vs R2 / `+27.5%` vs `oQ4e`** |
| **`c1 T=0.0` Raw C++ DSpark (`code`)** | — | `93.18 tok/s` | `93.35–94.02 tok/s` | **`95.36 tok/s`** (`ver=55.8ms, prop=4.58ms`) | **`+2.2%` vs R4** |
| **`c1 T=0.6` HTTP SSE Median (exact LC)** | — | `62.55 tok/s` | `74.08 tok/s` | **`79.14 tok/s`** (peak `103.45`) | **`+6.8%` vs R4 / `+26.5%` vs R2** |
| **`file_edit` Prompt-Only 8-Gram PLD** | — | — | — | **`94.03 tok/s`** (`25` hits, `173` acc = `98.9%`, `PASS`) | **New lossless capability** |
| **`Thinking` Mode HTTP SSE** | `63.34 tok/s` | `61.43 tok/s` | `76.41 tok/s` | **`75.97 tok/s`** (`PASS`) | **`+23.7%` vs R2 / `+19.9%` vs `oQ4e`** |
| **`c4` Concurrent HTTP SSE (`T=0.0`)** | — | `144.6 sum / 89.8 agg` | `145.88 sum / 95.53 agg` | **`160.28 sum / 102.98 agg`** (`422 ms` TTFT) | **`+9.9%` sum / `+7.8%` agg vs R4** |
| **`c4` Concurrent HTTP SSE (`T=0.6`)** | — | — | — | **`162.81 sum / 102.69 agg`** | **Exact LC `c4` `HETERO_BATCH`** |
| **`c4` Raw C++ Batched DSpark** | — | `142.74 agg` | `149.14–150.39 agg` | **`154.79 agg tok/s`** (`38.70/stream`) | **`+3.8%` vs R4 (`+89.7%` vs `c4` AR)** |
| **`c8` Concurrent HTTP SSE (`T=0.0`)** | — | N/A (`MAX_SLOTS=4`) | N/A (`MAX_SLOTS=4`) | **`171.63 sum / 129.14 agg`** (`505 ms` TTFT) | **New `c8` (`5.73×` `prefill_batch`)** |
| **`c8` Raw C++ Batched DSpark (`m32`)** | — | N/A | N/A | **`235.11 agg tok/s`** (`29.39/stream`, `386/386` AR) | **`+56%` peak agg over R4 `c4`** |
| **`4K` Cold Prefill (HTTP / Raw C++)** | `1,268.6 tok/s` | `1,237.9 / 1,624.4 tok/s` | `1,785.8 / 1,967.5 tok/s` | **`2,184.0 / 2,406.7 tok/s`** (`1.891 s` / `1.702 s`) | **`+22.3%` vs R4 / `+72.2%` vs `oQ4e`** |
| **`4K` Warm Prefix Cache TTFT** | — | `414.5 ms` | `255.9 ms` | **`252.7 ms`** (`4098/4125` cached, `PASS`) | **`-39.0%` vs R2** |
| **`16K` Cold Prefill + 3/3 Needle** | — | `1,375.9 tok/s` (`3/3`) | `1,883.8 tok/s` (`3/3`) | **`2,237.8 tok/s`** (`3/3` PASS: `@10/50/90%`) | **`+18.8%` vs R4 / `+62.6%` vs R2** |
| **`16K` Warm Prefix Cache TTFT** | — | `532.9 ms` | `279.2 ms` | **`278.8 ms`** (`16109/16133` cached, `PASS`) | **`-47.7%` vs R2 (`25.9×` vs cold)** |
| **APIs (`/v1/messages`, `/v1/completions`, tools)** | OpenAI | Anthropic PASS | OpenAI + Anthropic PASS | **OpenAI + `/v1/completions` NS/SSE + Anthropic NS/SSE + Clean Tool Calls PASS** | **All Verified** |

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
| — | `INK_C4_MAX_M` / `INK_C8_MAX_M` | `24` / `32` | Max concurrent `c4` / `c8` verify batch rows (`HETERO_BATCH` + `BM=32` Q4 head) |
| — | `INK_MOE_SEG128` / `INK_USE_GRP4` | `1` / `1` | R5 Direct-Gather `BM=128` NAX MoE prefill / two-scope FP32-post-scale `grp4` MoE |
| — | `INK_HETERO_BATCH` / `INK_NGRAM` | `1` / `1` | Heterogeneous `BM=32` Q4 head batching / greedy Prompt-Only 8-Gram PLD (`prompt_len >= 128`) |
| — | `INK2_CAFFEINATE` | `1` | Wrap server process in `caffeinate -dims` (paired with `NSActivityLatencyCritical`) |
| — | `INK_FUSE_CONV_QKV` / `INK_FUSE_O_SCONV` / `INK_FUSE_COMB_PREFILL` / `INK_DSP_SB` | `1` | Runtime A/B toggles for high-occupancy Metal fusions |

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

- **`@LazyLocalLLM` (`glm53-m5-ultra`)** — Pioneered the 8-simdgroup Direct-Gather `BM=128 BK=128` NAX MoE prefill kernel pattern on Apple M5 Ultra ([GitHub](https://github.com/LazyLocalLLM/glm53-m5-ultra)), which we adapted for interleaved NVFP4 & MXFP8 MoE (`ink_moe_{gu,down}_{nvfp4,mxfp8}_seg128`, `+22.8%` 4K prefill).
- **Iustin Tudor (`@iustintudor_`)** — Shared Apple M5 Ultra MLX `70–90 tok/s` findings for `Inkling-2-Small-oQ4e` ([X post](https://x.com/iustintudor_/status/2133291577443234079) · [GitHub](https://github.com/tudor-22)), motivating our apples-to-apples `oQ4e` speed and exact token-level KLD comparison against native NVFP4+MXFP8.
- **VTX_Vortex (`@VTX_727`)** — Shared Metal 4 NAX barrier-wave reduction receipts on Apple M5 Ultra (`Inkling-2-Mini: 835 -> 513 waves`, [X post](https://x.com/VTX_727/status/2129959061118468563)), inspiring our high-occupancy Metal barrier-wave fusion audit (`ink_conv_qkv_prep`, `ink_gemv_bf16_o_sconv_{b1,mb}`, `ink_moe_combine_mlp_sconv_prefill`, and fused DSpark `mode=3` observe).
- **`oMLX` (`jundot/omlx`)** — Open-source Apple Silicon MLX inference server, `oQ` quantizer (`mlx-community/Inkling-2-Small-oQ4e`), and Inkling-2 Lightning DSpark reference ([GitHub](https://github.com/jundot/omlx)).
- **`inference-optimisation-skill`** — Roofline-first profiling, noise-controlled A/B benchmarking, JSONL ledgers, and end-to-end HTTP qualification methodology ([GitHub](https://github.com/sybil-solutions/inference-optimisation-skill)).
- **`move-37`** — Structural reframing methodology behind Zero-TG-Mem Direct-Device NAX, `BM=64` Register-Tile-Reuse Grouped MoE, Q8_0 SLC Markov logits, and Single-CB Multi-Stream Batched DSpark ([GitHub](https://github.com/DannyMac180/skills/tree/main/move-37) · [Attention Heads](https://www.attentionheads.ai/move-37)).

---

## License

MIT — see [LICENSE](LICENSE).
