# inkling2-small-metal

Bare-metal **C++20 / Objective-C++ / Metal 4.1 + NAX** single-Mac inference engine for **[`thinkingmachines/Inkling-2-Small`](https://huggingface.co/thinkingmachines/Inkling-2-Small)** (`NVFP4` native weights + bundled Block-8 DSpark speculative drafter, `369 GiB` RSS, hybrid sliding-window / full attention + short-conv + MoE).

Built and hill-climbed through **Move 37 Rounds 1 & 2** specifically for a **single 512 GB Apple M5 Ultra Mac Studio** on stock `iogpu.wired_limit_mb=0` with **`0.00 MB` swap growth** and **100% mathematically lossless** execution (`5/5` exact Top-5 parity, `128/128` bit-exact `c1` `AR == DSpark`, and `250/250` bit-exact `c4` `AR == Batched DSpark`).

### Headline Verified Numbers (Single Apple M5 Ultra 512 GB)

- **`69.46 tok/s` median / `94.78 tok/s` peak** (`c1 T=0.0` HTTP SSE across 6 diverse prompts; `93.18 tok/s` raw C++ DSpark) — **`2.34×–3.19×` faster than MLX AR** (`29.72 tok/s`).
- **`62.55 tok/s` (`c1 T=0.6`) / `61.43 tok/s` (`thinking` mode)** lossless stochastic decode.
- **`144.6 tok/s` sum-dec / `89.8 tok/s` agg-e2e** across 4 concurrent HTTP SSE streams (`142.74 tok/s` raw C++ diverse `c4` DSpark = **`+75.6%` over `c4` AR** at `81.27 tok/s`, with **`250/250` exact parity**).
- **`1,237.9 tok/s` (4K) / `1,375.9 tok/s` (16K)** cold HTTP prefill (`1,624.4 tok/s` raw C++), **`414.5 ms` (4K) / `532.9 ms` (16K)** warm prefix cache TTFT (`25.3×` faster than cold), **`3/3` 16K Needle-in-a-Haystack PASS**.
- **`34.7 s` cold start** (Direct-DMA), **`366.6 GiB` cold / `369.5 GiB` peak RSS**, **`0.00 MB` swap delta**.

---

## Target Hardware & Setup

| Component | Specification |
| :--- | :--- |
| **Machine** | Single **Apple M5 Ultra Mac Studio (512 GB unified memory)** |
| **GPU** | 80-core Apple Silicon GPU with **Metal 4.1 + NAX** (`120.8 TFLOPS` BF16/FP16 NAX) |
| **Memory Bandwidth** | `990.7 GB/s` unified memory bandwidth |
| **OS & Toolchain** | **macOS 26.2+ / 27+** with full **Xcode** (`xcrun metal -std=metal4.1`), **uv** for isolated Python `.venv` |
| **Kernel Memory Settings** | **Stock `iogpu.wired_limit_mb=0`** — no `sudo sysctl` tweaks required (`0.00 MB` swap growth) |

> **Optional Multi-Mac Clusters:** This engine runs entirely on a **single** 512 GB Mac Studio. If you deploy larger models across dual Mac Studios, configure native macOS Thunderbolt 5 RDMA (`rdma_ctl enable` in Recovery, static Thunderbolt Bridge IPv4, passwordless SSH, and up to 4× TB5 cables for ~37 GB/s RAM-to-RAM).

---

## Intended Model Weights

- **Hugging Face Repo:** [`thinkingmachines/Inkling-2-Small`](https://huggingface.co/thinkingmachines/Inkling-2-Small) (NVFP4 weights with bundled `mtp.safetensors` DSpark drafter)

```bash
hf download thinkingmachines/Inkling-2-Small --local-dir "$HOME/models/thinkingmachines/Inkling-2-Small"
```

---

## What Changes Were Made & Metrics Optimized

### Key Architecture & Move 37 Round 1 → Round 2 Breakthroughs

1. **Direct-DMA Dual-Bank Safe Loading (`34.7 s` cold start, `369.5 GiB` RSS, `0.00 MB` swap):** Streams all 24 NVFP4 safetensors shards + `mtp.safetensors` directly into Metal 4 buffers with zero swap growth on stock `iogpu.wired_limit_mb=0`.
2. **Pipelined Q4_0 5-Layer DSpark + Q8_0 SLC Markov Logits (`0.034 ms`):** Quantized DSpark draft layers + Q4_0 draft head + Q8_0 SLC-resident Markov projection with precomputed `kappa` and overlapped `observe + propose` cut draft overhead from `13.21 ms → 4.79 ms` (`2.76×` faster) while raising acceptance to `72.1%`.
3. **Move 37 R1 — Zero-TG-Mem Direct-Device BF16 NAX (`M=128`, `108 TFLOPS`) + `BM=128` Dual-Tile MoE NAX + 1-Pass `MAX_M=4096` Prefill:** Pushed raw 4K prefill from `313.0 tok/s → 1,624.4 tok/s` (`5.19×`) and live HTTP 16K prefill to `1,375.9 tok/s` (`+22.7%` vs oMLX 8K prefill).
4. **Move 37 R2 Wave 1 — Zero-Spill Grouped MoE + `BM=64` Register-Tile-Reuse (RTR):** Hit **`94%–99%` DRAM bandwidth utilization** on grouped NVFP4/MXFP4 MoE (`0.599 ms` NVFP4 / `1.094 ms` MXFP4 at `B=8`).
5. **Move 37 R2 Wave 2 & 3 — Single-CB Batched Multi-Stream DSpark + Multi-Stream Bayes-Optimal `R*` Pruner + `M=32` RTR Double-Buffered NAX:** Unlocked lossless concurrent `c4` DSpark (`+75.6%` over `c4` AR: `81.27 → 142.74 tok/s` raw, **`144.6 tok/s` sum-dec / `89.8 tok/s` agg-e2e** over live HTTP SSE vs `66.05 tok/s` in R1 = **`2.19×` HTTP `c4` speedup**!) and resolved the `mem_device` barrier race for **`250/250` exact `c4` parity**.
6. **Slot-3 Exact Prefix Cache + `O(1)` Token-ID Thinking/Text State Machine:** Restores up to 18.5K cached KV tokens in **`532.9 ms`** (`25.3×` faster than cold 16K prefill), with full OpenAI `/v1/chat/completions` and Anthropic `/v1/messages` (non-stream + SSE) support.

### Full Before / After Verified Benchmark Table

| Metric | Control 0 (MLX / oMLX) | Move 37 R1 (`v1` Winner) | Move 37 R2 (Final Winner) | Gain vs Control 0 / R1 |
| :--- | :---: | :---: | :---: | :---: |
| **Cold Start (HTTP Ready)** | `60.0 s` (oMLX) | `28.0 s` | **`34.7 s`** (incl. R2 batched DSpark tables) | **`1.73×` vs oMLX** |
| **RSS / Swap Growth** | `372–390 GiB` | `369.2 GiB` / `0.0 MB` | **`369.5 GiB` / `0.00 MB`** | **`0.00 MB` swap** |
| **Golden Parity (`c1` / `c4`)** | Reference | `5/5`, `128/128` `c1` | **`5/5`, `128/128` `c1`, `250/250` `c4`** | **100% Lossless** |
| **`c1 T=0.0` (6 prompts, HTTP SSE)** | `29.72 tok/s` (MLX AR) | `93.14` code / `84.28` math | **`69.46 med / 94.78 peak tok/s`** | **`2.34×–3.19×` vs MLX AR** |
| **`c1 T=0.0` (Raw C++ DSpark)** | `29.72 tok/s` | `90.56 tok/s` | **`93.18 tok/s`** (`ver=59.98ms, prop=4.79ms`) | **`3.14×` vs MLX AR** |
| **`c1 T=0.6` / `Thinking` (HTTP SSE)** | `52.5 tok/s` (oMLX think) | `78.03` code / `62.50` think | **`62.55` (6-prompt mean) / `61.43` think** | **`1.17×` vs oMLX think** |
| **`c4` Concurrent HTTP SSE (sum-dec / agg-e2e)** | — | `66.05 tok/s` sum-dec | **`144.6 sum-dec / 89.8 agg-e2e tok/s`** | **`2.19×` vs R1** |
| **`c4` Raw C++ Diverse AR vs DSpark** | — | `81.27 tok/s` (AR) | **`142.74 tok/s`** (Batched DSpark `R*`) | **`+75.6%` vs `c4` AR** |
| **`4K` Cold Prefill (HTTP / Raw C++)** | `1,121 tok/s` (oMLX 8K) | `1,271.4 / 1,583.8 tok/s` | **`1,237.9 / 1,624.4 tok/s`** | **`1.45×` raw vs oMLX** |
| **`4K` Warm Prefix Cache TTFT** | — | — | **`414.5 ms`** (`4,608` cached) | **`9.1×` vs cold** |
| **`16K` Cold Prefill (HTTP)** | — | `1,368.0 tok/s` | **`1,375.9 tok/s`** | **`3/3` 16K Needle PASS** |
| **`16K` Warm Prefix Cache TTFT** | — | `600.6 ms` | **`532.9 ms`** (`18,496` cached) | **`25.3×` vs cold / `-11.3%` vs R1** |
| **Anthropic `/v1/messages` (NS + SSE)** | — | PASS | **PASS (`391` / `391`)** | Verified |

---

## How We Did It & Skills Used

Engineered and hill-climbed with roofline-first profiling, noise-controlled A/B benchmarking, JSONL experiment ledgers, and full live HTTP qualification gates using two open-source agent skills:

- **[`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill)** — Established exact AR roofline, Control 0 references (`oMLX` + `MLX`), per-layer diagnostic L2 norms, JSONL ledgers, and end-to-end HTTP qualification.
- **[`move-37`](https://github.com/DannyMac180/skills/tree/main/move-37)** ([Attention Heads](https://www.attentionheads.ai/move-37)) — Generated the structural breakthroughs: Zero-TG-Mem Direct-Device BF16 NAX (`108 TFLOPS`), `BM=64` Register-Tile-Reuse Grouped MoE (`94%–99%` DRAM BW), Q8_0 SLC Markov logits, and Single-CB Multi-Stream Batched DSpark with Bayes-Optimal `R*` pruning.

---

## Self-Contained Recreation Prompt

Want to recreate this exact bare-metal Metal 4.1 engine from scratch on your own Apple M5 Ultra Mac Studio? Paste this prompt into your coding agent (with `inference-optimisation-skill` and `move-37` installed):

```text
Build a 100% mathematically lossless, bare-metal C++20 / Objective-C++ / Metal 4.1 + NAX single-Mac inference engine (`inkling2-small-metal`) for `thinkingmachines/Inkling-2-Small` (NVFP4 weights + bundled Block-8 DSpark `mtp.safetensors`, ~369 GiB RSS) on a single 512 GB Apple M5 Ultra Mac Studio running stock `iogpu.wired_limit_mb=0`.

Follow the `inference-optimisation-skill` and `move-37` playbooks strictly:
1. Capture an honest Control 0 baseline + layer-by-layer L2 norms and Top-5 logit golden parity reference with MLX.
2. Build a native Metal 4.1 (`xcrun -sdk macosx metal -std=metal4.1 -O3 -ffast-math`) engine (`build/inkling2_small.metallib`, `build/libinkling2_small_metal.dylib`, `build/inkling2-small-test`) + isolated `uv` FastAPI/uvicorn server implementing OpenAI `/v1/chat/completions` (SSE + non-stream, `reasoning_effort`, `enable_thinking`) and Anthropic `/v1/messages` (SSE + non-stream).
3. Implement and A/B-verify these breakthroughs while maintaining `5/5` Top-5 parity, `128/128` `c1` `AR == DSpark`, `250/250` `c4` `AR == Batched DSpark`, `3/3` 16K Needle-in-a-Haystack, and `0.00 MB` swap growth:
   - Direct-DMA loader with safe Metal 4 residency budgeting (`~369 GiB` RSS, zero swap on stock `wired_limit_mb=0`).
   - Pipelined Q4_0 5-layer DSpark + Q4_0 draft head + Q8_0 SLC Markov logits + precomputed `kappa`.
   - Zero-spill grouped NVFP4/MXFP4 MoE with `BM=64` Register-Tile-Reuse (94-99% DRAM BW) and `M=32` double-buffered NAX verify.
   - Zero-TG-mem direct-device BF16 NAX (`M=128`) + dual-tile MoE NAX + 1-pass `MAX_M=4096` flash prefill.
   - Single-CB Multi-Stream Batched DSpark + Bayes-Optimal `R*` Pruner for `c2..c4` concurrent serving (`+75%` over `c4` AR).
   - Slot-based exact prefix caching (`ink2_copy_slot`) for sub-second 16K warm TTFT.
4. Track every experiment in a JSONL ledger and pass full live HTTP qualification (`c1 T=0/0.6`, `thinking`, `c4`, `4K`/`16K` cold+warm prefill, `3/3` 16K Needle, Anthropic NS+SSE, `0.00 MB` swap delta).
```

---

## Build & Run

### 1. Prerequisites & Build

```bash
# Build compiled Metal 4.1 library, shared dylib, and native test binary
make -j8

# Create isolated Python virtual environment with uv
uv sync
```

### 2. Start the Server

```bash
# Start with start.sh (background daemon with health check)
MODEL_DIR="$HOME/models/thinkingmachines/Inkling-2-Small" ./start.sh start
./start.sh status
./start.sh restart
./start.sh stop

# Or pass CLI flags directly
./start.sh start --model "$HOME/models/thinkingmachines/Inkling-2-Small" --port 8116 --draft-k 7
uv run python server.py --model "$HOME/models/thinkingmachines/Inkling-2-Small" --host 0.0.0.0 --port 8116
```

### 3. CLI Flags & Environment Variables

| CLI Flag (`server.py` / `start.sh`) | Environment Variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `--model` / `--model-dir` | `MODEL_DIR` / `INK2_MODEL_DIR` | `$HOME/models/thinkingmachines/Inkling-2-Small` | Path to Inkling-2-Small model directory |
| `--model-id` | `MODEL_ID` / `INK2_MODEL_ID` | `Inkling-2-Small` | Model ID advertised by `/v1/models` |
| `--host` | `HOST` / `INK2_HOST` | `0.0.0.0` | HTTP bind host |
| `--port` | `PORT` / `INK2_PORT` | `8116` | HTTP listen port |
| `--draft-k` | `DRAFT_K` / `INK2_DRAFT_K` | `7` | DSpark maximum draft depth `K` |
| `--no-dspark` | `INK2_NO_DSPARK` | `0` (`false`) | Disable DSpark speculative decoding (pure AR) |
| `--bf16-head` | `INK2_BF16_HEAD` | `0` (`false`) | Use BF16 draft head instead of Q4_0 draft head |
| `--metallib` (`server.py`) | — | `build/inkling2_small.metallib` | Path to compiled Metal library |
| `--dylib` (`server.py`) | — | `build/libinkling2_small_metal.dylib` | Path to native shared library |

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
  --model "$HOME/models/thinkingmachines/Inkling-2-Small" \
  --parity --bench --prefill --c4
```

---

## License

MIT — see [LICENSE](LICENSE).
