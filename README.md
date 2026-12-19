<h1 align="center">PolyStrata — AMD RDNA 4 (<code>gfx1200</code>) Optimization Fork</h1>

<p align="center"><b>Branch <code>feature/gfx1200-optims</code></b> · Lossless HIP / ROCm optimizations for <code>strata-poly</code> on <b>AMD Radeon RX 9060 XT 16 GB (<code>gfx1200</code>)</b> running <b>Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS</b> up to 128k context</p>

<p align="center"><img src="benchmarks/bench_phase1_evolution.png" width="900" alt="PolyStrata Phase I Rounds 1-11 Decode and Prefill Evolution on RX 9060 XT 16GB (gfx1200)"></p>

## What this branch does

This branch optimizes `strata-poly` for **AMD RDNA 4 (`gfx1200`, 32 CUs, 320 GB/s GDDR6, 32 MB L3 Infinity Cache, wave32)** on Windows against a local ROCm / HIP stack, with two strict rules:
1. **Strictly lossless / non-quality-degrading:** every kernel change is verified for greedy token parity (0-ULP where applicable).
2. **Zero-byte diff on upstream Strata core:** all engine changes live under `engine/src/poly/` and `engine/cmake/strata_poly.cmake` so upstream merges stay clean.

### Measured Progress (`Phase I - Round 1` → `Round 11`)

Measured on **AMD Radeon RX 9060 XT 16 GB (`gfx1200`)** with **Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS** (`--kv q8_0 --max-context 131072 --vram-pool`, greedy, 128 generated tokens). Full per-round logs and parameters are tracked in [benchmarks/BENCHMARK_LOG.md](benchmarks/BENCHMARK_LOG.md) and [benchmarks/results.json](benchmarks/results.json).

| Context | R1 Baseline (`pp` / `tg`) | **R11 Current (`pp` / `tg`)** | VRAM Expert Hits | Gain vs R1 | `llama.cpp` R3 *(ref)* |
| --- | :---: | :---: | :---: | :---: | :---: |
| **4k** | 328.5 / 34.2 t/s | **1,342.3 / 89.3 t/s** | 96.1% | **4.09× pp / 2.61× tg** | ~1,202 / 46.7–55.8 t/s |
| **8k** | 367.0 / 38.9 t/s | **1,362.1 / 98.5 t/s** | 94.9% | **3.71× pp / 2.53× tg** | 1,308.7 / 57.1 t/s |
| **16k** | 401.1 / 33.9 t/s | **1,381.8 / 91.0 t/s** | 95.3% | **3.45× pp / 2.69× tg** | 1,365.4 / 60.4 t/s |
| **32k** | 439.1 / 31.5 t/s | **1,400.4 / 93.5 t/s** | 95.8% | **3.19× pp / 2.97× tg** | 1,367.4 / 47.7 t/s |
| **64k** | 491.3 / 39.1 t/s | **1,313.4 / 143.0 t/s** | 90.4% | **2.67× pp / 3.66× tg** | 571.2 / 15.7 t/s |
| **96k** | OOM | **1,286.6 / 70.7 t/s** | 90.3% | **Unlocked** | 367.4 / 39.5 t/s *(85k)* |

### Phase II — Tail-Aligned Evaluation (Draft-Luck Removed)

In Phase I, each context length sliced the corpus from the **start** (`prompt_{n}.txt`), so different lengths ended on different files and produced large speculative draft-acceptance swings (e.g. `98%` at `64k` vs `68%` at `96k`). **Phase II** removes this cross-length draft-luck bias by using **tail-aligned prompts** (`--prompt-mode tail`, slicing the **last** `N` tokens of the 96k corpus so every length `4k–96k` ends on the exact same 4k block + question) and tracking `ms/step` alongside `tok/s`.

<p align="center"><img src="benchmarks/bench_phase2_evolution.png" width="900" alt="PolyStrata Phase II Decode and Prefill Evolution on RX 9060 XT 16GB (gfx1200) — Tail-Aligned Prompts"></p>

| Context | Phase II - R1 (`pp` / `tg`) | `ms / step` | VRAM Hits | Drafts Accepted |
| --- | :---: | :---: | :---: | :---: |
| **4k** | 1,251.1 / **85.7 t/s** | 20.9 ms | 95.6% | 57 / 90 *(63%)* |
| **8k** | 1,421.9 / **103.5 t/s** | 22.7 ms | 95.2% | 74 / 104 *(71%)* |
| **16k** | 1,470.2 / **81.3 t/s** | 20.5 ms | 94.9% | 52 / 73 *(71%)* |
| **32k** | **1,505.2** / **80.4 t/s** | 21.9 ms | 93.6% | 56 / 84 *(67%)* |
| **64k** | 1,404.6 / **78.7 t/s** | 22.7 ms | 90.1% | 57 / 77 *(74%)* |
| **96k** | 1,361.7 / **76.6 t/s** | 25.9 ms | 88.2% | 64 / 92 *(70%)* |

### Key Optimizations Implemented (Phase I R1–R11 & Phase II R1)

- **RDNA 4 WMMA Fused GDN Prompt Recurrence (`phase1-round8`):** Native wave32 `v_wmma_f32_16x16x16_f16_w32_gfx12` chunk-16 GDN recurrence in [engine/src/poly/qwen4_gdn_prompt_hip.cu](engine/src/poly/qwen4_gdn_prompt_hip.cu) (`-33.8%` GDN prefill, 0 extra VRAM).
- **RDNA 4 WMMA Flash Attention (`phase1-round10`):** Zero-transpose `fattn_q8` / `fattn_f16` (`D = 256`, `G = 8 / 16`) in [engine/src/poly/fattn.cu](engine/src/poly/fattn.cu) using 16 KiB reused LDS and 0 bytes DRAM scratch (`dense_attn` **15.7× faster**, `477 ms → 30 ms`).
- **QSA Sparse Attention, Score & Top-K (`phase1-round9`, `phase1-round11`, `phase2-round1`):** Native `__builtin_amdgcn_fdot2` (`v_dot2_f32_f16`) + 4×-unrolled V-loop in `q4_qsa_attend_batch_kernel` (`-18.1%`), 512-thread per-warp-histogram + sparse-pass `q4_qsa_topk_coal_kernel` (`-19.7%` at 96k decode, bit-exact), and multi-row `q4_qsa_score_decode_kernel` (`-13.3%` at 96k decode, 0-ULP exact) in [engine/src/poly/qwen4.cu](engine/src/poly/qwen4.cu).
- **Fused GR `i8m` Quantization, Vectorization & Single-Launch `gr_up` (`phase1-round7`, `phase2-round1`):** Fused `q4_gr_norm_i8m`, `q4_gr_write_norm_i8m`, `q4_gr_split_silu_i8m`, `float4` loads/stores, 64-bit Q8_0 weight loads, and single-launch HIP `q4_gr_up_*_fast_kernel` (zero global `__threadfence()` / `q8_cnt` atomics) in [engine/src/poly/qwen4.cu](engine/src/poly/qwen4.cu).
- **Opt-in HIP Wave32 0-ULP Bit-Plane LM Head (`phase1-round10`):** Ported [engine/src/poly/qwen4_lm_head_sm120.cu](engine/src/poly/qwen4_lm_head_sm120.cu) + [engine/src/poly/qwen4_lm_head_sm120_test.cu](engine/src/poly/qwen4_lm_head_sm120_test.cu) to HIP (`STRATA_POLY_LM_HEAD_SM120=1`, **1.43×–3.19×** faster on Q6_K `[248320 × 2048]`, all 8/8 0-ULP parity suites passing; kept OFF by default on 16 GB cards to preserve MoE VRAM slots).
- **VRAM Pool & Runtime Profile (`phase1-round11`):** [qwen4-gfx1200.json](qwen4-gfx1200.json) enables `--vram-pool`, `--vram-reserve-mib 256`, `--ram-experts-mib -1`, `STRATA_WDDM_MARGIN_MIB=128`, `STRATA_POLY_MOE_FUSED=1`, `STRATA_POLY_FULL_GRAPH=1`, `STRATA_QWEN4_PLE_PREFETCH=1`, `STRATA_QWEN4_PLE_TRIM=1`, and `STRATA_POLY_FOLLOW_EVERY=32`, fitting **~9,860 / 10,496** routed experts in VRAM (`90–96%` runtime hits) and eliminating disk faults on cold experts.

## Quick Start (Reproduce on Windows ROCm)

### 1. Build `strata-poly.exe` for `gfx1200`

Requires Visual Studio 2022 Build Tools (`vcvars64.bat`), Ninja, CMake, and a Windows ROCm/HIP build (default path in [build-rocm.ps1](build-rocm.ps1): `D:\AMD\ROCM\build`, override with `-RocmRoot`).

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\build-rocm.ps1 -Targets strata-poly
```

### 2. Configure paths & start the server

Update the local paths (`exe`, `cwd`, `lib_dirs`, `model`, `tokenizer`) in [qwen4-gfx1200.json](qwen4-gfx1200.json), then launch:

```bat
run-qwen4-strata-poly.bat
```

This starts the local OpenAI/Anthropic-compatible API + Monitor at `http://127.0.0.1:9090` using `terminal\strata.py serve --profile qwen4-gfx1200.json`.

### 3. Profile Parameters Explained ([qwen4-gfx1200.json](qwen4-gfx1200.json))

**Engine CLI `args`:**

| Argument | Value | Purpose |
| --- | --- | --- |
| `--model` | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` | Path to shard 1 of the 2-shard GGUF (shard 2 holds the 26.8 GB PLE table). |
| `--max-context` | `131072` | Allocates KV cache up to 128k tokens (`q8_0` KV = 544 B/row across 10 attention layers). |
| `--kv` | `q8_0` | Quantized Q8_0 KV cache (lossless quality, enables RDNA4 WMMA `fattn_q8`). |
| `--threads` | `8` | CPU worker threads for cold MoE experts & routing. |
| `--vram-pool` | *(flag)* | Enables the unified VRAM pool allocator so 96k–128k fits without OOM. |
| `--vram-reserve-mib` | `256` | Keeps a 256 MiB headroom margin instead of the default 1,024 MiB, fitting ~1,100+ extra routed experts in VRAM. |
| `--ram-experts-mib` | `-1` | Pins/maps all remaining cold experts (~700 MiB) in system RAM so decode never faults from disk/file cache. |
| `--draft-vocab` | `65536` | Caps the self-draft vocabulary head to the top 65,536 tokens (faster drafting, zero extra VRAM). |
| `--lookup` | `3` | Enables 3-gram prompt/context lookup speculative drafting (100% lossless, verified by target model). |

**Environment variables (`env`):**

| Variable | Value | Purpose |
| --- | --- | --- |
| `STRATA_QWEN4_BELL` | `1` | Enables Qwen4 BELL self-speculative drafting (lossless target verification). |
| `STRATA_POLY_BELL_MULTI` | `1` | Multi-token BELL speculative verification. |
| `STRATA_POLY_FULL_GRAPH` | `1` | Captures and replays full decode steps as HIP Graphs (cuts CPU launch overhead). |
| `STRATA_QWEN4_PLE_PREFETCH` | `1` | Asynchronously prefetches PLE n-gram table rows on a side stream (`n >= 1`). |
| `STRATA_QWEN4_PLE_TRIM` | `1` | Trims unused PLE staging overhead. |
| `STRATA_POLY_MOE_FUSED` | `1` | Uses the 2-launch fused MoE grouped decode kernel (0-ULP exact). |
| `STRATA_POLY_FOLLOW_EVERY` | `32` | Rebalances hot decoded MoE experts into VRAM every 32 tokens (keeps 90–96% VRAM hit rate at 64k–96k). |
| `STRATA_WDDM_MARGIN_MIB` | `128` | Lowers the Windows WDDM safety margin from 1,024 MiB to 128 MiB so ~9,860 / 10,496 experts stay resident on a 16 GB card. |

*Optional / hardware-dependent toggles:*
- `STRATA_POLY_LM_HEAD_SM120=1`: Enables the HIP wave32 0-ULP 4-bit bit-plane LM head (`1.43×–3.19×` faster on Q6_K, uses `277.6 MiB` VRAM). **Recommended on 24–32 GB AMD cards**; leave OFF on 16 GB cards so those 278 MiB stay allocated to MoE experts.
- `STRATA_FATTN=0` / `STRATA_POLY_GDN_PROMPT=0`: Opt-out switches for the RDNA 4 WMMA Flash Attention and GDN prompt kernels (both auto-ON on `gfx12`).

### 4. Run Benchmarks & Regenerate the Chart

```powershell
# Run a 4k-96k sweep using qwen4-gfx1200.json
python benchmarks/run_bench.py --phase "Phase I - Custom" --lengths 4096 8192 16384 32768 65536 98304

# Regenerate benchmarks/bench_phase1_evolution.png
python benchmarks/plot_bench.py
```

---

<h2 align="center">Upstream PolyStrata README</h2>

**English** · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · [Español](README.es.md) · [Português](README.pt-BR.md) · [Türkçe](README.tr.md) · [한국어](README.ko.md) · [Magyar](README.hu.md)

<p align="center"><b>Run large AI models on your own PC</b><br>
Qwen3.8-Flash-Next, Hy4-Flash, GLM 5.3 Flash, DeepSeek V4 Flash, LFM2.5, Flint, Qwen3.6, Clover, Ornith 1.5, Gemma 4, Tiel Coder, MiniCPM-V and Kolibri 1 · free and open source</p>

<p align="center"><a href="https://github.com/simplexai-labs/linger"><img height="28" alt="Used by Linger" src="docs/media/used-by-linger.svg"></a></p>

<p align="center"><img src="docs/media/speed.svg" width="820" alt="Tokens per second while writing an answer: Qwen3.6-35B-A3B writes 106 on a laptop with an 8 GB card and 374 on an RTX 4090 D"></p>

<p align="center"><img src="docs/media/claude-code-demo.gif" width="820" alt="Claude Code in a terminal beside PolyStrata's API Monitor"><br>
<sub>Claude Code on Qwen3.6-35B-A3B UD-Q3_K_M, on the laptop with the 8 GB card, in real time: it adds a <code>--json</code> option to a small program, writes a test for it and runs the tests. The server had read Claude Code's system prompt when it started (<code>"warm_start": true</code>).</sub></p>

<p align="center"><img src="docs/media/linger-inkling-3d.gif" width="820" alt="Linger on PolyStrata writing a 3D village"><br>
<sub><a href="https://github.com/simplexai-labs/linger">Linger</a> on PolyStrata: Inkling 2 Mini UD-Q3_K_XL on the laptop with the 8 GB card, about 33 tokens/s, writes a low-poly village in one three.js file, and Linger opens it.</sub></p>

PolyStrata runs large AI models on a normal PC, models that usually need a server. They chat, write code and work
with your apps and coding agents. Nothing leaves your PC.

It runs fourteen models, on two engines:

- **[Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)** on an NVIDIA or AMD graphics card with
  12 GB or more, on Windows or Linux. It also reads pictures. Its engine is the Strata project's, unchanged.

The other thirteen run on an engine written for PolyStrata, with one NVIDIA card or [two](docs/MULTI_GPU.md#the-strata-poly-models): on Linux, and all but GLM 5.3 Flash and
DeepSeek V4 Flash on Windows too. They are experimental: they have run on one PC with a 32 GB card, nine of the smaller ones on a laptop
with an 8 GB card as well, and Groot on a PC with an 8 GB RTX 5060.

- **[GLM 5.3 Flash](docs/models/glm.md)**, the largest: a file of 79 to 114 GB, most of which stays in RAM.
- **[DeepSeek V4 Flash](docs/models/deepseek.md)**, a file of 91 GB, most of which stays in RAM too. Its memory of a
  conversation is small: a 128K context takes 0.7 GB more VRAM than 32K.
- **[LFM2.5-24B-A2B](docs/models/lfm25.md)** by Liquid AI, a file of 11 to 25 GB. Most of its layers have no attention, so a
  long conversation takes little VRAM: a 128K context takes 2 GB more than 32K. Its license allows commercial use
  only to companies with less than 10 million dollars of yearly revenue.
- **[Flint 40B-A2.5B](docs/models/flint.md)** by Recursive, made for coding agents: a file of 18 to 42 GB. Most of its layers
  look back only 513 tokens, so a long conversation takes little VRAM: a 128K context takes 2.6 GB more than 32K.
- **[Qwen3.6-35B-A3B](docs/models/qwen36.md)**, a file of 13 to 23 GB. It also reads pictures.
- **[Groot 19B-A3B 261023](docs/models/groot.md)**, experimental setup integration for three of Bartowski's quantizations,
  Q4_K_M, Q6_K and Q8_0 (12.5 to 20.2 GB), with MTP and an optional image projector. Q4_K_M text has run on an
  8 GB RTX 5060 and on an RTX 5090 under Linux; images, Q6_K and Q8_0 are still pending.
- **[Inkling 2 Mini](docs/models/inkling.md)** by Thinking Machines, experimental: a file of 9 to 18 GB. It has run
  on Linux with a 32 GB NVIDIA card and on Windows with an 8 GB laptop card. It reads pictures too, one request at a time.
- **[Clover-35B-A3B-Preview](docs/models/clover.md)** by DiffuSpace, Qwen3.6-35B-A3B trained further to also write a
  block of tokens at once: a file of 13 to 21 GB. It reads text only.
- **[Ornith 1.5](docs/models/ornith.md)**, which has Qwen3.6-35B-A3B's architecture and other weights: a file of 14 to 24 GB. It
  also reads pictures.
- **[Gemma 4 26B-A4B](docs/models/gemma4.md)**, a file of 11 to 17 GB. It also reads pictures.
- **[Tiel Coder 35B-A3B](docs/models/tiel.md)**, Ornith 1.5 quantized for coding agents by peculiar-ragdoll: a file of
  14 to 23 GB. It also reads pictures.
- **[MiniCPM-V 4.7 35B-A3B](docs/models/minicpmv.md)** by OpenBMB, which has Qwen3.6-35B-A3B's architecture and weights of its
  own, made to read pictures: a file of 16 to 29 GB.
- **[Kolibri 1](docs/models/kolibri.md)** by Aleph Alpha, which writes German as well as English: a file of 29 to 48 GB,
  most of which stays in RAM beside a small card.
- **[Hy4-Flash](https://github.com/Niko1221/Strata/releases/tag/v0.2.18)** by Tencent, 220B-A12B, on the Strata project's own engine (`strata-hy4`): a file of 130 to
  181 GB, from 64 GB of RAM with an 8 GB card. It also reads pictures.
- **[Qwen4-35B-A3B](docs/models/qwen4.md)** by Qwen, 35B-A3B (40 layers + PLE n-gram table), on `strata-poly` (`--family qwen4`, Windows/Linux CUDA & HIP, and macOS Apple Silicon Metal):
  24.5 to 62.3 GB across Unsloth's Dynamic GGUFs (16 to 48 GB RAM), with compact thinking, tool calling, vision, embedded MTP and DFlash2 (measured up to 305 tokens/s on RTX PRO 6000 Blackwell `UD-Q4_K_XL`, 314 tokens/s on RTX 4090 D `UD-IQ2_XS`, 72 tokens/s on RTX 5060 Laptop 8 GB, and 158 tokens/s on Apple M5 Ultra Metal; AMD HIP source-portable, hardware run pending).
  ISTA-DASLab's 2-3 bit GSQ-RCO builds of the same model are `--family qwen4-gsq` (IQ2_S, Q2_K_XL, IQ3_XXS, IQ3_S; their sizes are read from the pinned headers and not yet measured on our hardware).
  UkisAI's Swift fine-tune of the same model, in the same 2-3 bit builds, is `--family qwen4-gsq-swift` (IQ2_S, Q2_K_XL, IQ3_XXS, IQ3_S; their sizes are read from the pinned headers and not yet measured on our hardware).

The server can change between installed models while it runs ([how](docs/BACKENDS.md#changing-the-model)).

PolyStrata was created by [VecSzn](https://github.com/VecSzn).
PolyStrata is built on [Strata](https://github.com/Niko1221/Strata) by Niko1221.
Why it is a separate repo, AMD and smaller cards, fine-tunes and other questions: [FAQ](docs/FAQ.md).

## How fast is it?

A token is about ¾ of a word.

- **Writes answers:** how fast the reply appears in a short chat. 60 tokens per second is faster than you can read.
- **Reads your prompt:** how fast it takes in what you send (a document, code or a chat history).

The table gives the size the installer takes for each model, in tokens per second. Every size's numbers, the comparison with llama.cpp and how they were measured are on each model's page.

| Model | Laptop with an 8 GB card<br>writes / reads | RTX 4090 D<br>writes / reads | Every size |
| --- | ---: | ---: | --- |
| LFM2.5-24B-A2B | 86 / 4,035 | 365 / 16,669 | [LFM2.5](docs/models/lfm25.md) |
| Flint 40B-A2.5B | 64 / 2,643 | 166 / 6,301 | [Flint](docs/models/flint.md) |
| Qwen3.6-35B-A3B | 106 / 2,483 | 374 / 10,672 | [Qwen3.6](docs/models/qwen36.md) |
| Clover-35B-A3B-Preview | 83 / 2,242 | 250 / 9,891 | [Clover](docs/models/clover.md) |
| Ornith 1.5 | 87 / 2,362 | 273 / 10,038 | [Ornith](docs/models/ornith.md) |
| Gemma 4 26B-A4B | 92 / 2,187 | 281 / 7,575 | [Gemma 4](docs/models/gemma4.md) |
| Tiel Coder 35B-A3B | 89 / 2,517 | 311 / 10,774 | [Tiel Coder](docs/models/tiel.md) |
| MiniCPM-V 4.7 35B-A3B | 79 / 2,263 | 263 / 10,121 | [MiniCPM-V](docs/models/minicpmv.md) |
| Kolibri 1 | 66 / 851 | 157 / 3,276 | [Kolibri 1](docs/models/kolibri.md) |
| GLM 5.3 Flash | does not run: needs a 32 GB card | does not run: needs 68 GB of RAM | [GLM](docs/models/glm.md) |
| DeepSeek V4 Flash | does not run: needs a 32 GB card | does not run: needs 80 GB of RAM | [DeepSeek](docs/models/deepseek.md) |
| Inkling 2 Mini | 53 / 892 | 221 / 3,106 | [Inkling 2 Mini](docs/models/inkling.md) |
| Groot 19B-A3B 261023 | 97 / 2,785 | 330 / 10,919 | [Groot](docs/models/groot.md) |
| Hy4-Flash | does not run: needs 64 GB of RAM | does not run: needs 64 GB of RAM | [Hy4-Flash](https://github.com/Niko1221/Strata/releases/tag/v0.2.18) |

Laptop: RTX 4070 Laptop (8 GB), Core i7-14700HX, 32 GB RAM. Workstation: RTX 4090 D (24 GB), Xeon Gold 6330, 62 GB RAM. Flint is UD-Q3_K_XL on the laptop, the size the installer takes with 32 GB of RAM, and UD-Q4_K_XL on the workstation. Kolibri 1 is Q2_K on both.

Qwen3.8-Flash-Next and Hy4-Flash run on the Strata project's engines and were measured by that project. Qwen3.8-Flash-Next on a PC with an RTX 5070 (12 GB) and 64 GB of RAM: IQ2_XS writes at 79 and reads a 32K prompt at 2,090 ([every size](docs/models/qwen38.md)). Hy4-Flash on an RTX 5090: 90 to 111, and a 128K prompt read at 1,694 ([its release](https://github.com/Niko1221/Strata/releases/tag/v0.2.18)).

The thirteen models of PolyStrata's own engine were measured with its benchmark, which you can run on your PC:
`python polystrata.py benchmark --model <name> --prompt-tokens 24000`
([what it sends and prints](docs/BACKENDS.md#benchmark)).
What others measured on their own cards, and how to compare with llama.cpp on yours:
[community results](docs/COMMUNITY_BENCHMARKS.md#the-models-polystrata-adds).
On the laptop PolyStrata read prompts 2.7 to 3.5 times as fast as llama.cpp b11540 and wrote 1.5 to 1.8 times
as fast, with Qwen3.6 and with Tiel Coder ([the two runs](docs/COMMUNITY_BENCHMARKS.md#comparing-with-llamacpp)).

## How much RAM it keeps

Since 0.1.45-poly.7 the engine of the thirteen models keeps less of your RAM: it no longer holds the parts of the
model file that are already on the graphics card. On the laptop, Qwen3.6-35B-A3B after a 32,000-token prompt held
17.9 GiB with 0.1.45-poly.6 and holds 13.1 GiB now, and writes as fast. Under Linux it went from 17.8 to 12.6 GiB.

To hold less, add `"--ram-experts-mib", "6144"` to the `"args"` list of `strata-<model>.json`
([where](docs/INSTALL.md#where-things-are-stored)) and restart. The engine then holds that many MiB of RAM for the
experts that stay outside VRAM, while it answers too, and says so when it starts. The others stay in the system's
file cache, where your other programs can take that memory, and are read from it when a token needs them. Where the
experts fit in the RAM that is free it is off by default, because it writes slower, and we are still working on
that; where they do not, the engine turns it on by itself (below). On the laptop (RTX 4070 Laptop 8 GB, 32 GB of
RAM, Windows 11), Qwen3.6-35B-A3B UD-Q3_K_M:

| | default | `--ram-experts-mib 6144` |
| --- | ---: | ---: |
| RAM the engine holds after it loads | 11.7 GiB | **6.5 GiB** |
| at most while it writes: short chat / after a 32K prompt | 14.3 / 14.0 GiB | **6.7 / 7.3 GiB** |
| between requests | 12.8 GiB | **7.1 GiB** |
| Writes, tokens/s: the first short chat | 71.6 | 69.4 (3% slower) |
| after the 32K prompt | 65.4 | 63.7 (3% slower) |
| a short chat after that | 84.2 | 72.9 (13% slower) |
| a long answer (1,024 tokens of a short chat) | 90.6 | 78.3 (14% slower) |

Other programs held part of the card's VRAM in this run, so both columns write slower than with the card free. In
two other runs it wrote 6 to 8% slower after the 32K prompt and 8 to 10% slower in the chat after it. Under Linux
(an RTX PRO 6000 held to about 8 GB) it held 7.0 to 7.7 GiB instead of 12.3 to 14.3 and wrote 7 to 14% slower. With
the expert cache held still, as a release is checked, the answers are the same token for token.

When the experts outside VRAM do not fit in the RAM that is free, the engine now holds the ones used most in a
budget of that RAM less 4 GiB, and reads the others from the SSD when a token needs them; it says so when it starts.
Before, it mapped them all and the system read them back a page fault at a time. A container's memory limit counts
too. Measured under Linux on an RTX PRO 6000 held to about 8 GB, with the engine held to 12 GB and to 10 GB of RAM,
what a 16 GB PC has left for it, and the model file out of the file cache at each start: Qwen3.6-35B-A3B
UD-Q3_K_M, tokens/s in the first short chat, after a 24,000-token prompt and in a short chat after that.

| RAM for the engine | every expert mapped (before) | the budget it takes now |
| --- | ---: | ---: |
| 12 GB | 51 / 75-78 / 94-98 | **57-60 / 77-85 / 131-139** |
| 10 GB | 39 / 48 / 69 | **51 / 64 / 92** |

With no limit the same machine writes 63 / 169 / 203. It was not measured on Windows, where the same code runs.
`"--ram-experts-mib", "-1"` keeps every expert mapped as before.

The other way round, `"--lock-experts"` keeps the experts outside VRAM in RAM, so the system cannot give their
memory to other programs and have the engine read them from the SSD again later. On one NVIDIA card the engine
copies them into pinned memory at the load, which the system does not page out and `ulimit -l` does not limit, and
an expert that leaves VRAM later is copied in from the model file between requests. Where it makes no such copy (an
AMD card, a Mac, layers split over cards, too little free RAM) it locks the model file's pages instead; under Linux
that stops at `ulimit -l`, and the engine's start line gives the limit and how to raise it.

The engine also needs 350 to 400 MiB less VRAM for reading prompts: the expert cache takes it (Qwen3.6 keeps 2,712
experts in VRAM instead of 2,444), or `--vram-reserve-mib` leaves it to other programs.
How it works and how it was measured: [docs/BACKENDS.md](docs/BACKENDS.md#less-of-the-pcs-ram-and-vram).

## What you need

| Model | Graphics card | RAM (the installer's size) | Disk | System |
| --- | --- | --- | --- | --- |
| [Qwen3.8-Flash-Next](docs/models/qwen38.md) | NVIDIA RTX 20 to 50 series, or AMD RX 6800 / 6900, RX 7700 XT / 7800 XT / 7900 XT / XTX, RX 9060 XT / 9070 / 9070 XT, Radeon AI PRO R9700; 12 GB or more | 32 GB or more; 64 GB runs every size | about 80 GB | Windows, Linux |
| [GLM 5.3 Flash](docs/models/glm.md) | NVIDIA RTX 20 series or newer; only run on a 32 GB card | 96 GB beside a 32 GB card | 79 to 114 GB, on an SSD | Linux |
| [DeepSeek V4 Flash](docs/models/deepseek.md) | same as above | 72 GB beside a 32 GB card | 91 GB, on an SSD | Linux |
| [LFM2.5-24B-A2B](docs/models/lfm25.md) | NVIDIA RTX 20 series or newer, 8 GB or more | about 20 GB beside an 8 GB card | 11 to 25 GB | Windows, Linux, Mac (beta) |
| [Flint 40B-A2.5B](docs/models/flint.md) | same as above | about 22 GB beside an 8 GB card | 18 to 42 GB | Windows, Linux |
| [Qwen3.6-35B-A3B](docs/models/qwen36.md) | same as above; AMD as a beta | about 21 GB beside an 8 GB card | 13 to 23 GB | Windows, Linux, Mac (beta) |
| [Clover-35B-A3B-Preview](docs/models/clover.md) | NVIDIA RTX 20 series or newer, 8 GB or more | about 20 GB beside an 8 GB card | 13 to 21 GB | Windows, Linux |
| [Ornith 1.5](docs/models/ornith.md) | same as above; AMD as a beta | about 22 GB beside an 8 GB card | 14 to 24 GB | Windows, Linux |
| [Gemma 4 26B-A4B](docs/models/gemma4.md) | same as above; AMD as a beta | about 18 GB beside an 8 GB card | 11 to 17 GB | Windows, Linux |
| [Tiel Coder 35B-A3B](docs/models/tiel.md) | same as above; AMD as a beta | about 21 GB beside an 8 GB card | 14 to 23 GB | Windows, Linux |
| [MiniCPM-V 4.7 35B-A3B](docs/models/minicpmv.md) | same as above; AMD as a beta | about 25 GB beside an 8 GB card | 16 to 29 GB | Windows, Linux |
| [Kolibri 1](docs/models/kolibri.md) | NVIDIA RTX 20 series or newer, 8 GB or more | about 33 GB beside an 8 GB card | 29 to 48 GB | Windows, Linux |
| [Groot 19B-A3B 261023](docs/models/groot.md) (experimental) | shared CUDA/HIP backends; Q4_K_M text run on an 8 GB RTX 5060 (measured peak 7.05 GiB VRAM, 21.8 GiB RAM) | about 17 GB beside an 8 GB card for Q4_K_M, setup's fit estimate | 12.5 to 20.2 GB; images add 0.9 GB | Windows, Linux; images, Q6_K and Q8_0 untested |
| [Inkling 2 Mini](docs/models/inkling.md) (experimental) | NVIDIA, 8 GB or more; it has run on an RTX 4090 D and on an RTX 4070 Laptop (8 GB, UD-Q3_K_XL) | about 21 GB beside an 8 GB card for UD-Q4_K_XL, setup's estimate | 9 to 18 GB | Windows, Linux, Mac (beta) |
| [Hy4-Flash](https://github.com/Niko1221/Strata/releases/tag/v0.2.18) (the Strata project's engine) | NVIDIA V100 to RTX 50, 8 GB or more; AMD RX 6000 to 9000 and Strix Halo; Intel Arc | 64 GB or more for SQ-64, 96 GB for SQ-96, 128 GB for SQ-128 | 130 to 181 GB, on an SSD | Windows, Linux, Mac |

RAM is the installer's estimate; a larger card needs less. The installer sets up everything else: on Windows it downloads the engine ready-made, and compiles it on your PC only on a processor without AVX2, for PolyStrata's own models on an AMD card, or when your copy's engine is newer than the latest release, offering to install the tools. Two or three cards can share a model ([multi-GPU](docs/MULTI_GPU.md)). Older graphics cards, Intel Arc, Apple Silicon Macs (Qwen3.8-Flash-Next, and Qwen3.6, LFM2.5 and Inkling 2 Mini as a beta), Strix Halo and older processors without AVX2: [the full list](docs/INSTALL.md#what-you-need). Each model's card, RAM and sizes in detail are on its page.

What Qwen3.6, Clover, Ornith 1.5, Gemma 4, Tiel Coder and MiniCPM-V each need and how it was checked: [docs/BACKENDS.md](docs/BACKENDS.md#install).

## Install

### Let your AI set it up

Do you use an AI coding assistant (Claude Code, Cursor, Codex, GitHub Copilot, ...)? Paste this into it:

```text
Set up PolyStrata on this PC for me: https://github.com/simplexai-labs/PolyStrata - follow docs/AI_SETUP.md in that repository.
```

It checks your graphics card, RAM and disk and picks the model that fits. Then it installs and starts it and tells
you how to connect your apps. AI tools can also install, start and stop PolyStrata through its
[MCP server](docs/MCP_SERVER.md).

### Or do it yourself

[Download PolyStrata](https://github.com/simplexai-labs/PolyStrata/archive/refs/heads/main.zip) and unzip it (or `git clone` it).
**Windows:** double-click **`START-HERE.bat`**. **Linux:** run **`./setup.sh`** in the PolyStrata folder.

**Mac (Apple Silicon, M1 to M5, macOS 15 or newer):** install Apple's Command Line Tools once
(`xcode-select --install` in Terminal; Xcode itself is not needed). Then open Terminal in the PolyStrata folder and run
**`./setup.sh`**. It builds the Mac engine on your Mac (about 7 minutes), asks the same questions, downloads the model
and starts it. Next time, `./setup.sh` starts it right away. Which size fits your Mac and how fast it is:
[docs/MAC.md](docs/MAC.md). By default it sets up Qwen3.8-Flash-Next. `./setup.sh --family qwen36` or `--family lfm25`
sets up Qwen3.6 or LFM2.5 instead, on strata-poly's Metal engine, as a beta: on an M5 Ultra, Qwen3.6 UD-Q2_K_XL wrote
134 tokens/s in a short chat and read a 3,768-token prompt at 2,978 tokens/s. `--family inkling` sets up Inkling 2
Mini the same way: on the M5 Ultra, UD-Q3_K_XL wrote 105 tokens/s in a short chat, read a 32,768-token prompt at 2,442
tokens/s and wrote 107 tokens/s after it; it reads pictures on the CPU. Setup also offers GLM, DeepSeek, Ornith, Gemma
4, Tiel Coder and MiniCPM-V on a Mac, but they have not been run there with their real weights. Kolibri, Flint and
Clover need an NVIDIA or AMD card.

The installer finds your card and sets up the right engine for it. It asks you a few questions:

- which model and which size,
- how much context (how much text the model keeps in mind),
- whether it should read pictures (GLM 5.3 Flash, DeepSeek V4 Flash, LFM2.5, Flint, Clover and Kolibri 1 read none).

Press Enter each time for the recommended answer. Then it downloads the model (about 70 GB for Qwen3.8-Flash-Next,
79 to 114 GB for GLM 5.3 Flash, 91 GB for DeepSeek V4 Flash, 29 to 48 GB for Kolibri 1, 11 to 42 GB for the other eight) and starts it. If the download stops, run it again:
it continues where it left off. When the model is ready, its API is at `http://127.0.0.1:8080/v1`.
If you want an app to chat with it, we recommend [Linger](https://github.com/simplexai-labs/linger). Any app that
speaks the OpenAI or Anthropic API works too.

All fourteen are in the installer's list of models. `./setup.sh --family glm`, `deepseek`, `lfm25`, `flint`, `qwen36`, `clover`, `ornith`,
`gemma4`, `tiel`, `minicpmv`, `kolibri`, `groot` or `inkling` goes straight to one ([what it asks and writes](docs/GLM.md#install)).

> **While the model starts, your PC can be slow or stop responding for 1-3 minutes** (longest the first time).
> PolyStrata loads 35-55 GB into your RAM and locks part of it for the graphics card. This is normal. Wait, and don't
> close the window. The window shows what PolyStrata is doing.

**Next time**, run `START-HERE.bat` (or `./setup.sh`) again. It starts right away and downloads nothing twice. Close
its window to stop the model. `UPDATE.bat` (`./setup.sh --update`) updates PolyStrata without starting it.
Coming from 0.1.45-poly.10 or older: setup's files moved into `terminal/` ([what to change](docs/INSTALL.md#coming-from-0145-poly10-or-older)).
Updating, several cards, where the files go and every option: [docs/INSTALL.md](docs/INSTALL.md).

**Is it fast on your PC?** Run `tools/BENCH.bat` (`tools/bench.sh`): about 5-10 minutes, it measures chat, 4K/16K prompts and an agent-style session with your own settings and writes a report to share ([how](docs/COMMUNITY_BENCHMARKS.md#run-the-benchmark)).

## Which model should I pick?

The same model comes in several sizes, compressed more or less: smaller sizes are faster and need less RAM, larger ones are closer to the original. The installer takes one for your RAM and card when you press Enter; for another size add `--model <size>` when you install.

| Model | The installer takes | With less RAM | By name |
| --- | --- | --- | --- |
| [Qwen3.8-Flash-Next](docs/models/qwen38.md) | 32 GB of RAM: Coder; 48 to 64 GB: IQ2_XS; 96 GB or more: IQ3_S |  | Q2_0, IQ3_XXS, Unsloth's 4- to 8-bit files |
| [GLM 5.3 Flash](docs/models/glm.md) | 3.0BIT | UD-IQ2_XXS, then REAP50-Q3_K_M |  |
| [DeepSeek V4 Flash](docs/models/deepseek.md) | UD-IQ2_XXS (the only size) |  |  |
| [LFM2.5-24B-A2B](docs/models/lfm25.md) | UD-Q4_K_XL | UD-Q3_K_XL | QAD-Q4_0, UD-Q6_K_XL, Q8_0 |
| [Flint 40B-A2.5B](docs/models/flint.md) | UD-Q4_K_XL from about 40 GB of RAM | UD-Q3_K_XL | UD-Q6_K_XL, Q8_0 |
| [Qwen3.6-35B-A3B](docs/models/qwen36.md) | UD-Q3_K_M | UD-Q2_K_XL | UD-Q4_K_M |
| [Clover-35B-A3B-Preview](docs/models/clover.md) | Q3_K_M | APEX-I-NANOPLUS | Q4_K_M |
| [Ornith 1.5](docs/models/ornith.md) | APEX-I-COMPACT | APEX-I-MINI | APEX-I-QUALITY |
| [Gemma 4 26B-A4B](docs/models/gemma4.md) | UD-Q3_K_M | UD-Q2_K_XL | UD-Q4_K_M, QAT-UD-Q4_K_XL |
| [Tiel Coder 35B-A3B](docs/models/tiel.md) | UD-Q3_K_XL | UD-IQ3_XXS | UD-Q4_K_XL |
| [MiniCPM-V 4.7 35B-A3B](docs/models/minicpmv.md) | Q4_K_M | mix_q3gud_im | Q6_K |
| [Kolibri 1](docs/models/kolibri.md) | Q4_K_M from about 48 GB of RAM | Q2_K | Q3_K_M |
| [Groot 19B-A3B 261023](docs/models/groot.md) | Q4_K_M | — | Q6_K, Q8_0 |
| [Inkling 2 Mini](docs/models/inkling.md) | UD-Q4_K_XL | UD-Q3_K_XL | UD-Q2_K_XL |
| [Hy4-Flash](https://github.com/Niko1221/Strata/releases/tag/v0.2.18) | SQ-64 from 64 GB of RAM, SQ-96 from 96 GB, SQ-128 from 128 GB |  |  |

What each size is, its download, the RAM it needs beside other cards and how close it comes to the largest: each model's page, linked from the table under "How fast is it?".

## Using it

All fourteen models are used the same way, through the same API.

<p align="center"><a href="https://github.com/simplexai-labs/linger"><img src="docs/media/linger-desktop.jpg" width="900" alt="Linger on a Mac: a chat room where agents report their work, beside the Chrome windows they work in"></a><br>
<sub><a href="https://github.com/simplexai-labs/linger">Linger</a>: several agents share one computer and the browser you are already signed in to. A picture from the Linger project.</sub></p>

- **As your personal agent:** we recommend [Linger](https://github.com/simplexai-labs/linger). Download it for Mac
  (Apple silicon), Windows or Linux from [its latest release](https://github.com/simplexai-labs/linger/releases/latest).
- **In a terminal:** `python polystrata.py --model <name>` in the PolyStrata folder chats with an installed model, and
  `--list-models` lists them ([more](docs/INSTALL.md#the-terminal)).
- **In the browser:** `http://127.0.0.1:8080` has a live **Monitor** of the model and your GPU/CPU/RAM,
  **Requests**, which opens the [API request monitor](docs/DETAILS.md#api-request-monitor) in a tab of its own once it is
  turned on, and **About** with the settings and addresses. With more than one model installed, the list at the top
  switches between them.
- **Your apps and coding agents:** add an "OpenAI-compatible" provider with the base URL
  **`http://127.0.0.1:8080/v1`**. Any API key and any model name work.
  - Apps that use Anthropic's API: `http://127.0.0.1:8080/v1/messages` (Claude Code:
    `ANTHROPIC_BASE_URL=http://127.0.0.1:8080`, and `"anthropic_thinking": "on_request"` in `strata-<model>.json`
    ([why](docs/FAQ.md#can-i-use-it-with-claude-code-codex-or-other-apps))).
  - Codex CLI and other apps that use the OpenAI Responses API: `/v1/responses`
    ([setup](docs/DETAILS.md#the-responses-api-and-codex-cli)).
- **Thinking:** choose **off, low, medium or high** in your app's "reasoning effort" setting. Off is the
  fastest. High is best for hard questions.
- **From your phone or another PC:** `START-HERE.bat --setup --host 0.0.0.0 --api-key <secret>`. Always set a key.

Where they differ:

| | Qwen3.8-Flash-Next | GLM 5.3 Flash | DeepSeek V4 Flash | LFM2.5-24B-A2B | Flint 40B-A2.5B | Kolibri 1 | Qwen3.6-35B-A3B, Clover-35B-A3B-Preview, Ornith 1.5, Gemma 4 26B-A4B, Tiel Coder 35B-A3B, MiniCPM-V 4.7 35B-A3B |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Pictures** | Say yes to "Images?" in setup. Then attach pictures in your app. With less than 24 GB of graphics memory the picture encoder runs on the processor, on NVIDIA and AMD alike. | Not yet. | It reads text only. | It reads text only. | It reads text only. | It reads text only. | Say yes to "Images?" in setup, then as with Qwen3.8-Flash-Next. On a card with less than 16 GB the picture encoder runs on the processor, and a picture takes a few seconds. Clover reads text only. |
| **Several requests** | One at a time by default, the others wait. `"parallel": 2` answers several at once ([BATCHING.md](docs/BATCHING.md)); on a 12 GB card each answer gets slower. | One at a time, the others wait. | One at a time, the others wait. | One at a time, the others wait. | One at a time, the others wait. | One at a time, the others wait. | One at a time, the others wait. |
| **Several conversations** | Several are kept in RAM by default, room permitting, so follow-up messages and agents that take turns start in seconds ([details](docs/DETAILS.md#conversation-cache)). | The last one is kept. Setup asks whether to keep several in RAM, so that an agent and its subagents take turns without their prompts being read again ([how](docs/GLM.md#several-conversations-at-once)). | As GLM 5.3 Flash. | As GLM 5.3 Flash. | As GLM 5.3 Flash. | As GLM 5.3 Flash. | As GLM 5.3 Flash. |
| **Long prompts** | The first message of a chat is read in full, about 1 minute per 30,000 tokens. | The first message is read in full, about 40 seconds per 30,000 tokens. | The first message is read in full, about 29 seconds per 30,000 tokens. | The first message is read in full: 30,000 tokens take 1.3 to 1.5 seconds on the workstation and 8 to 10 seconds on the 8 GB laptop. | The first message is read in full: 30,000 tokens take about 2.3 seconds on the workstation and 15 to 22 seconds on the 8 GB laptop. | The first message is read in full: 30,000 tokens take about 6 seconds on the workstation with Q2_K and about 40 seconds on the 8 GB laptop. | The first message is read in full: 30,000 tokens take 4 to 5 seconds on the workstation and 14 to 27 seconds on the 8 GB laptop. |

More: [where things are stored](docs/INSTALL.md#where-things-are-stored), [the API](docs/DETAILS.md#using-it).

### Optional: more speed on one card when the whole model fits in RAM

Two opt-in settings (by RubenTorney, #1904 and #1905). They help when you run one graphics card and your RAM holds
every expert (PolyStrata's arena mode, for example Q2_0 or IQ3_XXS on a 64 GB PC). Open your config,
`strata-<model>.json` in the `terminal` folder of PolyStrata ([where](docs/INSTALL.md#where-things-are-stored)), and add:

- **Faster decode:** `"--adapt-async", "1"` to the `"args"` list. The expert cache then updates on a helper thread
  instead of pausing the answer. Measured on an RTX 5070 (Windows, Q2_0): +4-5% decode, +7-10% on code and long
  documents. Answers can differ slightly from the default (they stay the same from run to run).
- **Faster prompt reading on Windows:** `"STRATA_PIN_BY_NEED": "1"` in the `"env"` block. Windows can lock only about
  half the RAM for the graphics card; this locks the experts the card actually needs first. Measured on the RTX 5070:
  +4.4% prompt reading.

```json
"args": [ ..., "--adapt-async", "1" ],
"env": { "STRATA_PIN_BY_NEED": "1" }
```

Restart PolyStrata (`START-HERE.bat` or `./setup.sh`) after the change. To undo, remove the two entries.

## Something went wrong?

- **My PC froze the first time PolyStrata started.** This is normal while it loads the model. Wait, and don't close the
  window. Still frozen after 10 minutes? Restart the PC, close other programs and try again, or pick a smaller size.
- **It stopped while downloading or installing.** Run `START-HERE.bat` (or `./setup.sh`) again. It continues where
  it stopped.
- **It's very slow and the disk light keeps blinking, or it says "the engine stopped unexpectedly".** Your PC does
  not have enough free RAM. Close other programs (browsers use a lot), or pick a smaller size (Q2_0 or IQ2_XS).
- **It says port 8080 is already in use.** PolyStrata is already running. Look for its window.

More problems and their fixes: [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md). Still stuck? Open an
[issue](https://github.com/simplexai-labs/PolyStrata/issues) and attach `strata-<model>.log` from the `terminal` folder. Found a
security problem? Report it privately: [SECURITY.md](SECURITY.md).

## How does it work?

Models like these usually run on servers with hundreds of gigabytes of graphics memory. Your graphics card has
8-32 GB. PolyStrata makes the model fit by **sharing the work across your whole PC**. Think of a kitchen: the things
you use all the time stay on the counter, and the rest waits in the pantry.

Each model's diagram and how it works: [docs/HOW_IT_WORKS_MODELS.md](docs/HOW_IT_WORKS_MODELS.md).

## Built on PolyStrata

<p align="center"><a href="https://github.com/simplexai-labs/linger"><img src="https://raw.githubusercontent.com/simplexai-labs/linger/main/assets/linger-story.webp" width="820" alt="Linger in 28 seconds: a laptop opens, sets up a local model and connects apps. Mail, chats and meetings become shared memory. One request assembles an agent team; an agent uses the browser and waits for approval before sending an email. A timely reminder leads to a calendar booking, then the laptop closes."></a><br>
<sub>Linger in 28 seconds: it sets up a local model, connects your apps, turns mail and meetings into memory, and asks before it sends an email.</sub></p>

**[Linger](https://github.com/simplexai-labs/linger)** is an open-source personal agent that runs fully on your PC,
with its local models on PolyStrata. It finds what you need across your apps, remembers what matters and gets
things done while you are away. [Docs](https://docs.heylinger.com/) · [GitHub](https://github.com/simplexai-labs/linger)

Built something on PolyStrata? Open an [issue](https://github.com/simplexai-labs/PolyStrata/issues) and we will add it here.

## Credits and license

Qwen3.8-Flash-Next is by the [Qwen team](https://huggingface.co/Qwen/Qwen3.8-Flash-Next). It was compressed by
[ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF), UkisAI (Swift 1.5) and Unsloth.
GLM 5.3 Flash runs from the files of
[neuralll](https://huggingface.co/neuralll/GLM-5.3-Flash-GSQ-RCO-3.0bit-Q4Kattn-GGUF), Unsloth and patrickbdevaney.
Qwen3.6-35B-A3B is by the Qwen team, Gemma 4 by Google and DeepSeek V4 Flash by DeepSeek, all three in
[Unsloth](https://huggingface.co/unsloth)'s quantization. LFM2.5-24B-A2B is by
[Liquid AI](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B), in Unsloth's quantization and in Liquid AI's own
QAD-Q4_0. Flint 40B-A2.5B is by [Recursive](https://huggingface.co/RecursiveSI/flint), in Unsloth's quantization.
Inkling 2 Mini is by [Thinking Machines](https://huggingface.co/thinkingmachines/Inkling-2-Mini), in Unsloth's
quantization. Groot 19B-A3B 261023 is by GrootTeam, in [bartowski](https://huggingface.co/bartowski/GrootTeam_Groot-19B-A3B-261023-GGUF)'s quantization.
Kolibri 1 is by [Aleph Alpha](https://huggingface.co/Aleph-Alpha/Kolibri-1), in
[Hob-forge](https://huggingface.co/Hob-forge/Kolibri-1-GGUF)'s GGUF conversion.
Clover-35B-A3B-Preview is by [DiffuSpace](https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview), in
[maternion](https://huggingface.co/maternion/Clover-35B-A3B-Preview-GGUF)'s quantization and IsValorum's APEX.
Ornith 1.5 is by ornith-ai, in
[mudler](https://huggingface.co/mudler/Ornith-1.5-35B-A3B-APEX-MTP-GGUF)'s APEX quantization. Tiel Coder 35B-A3B is Ornith 1.5 in
[peculiar-ragdoll](https://huggingface.co/peculiar-ragdoll/Tiel-Coder-35B-A3B-GGUF-MTP)'s quantization;
[u/Sensitive_Song4219](https://www.reddit.com/r/LocalLLM/comments/1x22inc/comment/pf3r111/) found that it runs on PolyStrata.
MiniCPM-V 4.7 35B-A3B is by [OpenBMB](https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B-gguf), in their own
quantization; [iMilnb](https://github.com/iMilnb) brought it to PolyStrata.
PolyStrata is built on
[Strata](https://github.com/Niko1221/Strata) by Niko1221 and its contributors, and uses parts of
[llama.cpp / ggml](https://github.com/ggml-org/llama.cpp). All credits:
[docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md#credits). PolyStrata is open source under the [MIT License](LICENSE). A few
parts and every model have their own licenses ([which ones](docs/HOW_IT_WORKS.md#license)).
