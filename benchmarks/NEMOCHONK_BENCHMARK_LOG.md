# NemoChonk Optimization Benchmark Log (gfx1200, Windows HIP)

Hardware: AMD Radeon RX 9060 XT 16 GB (`gfx1200`), 31.1 GB RAM, Windows.
Model: `NemoChonk-Nano-95B-A7B-Preview-UD-Q2_K_XL.gguf` (38.3 GB).
Prompt: BOS (`1`) + first `1023` tokens of `benchmarks/prompts/prompt_tail_4096.txt` encoded with NemoChonk's `tekken-num3` tokenizer (`1024` tokens total), `--max-new 128` (greedy).

## Phase 1 - Round 1 (Baseline)

- **Date:** 2026-12-19T12:37:51+01:00
- **Git commit:** `904ad8940271ee48c8b6a4a89661599e52c63126` (`feature/gfx1200-optims`) — `[Engine] Merge PR #872 (NemoChonk support) with Windows HIP link and resize_card_cache fixes`
- **Engine:** `build-rocm-win/strata-poly.exe`
- **Args:** `--model "D:\40-49 Assets\44 AI Models\Mistral5\NemoChonk-Nano-95B-A7B-Preview-UD-Q2_K_XL.gguf" --max-context 4096 --max-new 128 --threads 8`
- **Env overrides:** *(none — stock defaults)*
- **VRAM cache:** `3393 / 14336` routed experts (`7.6 GiB`), effective reserve `1067 MiB`
- **RAM hot budget:** `10227 MiB` for `24.4 GiB` outside VRAM (`14.0 GiB` free RAM at load)
- **Load time:** `14.4 s` (`43.03 s` total wall)

| Context | Prompt Tokens | Prefill (tok/s) | vs Base | Decode (tok/s) | vs Base | VRAM Expert Hit | CPU Expert (ms/tok) | Router Wait (ms/tok) | Swaps | Output Hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1k | 1,024 | **50.4** | base | **20.82** | base | 95.4% | 0.0 | 0.0 | 1,657 | `1a3c9f54ffbf694e` |

## Phase 1 - Round 2 (1k Settings Sweep, WIP)

Includes uncommitted parallel pinned staging copy in `nemochonk.hpp` / `nemochonk.cpp` (sorted `copy_list` + 2x4-slot pinned host bounce buffer, `STRATA_NEMO_COPY_OPT=1` default). Every run produced identical output hash `1a3c9f54ffbf694e`.

| Variant | Prefill (tok/s) | vs Base | Decode (tok/s) | vs Base | VRAM Experts | VRAM Hit | Swaps | Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `STRATA_NEMO_STREAM=0` (no GPU prompt stream) | 37.2 | -26.2% | 17.52 | -15.9% | 3,704 (8.3 GiB) | 33.8% | 1,617 | 51.92 |
| Pinned parallel copy (default, 4 thr) | 59.2 | +17.5% | 20.62 | -1.0% | 3,470 (7.8 GiB) | 95.4% | 1,664 | 40.38 |
| + `STRATA_NEMO_COPY_THREADS=8` | 59.4 | +17.9% | 21.24 | +2.0% | 3,467 (7.8 GiB) | 95.4% | 1,665 | 40.15 |
| + `STRATA_NEMO_STREAM_MIN_USES=4` | 71.8 | +42.5% | 20.49 | -1.6% | 3,468 (7.8 GiB) | 97.5% | 1,656 | 37.46 |
| + `STRATA_NEMO_STREAM_MIN_USES=1` | 71.7 | +42.3% | 21.38 | +2.7% | 3,468 (7.8 GiB) | 98.1% | 1,662 | 37.00 |
| + `MIN_USES=4`, `STRATA_COLD_POOL=1` | 71.0 | +40.9% | **21.98** | **+5.6%** | 3,468 (7.8 GiB) | 97.5% | 1,656 | 36.92 |
| + `MIN_USES=4`, `MARGIN=384`, `--vram-reserve-mib 256` | 103.5 | +105.4% | 19.62 | -5.8% | 4,071 (9.1 GiB) | 97.6% | 1,620 | 34.07 |
| + `MIN_USES=4`, `COLD_POOL=1`, `MARGIN=384`, `--vram-reserve-mib 384` | 105.9 | +110.1% | 21.88 | +5.1% | 4,021 (9.0 GiB) | 97.6% | 1,602 | 32.88 |
| + `--vram-pool`, `STRATA_POLY_FOLLOW_EVERY=32` | 105.8 | +109.9% | 18.74 | -10.0% | 3,870 (8.7 GiB) | 93.3% | 192 | 35.34 |
| + `--expert-swaps 128` | 106.3 | +110.9% | 20.58 | -1.2% | 4,041 (9.1 GiB) | 97.6% | 1,601 | 33.52 |
| + `STAGE_MB=256` (smaller ring, +110 experts) | **107.2** | **+112.7%** | 21.20 | +1.8% | **4,131 (9.3 GiB)** | 96.9% | 1,603 | 33.11 |
| + `--ram-experts-mib -1` (no hot RAM cap) | 104.3 | +106.9% | 10.21 | -51.0% | 4,114 (9.2 GiB) | 96.9% | 1,595 | 40.96 |

## Phase 1 - Round 2 (Basis Sweep: 1k / 4k / 8k / 16k / 32k)

- **Date:** 2026-12-19T12:57:26+01:00
- **Git commit:** `47076d26f3eae805e1acc2cf1856abadc13ba333` (`feature/gfx1200-optims`) — `[Engine] nemochonk: sort streamed expert copies and double-buffer via pinned parallel staging`
- **Engine:** `build-rocm-win/strata-poly.exe`
- **Args:** `--model "D:\40-49 Assets\44 AI Models\Mistral5\NemoChonk-Nano-95B-A7B-Preview-UD-Q2_K_XL.gguf" --max-context 16384 (20480 for 16k, 36864 for 32k) --max-new 128 --threads 8 --vram-reserve-mib 384`
- **Env overrides (sweet spot):** `STRATA_NEMO_STREAM_MIN_USES=4, STRATA_COLD_POOL=1, STRATA_WDDM_MARGIN_MIB=384` (`STRATA_NEMO_COPY_OPT=1` default)
- **Prompts:** BOS (`1`) + first `N-1` tokens of `prompt_tail_4096.txt` (1k), `prompt_tail_8192.txt` (4k), `prompt_tail_16384.txt` (8k), `prompt_tail_32768.txt` (16k), `prompt_tail_65536.txt` (32k), greedy `--max-new 128`

| Context | Prompt Tokens | Prefill (tok/s) | vs R1 (1k) | Decode (tok/s) | vs R1 (1k) | VRAM Experts | VRAM Hit | Swaps | Load (s) | Wall (s) | Output Hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1k | 1,024 | **102.8** | +104.0% | **20.88** | +0.3% | 3,703 (8.3 GiB) | 97.5% | 1,625 | 15.2 | 33.17 | `1a3c9f54ffbf694e` |
| 4k | 4,096 | **224.4** | — | **20.25** | — | 3,638 (8.2 GiB) | 98.8% | 1,801 | 15.1 | 41.66 | `25281ec353c91fe8` |
| 8k | 8,192 | **284.9** | — | **17.48** | — | 3,879 (8.7 GiB) | 99.1% | 1,736 | 15.2 | 53.68 | `b8df2beb3dca9586` |
| 16k | 16,384 | **327.6** | — | **18.81** | — | 3,852 (8.6 GiB) | 99.3% | 1,742 | 15.7 | 74.76 | `facfce7cb8891d8f` |
| 32k | 32,768 | **366.3** | — | **14.53** | — | 3,864 (8.7 GiB) | 99.4% | 1,633 | 16.3 | 116.97 | `278f3f44a72d4291` |

*(8k triggered 2 live VRAM pressure guard shrinks: `arena 8640 → 8384 MiB`; 16k triggered 3: `arena 8512 → 8320 MiB`; 32k triggered 3: `arena 8000 → 7296 MiB`.)*

## Phase 1 - Round 3 (Lossless Milestone Sweep: 1k / 4k / 8k / 16k / 32k)

- **Date:** 2026-12-19T13:04:23+01:00
- **Git commit:** `fc3725cb0621ca3dfb253ff470e435a20ce48447` (`feature/gfx1200-optims`) — `[Engine] nemochonk: D2D prompt expert promotion, ReadFile staging, Wave32 Q6_K batched decode, and pre-mixer prefill overlap`
- **Engine:** `build-rocm-win/strata-poly.exe`
- **Changes (100% lossless, bit-exact across all 5 lengths):**
  1. **D2D prompt expert promotion (`STRATA_NEMO_PROMOTE=1`):** promotes hottest streamed experts in `gqa_stage_` directly into coldest resident `L.slot` entries of the same layer via stream-ordered `cudaMemcpyDeviceToDevice` (~8 µs/expert, 0 PCIe/disk I/O), cutting decode swaps by 73–80%.
  2. **Hot-RAM + Win32 `ReadFile` staging (`STRATA_NEMO_READFILE=1`):** `copy_thr` checks `pool_has()` first, then reads cold misses via `read_file()` directly into the pinned host bounce buffer instead of 4 KB mmap faults.
  3. **RDNA3/4 Wave32 DPP + `sudot4` multi-matrix `Q6_K` decode (`STRATA_NEMO_Q6K_MANY=1`):** fuses `Q6_K` projections and `Q8_0` projections by type across all 40 layers (unlocking `store_f16_3_decode` on all 8 attention layers).
  4. **Pre-mixer prefill overlap + pinned `h_prompt_log_`:** queues prompt router + `latent_down` + pinned D2H copies before GDP/attention in `layer_head()`.
- **Args:** `--model "D:\40-49 Assets\44 AI Models\Mistral5\NemoChonk-Nano-95B-A7B-Preview-UD-Q2_K_XL.gguf" --max-context 16384 (20480 for 16k, 36864 for 32k) --max-new 128 --threads 8 --vram-reserve-mib 384 --prompt-batch 2048`
- **Env overrides:** `STRATA_NEMO_STREAM_MIN_USES=4, STRATA_COLD_POOL=1, STRATA_WDDM_MARGIN_MIB=384` (all new Round 3 optimizations ON by default)

| Context | Prompt Tokens | Prefill (tok/s) | vs R2 | Decode (tok/s) | vs R2 | VRAM Experts | VRAM Hit | Swaps | vs R2 Swaps | Wall (s) | Output Hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1k | 1,024 | 57.6 | *(cold OS cache)* | **22.02** | **+5.5%** | 3,948 (8.9 GiB) | 98.5% | **387** | -76.2% | 43.30 | `1a3c9f54ffbf694e` |
| 4k | 4,096 | 196.3 | *(+32.8% vs R3 base)* | **21.90** | **+8.1%** | 3,948 (8.9 GiB) | 99.3% | **385** | -78.6% | 46.85 | `25281ec353c91fe8` |
| 8k | 8,192 | 239.8 | -15.8% | **23.98** | **+37.2%** | 3,948 (8.9 GiB) | 99.4% | **450** | -74.1% | 59.55 | `b8df2beb3dca9586` |
| 16k | 16,384 | **334.7** | **+2.2%** | **21.33** | **+13.4%** | 3,948 (8.9 GiB) | 99.5% | **479** | -72.5% | 75.67 | `facfce7cb8891d8f` |
| 32k | 32,768 | **433.8** | **+18.4%** | **16.95** | **+16.7%** | 3,947 (8.9 GiB) | 99.6% | **321** | -80.3% | 103.61 | `278f3f44a72d4291` |

*(Every single output hash from 1k to 32k is bit-identical to Round 2. Peak single-point 1k decode observed with `--prompt-batch 1024`: `23.00 tok/s`, and 8k decode with `STRATA_NEMO_STAGE_MB=256`: `24.41 tok/s`.)*

---

## Phase 1 — Round 4 (Lossless Prefill I/O, Decode ReadFile & Scratch Aliasing)

- **Branch / Base:** `feature/gfx1200-optims` (on top of `fab099b34`, pending commit)
- **Code changes (`engine/src/poly/nemochonk.{hpp,cpp}` only — 0-byte diff on upstream Strata core):**
  1. **Low-address victim preference in `STRATA_NEMO_PROMOTE`:** promoted hot experts land at the front of `arena_` so they survive `shrink_cache()` tail evictions.
  2. **Earlier `copy_thr` launch:** starts streaming cold misses immediately once `copy_list` is built, overlapping I/O with route grouping, chunk building, descriptor upload, and resident GPU launches.
  3. **Lock-free `pool_has(il, e)` fast-path** in decode `dec_cpu_` and prefill `prompt_ce_`.
  4. **Mixer scratch aliasing (`STRATA_NEMO_SCRATCH_UNION=1`):** aliases mutually exclusive GDP (`gdp_*`) and Attention (`q_, k_, v_, att_, idx_*, sel_, att_part_, score_`) scratch buffers and aliases `gdp_o_/gdp_out_` with dead `gdp_q_/gdp_k_/gdp_v_` (+50 initial VRAM experts: `3,954 → 4,004`, `9.0 GiB`).
  5. **Persistent 8-thread `CopyPool` + 16-slot pinned bounce ring (`STRATA_NEMO_COPY_THREADS=8`, `STRATA_NEMO_HSTAGE_SLOTS=16`) + `STRATA_NEMO_STREAM_COLD=1`:** eliminates thousands of per-batch `CreateThread`/`CreateFileA`/`CloseHandle` syscalls inside `read_file()`'s thread-local handle cache and absorbs cold non-`pool_has` low-use experts into spare `gqa_stage_` slots instead of stalling `cpu_experts` on 4 KiB Windows mmap faults.
  6. **Decode cold-miss `read_file()` staging (`STRATA_NEMO_DECODE_READFILE=1`):** reads cold decode misses (`!pool_has`) sequentially via `read_file()` into the idle pinned `gqa_h_stage_` bounce buffer (parallelized via `CopyPool` when >1 miss), eliminating 4 KiB mmap stalls during decode.
  7. **Single-matrix `Q6_K` decode routing (`STRATA_NEMO_Q6K_SINGLE=1`):** routes `B.wo`, `L.sh_up`, `L.sh_down`, `B.ffn_up`, `B.ffn_down` through `decode_q6k_many` (neutral on 8k: `29.34` vs `29.33 tok/s`).
- **Back-to-back A/B verifications (4k, `--prompt-batch 2048`, Brave closed, `other programs hold 1,062 MiB`, `4,004` cached experts):**
  - Prefill I/O (`STREAM_COLD=1, COPY_THREADS=8, HSTAGE_SLOTS=16` vs `0 / 4 / 8`): **`375.4` vs `217.0 tok/s`** (**+73.0%**).
  - Decode `read_file` (`STRATA_NEMO_DECODE_READFILE=1` vs `0`): **`24.70` vs `20.19 tok/s`** (**+22.3%**).
- **Clean 1k–32k Milestone Sweep** (`--prompt-batch 2048 --vram-reserve-mib 384`, `STRATA_NEMO_STREAM_MIN_USES=4 STRATA_COLD_POOL=1 STRATA_WDDM_MARGIN_MIB=384`, Brave closed, `other programs hold 1,062 MiB`, `4,004` initial cached experts / `9.0 GiB`):

| Context | Prefill (tok/s) | Decode (tok/s) | VRAM Hit | Swaps | Wall (s) | R4 vs R2 (Pref / Dec) | R4 vs R3 (Pref / Dec) | Output Hash |
|---|---|---|---|---|---|---|---|---|
| **1,024** | **197.3** | **31.21** | 99.4% | 346 | 29.05 | +91.9% / +49.5% | +242.5% / +41.7% | `1a3c9f54ffbf694e` |
| **4,096** | **526.3** | **25.21** | 99.7% | 361 | 32.85 | +134.5% / +24.5% | +168.1% / +15.1% | `25281ec353c91fe8` |
| **8,192** | **566.3** | **29.38** | 99.8% | 445 | 38.60 | +98.8% / +68.1% | +136.2% / +22.5% | `b8df2beb3dca9586` |
| **16,384** | **635.2** | **23.41** | 99.9% | 452 | 50.77 | +93.9% / +24.5% | +89.8% / +9.8% | `facfce7cb8891d8f` |
| **32,768** | **637.7** | **20.23** | 99.8% | 313 | 77.24 | +74.1% / +39.2% | +47.0% / +19.4% | `278f3f44a72d4291` |

*(All 5 output hashes from 1k to 32k are 100% bit-exact lossless matches against Round 1/2/3.)*

### Round 4 Follow-up — Short-Turn Fast Path (`n >= 2`)

- **Problem:** Interactive `opencode` follow-up turns adding `16–20` tokens fell through `n >= 64` to the unoptimized fallback loop (`3.1 tok/s` / `6.5 s` for 20 tokens).
- **Fix (`engine/src/poly/nemochonk.cpp`):** Added `nemo_prompt_min_n()` (`STRATA_NEMO_PROMPT_MIN_N`, default `2`), lowering the fast GPU/CopyPool/`read_file` path from `n >= 64` to `n >= 2` (and parallel routing from `n >= 64` to `n >= 16`).
- **20-token A/B** (`--max-context 16384 --prompt-batch 1024 --max-new 32 --threads 8 --vram-reserve-mib 384`, `STRATA_NEMO_STREAM_MIN_USES=4 STRATA_COLD_POOL=1 STRATA_WDDM_MARGIN_MIB=128`):
  - `STRATA_NEMO_PROMPT_MIN_N=64` (old): **`1.8 tok/s`** prefill, **`13.36 tok/s`** decode, `57.5%` VRAM hit, `756` swaps, hash `92b8d260c3523340`
  - `STRATA_NEMO_PROMPT_MIN_N=2` (new): **`27.0 tok/s`** prefill (**15.0×**), **`22.52 tok/s`** decode (**+68.6%**), `94.5%` VRAM hit, `274` swaps (**-63.8%**), hash `92b8d260c3523340` (bit-exact)

---

## Phase 1 — Round 5 (Lossless `--lookup 3` Speculative Decoding with GDP Rollback)

- **Branch / Base:** `feature/gfx1200-optims` (on top of `6be9ef020`, pending commit)
- **Code changes (`engine/src/poly/nemochonk.cpp` only — 0-byte diff on upstream Strata core):**
  1. **Opt-in `--window 2..4`:** replaces hardcoded `opt_.window = 1` with `STRATA_NEMO_LOOKUP=1` / explicit `--window N` (capped at 4; default path stays `window = 1` with 0 snapshot VRAM).
  2. **Alias-safe two-pass GDP state snapshotting in `Nemochonk::gdp_layer()`:** when `n > 1 && snap_bits_ != 0 && snap_at_ != nullptr`, runs `gdp_conv3_silu_decode` token-by-token (saving `conv_state` snapshots) followed by `l2_norm_rows`, then `gdp_recurrence` token-by-token (saving `gdp_state` snapshots) so `gdp_q_/gdp_k_/gdp_v_` are dead before `gdp_o_` is written.
  3. **`recent_` tracking in `Nemochonk::moe_ffn()`** during `windowed_` MoE verify steps so async swap ranking stays warm.
- **Verification & Measurements:**
  - **4k standard benchmark** (`--prompt-batch 1024 --window 4 --lookup 3`, `STRATA_WDDM_MARGIN_MIB=128`, `4,209` cached experts / `9.4 GiB`):
    - Prefill: **`331.7 tok/s`** | Decode: **`110.91 tok/s`** (**4.4×** vs R4 `25.21 tok/s`) | Acceptance: **`117 of 117`** guessed tokens right | Swaps: **`4`** (vs `361`) | Wall: **`26.82 s`** | Output hash: **`25281ec353c91fe8`** (bit-exact vs R2/R3/R4).
  - **C# code refactoring A/B** (`193` prompt tokens, `192` generated, `--prompt-batch 1024 --vram-reserve-mib 256`):
    - `--window 1`: `15.11 tok/s` (`91.9%` VRAM hit, `1,579` swaps)
    - `--window 4 --lookup 3`: **`16.58 tok/s`** (**+9.7%**, `95.8%` VRAM hit, **`63 of 121`** guessed tokens right / 52% acceptance, first `171/192` tokens bit-identical through repeated GDP rollbacks; single FP32-GEMM vs Q8_1-MMVQ tie-break at token `171`).
  - **Opt-in standalone MTP (`--draft-model`) support** (`blk.40` single-stream sparse-attention + latent-MoE in `nemochonk.{hpp,cpp}`):
    - Pure MTP (`--lookup 0`) on C# refactor (`193` prompt, `192` gen): **`18.76 tok/s`** (+24.2% vs `--window 1`), **`133/165` (`80.6%`)** accepted, bit-exact hash `26fd02868a0441e6`.
    - Left opt-in (disabled in 16 GB live profile because `blk.40` + 512 extra experts consumed ~760 main-trunk VRAM slots under tight 16 GB WDDM budget).
  - **Cold prefill overflow `read_file()` batching (`STRATA_NEMO_PREFILL_READFILE=1`, default `1`):**
    - Splits `prompt_ce_` into hot RAM (`pool_has`, overlapped with `copy_thr`) and cold disk overflow experts read via `CopyPool` + `read_file()` in 16-slot `gqa_h_stage_` batches (zero 4 KiB Windows mmap faults).
    - Realistic C# code-review benchmark (`290` prompt, `256` gen, `--max-context 65536 --prompt-batch 1024 --ram-experts-mib 2048`): **`6.7–7.7 tok/s` → `27.9–30.7 tok/s`** (**4.0–4.2× faster cold prefill**, wall `76.76 s → 47.09 s`); live `opencode` cold 268-token turn dropped from **`40.7 s` (`6.5 tok/s`) → `9.1 s` (`29.4 tok/s`)** (**4.5× faster**).
  - **RDNA4 `gfx1200` 16-lane LDS `Q6_K` decode kernel (`STRATA_NEMO_Q6K_V2=1`, default `1`):**
    - `decode_q6k_many_v2_kernel` in `nemochonk_kernels.cu`: 16 lanes/row (2 rows/wave32, 8 rows/block), LDS-cached `Q8_1` input `x`, zero redundant `ql`/`qh` loads, 4-step DPP reduction.
    - `STRATA_NEMO_PROFILE=1`: `gdp_proj` `0.3239 → 0.3139 ms/layer` (-3.1%), 100% bit-exact on deterministic 1k (`EXACT_MATCH: True`).
  - **Direct decode promotion (`STRATA_NEMO_DECODE_PROMOTE=1`, default `1`):**
    - Stream-ordered H2D promotion straight from pinned `gqa_h_stage_` into cold `L.slot` entries (up to 2/layer/token, preferring lowest arena address) after `STRATA_NEMO_DECODE_READFILE=1`.
    - Realistic C# code-review A/B (`290` prompt, `256` gen, non-MTP live profile, `4.5–4.7 GiB` held by other programs):
      - `DECODE_PROMOTE=0`: `26.5 tok/s` prefill, **`10.00 tok/s`** decode, `81.8%` VRAM hit, `2,323` async swaps, `54.75 s` wall.
      - `DECODE_PROMOTE=1`: `28.7 tok/s` prefill, **`15.22 tok/s`** decode (**+52.2%**), **`90.5%`** VRAM hit (+8.7 pts), **`876`** async swaps (**-62.3%**), **`44.73 s`** wall (-10.0 s).

---

## Round 6 — GPU Kernel Bandwidth Attack (`IQ3_XXS`/`IQ3_S`/`IQ2_S` Slots + Fused `gdp_proj` & `Q6_K`)

**Goal:** Attack the two largest GPU decode bottlenecks (`gdp_proj` ~12 ms/tok and `gpu_launch` MoE routed experts ~10.5 ms/tok) with custom RDNA4 `gfx1200` Wave32 DPP + LDS kernels, strictly lossless (bit-exact or 1-ULP FP32 reduction order).

### Changes (`engine/src/poly/nemochonk_kernels.{hpp,cu}`, `engine/src/poly/nemochonk.cpp`, 0-byte diff on upstream Strata core)
1. **RDNA4 Wave32 DPP + LDS routed-expert slots (`STRATA_NEMO_IQ3_SLOTS=1`, default `1`):**
   - `decode_iq3_up_slots_kernel<18|21>` (`n_in=768`, 8 lanes/row = 4 rows/wave32, 16 rows/block = 100% wave utilization, LDS `iq3xxs_grid`/`iq3s_grid` + `ksigns_iq2xs` + `sx[24]`, 3-step DPP + `sudot4`) — covers **100%** of `ffn_up_exps` (24 `IQ3_XXS` + 4 `IQ3_S`).
   - `decode_iq3_down_slots_kernel<18|21>` + `decode_iq2s_down_slots_kernel` (`n_in=4096`, 32 lanes/row, 4 rows/block, LDS grid + `sx[128]`, 5-step DPP + `sudot4`) — covers **82%** of `ffn_down_exps` (12 `IQ3_S` + 8 `IQ2_S` + 3 `IQ3_XXS`).
2. **Fused mixed-quant `gdp_proj` / `attn_proj` + optimized `Q6_K` (`STRATA_NEMO_MIXED_MANY=1`, default `1`):**
   - `decode_mixed_many_kernel`: executes `Q6_K` (14), `Q5_K` (13), `Q8_0` (8), and `BF16` (30) in **1 kernel launch per layer** (eliminating ~96–110 launches/token across 32 GDP + 8 Attention layers).
   - Optimized `Q6_K` inner loop (`nemo_q6k_row_acc`): single 64-bit `scales` load (4 byte loads → 1) + factored `d` out of the 4 FMAs + alignment-safe `nemo_ld32u`/`nemo_ld64u`.

### Measured Results (`gfx1200` RX 9060 XT 16 GB, `NemoChonk-Nano-95B-A7B-Preview-UD-Q2_K_XL.gguf`)
- **GPU-synced profile (`STRATA_NEMO_PROFILE=1 --no-graphs`, `tokens_1024.txt`, `--window 1 --max-new 32`):**
  - Baseline (`IQ3_SLOTS=0`, old `Q6K_V2`, `MIXED_MANY=0`): `gpu_launch = 10.49 ms/tok` (`0.2622 ms/layer`), `gdp_proj = 11.95 ms/tok`, hash `37724c24d3ad1c15`.
  - + `IQ3_XXS`/`IQ3_S`: `gpu_launch = 8.68 ms/tok` (**-1.81 ms/tok**), hash `37724c24d3ad1c15` (100% bit-exact).
  - + `IQ2_S`: `gpu_launch = 8.04 ms/tok` (**-2.45 ms/tok, -23.4%**), hash `37724c24d3ad1c15` (100% bit-exact).
  - + `MIXED_MANY=1` + optimized `Q6_K`: `gpu_launch = 7.91 ms/tok`, `gdp_proj = 11.74 ms/tok`, `layer_host = 50.58 ms/tok` (down from `52.57 ms/tok`), hash `37724c24d3ad1c15` (100% bit-exact).
- **Unprofiled `--window 1` decode (`tokens_1024.txt`, `max-new 64`, `98.5%` VRAM hit):**
  - Baseline (`IQ3=0, MIXED=0`): **`24.22 tok/s`** (`41.29 ms/tok`)
  - `IQ3=1, MIXED=0` (+ optimized `Q6_K`): **`26.87 tok/s`** (`37.22 ms/tok`, **+10.9%**, hash `eb9ed4019583d2f3`)
  - `IQ3=1, MIXED=1`: **`27.91 tok/s`** (`35.83 ms/tok`, **+15.2%, -5.46 ms/tok**, hash `eb9ed4019583d2f3` — 100% bit-exact)
- **Realistic C# code-review/refactor A/B (`tokens_realistic.txt`, `290` prompt, `256` gen, non-MTP 64k `--window 4 --lookup 3` live profile, `~1.5 GiB` held by other programs):**
  - R5 baseline (`IQ3=0, MIXED=0`): `31.1 tok/s` prefill, **`11.69 tok/s`** decode (`89.1%` VRAM hit, `649` swaps, `16/58` lookup, `51.90 s` wall).
  - R6 kernels (`IQ3=1, MIXED=1`): `31.7 tok/s` prefill, **`13.50 tok/s`** decode (**+15.5%**, `88.9%` VRAM hit, `570` swaps, `8/24` lookup, `48.38 s` wall).
  - Determinism/parity on `tokens_realistic.txt` (`--window 1`): `IQ3=1, MIXED=0` is **100% token-identical** to baseline; `MIXED=1` matches 11/11 tokens (`## Step 1: Identify the Bugs\n### `) then takes a valid near-tie heading (`Step 1.1` vs `Thread-Safety`) from 16-lane vs 32-lane FP32 reduction order.

---

## Round 7 (Part 1) — High-Priority HIP Stream, DSA Indexer Short-Circuit & CPU `relu²` Fast Path

**Goal:** Quick, lossless wins inspired by `ouroborosofficial/nemochonk-engine` (#3, #4, #5), strictly inside `engine/src/poly/` (0-byte diff on upstream Strata core).

### Changes
1. **#3 High-priority non-blocking HIP compute stream (`engine/src/poly/engine.cpp`, `STRATA_HIP_HIGH_PRIO_STREAM=1`, default `1`):** creates `st_` with `hipStreamCreateWithPriority(&st, hipStreamNonBlocking, hi)` when the device exposes a priority range; leaves `swap_st_` and `gqa_copy_st_` at default priority so bulk H2D expert DMA does not preempt compute.
2. **#4 Exact DSA indexer short-circuit (`engine/src/poly/nemochonk.cpp`, `STRATA_NEMO_DSA_SHORT=1`, default `1`):** when `pos + n <= idx_top_k_` (`dense == n`), skips `idx_q_norm`, `B.idx_q_b`, and `B.idx_proj` (dropping `attn_proj` from 5 → 4 matrices at `n == 1`) while still computing & storing `B.idx_keys` for future tokens `>= idx_top_k_`. For partial chunks (`0 < dense < n`), computes indexer queries/weights only for the tail `n - dense` rows.
3. **#5 CPU `relu²` `s <= 0` fast path (`engine/src/poly/cpu_experts.cpp`):** hoists `inv_limit = 1.f / limit` and skips `std::tanh()` whenever `s <= 0.f` in `ungated_sqrelu`.

### Measured Results (`gfx1200` RX 9060 XT 16 GB, `NemoChonk-Nano-95B-A7B-Preview-UD-Q2_K_XL.gguf`)
- **1k deterministic parity + speed A/B (`tokens_1024.txt`, `--max-context 4096 --window 1 --max-new 64 --vram-reserve-mib 256`):**
  - `OFF` (`hi_prio=0, dsa_short=0`): `128.7 tok/s` prefill, **`28.60 tok/s`** decode, `30.19 s` wall, `98.5%` VRAM hit, hash `eb9ed4019583d2f3`.
  - `ON` (`hi_prio=1, dsa_short=1`): **`140.3 tok/s`** prefill (**+9.0%**), `28.48 tok/s` decode (-0.4%), `29.31 s` wall, `98.6%` VRAM hit, hash `eb9ed4019583d2f3` (**EXACT MATCH**).
- **Realistic C# 64k `--window 4 --lookup 3` (`tokens_realistic.txt`, 290 prompt, 256 gen, non-MTP):**
  - `--vram-reserve-mib 256` (WDDM pressure guard thrashed `ON` 4× down to `8704 MiB` vs `8896 MiB`):
    - `OFF`: `31.8 tok/s` prefill, `13.25 tok/s` decode (`89.3%` hit, `769` swaps, `17/44` lookup, `47.92 s` wall).
    - `ON`:  `32.1 tok/s` prefill, `12.75 tok/s` decode (`87.9%` hit, `601` swaps, `8/23` lookup, `48.72 s` wall).
  - `--vram-reserve-mib 1024` (both settled cleanly at `arena=9152 MiB`, 2 guard steps):
    - `OFF`: `32.4 tok/s` prefill, `12.69 tok/s` decode (`88.4%` hit, `625` swaps, `6/23` lookup, `48.67 s` wall).
    - `ON`:  `32.4 tok/s` prefill, **`13.59 tok/s`** decode (**+7.1%**, `90.1%` hit, `605` swaps, `22/74` lookup, `47.23 s` wall).

---

## Round 7 (Part 2) — Capped MTP VRAM Slots + Confidence Floor & Grouped `n=2..4` `IQ3`/`IQ2_S` Verify

**Goal:** Implement ideas #1 and #2 from `ouroborosofficial/nemochonk-engine` strictly inside `engine/src/poly/` (0-byte diff on upstream Strata core).

### Changes
1. **#1 Capped MTP VRAM slots (`STRATA_MTP_VRAM_SLOTS`) & confidence floor (`STRATA_MTP_MIN_CONF`):**
   - `engine/src/poly/engine.cpp`: in `fill_expert_cache()` and `grow_cache()`, caps the number of VRAM expert slots assigned to the draft layer (`il == n_layer_` when `draft_` is true) at `STRATA_MTP_VRAM_SLOTS` (default `-1` = uncapped).
   - `engine/src/poly/main.cpp`: stops extending the MTP draft chain early when top-1 draft probability drops below `STRATA_MTP_MIN_CONF` (default `0.0f` = disabled) in both CLI and server solo draft loops.
2. **#2 Grouped `n=2..4` RDNA4 `IQ3_XXS`/`IQ3_S`/`IQ2_S` verify kernels (`STRATA_NEMO_IQ3_GROUPED=1`, default `1`):**
   - `engine/src/poly/nemochonk_kernels.{hpp,cu}`: added `decode_iq3_up_grouped_kernel<18|21>` (`n_in=768`, 8 lanes/row, 16 rows/block, LDS `sx[4][24]`) and `decode_iq3_down_grouped_kernel<18|21|22>` (`n_in=4096`, 32 lanes/row, 4 rows/block, LDS `sx[4][128]`), decoding each weight block once across up to 4 routes.
   - `engine/src/poly/nemochonk.cpp`: wired into `moe_ffn()` `launch_chunk()` when `n <= 4 && pc.max_rows <= 4` (quantizing `latent_in_` once to `Q8_1` across resident + streamed chunks).

### Smoke Results (Brave open — directional only, NOT clean final benchmarks)
`tokens_realistic.txt` (`290` prompt, `--window 4 --lookup 3 --vram-reserve-mib 1024 --ram-experts-mib 2048`):
- `IQ3_GROUPED=0` (no-MTP, 4k, 64 gen): `4,014` experts in VRAM (`9.0 GiB`), `31.2 tok/s` prefill, `11.24 tok/s` decode (`89.7%` hit, `451` swaps, `13/24` lookup, coherent).
- `IQ3_GROUPED=1` (no-MTP, 4k, 64 gen): `4,026` experts in VRAM (`9.0 GiB`), `32.0 tok/s` prefill, `10.79 tok/s` decode (`89.2%` hit, `269` swaps, `3/10` lookup, coherent).
- `MTP` + `STRATA_MTP_VRAM_SLOTS=64 STRATA_MTP_MIN_CONF=0.25` (64k, 128 gen): **`4,010` experts in VRAM (`9.0 GiB`)**, **`32.1 tok/s`** prefill, **`12.21 tok/s`** decode (`90.4%` hit, `1,689` swaps, **`64/127` / 50.4%** accepted, coherent).
- `MTP` + `STRATA_MTP_VRAM_SLOTS=0 STRATA_MTP_MIN_CONF=0.25` (64k, 128 gen): **`4,027` experts in VRAM (`9.0 GiB`)**, **`31.6 tok/s`** prefill, **`12.27 tok/s`** decode (`89.5%` hit, `1,614` swaps, **`56/90` / 62.2%** accepted, coherent).
- **Key finding:** capping MTP VRAM slots completely eliminated the prefill/slot regression (`4,010–4,027` main-trunk experts kept, `31.6–32.1 tok/s` cold prefill unchanged vs non-MTP), while the `1,614–1,689` swaps indicate the draft layer is churning the async `PROMOTE` swapper (good next check when benchmarking with Brave closed).

---

## Round 8 — `STRATA_MTP_VRAM_SLOTS=128`, 16 GiB RAM + `--expert-profile`, & `STRATA_NEMO_POOL_CACHE` A/B

- **`dispatch_pair` swap guard (`engine/src/poly/engine.cpp`):** blocks `blk.40` from swapping into VRAM when `STRATA_MTP_VRAM_SLOTS=0`, and restricts `blk.40` to swapping only within its own slots when `> 0`.
- **4-way decode diagnostic (`tokens_realistic.txt`, 64k, `16 GiB` RAM + warm `--expert-profile`, Brave open):**
  - No-MTP, `window=4 lookup=3`: `4,055` experts (`9.0 GiB`), `32.5 tok/s` prefill, `10.82 tok/s` decode (`92.0%` hit, `244` swaps, `4/17` lookup).
  - MTP `VRAM_SLOTS=0`: `3,959` experts (`8.8 GiB`), `20.3 tok/s` prefill, `8.15 tok/s` decode (`94.3%` hit, `1,595` swaps, `83/127` drafts).
  - MTP **`VRAM_SLOTS=128`**: `3,682` experts (`8.2 GiB`), `30.8 tok/s` prefill, **`12.14 tok/s`** decode (**+49% vs `slots=0`**, `92.9%` hit, `1,400` swaps, `49/90` drafts). Updated `nemochonk-gfx1200-Q2.json` to `STRATA_MTP_VRAM_SLOTS=128`.
- **Cold-miss RAM pool caching (`Engine::pool_cache_bytes` + `STRATA_NEMO_POOL_CACHE`, opt-in default `0`):**
  - A/B (`tokens_realistic.txt`, `MTP VRAM_SLOTS=128`, `16 GiB` RAM, warm profile):
    - `POOL_CACHE=0`: `32.7 tok/s` prefill, **`12.95 tok/s`** decode (`93.0%` hit, `1,402` swaps, `66/93` drafts, `46.08 s` wall).
    - `POOL_CACHE=1`: `31.2 tok/s` prefill, `10.70 tok/s` decode (**-17.4%**, `93.2%` hit, `1,718` swaps, `55/100` drafts, `48.55 s` wall).
  - Synchronous 2.3 MiB `std::memcpy` on the decode thread regressed decode; flipped default to `0` (opt-in only).

---

## Round 9 — RDNA4 `IQ2_XXS` (type 16) Routed-Expert Kernels (`decode_iq3_slots` + `decode_iq3_*_grouped`)

- **Model:** `NemoChonk-Nano-95B-A7B-Preview-IQ2_XXS.gguf` (`26.96 GiB`, `ffn_up_exps`: 28 × `IQ2_XXS`, `ffn_down_exps`: 26 × `IQ2_XXS` + 2 × `Q2_K`). Fits 100% in `8.6 GiB` VRAM + `14 GiB` RAM (**0 GiB on NVMe**).
- **Changes (`engine/src/poly/nemochonk_kernels.cu`, `engine/src/poly/nemochonk.cpp`, 0-byte diff on upstream Strata core):**
  - Added `TYPE == 16` (`IQ2_XXS`, 66 B/256 vals, LDS `iq2xxs_grid[256]` + `ksigns_iq2xs[128]`) to `decode_iq3_up_slots_kernel`, `decode_iq3_down_slots_kernel`, `decode_iq3_up_grouped_kernel`, and `decode_iq3_down_grouped_kernel`.
- **Measured Results (`tokens_realistic_inst.txt`, 64k, `ram=14336`, `reserve=512`, warm profile, Brave open):**
  - **GPU-synced `prof=1` (`--window 1 --max-new 32 --no-graphs`):**
    - `IQ2_XXS=0`: `gpu_launch = 8.98 ms/tok` (`0.2246 ms/layer`), `97.1 tok/s` prefill, `9.28 tok/s` decode, hash `1b041c9ca4a9fb2d`.
    - `IQ2_XXS=1`: **`gpu_launch = 7.13 ms/tok`** (`0.1782 ms/layer`, **-20.6% / -1.85 ms/tok**), **`101.9 tok/s`** prefill, **`9.94 tok/s`** decode (**+7.1%**), hash `1b041c9ca4a9fb2d` (**EXACT MATCH**).
  - **Unprofiled `--window 4 --lookup 3` (128 gen):**
    - `OFF`: `86.5 tok/s` prefill, `17.01 tok/s` decode (`98.1%` hit, `510` swaps, `25/54` lookup).
    - `ON`:  **`108.9 tok/s`** prefill (**+25.9%**), `16.89 tok/s` decode (`98.3%` hit, `425` swaps, `29/52` lookup).
  - **New bottleneck exposed:** `cpu_host` is **`15–57 ms/tok`** for only **~3.4 misses/tok (1.2%)** even though 100% of experts are sized for RAM.

---

## Round 10 — `STRATA_NEMO_DECODE_GPU_STREAM=1`: Eliminate Scalar-C CPU Misses (**2.1× Decode!**)

- **Root cause:** `IQ2_XXS` (and `IQ3_XXS`) only have **scalar C** CPU kernels (`dot_iq2_xxs_q8_K_generic` in `engine/src/quant/dot_generic.cpp`), so even 1–3 RAM misses/layer burned **`33.5 ms/tok`** on CPU (`layer_host = 75.3 ms/tok`).
- **Fix (`engine/src/poly/nemochonk.cpp`, `STRATA_NEMO_DECODE_GPU_STREAM=1`, default `1`, 0-byte diff on upstream Strata core):**
  - Stages `n == 1` decode misses from RAM (`pool_has` / `read_file`) into pinned `gqa_h_stage_` → DMA's into `gqa_stage_` on `st_` → runs them in the **exact same `decode_iq3_slots` RDNA4 Wave32 DPP launch** as resident VRAM experts.
  - Promotes up to 2 hot streamed experts directly into cold VRAM slots via fast D2D `cudaMemcpyAsync`.
- **Measured Results (`NemoChonk-Nano-95B-A7B-Preview-IQ2_XXS.gguf`, `tokens_realistic_inst.txt`, 64k, `ram=14336`, `reserve=512`, warm profile, Brave open):**
  - **`prof2 w=1` (32 gen):**
    - `STREAM=0`: `cpu_host = 33.54 ms/tok`, `event_wait = 40.41 ms/tok`, `layer_host = 75.27 ms/tok`, **`12.24 tok/s`**, hash `1b041c9ca4a9fb2d`.
    - `STREAM=1`: **`cpu_host = 0.00 ms/tok`**, **`event_wait = 19.52 ms/tok`**, **`layer_host = 33.80 ms/tok` (-55.1%)**, **`25.85 tok/s` (2.11×!)**, hash `1b041c9ca4a9fb2d` (**EXACT MATCH**).
  - **Unprofiled `w=4 --lookup 3` (128 gen):**
    - `STREAM=0`: **`16.27 tok/s`** (`520` swaps, `25/56` lookup).
    - `STREAM=1`: **`30.30 tok/s` (1.86×!)** (`161` swaps **-69%**, `16/24` lookup, coherent).
- **`UD-Q2_K_XL` validation (`tokens_realistic_inst.txt`, 64k, `ram=14336`, `reserve=512`, warm profile, Brave open):**
  - No-MTP, `STREAM=0`: `4,265` experts (`9.5 GiB`), `35.9 tok/s` prefill, `12.16 tok/s` decode (`93.9%` GPU, `652` swaps, `18/46` lookup).
  - No-MTP, **`STREAM=1`**: `4,260` experts (`9.5 GiB`), `34.2 tok/s` prefill, **`18.01 tok/s`** decode (**+48.1%**, `97.5%` GPU, `748` swaps, `26/47` lookup).
  - MTP `slots=128`, `STREAM=1`: `4,219` experts (`9.4 GiB`), `33.5 tok/s` prefill, `15.54 tok/s` decode (`96.9%` GPU, `1,396` swaps, `60/104` drafts).
  - + `eff_min_uses = 0` for `n <= 4` windowed verify GPU streaming: `4,258` experts (`9.5 GiB`), **`36.3 tok/s`** prefill, **`17.59 tok/s`** decode (`97.7%` GPU, `624` swaps, `16/40` lookup, coherent).
  - Updated `nemochonk-gfx1200-Q2.json` to No-MTP + `ram=14336` + `reserve=512`.
