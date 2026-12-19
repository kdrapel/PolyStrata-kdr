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
