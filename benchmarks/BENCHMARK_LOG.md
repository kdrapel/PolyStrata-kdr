# PolyStrata RX 9060 XT (gfx1200) Optimization Benchmark Log

Tracked context-length sweep (`4k`, `8k`, `16k`, `32k`, `64k`, `96k`) on the same model and GGUF.

## Phase I - Round 1

- **Date:** 2026-12-11T10:02:11+01:00
- **Git commit:** `042a95a72be67ed4066f4cfd96fd4b566960268c` (`feature/gfx1200-optims`) — [Engine] poly/basinkv: opt-in Q8_0 GPU hot slab for Metal and CUDA/HIP (#653)
- **Model:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`
- **GGUF:** `D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
- **Engine:** `D:/09-AI/00-inference/00-poly-strata/gfx1200-optim/build-rocm-win/strata-poly.exe`
- **ROCm:** `D:\AMD\ROCM\build`
- **Max new tokens:** `128` (greedy)
- **Args:** `--model D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --max-context 131072 --kv q8_0 --threads 8 --vram-reserve-mib 1024 --ple-direct --draft-vocab 65536 --lookup 3`
- **Notes:** Initial baseline on RX 9060 XT (gfx1200) against local ROCm build. 96k hit ROCm VMM attention-cache grow OOM without --kv-whole.

| Context | Prompt Tokens | Prefill (tok/s) | Prefill (s) | Decode (tok/s) | Gen Tokens | VRAM Expert Hit | CPU Expert (ms/tok) | Drafts Accepted | Output Hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4k | 4,096 | 328.5 | 12.47 | 34.22 | 128 | 94.0% | 0.2 | 57/69 | - |
| 8k | 8,192 | 367.0 | 22.32 | 38.93 | 128 | 92.9% | 0.1 | 82/105 | - |
| 16k | 16,384 | 401.1 | 40.85 | 33.88 | 128 | 93.6% | 0.1 | 58/87 | - |
| 32k | 32,768 | 439.1 | 74.63 | 31.49 | 128 | 92.9% | 0.0 | 53/66 | - |
| 64k | 65,536 | 491.3 | 133.39 | 39.12 | 128 | 87.2% | 0.0 | 44/56 | - |
| 96k | 98,304 | FAILED | - | FAILED | - | - | - | - | `strata-poly: not enough VRAM to grow the attention cache; existing rows are preserved` |

## Phase I - Round 2

- **Date:** 2026-12-11T10:43:42+01:00
- **Git commit:** `042a95a72be67ed4066f4cfd96fd4b566960268c` (`feature/gfx1200-optims`) — [Engine] poly/basinkv: opt-in Q8_0 GPU hot slab for Metal and CUDA/HIP (#653)
- **Model:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`
- **GGUF:** `D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
- **Engine:** `D:\09-AI\00-inference\00-poly-strata\gfx1200-optim\build-rocm-win\strata-poly.exe`
- **ROCm:** `D:\AMD\ROCM\build`
- **Max new tokens:** `128` (greedy)
- **Args:** `--model D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --max-context 131072 --kv q8_0 --threads 8 --vram-reserve-mib 1024 --vram-pool --draft-vocab 65536 --lookup 3`
- **Env overrides:** `STRATA_QWEN4_BELL=1`
- **Notes:** Unlocked 96k with --vram-pool, removed --ple-direct (OS file cache PLE), enabled STRATA_QWEN4_BELL=1

| Context | Prompt Tokens | Prefill (tok/s) | vs Base | Decode (tok/s) | vs Base | VRAM Expert Hit | CPU Expert (ms/tok) | Drafts Accepted | Output Hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4k | 4,096 | 1020.8 | +210.7% | 30.05 | -12.2% | 94.7% | 0.3 | 26/43 | `ba2f54516d7142e7` |
| 8k | 8,192 | 719.8 | +96.1% | 34.96 | -10.2% | 93.5% | 0.2 | 76/89 | `35c2ce5d8e7b8d79` |
| 16k | 16,384 | 839.3 | +109.2% | 30.59 | -9.7% | 92.1% | 0.1 | 51/58 | `e913e5d2355be955` |
| 32k | 32,768 | 666.2 | +51.7% | 30.24 | -4.0% | 92.7% | 0.0 | 35/52 | `88f86efa01c0e499` |
| 64k | 65,536 | 746.0 | +51.8% | 29.66 | -24.2% | 91.6% | 0.0 | 34/49 | `95e0789d12391db1` |
| 96k | 98,304 | 802.6 | 122.48 | 25.00 | 128 | 90.6% | 0.0 | 32/57 | `9097c6421037fd78` |

## Phase I - Round 3

- **Date:** 2026-12-11T11:03:31+01:00
- **Git commit:** `042a95a72be67ed4066f4cfd96fd4b566960268c` (dirty) (`feature/gfx1200-optims`) — [Engine] poly/basinkv: opt-in Q8_0 GPU hot slab for Metal and CUDA/HIP (#653)
- **Model:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`
- **GGUF:** `D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
- **Engine:** `D:\09-AI\00-inference\00-poly-strata\gfx1200-optim\build-rocm-win\strata-poly.exe`
- **ROCm:** `D:\AMD\ROCM\build`
- **Max new tokens:** `128` (greedy)
- **Args:** `--model D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --max-context 131072 --kv q8_0 --threads 8 --vram-reserve-mib 1024 --ple-direct --vram-pool --draft-vocab 65536 --lookup 3`
- **Env overrides:** `STRATA_POLY_BELL_MULTI=1, STRATA_POLY_FULL_GRAPH=1, STRATA_QWEN4_BELL=1`
- **Notes:** HIP doorbell + multi-row bell + full graph (STRATA_QWEN4_BELL=1, STRATA_POLY_BELL_MULTI=1, STRATA_POLY_FULL_GRAPH=1) + --vram-pool + --ple-direct; also added native GGUF loader to dflash2_poly.cu

| Context | Prompt Tokens | Prefill (tok/s) | vs Base | Decode (tok/s) | vs Base | VRAM Expert Hit | CPU Expert (ms/tok) | Drafts Accepted | Output Hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4k | 4,096 | 325.9 | -0.8% | 44.53 | +30.1% | 94.8% | 0.2 | 51/71 | `021a0c2dba894037` |
| 8k | 8,192 | 351.5 | -4.2% | 54.63 | +40.3% | 93.5% | 0.1 | 81/102 | `6f2f7ee92a04da82` |
| 16k | 16,384 | 407.0 | +1.5% | 51.25 | +51.3% | 92.8% | 0.0 | 57/83 | `80aaad3b698978aa` |

## Phase I - Round 4

- **Date:** 2026-12-11T11:16:02+01:00
- **Git commit:** `db61111ff8944dbbae9030cc9e644ad4e468b563` (dirty) (`feature/gfx1200-optims`) — [Engine] gfx1200 ROCm build, DFlash2 GGUF loader, and Phase I R1-R3 benchmarks
- **Model:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`
- **GGUF:** `D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
- **Engine:** `D:\09-AI\00-inference\00-poly-strata\gfx1200-optim\build-rocm-win\strata-poly.exe`
- **ROCm:** `D:\AMD\ROCM\build`
- **Max new tokens:** `128` (greedy)
- **Args:** `--model D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --max-context 131072 --kv q8_0 --threads 8 --vram-reserve-mib 1024 --vram-pool --draft-vocab 65536 --lookup 3`
- **Env overrides:** `STRATA_POLY_BELL_MULTI=1, STRATA_POLY_FULL_GRAPH=1, STRATA_QWEN4_BELL=1, STRATA_QWEN4_PLE_PREFETCH=1, STRATA_QWEN4_PLE_TRIM=1`
- **Notes:** Windows PrefetchVirtualMemory (prefill+decode) + post-prefill VirtualUnlock PLE trim (STRATA_QWEN4_PLE_PREFETCH=1, STRATA_QWEN4_PLE_TRIM=1) with mmap PLE + BELL + BELL_MULTI + FULL_GRAPH + --vram-pool

| Context | Prompt Tokens | Prefill (tok/s) | vs Base | Decode (tok/s) | vs Base | VRAM Expert Hit | CPU Expert (ms/tok) | Drafts Accepted | Output Hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4k | 4,096 | 977.2 | +197.5% | 52.67 | +53.9% | 94.1% | 0.2 | 63/79 | `230f536ce9cb4679` |
| 8k | 8,192 | 1088.9 | +196.7% | 58.86 | +51.2% | 93.5% | 0.1 | 81/99 | `6f2f7ee92a04da82` |
| 16k | 16,384 | 1141.0 | +184.5% | 52.69 | +55.5% | 93.4% | 0.1 | 53/69 | `4c792c379563e579` |

## Phase I - Round 5

- **Date:** 2026-12-11T11:21:30+01:00
- **Git commit:** `db61111ff8944dbbae9030cc9e644ad4e468b563` (dirty) (`feature/gfx1200-optims`) — [Engine] gfx1200 ROCm build, DFlash2 GGUF loader, and Phase I R1-R3 benchmarks
- **Model:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`
- **GGUF:** `D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
- **Engine:** `D:\09-AI\00-inference\00-poly-strata\gfx1200-optim\build-rocm-win\strata-poly.exe`
- **ROCm:** `D:\AMD\ROCM\build`
- **Max new tokens:** `128` (greedy)
- **Args:** `--model D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --max-context 131072 --kv q8_0 --threads 8 --vram-reserve-mib 1024 --vram-pool --draft-vocab 65536 --lookup 3`
- **Env overrides:** `STRATA_POLY_BELL_MULTI=1, STRATA_POLY_FULL_GRAPH=1, STRATA_POLY_MOE_FUSED=1, STRATA_QWEN4_BELL=1, STRATA_QWEN4_PLE_PREFETCH=1, STRATA_QWEN4_PLE_TRIM=1`
- **Notes:** Enabled 2-launch fused MoE grouped kernels on HIP (STRATA_POLY_MOE_FUSED=1, 0-ULP lossless) on top of Round 4 PLE prefetch+trim + BELL + BELL_MULTI + FULL_GRAPH + --vram-pool

| Context | Prompt Tokens | Prefill (tok/s) | vs Base | Decode (tok/s) | vs Base | VRAM Expert Hit | CPU Expert (ms/tok) | Drafts Accepted | Output Hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4k | 4,096 | 1148.1 | +249.5% | 52.80 | +54.3% | 95.5% | 0.2 | 51/87 | `bb87a49b769a17a4` |
| 8k | 8,192 | 1047.7 | +185.5% | 59.12 | +51.9% | 93.8% | 0.1 | 82/108 | `6f2f7ee92a04da82` |
| 16k | 16,384 | 1140.5 | +184.3% | 53.81 | +58.8% | 93.3% | 0.1 | 64/96 | `fb3f6a1fa498f904` |

## Phase I - Round 6

- **Date:** 2026-12-11T11:47:25+01:00
- **Git commit:** `c76568dbbedb1716d42c9ff4710cd386f9a61206` (dirty) (`feature/gfx1200-optims`) — [Engine] gfx1200 Round 4-5: Windows PLE prefetch+trim and fused MoE (1140+ pp, 53-59 tg)
- **Model:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`
- **GGUF:** `D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
- **Engine:** `D:\09-AI\00-inference\00-poly-strata\gfx1200-optim\build-rocm-win\strata-poly.exe`
- **ROCm:** `D:\AMD\ROCM\build`
- **Max new tokens:** `128` (greedy)
- **Args:** `--model D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --max-context 131072 --kv q8_0 --threads 8 --vram-reserve-mib 1024 --vram-pool --draft-vocab 65536 --lookup 3`
- **Env overrides:** `STRATA_POLY_BELL_MULTI=1, STRATA_POLY_FOLLOW_EVERY=64, STRATA_POLY_FULL_GRAPH=1, STRATA_POLY_MOE_FUSED=1, STRATA_QWEN4_BELL=1, STRATA_QWEN4_PLE_PREFETCH=1, STRATA_QWEN4_PLE_TRIM=1`
- **Notes:** Full 4k-96k sweep: STRATA_POLY_FOLLOW_EVERY=64 + STRATA_POLY_MOE_FUSED=1 + PLE Prefetch(n>=1)+Trim + BELL + BELL_MULTI + FULL_GRAPH + --vram-pool

| Context | Prompt Tokens | Prefill (tok/s) | vs Base | Decode (tok/s) | vs Base | VRAM Expert Hit | CPU Expert (ms/tok) | Drafts Accepted | Output Hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4k | 4,096 | 971.4 | +195.7% | 76.35 | +123.1% | 83.7% | 0.1 | 53/80 | `31b153d349824b56` |
| 8k | 8,192 | 1182.1 | +222.1% | 94.57 | +142.9% | 84.1% | 0.0 | 76/95 | `ee116cc35c812ba2` |
| 16k | 16,384 | 1238.0 | +208.7% | 85.21 | +151.5% | 83.4% | 0.0 | 69/96 | `23298669e63e8562` |
| 32k | 32,768 | 1269.0 | +189.0% | 88.08 | +179.7% | 82.5% | 0.0 | 73/93 | `88f86efa01c0e499` |
| 64k | 65,536 | 1210.9 | +146.5% | 66.89 | +71.0% | 77.2% | 0.0 | 49/75 | `e80eda2376fdc8af` |
| 96k | 98,304 | 1212.7 | 81.06 | 68.57 | 128 | 77.4% | 0.0 | 64/91 | `4ba6fa39c308da9f` |

## Phase I - Round 7

- **Date:** 2026-12-11T18:04:19+01:00
- **Git commit:** `ff866ddf3c8825f3ad12973b6d526f5de1111c63` (dirty) (`feature/gfx1200-optims`) — [Engine] gfx1200 Round 6: STRATA_POLY_FOLLOW_EVERY=64, full 4k-96k sweep (67-95 tg, 1210+ pp) and plot
- **Model:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`
- **GGUF:** `D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
- **Engine:** `D:\09-AI\00-inference\00-poly-strata\gfx1200-optim\build-rocm-win\strata-poly.exe`
- **ROCm:** `D:\AMD\ROCM\build`
- **Max new tokens:** `128` (greedy)
- **Args:** `--model D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --max-context 131072 --kv q8_0 --threads 8 --vram-reserve-mib 1024 --vram-pool --draft-vocab 65536 --lookup 3`
- **Env overrides:** `STRATA_POLY_BELL_MULTI=1, STRATA_POLY_FOLLOW_EVERY=64, STRATA_POLY_FULL_GRAPH=1, STRATA_POLY_MOE_FUSED=1, STRATA_QWEN4_BELL=1, STRATA_QWEN4_PLE_PREFETCH=1, STRATA_QWEN4_PLE_TRIM=1`
- **Notes:** Fused bit-exact q4_gr_norm_i8m + q4_gr_split_silu_i8m (eliminates 55+ GB gr_xn_ DRAM reads and 2688 Mmq::quantize launches at 16k), float4 vectorized GR norm/write/gate_mean, skip redundant prefill Q8_1 quant, HIP 64-bit load_int2_b2

| Context | Prompt Tokens | Prefill (tok/s) | vs Base | Decode (tok/s) | vs Base | VRAM Expert Hit | CPU Expert (ms/tok) | Drafts Accepted | Output Hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4k | 4,096 | 1124.0 | +242.2% | 75.37 | +120.3% | 85.1% | 0.1 | 61/83 | `c65a17133b894cac` |
| 8k | 8,192 | 1238.4 | +237.4% | 126.61 | +225.2% | 82.9% | 0.0 | 97/105 | `fbccbb5e088b2622` |
| 16k | 16,384 | 1288.6 | +221.3% | 75.11 | +121.7% | 83.2% | 0.0 | 64/97 | `2b8efef0a2e2d5c1` |

## Phase I - Round 8

- **Date:** 2026-12-11T18:21:21+01:00
- **Git commit:** `bf924f6c8fce23c35f4a919ac8b2c57bffffd96f` (dirty) (`feature/gfx1200-optims`) — [Engine] gfx1200 Round 7: fused bit-exact GR i8m prefill quant + float4 GR kernels (1124-1289 pp)
- **Model:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`
- **GGUF:** `D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
- **Engine:** `D:\09-AI\00-inference\00-poly-strata\gfx1200-optim\build-rocm-win\strata-poly.exe`
- **ROCm:** `D:\AMD\ROCM\build`
- **Max new tokens:** `128` (greedy)
- **Args:** `--model D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --max-context 131072 --kv q8_0 --threads 8 --vram-reserve-mib 1024 --vram-pool --draft-vocab 65536 --lookup 3`
- **Env overrides:** `STRATA_POLY_BELL_MULTI=1, STRATA_POLY_FOLLOW_EVERY=64, STRATA_POLY_FULL_GRAPH=1, STRATA_POLY_MOE_FUSED=1, STRATA_QWEN4_BELL=1, STRATA_QWEN4_PLE_PREFETCH=1, STRATA_QWEN4_PLE_TRIM=1`
- **Notes:** RDNA4 (gfx12) WMMA fused chunk-16 GDN prompt recurrence (qwen4_gdn_prompt_hip.cu, zero-transpose v_wmma_f32_16x16x16_f16_w32_gfx12, cuts gdn 16k prefill -33.8%)

| Context | Prompt Tokens | Prefill (tok/s) | vs Base | Decode (tok/s) | vs Base | VRAM Expert Hit | CPU Expert (ms/tok) | Drafts Accepted | Output Hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4k | 4,096 | 1205.5 | +267.0% | 80.89 | +136.4% | 84.5% | 0.1 | 62/81 | `5bf687ae02e6ccd3` |
| 8k | 8,192 | 1320.3 | +259.8% | 138.01 | +254.5% | 82.7% | 0.0 | 108/114 | `2a114da46c944fed` |
| 16k | 16,384 | 1384.7 | +245.2% | 73.22 | +116.1% | 82.9% | 0.0 | 58/85 | `f926a528287131a2` |

## Phase I - Round 9

- **Date:** 2026-12-11T18:39:34+01:00
- **Git commit:** `742b8f6cfd02cfd70c10404c44d69cdf64dd927a` (dirty) (`feature/gfx1200-optims`) — [Engine] gfx1200 Round 8: RDNA4 WMMA fused chunk-16 GDN prompt recurrence (1205-1385 pp, 73-138 tg)
- **Model:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`
- **GGUF:** `D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
- **Engine:** `D:\09-AI\00-inference\00-poly-strata\gfx1200-optim\build-rocm-win\strata-poly.exe`
- **ROCm:** `D:\AMD\ROCM\build`
- **Max new tokens:** `128` (greedy)
- **Args:** `--model D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --max-context 131072 --kv q8_0 --threads 8 --vram-reserve-mib 1024 --vram-pool --draft-vocab 65536 --lookup 3`
- **Env overrides:** `STRATA_POLY_BELL_MULTI=1, STRATA_POLY_FOLLOW_EVERY=64, STRATA_POLY_FULL_GRAPH=1, STRATA_POLY_MOE_FUSED=1, STRATA_QWEN4_BELL=1, STRATA_QWEN4_PLE_PREFETCH=1, STRATA_QWEN4_PLE_TRIM=1`
- **Notes:** QSA attend optimization on gfx1200: v_dot2_f32_f16 (fdot2, FP32 acc, halves qr VGPRs 64->32) Phase 1 + 4x-unrolled warp-uniform-scale Q8_0 V-loop in both prefill batch and decode split kernels (cuts qsa_attend 16k prefill -18.1%)

| Context | Prompt Tokens | Prefill (tok/s) | vs Base | Decode (tok/s) | vs Base | VRAM Expert Hit | CPU Expert (ms/tok) | Drafts Accepted | Output Hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4k | 4,096 | 1188.7 | +261.9% | 75.52 | +120.7% | 84.0% | 0.1 | 62/93 | `306550223031abbc` |
| 8k | 8,192 | 1339.0 | +264.9% | 147.39 | +278.6% | 82.5% | 0.0 | 108/114 | `2a114da46c944fed` |
| 16k | 16,384 | 1420.8 | +254.2% | 72.29 | +113.4% | 81.9% | 0.0 | 57/86 | `9eda1b3c20a828df` |

## Phase I - Round 9 (Full Sweep)

- **Date:** 2026-12-11T18:45:40+01:00
- **Git commit:** `6135d2c86e514d498e5fb8c4c5c296ac9c00ad77` (`feature/gfx1200-optims`) — [Engine] gfx1200 Round 9: QSA attend fdot2 Phase 1 + 4x warp-scale Q8_0 V-loop (1421 pp at 16k, 147 tg at 8k)
- **Model:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`
- **GGUF:** `D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
- **Engine:** `D:\09-AI\00-inference\00-poly-strata\gfx1200-optim\build-rocm-win\strata-poly.exe`
- **ROCm:** `D:\AMD\ROCM\build`
- **Max new tokens:** `128` (greedy)
- **Args:** `--model D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --max-context 131072 --kv q8_0 --threads 8 --vram-reserve-mib 1024 --vram-pool --draft-vocab 65536 --lookup 3`
- **Env overrides:** `STRATA_POLY_BELL_MULTI=1, STRATA_POLY_FOLLOW_EVERY=64, STRATA_POLY_FULL_GRAPH=1, STRATA_POLY_MOE_FUSED=1, STRATA_QWEN4_BELL=1, STRATA_QWEN4_PLE_PREFETCH=1, STRATA_QWEN4_PLE_TRIM=1`
- **Notes:** Full 4k-96k sweep on phase1-round9 (6135d2c86): Rounds 1-9 stacked (vram-pool + PLE prefetch/trim + MOE_FUSED + FOLLOW_EVERY=64 + GR i8m fusion + RDNA4 GDN WMMA + QSA fdot2/4x V-loop)

| Context | Prompt Tokens | Prefill (tok/s) | vs Base | Decode (tok/s) | vs Base | VRAM Expert Hit | CPU Expert (ms/tok) | Drafts Accepted | Output Hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4k | 4,096 | 1220.0 | +271.4% | 77.27 | +125.8% | 84.4% | 0.1 | 61/89 | `306550223031abbc` |
| 8k | 8,192 | 1344.6 | +266.4% | 141.15 | +262.6% | 82.5% | 0.0 | 108/114 | `2a114da46c944fed` |
| 16k | 16,384 | 1402.9 | +249.8% | 74.00 | +118.4% | 82.0% | 0.0 | 54/89 | `1321ec3d75870fd0` |
| 32k | 32,768 | 1356.6 | +209.0% | 73.26 | +132.6% | 82.1% | 0.0 | 65/87 | `071dec0aa03cf4ca` |
| 64k | 65,536 | 1311.8 | +167.0% | 64.88 | +65.8% | 78.0% | 0.0 | 58/84 | `dbdf966ba044d70b` |
| 96k | 98,304 | 1300.8 | 75.57 | 66.67 | 128 | 77.8% | 0.0 | 63/97 | `78424248c7e681d3` |

## Phase I - Round 10

- **Date:** 2026-12-11T19:13:42+01:00
- **Git commit:** `3db122c4cc1e8193e9334750d6f245bcdae84637` (dirty) (`feature/gfx1200-optims`) — [Benchmark] gfx1200 Round 9 full 4k-96k sweep and Rounds 1-9 evolution chart
- **Model:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`
- **GGUF:** `D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
- **Engine:** `D:\09-AI\00-inference\00-poly-strata\gfx1200-optim\build-rocm-win\strata-poly.exe`
- **ROCm:** `D:\AMD\ROCM\build`
- **Max new tokens:** `128` (greedy)
- **Args:** `--model D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --max-context 131072 --kv q8_0 --threads 8 --vram-reserve-mib 1024 --vram-pool --draft-vocab 65536 --lookup 3`
- **Env overrides:** `STRATA_POLY_BELL_MULTI=1, STRATA_POLY_FOLLOW_EVERY=64, STRATA_POLY_FULL_GRAPH=1, STRATA_POLY_MOE_FUSED=1, STRATA_QWEN4_BELL=1, STRATA_QWEN4_PLE_PREFETCH=1, STRATA_QWEN4_PLE_TRIM=1`
- **Notes:** RDNA4 (gfx12) WMMA Flash Attention (fattn_q8/fattn_f16) in fattn.cu: zero-transpose Q/S/P/O in VGPRs, 16 KiB reused LDS, causal early exit (dense_attn 477ms -> 30ms, 15.7x faster, exact 32/32 greedy parity)

| Context | Prompt Tokens | Prefill (tok/s) | vs Base | Decode (tok/s) | vs Base | VRAM Expert Hit | CPU Expert (ms/tok) | Drafts Accepted | Output Hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4k | 4,096 | 1421.6 | +332.8% | 76.25 | +122.8% | 85.2% | 0.1 | 56/87 | `2254870f44b31394` |
| 8k | 8,192 | 1302.2 | +254.8% | 112.61 | +189.3% | 82.8% | 0.1 | 103/107 | `2a114da46c944fed` |
| 16k | 16,384 | 1366.5 | +240.7% | 69.81 | +106.1% | 83.7% | 0.0 | 68/89 | `d9f5904cf78882ac` |

## Phase I - Round 10b

- **Date:** 2026-12-11T19:29:20+01:00
- **Git commit:** `3db122c4cc1e8193e9334750d6f245bcdae84637` (dirty) (`feature/gfx1200-optims`) — [Benchmark] gfx1200 Round 9 full 4k-96k sweep and Rounds 1-9 evolution chart
- **Model:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`
- **GGUF:** `D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
- **Engine:** `D:\09-AI\00-inference\00-poly-strata\gfx1200-optim\build-rocm-win\strata-poly.exe`
- **ROCm:** `D:\AMD\ROCM\build`
- **Max new tokens:** `128` (greedy)
- **Args:** `--model D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --max-context 131072 --kv q8_0 --threads 8 --vram-reserve-mib 1024 --vram-pool --draft-vocab 65536 --lookup 3`
- **Env overrides:** `STRATA_POLY_BELL_MULTI=1, STRATA_POLY_FOLLOW_EVERY=64, STRATA_POLY_FULL_GRAPH=1, STRATA_POLY_LM_HEAD_SM120=1, STRATA_POLY_MOE_FUSED=1, STRATA_QWEN4_BELL=1, STRATA_QWEN4_PLE_PREFETCH=1, STRATA_QWEN4_PLE_TRIM=1`
- **Notes:** RDNA4 WMMA Flash Attention (fattn_q8/f16) + HIP wave32 0-ULP 4-bit Bit-Plane LM Head (STRATA_POLY_LM_HEAD_SM120=1: Q6_K 1.43x-3.19x faster, all 8 parity suites 0-ULP PASS)

| Context | Prompt Tokens | Prefill (tok/s) | vs Base | Decode (tok/s) | vs Base | VRAM Expert Hit | CPU Expert (ms/tok) | Drafts Accepted | Output Hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4k | 4,096 | 1355.0 | +312.5% | 54.42 | +59.0% | 81.7% | 0.3 | 54/77 | `5fbb93a33d87375b` |
| 8k | 8,192 | 1244.7 | +239.2% | 69.79 | +79.3% | 80.3% | 0.1 | 76/93 | `35c2ce5d8e7b8d79` |
| 16k | 16,384 | 1298.4 | +223.7% | 54.70 | +61.5% | 80.3% | 0.1 | 63/82 | `f22a4643e638d5c9` |

## Phase I - Round 10 Full Sweep (Run 1)

- **Date:** 2026-12-11T19:36:24+01:00
- **Git commit:** `37fbfb59b14f80b21aaeda59aac003c3921d3721` (`feature/gfx1200-optims`) — [Engine] Round 10: RDNA4 WMMA fattn_q8/f16 + opt-in HIP bit-plane LM head
- **Model:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`
- **GGUF:** `D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
- **Engine:** `D:\09-AI\00-inference\00-poly-strata\gfx1200-optim\build-rocm-win\strata-poly.exe`
- **ROCm:** `D:\AMD\ROCM\build`
- **Max new tokens:** `128` (greedy)
- **Args:** `--model D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --max-context 131072 --kv q8_0 --threads 8 --vram-reserve-mib 1024 --vram-pool --draft-vocab 65536 --lookup 3`
- **Env overrides:** `STRATA_POLY_BELL_MULTI=1, STRATA_POLY_FOLLOW_EVERY=64, STRATA_POLY_FULL_GRAPH=1, STRATA_POLY_MOE_FUSED=1, STRATA_QWEN4_BELL=1, STRATA_QWEN4_PLE_PREFETCH=1, STRATA_QWEN4_PLE_TRIM=1`
- **Notes:** Full 4k-96k sweep Run 1 of 2 on clean commit 37fbfb59b (RDNA4 WMMA fattn_q8/f16)

| Context | Prompt Tokens | Prefill (tok/s) | vs Base | Decode (tok/s) | vs Base | VRAM Expert Hit | CPU Expert (ms/tok) | Drafts Accepted | Output Hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4k | 4,096 | 1400.9 | +326.5% | 67.37 | +96.9% | 85.3% | 0.2 | 52/72 | `45f233598e08e777` |
| 8k | 8,192 | 1461.8 | +298.3% | 101.46 | +160.6% | 82.7% | 0.1 | 108/114 | `2a114da46c944fed` |
| 16k | 16,384 | 1484.8 | +270.2% | 64.49 | +90.3% | 83.7% | 0.0 | 59/89 | `1bd33ee9b356709a` |
| 32k | 32,768 | 1433.3 | +226.4% | 86.20 | +173.7% | 81.7% | 0.0 | 70/95 | `a349db565b333142` |
| 64k | 65,536 | 1336.9 | +172.1% | 58.45 | +49.4% | 79.1% | 0.0 | 48/68 | `fd5e359817e1d866` |
| 96k | 98,304 | 1358.8 | 72.35 | 70.41 | 128 | 77.5% | 0.0 | 63/87 | `417cf51b7e1349d3` |

## Phase I - Round 10 Full Sweep (Run 2)

- **Date:** 2026-12-11T19:43:04+01:00
- **Git commit:** `37fbfb59b14f80b21aaeda59aac003c3921d3721` (dirty) (`feature/gfx1200-optims`) — [Engine] Round 10: RDNA4 WMMA fattn_q8/f16 + opt-in HIP bit-plane LM head
- **Model:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`
- **GGUF:** `D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
- **Engine:** `D:\09-AI\00-inference\00-poly-strata\gfx1200-optim\build-rocm-win\strata-poly.exe`
- **ROCm:** `D:\AMD\ROCM\build`
- **Max new tokens:** `128` (greedy)
- **Args:** `--model D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --max-context 131072 --kv q8_0 --threads 8 --vram-reserve-mib 1024 --vram-pool --draft-vocab 65536 --lookup 3`
- **Env overrides:** `STRATA_POLY_BELL_MULTI=1, STRATA_POLY_FOLLOW_EVERY=64, STRATA_POLY_FULL_GRAPH=1, STRATA_POLY_MOE_FUSED=1, STRATA_QWEN4_BELL=1, STRATA_QWEN4_PLE_PREFETCH=1, STRATA_QWEN4_PLE_TRIM=1`
- **Notes:** Full 4k-96k sweep Run 2 of 2 on clean commit 37fbfb59b (RDNA4 WMMA fattn_q8/f16)

| Context | Prompt Tokens | Prefill (tok/s) | vs Base | Decode (tok/s) | vs Base | VRAM Expert Hit | CPU Expert (ms/tok) | Drafts Accepted | Output Hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4k | 4,096 | 1250.2 | +280.6% | 68.68 | +100.7% | 85.2% | 0.2 | 58/77 | `31510a225e6807a2` |
| 8k | 8,192 | 1362.8 | +271.3% | 82.66 | +112.3% | 83.4% | 0.1 | 77/92 | `7104f143fea7bc12` |
| 16k | 16,384 | 1384.9 | +245.3% | 61.44 | +81.3% | 83.9% | 0.0 | 51/76 | `641be0ba16718cd5` |
| 32k | 32,768 | 1316.3 | +199.8% | 61.89 | +96.5% | 82.7% | 0.0 | 56/82 | `1f7c5d0e0fefb3c6` |
| 64k | 65,536 | 1326.9 | +170.1% | 84.79 | +116.7% | 77.2% | 0.0 | 108/110 | `5ed5f02aa7ee259b` |
| 96k | 98,304 | 1343.2 | 73.19 | 52.48 | 128 | 77.6% | 0.0 | 59/98 | `27396b0a86055acb` |

## Phase I - Round 11

- **Date:** 2026-12-11T21:44:46+01:00
- **Git commit:** `102dbb97d8c32034268aabfde87b6e0b39d8197a` (dirty) (`feature/gfx1200-optims`) — [Benchmark] Round 10: 2-run averaged 4k-96k full sweep + Rounds 1-10 evolution chart
- **Model:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`
- **GGUF:** `D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
- **Engine:** `D:\09-AI\00-inference\00-poly-strata\gfx1200-optim\build-rocm-win\strata-poly.exe`
- **ROCm:** `D:\AMD\ROCM\build`
- **Max new tokens:** `128` (greedy)
- **Args:** `--model D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --max-context 131072 --kv q8_0 --threads 8 --vram-reserve-mib 256 --ram-experts-mib -1 --vram-pool --draft-vocab 65536 --lookup 3`
- **Env overrides:** `STRATA_POLY_BELL_MULTI=1, STRATA_POLY_FOLLOW_EVERY=32, STRATA_POLY_FULL_GRAPH=1, STRATA_POLY_MOE_FUSED=1, STRATA_QWEN4_BELL=1, STRATA_QWEN4_PLE_PREFETCH=1, STRATA_QWEN4_PLE_TRIM=1, STRATA_WDDM_MARGIN_MIB=128`
- **Notes:** HIP 512-thread per-warp-hist q4_qsa_topk_coal_kernel (-19.7% 96k decode, bit-exact) + reclaimed VRAM profile (WDDM_MARGIN=128, vram-reserve=256, ram-experts=-1, FOLLOW_EVERY=32 -> ~9,860/10,496 experts in VRAM)

| Context | Prompt Tokens | Prefill (tok/s) | vs Base | Decode (tok/s) | vs Base | VRAM Expert Hit | CPU Expert (ms/tok) | Drafts Accepted | Output Hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4k | 4,096 | 1342.3 | +308.6% | 89.29 | +160.9% | 96.1% | 0.0 | 60/87 | `96f3a86b0f280bb1` |
| 8k | 8,192 | 1362.1 | +271.1% | 98.52 | +153.1% | 94.9% | 0.0 | 74/95 | `c23eaa1d98deb52d` |
| 16k | 16,384 | 1381.8 | +244.5% | 91.01 | +168.6% | 95.3% | 0.0 | 69/93 | `283a5050104c6a8f` |
| 32k | 32,768 | 1400.4 | +218.9% | 93.53 | +197.0% | 95.8% | 0.0 | 68/88 | `1725d89e25c02b58` |
| 64k | 65,536 | 1313.4 | +167.3% | 143.02 | +265.6% | 90.4% | 0.0 | 108/110 | `5ed5f02aa7ee259b` |
| 96k | 98,304 | 1286.6 | 76.41 | 70.69 | 128 | 90.3% | 0.0 | 59/82 | `64e1e49014e8d6eb` |

## Phase I - Round 12

- **Date:** 2026-12-11T23:07:38+01:00
- **Git commit:** `b7101cd99e2cc9b0654df75d0f871909c90f4ac3` (dirty) (`feature/gfx1200-optims`) — [Docs] Add Quick Start and full qwen4-gfx1200.json parameter reference to README
- **Model:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`
- **GGUF:** `D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
- **Engine:** `D:\09-AI\00-inference\00-poly-strata\gfx1200-optim\build-rocm-win\strata-poly.exe`
- **ROCm:** `D:\AMD\ROCM\build`
- **Max new tokens:** `128` (greedy)
- **Args:** `--model D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --max-context 131072 --kv q8_0 --threads 8 --vram-reserve-mib 256 --ram-experts-mib -1 --vram-pool --draft-vocab 65536 --lookup 3`
- **Env overrides:** `STRATA_POLY_BELL_MULTI=1, STRATA_POLY_FOLLOW_EVERY=32, STRATA_POLY_FULL_GRAPH=1, STRATA_POLY_MOE_FUSED=1, STRATA_QWEN4_BELL=1, STRATA_QWEN4_PLE_PREFETCH=1, STRATA_QWEN4_PLE_TRIM=1, STRATA_WDDM_MARGIN_MIB=128`
- **Notes:** Multi-row q4_qsa_score_decode_kernel (-13.3% 96k decode, 0-ULP exact) + sparse-pass q4_qsa_topk_coal_kernel + single-launch HIP q4_gr_up_*_fast_kernel (no global threadfence/q8_cnt atomics)

| Context | Prompt Tokens | Prefill (tok/s) | vs Base | Decode (tok/s) | vs Base | VRAM Expert Hit | CPU Expert (ms/tok) | Drafts Accepted | Output Hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4k | 4,096 | 1292.5 | +293.5% | 93.20 | +172.4% | 96.1% | 0.0 | 70/101 | `ce7bee21657c6f56` |
| 8k | 8,192 | 1387.7 | +278.1% | 159.14 | +308.8% | 94.5% | 0.0 | 106/114 | `2a114da46c944fed` |
| 16k | 16,384 | 1401.9 | +249.5% | 89.95 | +165.5% | 95.5% | 0.0 | 64/93 | `24fb9351962c4443` |
| 32k | 32,768 | 1449.7 | +230.2% | 91.80 | +191.5% | 94.4% | 0.0 | 68/95 | `edc41ff783d3d794` |
| 64k | 65,536 | 1352.9 | +175.4% | 158.42 | +305.0% | 90.4% | 0.0 | 108/110 | `5ed5f02aa7ee259b` |
| 96k | 98,304 | 1360.1 | 72.28 | 77.52 | 128 | 89.2% | 0.0 | 63/93 | `a0f8164516136256` |

## Phase II - Round 1

- **Date:** 2026-12-11T23:23:22+01:00
- **Git commit:** `032e50c9d7a70f9eefc6d150f6e911d5561c1e57` (`feature/gfx1200-optims`) — [Engine] Phase II - Round 1 baseline: multi-row qsa_score, sparse qsa_topk, single-launch HIP gr_up + tail-aligned bench
- **Model:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`
- **GGUF:** `D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
- **Engine:** `D:\09-AI\00-inference\00-poly-strata\gfx1200-optim\build-rocm-win\strata-poly.exe`
- **ROCm:** `D:\AMD\ROCM\build`
- **Max new tokens:** `128` (greedy)
- **Args:** `--model D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --max-context 131072 --kv q8_0 --threads 8 --vram-reserve-mib 256 --ram-experts-mib -1 --vram-pool --draft-vocab 65536 --lookup 3`
- **Env overrides:** `STRATA_POLY_BELL_MULTI=1, STRATA_POLY_FOLLOW_EVERY=32, STRATA_POLY_FULL_GRAPH=1, STRATA_POLY_MOE_FUSED=1, STRATA_QWEN4_BELL=1, STRATA_QWEN4_PLE_PREFETCH=1, STRATA_QWEN4_PLE_TRIM=1, STRATA_WDDM_MARGIN_MIB=128`
- **Notes:** Phase II baseline on clean tag phase2-round1 (032e50c9d) with tail-aligned prompts (identical final 4k block across 4k-96k) and ms/step tracking

| Context | Prompt Tokens | Prefill (tok/s) | vs Base | Decode (tok/s) | vs Base | VRAM Expert Hit | CPU Expert (ms/tok) | Drafts Accepted | Output Hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4k | 4,096 | 1251.1 | +280.9% | 85.71 | +150.5% | 95.6% | 0.0 | 57/90 | `9a81a52a9998ded0` |
| 8k | 8,192 | 1421.9 | +287.4% | 103.46 | +165.8% | 95.2% | 0.0 | 74/104 | `c2a9b2490758a7e0` |
| 16k | 16,384 | 1470.2 | +266.5% | 81.33 | +140.1% | 94.9% | 0.0 | 52/73 | `0c5ea34a5fa00664` |
| 32k | 32,768 | 1505.2 | +242.8% | 80.43 | +155.4% | 93.6% | 0.0 | 56/84 | `14d0ffcde8656ce0` |
| 64k | 65,536 | 1404.6 | +185.9% | 78.69 | +101.2% | 90.1% | 0.0 | 57/77 | `5bffb979afab9047` |
| 96k | 98,304 | 1361.7 | 72.19 | 76.58 | 128 | 88.2% | 0.0 | 64/92 | `b9cfc53560383bab` |

## Phase II - Round 3 (moe_grouped) (run 1/3)

- **Date:** 2026-12-13T12:00:40+01:00
- **Git commit:** `90a8570736dde1cb8c1f328d64584732b4a77995` (dirty) (`feature/gfx1200-optims`) — [Engine] Phase II - Round 2: float4 GDN state/conv + small-nv qsa_topk (-2.3% to -3.4% ms/step)
- **Model:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`
- **GGUF:** `D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
- **Engine:** `D:\09-AI\00-inference\00-poly-strata\gfx1200-optim\build-rocm-win\strata-poly.exe`
- **ROCm:** `D:\AMD\ROCM\build`
- **Max new tokens:** `128` (greedy)
- **Args:** `--model D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --max-context 131072 --kv q8_0 --threads 8 --vram-reserve-mib 256 --ram-experts-mib -1 --vram-pool --draft-vocab 65536 --lookup 3`
- **Env overrides:** `STRATA_POLY_BELL_MULTI=1, STRATA_POLY_FOLLOW_EVERY=32, STRATA_POLY_FULL_GRAPH=1, STRATA_POLY_MOE_FUSED=1, STRATA_QWEN4_BELL=1, STRATA_QWEN4_PLE_PREFETCH=1, STRATA_QWEN4_PLE_TRIM=1, STRATA_WDDM_MARGIN_MIB=384`
- **Notes:** moe_grouped gfx1200: dwordx2 b2 loads, SWAR IQ3_S/XXS neg, direct L0 codebook

| Context | Prompt Tokens | Prefill (tok/s) | vs Base | Decode (tok/s) | vs Base | VRAM Expert Hit | CPU Expert (ms/tok) | Drafts Accepted | Output Hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4k | 4,096 | 1432.7 | +336.1% | 91.89 | +168.5% | 90.4% | 0.1 | 63/85 | `880722e8a0253ac5` |
| 16k | 16,384 | 1527.9 | +280.9% | 82.95 | +144.8% | 90.0% | 0.0 | 59/82 | `bb373667d065419e` |

## Phase II - Round 3 (moe_grouped) (run 2/3)

- **Date:** 2026-12-13T12:01:29+01:00
- **Git commit:** `90a8570736dde1cb8c1f328d64584732b4a77995` (dirty) (`feature/gfx1200-optims`) — [Engine] Phase II - Round 2: float4 GDN state/conv + small-nv qsa_topk (-2.3% to -3.4% ms/step)
- **Model:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`
- **GGUF:** `D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
- **Engine:** `D:\09-AI\00-inference\00-poly-strata\gfx1200-optim\build-rocm-win\strata-poly.exe`
- **ROCm:** `D:\AMD\ROCM\build`
- **Max new tokens:** `128` (greedy)
- **Args:** `--model D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --max-context 131072 --kv q8_0 --threads 8 --vram-reserve-mib 256 --ram-experts-mib -1 --vram-pool --draft-vocab 65536 --lookup 3`
- **Env overrides:** `STRATA_POLY_BELL_MULTI=1, STRATA_POLY_FOLLOW_EVERY=32, STRATA_POLY_FULL_GRAPH=1, STRATA_POLY_MOE_FUSED=1, STRATA_QWEN4_BELL=1, STRATA_QWEN4_PLE_PREFETCH=1, STRATA_QWEN4_PLE_TRIM=1, STRATA_WDDM_MARGIN_MIB=384`
- **Notes:** moe_grouped gfx1200: dwordx2 b2 loads, SWAR IQ3_S/XXS neg, direct L0 codebook

| Context | Prompt Tokens | Prefill (tok/s) | vs Base | Decode (tok/s) | vs Base | VRAM Expert Hit | CPU Expert (ms/tok) | Drafts Accepted | Output Hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4k | 4,096 | 1435.2 | +336.9% | 99.82 | +191.7% | 93.6% | 0.0 | 75/105 | `82fa2302a44f4b1c` |
| 16k | 16,384 | 1535.1 | +282.7% | 73.12 | +115.8% | 90.1% | 0.0 | 49/86 | `a09c0374690c4043` |

## Phase II - Round 3 (moe_grouped) (run 3/3)

- **Date:** 2026-12-13T12:02:18+01:00
- **Git commit:** `90a8570736dde1cb8c1f328d64584732b4a77995` (dirty) (`feature/gfx1200-optims`) — [Engine] Phase II - Round 2: float4 GDN state/conv + small-nv qsa_topk (-2.3% to -3.4% ms/step)
- **Model:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`
- **GGUF:** `D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
- **Engine:** `D:\09-AI\00-inference\00-poly-strata\gfx1200-optim\build-rocm-win\strata-poly.exe`
- **ROCm:** `D:\AMD\ROCM\build`
- **Max new tokens:** `128` (greedy)
- **Args:** `--model D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --max-context 131072 --kv q8_0 --threads 8 --vram-reserve-mib 256 --ram-experts-mib -1 --vram-pool --draft-vocab 65536 --lookup 3`
- **Env overrides:** `STRATA_POLY_BELL_MULTI=1, STRATA_POLY_FOLLOW_EVERY=32, STRATA_POLY_FULL_GRAPH=1, STRATA_POLY_MOE_FUSED=1, STRATA_QWEN4_BELL=1, STRATA_QWEN4_PLE_PREFETCH=1, STRATA_QWEN4_PLE_TRIM=1, STRATA_WDDM_MARGIN_MIB=384`
- **Notes:** moe_grouped gfx1200: dwordx2 b2 loads, SWAR IQ3_S/XXS neg, direct L0 codebook

| Context | Prompt Tokens | Prefill (tok/s) | vs Base | Decode (tok/s) | vs Base | VRAM Expert Hit | CPU Expert (ms/tok) | Drafts Accepted | Output Hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4k | 4,096 | 1447.2 | +340.5% | 92.62 | +170.7% | 90.3% | 0.1 | 63/77 | `1987ac9da6af3531` |
| 16k | 16,384 | 1533.6 | +282.3% | 81.82 | +141.5% | 91.8% | 0.0 | 50/70 | `7601ada44b67a78a` |

## Phase II - Round 3b (moe+gdn_fused) (run 1/3)

- **Date:** 2026-12-13T12:05:54+01:00
- **Git commit:** `90a8570736dde1cb8c1f328d64584732b4a77995` (dirty) (`feature/gfx1200-optims`) — [Engine] Phase II - Round 2: float4 GDN state/conv + small-nv qsa_topk (-2.3% to -3.4% ms/step)
- **Model:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`
- **GGUF:** `D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
- **Engine:** `D:\09-AI\00-inference\00-poly-strata\gfx1200-optim\build-rocm-win\strata-poly.exe`
- **ROCm:** `D:\AMD\ROCM\build`
- **Max new tokens:** `128` (greedy)
- **Args:** `--model D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --max-context 131072 --kv q8_0 --threads 8 --vram-reserve-mib 256 --ram-experts-mib -1 --vram-pool --draft-vocab 65536 --lookup 3`
- **Env overrides:** `STRATA_POLY_BELL_MULTI=1, STRATA_POLY_FOLLOW_EVERY=32, STRATA_POLY_FULL_GRAPH=1, STRATA_POLY_MOE_FUSED=1, STRATA_QWEN4_BELL=1, STRATA_QWEN4_PLE_PREFETCH=1, STRATA_QWEN4_PLE_TRIM=1, STRATA_WDDM_MARGIN_MIB=384`
- **Notes:** moe_grouped + fused GDN state+RMSNorm+sigmoid+Q8_1 (32x1024)

| Context | Prompt Tokens | Prefill (tok/s) | vs Base | Decode (tok/s) | vs Base | VRAM Expert Hit | CPU Expert (ms/tok) | Drafts Accepted | Output Hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4k | 4,096 | 1373.1 | +318.0% | 82.42 | +140.9% | 87.4% | 0.1 | 59/91 | `8ec572d4d61b94ec` |
| 16k | 16,384 | 1467.1 | +265.8% | 60.32 | +78.0% | 87.4% | 0.0 | 18/61 | `6b1aa3f06e8d7450` |

## Phase II - Round 3b (moe+gdn_fused) (run 2/3)

- **Date:** 2026-12-13T12:06:45+01:00
- **Git commit:** `90a8570736dde1cb8c1f328d64584732b4a77995` (dirty) (`feature/gfx1200-optims`) — [Engine] Phase II - Round 2: float4 GDN state/conv + small-nv qsa_topk (-2.3% to -3.4% ms/step)
- **Model:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`
- **GGUF:** `D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
- **Engine:** `D:\09-AI\00-inference\00-poly-strata\gfx1200-optim\build-rocm-win\strata-poly.exe`
- **ROCm:** `D:\AMD\ROCM\build`
- **Max new tokens:** `128` (greedy)
- **Args:** `--model D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --max-context 131072 --kv q8_0 --threads 8 --vram-reserve-mib 256 --ram-experts-mib -1 --vram-pool --draft-vocab 65536 --lookup 3`
- **Env overrides:** `STRATA_POLY_BELL_MULTI=1, STRATA_POLY_FOLLOW_EVERY=32, STRATA_POLY_FULL_GRAPH=1, STRATA_POLY_MOE_FUSED=1, STRATA_QWEN4_BELL=1, STRATA_QWEN4_PLE_PREFETCH=1, STRATA_QWEN4_PLE_TRIM=1, STRATA_WDDM_MARGIN_MIB=384`
- **Notes:** moe_grouped + fused GDN state+RMSNorm+sigmoid+Q8_1 (32x1024)

| Context | Prompt Tokens | Prefill (tok/s) | vs Base | Decode (tok/s) | vs Base | VRAM Expert Hit | CPU Expert (ms/tok) | Drafts Accepted | Output Hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4k | 4,096 | 1357.2 | +313.2% | 82.23 | +140.3% | 88.9% | 0.1 | 60/72 | `9dc1530968bde0f4` |
| 16k | 16,384 | 1468.9 | +266.2% | 72.19 | +113.1% | 88.5% | 0.0 | 46/82 | `dbf766a973313d66` |

## Phase II - Round 3b (moe+gdn_fused) (run 3/3)

- **Date:** 2026-12-13T12:07:35+01:00
- **Git commit:** `90a8570736dde1cb8c1f328d64584732b4a77995` (dirty) (`feature/gfx1200-optims`) — [Engine] Phase II - Round 2: float4 GDN state/conv + small-nv qsa_topk (-2.3% to -3.4% ms/step)
- **Model:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`
- **GGUF:** `D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
- **Engine:** `D:\09-AI\00-inference\00-poly-strata\gfx1200-optim\build-rocm-win\strata-poly.exe`
- **ROCm:** `D:\AMD\ROCM\build`
- **Max new tokens:** `128` (greedy)
- **Args:** `--model D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --max-context 131072 --kv q8_0 --threads 8 --vram-reserve-mib 256 --ram-experts-mib -1 --vram-pool --draft-vocab 65536 --lookup 3`
- **Env overrides:** `STRATA_POLY_BELL_MULTI=1, STRATA_POLY_FOLLOW_EVERY=32, STRATA_POLY_FULL_GRAPH=1, STRATA_POLY_MOE_FUSED=1, STRATA_QWEN4_BELL=1, STRATA_QWEN4_PLE_PREFETCH=1, STRATA_QWEN4_PLE_TRIM=1, STRATA_WDDM_MARGIN_MIB=384`
- **Notes:** moe_grouped + fused GDN state+RMSNorm+sigmoid+Q8_1 (32x1024)

| Context | Prompt Tokens | Prefill (tok/s) | vs Base | Decode (tok/s) | vs Base | VRAM Expert Hit | CPU Expert (ms/tok) | Drafts Accepted | Output Hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4k | 4,096 | 1364.8 | +315.5% | 78.09 | +128.2% | 91.3% | 0.1 | 58/89 | `2faecf8566b94937` |
| 16k | 16,384 | 1479.1 | +268.8% | 80.31 | +137.0% | 88.9% | 0.0 | 57/78 | `91b1f7db5680763b` |

## Phase II - Round 3c (moe+gdn+qsa) (run 1/3)

- **Date:** 2026-12-13T12:35:06+01:00
- **Git commit:** `90a8570736dde1cb8c1f328d64584732b4a77995` (dirty) (`feature/gfx1200-optims`) — [Engine] Phase II - Round 2: float4 GDN state/conv + small-nv qsa_topk (-2.3% to -3.4% ms/step)
- **Model:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`
- **GGUF:** `D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
- **Engine:** `D:\09-AI\00-inference\00-poly-strata\gfx1200-optim\build-rocm-win\strata-poly.exe`
- **ROCm:** `D:\AMD\ROCM\build`
- **Max new tokens:** `128` (greedy)
- **Args:** `--model D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --max-context 131072 --kv q8_0 --threads 8 --vram-reserve-mib 256 --ram-experts-mib -1 --vram-pool --draft-vocab 65536 --lookup 3`
- **Env overrides:** `STRATA_POLY_BELL_MULTI=1, STRATA_POLY_FOLLOW_EVERY=32, STRATA_POLY_FULL_GRAPH=1, STRATA_POLY_MOE_FUSED=1, STRATA_QWEN4_BELL=1, STRATA_QWEN4_PLE_PREFETCH=1, STRATA_QWEN4_PLE_TRIM=1, STRATA_WDDM_MARGIN_MIB=384`
- **Notes:** Target #1 moe_grouped + Target #2 GDN fused + Target #3 QSA split fdot2

| Context | Prompt Tokens | Prefill (tok/s) | vs Base | Decode (tok/s) | vs Base | VRAM Expert Hit | CPU Expert (ms/tok) | Drafts Accepted | Output Hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4k | 4,096 | 1453.0 | +342.3% | 88.68 | +159.1% | 89.3% | 0.1 | 63/75 | `a13c652325025b4b` |
| 16k | 16,384 | 1639.5 | +308.8% | 79.66 | +135.1% | 91.2% | 0.0 | 58/90 | `903c849af7e633df` |

## Phase II - Round 3c (moe+gdn+qsa) (run 2/3)

- **Date:** 2026-12-13T12:35:54+01:00
- **Git commit:** `90a8570736dde1cb8c1f328d64584732b4a77995` (dirty) (`feature/gfx1200-optims`) — [Engine] Phase II - Round 2: float4 GDN state/conv + small-nv qsa_topk (-2.3% to -3.4% ms/step)
- **Model:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`
- **GGUF:** `D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
- **Engine:** `D:\09-AI\00-inference\00-poly-strata\gfx1200-optim\build-rocm-win\strata-poly.exe`
- **ROCm:** `D:\AMD\ROCM\build`
- **Max new tokens:** `128` (greedy)
- **Args:** `--model D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --max-context 131072 --kv q8_0 --threads 8 --vram-reserve-mib 256 --ram-experts-mib -1 --vram-pool --draft-vocab 65536 --lookup 3`
- **Env overrides:** `STRATA_POLY_BELL_MULTI=1, STRATA_POLY_FOLLOW_EVERY=32, STRATA_POLY_FULL_GRAPH=1, STRATA_POLY_MOE_FUSED=1, STRATA_QWEN4_BELL=1, STRATA_QWEN4_PLE_PREFETCH=1, STRATA_QWEN4_PLE_TRIM=1, STRATA_WDDM_MARGIN_MIB=384`
- **Notes:** Target #1 moe_grouped + Target #2 GDN fused + Target #3 QSA split fdot2

| Context | Prompt Tokens | Prefill (tok/s) | vs Base | Decode (tok/s) | vs Base | VRAM Expert Hit | CPU Expert (ms/tok) | Drafts Accepted | Output Hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4k | 4,096 | 1501.4 | +357.0% | 86.28 | +152.1% | 89.4% | 0.1 | 64/84 | `a13c652325025b4b` |
| 16k | 16,384 | 1646.9 | +310.6% | 79.35 | +134.2% | 89.7% | 0.0 | 59/84 | `e73b3deef2256d32` |

## Phase II - Round 3c (moe+gdn+qsa) (run 3/3)

- **Date:** 2026-12-13T12:36:42+01:00
- **Git commit:** `90a8570736dde1cb8c1f328d64584732b4a77995` (dirty) (`feature/gfx1200-optims`) — [Engine] Phase II - Round 2: float4 GDN state/conv + small-nv qsa_topk (-2.3% to -3.4% ms/step)
- **Model:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`
- **GGUF:** `D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
- **Engine:** `D:\09-AI\00-inference\00-poly-strata\gfx1200-optim\build-rocm-win\strata-poly.exe`
- **ROCm:** `D:\AMD\ROCM\build`
- **Max new tokens:** `128` (greedy)
- **Args:** `--model D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --max-context 131072 --kv q8_0 --threads 8 --vram-reserve-mib 256 --ram-experts-mib -1 --vram-pool --draft-vocab 65536 --lookup 3`
- **Env overrides:** `STRATA_POLY_BELL_MULTI=1, STRATA_POLY_FOLLOW_EVERY=32, STRATA_POLY_FULL_GRAPH=1, STRATA_POLY_MOE_FUSED=1, STRATA_QWEN4_BELL=1, STRATA_QWEN4_PLE_PREFETCH=1, STRATA_QWEN4_PLE_TRIM=1, STRATA_WDDM_MARGIN_MIB=384`
- **Notes:** Target #1 moe_grouped + Target #2 GDN fused + Target #3 QSA split fdot2

| Context | Prompt Tokens | Prefill (tok/s) | vs Base | Decode (tok/s) | vs Base | VRAM Expert Hit | CPU Expert (ms/tok) | Drafts Accepted | Output Hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4k | 4,096 | 1533.8 | +366.9% | 88.54 | +158.7% | 90.9% | 0.1 | 60/92 | `587a8aac3ff7471e` |
| 16k | 16,384 | 1617.3 | +303.2% | 70.67 | +108.6% | 87.4% | 0.0 | 54/73 | `58ebb1d4925de38a` |

## Phase II - Round 3 (run 1/2)

- **Date:** 2026-12-13T12:45:39+01:00
- **Git commit:** `bca68ee33f2c11b9ad7b9bd1a5b65eb4766d0b77` (dirty) (`feature/gfx1200-optims`) — [Engine] Phase II Round 3: gfx1200 moe_grouped + fused GDN state/norm/quant
- **Model:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`
- **GGUF:** `D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
- **Engine:** `D:\09-AI\00-inference\00-poly-strata\gfx1200-optim\build-rocm-win\strata-poly.exe`
- **ROCm:** `D:\AMD\ROCM\build`
- **Max new tokens:** `128` (greedy)
- **Args:** `--model D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --max-context 131072 --kv q8_0 --threads 8 --vram-reserve-mib 256 --ram-experts-mib -1 --vram-pool --draft-vocab 65536 --lookup 3`
- **Env overrides:** `STRATA_POLY_BELL_MULTI=1, STRATA_POLY_FOLLOW_EVERY=32, STRATA_POLY_FULL_GRAPH=1, STRATA_POLY_MOE_FUSED=1, STRATA_QWEN4_BELL=1, STRATA_QWEN4_PLE_PREFETCH=1, STRATA_QWEN4_PLE_TRIM=1, STRATA_WDDM_MARGIN_MIB=384`
- **Notes:** Phase II Round 3 (bca68ee33, margin=384): moe_grouped gfx1200 + fused GDN state/RMSNorm/sigmoid/Q8_1

| Context | Prompt Tokens | Prefill (tok/s) | vs Base | Decode (tok/s) | vs Base | VRAM Expert Hit | CPU Expert (ms/tok) | Drafts Accepted | Output Hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4k | 4,096 | 1520.6 | +362.9% | 82.71 | +141.7% | 89.1% | 0.1 | 62/88 | `236c63c9dc3a1678` |
| 8k | 8,192 | 1555.1 | +323.7% | 123.53 | +217.3% | 86.5% | 0.0 | 91/95 | `c44c6c5e9ce1fab6` |
| 16k | 16,384 | FAILED | - | FAILED | - | - | - | - | `rocBLAS error during freeing of allocated memory in handle destructor: rocblas_status_internal_error` |

## Phase II - Round 3 (full) (run 1/2)

- **Date:** 2026-12-13T12:51:29+01:00
- **Git commit:** `9d0727cff4cc9f152d471a8b17e20430d95e7f5f` (dirty) (`feature/gfx1200-optims`) — [Engine] Phase II Round 3: gfx1200 moe_grouped (dwordx2, SWAR IQ3, L0 codebook)
- **Model:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`
- **GGUF:** `D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
- **Engine:** `D:\09-AI\00-inference\00-poly-strata\gfx1200-optim\build-rocm-win\strata-poly.exe`
- **ROCm:** `D:\AMD\ROCM\build`
- **Max new tokens:** `128` (greedy)
- **Args:** `--model D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --max-context 131072 --kv q8_0 --threads 8 --vram-reserve-mib 256 --ram-experts-mib -1 --vram-pool --draft-vocab 65536 --lookup 3`
- **Env overrides:** `STRATA_POLY_BELL_MULTI=1, STRATA_POLY_FOLLOW_EVERY=32, STRATA_POLY_FULL_GRAPH=1, STRATA_POLY_MOE_FUSED=1, STRATA_QWEN4_BELL=1, STRATA_QWEN4_PLE_PREFETCH=1, STRATA_QWEN4_PLE_TRIM=1, STRATA_WDDM_MARGIN_MIB=384`
- **Notes:** Phase II Round 3 (9d0727cff, margin=384): moe_grouped gfx1200 (dwordx2, SWAR IQ3, L0 codebook)

| Context | Prompt Tokens | Prefill (tok/s) | vs Base | Decode (tok/s) | vs Base | VRAM Expert Hit | CPU Expert (ms/tok) | Drafts Accepted | Output Hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4k | 4,096 | 1460.8 | +344.7% | 80.88 | +136.4% | 90.5% | 0.1 | 58/96 | `8ec572d4d61b94ec` |
| 8k | 8,192 | 1547.2 | +321.6% | 79.71 | +104.8% | 91.3% | 0.0 | 49/67 | `66098e2643d273ad` |
| 16k | 16,384 | 1614.2 | +302.4% | 83.23 | +145.7% | 90.5% | 0.0 | 55/66 | `1c408ac6ab2243ff` |
| 32k | 32,768 | 1624.2 | +269.9% | 122.47 | +288.9% | 87.4% | 0.0 | 90/92 | `a4b3a66612b6a77a` |
| 64k | 65,536 | 1502.3 | +205.8% | 64.64 | +65.2% | 86.4% | 0.0 | 54/77 | `5df0eb8a38ba82cb` |
| 96k | 98,304 | 1405.7 | 69.93 | 74.07 | 128 | 84.5% | 0.0 | 66/100 | `b9cfc53560383bab` |

## Phase II - Round 3 (full) (run 2/2)

- **Date:** 2026-12-13T12:55:47+01:00
- **Git commit:** `9d0727cff4cc9f152d471a8b17e20430d95e7f5f` (dirty) (`feature/gfx1200-optims`) — [Engine] Phase II Round 3: gfx1200 moe_grouped (dwordx2, SWAR IQ3, L0 codebook)
- **Model:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`
- **GGUF:** `D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
- **Engine:** `D:\09-AI\00-inference\00-poly-strata\gfx1200-optim\build-rocm-win\strata-poly.exe`
- **ROCm:** `D:\AMD\ROCM\build`
- **Max new tokens:** `128` (greedy)
- **Args:** `--model D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --max-context 131072 --kv q8_0 --threads 8 --vram-reserve-mib 256 --ram-experts-mib -1 --vram-pool --draft-vocab 65536 --lookup 3`
- **Env overrides:** `STRATA_POLY_BELL_MULTI=1, STRATA_POLY_FOLLOW_EVERY=32, STRATA_POLY_FULL_GRAPH=1, STRATA_POLY_MOE_FUSED=1, STRATA_QWEN4_BELL=1, STRATA_QWEN4_PLE_PREFETCH=1, STRATA_QWEN4_PLE_TRIM=1, STRATA_WDDM_MARGIN_MIB=384`
- **Notes:** Phase II Round 3 (9d0727cff, margin=384): moe_grouped gfx1200 (dwordx2, SWAR IQ3, L0 codebook)

| Context | Prompt Tokens | Prefill (tok/s) | vs Base | Decode (tok/s) | vs Base | VRAM Expert Hit | CPU Expert (ms/tok) | Drafts Accepted | Output Hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4k | 4,096 | 1463.1 | +345.4% | 79.38 | +132.0% | 89.5% | 0.1 | 57/88 | `11282764f1cd7146` |
| 8k | 8,192 | 1563.7 | +326.1% | 79.16 | +103.3% | 91.6% | 0.0 | 48/70 | `d12112c5f1c2944c` |
| 16k | 16,384 | 1651.1 | +311.6% | 79.09 | +133.4% | 88.6% | 0.0 | 55/76 | `8ae94b06ad81f17d` |
| 32k | 32,768 | 1672.6 | +280.9% | 67.66 | +114.9% | 87.2% | 0.0 | 55/74 | `57742c5d2883a3a8` |
| 64k | 65,536 | 1625.9 | +230.9% | 68.22 | +74.4% | 86.3% | 0.0 | 54/73 | `18d3afa539d13399` |
| 96k | 98,304 | 1468.5 | 66.94 | 66.75 | 128 | 85.6% | 0.0 | 62/110 | `87f711538ba09aee` |

## Phase II - Final

- **Date:** 2026-12-13T14:01:47+01:00
- **Git commit:** `372addd48d3187507a054076cd2012d16f918379` (`feature/gfx1200-optims`) — [Benchmark] Track other-process VRAM, resident experts, and system RAM in run_bench.py
- **Model:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`
- **GGUF:** `D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
- **Engine:** `D:\09-AI\00-inference\00-poly-strata\gfx1200-optim\build-rocm-win\strata-poly.exe`
- **ROCm:** `D:\AMD\ROCM\build`
- **Max new tokens:** `128` (greedy)
- **Args:** `--model D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --max-context 131072 --kv q8_0 --threads 8 --vram-reserve-mib 256 --ram-experts-mib -1 --vram-pool --draft-vocab 65536 --lookup 3`
- **Env overrides:** `STRATA_POLY_BELL_MULTI=1, STRATA_POLY_FOLLOW_EVERY=32, STRATA_POLY_FULL_GRAPH=1, STRATA_POLY_MOE_FUSED=1, STRATA_QWEN4_BELL=1, STRATA_QWEN4_PLE_PREFETCH=1, STRATA_QWEN4_PLE_TRIM=1, STRATA_WDDM_MARGIN_MIB=384`
- **Notes:** Phase II Final (372addd48, margin=384, clean desktop VRAM ~896 MiB)

| Context | Prompt Tokens | Prefill (tok/s) | vs Base | Decode (tok/s) | vs Base | VRAM Expert Hit | CPU Expert (ms/tok) | Drafts Accepted | Output Hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4k | 4,096 | 1399.9 | +326.1% | 81.46 | +138.0% | 92.4% | 0.0 | 47/64 | `f3cdfc863f146a8b` |
| 8k | 8,192 | 1442.4 | +293.0% | 122.76 | +215.3% | 91.0% | 0.0 | 91/95 | `c44c6c5e9ce1fab6` |
| 16k | 16,384 | 1483.2 | +269.8% | 134.25 | +296.3% | 89.4% | 0.0 | 96/96 | `82a68950ec1ab408` |
| 32k | 32,768 | 1513.0 | +244.6% | 77.11 | +144.9% | 86.4% | 0.0 | 57/75 | `51ea420bd7bed805` |
| 64k | 65,536 | 1478.1 | +200.9% | 74.45 | +90.3% | 86.0% | 0.0 | 60/90 | `3e1db0e1797a3c0b` |
| 96k | 98,304 | 1442.2 | 68.16 | 77.68 | 128 | 85.7% | 0.0 | 66/98 | `b9cfc53560383bab` |

## p3r4_tailskip6

- **Date:** 2026-12-13T17:32:14+01:00
- **Git commit:** `d8881bed482da9f40f183faa2735f3aeed8ce26f` (`feature/gfx1200-optims`) — [Engine] Phase III Round 3: opt-in STRATA_POLY_QSA_TOPK switch for Qwen4 QSA
- **Model:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`
- **GGUF:** `D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
- **Engine:** `D:\09-AI\00-inference\00-poly-strata\gfx1200-optim\build-rocm-win\strata-poly.exe`
- **ROCm:** `D:\AMD\ROCM\build`
- **Max new tokens:** `128` (greedy)
- **Args:** `--model D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --max-context 131072 --kv q8_0 --threads 8 --vram-reserve-mib 256 --ram-experts-mib -1 --vram-pool --draft-vocab 65536 --lookup 3 --kv nvfp4 --dense-requant q4_k+head --tail-skip 6 --tail-renorm`
- **Env overrides:** `STRATA_POLY_BELL_MULTI=1, STRATA_POLY_FOLLOW_EVERY=32, STRATA_POLY_FULL_GRAPH=1, STRATA_POLY_MOE_FUSED=1, STRATA_POLY_QSA_TOPK=1024, STRATA_QWEN4_BELL=1, STRATA_QWEN4_PLE_PREFETCH=1, STRATA_QWEN4_PLE_TRIM=1, STRATA_WDDM_MARGIN_MIB=384`

| Context | Prompt Tokens | Prefill (tok/s) | vs Base | Decode (tok/s) | vs Base | VRAM Expert Hit | CPU Expert (ms/tok) | Drafts Accepted | Output Hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 64k | 65,536 | 1437.1 | +192.5% | 95.79 | +144.9% | 94.7% | 0.0 | 58/93 | `742be53da2efd2b9` |

## p3r4_tailskip5

- **Date:** 2026-12-13T17:34:10+01:00
- **Git commit:** `d8881bed482da9f40f183faa2735f3aeed8ce26f` (dirty) (`feature/gfx1200-optims`) — [Engine] Phase III Round 3: opt-in STRATA_POLY_QSA_TOPK switch for Qwen4 QSA
- **Model:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`
- **GGUF:** `D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
- **Engine:** `D:\09-AI\00-inference\00-poly-strata\gfx1200-optim\build-rocm-win\strata-poly.exe`
- **ROCm:** `D:\AMD\ROCM\build`
- **Max new tokens:** `128` (greedy)
- **Args:** `--model D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --max-context 131072 --kv q8_0 --threads 8 --vram-reserve-mib 256 --ram-experts-mib -1 --vram-pool --draft-vocab 65536 --lookup 3 --kv nvfp4 --dense-requant q4_k+head --tail-skip 5 --tail-renorm`
- **Env overrides:** `STRATA_POLY_BELL_MULTI=1, STRATA_POLY_FOLLOW_EVERY=32, STRATA_POLY_FULL_GRAPH=1, STRATA_POLY_MOE_FUSED=1, STRATA_POLY_QSA_TOPK=1024, STRATA_QWEN4_BELL=1, STRATA_QWEN4_PLE_PREFETCH=1, STRATA_QWEN4_PLE_TRIM=1, STRATA_WDDM_MARGIN_MIB=384`

| Context | Prompt Tokens | Prefill (tok/s) | vs Base | Decode (tok/s) | vs Base | VRAM Expert Hit | CPU Expert (ms/tok) | Drafts Accepted | Output Hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 64k | 65,536 | 1546.0 | +214.7% | 87.10 | +122.6% | 96.5% | 0.0 | 47/83 | `731bb6241cb9a8e8` |

## Phase III - IQ2_S all-VRAM test

- **Date:** 2026-12-13T17:46:46+01:00
- **Git commit:** `0291cf12757a6a7b5fe126040c1527864bf84827` (`feature/gfx1200-optims`) — [Benchmark] Phase III Round 4: tail-skip 5/6 + tail-renorm 64k screening
- **Model:** `Qwen4-35B-A3B-GSQ-RCO-IQ2_S`
- **GGUF:** `D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf`
- **Engine:** `D:\09-AI\00-inference\00-poly-strata\gfx1200-optim\build-rocm-win\strata-poly.exe`
- **ROCm:** `D:\AMD\ROCM\build`
- **Max new tokens:** `128` (greedy)
- **Args:** `--model D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf --ple-gguf D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf --max-context 131072 --kv nvfp4 --dense-requant q4_k+head --threads 8 --vram-reserve-mib 256 --ram-experts-mib -1 --vram-pool --draft-vocab 65536 --lookup 3`
- **Env overrides:** `STRATA_POLY_BELL_MULTI=1, STRATA_POLY_FOLLOW_EVERY=32, STRATA_POLY_FULL_GRAPH=1, STRATA_POLY_MOE_FUSED=1, STRATA_POLY_QSA_TOPK=1024, STRATA_QWEN4_BELL=1, STRATA_QWEN4_PLE_PREFETCH=1, STRATA_QWEN4_PLE_TRIM=1, STRATA_WDDM_MARGIN_MIB=384`

| Context | Prompt Tokens | Prefill (tok/s) | vs Base | Decode (tok/s) | vs Base | VRAM Expert Hit | CPU Expert (ms/tok) | Drafts Accepted | Output Hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4k | 4,096 | 1741.5 | +430.1% | 118.85 | +247.3% | 100.0% | 0.0 | 68/106 | `24d855c48c9a29e7` |
| 8k | 8,192 | 1819.1 | +395.7% | 157.18 | +303.8% | 100.0% | 0.0 | 78/94 | `4ff1ea269784ffbf` |
| 16k | 16,384 | 1882.4 | +369.3% | 118.30 | +249.2% | 100.0% | 0.0 | 66/107 | `e28e8692c7ddc7ab` |
| 32k | 32,768 | 1884.1 | +329.1% | 115.35 | +266.3% | 100.0% | 0.0 | 62/92 | `1108484b38dc2736` |
| 64k | 65,536 | 1842.8 | +275.1% | 111.95 | +186.2% | 100.0% | 0.0 | 61/90 | `6ef2e602984a62ed` |
| 96k | 98,304 | 1701.9 | 57.76 | 124.11 | 128 | 100.0% | 0.0 | 72/96 | `227db36c05268ddc` |

## Phase III - IQ3_XXS sweep

- **Date:** 2026-12-13T18:11:37+01:00
- **Git commit:** `0291cf12757a6a7b5fe126040c1527864bf84827` (dirty) (`feature/gfx1200-optims`) — [Benchmark] Phase III Round 4: tail-skip 5/6 + tail-renorm 64k screening
- **Model:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`
- **GGUF:** `D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
- **Engine:** `D:\09-AI\00-inference\00-poly-strata\gfx1200-optim\build-rocm-win\strata-poly.exe`
- **ROCm:** `D:\AMD\ROCM\build`
- **Max new tokens:** `128` (greedy)
- **Args:** `--model D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --max-context 131072 --kv q8_0 --threads 8 --vram-reserve-mib 256 --ram-experts-mib -1 --vram-pool --draft-vocab 65536 --lookup 3 --kv nvfp4 --dense-requant q4_k+head --tail-skip 5 --tail-renorm`
- **Env overrides:** `STRATA_POLY_BELL_MULTI=1, STRATA_POLY_FOLLOW_EVERY=32, STRATA_POLY_FULL_GRAPH=1, STRATA_POLY_MOE_FUSED=1, STRATA_POLY_QSA_TOPK=1024, STRATA_QWEN4_BELL=1, STRATA_QWEN4_PLE_PREFETCH=1, STRATA_QWEN4_PLE_TRIM=1, STRATA_WDDM_MARGIN_MIB=384`

| Context | Prompt Tokens | Prefill (tok/s) | vs Base | Decode (tok/s) | vs Base | VRAM Expert Hit | CPU Expert (ms/tok) | Drafts Accepted | Output Hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4k | 4,096 | 543.2 | +65.4% | 55.57 | +62.4% | 37.0% | 0.2 | 40/59 | `265a7d1897243a40` |
| 8k | 8,192 | 1175.8 | +220.4% | 58.20 | +49.5% | 42.4% | 0.1 | 45/71 | `50091048c8f482f1` |
| 16k | 16,384 | 1310.5 | +226.7% | 57.95 | +71.0% | 41.5% | 0.1 | 40/54 | `7bf6fc5d6fcffedc` |

## Phase III - IQ3_XXS Final

- **Date:** 2026-12-13T18:38:42+01:00
- **Git commit:** `0291cf12757a6a7b5fe126040c1527864bf84827` (dirty) (`feature/gfx1200-optims`) — [Benchmark] Phase III Round 4: tail-skip 5/6 + tail-renorm 64k screening
- **Model:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`
- **GGUF:** `D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
- **Engine:** `D:\09-AI\00-inference\00-poly-strata\gfx1200-optim\build-rocm-win\strata-poly.exe`
- **ROCm:** `D:\AMD\ROCM\build`
- **Max new tokens:** `128` (greedy)
- **Args:** `--model D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --max-context 131072 --kv q8_0 --threads 8 --vram-reserve-mib 256 --ram-experts-mib -1 --vram-pool --draft-vocab 65536 --lookup 3 --kv nvfp4 --dense-requant q4_k+head --tail-skip 5 --tail-renorm`
- **Env overrides:** `STRATA_POLY_BELL_MULTI=1, STRATA_POLY_FOLLOW_EVERY=32, STRATA_POLY_FULL_GRAPH=1, STRATA_POLY_MOE_FUSED=1, STRATA_POLY_QSA_TOPK=1024, STRATA_QWEN4_BELL=1, STRATA_QWEN4_PLE_PREFETCH=1, STRATA_QWEN4_PLE_TRIM=1, STRATA_WDDM_MARGIN_MIB=384`

| Context | Prompt Tokens | Prefill (tok/s) | vs Base | Decode (tok/s) | vs Base | VRAM Expert Hit | CPU Expert (ms/tok) | Drafts Accepted | Output Hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4k | 4,096 | 1140.4 | +247.2% | 147.69 | +331.6% | 93.6% | 0.0 | 91/92 | `e9147ad15eaa6e88` |
| 8k | 8,192 | 1347.0 | +267.0% | 144.89 | +272.2% | 94.2% | 0.0 | 91/94 | `c44c6c5e9ce1fab6` |
| 16k | 16,384 | 1436.9 | +258.2% | 50.75 | +49.8% | 92.2% | 0.0 | 1/2 | `9e6bc29f3463575c` |
| 32k | 32,768 | 1478.7 | +236.8% | 65.65 | +108.5% | 92.9% | 0.0 | 32/54 | `4079ea567591ed68` |
| 64k | 65,536 | 1473.0 | +199.8% | 94.65 | +141.9% | 94.3% | 0.0 | 60/94 | `62d661dc52315f76` |

## p3r5_gr_fast_64k

- **Date:** 2026-12-14T20:53:04+01:00
- **Git commit:** `760d28fc05b3d9d804fac668bc4064274b01dfce` (dirty) (`feature/gfx1200-optims`) — [Engine] fix STRATA_POLY_FOLLOW_EVERY throttling settle_swaps()/follow(0)
- **Model:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`
- **GGUF:** `D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
- **Engine:** `D:\09-AI\00-inference\00-poly-strata\gfx1200-optim\build-rocm-win\strata-poly.exe`
- **ROCm:** `D:\AMD\ROCM\build`
- **Max new tokens:** `128` (greedy)
- **Args:** `--model D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --max-context 131072 --kv q8_0 --threads 8 --vram-reserve-mib 256 --ram-experts-mib -1 --vram-pool --draft-vocab 65536 --lookup 3 --kv nvfp4 --dense-requant q4_k+head --tail-skip 5 --tail-renorm`
- **Env overrides:** `STRATA_POLY_BELL_MULTI=1, STRATA_POLY_FOLLOW_EVERY=32, STRATA_POLY_FULL_GRAPH=1, STRATA_POLY_GR_FAST=1, STRATA_POLY_MOE_FUSED=1, STRATA_POLY_QSA_TOPK=1024, STRATA_QWEN4_BELL=1, STRATA_QWEN4_PLE_PREFETCH=1, STRATA_QWEN4_PLE_TRIM=1, STRATA_WDDM_MARGIN_MIB=384`

| Context | Prompt Tokens | Prefill (tok/s) | vs Base | Decode (tok/s) | vs Base | VRAM Expert Hit | CPU Expert (ms/tok) | Drafts Accepted | Output Hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 64k | 65,536 | 1239.4 | +152.3% | 72.80 | +86.1% | 94.4% | 0.0 | 57/85 | `8efda2797a12ad6a` |

## p3r5_gr_fast0_4k

- **Date:** 2026-12-14T20:55:52+01:00
- **Git commit:** `760d28fc05b3d9d804fac668bc4064274b01dfce` (dirty) (`feature/gfx1200-optims`) — [Engine] fix STRATA_POLY_FOLLOW_EVERY throttling settle_swaps()/follow(0)
- **Model:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`
- **GGUF:** `D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
- **Engine:** `D:\09-AI\00-inference\00-poly-strata\gfx1200-optim\build-rocm-win\strata-poly.exe`
- **ROCm:** `D:\AMD\ROCM\build`
- **Max new tokens:** `128` (greedy)
- **Args:** `--model D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --max-context 131072 --kv q8_0 --threads 8 --vram-reserve-mib 256 --ram-experts-mib -1 --vram-pool --draft-vocab 65536 --lookup 3 --kv nvfp4 --dense-requant q4_k+head --tail-skip 5 --tail-renorm`
- **Env overrides:** `STRATA_POLY_BELL_MULTI=1, STRATA_POLY_FOLLOW_EVERY=32, STRATA_POLY_FULL_GRAPH=1, STRATA_POLY_GR_FAST=0, STRATA_POLY_MOE_FUSED=1, STRATA_POLY_QSA_TOPK=1024, STRATA_QWEN4_BELL=1, STRATA_QWEN4_PLE_PREFETCH=1, STRATA_QWEN4_PLE_TRIM=1, STRATA_WDDM_MARGIN_MIB=384`

| Context | Prompt Tokens | Prefill (tok/s) | vs Base | Decode (tok/s) | vs Base | VRAM Expert Hit | CPU Expert (ms/tok) | Drafts Accepted | Output Hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4k | 4,096 | 1531.0 | +366.1% | 165.47 | +383.5% | 96.9% | 0.0 | 91/95 | `e9147ad15eaa6e88` |

## p3r5_gr_fast1_4k

- **Date:** 2026-12-14T20:56:44+01:00
- **Git commit:** `760d28fc05b3d9d804fac668bc4064274b01dfce` (dirty) (`feature/gfx1200-optims`) — [Engine] fix STRATA_POLY_FOLLOW_EVERY throttling settle_swaps()/follow(0)
- **Model:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`
- **GGUF:** `D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
- **Engine:** `D:\09-AI\00-inference\00-poly-strata\gfx1200-optim\build-rocm-win\strata-poly.exe`
- **ROCm:** `D:\AMD\ROCM\build`
- **Max new tokens:** `128` (greedy)
- **Args:** `--model D:/40-49 Assets/44 AI Models/Qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --max-context 131072 --kv q8_0 --threads 8 --vram-reserve-mib 256 --ram-experts-mib -1 --vram-pool --draft-vocab 65536 --lookup 3 --kv nvfp4 --dense-requant q4_k+head --tail-skip 5 --tail-renorm`
- **Env overrides:** `STRATA_POLY_BELL_MULTI=1, STRATA_POLY_FOLLOW_EVERY=32, STRATA_POLY_FULL_GRAPH=1, STRATA_POLY_GR_FAST=1, STRATA_POLY_MOE_FUSED=1, STRATA_POLY_QSA_TOPK=1024, STRATA_QWEN4_BELL=1, STRATA_QWEN4_PLE_PREFETCH=1, STRATA_QWEN4_PLE_TRIM=1, STRATA_WDDM_MARGIN_MIB=384`

| Context | Prompt Tokens | Prefill (tok/s) | vs Base | Decode (tok/s) | vs Base | VRAM Expert Hit | CPU Expert (ms/tok) | Drafts Accepted | Output Hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4k | 4,096 | 1532.0 | +366.4% | 169.11 | +394.2% | 96.9% | 0.0 | 91/93 | `e9147ad15eaa6e88` |

## REAP-50pct Q2_K 16k test

- **Date:** 2026-12-14T21:36:58+01:00
- **Git commit:** `760d28fc05b3d9d804fac668bc4064274b01dfce` (dirty) (`feature/gfx1200-optims`) — [Engine] fix STRATA_POLY_FOLLOW_EVERY throttling settle_swaps()/follow(0)
- **Model:** `Qwen4-35B-A3B-REAP-50pct-Q2_K`
- **GGUF:** `D:/40-49 Assets/44 AI Models/Qwen4/Mubit-Qwen4-35B-A3B-CodeSec-REAP-50pct.Q2_K.gguf`
- **Engine:** `D:\09-AI\00-inference\00-poly-strata\gfx1200-optim\build-rocm-win\strata-poly.exe`
- **ROCm:** `D:\AMD\ROCM\build`
- **Max new tokens:** `128` (greedy)
- **Args:** `--model D:/40-49 Assets/44 AI Models/Qwen4/Mubit-Qwen4-35B-A3B-CodeSec-REAP-50pct.Q2_K.gguf --max-context 131072 --kv nvfp4 --dense-requant q4_k+head --threads 8 --vram-reserve-mib 256 --ram-experts-mib -1 --vram-pool --draft-vocab 65536 --lookup 3`
- **Env overrides:** `STRATA_POLY_BELL_MULTI=1, STRATA_POLY_FOLLOW_EVERY=32, STRATA_POLY_FULL_GRAPH=1, STRATA_POLY_GR_FAST=1, STRATA_POLY_MOE_FUSED=1, STRATA_POLY_QSA_TOPK=1024, STRATA_QWEN4_BELL=1, STRATA_QWEN4_PLE_PREFETCH=1, STRATA_QWEN4_PLE_TRIM=1, STRATA_WDDM_MARGIN_MIB=384`

| Context | Prompt Tokens | Prefill (tok/s) | vs Base | Decode (tok/s) | vs Base | VRAM Expert Hit | CPU Expert (ms/tok) | Drafts Accepted | Output Hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 16k | 16,384 | 1900.9 | +373.9% | 95.87 | +183.0% | 100.0% | 0.0 | 2/10 | `b2ffec015ef52077` |

## REAP-50pct Q2_K + DFlash2-Q8 16k

- **Date:** 2026-12-14T21:41:08+01:00
- **Git commit:** `760d28fc05b3d9d804fac668bc4064274b01dfce` (dirty) (`feature/gfx1200-optims`) — [Engine] fix STRATA_POLY_FOLLOW_EVERY throttling settle_swaps()/follow(0)
- **Model:** `Qwen4-35B-A3B-REAP-50pct-Q2_K`
- **GGUF:** `D:/40-49 Assets/44 AI Models/Qwen4/Mubit-Qwen4-35B-A3B-CodeSec-REAP-50pct.Q2_K.gguf`
- **Engine:** `D:\09-AI\00-inference\00-poly-strata\gfx1200-optim\build-rocm-win\strata-poly.exe`
- **ROCm:** `D:\AMD\ROCM\build`
- **Max new tokens:** `128` (greedy)
- **Args:** `--model D:/40-49 Assets/44 AI Models/Qwen4/Mubit-Qwen4-35B-A3B-CodeSec-REAP-50pct.Q2_K.gguf --max-context 131072 --kv nvfp4 --dense-requant q4_k+head --threads 8 --vram-reserve-mib 256 --ram-experts-mib -1 --vram-pool --draft-vocab 65536 --lookup 3 --dflash2 D:/40-49 Assets/44 AI Models/Qwen4/dflash2-Qwen4-35B-A3B-Q8_0.gguf`
- **Env overrides:** `STRATA_POLY_BELL_MULTI=1, STRATA_POLY_FOLLOW_EVERY=32, STRATA_POLY_FULL_GRAPH=1, STRATA_POLY_GR_FAST=1, STRATA_POLY_MOE_FUSED=1, STRATA_POLY_QSA_TOPK=1024, STRATA_QWEN4_BELL=1, STRATA_QWEN4_PLE_PREFETCH=1, STRATA_QWEN4_PLE_TRIM=1, STRATA_WDDM_MARGIN_MIB=384`

| Context | Prompt Tokens | Prefill (tok/s) | vs Base | Decode (tok/s) | vs Base | VRAM Expert Hit | CPU Expert (ms/tok) | Drafts Accepted | Output Hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 16k | 16,384 | 1894.5 | +372.3% | 88.85 | +162.2% | 100.0% | 0.0 | 27/77 | `b2ffec015ef52077` |

## REAP-50pct Q2_K SuffixDrafter w8 16k

- **Date:** 2026-12-14T21:55:23+01:00
- **Git commit:** `760d28fc05b3d9d804fac668bc4064274b01dfce` (dirty) (`feature/gfx1200-optims`) — [Engine] fix STRATA_POLY_FOLLOW_EVERY throttling settle_swaps()/follow(0)
- **Model:** `Qwen4-35B-A3B-REAP-50pct-Q2_K`
- **GGUF:** `D:/40-49 Assets/44 AI Models/Qwen4/Mubit-Qwen4-35B-A3B-CodeSec-REAP-50pct.Q2_K.gguf`
- **Engine:** `D:\09-AI\00-inference\00-poly-strata\gfx1200-optim\build-rocm-win\strata-poly.exe`
- **ROCm:** `D:\AMD\ROCM\build`
- **Max new tokens:** `128` (greedy)
- **Args:** `--model D:/40-49 Assets/44 AI Models/Qwen4/Mubit-Qwen4-35B-A3B-CodeSec-REAP-50pct.Q2_K.gguf --max-context 131072 --kv nvfp4 --dense-requant q4_k+head --threads 8 --vram-reserve-mib 256 --ram-experts-mib -1 --vram-pool --draft-vocab 65536 --lookup 3 --window 8`
- **Env overrides:** `STRATA_POLY_BELL_MULTI=1, STRATA_POLY_FOLLOW_EVERY=32, STRATA_POLY_FULL_GRAPH=1, STRATA_POLY_GR_FAST=1, STRATA_POLY_MOE_FUSED=1, STRATA_POLY_QSA_TOPK=1024, STRATA_QWEN4_BELL=1, STRATA_QWEN4_PLE_PREFETCH=1, STRATA_QWEN4_PLE_TRIM=1, STRATA_WDDM_MARGIN_MIB=384`

| Context | Prompt Tokens | Prefill (tok/s) | vs Base | Decode (tok/s) | vs Base | VRAM Expert Hit | CPU Expert (ms/tok) | Drafts Accepted | Output Hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 16k | 16,384 | 1949.9 | +386.1% | 99.11 | +192.5% | 100.0% | 0.0 | 2/10 | `b2ffec015ef52077` |

