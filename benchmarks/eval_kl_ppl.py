#!/usr/bin/env python3
"""Fast Phase III quality scorecard: exact PPL, KL Divergence, and Top-1 agreement vs Phase II Final.

Uses build-rocm-win/poly_logits_dump.exe (--format jsonl --top-k 128) on prompt_tail_8192.txt
evaluated at positions [4096, 4608) so QSA sparse attention is active.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DUMP_EXE = REPO_ROOT / "build-rocm-win" / "poly_logits_dump.exe"
PROMPT_FILE = REPO_ROOT / "benchmarks" / "prompts" / "prompt_tail_8192.txt"


def run_dump(model: str, env_base: dict[str, str], extra_args: list[str], extra_env: dict[str, str], out_file: Path) -> list[dict]:
    cmd = [
        str(DUMP_EXE),
        model,
        "--tokens", f"@{PROMPT_FILE}",
        "--max-context", "8192",
        "--prompt-batch", "256",
        "--chunk-size", "256",
        "--stage-ahead", "0",
        "--no-graphs",
        "--eval-from", "4096",
        "--eval-count", "512",
        "--format", "jsonl",
        "--top-k", "128",
        "--threads", "8",
        "--vram-reserve-mib", "2048",
        "--ram-experts-mib", "-1",
        "--out", str(out_file),
        *extra_args,
    ]
    env = env_base.copy()
    env.update(extra_env)
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"poly_logits_dump failed (rc={p.returncode}): {p.stderr[-400:]}")
    return [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines() if line.strip()]


def score(base_recs: list[dict], var_recs: list[dict]) -> tuple[float, float, float]:
    """Return (ppl, mean_kl_vs_base, top1_agree_pct)."""
    nll = 0.0
    n_nll = 0
    kl_sum = 0.0
    top1_ok = 0
    n = min(len(base_recs), len(var_recs))
    for b, v in zip(base_recs[:n], var_recs[:n]):
        if v.get("target_token_id", -1) >= 0 and math.isfinite(v["target_logp"]):
            nll += -v["target_logp"]
            n_nll += 1
        if b["topk_ids"] and v["topk_ids"] and b["topk_ids"][0] == v["topk_ids"][0]:
            top1_ok += 1
        # KL(P_base || P_var) over base top-K + tail
        v_map = dict(zip(v["topk_ids"], v["topk_logps"]))
        # Floor for tokens outside variant's top-K: min(v_topk_logp) - 2.0
        v_floor = (min(v["topk_logps"]) - 2.0) if v["topk_logps"] else -30.0
        kl = 0.0
        for tid, bp_log in zip(b["topk_ids"], b["topk_logps"]):
            p = math.exp(bp_log)
            vq_log = v_map.get(tid, v_floor)
            kl += p * (bp_log - vq_log)
        kl_sum += max(0.0, kl)
    ppl = math.exp(nll / max(1, n_nll))
    return ppl, kl_sum / max(1, n), 100.0 * top1_ok / max(1, n)


def main() -> int:
    cfg = json.loads((REPO_ROOT / "qwen4-gfx1200.json").read_text(encoding="utf-8"))
    model = cfg["model"]
    env_base = os.environ.copy()
    env_base.update({k: str(v) for k, v in cfg.get("env", {}).items()})

    variants = [
        ("Phase II Final (q8_0)",          ["--kv", "q8_0"],                                          {}),
        ("R1: q4_k+head (q8_0)",           ["--kv", "q8_0", "--dense-requant", "q4_k+head"],          {}),
        ("R2: nvfp4 only",                 ["--kv", "nvfp4"],                                         {}),
        ("R2: nvfp4 + q4_k+head",          ["--kv", "nvfp4", "--dense-requant", "q4_k+head"],         {}),
        ("R3: nvfp4 + q4_k+head + k1024",  ["--kv", "nvfp4", "--dense-requant", "q4_k+head"],         {"STRATA_POLY_QSA_TOPK": "1024"}),
        ("R3: nvfp4 + q4_k+head + k512",   ["--kv", "nvfp4", "--dense-requant", "q4_k+head"],         {"STRATA_POLY_QSA_TOPK": "512"}),
    ]

    with tempfile.TemporaryDirectory() as td:
        base_recs = None
        base_ppl = 0.0
        print(f"{'Variant':<32s} | {'PPL':>7s} | {'dPPL':>7s} | {'KL':>8s} | {'Top1':>6s}", flush=True)
        print("-" * 72, flush=True)
        for i, (name, args, extra_env) in enumerate(variants):
            out_file = Path(td) / f"v{i}.jsonl"
            recs = run_dump(model, env_base, args, extra_env, out_file)
            if base_recs is None:
                base_recs = recs
                ppl, kl, top1 = score(base_recs, recs)
                base_ppl = ppl
                print(f"{name:<32s} | {ppl:7.3f} | {'0.00%':>7s} | {kl:8.5f} | {top1:5.1f}%", flush=True)
            else:
                ppl, kl, top1 = score(base_recs, recs)
                dppl = 100.0 * (ppl - base_ppl) / base_ppl
                print(f"{name:<32s} | {ppl:7.3f} | {dppl:+6.2f}% | {kl:8.5f} | {top1:5.1f}%", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
