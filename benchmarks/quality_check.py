#!/usr/bin/env python3
"""Phase III quality guardrail: 64k Needle-in-a-Haystack + coherence check."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "terminal" / "tools"))
import strata_tokenizer as ST  # type: ignore


def build_needle_prompt(tok: ST.Tokenizer, length: int = 65536) -> Path:
    master = json.loads((REPO_ROOT / "benchmarks" / "prompts" / "corpus_tokens_98304.json").read_text(encoding="utf-8"))
    corpus = master["corpus_ids"]
    needle_ids = list(tok.encode("\n\n[ARCHIVAL RECORD] The secret calibration code for Project Helios is 7492-ALPHA-813.\n\n"))
    query_ids = list(tok.encode(
        "\n\nQuestion: What is the exact secret calibration code for Project Helios mentioned earlier? "
        "State the exact code first, then give one concise sentence summarizing the code above.\nAnswer:"
    ))
    body_len = length - len(needle_ids) - len(query_ids)
    half = body_len // 2
    body = corpus[-body_len:]
    prompt_ids = body[:half] + needle_ids + body[half:] + query_ids
    pfile = REPO_ROOT / "benchmarks" / "prompts" / f"needle_{length // 1024}k.txt"
    pfile.write_text(",".join(str(x) for x in prompt_ids), encoding="utf-8")
    return pfile


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--length", type=int, default=65536)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--specs", nargs="+", default=["base", "q5_k", "q5_k+head", "q4_k+head"])
    args = ap.parse_args()

    cfg = json.loads((REPO_ROOT / "qwen4-gfx1200.json").read_text(encoding="utf-8"))
    tok = ST.Tokenizer.from_dir(Path(cfg["tokenizer"]))
    pfile = build_needle_prompt(tok, args.length)
    print(f"Built {pfile} ({args.length} tokens, needle at 50% depth)", flush=True)

    exe = Path(cfg["exe"])
    env = os.environ.copy()
    env.update({k: str(v) for k, v in cfg.get("env", {}).items()})
    base = list(cfg["args"])

    for spec in args.specs:
        run_args = base if spec == "base" else base + ["--dense-requant", spec]
        cmd = [str(exe), *run_args, "--tokens", f"@{pfile}", "--max-new", str(args.max_new)]
        p = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if p.returncode != 0:
            print(f">>> {spec:<10s} | FAILED rc={p.returncode}", flush=True)
            continue
        out_line = p.stdout.strip().splitlines()[-1].strip() if p.stdout.strip() else ""
        ids = [int(x) for x in re.findall(r"\d+", out_line)]
        text = tok.decode(ids).strip()
        status = "PASS" if "7492-ALPHA-813" in text else "FAIL"
        print(f">>> {spec:<10s} | NEEDLE={status} | {text[:220]!r}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
