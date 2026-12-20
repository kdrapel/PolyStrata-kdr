"""Realistic ~4k-token C++ code-review benchmark & profiler for NemoChonk UD-Q2_K_XL (No-MTP).

Uses engine/src/poly/expert_card.cpp wrapped in NemoChonk's chat template
(terminal/serve/mistral_nemochonk.jinja), tokenized with NemoChonk's Tekken tokenizer.
Supports --profile (STRATA_NEMO_PROFILE=1), --window N, and --max-new N.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC_FILE = ROOT / "engine" / "src" / "poly" / "expert_card.cpp"
ENGINE = ROOT / "build-rocm-win" / "strata-poly.exe"
MODEL = r"D:\40-49 Assets\44 AI Models\Mistral5\NemoChonk-Nano-95B-A7B-Preview-UD-Q2_K_XL.gguf"
TOKENIZER_DIR = r"D:\40-49 Assets\44 AI Models\Mistral5\tokenizer-nemochonk\tokenizer"
TEMPLATE_PATH = ROOT / "terminal" / "serve" / "mistral_nemochonk.jinja"
PROFILE = ROOT / "nemochonk-expert-profile.bin"
ROCM_BIN = r"D:\AMD\ROCM\build\bin"


def load_tokenizer():
    sys.path.insert(0, str(ROOT / "terminal"))
    from serve.server import load_tokenizer as server_load_tokenizer
    tok = server_load_tokenizer(Path(TOKENIZER_DIR))
    return tok.encode, tok.decode


def build_prompt() -> str:
    sys.path.insert(0, str(ROOT / "terminal"))
    from serve.frontend import ChatTemplate
    code = SRC_FILE.read_text(encoding="utf-8")
    user_msg = (
        "Review this C++ file from our inference engine for concurrency, memory-safety, "
        "and performance issues. Give concrete, prioritized recommendations.\n\n"
        f"```cpp\n{code}\n```\n"
    )
    tpl = ChatTemplate(TEMPLATE_PATH)
    return tpl.render([{"role": "user", "content": user_msg}], reasoning_effort="low")


def run_once(label: str, token_ids: list[int], *, window: int, lookup: int, max_new: int,
             prof_mode: int = 0, overlap: str = "0"):
    env = os.environ.copy()
    env["PATH"] = ROCM_BIN + os.pathsep + env.get("PATH", "")
    env["STRATA_NEMO_STREAM_MIN_USES"] = "4"
    env["STRATA_NEMO_STAGE_MB"] = "256"
    env["STRATA_COLD_POOL"] = "1"
    env["STRATA_WDDM_MARGIN_MIB"] = "64"
    env["STRATA_NEMO_DECODE_OVERLAP"] = overlap
    if prof_mode:
        env["STRATA_NEMO_PROFILE"] = str(prof_mode)
    else:
        env.pop("STRATA_NEMO_PROFILE", None)

    tok_arg = ",".join(str(t) for t in token_ids)
    cmd = [
        str(ENGINE),
        "--model", MODEL,
        "--max-context", "65536",
        "--prompt-batch", "1024",
        "--ram-experts-mib", "14336",
        "--vram-reserve-mib", "512",
        "--threads", "8",
        "--expert-profile", str(PROFILE),
        "--window", str(window),
        "--lookup", str(lookup),
        "--tokens", tok_arg,
        "--max-new", str(max_new),
    ]
    print(f"\n=== {label} (window={window}, lookup={lookup}, max_new={max_new}, prof={prof_mode}, overlap={overlap}) ===")
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"FAILED (rc={proc.returncode})")
        print(proc.stderr[-1500:])
        print(proc.stdout[-500:])
        return None
    err_lines = [ln.strip() for ln in proc.stderr.splitlines() if ln.strip()]
    for ln in err_lines:
        if any(k in ln for k in ("loaded in", "prompt ", "VRAM pressure guard", "expert cache", "nemo prof")):
            print("  " + ln)
    out_lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    ids = []
    if out_lines and re.fullmatch(r"\d+(,\d+)*", out_lines[-1]):
        ids = [int(x) for x in out_lines[-1].split(",")]
    return {"stderr": proc.stderr, "ids": ids}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", action="store_true", help="Run STRATA_NEMO_PROFILE=1 instrumentation pass")
    ap.add_argument("--window", type=int, default=None, help="Verify window size (default: 1 with --profile, else 4)")
    ap.add_argument("--lookup", type=int, default=3, help="Prompt lookup n-gram length (default: 3)")
    ap.add_argument("--max-new", type=int, default=128, help="Generated tokens (default: 128)")
    ap.add_argument("--overlap", default="0", help="STRATA_NEMO_DECODE_OVERLAP value (default: 0)")
    args = ap.parse_args()

    window = args.window if args.window is not None else (1 if args.profile else 4)
    encode, decode = load_tokenizer()
    prompt = build_prompt()
    enc = encode(prompt)
    ids = enc.ids if hasattr(enc, "ids") else list(enc)
    print(f"Source file: {SRC_FILE.name} ({SRC_FILE.stat().st_size} bytes)")
    print(f"Chat-templated prompt tokens: {len(ids)}")
    if len(",".join(str(t) for t in ids)) > 30000:
        print(f"ERROR: --tokens string exceeds Windows cmdline limit")
        sys.exit(2)

    if args.profile:
        r = run_once("PROFILE", ids, window=window, lookup=0 if window == 1 else args.lookup,
                     max_new=min(args.max_new, 64), prof_mode=1, overlap=args.overlap)
    else:
        r = run_once("BASELINE", ids, window=window, lookup=0 if window == 1 else args.lookup,
                     max_new=args.max_new, prof_mode=0, overlap=args.overlap)
    if r and r["ids"]:
        print(f"\nDecoded preview (first 300 chars):\n{decode(r['ids'])[:300]!r}")


if __name__ == "__main__":
    main()
