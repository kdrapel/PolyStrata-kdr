#!/usr/bin/env python3
"""
Repeatable context-sweep benchmark runner for strata-poly.

Records prefill & decode throughput, expert cache stats, full model/GGUF/CLI
parameters, and the exact git commit hash into:
  - benchmarks/results.json
  - benchmarks/BENCHMARK_LOG.md

Example:
  python benchmarks/run_bench.py --phase "Phase I - Round 1"
  python benchmarks/run_bench.py --phase "Phase I - Round 2" --lengths 4096 8192 16384 32768 65536 98304
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = REPO_ROOT / "benchmarks"
PROMPT_DIR = BENCH_DIR / "prompts"
RESULTS_JSON = BENCH_DIR / "results.json"
LOG_MD = BENCH_DIR / "BENCHMARK_LOG.md"
DEFAULT_PROFILE = REPO_ROOT / "qwen4-gfx1200.json"

DEFAULT_LENGTHS = [4096, 8192, 16384, 32768, 65536, 98304]

SUFFIX_TEXT = (
    "\n\nBased on the technical documentation and source code above, write a "
    "detailed, thorough engineering summary covering the architecture, memory "
    "layout, and key design trade-offs.\n\nSummary:\n"
)

SUMMARY_RE = re.compile(
    r"prompt\s+(?P<prompt_tokens>\d+)\s+tokens\s+(?P<prefill_tok_s>[0-9.]+)\s+tok/s,\s+"
    r"generated\s+(?P<generated_tokens>\d+)\s+tokens\s+(?P<decode_tok_s>[0-9.]+)\s+tok/s\s+\((?P<finish>[^)]+)\);\s+"
    r"experts from VRAM\s+(?P<vram_hit_pct>[0-9.]+)%,\s+"
    r"CPU experts\s+(?P<cpu_ms>[0-9.]+)\s+ms/token,\s+"
    r"router wait\s+(?P<router_wait_ms>[0-9.]+)\s+ms/token,\s+"
    r"(?P<swapped>\d+)\s+experts swapped into VRAM,\s+"
    r"(?P<ahead_sent>\d+)\s+experts uploaded ahead for\s+(?P<ahead_used>\d+)\s+uses,\s+"
    r"(?P<left_out>\d+)\s+left out,\s+"
    r"(?P<draft_right>\d+)\s+of\s+(?P<draft_total>\d+)\s+guessed tokens right"
)


def git_info() -> dict[str, Any]:
    def run_git(*args: str) -> str:
        p = subprocess.run(
            ["git", *args],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        return p.stdout.strip()

    full_hash = run_git("rev-parse", "HEAD")
    short_hash = run_git("rev-parse", "--short=12", "HEAD")
    subject = run_git("log", "-1", "--pretty=%s")
    branch = run_git("rev-parse", "--abbrev-ref", "HEAD")
    dirty = bool(run_git("status", "--porcelain", "--untracked-files=no"))
    return {
        "hash": full_hash,
        "short": short_hash,
        "branch": branch,
        "subject": subject,
        "tracked_dirty": dirty,
    }


def ensure_prompts(tokenizer_dir: Path, lengths: list[int], prompt_mode: str = "tail") -> dict[int, Path]:
    PROMPT_DIR.mkdir(parents=True, exist_ok=True)
    max_len = max(max(lengths), max(DEFAULT_LENGTHS))
    master_file = PROMPT_DIR / f"corpus_tokens_{max_len}.json"

    if master_file.exists():
        data = json.loads(master_file.read_text(encoding="utf-8"))
        corpus_ids: list[int] = data["corpus_ids"]
        suffix_ids: list[int] = data["suffix_ids"]
    else:
        sys.path.insert(0, str(REPO_ROOT / "terminal" / "tools"))
        import strata_tokenizer as ST  # type: ignore

        if not (tokenizer_dir / "vocab.json").exists():
            raise FileNotFoundError(f"vocab.json not found in {tokenizer_dir}")
        tok = ST.Tokenizer.from_dir(tokenizer_dir)
        suffix_ids = list(tok.encode(SUFFIX_TEXT))

        # Build a non-repeating corpus from repo docs and engine sources
        source_files: list[Path] = []
        source_files.extend(sorted((REPO_ROOT / "docs").glob("*.md")))
        source_files.extend(sorted((REPO_ROOT / "engine" / "src" / "poly").glob("*.cpp")))
        source_files.extend(sorted((REPO_ROOT / "engine" / "src" / "poly").glob("*.cu")))
        source_files.extend(sorted((REPO_ROOT / "engine" / "include" / "strata").rglob("*.hpp")))

        corpus_ids = []
        used_files: list[str] = []
        target_needed = max_len - len(suffix_ids)
        for sf in source_files:
            if len(corpus_ids) >= target_needed:
                break
            try:
                text = sf.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            header = f"\n### FILE: {sf.relative_to(REPO_ROOT).as_posix()}\n"
            ids = list(tok.encode(header + text))
            corpus_ids.extend(ids)
            used_files.append(sf.relative_to(REPO_ROOT).as_posix())

        if len(corpus_ids) < target_needed:
            raise RuntimeError(
                f"Corpus only produced {len(corpus_ids)} tokens, need {target_needed}"
            )
        corpus_ids = corpus_ids[:target_needed]
        master_file.write_text(
            json.dumps(
                {
                    "tokenizer": str(tokenizer_dir),
                    "max_len": max_len,
                    "suffix_text": SUFFIX_TEXT,
                    "suffix_ids": suffix_ids,
                    "source_files": used_files,
                    "corpus_ids": corpus_ids,
                }
            ),
            encoding="utf-8",
        )

    prompt_files: dict[int, Path] = {}
    for n in lengths:
        fname = f"prompt_tail_{n}.txt" if prompt_mode == "tail" else f"prompt_{n}.txt"
        pf = PROMPT_DIR / fname
        if not pf.exists():
            prefix_n = n - len(suffix_ids)
            if prefix_n < 0 or prefix_n > len(corpus_ids):
                raise ValueError(f"Cannot build prompt of length {n} (corpus={len(corpus_ids)})")
            body = corpus_ids[-prefix_n:] if (prompt_mode == "tail" and prefix_n > 0) else corpus_ids[:prefix_n]
            toks = body + suffix_ids
            assert len(toks) == n
            pf.write_text(",".join(str(x) for x in toks), encoding="utf-8")
        prompt_files[n] = pf
    return prompt_files


def probe_gpu(build_dir: Path, env: dict[str, str]) -> dict[str, Any]:
    dev_exe = build_dir / "strata-device.exe"
    if not dev_exe.exists():
        return {}
    p = subprocess.run(
        [str(dev_exe), "--list-devices"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    return {"list_devices": (p.stdout + p.stderr).strip()}


def _sys_ram_mib() -> tuple[int, int]:
    """Return (used_mib, total_mib) of physical system RAM on Windows (0, 0 on failure)."""
    try:
        import ctypes
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(st)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            total = int(st.ullTotalPhys // (1024 * 1024))
            used = int((st.ullTotalPhys - st.ullAvailPhys) // (1024 * 1024))
            return used, total
    except Exception:
        pass
    return 0, 0


def run_single(
    exe: Path,
    base_args: list[str],
    prompt_file: Path,
    length: int,
    max_new: int,
    env: dict[str, str],
    cwd: Path,
) -> dict[str, Any]:
    ram_used_mib, ram_total_mib = _sys_ram_mib()
    cmd = [
        str(exe),
        *base_args,
        "--tokens",
        f"@{prompt_file}",
        "--max-new",
        str(max_new),
    ]
    print(f"\n==> Running {length} tokens (max_new={max_new}) ...", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    wall_s = time.perf_counter() - t0

    if proc.returncode != 0:
        err_lines = [l.strip() for l in proc.stderr.splitlines() if l.strip()]
        err_msg = next(
            (l for l in reversed(err_lines) if "not enough VRAM" in l or "error" in l.lower() or "failed" in l.lower()),
            err_lines[-1] if err_lines else f"exit code {proc.returncode}",
        )
        print(
            f"    {length // 1024:>2d}k: FAILED (exit {proc.returncode}, wall {wall_s:.1f}s) — {err_msg}",
            flush=True,
        )
        return {
            "context_label": f"{length // 1024}k",
            "prompt_tokens": length,
            "status": "error",
            "exit_code": proc.returncode,
            "error": err_msg,
            "stderr_tail": err_lines[-10:],
            "wall_time_s": round(wall_s, 2),
        }

    # Parse stderr summary line
    m = None
    summary_line = ""
    for line in reversed(proc.stderr.splitlines()):
        mm = SUMMARY_RE.search(line)
        if mm:
            m = mm
            summary_line = line.strip()
            break

    if m is None:
        print(proc.stderr[-3000:], file=sys.stderr, flush=True)
        raise RuntimeError(f"Could not parse timing summary for length {length}")

    out_tokens_str = proc.stdout.strip().splitlines()[-1].strip() if proc.stdout.strip() else ""
    out_hash = hashlib.sha256(out_tokens_str.encode("utf-8")).hexdigest()[:16]

    prompt_tokens = int(m.group("prompt_tokens"))
    prefill_tok_s = float(m.group("prefill_tok_s"))
    generated_tokens = int(m.group("generated_tokens"))
    decode_tok_s = float(m.group("decode_tok_s"))

    prefill_ms = (1000.0 * prompt_tokens / prefill_tok_s) if prefill_tok_s > 0 else 0.0
    decode_ms = (
        (1000.0 * max(generated_tokens - 1, 1) / decode_tok_s) if decode_tok_s > 0 else 0.0
    )

    # Extract key startup lines (HIP runtime, expert cache slots, KV format)
    startup_notes: list[str] = []
    for line in proc.stderr.splitlines():
        if any(
            k in line
            for k in (
                "HIP runtime",
                "expert cache",
                "VRAM",
                "kv cache",
                "PLE",
                "hipBLASLt",
                "other programs hold",
                "Windows budgets",
            )
        ):
            startup_notes.append(line.strip())

    other_vram_mib = None
    resident_experts = None
    total_experts = None
    for note in startup_notes:
        mo = re.search(r"other programs hold\s+(\d+)\s+MiB", note)
        if mo:
            other_vram_mib = int(mo.group(1))
        me = re.search(r"(\d+)\s+of\s+(\d+)\s+routed experts in VRAM", note)
        if me:
            resident_experts = int(me.group(1))
            total_experts = int(me.group(2))

    draft_accepted = int(m.group("draft_right"))
    draft_total = int(m.group("draft_total"))
    verify_steps_est = max(1, generated_tokens - draft_accepted)
    ms_per_step = decode_ms / verify_steps_est if decode_ms > 0 else 0.0

    rec = {
        "context_label": f"{length // 1024}k",
        "prompt_tokens": prompt_tokens,
        "status": "ok",
        "prefill_tok_s": prefill_tok_s,
        "prefill_ms": round(prefill_ms, 1),
        "generated_tokens": generated_tokens,
        "decode_tok_s": decode_tok_s,
        "decode_ms": round(decode_ms, 1),
        "verify_steps_est": verify_steps_est,
        "ms_per_step": round(ms_per_step, 2),
        "finish": m.group("finish"),
        "vram_expert_hit_pct": float(m.group("vram_hit_pct")),
        "other_vram_mib": other_vram_mib,
        "resident_experts": resident_experts,
        "total_experts": total_experts,
        "other_ram_mib": ram_used_mib,
        "total_ram_mib": ram_total_mib,
        "cpu_expert_ms_per_tok": float(m.group("cpu_ms")),
        "router_wait_ms_per_tok": float(m.group("router_wait_ms")),
        "swapped_experts": int(m.group("swapped")),
        "ahead_sent": int(m.group("ahead_sent")),
        "ahead_used": int(m.group("ahead_used")),
        "left_out": int(m.group("left_out")),
        "draft_accepted": draft_accepted,
        "draft_total": draft_total,
        "wall_time_s": round(wall_s, 2),
        "output_tokens_sha256": out_hash,
        "summary_line": summary_line,
        "startup_notes": startup_notes[:12],
    }

    ov_str = f"{other_vram_mib} MiB" if other_vram_mib is not None else "?"
    ram_str = f"{ram_used_mib/1024:.1f}/{ram_total_mib/1024:.0f} GiB" if ram_total_mib else "?"
    exp_str = f"{resident_experts}/{total_experts}" if resident_experts is not None else "?"
    print(
        f"    {rec['context_label']:>3s}: prefill {prefill_tok_s:7.1f} tok/s ({prefill_ms/1000:.2f}s) | "
        f"decode {decode_tok_s:6.2f} tok/s ({ms_per_step:4.1f} ms/step) | "
        f"VRAM hits {rec['vram_expert_hit_pct']:5.1f}% ({exp_str}) | "
        f"other VRAM {ov_str} | RAM {ram_str} | "
        f"drafts {draft_accepted}/{draft_total} | wall {wall_s:.1f}s",
        flush=True,
    )
    return rec


def render_markdown(all_runs: list[dict[str, Any]]) -> str:
    lines: list[str] = [
        "# PolyStrata RX 9060 XT (gfx1200) Optimization Benchmark Log",
        "",
        "Tracked context-length sweep (`4k`, `8k`, `16k`, `32k`, `64k`, `96k`) on the same model and GGUF.",
        "",
    ]

    baseline = next((r for r in all_runs if r.get("phase") == "Phase I - Round 1"), None)
    base_by_len = (
        {m["prompt_tokens"]: m for m in baseline.get("measurements", [])} if baseline else {}
    )

    for run in all_runs:
        phase = run["phase"]
        g = run["git"]
        dirty_tag = " (dirty)" if g.get("tracked_dirty") else ""
        lines.append(f"## {phase}")
        lines.append("")
        lines.append(f"- **Date:** {run['timestamp']}")
        lines.append(f"- **Git commit:** `{g['hash']}`{dirty_tag} (`{g.get('branch', '')}`) — {g.get('subject', '')}")
        lines.append(f"- **Model:** `{run['model_name']}`")
        lines.append(f"- **GGUF:** `{run['model']}`")
        lines.append(f"- **Engine:** `{run['exe']}`")
        lines.append(f"- **ROCm:** `{run.get('rocm_path', '')}`")
        lines.append(f"- **Max new tokens:** `{run['max_new']}` (greedy)")
        lines.append(f"- **Args:** `{' '.join(run['args'])}`")
        if run.get("env_overrides"):
            env_str = ", ".join(f"{k}={v}" for k, v in sorted(run["env_overrides"].items()))
            lines.append(f"- **Env overrides:** `{env_str}`")
        if run.get("notes"):
            lines.append(f"- **Notes:** {run['notes']}")
        lines.append("")

        is_base = baseline is not None and run is baseline
        if is_base or not base_by_len:
            lines.append("| Context | Prompt Tokens | Prefill (tok/s) | Prefill (s) | Decode (tok/s) | Gen Tokens | VRAM Expert Hit | CPU Expert (ms/tok) | Drafts Accepted | Output Hash |")
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
        else:
            lines.append("| Context | Prompt Tokens | Prefill (tok/s) | vs Base | Decode (tok/s) | vs Base | VRAM Expert Hit | CPU Expert (ms/tok) | Drafts Accepted | Output Hash |")
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")

        for m in run.get("measurements", []):
            ctx = m["context_label"]
            pt = m["prompt_tokens"]
            if m.get("status") == "error":
                err = m.get("error", "failed")
                lines.append(f"| {ctx} | {pt:,} | FAILED | - | FAILED | - | - | - | - | `{err}` |")
                continue
            pp = m["prefill_tok_s"]
            pp_s = m["prefill_ms"] / 1000.0
            tg = m["decode_tok_s"]
            gt = m["generated_tokens"]
            vh = m["vram_expert_hit_pct"]
            cm = m["cpu_expert_ms_per_tok"]
            dr = f"{m['draft_accepted']}/{m['draft_total']}"
            oh = f"`{m['output_tokens_sha256']}`" if m.get("output_tokens_sha256") else "-"

            if is_base or not base_by_len or pt not in base_by_len or base_by_len[pt].get("status") == "error":
                lines.append(
                    f"| {ctx} | {pt:,} | {pp:.1f} | {pp_s:.2f} | {tg:.2f} | {gt} | {vh:.1f}% | {cm:.1f} | {dr} | {oh} |"
                )
            else:
                bm = base_by_len[pt]
                pp_d = ((pp / bm["prefill_tok_s"]) - 1.0) * 100.0 if bm["prefill_tok_s"] else 0.0
                tg_d = ((tg / bm["decode_tok_s"]) - 1.0) * 100.0 if bm["decode_tok_s"] else 0.0
                lines.append(
                    f"| {ctx} | {pt:,} | {pp:.1f} | {pp_d:+.1f}% | {tg:.2f} | {tg_d:+.1f}% | {vh:.1f}% | {cm:.1f} | {dr} | {oh} |"
                )
        lines.append("")

    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Run context-sweep benchmark for strata-poly.")
    ap.add_argument("--phase", required=True, help='Benchmark label, e.g. "Phase I - Round 1"')
    ap.add_argument("--profile", type=Path, default=DEFAULT_PROFILE, help="Path to profile JSON")
    ap.add_argument("--lengths", type=int, nargs="+", default=DEFAULT_LENGTHS, help="Prompt token lengths")
    ap.add_argument("--max-new", type=int, default=128, help="Tokens to generate per prompt")
    ap.add_argument(
        "--prompt-mode",
        choices=("tail", "head"),
        default="tail",
        help="tail (default): prepend earlier context before a fixed final 4k block so draft difficulty stays identical across lengths; head: legacy prefix slice",
    )
    ap.add_argument("--extra-arg", action="append", default=[], help="Extra CLI arg passed to strata-poly")
    ap.add_argument("--env", action="append", default=[], help="Extra KEY=VALUE env override for strata-poly")
    ap.add_argument("--notes", default="", help="Optional notes recorded with this run")
    args = ap.parse_args()

    profile = json.loads(args.profile.read_text(encoding="utf-8"))
    exe = Path(profile["exe"])
    cwd = Path(profile.get("cwd", exe.parent))
    model = profile["model"]
    model_name = profile.get("model_name", Path(model).stem)
    tokenizer_dir = Path(profile["tokenizer"])
    base_args = list(profile["args"]) + list(args.extra_arg)

    if not exe.exists():
        raise FileNotFoundError(f"Engine not found: {exe}")

    rocm_path = os.environ.get("HIP_PATH") or "D:\\AMD\\ROCM\\build"
    env = os.environ.copy()
    env["HIP_PATH"] = rocm_path
    env["ROCM_PATH"] = rocm_path
    env["HIP_PLATFORM"] = "amd"
    lib_dirs = list(profile.get("lib_dirs", []))
    rocm_bin = str(Path(rocm_path) / "bin")
    if rocm_bin not in lib_dirs:
        lib_dirs.insert(0, rocm_bin)
    env["PATH"] = os.pathsep.join(lib_dirs + [env.get("PATH", "")])

    env_overrides: dict[str, str] = {}
    for k, v in profile.get("env", {}).items():
        env[str(k)] = str(v)
        env_overrides[str(k)] = str(v)
    for kv in args.env:
        if "=" not in kv:
            raise ValueError(f"--env expects KEY=VALUE, got {kv!r}")
        k, v = kv.split("=", 1)
        env[k] = v
        env_overrides[k] = v

    print(f"==> Phase     : {args.phase}")
    g = git_info()
    print(f"==> Git       : {g['hash']} ({'dirty' if g['tracked_dirty'] else 'clean'})")
    print(f"==> Engine    : {exe}")
    print(f"==> Model     : {model_name}")
    print(f"==> Lengths   : {args.lengths} (prompt_mode={args.prompt_mode})")

    prompt_files = ensure_prompts(tokenizer_dir, args.lengths, prompt_mode=args.prompt_mode)
    gpu_info = probe_gpu(exe.parent, env)

    gguf_size = Path(model).stat().st_size if Path(model).exists() else None
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    measurements: list[dict[str, Any]] = []

    def persist() -> None:
        run_record: dict[str, Any] = {
            "phase": args.phase,
            "timestamp": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "git": g,
            "profile": str(args.profile),
            "exe": str(exe),
            "rocm_path": rocm_path,
            "gpu": gpu_info,
            "model_name": model_name,
            "model": model,
            "gguf_size_bytes": gguf_size,
            "tokenizer": str(tokenizer_dir),
            "max_new": args.max_new,
            "args": base_args,
            "env_overrides": env_overrides,
            "notes": args.notes,
            "measurements": measurements,
        }
        all_runs: list[dict[str, Any]] = []
        if RESULTS_JSON.exists():
            all_runs = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
        all_runs = [r for r in all_runs if r.get("phase") != args.phase]
        all_runs.append(run_record)
        RESULTS_JSON.write_text(json.dumps(all_runs, indent=2) + "\n", encoding="utf-8")
        LOG_MD.write_text(render_markdown(all_runs) + "\n", encoding="utf-8")

    for n in args.lengths:
        rec = run_single(
            exe=exe,
            base_args=base_args,
            prompt_file=prompt_files[n],
            length=n,
            max_new=args.max_new,
            env=env,
            cwd=cwd,
        )
        measurements.append(rec)
        persist()

    print(f"\n==> Saved results to {RESULTS_JSON}")
    print(f"==> Updated log at   {LOG_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
