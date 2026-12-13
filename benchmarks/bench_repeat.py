#!/usr/bin/env python3
"""Run run_bench.py N times and report mean ms/step per length.

Single runs are too noisy on this box (same config swings ~70-88 tok/s),
so every A/B side needs >= 3 repeats. This helper runs the repeats back to
back (recording each as its own phase) and then prints a small summary table
with mean decode tok/s and mean ms/step, which is the metric to compare
across sides. Use with the stash A/B workflow from handoff.md:

  py -3 benchmarks/bench_repeat.py --tag new-gdn-f4 --repeats 3 --lengths 4096 16384
  git stash && <rebuild> && py -3 benchmarks/bench_repeat.py --tag base --repeats 3 --lengths 4096 16384
  git stash pop && <rebuild>

Reads results from benchmarks/results.json, so it never parses engine output itself.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_JSON = REPO_ROOT / "benchmarks" / "results.json"


def main() -> int:
    ap = argparse.ArgumentParser(description="Repeat run_bench.py and average ms/step.")
    ap.add_argument("--tag", required=True, help="Phase name prefix, e.g. new-gdn-f4")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--lengths", type=int, nargs="+", default=[4096, 16384])
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--notes", default="")
    args = ap.parse_args()

    for i in range(1, args.repeats + 1):
        phase = f"{args.tag} (run {i}/{args.repeats})"
        cmd = [
            sys.executable, "benchmarks/run_bench.py",
            "--phase", phase,
            "--lengths", *(str(n) for n in args.lengths),
            "--max-new", str(args.max_new),
            "--notes", args.notes or args.tag,
        ]
        print(f"==> repeat {i}/{args.repeats}: {phase}", flush=True)
        r = subprocess.run(cmd, cwd=REPO_ROOT)
        if r.returncode != 0:
            print(f"run_bench failed (exit {r.returncode}), aborting", flush=True)
            return r.returncode

    all_runs = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    mine = [r for r in all_runs if r.get("phase", "").startswith(args.tag + " (run ")]
    by_len: dict[int, dict[str, list[float]]] = {}
    for run in mine:
        for m in run.get("measurements", []):
            if m.get("status") != "ok":
                continue
            d = by_len.setdefault(m["prompt_tokens"], {"tok_s": [], "ms_step": []})
            d["tok_s"].append(m["decode_tok_s"])
            d["ms_step"].append(m["ms_per_step"])

    print(f"\n== summary for {args.tag} ({len(mine)} runs) ==")
    print(f"{'length':>8} {'n':>3} {'mean tok/s':>11} {'mean ms/step':>13}")
    for n in sorted(by_len):
        d = by_len[n]
        print(f"{n:>8} {len(d['tok_s']):>3} "
              f"{statistics.mean(d['tok_s']):>11.1f} {statistics.mean(d['ms_step']):>13.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
