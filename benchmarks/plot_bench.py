#!/usr/bin/env python3
"""
Generate a dark-themed two-panel Decode + Prefill evolution chart from benchmarks/results.json.

Output: benchmarks/bench_phase1_evolution.png
"""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_JSON = REPO_ROOT / "benchmarks" / "results.json"
OUT_PNG = REPO_ROOT / "benchmarks" / "bench_phase1_evolution.png"

STYLES = {
    "Phase I - Round 1": {
        "label": "Round 1: Baseline (--ple-direct, 96k OOM)",
        "color": "#38bdf8",
        "ls": "--",
        "marker": "o",
        "lw": 2.2,
        "ms": 7,
        "zorder": 3,
    },
    "Phase I - Round 2": {
        "label": "Round 2: --vram-pool + mmap PLE + BELL=1",
        "color": "#f59e0b",
        "ls": ":",
        "marker": "s",
        "lw": 2.0,
        "ms": 6.5,
        "zorder": 4,
    },
    "Phase I - Round 3": {
        "label": "Round 3: + BELL_MULTI + FULL_GRAPH (--ple-direct)",
        "color": "#a78bfa",
        "ls": "-.",
        "marker": "D",
        "lw": 2.0,
        "ms": 6,
        "zorder": 5,
    },
    "Phase I - Round 4": {
        "label": "Round 4: + PLE Prefetch (n>=1) + Trim",
        "color": "#2dd4bf",
        "ls": "--",
        "marker": "p",
        "lw": 2.0,
        "ms": 7,
        "zorder": 6,
    },
    "Phase I - Round 5": {
        "label": "Round 5: + MOE_FUSED=1 (0-ULP)",
        "color": "#a3e635",
        "ls": "-",
        "marker": "v",
        "lw": 2.1,
        "ms": 6.5,
        "zorder": 7,
    },
    "Phase I - Round 6": {
        "label": "Round 6: + FOLLOW_EVERY=64 (full sweep)",
        "color": "#34d399",
        "ls": "--",
        "marker": "^",
        "lw": 2.1,
        "ms": 6.5,
        "zorder": 8,
    },
    "Phase I - Round 7": {
        "label": "Round 7: + GR i8m fusion + float4",
        "color": "#f472b6",
        "ls": ":",
        "marker": "h",
        "lw": 1.8,
        "ms": 6.0,
        "zorder": 9,
    },
    "Phase I - Round 8": {
        "label": "Round 8: + RDNA4 GDN WMMA",
        "color": "#facc15",
        "ls": "-.",
        "marker": "*",
        "lw": 2.0,
        "ms": 8.0,
        "zorder": 10,
    },
    "Phase I - Round 9 (Full Sweep)": {
        "label": "Round 9: + QSA fdot2 & 4x V-loop (full sweep)",
        "color": "#10b981",
        "ls": "--",
        "marker": "s",
        "lw": 2.0,
        "ms": 6.5,
        "zorder": 11,
    },
    "Phase I - Round 10 (2-Run Avg)": {
        "label": "Round 10: + RDNA4 WMMA fattn_q8 (2-run avg)",
        "color": "#10b981",
        "ls": "--",
        "marker": "s",
        "lw": 2.0,
        "ms": 6.5,
        "zorder": 12,
    },
    "Phase I - Round 11": {
        "label": "Round 11: + VRAM reclaim (96% hits) & fast qsa_topk",
        "color": "#22c55e",
        "ls": "-",
        "marker": "^",
        "lw": 3.0,
        "ms": 8.5,
        "zorder": 14,
    },
}

FALLBACK_COLORS = ["#f472b6", "#fb7185", "#60a5fa", "#facc15"]


def main() -> int:
    runs = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))

    bg_fig = "#0f1523"
    bg_ax = "#171f30"
    grid_col = "#2a354d"
    spine_col = "#3b4a6b"
    text_col = "#e2e8f0"
    muted_col = "#94a3b8"

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "text.color": text_col,
        "axes.labelcolor": text_col,
        "xtick.color": "#cbd5e1",
        "ytick.color": "#cbd5e1",
    })

    fig, (ax_tg, ax_pp) = plt.subplots(1, 2, figsize=(18.5, 7.6), dpi=160)
    fig.patch.set_facecolor(bg_fig)

    for ax in (ax_tg, ax_pp):
        ax.set_facecolor(bg_ax)
        ax.grid(True, linestyle="--", linewidth=0.6, color=grid_col, alpha=0.8)
        for sp in ax.spines.values():
            sp.set_color(spine_col)
            sp.set_linewidth(0.9)

    all_x: set[int] = set()
    r1_data: dict[int, tuple[float, float]] = {}
    r6_data: dict[int, tuple[float, float]] = {}

    # Synthesize 2-run average for Round 10 Full Sweep
    r10_runs = [r for r in runs if r["phase"].startswith("Phase I - Round 10 Full Sweep (Run ")]
    if r10_runs:
        by_len: dict[int, list[tuple[float, float]]] = {}
        for r in r10_runs:
            for m in r.get("measurements", []):
                if m.get("status") != "error":
                    by_len.setdefault(m["prompt_tokens"], []).append((m["prefill_tok_s"], m["decode_tok_s"]))
        avg_meas = []
        for length in sorted(by_len):
            vals = by_len[length]
            avg_meas.append({
                "prompt_tokens": length,
                "prefill_tok_s": sum(v[0] for v in vals) / len(vals),
                "decode_tok_s": sum(v[1] for v in vals) / len(vals),
            })
        r11_runs = [r for r in runs if r["phase"] == "Phase I - Round 11"]
        runs = [r for r in runs if not r["phase"].startswith("Phase I - Round 10") and r["phase"] != "Phase I - Round 11"]
        runs.append({"phase": "Phase I - Round 10 (2-Run Avg)", "measurements": avg_meas})
        runs.extend(r11_runs)

    for idx, run in enumerate(runs):
        phase = run["phase"]
        if phase == "Phase I - Round 9":
            continue  # superseded by Phase I - Round 9 (Full Sweep)
        st = STYLES.get(
            phase,
            {
                "label": phase,
                "color": FALLBACK_COLORS[idx % len(FALLBACK_COLORS)],
                "ls": "-",
                "marker": "o",
                "lw": 2.2,
                "ms": 7,
                "zorder": 8,
            },
        )
        xs, tgs, pps = [], [], []
        for m in run.get("measurements", []):
            k = m["prompt_tokens"] // 1024
            all_x.add(k)
            if m.get("status") == "error":
                # Mark 96k OOM on Round 1
                if phase == "Phase I - Round 1":
                    ax_tg.scatter([k], [4], marker="x", s=90, color="#ef4444", linewidths=2.2, zorder=10)
                    ax_tg.annotate("96k OOM", (k, 4), xytext=(0, 9), textcoords="offset points",
                                   ha="center", fontsize=8.5, color="#f87171", fontweight="bold")
                    ax_pp.scatter([k], [60], marker="x", s=90, color="#ef4444", linewidths=2.2, zorder=10)
                    ax_pp.annotate("96k OOM", (k, 60), xytext=(0, 9), textcoords="offset points",
                                   ha="center", fontsize=8.5, color="#f87171", fontweight="bold")
                continue
            xs.append(k)
            tgs.append(m["decode_tok_s"])
            pps.append(m["prefill_tok_s"])
            if phase == "Phase I - Round 1":
                r1_data[k] = (m["prefill_tok_s"], m["decode_tok_s"])
            elif phase == "Phase I - Round 11":
                r6_data[k] = (m["prefill_tok_s"], m["decode_tok_s"])

        ax_tg.plot(xs, tgs, label=st["label"], color=st["color"], linestyle=st["ls"],
                   marker=st["marker"], linewidth=st["lw"], markersize=st["ms"], zorder=st["zorder"])
        ax_pp.plot(xs, pps, label=st["label"], color=st["color"], linestyle=st["ls"],
                   marker=st["marker"], linewidth=st["lw"], markersize=st["ms"], zorder=st["zorder"])

        # Annotate key series cleanly (avoid cluttering overlapping mid-rounds)
        if phase in ("Phase I - Round 1", "Phase I - Round 2", "Phase I - Round 11"):
            for x, tg, pp in zip(xs, tgs, pps):
                dx_tg, dx_pp = 0, 0
                if phase == "Phase I - Round 1":
                    dy_tg = 10 if x in (4, 8, 16, 64) else -15
                    dy_pp = -15
                elif phase == "Phase I - Round 2":
                    if x in (4, 8, 16, 32):
                        continue  # skip busy 4k-32k labels for R2, keep 64k & 96k
                    dy_tg = -15 if x == 64 else 10
                    dy_pp = 10
                else:  # Round 11
                    dy_tg = 11 if x != 16 else -15
                    dy_pp = 13 if x in (4, 8, 16) else 11
                    if x == 4:
                        dx_pp = -4
                    elif x == 8:
                        dx_pp = 6
                ax_tg.annotate(f"{tg:.1f}", (x, tg), xytext=(dx_tg, dy_tg), textcoords="offset points",
                               ha="center", fontsize=9, fontweight="bold", color=st["color"])
                ax_pp.annotate(f"{pp:.0f}", (x, pp), xytext=(dx_pp, dy_pp), textcoords="offset points",
                               ha="center", fontsize=9, fontweight="bold", color=st["color"])
        elif phase == "Phase I - Round 5":
            # Annotate R5 at 8k/16k subtly only if separated
            for x, tg in zip(xs, tgs):
                if x == 8:
                    ax_tg.annotate(f"{tg:.1f}", (x, tg), xytext=(14, -4), textcoords="offset points",
                                   ha="left", fontsize=8.5, fontweight="bold", color=st["color"])

    # Target reference lines on Decode
    ax_tg.axhline(60.0, color=muted_col, linestyle="-.", linewidth=1.0, alpha=0.7, zorder=2)
    ax_tg.text(95, 61.2, "60 t/s baseline target", color=muted_col, fontsize=8.5, style="italic", ha="right")
    ax_tg.axhline(80.0, color="#38bdf8", linestyle="--", linewidth=1.1, alpha=0.85, zorder=2)
    ax_tg.text(95, 81.2, "80 t/s new target", color="#38bdf8", fontsize=9, style="italic", ha="right")

    # Callout boxes for Round 11 wins
    if 8 in r6_data and 8 in r1_data and 16 in r6_data and 32 in r6_data and 64 in r6_data and 96 in r6_data:
        ax_tg.annotate(
            f"R11: 89-143 t/s across 4k-64k ({r6_data[64][1]/r1_data[64][1]:.2f}x R1 @ 64k)\n"
            f"32k: {r6_data[32][1]:.1f} t/s | 96k: {r6_data[96][1]:.1f} t/s (90-96% VRAM hits!)",
            xy=(32, r6_data[32][1]),
            xytext=(36, 118),
            fontsize=9.0,
            fontweight="bold",
            color="#bbf7d0",
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#14532d", edgecolor="#22c55e", alpha=0.92),
            arrowprops=dict(arrowstyle="->", color="#22c55e", lw=1.6),
            zorder=15,
        )
        ax_pp.annotate(
            f"R11: {r6_data[32][0]:.0f} t/s @ 32k ({r6_data[32][0]/r1_data[32][0]:.2f}x R1)\n"
            f"4k: {r6_data[4][0]:.0f} t/s | 96k: {r6_data[96][0]:.0f} t/s (steady 1,285-1,400 t/s!)",
            xy=(32, r6_data[32][0]),
            xytext=(34, 1060),
            fontsize=9.0,
            fontweight="bold",
            color="#bbf7d0",
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#14532d", edgecolor="#22c55e", alpha=0.92),
            arrowprops=dict(arrowstyle="->", color="#22c55e", lw=1.6),
            zorder=15,
        )

    xticks = sorted(all_x)
    xticklabels = [f"{k}k" for k in xticks]

    ax_tg.set_title("Decode Speed (tg, tokens/sec)", fontsize=13, fontweight="bold", pad=12, color="#f8fafc")
    ax_tg.set_xlabel("Context Length (k tokens)", fontsize=11, labelpad=8)
    ax_tg.set_ylabel("Decode Throughput (t/s)", fontsize=11, labelpad=8)
    ax_tg.set_xticks(xticks)
    ax_tg.set_xticklabels(xticklabels)
    ax_tg.set_xlim(0, 102)
    ax_tg.set_ylim(0, 162)
    ax_tg.legend(loc="upper right", fontsize=7.8, facecolor="#111827", edgecolor=spine_col, framealpha=0.92)

    ax_pp.set_title("Prefill Speed (pp, tokens/sec)", fontsize=13, fontweight="bold", pad=12, color="#f8fafc")
    ax_pp.set_xlabel("Context Length (k tokens)", fontsize=11, labelpad=8)
    ax_pp.set_ylabel("Prefill Throughput (t/s)", fontsize=11, labelpad=8)
    ax_pp.set_xticks(xticks)
    ax_pp.set_xticklabels(xticklabels)
    ax_pp.set_xlim(0, 102)
    ax_pp.set_ylim(0, 1620)
    ax_pp.legend(loc="lower center", bbox_to_anchor=(0.48, 0.02), fontsize=7.6, facecolor="#111827", edgecolor=spine_col, framealpha=0.92)

    fig.suptitle(
        "Qwen4-35B-A3B (IQ3_XXS) on RX 9060 XT 16GB (gfx1200) — PolyStrata Phase I Rounds 1–11",
        fontsize=15,
        fontweight="bold",
        color="#f8fafc",
        y=0.97,
    )
    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.92])
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=160, facecolor=bg_fig)
    print(f"Saved {OUT_PNG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
