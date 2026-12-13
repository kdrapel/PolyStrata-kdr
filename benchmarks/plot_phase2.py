#!/usr/bin/env python3
"""
Generate a dark-themed two-panel Decode + Prefill evolution chart for Phase II rounds
(tail-aligned prompts with ms/step tracking) from benchmarks/results.json.

Output: benchmarks/bench_phase2_evolution.png
"""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_JSON = REPO_ROOT / "benchmarks" / "results.json"
OUT_PNG = REPO_ROOT / "benchmarks" / "bench_phase2_evolution.png"

STYLES = {
    "Phase II - Round 1": {
        "label": "Phase II - R1: Baseline (tail-aligned, margin=128)",
        "color": "#38bdf8",
        "ls": "--",
        "marker": "o",
        "lw": 2.4,
        "ms": 7.5,
        "zorder": 5,
    },
    "Phase II - Round 2": {
        "label": "Phase II - R2 (margin=384)",
        "color": "#f59e0b",
        "ls": "-.",
        "marker": "s",
        "lw": 2.4,
        "ms": 7.0,
        "zorder": 7,
    },
    "Phase II - Round 3": {
        "label": "Phase II - R3: +GDN/QSA/MoE gfx1200 (2-run avg, margin=384)",
        "color": "#a78bfa",
        "ls": "-.",
        "marker": "D",
        "lw": 2.4,
        "ms": 7.0,
        "zorder": 8,
    },
    "Phase II - Final": {
        "label": "Phase II - Final (372addd48, margin=384, ~1.0 GiB other VRAM)",
        "color": "#22c55e",
        "ls": "-",
        "marker": "^",
        "lw": 3.0,
        "ms": 8.5,
        "zorder": 12,
    },
}

FALLBACK_COLORS = ["#22c55e", "#f472b6", "#2dd4bf", "#facc15", "#fb7185"]


def load_canonical_phase2_runs(all_runs: list[dict]) -> list[dict]:
    """Collect canonical full-sweep Phase II runs, averaging '(full) (run i/n)' repeats."""
    import re
    from collections import defaultdict

    out: list[dict] = []
    grouped: dict[str, list[dict]] = defaultdict(list)
    order: list[str] = []

    for r in all_runs:
        phase = r.get("phase", "")
        if not phase.startswith("Phase II - "):
            continue
        m_full = re.match(r"^(Phase II - Round \d+)\s+\(full\)\s+\(run \d+/\d+\)$", phase)
        if m_full:
            base = m_full.group(1)
            if base not in grouped:
                order.append(base)
            grouped[base].append(r)
            continue
        # Single-run canonical full sweep (6 lengths: 4k..96k)
        if re.match(r"^Phase II - (Round \d+|Final)$", phase):
            ok_ms = [m for m in r.get("measurements", []) if m.get("status") != "error"]
            if len(ok_ms) >= 6:
                if phase not in grouped:
                    order.append(phase)
                grouped[phase].append(r)

    for base in order:
        grp = grouped[base]
        if len(grp) == 1:
            out.append(grp[0])
            continue
        by_len: dict[int, list[dict]] = defaultdict(list)
        for r in grp:
            for m in r.get("measurements", []):
                if m.get("status") != "error":
                    by_len[m["prompt_tokens"]].append(m)
        avg_ms = []
        for length in sorted(by_len):
            ms_list = by_len[length]
            avg_ms.append({
                "prompt_tokens": length,
                "status": "ok",
                "prefill_tok_s": sum(m["prefill_tok_s"] for m in ms_list) / len(ms_list),
                "decode_tok_s": sum(m["decode_tok_s"] for m in ms_list) / len(ms_list),
                "ms_per_step": sum(m.get("ms_per_step", 0.0) for m in ms_list) / len(ms_list),
            })
        out.append({"phase": base, "measurements": avg_ms})
    return out


def main() -> int:
    all_runs = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    runs = load_canonical_phase2_runs(all_runs)
    if not runs:
        raise RuntimeError("No canonical 'Phase II' full-sweep runs found in benchmarks/results.json")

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
    latest_idx = len(runs) - 1
    first_data: dict[int, tuple[float, float, float]] = {}
    latest_data: dict[int, tuple[float, float, float]] = {}

    for idx, run in enumerate(runs):
        phase = run["phase"]
        is_latest = idx == latest_idx
        base_st = STYLES.get(
            phase,
            {
                "label": phase,
                "color": FALLBACK_COLORS[idx % len(FALLBACK_COLORS)],
                "ls": "-" if is_latest else "--",
                "marker": "^" if is_latest else "o",
                "lw": 3.0 if is_latest else 2.2,
                "ms": 8.5 if is_latest else 7.0,
                "zorder": 12 if is_latest else 6 + idx,
            },
        )
        st = dict(base_st)
        if is_latest and len(runs) > 1:
            st["lw"] = 3.0
            st["zorder"] = 14

        xs, tgs, pps, ms_steps = [], [], [], []
        for m in run.get("measurements", []):
            if m.get("status") == "error":
                continue
            k = m["prompt_tokens"] // 1024
            all_x.add(k)
            xs.append(k)
            tgs.append(m["decode_tok_s"])
            pps.append(m["prefill_tok_s"])
            ms = m.get("ms_per_step", 0.0)
            ms_steps.append(ms)
            if idx == 0:
                first_data[k] = (m["prefill_tok_s"], m["decode_tok_s"], ms)
            if is_latest:
                latest_data[k] = (m["prefill_tok_s"], m["decode_tok_s"], ms)

        ax_tg.plot(xs, tgs, label=st["label"], color=st["color"], linestyle=st["ls"],
                   marker=st["marker"], linewidth=st["lw"], markersize=st["ms"], zorder=st["zorder"])
        ax_pp.plot(xs, pps, label=st["label"], color=st["color"], linestyle=st["ls"],
                   marker=st["marker"], linewidth=st["lw"], markersize=st["ms"], zorder=st["zorder"])

        if idx == 0 or is_latest:
            for x, tg, pp, ms in zip(xs, tgs, pps, ms_steps):
                if len(runs) == 1:
                    dy_tg = 12 if x != 16 else -22
                    dy_pp = 12 if x != 4 else -16
                elif is_latest:
                    r1_tg = first_data.get(x, (0.0, tg, 0.0))[1]
                    dy_tg = 12 if tg >= r1_tg else -26
                    if x == 4:
                        dy_tg = -26
                    dy_pp = 12
                else:
                    dy_tg = 10 if x in (4, 8, 64, 96) else -16
                    dy_pp = -16
                dx_tg = -6 if (is_latest and x == 4) else (6 if (is_latest and x == 8) else 0)
                tg_lbl = f"{tg:.1f}\n({ms:.1f}ms)" if (is_latest and ms > 0) else f"{tg:.1f}"
                ax_tg.annotate(tg_lbl, (x, tg), xytext=(dx_tg, dy_tg), textcoords="offset points",
                               ha="center", fontsize=8.3, fontweight="bold", color=st["color"])
                ax_pp.annotate(f"{pp:.0f}", (x, pp), xytext=(0, dy_pp), textcoords="offset points",
                               ha="center", fontsize=9.0, fontweight="bold", color=st["color"])

    # 90 t/s target reference line on Decode
    ax_tg.axhline(90.0, color="#22c55e", linestyle="--", linewidth=1.2, alpha=0.85, zorder=2)
    ax_tg.text(95, 91.5, "90 t/s Phase II target", color="#22c55e", fontsize=9.5, style="italic", ha="right")

    # Summary callout box on latest Phase II run
    if 4 in latest_data and 96 in latest_data:
        min_tg = min(v[1] for v in latest_data.values())
        max_tg = max(v[1] for v in latest_data.values())
        max_pp = max(v[0] for v in latest_data.values())
        latest_name = runs[latest_idx]["phase"]
        ax_tg.annotate(
            f"{latest_name}\n"
            f"Decode: {min_tg:.1f}–{max_tg:.1f} t/s across 4k–96k\n"
            f"96k: {latest_data[96][1]:.1f} t/s ({latest_data[96][2]:.1f} ms/step)",
            xy=(96, latest_data[96][1]),
            xytext=(48, 122),
            fontsize=9.0,
            fontweight="bold",
            color="#e0f2fe",
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#0c4a6e", edgecolor="#38bdf8", alpha=0.92),
            arrowprops=dict(arrowstyle="->", color="#38bdf8", lw=1.6),
            zorder=15,
        )
        ax_pp.annotate(
            f"{latest_name}\n"
            f"Peak prefill: {max_pp:.0f} t/s | 96k: {latest_data[96][0]:.0f} t/s\n"
            f"Tail-aligned prompts (identical 4k suffix)",
            xy=(32, latest_data.get(32, latest_data[96])[0]),
            xytext=(38, 1080),
            fontsize=9.0,
            fontweight="bold",
            color="#e0f2fe",
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#0c4a6e", edgecolor="#38bdf8", alpha=0.92),
            arrowprops=dict(arrowstyle="->", color="#38bdf8", lw=1.6),
            zorder=15,
        )

    xticks = sorted(all_x)
    xticklabels = [f"{k}k" for k in xticks]

    ax_tg.set_title("Decode Speed (tg, tokens/sec & ms/step)", fontsize=13, fontweight="bold", pad=12, color="#f8fafc")
    ax_tg.set_xlabel("Context Length (k tokens)", fontsize=11, labelpad=8)
    ax_tg.set_ylabel("Decode Throughput (t/s)", fontsize=11, labelpad=8)
    ax_tg.set_xticks(xticks)
    ax_tg.set_xticklabels(xticklabels)
    ax_tg.set_xlim(0, 102)
    ax_tg.set_ylim(0, 150)
    ax_tg.legend(loc="lower left", fontsize=8.5, facecolor="#111827", edgecolor=spine_col, framealpha=0.92)

    ax_pp.set_title("Prefill Speed (pp, tokens/sec)", fontsize=13, fontweight="bold", pad=12, color="#f8fafc")
    ax_pp.set_xlabel("Context Length (k tokens)", fontsize=11, labelpad=8)
    ax_pp.set_ylabel("Prefill Throughput (t/s)", fontsize=11, labelpad=8)
    ax_pp.set_xticks(xticks)
    ax_pp.set_xticklabels(xticklabels)
    ax_pp.set_xlim(0, 102)
    ax_pp.set_ylim(0, 1850)
    ax_pp.legend(loc="lower center", bbox_to_anchor=(0.48, 0.02), fontsize=8.5, facecolor="#111827", edgecolor=spine_col, framealpha=0.92)

    latest_phase = runs[-1]["phase"]
    r_title = latest_phase.replace("Phase II - ", "") if len(runs) == 1 else f"Round 1 vs {latest_phase.replace('Phase II - ', '')}"
    fig.suptitle(
        f"Qwen4-35B-A3B (IQ3_XXS) on RX 9060 XT 16GB (gfx1200) — PolyStrata Phase II {r_title} (Tail-Aligned)",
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
