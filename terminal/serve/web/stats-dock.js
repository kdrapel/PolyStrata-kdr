// serve/web/stats-dock.js - Toggleable, resizable bottom statistics drawer (Basalt-inspired).
// Displays time-windowed Decode & Prefill speed graphs (-/+ window selector, default 30s) and
// live VRAM / RAM / Disk expert residency + HtoD transfer & swap telemetry. No framework, no external deps.
"use strict";
(function (root) {
  const WINDOWS = [10, 15, 30, 60, 120, 180, 300];
  const DEFAULT_HEIGHT_PCT = 30;
  const MIN_HEIGHT_PCT = 16;
  const MAX_HEIGHT_PCT = 75;
  const DEFAULT_WINDOW_SEC = 30;

  const store = {
    get(k, d) {
      try {
        const v = localStorage.getItem("strata.statsDock." + k);
        return v === null ? d : JSON.parse(v);
      } catch (e) {
        return d;
      }
    },
    set(k, v) {
      try {
        localStorage.setItem("strata.statsDock." + k, JSON.stringify(v));
      } catch (e) { /* ignore */ }
    },
  };

  const el = (id) => document.getElementById(id);
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
  const fmt = (n, d = 0) => (n == null || Number.isNaN(n) ? "–" : Number(n).toLocaleString(undefined, {maximumFractionDigits: d, minimumFractionDigits: d}));
  const gbFromMib = (m) => (m == null || Number.isNaN(m) ? null : `${fmt(m / 1024, 1)} GB`);
  const gbFromBytes = (b) => (b == null || Number.isNaN(b) ? null : `${fmt(b / 1073741824, 2)} GB`);
  const peakFmt = (v) => (v >= 10000 ? `${fmt(v / 1000, 0)}k` : v >= 1000 ? `${fmt(v / 1000, 1)}k` : fmt(v, v < 10 ? 1 : 0));

  const MAX_HISTORY = 300;
  const TOTAL_KEYS = ["requests", "prompt_tokens", "reused", "output_tokens", "prompt_ms", "decode_ms"];
  const EXPERT_KEYS = ["gpu_experts", "cpu_experts", "batch_cached", "batch_staged", "swapped_experts", "htod_bytes", "htod_count"];

  const state = {
    inited: false,
    open: false,
    heightPct: DEFAULT_HEIGHT_PCT,
    windowSec: DEFAULT_WINDOW_SEC,
    lastMetrics: null,
    series: {decode: [], prefill: []},
    resetActive: false,
    justReset: false,
    localDecode: [],
    localPrefill: [],
    lastPollTime: null,
    baseTotals: null,
    baseLastReqId: null,
    baseExperts: null,
  };

  function numOrZero(v) {
    return typeof v === "number" && Number.isFinite(v) ? v : 0;
  }

  function snapshotKeys(obj, keys) {
    const out = {};
    for (const k of keys) out[k] = obj && typeof obj[k] === "number" && Number.isFinite(obj[k]) ? obj[k] : 0;
    return out;
  }

  function applyDelta(obj, base, keys) {
    if (!base) return obj || {};
    const src = obj || {};
    const out = {...src};
    for (const k of keys) {
      if (typeof src[k] === "number" && Number.isFinite(src[k])) {
        if (src[k] < base[k]) base[k] = 0; // engine/server restarted
        out[k] = Math.max(0, src[k] - base[k]);
      }
    }
    return out;
  }

  function lastSample(arr, fallback) {
    if (Array.isArray(arr) && arr.length > 0) {
      const v = arr[arr.length - 1];
      if (typeof v === "number" && Number.isFinite(v) && v >= 0) return v;
    }
    return typeof fallback === "number" && Number.isFinite(fallback) && fallback >= 0 ? fallback : 0;
  }

  function reset() {
    const m = state.lastMetrics || {};
    const last = (m.requests || [])[0] || null;
    state.resetActive = true;
    state.justReset = true;
    state.localDecode = [];
    state.localPrefill = [];
    state.lastPollTime = m.time != null ? m.time : null;
    state.baseTotals = snapshotKeys(m.totals || {}, TOTAL_KEYS);
    state.baseLastReqId = last && last.id != null ? last.id : null;
    state.baseExperts = snapshotKeys(m.experts || {}, EXPERT_KEYS);
    if (state.open && state.lastMetrics) renderNow(state.lastMetrics);
  }

  function clampHeight(pct) {
    const n = Number(pct);
    if (!Number.isFinite(n)) return DEFAULT_HEIGHT_PCT;
    return Math.min(MAX_HEIGHT_PCT, Math.max(MIN_HEIGHT_PCT, n));
  }

  function nearestWindow(sec) {
    const n = Number(sec);
    if (!Number.isFinite(n)) return DEFAULT_WINDOW_SEC;
    if (WINDOWS.includes(n)) return n;
    let best = DEFAULT_WINDOW_SEC, diff = Infinity;
    for (const w of WINDOWS) {
      const d = Math.abs(w - n);
      if (d < diff) { best = w; diff = d; }
    }
    return best;
  }

  function applyOpen() {
    const dock = el("stats-dock");
    const split = el("stats-splitter");
    const btn = el("stats-dock-btn");
    if (!dock || !split || !btn) return;
    dock.hidden = !state.open;
    split.hidden = !state.open;
    btn.setAttribute("aria-pressed", String(state.open));
    if (state.open) {
      dock.style.height = `${state.heightPct.toFixed(1)}%`;
      if (state.lastMetrics) update(state.lastMetrics);
    }
  }

  function setOpen(open) {
    state.open = Boolean(open);
    store.set("open", state.open);
    applyOpen();
  }

  function setHeightPct(pct) {
    state.heightPct = clampHeight(pct);
    store.set("heightPct", state.heightPct);
    const dock = el("stats-dock");
    if (dock) dock.style.height = `${state.heightPct.toFixed(1)}%`;
  }

  function setWindowSec(sec) {
    state.windowSec = nearestWindow(sec);
    store.set("windowSec", state.windowSec);
    const v = el("sd-win-val");
    if (v) v.textContent = `${state.windowSec}s`;
    const dt0 = el("sd-decode-t0"), pt0 = el("sd-prefill-t0");
    if (dt0) dt0.textContent = `−${state.windowSec}s`;
    if (pt0) pt0.textContent = `−${state.windowSec}s`;
    const dec = el("sd-win-dec"), inc = el("sd-win-inc");
    if (dec) dec.disabled = WINDOWS.indexOf(state.windowSec) <= 0;
    if (inc) inc.disabled = WINDOWS.indexOf(state.windowSec) >= WINDOWS.length - 1;
    if (state.lastMetrics) update(state.lastMetrics);
  }

  function windowSlice(arr, win) {
    const clean = (Array.isArray(arr) ? arr : []).map((x) => (typeof x === "number" && Number.isFinite(x) && x >= 0 ? x : 0));
    if (clean.length >= win) return clean.slice(clean.length - win);
    return Array(win - clean.length).fill(0).concat(clean);
  }

  function renderChart(key, rawValues, unitLabel) {
    const svg = el(`sd-${key}-chart`);
    const peakEl = el(`sd-${key}-peak`);
    if (!svg) return;
    const vals = windowSlice(rawValues, state.windowSec);
    state.series[key] = vals;
    const maxVal = Math.max(...vals, 0);
    const top = maxVal > 0 ? maxVal * 1.12 : 1;
    const W = 300, H = 72, PAD_T = 6, PAD_B = 66, span = PAD_B - PAD_T;
    const n = vals.length;
    const pts = vals.map((v, i) => [n > 1 ? (i / (n - 1)) * W : W, PAD_B - (v / top) * span]);
    const line = pts.map((p, i) => `${i ? "L" : "M"}${p[0].toFixed(2)},${p[1].toFixed(2)}`).join("");
    const area = line ? `${line}L${W},${PAD_B}L0,${PAD_B}Z` : "";
    const lineEl = svg.querySelector(".sd-line");
    const areaEl = svg.querySelector(".sd-area");
    if (lineEl) lineEl.setAttribute("d", line);
    if (areaEl) areaEl.setAttribute("d", area);
    if (peakEl) peakEl.textContent = maxVal > 0 ? `${peakFmt(top)} ${unitLabel}` : "0";
  }

  function bindChartHover(key, decimals) {
    const wrap = el(`sd-${key}-wrap`);
    const svg = el(`sd-${key}-chart`);
    const hover = el(`sd-${key}-hover`);
    if (!wrap || !svg || !hover) return;
    const cursor = svg.querySelector(".sd-cursor");
    wrap.addEventListener("pointermove", (ev) => {
      const vals = state.series[key];
      if (!vals || vals.length < 2) return;
      const box = svg.getBoundingClientRect();
      if (box.width <= 0) return;
      const frac = Math.min(1, Math.max(0, (ev.clientX - box.left) / box.width));
      const idx = Math.min(vals.length - 1, Math.max(0, Math.round(frac * (vals.length - 1))));
      const ago = vals.length - 1 - idx;
      if (cursor) {
        const x = (idx / (vals.length - 1)) * 300;
        cursor.setAttribute("x1", x.toFixed(2));
        cursor.setAttribute("x2", x.toFixed(2));
        cursor.hidden = false;
      }
      hover.textContent = `${fmt(vals[idx], decimals)} tok/s · ${ago === 0 ? "now" : `−${ago}s`}`;
    });
    wrap.addEventListener("pointerleave", () => {
      if (cursor) cursor.hidden = true;
      hover.textContent = "";
    });
  }

  function bindSplitter() {
    const split = el("stats-splitter");
    if (!split) return;
    let dragging = false;

    const pctFromY = (clientY) => {
      const vh = window.innerHeight || document.documentElement.clientHeight || 800;
      return clampHeight(((vh - clientY) / vh) * 100);
    };

    split.addEventListener("pointerdown", (ev) => {
      if (ev.button !== 0) return;
      dragging = true;
      split.setPointerCapture(ev.pointerId);
      document.body.classList.add("is-dragging-stats");
      const dock = el("stats-dock");
      if (dock) {
        state.heightPct = pctFromY(ev.clientY);
        dock.style.height = `${state.heightPct.toFixed(1)}%`;
      }
      ev.preventDefault();
    });

    split.addEventListener("pointermove", (ev) => {
      if (!dragging) return;
      const dock = el("stats-dock");
      if (dock) {
        state.heightPct = pctFromY(ev.clientY);
        dock.style.height = `${state.heightPct.toFixed(1)}%`;
      }
    });

    const endDrag = (ev) => {
      if (!dragging) return;
      dragging = false;
      try { split.releasePointerCapture(ev.pointerId); } catch (e) { /* ignore */ }
      document.body.classList.remove("is-dragging-stats");
      store.set("heightPct", state.heightPct);
    };
    split.addEventListener("pointerup", endDrag);
    split.addEventListener("pointercancel", endDrag);
    split.addEventListener("dblclick", () => setHeightPct(DEFAULT_HEIGHT_PCT));
    split.addEventListener("keydown", (ev) => {
      if (ev.key === "ArrowUp") { setHeightPct(state.heightPct + 2); ev.preventDefault(); }
      else if (ev.key === "ArrowDown") { setHeightPct(state.heightPct - 2); ev.preventDefault(); }
      else if (ev.key === "Enter" || ev.key === " ") { setHeightPct(DEFAULT_HEIGHT_PCT); ev.preventDefault(); }
    });
  }

  function renderExperts(m, last) {
    const exp = m.experts || {};
    const eng = m.engine || {};
    const total = typeof exp.total === "number" ? exp.total : (typeof eng.experts === "number" ? eng.experts : null);
    const vram = typeof exp.vram === "number" ? exp.vram : (typeof eng.expert_slots === "number" ? eng.expert_slots : null);
    const ramUsed = typeof exp.ram_used === "number" ? exp.ram_used : null;
    const ramCap = typeof exp.ram_cap === "number" ? exp.ram_cap : null;
    const disk = typeof exp.disk === "number"
      ? exp.disk
      : (total != null && vram != null ? Math.max(0, total - vram - (ramUsed || 0)) : null);

    const vramMib = exp.vram_mib != null ? exp.vram_mib : eng.expert_cache_mib;
    const ramMib = exp.ram_pool_mib != null ? exp.ram_pool_mib : (exp.ram_experts_mib != null && exp.ram_experts_mib > 0 ? exp.ram_experts_mib : null);
    const totalEl = el("sd-exp-total");
    if (totalEl) totalEl.textContent = total != null ? `${fmt(total)} total` : "no expert data";

    const pct = (n) => (total && n != null ? `${fmt((100 * n) / total, 1)}%` : "–");
    const barW = (n) => (total && n != null ? `${Math.min(100, Math.max(0, (100 * n) / total)).toFixed(2)}%` : "0%");

    if (el("sd-exp-vram-pct")) el("sd-exp-vram-pct").textContent = pct(vram);
    if (el("sd-exp-vram-sub")) el("sd-exp-vram-sub").textContent = vram != null
      ? `${fmt(vram)}${vramMib ? ` · ${gbFromMib(vramMib)}` : ""}`
      : "–";

    if (el("sd-exp-ram-pct")) el("sd-exp-ram-pct").textContent = ramUsed != null ? pct(ramUsed) : "–";
    if (el("sd-exp-ram-sub")) el("sd-exp-ram-sub").textContent = ramUsed != null
      ? `${fmt(ramUsed)}${ramCap != null && ramCap > ramUsed ? `/${fmt(ramCap)}` : ""}${ramMib ? ` · ${gbFromMib(ramMib)}` : ""}`
      : (exp.ram_experts_mib === -1 ? "all uncached" : "not reported");

    if (el("sd-exp-disk-pct")) el("sd-exp-disk-pct").textContent = disk != null ? pct(disk) : "–";
    if (el("sd-exp-disk-sub")) el("sd-exp-disk-sub").textContent = disk != null
      ? `${fmt(disk)}${exp.outside_mib != null && disk > 0 && ramUsed === 0 ? ` · ${gbFromMib(exp.outside_mib)}` : ""}`
      : "–";

    if (el("sd-exp-bar-vram")) el("sd-exp-bar-vram").style.width = barW(vram);
    if (el("sd-exp-bar-ram")) el("sd-exp-bar-ram").style.width = barW(ramUsed);
    if (el("sd-exp-bar-disk")) el("sd-exp-bar-disk").style.width = barW(disk);

    const factsEl = el("sd-exp-facts");
    if (!factsEl) return;
    const rows = [];

    const gpuE = typeof exp.gpu_experts === "number" ? exp.gpu_experts : null;
    const cpuE = typeof exp.cpu_experts === "number" ? exp.cpu_experts : null;
    const liveHit = gpuE != null && cpuE != null && gpuE + cpuE > 0 ? (100 * gpuE) / (gpuE + cpuE) : null;
    const lastHit = last && last.hit_rate != null ? last.hit_rate * 100 : null;
    if (liveHit != null || lastHit != null) {
      const val = lastHit != null
        ? `${fmt(lastHit, 1)}%${last.pcie_share ? ` +${fmt(last.pcie_share * 100, 1)}% PCIe` : ""}`
        : `${fmt(liveHit, 1)}%`;
      rows.push(["VRAM hit rate", liveHit != null && lastHit != null ? `${fmt(lastHit, 1)}% (cum ${fmt(liveHit, 1)}%)` : val]);
    }

    const htodRate = typeof exp.htod_mb_s === "number" ? exp.htod_mb_s : null;
    const htodBytes = typeof exp.htod_bytes === "number" ? exp.htod_bytes : null;
    const htodCount = typeof exp.htod_count === "number" ? exp.htod_count : null;
    if (htodRate != null || htodBytes != null) {
      const parts = [];
      if (htodRate != null) parts.push(`${fmt(htodRate, htodRate < 10 ? 1 : 0)} MB/s`);
      if (htodBytes != null) parts.push(`${gbFromBytes(htodBytes)} total`);
      if (htodCount != null && htodCount > 0) parts.push(`${fmt(htodCount)}x`);
      rows.push(["HtoD transfer", parts.join(" · ")]);
    }

    const swapsS = typeof exp.swaps_s === "number" ? exp.swaps_s : null;
    const swaps = typeof exp.swapped_experts === "number" ? exp.swapped_experts : null;
    if (swaps != null || swapsS != null) {
      rows.push(["VRAM swaps", `${swapsS != null ? `${fmt(swapsS, swapsS < 10 ? 1 : 0)}/s` : "–"}${swaps != null ? ` · ${fmt(swaps)} total` : ""}`]);
    }

    if (gpuE != null || cpuE != null) {
      rows.push(["Decode routed", `${fmt(gpuE || 0)} GPU · ${fmt(cpuE || 0)} CPU`]);
    }
    const bc = typeof exp.batch_cached === "number" ? exp.batch_cached : null;
    const bs = typeof exp.batch_staged === "number" ? exp.batch_staged : null;
    if (bc != null || bs != null) {
      rows.push(["Prefill routed", `${fmt(bc || 0)} cached · ${fmt(bs || 0)} staged`]);
    }

    factsEl.innerHTML = rows.length
      ? rows.map(([k, v]) => `<span class="sd-fact__k">${esc(k)}</span><span class="sd-fact__v">${esc(v)}</span>`).join("")
      : `<span class="sd-fact__k sd-fact__k--wide">Start generating to see transfer &amp; swap counters.</span>`;
  }

  function update(m) {
    state.lastMetrics = m;
    if (!m) return;
    const pollTime = m.time != null ? m.time : null;
    const isNewPoll = pollTime !== state.lastPollTime;
    if (isNewPoll) {
      state.lastPollTime = pollTime;
      if (state.resetActive) {
        state.justReset = false;
        const live = m.live || {};
        const h = m.history || {};
        const dSample = lastSample(h.tok_s, live.state === "generating" ? live.tok_s : 0);
        const pSample = lastSample(h.prefill_tok_s_mean, live.state === "reading" ? live.prefill_tok_s_mean : 0);
        state.localDecode.push(dSample);
        state.localPrefill.push(pSample);
        if (state.localDecode.length > MAX_HISTORY) state.localDecode.shift();
        if (state.localPrefill.length > MAX_HISTORY) state.localPrefill.shift();
      }
    }
    if (!state.open) return;
    renderNow(m);
  }

  function renderNow(m) {
    const live = m.live || {};
    const eng = m.engine || {};
    const h = m.history || {};
    const totals = state.resetActive ? applyDelta(m.totals, state.baseTotals, TOTAL_KEYS) : (m.totals || {});
    const rawLast = (m.requests || [])[0] || null;
    const last = state.resetActive && rawLast && rawLast.id != null && rawLast.id === state.baseLastReqId
      ? null : rawLast;
    const expView = state.resetActive
      ? {
          ...applyDelta(m.experts, state.baseExperts, EXPERT_KEYS),
          ...(state.justReset ? {htod_mb_s: 0, swaps_s: 0} : {}),
        }
      : (m.experts || {});
    const mView = state.resetActive ? {...m, experts: expView} : m;

    const dot = el("sd-dot");
    if (dot) dot.dataset.state = live.state || "idle";
    const modelEl = el("sd-model");
    if (modelEl) modelEl.textContent = eng.model || "PolyStrata";
    const stEl = el("sd-state");
    if (stEl) {
      const s = live.state || "idle";
      stEl.textContent = live.queued > 0 ? `${s} · ${live.queued} queued` : s;
    }

    // Decode
    const avgDecode = totals.decode_ms > 0 && totals.output_tokens > 0
      ? totals.output_tokens / (totals.decode_ms / 1000) : null;
    const decodeVal = live.state === "generating" ? live.tok_s
      : (avgDecode != null ? avgDecode : (last ? last.decode_tok_s : (state.resetActive ? 0 : null)));
    if (el("sd-decode-val")) el("sd-decode-val").textContent = decodeVal == null ? "–" : fmt(decodeVal, 1);
    if (el("sd-decode-mode")) el("sd-decode-mode").textContent = live.state === "generating" ? "live" : (avgDecode != null ? "avg" : (state.resetActive ? "reset" : "last"));
    if (el("sd-decode-sub")) {
      const parts = [];
      if (live.state === "generating") {
        parts.push(`${fmt(live.generated || 0)} tok generated`);
        if (live.active_decode != null && live.max_active_decode != null) parts.push(`${live.active_decode}/${live.max_active_decode} slots`);
      } else if (last) {
        parts.push(`last ${fmt(last.output_tokens || 0)} tok${last.decode_tok_s != null ? ` · ${fmt(last.decode_tok_s, 1)} tok/s` : ""}`);
      } else {
        parts.push(state.resetActive ? "Reset · waiting for new samples" : "Waiting for samples");
      }
      el("sd-decode-sub").textContent = parts.join(" · ");
    }
    renderChart("decode", state.resetActive ? state.localDecode : h.tok_s, "t/s");

    // Prefill
    const readTotals = totals.prompt_tokens != null ? Math.max(0, numOrZero(totals.prompt_tokens) - numOrZero(totals.reused)) : 0;
    const avgPrefill = totals.prompt_ms > 0 && readTotals > 0 ? readTotals / (totals.prompt_ms / 1000) : null;
    const lastFresh = last && last.prompt_tokens != null ? Math.max(0, last.prompt_tokens - (last.reused || 0)) : 0;
    const lastPrefill = last && last.prompt_ms > 0 && lastFresh > 0 ? lastFresh / (last.prompt_ms / 1000) : null;
    const prefillVal = live.state === "reading" ? live.prefill_tok_s_mean
      : (lastPrefill != null ? lastPrefill : (avgPrefill != null ? avgPrefill : (state.resetActive ? 0 : null)));
    if (el("sd-prefill-val")) el("sd-prefill-val").textContent = prefillVal == null ? "–" : fmt(prefillVal, 0);
    if (el("sd-prefill-mode")) el("sd-prefill-mode").textContent = live.state === "reading" ? "live" : (lastPrefill != null ? "last" : (state.resetActive ? "reset" : "avg"));
    if (el("sd-prefill-sub")) {
      if (live.state === "reading" && live.prompt_total) {
        el("sd-prefill-sub").textContent = `${fmt(live.prompt_read || 0)} / ${fmt(live.prompt_total)} tok`;
      } else if (last && last.prompt_tokens != null) {
        const reusedPct = last.prompt_tokens > 0 ? Math.round((100 * (last.reused || 0)) / last.prompt_tokens) : 0;
        const durS = last.prompt_ms != null ? fmt(last.prompt_ms / 1000, 2) + " s" : "–";
        el("sd-prefill-sub").textContent = `last ${fmt(lastFresh)} read in ${durS} · ${reusedPct}% cached`;
      } else {
        el("sd-prefill-sub").textContent = state.resetActive ? "Reset · no new prompt read" : "No prompt read yet";
      }
    }
    renderChart("prefill", state.resetActive ? state.localPrefill : h.prefill_tok_s_mean, "t/s");

    // Experts & Offload
    renderExperts(mView, last);
  }

  function init() {
    if (state.inited) return;
    state.inited = true;
    state.open = Boolean(store.get("open", false));
    state.heightPct = clampHeight(store.get("heightPct", DEFAULT_HEIGHT_PCT));
    state.windowSec = nearestWindow(store.get("windowSec", DEFAULT_WINDOW_SEC));

    const btn = el("stats-dock-btn");
    if (btn) btn.addEventListener("click", () => setOpen(!state.open));
    const resetBtn = el("sd-reset");
    if (resetBtn) resetBtn.addEventListener("click", reset);
    const closeBtn = el("sd-close");
    if (closeBtn) closeBtn.addEventListener("click", () => setOpen(false));
    const dec = el("sd-win-dec");
    if (dec) dec.addEventListener("click", () => {
      const i = WINDOWS.indexOf(state.windowSec);
      if (i > 0) setWindowSec(WINDOWS[i - 1]);
    });
    const inc = el("sd-win-inc");
    if (inc) inc.addEventListener("click", () => {
      const i = WINDOWS.indexOf(state.windowSec);
      if (i >= 0 && i < WINDOWS.length - 1) setWindowSec(WINDOWS[i + 1]);
    });

    bindSplitter();
    bindChartHover("decode", 1);
    bindChartHover("prefill", 0);
    setWindowSec(state.windowSec);
    applyOpen();
  }

  const api = {init, update, reset, setOpen, setHeightPct, setWindowSec, WINDOWS, DEFAULT_HEIGHT_PCT, DEFAULT_WINDOW_SEC};
  root.StrataStatsDock = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
