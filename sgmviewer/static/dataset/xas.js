"use strict";

// ---------------- XAS ----------------
const DET_COLORS = { sdd1: "#4fa3e3", sdd2: "#67d3a5", sdd3: "#e3b84f", sdd4: "#d3679a",
                     xeol1: "#9a67d3", i0: "#aab4c8", tey: "#e37a7a" };
// MCC frame channels (column 0 = ch1 = I0, column 3 = ch4 = TEY - the
// beamline convention). I0 and TEY are drawn by default; the rest can be
// switched on from the toggles under the plot.
const MCC_CH_NAMES = ["I0 · ch1", "ch2", "ch3", "TEY · ch4",
                      "ch5", "ch6", "ch7", "ch8"];
const MCC_COLORS = ["#aab4c8", "#5fb3b3", "#c3a6f2", "#e37a7a",
                    "#8fd14f", "#e3c04f", "#4f9de3", "#d38fb0"];
function mccDefaultOn(c) { return c === 0 || c === 3; }
// gen1/2 analog monitors: the files' own I0/TEY/PD counters ride the XAS
// payload as written (single .nxs scans and synthesized groups alike) and
// get the same strip below the detectors as gen3's MCC channels. Labels
// follow the file's own name per generation (gen1 io_r/tey_r/pd1_r, gen2
// i0/tey/pd); I0 and TEY default on, like the MCC strip. Nulls are gaps,
// never zeros - a counter an era did not have stays a gap, not a zero.
const MON_LABELS = { i0: "I0", io_r: "I0", tey: "TEY", tey_r: "TEY",
                     pd: "PD", pd1_r: "PD" };
const MON_COLORS = { i0: "#aab4c8", io_r: "#aab4c8", tey: "#e37a7a",
                     tey_r: "#e37a7a", pd: "#5fb3b3", pd1_r: "#5fb3b3" };
const MON_ORDER = ["i0", "io_r", "tey", "tey_r", "pd", "pd1_r"];
function monDefaultOn(m) {
  return m === "i0" || m === "io_r" || m === "tey" || m === "tey_r";
}
// Curves denser than this are drawn as WebGL lines (scattergl), markers
// off: a gen1/2 eemscan carries ~33k points, where an SVG marker at every
// point collapses into a solid band and pan/zoom stutters. Below it the
// classic lines+markers look stays - meaningful for the discrete energies
// of a gen3 stack. The data is never thinned: every measured point is
// still drawn, only the renderer changes.
const DENSE_PLOT_N = 2000;
// IPFY applies to the SDD curves only (the four detectors of the XAS
// panel); other traces (MCC channels, a future non-SDD detector) keep
// their true values.
function isSdd(det) { return /^sdd/i.test(det); }
// the plotted y for one detector value under the IPFY toggle: 1/x where
// defined, null (a gap) where x <= 0 - inverting through zero would
// explode. Only the raw view inverts client-side: the normalized view
// asks the server to invert the raw sums before normalizing (inverse=1 on
// /xasnorm), and the fit view shows fit intensities, not raw SDD sums.
// Returns the value untouched when IPFY is off or the view owns it.
function ipfyY(det, v) {
  if (!S.ipfy || S.xasNorm || S.xasFit || !isSdd(det)) return v;
  if (v == null || !isFinite(v)) return v;
  return v > 0 ? 1 / v : null;
}
function xasLayout(stripTitle) {
  let yTitle;
  if (S.xasFit) {
    yTitle = `${compLabel(S.xasFit.line)} fit intensity ` +
      `(counts, sum over ${S.xasFit.n_pixels} px)`;
  } else if (S.xasNorm && S.xasNormInfo) {
    const hasEdge = Object.keys(S.xasNormInfo.intensity_edge || {}).length > 0;
    yTitle = hasEdge
      ? "edge-step normalized (pre 0 / post 1, flux-divided first)"
      : `XRF ROI sum / F(E)  (${normSrcLabel(S.xasNormInfo)})`;
  } else {
    const roi = S.xroi ? ` (XRF ROI ${fmtEv(S.xroi[0])}–${fmtEv(S.xroi[1])} eV)` : "";
    yTitle = `XRF ROI sum${roi}`;
  }
  // the suffix says where the inversion happened: the raw view plots 1/x
  // of the sums, the normalized view plots the sums inverted before F(E)
  if (S.ipfy && !S.xasFit)
    yTitle += S.xasNorm ? " · IPFY (1/x of raw, then F(E))" : " · IPFY (1/x)";
  // the x range is pinned to the data extents (no autorange padding) so the
  // plot's edges are the data's edges - the dual slider track is aligned to
  // this same span, making the bar's extents the XAS's extents
  const es = (S.xas && S.xas.energies) || [];
  const xr = es.length ? [es[0], es[es.length - 1]] : null;
  // hoverformat: eV readouts carry at most two decimals (the raw energies
  // have float noise from the eV-dir arithmetic)
  const xaxis = { title: { text: "excitation energy (eV)" },
                  gridcolor: "#2a3450", zeroline: false, hoverformat: ".2f" };
  if (xr) xaxis.range = xr;
  const layout = {
    paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
    font: { color: "#d7deec", size: 12 }, margin: { l: 70, r: 16, t: 8, b: 44 },
    xaxis,
    yaxis: { title: { text: yTitle }, gridcolor: "#2a3450", zeroline: false },
    showlegend: false, hovermode: "x unified",
    shapes: xasWindowShapes(), dragmode: "zoom",
  };
  if (stripTitle) {
    // detectors on top, the second strip (gen3's MCC channels, gen1/2's
    // analog monitors) below. The x axis lives only under the second
    // strip; the detector strip keeps the same pinned range but hides its
    // tick labels. The window band (shapes) uses yref "paper", so it
    // spans both strips automatically. The container height is set by
    // drawXas() (CSS default is 380px).
    layout.margin.b = 50;
    layout.xaxis = { ...xaxis, title: { text: "" },
                     anchor: "y", showticklabels: false, ticks: "" };
    // matches: the two strips share the one energy axis - a zoom/pan on
    // either (box, wheel, double-click reset) must move the other, or the
    // window band that spans both reads as broken
    layout.xaxis2 = { ...xaxis, anchor: "y2", matches: "x" };
    layout.yaxis = { ...layout.yaxis, domain: [0.30, 1] };
    layout.yaxis2 = { title: { text: stripTitle },
                      gridcolor: "#2a3450", zeroline: false,
                      domain: [0, 0.22] };
  }
  return layout;
}
function drawXas() {
  // the header must describe what is actually on screen, whatever path drew
  updateXasHeader();
  const x = S.xas.energies;
  // dense curves (gen1/2 eemscan ~33k pts) render as WebGL lines; the data
  // is never thinned, only the renderer changes (see DENSE_PLOT_N)
  const dense = x.length > DENSE_PLOT_N;
  const traces = [];
  // trace -> checkbox-target mapping, so a toggle writes its state back
  // into S (detOn / mccOn) and survives redraws (ROI change, mode switch):
  // unchecked traces stay hidden until explicitly re-checked
  const toggleMeta = [];
  for (const det of Object.keys(S.xas.intensities)) {
    const y = S.xas.intensities[det].map(v => ipfyY(det, v));
    traces.push(dense ? {
      type: "scattergl", x, y,
      name: detName(det), mode: "lines",
      line: { color: DET_COLORS[det] || "#888", width: 1.6 },
      visible: S.detOn[det] === false ? "legendonly" : true,
    } : {
      x, y,
      name: detName(det), mode: "lines+markers",
      line: { color: DET_COLORS[det] || "#888", width: 1.6 },
      marker: { size: 4, color: DET_COLORS[det] || "#888" },
      visible: S.detOn[det] === false ? "legendonly" : true,
    });
    toggleMeta.push({ kind: "det", key: det });
    S.detOn[det] = S.detOn[det] !== false;
  }
  // MCC channels form their own strip below the detectors (raw view only;
  // the norm/fit payloads carry has_mcc=false). Every column of the 8-wide
  // frame gets a toggle - I0 (ch1) and TEY (ch4) are on by default, the
  // rest can be switched on as needed.
  const mccCols = S.xas.has_mcc ? (S.xas.mcc_cols || []) : [];
  const nCh = mccCols.length ? Math.max(...mccCols.map(r => r.length)) : 0;
  for (let c = 0; c < nCh; c++) {
    if (S.mccOn[c] === undefined) S.mccOn[c] = mccDefaultOn(c);
    traces.push({
      type: dense ? "scattergl" : "scatter",
      x, y: mccCols.map(r => (c < r.length ? r[c] : 0)),
      name: MCC_CH_NAMES[c] || `ch${c + 1}`, mode: "lines",
      line: { color: MCC_COLORS[c % MCC_COLORS.length], width: 1.3 },
      xaxis: "x2", yaxis: "y2",
      visible: S.mccOn[c] ? true : "legendonly",
    });
    toggleMeta.push({ kind: "mcc", key: c });
  }
  // gen1/2 analog monitors: the same strip below the detectors as gen3's
  // MCC channels, with the same default-on (I0 + TEY) and toggles. A
  // series with no finite value at all is not drawn (an era without the
  // counter); nulls inside it are gaps, never zeros. Only the six XAS
  // channel counters join: engineering telemetry (aux, temp, clock) stays
  // out, the same line synthesis draws (nxssample._MONS).
  const monSrc = S.xas.monitors || {};
  const monNames = Object.keys(monSrc)
    .filter(m => MON_ORDER.includes(m))
    .sort((a, b) => MON_ORDER.indexOf(a) - MON_ORDER.indexOf(b));
  for (const m of monNames) {
    const ser = monSrc[m];
    if (!ser || !ser.some(v => v != null && isFinite(v))) continue;
    if (S.monOn[m] === undefined) S.monOn[m] = monDefaultOn(m);
    traces.push({
      type: dense ? "scattergl" : "scatter",
      x, y: ser.map(v => (v == null || !isFinite(v) ? null : v)),
      name: MON_LABELS[m] || m, mode: "lines",
      line: { color: MON_COLORS[m] || "#888", width: 1.3 },
      xaxis: "x2", yaxis: "y2",
      visible: S.monOn[m] ? true : "legendonly",
    });
    toggleMeta.push({ kind: "mon", key: m });
  }
  const hasMcc = toggleMeta.some(m => m.kind === "mcc");
  const hasMon = toggleMeta.some(m => m.kind === "mon");
  const hasSecond = hasMcc || hasMon;
  // the container carries the height (Plotly fills it): the detector strip
  // plus the second strip need more room than the plain 380px plot
  $("xasPlot").style.height = (hasSecond ? 500 : 380) + "px";
  const stripTitle = hasMcc
    ? (S.xasNorm ? "MCC channels (normalized)" : "MCC channels")
    : hasMon
      ? (S.xasNorm ? "monitors · normalized" : "monitors · as written")
      : null;
  Plotly.react("xasPlot", traces, xasLayout(stripTitle),
               { responsive: true, displaylogo: false, scrollZoom: true });
  // detector + MCC toggles
  $("detToggles").innerHTML = traces.map((t, i) => `
    <label class="detToggle"${(toggleMeta[i].kind === "mcc" ||
        toggleMeta[i].kind === "mon")
        && toggleMeta[i - 1] && toggleMeta[i - 1].kind === "det"
      ? ' style="margin-left:10px;border-left:1px solid var(--line);padding-left:10px"' : ""}>
      <input type="checkbox" data-i="${i}"
        ${t.visible !== "legendonly" ? "checked" : ""}>
      <span class="swatch" style="background:${t.line.color}"></span>${t.name}</label>`).join("");
  $("detToggles").querySelectorAll("input").forEach(cb => cb.addEventListener("change", () => {
    const i = +cb.dataset.i, m = toggleMeta[i];
    // persist the selection: the next drawXas() (e.g. after an ROI change)
    // rebuilds from S, and only checked traces come back visible
    if (m.kind === "det") S.detOn[m.key] = cb.checked;
    else if (m.kind === "mon") S.monOn[m.key] = cb.checked;
    else S.mccOn[m.key] = cb.checked;
    Plotly.restyle("xasPlot", { visible: cb.checked ? true : "legendonly" }, [i]);
  }));
  const gd = $("xasPlot");
  // (no click-to-select binding: the dual slider + shaded window band are
  // the one energy-window mechanism on this plot; a single-eV marker line
  // duplicated that role inconsistently)
  evRangeSyncFromXas();
  wireFeXSync();
  syncFeXRange();
}

// ---- F(E) preview alignment ----
// The main plot and the F(E) strip below it are separate Plotly divs that
// share one energy axis (same margins, same pinned range, one window band
// across both). Plotly's zoom acts per plot, so mirror the main plot's x
// range onto the preview after every zoom / pan / reset it makes; the
// preview itself stays non-interactive (dragmode false, no scrollZoom).
let feSyncWired = false;
function syncFeXRange() {
  const main = $("xasPlot"), fe = $("fePlot");
  if (!main || !fe || fe.style.display === "none") return;
  const fl = main._fullLayout;
  if (!fl || !fl.xaxis || !fl.xaxis.range) return;
  const r = fl.xaxis.range;
  const fr = fe._fullLayout && fe._fullLayout.xaxis &&
             fe._fullLayout.xaxis.range;
  if (fr && fr[0] === r[0] && fr[1] === r[1]) return;   // already glued
  Plotly.relayout(fe, { "xaxis.range": r.slice() });
}
function wireFeXSync() {
  const main = $("xasPlot");
  if (feSyncWired || !main || typeof main.on !== "function") return;
  feSyncWired = true;
  // relayouting: the wheel-zoom ticks (fe follows the zoom live);
  // relayout: box-zoom release, double-click reset, programmatic changes
  main.on("plotly_relayouting", syncFeXRange);
  main.on("plotly_relayout", syncFeXRange);
}

// F(E) sub-plot: the flux curve the detector sums are divided by - the
// selected normalization source made visible. Two feed paths: the norm
// view's /xasnorm payload, and loadFePreview()'s /flux fetch (raw view,
// the moment a method is picked in the dropdown). Both draw on the grid
// the main plot shows, with the same l/r margins and the same pinned
// range, so the strip shares one energy axis with the SDD + MCC plot.
//
// Linear interpolation of a product curve onto a target grid - the
// client-side twin of sgmcore.flux.resample_flux: energies outside the
// product's coverage come back null (gaps in the strip).
function resampleFluxTo(pe, pf, te) {
  const out = new Array(te.length).fill(null);
  if (!pe.length || pe.length !== pf.length || pe.length < 2) return out;
  const lo = pe[0], hi = pe[pe.length - 1];
  let j = 0;
  for (let i = 0; i < te.length; i++) {
    const x = te[i];
    if (x < lo || x > hi) continue;            // outside coverage: null
    while (j < pe.length - 2 && pe[j + 1] < x) j++;
    const x0 = pe[j], x1 = pe[j + 1], y0 = pf[j], y1 = pf[j + 1];
    if (y0 == null || y1 == null || x1 === x0) continue;
    out[i] = y0 + (y1 - y0) * (x - x0) / (x1 - x0);
  }
  return out;
}

function drawFePlot(d) {
  const el = $("fePlot");
  if (!el) return;
  const es = (d && d.energies) || [];
  const y = (d && d.flux) || [];
  if (!es.length || es.length !== y.length) {
    el.style.display = "none";
    return;
  }
  // Show BEFORE react: Plotly measures its container - reacting into a
  // display:none box lays the plot out at default size and its axis no
  // longer lines up with the plot above (responsive:true only re-measures
  // on window resize).
  el.style.display = "block";
  const title = `F(E) · ${d.label || d.method || "?"}` +
                (d.source === "committed" ? " · committed" : "");
  Plotly.react("fePlot",
    [{ x: es, y, name: "F(E)", mode: "lines",
       line: { color: "#e39a63", width: 1.6 } }],
    {
      paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
      font: { color: "#d7deec", size: 12 },
      // l/r margins identical to the main plot: the plot areas stack
      // exactly; same pinned energy range -> one common axis. The Σ-energy
      // window band mirrors the one above (same S.eroi state).
      margin: { l: 70, r: 16, t: 8, b: 40 },
      xaxis: { title: { text: "excitation energy (eV)" },
               gridcolor: "#2a3450", zeroline: false, hoverformat: ".2f",
               range: [es[0], es[es.length - 1]] },
      yaxis: { title: { text: title },
               gridcolor: "#2a3450", zeroline: false },
      showlegend: false, hovermode: "x unified", dragmode: false,
      shapes: xasWindowShapes(),
    }, { responsive: true, displaylogo: false });
  // the main plot may be zoomed already: keep the one shared axis glued
  // (react resolves after the redraw in this build; the call is idempotent)
  syncFeXRange();
}
function hideFePlot() {
  const el = $("fePlot");
  if (el) el.style.display = "none";
}

// Raw-view preview: picking a source in the three-mode box shows its curve
// under the plot right away - no need to switch to the normalized view
// first. The curve has its own energy grid (an off-line entry comes from a
// reference scan), so it is resampled onto the grid the main plot shows -
// one common axis; energies outside the source's coverage stay null (gaps
// in the strip). Cached per query: ROI/mode round-trips don't re-fetch,
// and off-line curves are immutable, so the cache never goes stale.
const fePreviewCache = {};   // query (source=/method=) -> /flux payload
let feSeq = 0;               // preview-vs-preview staleness (xasSeq covers
                             // load-vs-preview: a mode/ROI switch bumps it)
async function loadFePreview() {
  if (S.xasNorm) return;     // the normalized view owns the strip
  const xs = (S.xas && S.xas.energies) || [];
  // what to fetch: the explicit three-mode source, else a legacy ?flux=
  // method (old links keep their preview); nothing chosen -> no strip
  let q = null, label = null;
  if (S.normSource) {
    q = `source=${encodeURIComponent(S.normSource)}`;
    label = srcLabel(S.normSource);
  } else if (S.legacyMethod && S.legacyMethod !== "auto" &&
             S.legacyMethod !== "none") {
    q = `method=${encodeURIComponent(S.legacyMethod)}`;
    label = S.legacyMethod;
  }
  if (!q || S.valueMode === "fit" || !xs.length) {
    hideFePlot();
    return;
  }
  const seq = ++feSeq, xseq = xasSeq;
  let d = fePreviewCache[q];
  if (!d) {
    try {
      d = await api(`/api/dataset/${SCAN_ID}/flux?${q}`);
    } catch (e) {
      if (seq === feSeq && xseq === xasSeq) {
        hideFePlot();
        setFluxBanner({ kind: "none", reason: e.message });
      }
      return;
    }
    if (seq !== feSeq || xseq !== xasSeq) return;
    if (d && d.source && d.source !== "none") fePreviewCache[q] = d;
  }
  if (seq !== feSeq || xseq !== xasSeq) return;
  if (!d || d.source === "none" || !(d.energies || []).length
      || (d.flux || []).length !== (d.energies || []).length) {
    hideFePlot();            // nothing to show
    return;
  }
  // Already on the plotted grid, point for point? Draw as written - a
  // mon: curve rides the scan's measured en axis, the very axis the main
  // plot's energies come from, and measured en axes carry encoder jitter
  // (inversions and duplicates are normal), which resampleFluxTo's
  // sorted-grid assumption turns into invented gaps at the curve's ends
  // (gen1 4467: 13 of them). Any other source lives on its own grid:
  // interpolate onto the plotted one. A source that does not overlap the
  // scan's energies at all would draw an all-gap strip - say so instead
  let ry;
  if (d.energies.length === xs.length &&
      d.energies.every((e, i) => Math.abs(e - xs[i]) <= 1e-6)) {
    ry = d.flux;
  } else {
    ry = resampleFluxTo(d.energies, d.flux, xs);
  }
  if (!ry.some(v => v != null)) {
    hideFePlot();
    setFluxBanner({ kind: "none",
                    reason: `${label} does not overlap the scan's energies` });
    return;
  }
  let cov = "";
  if (d.n_nan) cov = `${d.n_nan} energies outside the source's coverage (gaps)`;
  else if ((d.warnings || []).length) cov = d.warnings[0];
  drawFePlot({ energies: xs, flux: ry,
               label: label || d.method || "?", source: d.source });
  setFluxBanner({ kind: "preview", label: label || d.method || "?",
                  cov, method: d.method, source: d.source });
}

async function loadXas() {
  if (!S.info || S.info.kind !== "stack") return;
  // Sequence token: a mode/region change invalidates any in-flight XAS load
  // (ROI fetch or the linexas polling loop), so a late resolution can never
  // draw over the view the user switched to - the header/title and the
  // curves on screen always describe the same payload.
  const seq = ++xasSeq;
  updateXasHeader();
  hideFePlot();          // cleared while loading: the raw path re-shows
                         // it via loadFePreview(), the norm path draws it
                         // from its own payload, fit never shows it
  if (S.valueMode === "fit") {
    if (S.xasNorm)
      setFluxBanner({ kind: "fitnote", prev: S.fluxStatus });
    await loadLineXas(seq); return;
  }
  if (S.xasNorm) { await loadXasNorm(seq); return; }
  xasProgress("");               // drop any leftover fit-progress overlay
  busy("parsing stack XAS… (first load may take ~20 s)");
  pendingOn("xas", "updating XAS…");
  try {
    const xroi = S.xroi ? `&xlo=${S.xroi[0]}&xhi=${S.xroi[1]}` : "";
    const xas = await api(`/api/dataset/${SCAN_ID}/xas?bins=256${xroi}${regionQ()}${clQ()}`);
    if (seq !== xasSeq) return;  // superseded: a newer mode/selection won
    pendingOff("xas");
    S.xas = xas;
    S.xasFit = null;
    fillOfflineSel();
    $("offlineSel").value = S.normSource && S.normSource.startsWith("offline:")
      ? S.normSource : "";
    // restore the real flux state if we were showing the fit-mode note
    if (S.fluxStatus && S.fluxStatus.kind === "fitnote" && S.fluxStatus.prev)
      setFluxBanner(S.fluxStatus.prev);
    drawXas();
    loadFePreview();     // the selected flux source, on this grid
    busy("");
  } catch (e) {
    if (seq === xasSeq) { pendingOff("xas"); busy("XAS error: " + e.message, true); }
  }
}

// Normalized XAS view: /xasnorm returns the flux-divided ROI-sum series per
// detector plus the edge-step-normalised unitless curves (pre-edge 0,
// post-edge 1). Where the scan has no monotonic edge the server reports a
// note and only the flux-divided curve exists - that is what gets drawn,
// with the note in the status line. Cluster (cl=) selection is not applied
// here; the normalized view always uses all pixels.
async function loadXasNorm(seq) {
  if (seq == null) seq = ++xasSeq;
  xasProgress("");
  busy("computing normalized XAS…");
  pendingOn("xas", "computing normalized XAS…");
  try {
    const xroi = S.xroi ? `&xlo=${S.xroi[0]}&xhi=${S.xroi[1]}` : "";
    // the unified three-mode source when one is chosen; a legacy ?flux=
    // method keeps working. "Nothing chosen" is a defensive fallback only
    // (the toggle requires an explicit source): auto resolution is retired,
    // so the server answers "none" and the catch below drops back to raw
    // with the explanation instead of silently normalising.
    let fq;
    if (S.normSource) fq = `source=${encodeURIComponent(S.normSource)}`;
    else if (S.legacyMethod) fq = `method=${encodeURIComponent(S.legacyMethod)}`;
    else fq = "method=auto";
    const d = await api(`/api/dataset/${SCAN_ID}/xasnorm?bins=256${xroi}` +
                        `${regionQ()}&${fq}` +
                        (S.ipfy ? "&inverse=1" : ""));
    if (seq !== xasSeq) return;
    pendingOff("xas");
    const intens = {};
    for (const det of Object.keys(d.intensity_flux || {})) {
      if (d.intensity_edge && d.intensity_edge[det]) intens[det] = d.intensity_edge[det];
      else intens[det] = d.intensity_flux[det];
    }
    S.xasNormInfo = d;
    // MCC channels, normalized the same way as the detectors (edge-step
    // where a monotonic edge exists, flux-divided otherwise), rebuilt as
    // per-energy rows - the shape drawXas() expects (mcc_cols[e][c])
    const nCh = Object.keys(d.mcc_flux || {}).length;
    const mccRows = [];
    for (let e = 0; e < d.energies.length; e++) {
      const row = [];
      for (let c = 0; c < nCh; c++) {
        const src = (d.mcc_edge && d.mcc_edge[c]) || d.mcc_flux[c];
        row.push(src ? src[e] : 0);
      }
      mccRows.push(row);
    }
    S.xas = { energies: d.energies, intensities: intens,
              has_mcc: mccRows.length > 0, mcc_cols: mccRows };
    // a synthesized group's monitor counters, normalized the same way as
    // gen3's MCC channels (mon_flux/mon_edge keyed by monitor name):
    // edge-step where a monotonic edge exists, flux-divided otherwise -
    // the shape drawXas()'s monitor strip expects (monitors[m] = series)
    if (d.mon_flux && Object.keys(d.mon_flux).length) {
      const monN = {};
      for (const m of Object.keys(d.mon_flux))
        monN[m] = (d.mon_edge && d.mon_edge[m]) || d.mon_flux[m];
      S.xas.monitors = monN;
    }
    S.xasFit = null;
    drawXas();
    // the strip + banner describe the actual source: the three-mode label
    // for inline:/offline:, the method for committed/legacy curves
    const src = String(d.source || "");
    const isSource = src.startsWith("inline:") || src.startsWith("offline:");
    d.label = normSrcLabel(d);
    drawFePlot(d);       // the normalization source itself, own strip
    if (src === "committed") {
      setFluxBanner({ kind: "committed", method: d.method,
                      ref: d.ref_scan_id });
    } else {
      setFluxBanner({ kind: "computed", label: d.label,
                      legacy: !isSource &&
                              !!(S.legacyMethod && S.legacyMethod !== "auto"),
                      warnings: d.coverage_warnings || [] });
    }
    busy("");
  } catch (e) {
    if (seq !== xasSeq) return;
    pendingOff("xas");
    busy("");
    // Never silently revert: the plot falls back to raw (all we have), the
    // toggle moves with an explanation, and the banner offers the fix.
    S.xasNorm = false;
    $("xasViewNorm").classList.remove("on");
    $("xasViewRaw").classList.add("on");
    pushUrlState();
    setFluxBanner({ kind: "none", reason: e.message });
    loadXas();
  }
}

// ---------------- three-mode normalization (phase 2) ----------------
// The F(E) source box: In-line (one MCC channel of this scan, charge nC
// with the per-point amplifier gains) vs Off-line (an approved off-line I0
// entry, shared across projects, this project's own first and marked).
// The two dropdowns are mutually exclusive - picking one clears the other -
// and the Create button (phase 3) builds a new off-line entry from this
// scan's own traces. The box replaces the old flux-method selector +
// "auto" + "Commit this scan"; old ?flux= links resolve through
// S.legacyMethod (see urlstate.js).
//
// Channel labels follow the authoritative wiring map (sgmcore.config:
// ch1 = I0, ch2 = TEY, ch3 = PD) and the gain engine's own rules
// (flux.channel_gain_key: I0 amp on the resolved I0 column - the per-scan
// override included -, TEY amp on ch2, PD amp elsewhere). Channels beyond
// that carry no assumed semantics: generic labels, PD gain, and the PD's
// historical wiring (e.g. ch4) stays unlabelled on purpose.

const MCC_NUM_COLUMNS = 8;   // sgmcore.config.MCC_NUM_COLUMNS: ch1..ch8

function inlineChannelLabel(col, i0col) {
  if (col === i0col) return `I0 · ch${col + 1}`;
  if (col === 1) return `TEY · ch${col + 1}`;
  if (col === 2) return `PD · ch${col + 1}`;
  return `ch${col + 1}`;
}

function inlineChannelTip(col, i0col) {
  if (col === i0col) return "I0 mesh current — I0 amplifier gain, charge nC";
  if (col === 1) return "TEY drain current — TEY amplifier gain, charge nC";
  if (col === 2) return "photodiode — PD amplifier gain, charge nC";
  return `MCC channel ${col + 1} — PD amplifier gain, charge nC ` +
         "(channel semantics not assumed)";
}

// gen1/2 .nxs scans: the file's own analog monitors are the in-line
// channels (mon:<name>). The values ride exactly as the archive wrote
// them - no gain, no rescaling, no unit claim (GEN12_PLAN.md §0.2.2) -
// so the labels say "as written" and nothing more.
function monChannelLabel(name) {
  const base = { i0: "I0", io_r: "I0", pd: "PD", pd1_r: "PD",
                 tey: "TEY", tey_r: "TEY" };
  return `${base[name] || `monitor ${name}`} · in-file, as written`;
}

function monChannelTip(name) {
  return `${name} — recorded in the file's own monitor channel; used as ` +
         "F(E) exactly as written (no gain, no rescaling)";
}

// synthesized groups: the group's own monitor counters (members' analog
// channels pooled per point onto the bin grid) are the in-line channels
// (mon:<name>) - the same counters the XAS panel's monitor strip draws,
// same "as written" honesty (GEN12_PLAN.md §0.2.2), pooled over members.
function groupMonLabel(name) {
  const base = { i0: "I0", io_r: "I0", pd: "PD", pd1_r: "PD",
                 tey: "TEY", tey_r: "TEY" };
  return `${base[name] || `monitor ${name}`} · group-synthesized`;
}

function groupMonTip(name) {
  return `${name} — the group's monitor counters pooled per point over ` +
         "the member scans; used as F(E) exactly as pooled (no gain, " +
         "no rescaling)";
}

// the In-line dropdown: one option per MCC channel of the scan. Scans
// without MCC frames cannot offer an inline source at all.
function fillInlineSel() {
  const sel = $("inlineSel");
  if (!sel) return;
  const d = S.info || {};
  if (d.source === "sample") {
    // a synthesized group's in-line channels are the group's own monitor
    // counters (members' analog channels pooled per point onto the bin
    // grid) - the same mon:<name> contract the gen1/2 file's monitors
    // ride, so the group normalizes like gen3 does. Synthesis keeps only
    // the six XAS counters, so no status-channel filtering is needed.
    // A mesh group has none (its x axis is energy, not a stack): say so.
    const mons = (d.monitors || []).filter(m => MON_ORDER.includes(m));
    if (!mons.length) {
      sel.innerHTML =
        `<option value="">no monitor counters in this group</option>`;
      sel.disabled = true;
      return;
    }
    sel.disabled = false;
    const opts = [`<option value="">— none —</option>`];
    for (const m of mons)
      opts.push(`<option value="mon:${m}" title="${escH(groupMonTip(m))}">` +
                `${escH(groupMonLabel(m))}</option>`);
    sel.innerHTML = opts.join("");
    return;
  }
  if (d.source === "nxs") {
    // gen1/2: the file's own analog monitors are the in-line channels
    // (mon:<name>, values as written). clock/temperature are status
    // channels, not flux-like - they stay out of the picker (they keep
    // showing in the XAS panel's monitor strip, which is theirs)
    const mons = (d.monitors || []).filter(m =>
      m !== "clock" && m !== "temp1" && m !== "temp2");
    if (!mons.length) {
      sel.innerHTML = `<option value="">no in-file monitors</option>`;
      sel.disabled = true;
      return;
    }
    sel.disabled = false;
    const opts = [`<option value="">— none —</option>`];
    for (const m of mons)
      opts.push(`<option value="mon:${m}" title="${escH(monChannelTip(m))}">` +
                `${escH(monChannelLabel(m))}</option>`);
    sel.innerHTML = opts.join("");
    return;
  }
  if (!d.has_mcc) {
    sel.innerHTML = `<option value="">no MCC frames</option>`;
    sel.disabled = true;
    return;
  }
  sel.disabled = false;
  const i0col = d.i0_column || 0;
  const opts = [`<option value="">— none —</option>`];
  for (let c = 0; c < MCC_NUM_COLUMNS; c++) {
    opts.push(`<option value="inline:${c + 1}" ` +
              `title="${escH(inlineChannelTip(c, i0col))}">` +
              `${escH(inlineChannelLabel(c, i0col))}</option>`);
  }
  sel.innerHTML = opts.join("");
}

// the Off-line dropdown: the approved entries, this project's own first
// and marked ★ (the list API sorts + marks them); coverage in the label.
// An entry whose curve file went missing cannot be picked.
function scanEvRange() {
  const xs = (S.xas && S.xas.energies) || [];
  if (!xs.length) return null;
  return [Math.min(...xs), Math.max(...xs)];
}

function fillOfflineSel() {
  const sel = $("offlineSel");
  if (!sel) return;
  if (S.info && S.info.source === "sample") {
    // off-line I0 entries normalise via /xasnorm, which a virtual scan
    // refuses (no MCC/flux machinery); building one needs the XAS
    // traces the group does not have either
    sel.innerHTML =
      `<option value="">not available for synthesized groups</option>`;
    sel.disabled = true;
    const cb = $("createOfflineBtn");
    if (cb) {
      cb.disabled = true;
      cb.title = "off-line I0 normalisation is not available for " +
                 "synthesized groups";
    }
    return;
  }
  const all = S.offlineEntries;
  if (all == null) {
    sel.innerHTML = `<option value="">list unavailable</option>`;
    sel.disabled = true;
    return;
  }
  // only entries whose coverage overlaps this scan's energy range (the
  // currently picked one stays listed so the select mirrors S.normSource)
  const rng = scanEvRange();
  const entries = all.filter(e => !rng || `offline:${e.id}` === S.normSource ||
    (e.ev_min != null && e.ev_max != null &&
     e.ev_min <= rng[1] && e.ev_max >= rng[0]));
  if (!entries.length) {
    sel.innerHTML = `<option value="">no approved entries for this energy range</option>`;
    sel.disabled = true;
    return;
  }
  sel.disabled = false;
  const opts = [`<option value="">— none —</option>`];
  for (const e of entries) {
    let label = (e.own ? "★ " : "") + e.name;
    if (e.ev_min != null && e.ev_max != null)
      label += ` · ${fmtEv(e.ev_min)}–${fmtEv(e.ev_max)} eV`;
    if (e.n_nan) label += ` · ${e.n_nan} gap${e.n_nan === 1 ? "" : "s"}`;
    if (!e.own && e.project) label += ` · ${e.project}`;
    if (e.curve_missing) label += " · curve missing";
    const tip = [
      e.creator ? `created by ${e.creator}` : "created by the system",
      e.created_at ? String(e.created_at).slice(0, 10) : null,
      e.conversion_preset ? `conversion: ${e.conversion_preset}` : null,
      e.source_scan_id ? `from scan ${e.source_scan_id}` : null,
      e.own ? "this project's own entry" : null,
    ].filter(Boolean).join(" · ");
    opts.push(`<option value="offline:${e.id}" title="${escH(tip)}"` +
              `${e.curve_missing ? " disabled" : ""}>${escH(label)}</option>`);
  }
  sel.innerHTML = opts.join("");
}

// human-readable label of a unified source ("inline:<ch>" / "offline:<id>"
// / "mon:<name>")
function srcLabel(src) {
  if (!src) return "?";
  const m = /^inline:(\d+)$/.exec(src);
  if (m) return inlineChannelLabel(+m[1] - 1, (S.info && S.info.i0_column) || 0);
  if (src.startsWith("mon:"))
    return (S.info && S.info.source === "sample")
      ? groupMonLabel(src.slice(4)) : monChannelLabel(src.slice(4));
  if (src.startsWith("offline:")) {
    const e = (S.offlineEntries || []).find(x => `offline:${x.id}` === src);
    return e ? (e.own ? "★ " : "") + e.name : `off-line entry ${src.slice(8)}`;
  }
  return src;
}

// the label of whatever a /xasnorm (or /flux) payload was computed from:
// the source label for inline:/offline:/mon:, the method for
// committed/legacy
function normSrcLabel(info) {
  if (!info) return "?";
  const src = String(info.source || "");
  if (src.startsWith("inline:") || src.startsWith("offline:") ||
      src.startsWith("mon:"))
    return srcLabel(src);
  return info.method || "?";
}

// highlight the segment carrying a source (at most one)
function normBoxActive() {
  $("segInline").classList.toggle("on",
    !!S.normSource && (S.normSource.startsWith("inline:") ||
                       S.normSource.startsWith("mon:")));
  $("segOffline").classList.toggle("on",
    !!S.normSource && S.normSource.startsWith("offline:"));
}

// the banner for "nothing chosen": the row is buttons only - the source
// controls and the action buttons carry the guidance as hover help, and
// the committed flux products are discoverable through the Off-line
// dropdown (the approved entries are listed there). The only text that
// may remain is a one-shot note from the URL (an unavailable nsrc= link)
// or a failure reason: the two things the controls cannot say.
function defaultBanner() {
  const st = { kind: "none" };
  if (S.urlNote) { st.reason = S.urlNote; S.urlNote = null; }
  return st;
}

// pick / clear the F(E) source. Mutually exclusive between the segments:
// the selects mirror S, the other one drops back to "— none —".
function setNormSource(src) {
  src = src || null;
  if (src === S.normSource) return;
  S.normSource = src;
  S.legacyMethod = null;      // an explicit pick retires a legacy method
  window.fluxUserTouched = true;
  $("inlineSel").value = src && (src.startsWith("inline:") ||
                                 src.startsWith("mon:")) ? src : "";
  $("offlineSel").value = src && src.startsWith("offline:") ? src : "";
  normBoxActive();
  pushUrlState();
  syncNormButton();
  if (S.xasNorm) { loadXas(); return; }
  if (!src) { setFluxBanner(defaultBanner()); loadFePreview(); return; }
  // provisional banner while the curve loads; loadFePreview refines it
  // (coverage) or replaces it with the failure reason
  setFluxBanner({ kind: "preview", label: srcLabel(src) });
  loadFePreview();
}

// ---------------- flux status banner (phase 3b) ----------------
// One line above the XAS plot that always states what F(E) is and where it
// comes from, with the fix offered when there is none. Kinds:
//   loading | preview | computed | committed | none | fitnote
// ("Commit this scan" is gone with the flux selector - committing lives
// on the Normalization page.)

function escH(s) {
  return String(s).replace(/[&<>"']/g, c => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}

function setFluxBanner(st) {
  S.fluxStatus = st;
  const el = $("fluxStatus");
  let html = "", actions = "";
  if (st.kind === "loading") {
    html = `<span class="spin">◐</span> checking flux…`;
  } else if (st.kind === "preview") {
    html = `F(E) source: <b>${escH(st.label)}</b> — computed on the fly`;
    if (st.cov) html += ` <span class="dim">· ${escH(st.cov)}</span>`;
  } else if (st.kind === "computed") {
    html = `Normalized with <b>${escH(st.label)}</b> — computed on the fly`;
    if (st.legacy)
      html += ` <span class="dim">· legacy flux method — pick an In-line ` +
              `or Off-line source to switch</span>`;
    if ((st.warnings || []).length)
      html += ` <span class="dim">· ${escH(st.warnings.join("; "))}</span>`;
  } else if (st.kind === "committed") {
    html = `Normalized with <b>${escH(st.method)}</b> ` +
           `<span class="chip good">committed</span>` +
           (st.ref ? ` · reference scan ${escH(st.ref)}` : "");
  } else if (st.kind === "fitnote") {
    html = `the normalized view applies to the ROI-sum XAS only`;
  } else if (st.kind === "sample") {
    html = `Synthesized group — raw ROI sums. Normalize with the ` +
           `group's own monitor counters (In-line dropdown); MCC ` +
           `channels and Off-line I0 entries are gen3 features.`;
  } else {   // none
    // buttons only: the guidance used to live here as prose ("No flux
    // data - choose an In-line channel or an Off-line I0 source,
    // otherwise nothing is applied"), repeating what the row's controls
    // and their hover help already say. A failure reason (a dead flux
    // probe, a source that does not overlap the scan, an unavailable
    // nsrc= link) is the one thing the controls cannot say, so it stays.
    html = st.reason ? `<span class="dim">${escH(st.reason)}</span>` : "";
    actions =
      `<button class="btn sm" id="fluxChoose" title="choose the F(E) source: an In-line channel of this scan (an MCC channel on gen3, one of the file's own monitors on gen1/2), or an approved Off-line I0 entry - until one is chosen nothing is divided by flux and the XAS shows raw ROI sums">Choose source</button> ` +
      (S.info && S.info.project
        ? `<a class="btn sm" href="/normalization/${escH(projKey(S.info))}" title="the project's normalization page: committed flux products (approved off-line I0 curves) are managed there">Open normalization</a>`
        : "");
  }
  if ((st.kind === "computed" || st.kind === "committed") &&
      S.xasNormInfo &&
      !Object.keys(S.xasNormInfo.intensity_edge || {}).length)
    html += ` <span class="dim">· flux-divided only (no monotonic edge)</span>`;
  el.innerHTML = html + (actions
    ? ` <span style="margin-left:10px;white-space:nowrap">${actions}</span>`
    : "");
  // an empty status must not hold its 220px column open: the source
  // controls sit right behind the (now text-free) action buttons
  el.style.flex = html ? "1" : "0 0 auto";
  el.style.minWidth = html ? "220px" : "0";
  const chb = $("fluxChoose");
  if (chb) chb.addEventListener("click", () => {
    const s = $("inlineSel");
    (s.disabled ? $("offlineSel") : s).focus();
  });
  syncNormButton();
}

// the normalized toggle requires an explicit source - nothing is applied
// until the user chooses. Auto resolution is retired (phase 4), so a bare
// ?view=norm link stays on raw too (applyUrlState leaves the toggle off).
function syncNormButton() {
  const btn = $("xasViewNorm");
  let reason = "";
  if (S.info && S.info.source === "sample" &&
      !(S.info.monitors || []).length)
    reason = "this group has no monitor counters to normalize with";
  else if (!S.normSource && !S.legacyMethod)
    reason = "choose an In-line or Off-line flux source first";
  btn.disabled = !!reason;
  btn.title = reason ||
    "flux-divided; edge-step normalised (pre 0 / post 1) when the scan has a monotonic edge";
}

// Fit-intensity XAS: the selected component's per-pixel NNLS amplitude,
// summed over the map pixels, at every stack energy - one curve per
// detector. The server fits the maps in the background (disk-cached);
// progress is shown inside the XAS plot window until it is done.
const lineXasCache = {};    // line -> payload (survives mode switches)
// increments on every loadXas()/loadLineXas() intent; async completions
// check it so a superseded load never draws (see loadXas)
let xasSeq = 0;
function xasProgress(msg) {
  const p = $("xasProgress");
  p.style.display = msg ? "flex" : "none";
  p.innerHTML = msg ? `<div style="max-width:80%">${msg}</div>` : "";
}
async function loadLineXas(seq) {
  if (seq == null) seq = ++xasSeq;
  const line = S.fitLine;
  const cacheKey = line + "|" + (S.fitLinesApplied||[]).join(",") +
                   "|" + (S.mroi ? "r:" + S.mroi.join(",") : "") +
                   "|" + (S.mpoly ? "p:" + S.mpoly.length + ":" +
                        S.mpoly.map(p => p[0].toFixed(3) + "," + p[1].toFixed(3)).join(";")
                        : "");
  if (lineXasCache[cacheKey]) {
    if (seq !== xasSeq) return;
    xasProgress("");
    S.xasFit = lineXasCache[cacheKey];
    S.xas = { energies: S.xasFit.energies,
              intensities: S.xasFit.intensities, has_mcc: false };
    drawXas();
    return;
  }
  xasProgress(`<span class="spin" style="font-size:28px">◐</span>` +
    `fitting <b>${compLabel(line)}</b> across the stack…<br>` +
    `<span class="dim" style="font-size:12px">per-pixel NNLS fits at every ` +
    `energy × detector, cached on disk</span>`);
  try {
    for (;;) {
      // superseded (mode/region/line changed): stop polling without drawing
      if (seq !== xasSeq) return;
      const r = await api(`/api/dataset/${SCAN_ID}/linexas?line=` +
                          encodeURIComponent(line) +
                          fitLinesParam(S.fitLinesApplied) + regionQ());
      if (seq !== xasSeq) return;
      if (r.state === "done") {
        xasProgress("");
        lineXasCache[cacheKey] = r;
        S.xasFit = r;
        S.xas = { energies: r.energies, intensities: r.intensities,
                  has_mcc: false };
        drawXas();
        return;
      }
      const p = r.progress || {};
      xasProgress(`<span class="spin" style="font-size:28px">◐</span>` +
        `fitting <b>${compLabel(line)}</b> across the stack…<br>` +
        `${p.done != null && p.total ? `${p.done} / ${p.total} ` : ""}` +
        `detector-energy fits`);
      await new Promise(res => setTimeout(res, 2000));
    }
  } catch (e) {
    if (seq === xasSeq)
      xasProgress(`<span style="color:#e37a7a">fit XAS failed: ` +
        `${e.message}</span>`);
  }
}

// ---------------- flux-normalized XAS view ----------------
// the three-mode source box + raw|normalized toggle in the XAS panel
// header row. Picking a source shows its F(E) under the plot (raw view)
// or normalizes with it (normalized view); see /xasnorm.
function setXasNorm(on) {
  if (on === S.xasNorm) return;
  window.fluxUserTouched = true;
  S.xasNorm = on;
  $("xasViewRaw").classList.toggle("on", !on);
  $("xasViewNorm").classList.toggle("on", on);
  pushUrlState();
  loadXas();
}
$("inlineSel").addEventListener("change",
  () => setNormSource($("inlineSel").value));
$("offlineSel").addEventListener("change",
  () => setNormSource($("offlineSel").value));
$("xasViewRaw").addEventListener("click", () => setXasNorm(false));
$("xasViewNorm").addEventListener("click", () => setXasNorm(true));

// IPFY display toggle: the raw SDD sums invert (1/x), and when the
// normalized view is on the server inverts before normalizing (inverse=1
// on /xasnorm) - so flipping it there must refetch, not just redraw. The
// fit view shows fit intensities, not raw SDD sums: IPFY does not apply.
$("ipfyChk").addEventListener("change", () => {
  S.ipfy = $("ipfyChk").checked;
  if (S.valueMode === "fit") return;
  if (S.xasNorm) loadXas();
  else if (S.xas) drawXas();
});

