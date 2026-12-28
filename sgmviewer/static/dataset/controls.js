"use strict";

// ---------------- mode / ROI controls ----------------
function setMode(m) {
  S.mode = m;
  // no energy slider in the map window: stacks integrate the dual
  // excitation-window slider (XAS panel) and flat/survey scans have a
  // single excitation energy, so the old single-eV row never shows.
  // The element stays (hidden) for URL-state compatibility.
  $("evRow").style.display = "none";
  refreshMap();
}
// one place for "the region changed": the map keeps its full extent and
// dims outside the region client-side; the spectrum panel and XAS refetch
// restricted to the region
function regionChanged() {
  S.regionVer++;
  clearCluster(false);      // a cluster run is tied to the selection it used
  queueColorize();          // rebuild the dimmed raster + region outline
  S.xrfFitted = false;      // the fitted view is for the old region
  S.sdd4Fit = {};
  loadXrfSum();
  loadXas();
}
function setMroi(v) {
  S.mroi = v;
  S.mpoly = null;           // rectangle and lasso are mutually exclusive
  $("mroiTxt").value = v ? v.map(x => +x.toFixed(3)).join(",") : "";
  pushUrlState();
  regionChanged();
}
function setMpoly(pts) {
  S.mpoly = pts && pts.length >= 3 ? pts : null;
  S.mroi = null;
  $("mroiTxt").value = "";
  pushUrlState();
  regionChanged();
}
$("mroiApply").addEventListener("click", () => {
  const v = $("mroiTxt").value.split(",").map(parseFloat);
  setMroi(v.length === 4 && v.every(isFinite) ? v : null);
});
$("mroiClear").addEventListener("click", () => { setMroi(null); setMpoly(null); });
function syncSelBtns() {
  $("regionBtn").classList.toggle("on", S.regionMode);
  $("lassoBtn").classList.toggle("on", S.lassoMode);
  canvas.style.cursor = (S.regionMode || S.lassoMode) ? "crosshair" : "";
}
$("regionBtn").addEventListener("click", () => {
  S.regionMode = !S.regionMode;
  if (S.regionMode) S.lassoMode = false;
  syncSelBtns();
});
$("lassoBtn").addEventListener("click", () => {
  S.lassoMode = !S.lassoMode;
  if (S.lassoMode) S.regionMode = false;
  syncSelBtns();
});
function setXroiInputs(lo, hi) {
  if ($("xroiLo")) $("xroiLo").value = +(+lo).toFixed(1);
  if ($("xroiHi")) $("xroiHi").value = +(+hi).toFixed(1);
}
// Explain the default window ("C K scan -> C K-alpha 277 eV") next to the
// inputs; cleared once the user types their own window (it is theirs then).
function setXroiWhy(info) {
  const el = $("xroiWhy");
  if (!el) return;
  if (!info || !info.line) { el.hidden = true; return; }
  const basis = info.basis && info.basis !== "fallback"
    ? info.basis.split(":")[0] : "no edge found";
  el.textContent = `${basis} -> ${info.line.replace("_", " ")} ${(+info.energy).toFixed(1)} eV`;
  el.title = `Default XRF window centred on the ${info.line.replace("_", " ")}` +
    ` emission line of the scan's ${info.edge || "unidentified edge"} ` +
    `(${info.basis || "fallback"}); +/- ${info.half_ev} eV, clipped to the scanned range.`;
  el.hidden = false;
}
function commitXroi(lo, hi) {
  S.xroi = [lo, hi];
  setXroiInputs(lo, hi);
  setXroiWhy(null);          // user's window now; the default's reason is stale
  pushUrlState();            // the committed window is shareable
  loadXas();      // XAS traces use the same XRF window
  redrawXrf();
  refreshMap();
}
if ($("xroiApply")) $("xroiApply").addEventListener("click", () => {
  const lo = parseFloat($("xroiLo").value), hi = parseFloat($("xroiHi").value);
  if (isFinite(lo) && isFinite(hi) && hi > lo) commitXroi(lo, hi);
});
// ROI box edits apply by themselves; debounced so typing a window does not
// refetch the map between keystrokes
let xroiTimer = null;
function xroiInputsEdited() {
  clearTimeout(xroiTimer);
  xroiTimer = setTimeout(() => {
    const lo = parseFloat(($("xroiLo")||{}).value), hi = parseFloat(($("xroiHi")||{}).value);
    if (isFinite(lo) && isFinite(hi) && hi > lo) commitXroi(lo, hi);
  }, 250);
}
if ($("xroiLo")) $("xroiLo").addEventListener("change", xroiInputsEdited);
if ($("xroiHi")) $("xroiHi").addEventListener("change", xroiInputsEdited);
let evTimer = null;
$("evSlider").addEventListener("input", e => {
  S.ev = parseFloat(e.target.value);
  $("evLabel").textContent = S.ev.toFixed(2) + " eV";
  // on maps/surveys a cluster run is pinned to one excitation energy:
  // moving the slider makes the overlay stale
  if (S.info && S.info.kind !== "stack" && S.cl) clearCluster(false);
  clearTimeout(evTimer);
  evTimer = setTimeout(() => {
    pushUrlState();
    refreshMap();
    S.xrfFitted = false;    // the fitted view is for the old energy
    S.sdd4Fit = {};
    loadXrfSum();
  }, 120);
});

// ---------------- dual excitation-energy range slider (stacks) ---------- //
// The stack summary map integrates the XRF ROI over an excitation-energy
// window; the two thumbs replace the old numeric "energy ROI" inputs.
function evRangeEnergies() {
  return (S.info && S.info.completed_energies) || [];
}
let evRangeTimer = null;
function evRangeUpdateLabel() {
  const es = evRangeEnergies();
  const lo = parseFloat($("evLo").value), hi = parseFloat($("evHi").value);
  const min = parseFloat($("evLo").min), max = parseFloat($("evLo").max);
  const f = $("evFill");
  f.style.left = ((lo - min) / (max - min || 1) * 100) + "%";
  f.style.width = ((hi - lo) / (max - min || 1) * 100) + "%";
  const n = es.filter(e => e >= lo - 1e-9 && e <= hi + 1e-9).length;
  $("evRangeLabel").textContent =
    `Σ energy ${lo.toFixed(1)} – ${hi.toFixed(1)} eV · ${n}/${es.length} eV` +
    (n === 0 ? " (none in range)" : "");
  // the plot mirrors the slider: shaded band over the selected window
  const gd = $("xasPlot");
  if (gd && gd._fullLayout)
    Plotly.relayout(gd, { shapes: xasWindowShapes() });
}
// The shaded window band drawn on the XAS plot: the dual slider's selection
// made visible, so plot and slider always show the same excitation-energy
// window (full range = no band). Replaces the old single-eV marker line,
// which was a second, competing way to pick energies on this plot.
function xasWindowShapes() {
  if (!S.eroi) return [];
  const [lo, hi] = S.eroi;
  const edge = "rgba(79, 163, 227, 0.75)";
  return [
    { type: "rect", xref: "x", yref: "paper", x0: lo, x1: hi, y0: 0, y1: 1,
      fillcolor: "rgba(79, 163, 227, 0.13)", line: { width: 0 },
      layer: "below" },
    { type: "line", xref: "x", yref: "paper", x0: lo, x1: lo, y0: 0, y1: 1,
      line: { color: edge, width: 1.5 } },
    { type: "line", xref: "x", yref: "paper", x0: hi, x1: hi, y0: 0, y1: 1,
      line: { color: edge, width: 1.5 } },
  ];
}
// NOTE: there used to be an evRangeAlign() here that pixel-aligned the
// slider track to the XAS plot's x axis - a leftover from when the slider
// sat in the left column and the plot was drawn elsewhere. The slider now
// lives directly under the XAS plot (inside the XAS panel), so it flows
// naturally with the panel: flex: 1 in the toolbar, min-width 220px, and
// the shaded window band on the plot mirrors the selection.
function evRangeEdited(which) {
  clearCluster(false);      // the window changed: the cluster run is stale
  const step = parseFloat($("evLo").step) || 1;
  let lo = parseFloat($("evLo").value), hi = parseFloat($("evHi").value);
  // thumbs may not cross
  if (which === "lo" && lo > hi - step) { lo = hi - step; $("evLo").value = lo; }
  if (which === "hi" && hi < lo + step) { hi = lo + step; $("evHi").value = hi; }
  evRangeUpdateLabel();
  clearTimeout(evRangeTimer);
  evRangeTimer = setTimeout(() => {
    const min = parseFloat($("evLo").min), max = parseFloat($("evLo").max);
    const eps = (max - min) * 1e-6 + 1e-9;
    // full range == no restriction (server default: all energies)
    const prev = S.eroi;
    S.eroi = (lo <= min + eps && hi >= max - eps) ? null : [lo, hi];
    evRangeUpdateLabel();   // band mirrors the committed window
    pushUrlState();
    if (JSON.stringify(prev) === JSON.stringify(S.eroi)) return;
    // the window restricts the summary map AND the XRF spectrum/fit;
    // touching it also brings the page back from energy-resolved views
    if (S.mode !== "summary") setMode("summary");
    else refreshMap();
    S.xrfFitted = false;   // any fit view on screen is for the old window
    S.sdd4Fit = {};
    loadXrfSum();
  }, 150);
}
$("evLo").addEventListener("input", () => evRangeEdited("lo"));
$("evHi").addEventListener("input", () => evRangeEdited("hi"));
function initEvRange() {
  const es = evRangeEnergies();
  if (!es.length) return;
  const lo = $("evLo"), hi = $("evHi");
  const min = es[0], max = es[es.length - 1];
  // fine step so the thumbs land exactly on the first/last energy even for
  // narrow-range stacks (a coarse step would snap hi below the max and
  // silently drop the top energy from the window)
  const step = (max - min) / 1000 || 1;
  lo.min = hi.min = min; lo.max = hi.max = max;
  lo.step = hi.step = step;
  lo.value = min; hi.value = max;
  S.eroi = null;
  evRangeUpdateLabel();
}
// Once the XAS payload is on screen, bind the slider's value range to the
// data it plots (identical to completed_energies in practice, but the plot
// is the source of truth): the slider then spans exactly the extents of the
// XAS curve.
function evRangeSyncFromXas() {
  const es = (S.xas && S.xas.energies) || [];
  if (!es.length) return;
  const lo = $("evLo"), hi = $("evHi");
  const min = es[0], max = es[es.length - 1];
  if (+lo.min === min && +lo.max === max) return;
  lo.min = hi.min = min; lo.max = hi.max = max;
  lo.step = hi.step = (max - min) / 1000 || 1;
  if (S.eroi) {
    lo.value = Math.min(Math.max(S.eroi[0], min), max);
    hi.value = Math.min(Math.max(S.eroi[1], min), max);
  } else {
    lo.value = min; hi.value = max;
  }
  evRangeUpdateLabel();
}
