"use strict";

// ---------------- k-means clustering (stacks) ----------------
// The map becomes the categorical cluster view; legend chips toggle
// clusters into a selection (unselected pixels dim) and the spectra/XAS
// combine over the UNION of the selected clusters via cl=/ctok= on the
// sum endpoints - cl= is a comma-separated id list server-side.
function clQ() {
  return (S.cl && S.clSel && S.clSel.length)
    ? `&cl=${S.clSel.join(",")}&ctok=${S.cl.key}` : "";
}
function clearCluster(refetch) {
  if (!S.cl && S.clSel == null) return;
  S.cl = null; S.clSel = null;
  $("clLegend").style.display = "none";
  $("clLegend").innerHTML = "";
  $("elbowPop").style.display = "none";
  $("clInfo").textContent = "";
  sizeCanvasToMap();      // the colourbar strip is back: re-fit the box
  renderMap();
  pushUrlState();         // the cluster view is gone: ?ck=&cl= come off
  if (refetch) { S.xrfFitted = false; S.sdd4Fit = {}; loadXrfSum(); loadXas(); }
}
function renderClLegend() {
  const el = $("clLegend");
  if (!S.cl) { el.style.display = "none"; el.innerHTML = ""; return; }
  el.style.display = "";
  el.innerHTML = "";
  const sel = S.clSel || [];
  for (let c = 0; c < S.cl.k; c++) {
    const on = sel.includes(c);
    const chip = document.createElement("span");
    chip.className = "clchip" + (on ? " sel" : "");
    const sw = document.createElement("span");
    sw.className = "sw";
    sw.style.background = CL_COLORS[c % CL_COLORS.length];
    chip.appendChild(sw);
    chip.appendChild(document.createTextNode(`${c} · ${S.cl.counts[c]} px`));
    chip.title = on ? "remove from the selection"
                    : "add to the selection (spectra combine over the union of the selected clusters)";
    chip.addEventListener("click", () => {
      const cur = S.clSel || [];
      const next = cur.includes(c) ? cur.filter(x => x !== c)
                                   : cur.concat(c).sort((a, b) => a - b);
      S.clSel = next.length ? next : null;
      renderClLegend();
      renderMap();
      pushUrlState();       // the selection is shareable (?cl=)
      S.xrfFitted = false; S.sdd4Fit = {}; loadXrfSum(); loadXas();
    });
    el.appendChild(chip);
  }
}
async function runCluster(elbow) {
  const k = Math.min(12, Math.max(2, parseInt($("clK").value, 10) || 4));
  $("clK").value = k;
  const stack = S.info && S.info.kind === "stack";
  const d = stack ? 0 :
    Math.max(0, Math.min(64, parseInt($("clD").value, 10) || 0));
  // non-stack: cluster at the excitation energy of the current view
  const evQ = (!stack && S.ev != null) ? `&ev=${S.ev}` : "";
  // the overlay gets the same stream-shift treatment as the intensity map
  // it replaces: the scan-wide lag resamples the per-point label stream
  // (integer nearest-recording - labels are categorical), including the
  // user's nudge offset and slip term
  const shiftQ = $("shiftChk").checked
    ? "&shift=1" + shiftOffQ() + slipQ() : "";
  // the label grid is binned onto the layout of the map on screen: an
  // interrupted recording covers only part of the coordinate stream while
  // the raster on screen (e.g. the RGB composite) spans the full extent -
  // sending S.extent keeps the overlay cell-aligned with it
  const extQ = (!stack && S.extent) ? "&ext=" + S.extent.join(",") : "";
  const q = `det=${specDet()}&k=${k}` +
            `&norm=${encodeURIComponent($("clNorm").value)}` +
            (stack ? "" : `&d=${d}`) +
            `${eroiQ()}${evQ}${shiftQ}${extQ}${regionQ()}${elbow ? "&elbow=1" : ""}`;
  busy(elbow ? "computing inertia curve…" : "clustering…");
  pendingOn("cluster", elbow ? "computing inertia curve…" : "clustering…");
  try {
    const r = await api(`/api/dataset/${SCAN_ID}/cluster?${q}`);
    pendingOff("cluster");
    if (elbow) { showElbow(r.elbow); busy(""); return; }
    const bin = atob(r.grid);
    const grid = new Int8Array(bin.length);
    for (let i = 0; i < bin.length; i++) grid[i] = bin.charCodeAt(i);
    // a re-run (e.g. toggling shift) keeps the current isolation: shift
    // does not change the labels or the token, so the spectrum masks stay
    // valid
    const prevSel = S.clSel || [];
    S.cl = { key: r.key, k: r.k, counts: r.counts, nValid: r.n_valid,
             nTotal: r.n_total, grid, gw: r.gw, gh: r.gh,
             ver: (S.cl ? S.cl.ver + 1 : 1) };
    // keep the selection across re-runs (shift toggles), dropping ids the
    // new k no longer has
    const kept = prevSel.filter(c => c < r.k);
    S.clSel = kept.length ? kept : null;
    // the cluster view drops the colourbar strip: re-fit the canvas box
    sizeCanvasToMap();
    let info = `${r.k} clusters over ${r.n_valid}/${r.n_total} px`;
    if (r.explained && r.explained.length) {
      // how much spectral variance the PCA projection keeps
      const tot = r.explained.reduce((a, b) => a + b, 0);
      info += ` · PCA keeps ${(tot * 100).toFixed(1)}% var`;
    }
    if (r.shift) {
      // the applied lag: a map's label stream corrects with the excitation
      // energy's own measured lag (lag_source "energy"), a stack's with the
      // pooled scan-wide one
      const lagV = r.shift.lag_applied != null ? r.shift.lag_applied
        : r.shift.lag;
      info += r.shift.applied
        ? ` · shift ${(lagV >= 0 ? "+" : "") + lagV.toFixed(2)} samples` +
          (r.shift.lag_source === "energy" ? " · ev lag" : "") +
          (r.shift.offset
            ? ` · offset ${(r.shift.offset >= 0 ? "+" : "") + r.shift.offset.toFixed(2)}`
            : "")
        : ` · shift: ${r.shift.note || "not applied"}`;
    }
    $("clInfo").textContent = info;
    renderClLegend();
    renderMap();
    pushUrlState();         // the cluster spec + selection are shareable
    busy("");
  } catch (e) {
    pendingOff("cluster");
    busy("cluster: " + e.message, true);
  }
}
function showElbow(curve) {
  const el = $("elbowPop");
  if (!curve || !curve.length) { el.style.display = "none"; return; }
  if (el.style.display !== "none") { el.style.display = "none"; return; }
  const w = 280, h = 130, padL = 10, padB = 18, padT = 10;
  const mx = Math.max(...curve) || 1;
  const X = i => padL + i * (w - 2 * padL) / (curve.length - 1);
  const Y = v => h - padB - (v / mx) * (h - padB - padT);
  const pts = curve.map((v, i) => `${X(i)},${Y(v)}`).join(" ");
  el.innerHTML =
    `<div style="font-size:12px;margin-bottom:4px">inertia vs k
       <span class="dim">(elbow)</span></div>
     <svg width="${w}" height="${h}">
       <polyline points="${pts}" fill="none" stroke="#4fa3e3" stroke-width="1.5"/>
       ${curve.map((v, i) => `<circle cx="${X(i)}" cy="${Y(v)}" r="2"
            fill="#4fa3e3"/><text x="${X(i)}" y="${h - 5}" fill="#8b93a7"
            font-size="9" text-anchor="middle">${i + 1}</text>`).join("")}
     </svg>`;
  el.style.display = "";
}
$("clRun").addEventListener("click", () => runCluster(false));
$("clElbow").addEventListener("click", () => runCluster(true));
$("clClear").addEventListener("click", () => clearCluster(true));

let dragging = false;
let regionDrag = null;   // {u0, v0, u1, v1} while drawing a region rect
let lassoDrag = null;    // {pts: [[u,v],...]} while drawing a freehand region
let scaleDrag = null;    // {mode: hi|lo|pan, grabU, lo0u, hi0u} colour-scale drag
const LASSO_MIN_STEP = 0.004;   // grid-fraction distance between stored pts
function canvasDev(e) {
  const rect = canvas.getBoundingClientRect();
  return { x: (e.clientX - rect.left) * (canvas.width / rect.width),
           y: (e.clientY - rect.top) * (canvas.height / rect.height) };
}
// Did the press land on the colour-scale dual slider? If so, start the drag.
function scaleTrackHit(e) {
  if (!S.grid || S.rgbMode || S.cl || !S.extent) return false;
  const g = trackGeom(), p = canvasDev(e), slop = TRACK_SLOP * g.dpr;
  if (p.x < g.tx - slop || p.x > g.tx + g.trackW + slop) return false;
  if (p.y < g.y0 - 10 * g.dpr || p.y > g.y1 + 10 * g.dpr) return false;
  const cl = t => Math.min(1, Math.max(0, t));
  const hy0 = g.y0 + cl(trackTVal(scaleHi)) * (g.y1 - g.y0);
  const hy1 = g.y0 + cl(trackTVal(scaleLo)) * (g.y1 - g.y0);
  const grab = 9 * g.dpr;
  let mode;
  if (Math.abs(p.y - hy0) <= grab) mode = "hi";
  else if (Math.abs(p.y - hy1) <= grab) mode = "lo";
  else if (p.y > hy0 && p.y < hy1) mode = "pan";
  else mode = p.y < (hy0 + hy1) / 2 ? "hi" : "lo";   // outside: jump nearest
  scaleDrag = { mode,
                grabU: trackValT(cl((p.y - g.y0) / (g.y1 - g.y0))),
                lo0u: trackUnit(scaleLo), hi0u: trackUnit(scaleHi) };
  canvas.classList.add("dragging");
  scaleDragMove(e);
  return true;
}
function scaleDragMove(e) {
  const g = trackGeom(), p = canvasDev(e);
  const t = Math.min(1, Math.max(0, (p.y - g.y0) / (g.y1 - g.y0)));
  const [a, b] = trackBounds();
  const u = trackValT(t);
  const gap = (b - a) / 500;               // keep the window from collapsing
  if (scaleDrag.mode === "hi") {
    scaleHi = trackFromUnit(Math.max(u, trackUnit(scaleLo) + gap));
  } else if (scaleDrag.mode === "lo") {
    scaleLo = trackFromUnit(Math.min(u, trackUnit(scaleHi) - gap));
  } else {                                  // pan: slide the whole window
    const du = u - scaleDrag.grabU;
    let lo = scaleDrag.lo0u + du, hi = scaleDrag.hi0u + du;
    if (lo < a) { hi += a - lo; lo = a; }
    if (hi > b) { lo -= hi - b; hi = b; }
    scaleLo = trackFromUnit(lo); scaleHi = trackFromUnit(hi);
  }
  // the dragged window is the user's own: it rides the URL (?sc=) and the
  // next fetches (fetchGrid re-applies it after the percentile reset)
  urlScale = [scaleLo, scaleHi];
  pushUrlState();
  renderMap();
}
canvas.addEventListener("mousedown", e => {
  if (scaleTrackHit(e)) return;
  if ((S.regionMode || S.lassoMode) && S_base && S.extent) {
    const { u, v } = mapFrac(e);
    if (S.lassoMode) lassoDrag = { pts: [[u, v]] };
    else regionDrag = { u0: u, v0: v, u1: u, v1: v };
    queueColorize();
    return;
  }
  dragging = true;
  canvas.classList.add("dragging");
});
window.addEventListener("mouseup", () => {
  if (scaleDrag) {
    scaleDrag = null;
    canvas.classList.remove("dragging");
    return;
  }
  if (regionDrag) {
    const { u0, v0, u1, v1 } = regionDrag;
    regionDrag = null;
    queueColorize();
    // a stationary press selects nothing: keep the current region
    if (Math.abs(u1 - u0) > 0.004 && Math.abs(v1 - v0) > 0.004) {
      const [xa, y1] = fracXY(Math.min(u0, u1), Math.min(v0, v1));
      const [xb, y0] = fracXY(Math.max(u0, u1), Math.max(v0, v1));
      setMroi([xa, xb, y0, y1]);
    }
    return;
  }
  if (lassoDrag) {
    const pts = lassoDrag.pts;
    lassoDrag = null;
    queueColorize();
    if (pts.length >= 3) {
      const mm = pts.map(p => fracXY(p[0], p[1]));
      // drop degenerate loops (tiny bbox) - a stationary press keeps the
      // current region
      let bx0 = Infinity, bx1 = -Infinity, by0 = Infinity, by1 = -Infinity;
      for (const p of mm) {
        if (p[0] < bx0) bx0 = p[0]; if (p[0] > bx1) bx1 = p[0];
        if (p[1] < by0) by0 = p[1]; if (p[1] > by1) by1 = p[1];
      }
      const e0 = S.extent;
      if ((bx1 - bx0) / (e0[1] - e0[0]) > 0.01 &&
          (by1 - by0) / (e0[3] - e0[2]) > 0.01) {
        setMpoly(mm);
        return;
      }
    }
    return;
  }
  dragging = false;
  canvas.classList.remove("dragging");
});
window.addEventListener("mousemove", e => {
  if (scaleDrag) { scaleDragMove(e); return; }
  if (regionDrag) {
    const { u, v } = mapFrac(e);
    regionDrag.u1 = u; regionDrag.v1 = v;
    queueColorize();
    return;
  }
  if (lassoDrag) {
    const { u, v } = mapFrac(e);
    const last = lassoDrag.pts[lassoDrag.pts.length - 1];
    if (Math.abs(u - last[0]) > LASSO_MIN_STEP ||
        Math.abs(v - last[1]) > LASSO_MIN_STEP) {
      lassoDrag.pts.push([u, v]);
      queueColorize();
    }
    return;
  }
  if (!dragging) return;
  const rect = canvas.getBoundingClientRect();
  S.view.ox += (e.movementX || 0) / rect.width;
  S.view.oy += (e.movementY || 0) / rect.height;
  queueColorize();
  syncViewQ();             // the pan is shareable (?z=; debounced)
});
canvas.addEventListener("wheel", e => {
  e.preventDefault();
  const rect = canvas.getBoundingClientRect();
  const mx = (e.clientX - rect.left) / rect.width, my = (e.clientY - rect.top) / rect.height;
  const f = e.deltaY < 0 ? 1.15 : 1 / 1.15;
  const ns = Math.min(40, Math.max(1, S.view.scale * f));
  const k = ns / S.view.scale;
  S.view.ox = mx - (mx - S.view.ox) * k;
  S.view.oy = my - (my - S.view.oy) * k;
  S.view.scale = ns;
  queueColorize();
  syncViewQ();             // the zoom is shareable (?z=; debounced)
}, { passive: false });
canvas.addEventListener("mousemove", e => {
  if (!S.grid || dragging || regionDrag || lassoDrag || !S_base || !S.extent) return;
  const { u, v } = mapFrac(e);
  const px = Math.floor(u * S.gw), py = Math.floor(v * S.gh);
  if (px < 0 || py < 0 || px >= S.gw || py >= S.gh || !S.extent) {
    $("cursorPos").textContent = ""; $("cursorVal").textContent = ""; return;
  }
  const e0 = S.extent;
  const x = e0[0] + (px + 0.5) / S.gw * (e0[1] - e0[0]);
  const y = e0[3] - (py + 0.5) / S.gh * (e0[3] - e0[2]);   // row 0 = ymax
  const val = S.grid[py * S.gw + px];
  // per-axis label+unit (G6b mesh: energy eV / gap mm; stage axes: x/y mm)
  const ax = S.axis;
  $("cursorPos").textContent = ax
    ? `${ax.xLabel} ${x.toFixed(3)} ${ax.xUnit} · ${ax.yLabel} ${y.toFixed(3)} ${ax.yUnit}`
    : `x ${x.toFixed(3)}  y ${y.toFixed(3)} mm`;
  $("cursorVal").textContent = isFinite(val) ? `= ${val.toPrecision(6)}` : "= (no data)";
  if (S.cl && S.cl.gw === S.gw && S.cl.gh === S.gh) {
    const lab = S.cl.grid[py * S.gw + px];
    $("cursorVal").textContent += lab >= 0 ? ` · cl ${lab}` : " · cl -";
  }
});
$("fitBtn").addEventListener("click", fitView);
// display transforms are shareable: the URL mirrors them (?cmap=, ?log=,
// ?inv= - each only when off its default)
$("cmapSel").addEventListener("change", () => { renderMap(); pushUrlState(); });
$("logChk").addEventListener("change", () => { renderMap(); pushUrlState(); });
$("invChk").addEventListener("change", () => { renderMap(); pushUrlState(); });
// double-click on the colourbar/track strip: back to the automatic percentile
// range (replaces the old "auto" button)
canvas.addEventListener("dblclick", e => {
  if (!S.grid || S.rgbMode || !S.extent) return;
  const g = trackGeom(), p = canvasDev(e);
  if (p.x < g.x0 - TRACK_SLOP * g.dpr) return;
  if (p.y < g.y0 - 10 * g.dpr || p.y > g.y1 + 10 * g.dpr) return;
  const [lo, hi] = pctRange(S.grid);
  if (isFinite(lo) && lo < hi) {
    scaleLo = lo; scaleHi = hi;
    urlScale = null;          // back to the automatic range: ?sc= comes off
    renderMap();
    pushUrlState();
  }
});
$("shiftChk").addEventListener("change", () => {
  refreshMap();
  // the cluster overlay follows the map's shift treatment (maps/surveys);
  // the label cache makes the re-run cheap
  if (S.cl && S.info && S.info.kind !== "stack") runCluster(false);
});
// fractional resampling only affects the intensity maps (labels are always
// integer-resampled): no cluster re-run
$("fracChk").addEventListener("change", () => { refreshMap(); });
// stream-shift nudge: fine-tune the roll correction by ±0.25 stream
// samples (the measured lag is kept; only the resample moves). Like the
// shift checkbox, the cluster overlay follows on maps/surveys.
function shiftNudge(d) {
  setShiftOff(S.shiftOff + d);
  refreshMap();
  if (S.cl && S.info && S.info.kind !== "stack") runCluster(false);
}
$("shiftL").addEventListener("click", () => shiftNudge(-0.25));
$("shiftR").addEventListener("click", () => shiftNudge(0.25));
$("shiftOffVal").addEventListener("dblclick", () => shiftNudge(-S.shiftOff));
// slip (drift) term: ±0.01 mm of stage travel per click - the full
// bottom-vs-top nudge difference, ramped across the image height (stage
// slipped during the scan). Same wiring as the nudge.
function slipNudge(d) {
  setSlip(S.slip + d);
  refreshMap();
  if (S.cl && S.info && S.info.kind !== "stack") runCluster(false);
}
$("slipL").addEventListener("click", () => slipNudge(-0.01));
$("slipR").addEventListener("click", () => slipNudge(0.01));
$("slipVal").addEventListener("dblclick", () => slipNudge(-S.slip));
// apply the measured drift suggestion (never auto-applied): the hint
// button appears only when the last fetch's shift report implies a ramp
// the current slip does not cover. The hint rides the shift report in
// stream samples; syncSlipHint converted it to mm (2 * hint * step).
$("slipUse").addEventListener("click", () => {
  if (slipHintVal == null) return;
  slipNudge(slipHintVal - S.slip);
});
// electronic baseline: how many of the lowest detector channels define
// the per-spectrum baseline offset (0 = off). Independent of the
// stream-shift checkbox; the ROI-summed views fetch it (?bl=). Cluster
// labels and line fits are unaffected (the endpoints serve them raw).
$("blTxt").addEventListener("change", () => {
  setBaseline($("blTxt").value);
  refreshMap();
});
// the nudge/slip only do something with the shift correction on
function syncShiftNudge() {
  const on = $("shiftChk").checked;
  $("shiftL").disabled = !on;
  $("shiftR").disabled = !on;
  $("shiftOffVal").style.opacity = on ? "" : "0.45";
  $("slipL").disabled = !on;
  $("slipR").disabled = !on;
  $("slipVal").style.opacity = on ? "" : "0.45";
}
$("shiftChk").addEventListener("change", syncShiftNudge);
syncShiftNudge();
$("detSel").addEventListener("change", () => {
  S.det = $("detSel").value;
  syncCompWrap();
  clearCluster(false);      // cluster features come from the old detector
  refreshMap();
  pushUrlState();
  if (S.det !== "composite" && !isMccDet(S.det)) {
    // new detector: show its pixel-summed spectrum; the fit only runs from
    // the run-fit button (the four-SDD view is per-detector and unaffected)
    S.xrfFitted = false;
    loadXrfSum();
  }
});
$("compSel").addEventListener("change", () => {
  S.comp = $("compSel").value;
  refreshMap();
  pushUrlState();
});
// the spectrum panel and the per-pixel fit are single-detector products;
// when a non-detector view is selected (SDD composite, an MCC frame
// channel - no spectrum, no fit of its own) anchor them to a sensible
// detector: the scatter-free in-plane SDD
function isMccDet(d) { return d === "i0" || /^mcc[0-7]$/.test(d); }
function specDet() {
  if (S.det !== "composite" && !isMccDet(S.det)) return S.det;
  const dets = (S.info && S.info.detectors) || [];
  const sf = scatterFreeDet();
  return dets.includes(sf) ? sf : (dets[0] || "");
}
// the view dropdown only drives the ROI unmix; the composite fit combines
// per-detector amplitudes regardless of it, so hide it in fit mode
function syncCompWrap() {
  $("compWrap").style.display =
    (S.det === "composite" && S.valueMode !== "fit") ? "" : "none";
}
