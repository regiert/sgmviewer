"use strict";

const $ = id => document.getElementById(id);
const SCAN_ID = location.pathname.split("/").filter(Boolean).pop();
// The project name as the catalogue knows it (the projects table's key):
// what catalog-relative links and API calls must address the project by.
// info.project is the prefix-stripped display convention (beamline archives
// name projects "prj...", user folders do not, and h5 metadata can disagree
// with the folder name), so "prj" + project 404s wherever the two differ.
const projKey = i => (i && (i.catalog_project
                            || (i.project ? "prj" + i.project : ""))) || "";
const api = async path => {
  const r = await fetch(path);
  if (!r.ok) {
    const err = new Error((await r.json().catch(() => ({}))).detail || r.status);
    err.status = r.status;
    err.path = path;
    throw err;
  }
  return r.json();
};
function busy(msg, isErr) {
  const b = $("busy");
  b.className = isErr ? "err" : "";
  b.innerHTML = msg ? (msg.includes("…") ? `<span class="spin">◐</span> ` : "") + msg : "";
  // a spinner means a fetch is in flight: while one runs, poll the
  // server's read-pass progress so large loads report how far they got
  // (energies + bytes) instead of just spinning
  if (msg && msg.includes("…")) loadProgStart();
  else loadProgStop();
}

// ---------------- load progress ----------------
// The server ticks a per-scan counter inside its long read passes (the
// XAS/summary pass and the RGB energy window); /api/dataset/{id}/progress
// exposes it plus the dataset's total size. Polling rides on busy(): any
// spinner starts it, clearing the spinner stops it. The endpoint is a
// registry lookup, so the extra request per second is negligible - and if
// the in-flight fetch is not a tracked pass (or the scan has no registry
// entry yet) the readout simply stays hidden.
let loadProgTimer = null;
function fmtBytesShort(n) {
  if (n == null || !isFinite(n)) return "?";
  if (n >= 1e9) return (n / 1e9).toFixed(1) + " GB";
  if (n >= 1e6) return (n / 1e6).toFixed(0) + " MB";
  if (n >= 1e3) return (n / 1e3).toFixed(0) + " kB";
  return n + " B";
}
function loadProgTick() {
  api(`/api/dataset/${SCAN_ID}/progress`).then(d => {
    const el = $("loadProg");
    if (!el) return;
    if (!d.active) { el.textContent = ""; return; }
    let txt = `loaded ${d.done}/${d.total} energies`;
    if (d.bytes_total) {
      txt += ` · ${fmtBytesShort(d.bytes)} / ${fmtBytesShort(d.bytes_total)}`;
    }
    el.textContent = txt;
  }).catch(() => {});          // non-fatal: the spinner still communicates
}
function loadProgStart() {
  if (loadProgTimer) return;
  loadProgTick();
  loadProgTimer = setInterval(loadProgTick, 1000);
}
function loadProgStop() {
  if (loadProgTimer) { clearInterval(loadProgTimer); loadProgTimer = null; }
  const el = $("loadProg");
  if (el) el.textContent = "";
}

// ---------------- pending-update badge ----------------
// Any selection that triggers a server round-trip (ROI move, normalisation
// switch, cluster run, fit…) should say so while it is in flight, even when
// the user has scrolled far from #busy. pendingOn(key, label) marks one
// operation; pendingOff(key) clears it. Concurrent operations stack - the
// chip names the first and counts the rest. Keys are per-operation-type,
// so a re-run of the same type replaces its own entry; callers whose fetch
// can be superseded (XAS reloads, map refreshes) should only clear the key
// when their generation is still the current one.
const _pending = new Map();
function pendingOn(key, label) {
  _pending.set(key, label);
  renderPending();
}
function pendingOff(key) {
  _pending.delete(key);
  renderPending();
}
function renderPending() {
  const el = $("pendingBadge");
  if (!el) return;
  const labels = [..._pending.values()];
  if (!labels.length) { el.style.display = "none"; return; }
  el.innerHTML = `<span class="spin">◐</span> ${labels[0]}` +
    (labels.length > 1 ? ` <span class="dim">+${labels.length - 1}</span>` : "");
  el.style.display = "flex";
}

// Energies are listed with at most two decimals: the raw values carry
// float noise (280.20000000000005 eV) from the eV-dir arithmetic, and no
// readout needs more precision than that. Trailing zeros are dropped, so
// 280.20 -> "280.2" and 275.00 -> "275".
function fmtEv(v) { return String(+(+v).toFixed(2)); }


// Durations: seconds -> "95 s" / "6.5 min" / "6.5 h" (one decimal above
// the minute boundary; whole seconds below two minutes).
function fmtDur(s) {
  s = +s;
  if (!isFinite(s) || s < 0) return "";
  if (s >= 3600) return (s / 3600).toFixed(1) + " h";
  if (s >= 120) return (s / 60).toFixed(1) + " min";
  return Math.round(s) + " s";
}


// ---------------- colormap LUTs ----------------
const STOPS = {
  viridis:  [[0,"#440154"],[.25,"#3b528b"],[.5,"#21918c"],[.75,"#5ec962"],[1,"#fde725"]],
  inferno:  [[0,"#000004"],[.25,"#51127c"],[.5,"#b63679"],[.75,"#fb8861"],[1,"#fcffa4"]],
  plasma:   [[0,"#0d0887"],[.25,"#7e03a8"],[.5,"#cc4778"],[.75,"#f89540"],[1,"#f0f921"]],
  turbo:    [[0,"#30123b"],[.2,"#17eaf2"],[.4,"#27b74f"],[.6,"#b8e227"],[.8,"#f98c0b"],[1,"#7a0403"]],
  gray:     [[0,"#000000"],[1,"#ffffff"]],
};
function hex2rgb(h) { return [parseInt(h.slice(1,3),16), parseInt(h.slice(3,5),16), parseInt(h.slice(5,7),16)]; }
function buildLUT(name) {
  const stops = (STOPS[name] || STOPS.viridis).map(([t, c]) => [t, hex2rgb(c)]);
  const lut = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let a = stops[0], b = stops[stops.length - 1];
    for (let k = 0; k < stops.length - 1; k++)
      if (t >= stops[k][0] && t <= stops[k+1][0]) { a = stops[k]; b = stops[k+1]; break; }
    const f = b[0] === a[0] ? 0 : (t - a[0]) / (b[0] - a[0]);
    for (let c = 0; c < 3; c++) lut[i*3+c] = Math.round(a[1][c] + f * (b[1][c] - a[1][c]));
  }
  return lut;
}
const LUTS = {};
function getLUT(name) {
  return LUTS[name] || (LUTS[name] = buildLUT(name));
}

// ---------------- state ----------------
const S = {
  info: null, xas: null,
  grid: null,        // Float32Array
  gw: 0, gh: 0, extent: null,
  meta: {},          // last map fetch metadata (detector era, ROI, channels)
  // G6b: a synthesized 2D mesh grid is energy x gap - two different units
  // can not share one scale, so the grid fills the plot area (free aspect,
  // X-Grid-Aspect: free) instead of the letterboxed equal-aspect fit, and
  // the axes/overlay text carries the per-axis label+unit from the fetch
  // headers. Everything downstream (rect fractions, pan/zoom, hit-testing)
  // is rect-relative and works unchanged.
  freeAspect: false,
  axis: null,        // { xLabel, xUnit, yLabel, yUnit } of the last grid fetch
  view: { scale: 1, ox: 0, oy: 0 },   // blit transform (fit = identity)
  mode: "summary",   // summary | energy
  det: "sdd3", ev: null, eroi: null, mroi: null, mpoly: null,
  regionMode: false, lassoMode: false, regionVer: 0,
  comp: "sum",         // SDD composite view (sum|normsum|max|normmax)
  compMeta: null,     // last composite fetch metadata (weights, per-det)
  shiftOff: 0,        // stream-shift nudge (stream samples) added to the
                      // measured lag; the estimate itself never changes
  slip: 0,            // slip/drift term (mm of stage travel): the full
                      // bottom-vs-top nudge difference, ramped across the
                      // image height (+slp/2 at the bottom edge, -slp/2
                      // at the top)
  baseline: 0,        // electronic baseline: how many of the lowest
                      // detector channels are averaged into each
                      // spectrum's baseline offset (0 = off)
  xasFit: null,       // last fit-intensity XAS payload (for the y label)
  // three-mode normalization: the selected F(E) source - null (nothing
  // chosen: raw view, no F(E) applied) | "inline:<channel 1-8>" (one MCC
  // channel of this scan, charge nC with the per-point amplifier gains) |
  // "offline:<entry id>" (an approved off-line I0 entry). The two
  // dropdowns are mutually exclusive; this replaces the old flux-method
  // selector ("auto" and "Commit this scan" went with it).
  normSource: null,
  // legacy ?flux= link resolution only: bn_bpfy | pd_axuv100 keep working
  // through the old method= API path so shared links reproduce exactly;
  // the three-mode box no longer offers them. "auto" is no longer used -
  // auto resolution is retired (phase 4), so a bare ?view=norm link stays
  // on raw until a source is chosen (see applyUrlState).
  legacyMethod: null,
  offlineEntries: null,  // approved off-line I0 list (null = not loaded)
  urlNote: null,         // one-shot note from applyUrlState (bad nsrc=, …)
  xasNorm: false,     // normalized XAS view (flux-divided + edge-step)
  xasNormInfo: null,  // last /xasnorm payload metadata (method, source)
  ipfy: false,        // IPFY display: the raw SDD sums invert (1/x) -
                      // client-side in the raw view, and server-side before
                      // normalizing in the normalized view (/xasnorm inverse)
  fluxStatus: null,   // current flux banner state (phase 3b)
  fluxProbe: null,    // last /api/dataset/{id}/normstatus result
  xroi: null,        // [lo, hi] eV XRF window (URL ?xroi > server edge default)
  xroiDefault: null, // [lo, hi] the server default, so the URL only carries
                     // an ?xroi= when the user's window differs from it
  valueMode: "roi",  // single ROI|fit selector: drives map + XAS + XRF highlight
  fitLine: "O_Ka",   // fit component used for the map / spectrum highlight
  fitState: "idle",
  pixel: 0,          // achieved grid pixel size (mm), from server headers
  detOn: {},         // XAS trace visibility
  mccOn: {},         // XAS MCC-channel visibility (keyed by column 0..7)
  monOn: {},         // XAS gen1/2 monitor visibility (keyed by counter name)
  // RGB composite map: one element per colour channel; the map is the
  // three intensities added as light (independently normalised per channel)
  rgbMode: false,
  rgbActive: "r",    // channel targeted by spectrum-box drag / arrow keys
  rgb: { r: { line: "Fe_La", roi: null },
         g: { line: "Ca_La", roi: null },
         b: { line: "S_Ka",  roi: null } },
  rgbGrid: null,     // Float32Array(3*gw*gh): R plane, then G, then B
  rgbNorm: null,     // per-channel [lo, hi] display ranges
  rgbCdf: null,      // per-channel 256-bin CDFs (histogram-equalise tone)
  rgbTone: "sqrt",   // tone curve after per-channel normalisation
  // four-SDD view: all SDD spectra as separate plots, each with its own
  // fit and a scattering-geometry label (position / 2θ / momentum transfer).
  // Always on: the four detectors are the point of the panel now.
  sdd4: true,
  sdd4Geom: null,    // per-detector geometry from /sddgeom
  sdd4Raw: {},       // det -> xrftot payload (or null = unavailable)
  sdd4Fit: {},       // det -> fitspectrum payload (or null = not ready)
  // XRF panel view: "spectrum" (the summed spectrum(s)) | "heatmap" (the
  // excitation x emission intensity matrix, stacks only - every SDD at
  // once in a grid, the heatmap answer to the four-SDD spectrum view). The
  // heatmap is an alternative rendering of the same panel - the mode
  // buttons still drive the map - and the y log/linear toggle drives its
  // colour scales.
  xrfView: "spectrum",
  xrfHeat: null,     // last /xrfheat payload (single-plot fallback path)
  xrfHeatAll: {},    // det -> /xrfheat payload (or {error}): one grid cell
  // phase F: automatic energy-calibration determination (/calibration/auto)
  calibAuto: null,          // last payload {decisions, applied, report, ev,
                            // created_at} or {error}; null = not loaded
  // phase E: fit-configuration window
  yscale: "log",         // XRF spectrum y axis ("log" | "linear"); shared
                         // with the fit-config pop-up (BroadcastChannel) and
                         // remembered in the URL (?yscale=linear)
  fitCfgName: null,      // saved per-scan fit configuration applied at boot
                         // (the most recent one; null = guess/defaults seeded)
};
// RGB composite channel identities (needed by top-level listener setup)
const RGB_CH = ["r", "g", "b"];
const RGB_COLORS = { r: "#ff5252", g: "#43d17c", b: "#5b8cff" };
const canvas = $("mapCanvas"), ctx = canvas.getContext("2d");
// Render at device resolution: a fixed 1200x800 backing store displayed in a
// smaller box gets downscaled by the compositor -> blurry edges and moire
// bands. Size the backing store to CSS size x devicePixelRatio instead
// (what plotly/scattergl does).
function sizeCanvas() {
  const r = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(2, Math.round(r.width * dpr));
  const h = Math.max(2, Math.round(r.height * dpr));
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
}
// Match the canvas box to the loaded map so the raster fills the plot area
// exactly - no letterbox bands - and the whole map stays visible in the
// window: the height follows the map's true aspect (plus the axis margins
// and the colourbar strip), capped by the viewport space under the sticky
// column; when that cap bites, the WIDTH shrinks to keep the equal-aspect
// fit honest instead of banding or cropping the map.
function sizeCanvasToMap() {
  if (!S.extent) {
    canvas.classList.remove("sized");
    canvas.style.width = "";
    return;
  }
  const e = S.extent;
  const xs = Math.max(e[1] - e[0], 1e-9), ys = Math.max(e[3] - e[2], 1e-9);
  // axis margins in CSS px (axisMargins scales these by dpr, the ratios
  // are dpr-invariant); the colourbar strip only exists outside the
  // cluster view (trackGeom agrees)
  const mL = Math.round(AXIS_FS * 3.2 + 14), mR = 10;
  const mT = 8, mB = Math.round(AXIS_FS + 16);
  const cbw = S.cl ? 0 : 92;
  // the column width, not the canvas's (the canvas may be width-limited
  // from a previous pass and must not feed its own box back in)
  const colW = (canvas.parentElement || canvas).getBoundingClientRect().width || 1;
  let cssW = colW;
  let cssH = (colW - mL - mR - cbw) * (ys / xs) + mT + mB;
  // the viewport cap only applies in the two-column layout, where the
  // left column is sticky and a too-tall canvas would be unreachable;
  // in the single-column layout the page scrolls normally, so the map
  // keeps the full column width instead
  const colL = canvas.closest(".colL");
  const sticky = colL && getComputedStyle(colL).position === "sticky";
  if (sticky) {
    // space under the sticky column (top: 58px) minus the status bar,
    // the overlay note and the panel padding below the canvas
    const above = Math.max(0,
      canvas.getBoundingClientRect().top - colL.getBoundingClientRect().top);
    const avail = Math.max(360, window.innerHeight - 58 - above - 64);
    if (cssH > avail) {
      cssH = avail;
      // equal-aspect grids keep their ratio by shrinking in width; mesh
      // grids (free aspect) just stretch less tall
      if (!S.freeAspect)
        cssW = (cssH - mT - mB) * (xs / ys) + mL + mR + cbw;
    }
  }
  canvas.classList.add("sized");
  canvas.style.width = cssW < colW - 1 ? Math.round(cssW) + "px" : "";
  canvas.style.height = Math.round(cssH) + "px";
  sizeCanvas();
}
window.addEventListener("resize", () => { sizeCanvasToMap(); queueColorize(); });
