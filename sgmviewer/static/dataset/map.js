"use strict";

// ---------------- map rendering ----------------
// SGMBskyLive-style renderer (MapPlot.tsx): one square marker per occupied
// grid bin at the bin centre, equal-aspect axes (no stretching), Viridis
// LUT, no interpolation and no filling of empty bins. Pixel values are
// per-bin means (server), so markers stay comparable across densities.
// Generation token for map fetches: a superseded refresh (mode switch,
// selection change) must not clear the pending badge its replacement owns.
let mapFetchSeq = 0;
function pctRange(arr) {  // 1/99 percentiles of finite values
  const v = [];
  for (let i = 0; i < arr.length; i += 7) { const x = arr[i]; if (isFinite(x)) v.push(x); }
  if (!v.length) return [0, 1];
  v.sort((a, b) => a - b);
  return [v[Math.floor(v.length * 0.01)], v[Math.min(v.length - 1, Math.floor(v.length * 0.99))]];
}

let scaleLo = 0, scaleHi = 1;
// the vertical dual slider next to the colourbar selects the colour-scale
// window [scaleLo, scaleHi] inside this full data range (server percentiles)
let scaleFullLo = 0, scaleFullHi = 1;
const MAP_BINS = 512;     // display grid resolution; fixed at native detail
// qualitative cluster palette (Okabe-Ito) for the k-means overlay
const CL_COLORS = ["#E69F00", "#56B4E9", "#009E73", "#F0E442",
                   "#0072B2", "#D55E00", "#CC79A7", "#999999"];
const CL_RGB = CL_COLORS.map(h => [parseInt(h.slice(1, 3), 16),
                                   parseInt(h.slice(3, 5), 16),
                                   parseInt(h.slice(5, 7), 16)]);
let S_base = null;   // map rect {bx, by, bw, bh} in canvas px (equal-aspect
                     // fitted, or full-area for a free-aspect mesh grid)

// ---------------- axes (stage position, mm) ----------------
// The map rect sits inside a margin frame on the canvas: tick labels below
// (x) and left of (y) the rect, tick marks on both edges of every cell and a
// frame around it. The rect itself is computed by mapRect(), the single place
// pointer handlers, overlays, hit-testing and the axes agree on.
const AXIS_LW = 1;               // CSS px line width (scaled by dpr at use)
const AXIS_FS = 11;              // CSS px tick-label font size
const AXIS_MAX_TICKS = 7;
const AXIS_MIN_FRAC = 0.09;      // fraction of the axis reserved for labels

function axisMargins(dpr, w, h) {
  const lab = Math.round(AXIS_FS * dpr);
  const x0 = Math.round((lab * 3.2 + 14 * dpr));
  const y1 = Math.round((lab + 16 * dpr));
  return { left: x0, right: w - Math.round(10 * dpr),
           top: Math.round(8 * dpr), bottom: h - y1 };
}
function mapRect(dpr) {
  const cw = canvas.width, ch = canvas.height;
  const cbw = trackGeom().cbw;               // colorbar strip on the right
  const m = axisMargins(dpr, cw, ch);
  const aw = m.right - m.left - cbw, ah = m.bottom - m.top;
  // G6b: a mesh grid (energy x gap) stretches to fill the plot area - two
  // different units can not share one scale, and letterboxing would waste
  // most of the panel. Everything downstream scales through bw/bh, so the
  // per-axis stretch comes for free. Every other grid keeps the equal-
  // aspect fit (square stage pixels, letterboxed to the data ratio).
  if (S.freeAspect) {
    return { bx: m.left, by: m.top, bw: aw, bh: ah, dpr, cbw };
  }
  const e = S.extent || [0, 1, 0, 1];
  const xs = Math.max(e[1] - e[0], 1e-12), ys = Math.max(e[3] - e[2], 1e-12);
  const s0 = Math.min(aw / xs, ah / ys);     // equal-aspect fit
  return { bx: m.left + (aw - s0 * xs) / 2, by: m.top + (ah - s0 * ys) / 2,
           bw: s0 * xs, bh: s0 * ys, dpr, cbw };
}
// "nice" tick step (1/2/5 x 10^n) giving at most max_t ticks over [lo, hi]
function niceStep(lo, hi, max_t) {
  const span = hi - lo;
  if (!(span > 0)) return 0;
  const raw = span / Math.max(2, max_t);
  const p = Math.pow(10, Math.floor(Math.log10(raw)));
  const f = raw / p;
  return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 5 ? 5 : 10) * p;
}
function ticks(lo, hi, max_t) {
  const step = niceStep(lo, hi, max_t);
  if (!(step > 0)) return [];
  const out = [];
  for (let t = Math.ceil(lo / step - 1e-9) * step; t <= hi + 1e-9; t += step)
    out.push(Math.abs(t) < step * 1e-6 ? 0 : t);
  return out;
}
function fmtTick(v, step) {
  const d = step >= 1 ? 0 : Math.min(3, Math.ceil(-Math.log10(step)));
  return v.toFixed(d);
}
// device-px canvas position of a stage coordinate (u, v in rect fractions)
function axisPx(b, v) { return S.view.ox + v * S.view.scale; }
// axis titles: the stage axes are x/y in mm; a mesh grid carries its own
// per-axis label+unit from the fetch headers (energy eV / gap mm, G6b)
function axisTitle(which) {
  const ax = S.axis;
  if (!ax) return which + " (mm)";
  const lab = which === "x" ? ax.xLabel : ax.yLabel;
  const unit = which === "x" ? ax.xUnit : ax.yUnit;
  return lab ? `${lab}${unit ? " (" + unit + ")" : ""}` : which + " (mm)";
}
function drawAxes(b) {
  const dpr = b.dpr, e = S.extent, vw = S.view;
  const fs = Math.round(AXIS_FS * dpr);
  const lw = Math.max(1, Math.round(AXIS_LW * dpr));
  // visible stage window of the rect after pan/zoom (rect fractions -> mm)
  const vx0 = e[0] + (-vw.ox / vw.scale) * (e[1] - e[0]);
  const vx1 = e[0] + ((1 - vw.ox) / vw.scale) * (e[1] - e[0]);
  const vy1 = e[3] - (-vw.oy / vw.scale) * (e[3] - e[2]);
  const vy0 = e[3] - ((1 - vw.oy) / vw.scale) * (e[3] - e[2]);
  const xt = ticks(Math.min(vx0, vx1), Math.max(vx0, vx1),
                   Math.max(2, Math.floor(b.bw / (fs * 4.5 * dpr))));
  const yt = ticks(Math.min(vy0, vy1), Math.max(vy0, vy1),
                   Math.max(2, Math.floor(b.bh / (fs * 1.8 * dpr))));
  const X = mm => b.bx + axisPx(b, (mm - e[0]) / (e[1] - e[0])) * b.bw;
  const Y = mm => b.by + axisPx(b, (e[3] - mm) / (e[3] - e[2])) * b.bh;
  ctx.save();
  ctx.strokeStyle = "#444c60";
  ctx.fillStyle = "#d7deec";
  ctx.lineWidth = lw;
  ctx.font = `${fs}px sans-serif`;
  // frame
  ctx.strokeRect(b.bx - lw / 2, b.by - lw / 2, b.bw + lw, b.bh + lw);
  // x ticks + labels below the rect (clipped to the map area horizontally)
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (const t of xt) {
    const px = X(t);
    if (px < b.bx - 0.5 || px > b.bx + b.bw + 0.5) continue;
    ctx.beginPath();
    ctx.moveTo(px, b.by + b.bh);
    ctx.lineTo(px, b.by + b.bh + 4 * dpr);
    ctx.stroke();
    ctx.fillText(fmtTick(t, xt.length > 1 ? xt[1] - xt[0] : 1), px, b.by + b.bh + 5 * dpr);
  }
  // y ticks + labels left of the rect
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const t of yt) {
    const py = Y(t);
    if (py < b.by - 0.5 || py > b.by + b.bh + 0.5) continue;
    ctx.beginPath();
    ctx.moveTo(b.bx - 4 * dpr, py);
    ctx.lineTo(b.bx, py);
    ctx.stroke();
    ctx.fillText(fmtTick(t, yt.length > 1 ? yt[1] - yt[0] : 1), b.bx - 6 * dpr, py);
  }
  // axis titles (G6b: a mesh grid's axes carry their own label+unit)
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.fillText(axisTitle("x"), b.bx + b.bw / 2, canvas.height - 1 * dpr);
  ctx.translate(Math.round(12 * dpr), b.by + b.bh / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.textBaseline = "top";
  ctx.fillText(axisTitle("y"), 0, 0);
  ctx.restore();
  // faint gridlines on cell boundaries of every bin edge the tick hits
  ctx.save();
  ctx.beginPath();
  ctx.rect(b.bx, b.by, b.bw, b.bh);
  ctx.clip();
  ctx.strokeStyle = "rgba(215,222,236,0.14)";
  ctx.lineWidth = lw;
  for (const t of xt) { const px = Math.round(X(t)) + 0.5;
    ctx.beginPath(); ctx.moveTo(px, b.by); ctx.lineTo(px, b.by + b.bh); ctx.stroke(); }
  for (const t of yt) { const py = Math.round(Y(t)) + 0.5;
    ctx.beginPath(); ctx.moveTo(b.bx, py); ctx.lineTo(b.bx + b.bw, py); ctx.stroke(); }
  ctx.restore();
}

function fmtVal(v) {
  const a = Math.abs(v);
  if (a >= 1e6) return (v / 1e6).toFixed(1) + "M";
  if (a >= 1e3) return (v / 1e3).toFixed(1) + "k";
  if (a >= 10) return v.toFixed(0);
  if (a >= 1) return v.toFixed(1);
  if (a > 0) return v.toFixed(2);
  return "0";
}

// Vertical dual slider + colourbar geometry, shared by drawColorbar and the
// pointer handlers so hit-testing always matches what is drawn. The strip (cbw
// CSS px) holds, left to right: the gradient bar, the scale track, tick labels.
const TRACK_SLOP = 6;    // CSS px of extra hit area around the track
function trackGeom() {
  const dpr = window.devicePixelRatio || 1;
  // the cluster view draws no intensity scale (labels are categorical):
  // do not reserve the strip - the raster gets the space
  const cbw = S.cl ? 0 : Math.round(92 * dpr);
  const barW = Math.round(14 * dpr);
  const trackW = Math.round(9 * dpr);
  const x0 = canvas.width - cbw + Math.round(10 * dpr);
  return { cbw, barW, trackW, x0,
           tx: x0 + barW + Math.round(8 * dpr),
           y0: Math.round(16 * dpr),
           y1: canvas.height - Math.round(10 * dpr), dpr };
}
// Full-range values the track maps (log-compressed when log is checked)
function trackBounds() {
  const log = $("logChk").checked;
  const lo = scaleFullLo, hi = scaleFullHi;
  if (!(isFinite(lo) && isFinite(hi) && hi > lo)) return log ? [-12, 6] : [0, 1];
  return log ? [Math.log10(Math.max(lo, 1e-12)), Math.log10(Math.max(hi, 1e-12))]
             : [lo, hi];
}
function trackUnit(val) {
  return $("logChk").checked ? Math.log10(Math.max(val, 1e-12)) : val;
}
function trackFromUnit(u) { return $("logChk").checked ? Math.pow(10, u) : u; }
// track fraction (0 top .. 1 bottom) <-> value
function trackValT(t) { const [a, b] = trackBounds(); return b - t * (b - a); }
function trackTVal(val) { const [a, b] = trackBounds(); return (b - trackUnit(val)) / (b - a || 1); }

function drawColorbar(cbw, dpr, log, inv, lLo, lHi, lut) {
  const g = trackGeom();
  const { x0, barW, tx, trackW, y0, y1 } = g;
  const grad = ctx.createLinearGradient(0, y0, 0, y1);
  for (let i = 0; i <= 16; i++) {
    const t = i / 16;                      // 0 top (=hi) .. 1 bottom (=lo)
    const u = inv ? t : 1 - t;             // LUT fraction
    const li = Math.max(0, Math.min(255, (u * 255) | 0));
    grad.addColorStop(t, `rgb(${lut[li * 3]},${lut[li * 3 + 1]},${lut[li * 3 + 2]})`);
  }
  ctx.fillStyle = grad;
  ctx.fillRect(x0, y0, barW, y1 - y0);
  ctx.strokeStyle = "#444c60";
  ctx.lineWidth = Math.max(1, dpr);
  ctx.strokeRect(x0, y0, barW, y1 - y0);
  // ticks + values (right of the scale track)
  const fs = Math.round(10 * dpr);
  ctx.font = `${fs}px sans-serif`;
  ctx.fillStyle = "#d7deec";
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  const lx = tx + trackW + Math.round(5 * dpr);
  for (let k = 0; k <= 4; k++) {
    const t = k / 4;
    const val = log ? Math.pow(10, lHi - t * (lHi - lLo))
                    : scaleHi - t * (scaleHi - scaleLo);
    const y = y0 + t * (y1 - y0);
    ctx.fillRect(tx + trackW, y - dpr / 2, 3 * dpr, Math.max(1, dpr));
    ctx.fillText(fmtVal(val), lx, y);
  }
  ctx.fillText("counts", x0 - 2 * dpr, y0 - 6 * dpr);
  drawScaleTrack(g);
}
// The dual slider: the track spans the full data range; the bright window is
// the current colour-scale selection. Drag its edges to resize, its middle to
// pan; double-click anywhere on the strip resets to auto percentiles.
function drawScaleTrack(g) {
  const { tx, trackW, y0, y1, dpr } = g;
  const cl = t => Math.min(1, Math.max(0, t));
  const hy0 = y0 + cl(trackTVal(scaleHi)) * (y1 - y0);
  const hy1 = y0 + cl(trackTVal(scaleLo)) * (y1 - y0);
  ctx.fillStyle = "#151a24";
  ctx.fillRect(tx, y0, trackW, y1 - y0);
  ctx.fillStyle = "rgba(127,212,255,0.28)";
  ctx.fillRect(tx, hy0, trackW, Math.max(dpr, hy1 - hy0));
  ctx.strokeStyle = "#444c60";
  ctx.lineWidth = Math.max(1, dpr);
  ctx.strokeRect(tx, y0, trackW, y1 - y0);
  // handle grips: thick cyan lines straddling the track at the window edges
  ctx.fillStyle = "#7fd4ff";
  const gh = Math.max(2, Math.round(2 * dpr));
  const over = Math.round(4 * dpr);
  ctx.fillRect(tx - over, hy0 - gh / 2, trackW + 2 * over, gh);
  ctx.fillRect(tx - over, hy1 - gh / 2, trackW + 2 * over, gh);
}

// ---------------- map raster ----------------
// The grid is colorized into an offscreen canvas with exactly one pixel per
// cell; drawMap blits it in a single drawImage. Per-cell fillRect tiling on
// the display canvas was the source of both seam bugs: fractional rects get
// antialiased at shared boundaries (black hairlines between pixels), and
// integer-snapped rects collide and overwrite each other once cells are
// under 1 device px (horizontal banding). A blit covers every destination
// pixel in both regimes at any zoom and any devicePixelRatio: nearest keeps
// cell edges crisp once a cell is at least 1 px, bilinear aggregates
// smoothly while a high-res grid is still being downscaled. Pan/zoom also
// get cheaper - one blit instead of a fillRect per cell.
let gridRaster = null;              // { cv, gw, gh }
let gridRasterKey = "";
function colorPipeline() {
  const log = $("logChk").checked, inv = $("invChk").checked;
  const lLo = log ? Math.log10(Math.max(scaleLo, 1e-12)) : scaleLo;
  const lHi = log ? Math.log10(Math.max(scaleHi, 1e-12)) : scaleHi;
  return { log, inv, lLo, lHi,
           invL: 1 / (lHi - lLo || 1),
           lut: getLUT($("cmapSel").value) };
}
function rasterKey() {
  return [S.gridVer, S.gw, S.gh, $("cmapSel").value,
          $("logChk").checked, $("invChk").checked,
          scaleLo, scaleHi, S.regionVer,
          S.cl ? "cl" + S.cl.ver + ":" + (S.clSel || []).join(",") : "",
          S.rgbMode ? "rgb:" + S.rgb.r.line + "," + S.rgb.g.line + "," + S.rgb.b.line
                    + ":" + (S.rgbTone || "sqrt")
                    : ""].join("|");
}
// PNPOLY ray cast: is (px, py) inside the closed polygon?
function pointInPoly(px, py, poly) {
  let inside = false;
  const n = poly.length;
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const xi = poly[i][0], yi = poly[i][1], xj = poly[j][0], yj = poly[j][1];
    if ((yi > py) !== (yj > py) &&
        px < (xj - xi) * (py - yi) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}
// Per-cell "inside the selected region" mask (1 = inside, 0 = dim), or
// null when no region is set. Cell centres, row 0 = ymax, like the grid.
function regionCellMask(gw, gh) {
  const e = S.extent;
  if (!e || (!S.mroi && !S.mpoly)) return null;
  const m = new Uint8Array(gw * gh);
  const xs = (e[1] - e[0]) / gw, ys = (e[3] - e[2]) / gh;
  if (S.mroi) {
    const [x0, x1, y0, y1] = S.mroi;
    for (let r = 0; r < gh; r++) {
      const y = e[3] - (r + 0.5) * ys;
      const inRow = y >= y0 && y <= y1;
      for (let c = 0; c < gw; c++) {
        const x = e[0] + (c + 0.5) * xs;
        m[r * gw + c] = inRow && x >= x0 && x <= x1 ? 1 : 0;
      }
    }
  } else {
    // lasso polygon: zero everything, then ray-cast only the bbox cells
    const poly = S.mpoly;
    let bx0 = Infinity, bx1 = -Infinity, by0 = Infinity, by1 = -Infinity;
    for (const p of poly) {
      if (p[0] < bx0) bx0 = p[0]; if (p[0] > bx1) bx1 = p[0];
      if (p[1] < by0) by0 = p[1]; if (p[1] > by1) by1 = p[1];
    }
    const c0 = Math.max(0, Math.floor((bx0 - e[0]) / xs - 0.5));
    const c1 = Math.min(gw - 1, Math.ceil((bx1 - e[0]) / xs - 0.5));
    const r0 = Math.max(0, Math.floor((e[3] - by1) / ys - 0.5));
    const r1 = Math.min(gh - 1, Math.ceil((e[3] - by0) / ys - 0.5));
    for (let r = r0; r <= r1; r++) {
      const y = e[3] - (r + 0.5) * ys;
      for (let c = c0; c <= c1; c++) {
        if (pointInPoly(e[0] + (c + 0.5) * xs, y, poly)) m[r * gw + c] = 1;
      }
    }
  }
  return m;
}
const REGION_DIM = 0.22;      // outside-region colour multiplier
function applyRegionDim(d, gw, gh) {
  const m = regionCellMask(gw, gh);
  if (!m) return;
  for (let i = 0, n = gw * gh; i < n; i++) {
    if (m[i] || !d[i * 4 + 3]) continue;
    const o = i * 4;
    d[o] = (d[o] * REGION_DIM) | 0;
    d[o + 1] = (d[o + 1] * REGION_DIM) | 0;
    d[o + 2] = (d[o + 2] * REGION_DIM) | 0;
  }
}
function rebuildGridRaster() {
  const { gw, gh } = S;
  if (!gridRaster || gridRaster.gw !== gw || gridRaster.gh !== gh) {
    gridRaster = { cv: document.createElement("canvas"), gw, gh };
    gridRaster.cv.width = gw;
    gridRaster.cv.height = gh;
  }
  const g = gridRaster.cv.getContext("2d");
  const img = g.createImageData(gw, gh);
  const d = img.data;
  if (S.cl && S.cl.gw === gw && S.cl.gh === gh) {
    // cluster view: categorical colours replace whatever raster the map
    // holds - the intensity map or the RGB composite (running the cluster
    // in RGB view switches to it; clearing the cluster returns to the
    // composite); an isolated cluster dims everything else like a region
    // does
    const cl = S.cl, n = gw * gh;
    for (let i = 0; i < n; i++) {
      const o = i * 4;
      d[o + 3] = 255;
      const lab = cl.grid[i];
      if (lab < 0) continue;
      const [r, gg, b] = CL_RGB[lab % CL_RGB.length];
      d[o] = r; d[o + 1] = gg; d[o + 2] = b;
    }
    if (S.clSel && S.clSel.length) {
      const sel = new Set(S.clSel);
      for (let i = 0; i < n; i++) {
        if (sel.has(cl.grid[i])) continue;
        const o = i * 4;
        d[o] = (d[o] * REGION_DIM) | 0;
        d[o + 1] = (d[o + 1] * REGION_DIM) | 0;
        d[o + 2] = (d[o + 2] * REGION_DIM) | 0;
      }
    }
    applyRegionDim(d, gw, gh);
    g.putImageData(img, 0, 0);
    return;
  }
  if (S.rgbMode && S.rgbGrid && S.rgbNorm) {
    // RGB composite: each channel is normalised to its own 1/99-percentile
    // range (element intensities span orders of magnitude), tone-compressed
    // (default gamma 0.5 - the EDS/XRF map convention, so a dominant
    // element does not clip the whole tissue to one flat colour), and the
    // three are added as light. Non-finite cells stay transparent.
    const n = gw * gh;
    const tone = S.rgbTone || "sqrt";
    for (let c = 0; c < 3; c++) {
      const [lo, hi] = S.rgbNorm[c];
      const invL = 1 / (hi - lo || 1);
      const cdf = tone === "eq" ? S.rgbCdf && S.rgbCdf[c] : null;
      const cdfMax = cdf ? cdf[255] || 1 : 1;
      const off = c * n;
      for (let i = 0; i < n; i++) {
        const v = S.rgbGrid[off + i];
        if (!isFinite(v)) continue;
        let t = (v - lo) * invL;
        t = t < 0 ? 0 : t > 1 ? 1 : t;
        if (tone === "sqrt") t = Math.sqrt(t);
        else if (tone === "log") t = Math.log1p(9 * t) / Math.LN10;
        else if (tone === "eq") t = cdf ? cdf[(t * 255) | 0] / cdfMax : t;
        const o = i * 4;
        d[o + c] = (t * 255) | 0;
        d[o + 3] = 255;
      }
    }
    applyRegionDim(d, gw, gh);
    g.putImageData(img, 0, 0);
    return;
  }
  const { log, inv, lLo, lHi, invL, lut } = colorPipeline();
  const n = Math.min(S.grid.length, gw * gh);
  for (let i = 0; i < n; i++) {
    const o = i * 4;
    d[o + 3] = 255;                    // opaque black = no-data hole
    const val = S.grid[i];
    if (!isFinite(val)) continue;
    let t = log ? (Math.log10(Math.max(val, 1e-12)) - lLo) * invL
                : (val - scaleLo) * invL;
    t = t < 0 ? 0 : t > 1 ? 1 : t;
    if (inv) t = 1 - t;
    const li = (t * 255) | 0;
    d[o] = lut[li * 3];
    d[o + 1] = lut[li * 3 + 1];
    d[o + 2] = lut[li * 3 + 2];
  }
  applyRegionDim(d, gw, gh);
  g.putImageData(img, 0, 0);
}

function drawMap() {
  if (!S.grid || !S.extent) return;
  sizeCanvas();
  const dpr = window.devicePixelRatio || 1;
  const cw = canvas.width, ch = canvas.height;
  const cbw = trackGeom().cbw;              // colorbar + scale-track strip
  const b = mapRect(dpr);
  S_base = { bx: b.bx, by: b.by, bw: b.bw, bh: b.bh, dpr, cbw };
  const v = S.view;
  const cp = colorPipeline();
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, cw, ch);
  ctx.save();
  ctx.beginPath();
  ctx.rect(b.bx, b.by, b.bw, b.bh);
  ctx.clip();
  const key = rasterKey();
  if (key !== gridRasterKey) { rebuildGridRaster(); gridRasterKey = key; }
  const dw = b.bw * v.scale, dh = b.bh * v.scale;
  // cell below 1 device px (high-res grid still being downscaled):
  // bilinear aggregates; at >= 1 px nearest keeps the cell edges crisp
  ctx.imageSmoothingEnabled = Math.min(dw / S.gw, dh / S.gh) < 1;
  ctx.drawImage(gridRaster.cv, b.bx + v.ox * b.bw, b.by + v.oy * b.bh, dw, dh);
  drawRoiRect();
  ctx.restore();
  if (S.extent) drawAxes(b);
  if (S.rgbMode) drawRgbLegend(cbw, dpr);
  else if (!S.cl) drawColorbar(cbw, dpr, cp.log, cp.inv, cp.lLo, cp.lHi, cp.lut);
  drawOverlay();
}
// committed region outline (dashed gold: rectangle or lasso polygon) +
// the rubber band while drawing one (solid blue); drawn in device px with
// drawMap's own transform
function drawRoiRect() {
  if (!S_base || !S.extent ||
      (!S.mroi && !S.mpoly && !regionDrag && !lassoDrag)) return;
  const b = S_base, v = S.view, e = S.extent;
  const X = u => b.bx + (v.ox + u * v.scale) * b.bw;
  const Y = gv => b.by + (v.oy + gv * v.scale) * b.bh;
  const dpr = window.devicePixelRatio || 1;
  ctx.save();
  ctx.lineWidth = Math.max(1, Math.round(1.5 * dpr));
  if (S.mroi) {
    const xs = e[1] - e[0], ys = e[3] - e[2];
    const x0 = (S.mroi[0] - e[0]) / xs, x1 = (S.mroi[1] - e[0]) / xs;
    const v0 = (e[3] - S.mroi[3]) / ys, v1 = (e[3] - S.mroi[2]) / ys;
    ctx.strokeStyle = "#ffd54a";
    ctx.setLineDash([6 * dpr, 4 * dpr]);
    ctx.strokeRect(X(x0), Y(v0), X(x1) - X(x0), Y(v1) - Y(v0));
  }
  if (S.mpoly) {
    ctx.strokeStyle = "#ffd54a";
    ctx.setLineDash([6 * dpr, 4 * dpr]);
    ctx.beginPath();
    S.mpoly.forEach((p, i) => {
      const u = (p[0] - e[0]) / (e[1] - e[0]);
      const gv = (e[3] - p[1]) / (e[3] - e[2]);
      if (i) ctx.lineTo(X(u), Y(gv)); else ctx.moveTo(X(u), Y(gv));
    });
    ctx.closePath();
    ctx.stroke();
  }
  if (regionDrag) {
    ctx.strokeStyle = "#7fd4ff";
    ctx.setLineDash([]);
    const x0 = Math.min(regionDrag.u0, regionDrag.u1),
          x1 = Math.max(regionDrag.u0, regionDrag.u1),
          v0 = Math.min(regionDrag.v0, regionDrag.v1),
          v1 = Math.max(regionDrag.v0, regionDrag.v1);
    ctx.strokeRect(X(x0), Y(v0), X(x1) - X(x0), Y(v1) - Y(v0));
  }
  if (lassoDrag && lassoDrag.pts.length > 1) {
    ctx.strokeStyle = "#7fd4ff";
    ctx.setLineDash([]);
    ctx.beginPath();
    lassoDrag.pts.forEach((p, i) => {
      if (i) ctx.lineTo(X(p[0]), Y(p[1])); else ctx.moveTo(X(p[0]), Y(p[1]));
    });
    ctx.stroke();
  }
  ctx.restore();
}
// RGB mode: the colour scale is per-channel, so the strip becomes a compact
// legend of the three channel assignments instead of a single gradient bar.
function drawRgbLegend(cbw, dpr) {
  const x0 = canvas.width - cbw + Math.round(12 * dpr);
  const fs = Math.round(10 * dpr);
  ctx.font = `${fs}px sans-serif`;
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  ctx.fillStyle = "#d7deec";
  ctx.fillText("R·G·B", x0, Math.round(18 * dpr));
  for (let i = 0; i < 3; i++) {
    const c = RGB_CH[i];
    const y = Math.round(38 * dpr) + i * Math.round(18 * dpr);
    ctx.fillStyle = RGB_COLORS[c];
    ctx.fillRect(x0, y - Math.round(5 * dpr), Math.round(10 * dpr), Math.round(10 * dpr));
    ctx.fillStyle = "#d7deec";
    ctx.fillText(compLabel(S.rgb[c].line), x0 + Math.round(14 * dpr), y);
  }
}
let colorizeQueued = false;
function queueColorize() {
  if (colorizeQueued) return;
  colorizeQueued = true;
  requestAnimationFrame(() => { colorizeQueued = false; drawMap(); });
}
function renderMap() { drawMap(); }
function drawOverlay() {
  const el = $("mapOverlay");
  if (!S.extent) { el.textContent = ""; return; }
  const e = S.extent;
  const stack = S.info && S.info.kind === "stack";
  const mesh = S.info && S.info.mesh;
  const nxsMap = S.info && S.info.source === "nxs" && S.info.kind === "map";
  const m = S.meta || {};
  let roiLine;
  if (!stack && S.mode === "energy" && S.ev != null) {
    roiLine = `${S.ev.toFixed(2)} eV excitation`;
  } else if (S.mode === "summary" || (stack && S.mode === "energy")) {
    roiLine = `Σ ${S.eroi ? S.eroi[0].toFixed(2) + "–" + S.eroi[1].toFixed(2) : "all"} eV excitation`;
  } else if (mesh) {
    // G6b: a synthesized 2D energy x gap mesh - the map covers every bin,
    // there is no excitation energy to pin; the value line is the server's
    // own honest phrasing (ROI window, or total counts on a degenerate
    // emission axis)
    roiLine = `2D energy × gap mesh · ${mesh.n_seg} gap steps × ` +
      `${mesh.n_bins} energy bins`;
    if (m.meshNote) roiLine += `\nmap values: ${m.meshNote}`;
  } else if (nxsMap) {
    roiLine = "gen1/2 cmesh fly-raster · click a point for its spectrum";
  } else {
    roiLine = "flat scan";
  }
  const isComp = S.det === "composite" && S.compMeta;
  if (S.rgbMode) {
    const parts = RGB_CH.map(c => {
      const roi = S.valueMode === "roi" ? rgbChannelRoi(c) : null;
      return `${c.toUpperCase()}: ${compLabel(S.rgb[c].line)}` +
        (roi ? ` ${roi[0].toFixed(0)}–${roi[1].toFixed(0)} eV` : "");
    });
    roiLine += `\n${S.valueMode === "fit" ? "map values: NNLS amplitudes" : "map values: ROI sums"}` +
      `\n${parts.join("  ·  ")}`;
  } else if (isComp) {
    const cm = S.compMeta;
    const viewLabel = {
      xrf: "XRF combined - scatter-corrected fluorescence",
      scatter: "scatter component - polarization-free",
      aniso: "scatter/fluorescence contrast",
      sum: "sum of all detectors",
      normsum: "each detector normalized 0-1, then summed",
      max: "per pixel, the detector with the most counts",
      normmax: "detectors normalized 0-1, then per pixel most intense",
      mean: "weighted mean of G/q - no scatter correction",
      fit: "combined NNLS amplitudes - sum(A_d)/sum(q_d)",
      "fit-window": "per-energy amplitudes summed over the window",
    }[cm.comp] || cm.comp;
    roiLine += (m.xroi ? `\nXRF ROI ${fmtEv(m.xroi[0])}–${fmtEv(m.xroi[1])} eV` : "") +
      `\nview: ${viewLabel}` +
      `\n${cm.n_detectors} detectors` +
      (cm.weight_source ? ` · ${cm.weight_source}` : "");
    const st = cm.scatter_test;
    if (st && cm.comp === "xrf") {
      roiLine += st.significant
        ? `\nscatter resolved (Δχ²/px ${st.mean_dchi2.toFixed(1)}) → scatter-corrected`
        : `\nscatter not resolved (Δχ²/px ${st.mean_dchi2.toFixed(1)}) → weighted mean`;
    }
    if (cm.comp === "fit" || cm.comp === "fit-window") {
      const sk = Object.keys(cm.skipped || {});
      if (sk.length) roiLine += `\nskipped: ${sk.join(", ")} (no fit for this selection)`;
    }
  } else if (isMccDet(S.det)) {
    roiLine += `\nMCC frame channel · per-pixel frame counts` +
      (stack ? "" : " (no XRF window, no background subtraction)");
  } else if (S.valueMode === "fit") {
    roiLine += `\nmap values: ${compLabel(S.fitLine)} (NNLS fit)`;
  } else if (m.xroi && m.channels && !mesh) {
    // (the mesh grid carries its own value line above - the server's
    // honest phrasing of the same window)
    roiLine += `\nXRF ROI ${fmtEv(m.xroi[0])}–${fmtEv(m.xroi[1])} eV · ${detName(S.det)}` +
      (m.era && m.era !== "current" ? " (pre-2026-07-01 layout)" : "") +
      ` · ch ${m.channels[0]}–${m.channels[1]}`;
  }
  if (S.shift && !isComp) {
    // the applied lag: a single-energy product corrects with that
    // energy's own measured lag (lag_source "energy"), everything else
    // with the pooled scan-wide one; the readout is the lag in samples
    // (and mm via the fast-scan step), the energies it was pooled over,
    // and the per-energy spread (the one-lag-per-scan check)
    const lagV = S.shift.lag_applied != null ? S.shift.lag_applied
      : S.shift.lag;
    const stepMm = S.shift.step_x_mm || 0;
    roiLine += S.shift.applied
      ? `\nshift ${lagV >= 0 ? "+" : ""}${lagV.toFixed(2)} samples` +
        (stepMm > 0
          ? ` (${lagV * stepMm >= 0 ? "+" : ""}` +
            `${(lagV * stepMm * 1000).toFixed(1)} µm)`
          : "") +
        (S.shift.lag_source === "energy" ? " · ev lag" : "") +
        (S.shift.fractional ? " · frac" : "") +
        (S.shift.offset
          ? ` · offset ${(S.shift.offset >= 0 ? "+" : "") + S.shift.offset.toFixed(2)}`
          : "") +
        (S.shift.n_energies > 1
          ? ` · ${S.shift.pooled_energies}/${S.shift.n_energies} energies`
          : "") +
        (S.shift.spread != null
          ? ` · spread ±${S.shift.spread.toFixed(2)}`
          : "")
      : `\nshift: ${S.shift.note || "no shift applied"}`;
  }
  if (S.mroi) {
    roiLine += `\nmap ROI x ${S.mroi[0].toFixed(2)}–${S.mroi[1].toFixed(2)}, ` +
      `y ${S.mroi[2].toFixed(2)}–${S.mroi[3].toFixed(2)} mm`;
  } else if (S.mpoly) {
    roiLine += `\nlasso region (${S.mpoly.length} pts)`;
  }
  if (S.eroi && S.mode === "summary" &&
      S.info && S.info.kind === "stack") {
    roiLine += `\nΣ ${S.eroi[0].toFixed(2)}–${S.eroi[1].toFixed(2)} eV`;
  }
  if (isComp && S.shift) {
    // S.shift is {det: summary} for composite fetches; every detector
    // carries its own applied lag (energy-specific where probed)
    const parts = [];
    for (const [d, rr] of Object.entries(S.shift)) {
      if (rr && rr.applied) {
        const lv = rr.lag_applied != null ? rr.lag_applied : rr.lag;
        parts.push(`${d} ${lv >= 0 ? "+" : ""}${lv.toFixed(2)}` +
          (rr.offset ? ` (off ${(rr.offset >= 0 ? "+" : "") + rr.offset.toFixed(2)})` : ""));
      }
    }
    if (parts.length) {
      roiLine += `\nshift (samples): ` + parts.join(" · ");
    }
  }
  // geometry readout: extent, per-axis pixel size, total pixels and the
  // total acquisition time. Preferred: the measured wall time from file
  // mtimes (viewer._scan_timing - includes stage travel and readout, the
  // dead time the nominal estimate excludes); the nominal maps x
  // time_per_map estimate is the fallback when no timing signal exists.
  const pxX = S.gw > 0 ? (e[1] - e[0]) / S.gw : 0;
  const pxY = S.gh > 0 ? (e[3] - e[2]) / S.gh : 0;
  const nPx = S.gw * S.gh;
  // per-axis label+unit (G6b mesh: energy eV / gap mm; stage axes: x/y mm)
  const ax = S.axis;
  const xL = ax && ax.xLabel ? ax.xLabel : "x";
  const yL = ax && ax.yLabel ? ax.yLabel : "y";
  const xU = ax && ax.xUnit ? ax.xUnit : "mm";
  const yU = ax && ax.yUnit ? ax.yUnit : "mm";
  let geom = "";
  if (pxX > 0 || pxY > 0) {
    geom = `pixel x ${pxX.toFixed(3)} ${xU} · y ${pxY.toFixed(3)} ${yU}` +
      (S.info && S.info.step_mm ? ` (step ${S.info.step_mm.toFixed(3)})` : "") + "\n";
  }
  if (nPx > 0) geom += `${nPx.toLocaleString("en-US")} pixels\n`;
  const tm = S.info && S.info.timing;
  if (tm && tm.total_s > 0) {
    geom += `acquisition ≈ ${fmtDur(tm.total_s)} (measured` +
      (tm.period_s ? ` · ${fmtDur(tm.period_s)}/map incl. dead time` : "") +
      (tm.n_maps > 1 ? ` · ${tm.n_maps} maps` : "") + ")\n";
  } else {
    const tpm = S.info && S.info.time_per_map;
    if (tpm != null && isFinite(tpm) && tpm > 0) {
      const nMaps = S.info.kind === "stack"
        ? (S.info.n_completed || (S.info.completed_energies || []).length || 1)
        : 1;
      const total = tpm * nMaps;
      geom += `acquisition ≈ ${fmtDur(total)} (nominal` +
        (S.info.kind === "stack"
          ? ` · ${nMaps} maps × ${fmtEv(tpm)} s, excl. dead time` : "") +
        ")\n";
    }
  }
  el.textContent =
    `${xL} ${e[0].toFixed(2)} … ${e[1].toFixed(2)} ${xU}\n` +
    `${yL} ${e[2].toFixed(2)} … ${e[3].toFixed(2)} ${yU}\n` +
    geom + roiLine;
}
function fitView() {
  S.view = { scale: 1, ox: 0, oy: 0 };
  syncViewQ();          // the fit reset clears ?z= from the URL
  drawMap();
}

async function fetchGrid(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.status);
  const buf = await r.arrayBuffer();
  S.gw = +r.headers.get("X-Grid-Width"); S.gh = +r.headers.get("X-Grid-Height");
  S.extent = JSON.parse(r.headers.get("X-Grid-Extent"));
  S.pixel = +r.headers.get("X-Grid-Pixel") || 0;
  // G6b: the mesh grid declares a free aspect + per-axis label/unit;
  // every other grid keeps the letterboxed equal-aspect default (the
  // headers ride every fetch, so a mode switch can not leave them stale)
  S.freeAspect = r.headers.get("X-Grid-Aspect") === "free";
  S.axis = {
    xLabel: r.headers.get("X-Grid-X-Label") || "",
    xUnit: r.headers.get("X-Grid-X-Unit") || "",
    yLabel: r.headers.get("X-Grid-Y-Label") || "",
    yUnit: r.headers.get("X-Grid-Y-Unit") || "",
  };
  const autoMin = +r.headers.get("X-Grid-Min"), autoMax = +r.headers.get("X-Grid-Max");
  const xr = r.headers.get("X-Xrf-Roi"), chs = r.headers.get("X-Channels");
  const sh = r.headers.get("X-Shift");
  S.shift = sh ? JSON.parse(sh) : null;
  syncSlipHint();
  const cm = r.headers.get("X-Composite");
  S.compMeta = cm ? JSON.parse(cm) : null;
  S.meta = {
    era: r.headers.get("X-Detector-Era") || "",
    xroi: xr ? JSON.parse(xr) : null,
    channels: chs ? JSON.parse(chs) : null,
    meshValue: r.headers.get("X-Mesh-Value") || "",
    meshNote: r.headers.get("X-Mesh-Note") || "",
  };
  S.grid = new Float32Array(buf);
  S.gridVer = (S.gridVer || 0) + 1;     // invalidate the colorized raster
  const [lo, hi] = pctRange(S.grid);
  scaleLo = isFinite(lo) && lo < hi ? lo : autoMin;
  scaleHi = isFinite(hi) && hi > lo ? hi : autoMax;
  scaleFullLo = isFinite(autoMin) && isFinite(autoMax) && autoMax > autoMin
    ? autoMin : scaleLo;
  scaleFullHi = isFinite(autoMax) && autoMax > scaleFullLo ? autoMax : scaleHi;
  // a shared ?sc= window rides the fetch (the user dragged the colour
  // scale); the percentiles above stay the dblclick/fit reset target, and
  // the window is clamped into the track's bounds
  if (urlScale && isFinite(urlScale[0]) && isFinite(urlScale[1]) &&
      urlScale[1] > urlScale[0] && isFinite(scaleFullLo) && isFinite(scaleFullHi)) {
    const a = Math.min(scaleFullLo, scaleFullHi),
          b = Math.max(scaleFullLo, scaleFullHi);
    scaleLo = Math.min(Math.max(urlScale[0], a), b);
    scaleHi = Math.min(Math.max(urlScale[1], a), b);
    if (scaleHi <= scaleLo) { scaleLo = autoMin; scaleHi = autoMax; }
  }
  sizeCanvasToMap();
  renderMap();
  // a shared ?z= view rides the fetch instead of the fit reset (which would
  // drop it); syncViewQ keeps urlView in step with live pan/zoom
  if (urlView) {
    S.view = { scale: urlView.scale, ox: urlView.ox, oy: urlView.oy };
    drawMap();
  } else fitView();
}

// RGB composite fetch: the body is three gw*gh float32 planes (R, G, B);
// each channel gets its own display range from its percentiles.
function rgbChannelNorms() {
  const n = S.gw * S.gh;
  S.rgbNorm = [0, 1, 2].map(c => pctRange(S.rgbGrid.subarray(c * n, (c + 1) * n)));
  // histogram-equalise tone needs the per-channel CDF of the normalised values
  S.rgbCdf = [0, 1, 2].map(c => {
    const hist = new Float64Array(256);
    const [lo, hi] = S.rgbNorm[c];
    const invL = 1 / (hi - lo || 1);
    for (let i = 0; i < n; i++) {
      const v = S.rgbGrid[c * n + i];
      if (!isFinite(v)) continue;
      let t = (v - lo) * invL;
      hist[t < 0 ? 0 : t > 1 ? 255 : (t * 255) | 0]++;
    }
    const cdf = new Float64Array(256);
    let acc = 0;
    for (let b = 0; b < 256; b++) { acc += hist[b]; cdf[b] = acc; }
    return cdf;
  });
}
async function fetchRgbGrid(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.status);
  const buf = await r.arrayBuffer();
  S.gw = +r.headers.get("X-Grid-Width"); S.gh = +r.headers.get("X-Grid-Height");
  S.extent = JSON.parse(r.headers.get("X-Grid-Extent"));
  S.pixel = +r.headers.get("X-Grid-Pixel") || 0;
  S.rgbGrid = new Float32Array(buf);
  S.grid = S.rgbGrid;                   // presence check for the draw paths
  S.gridVer = (S.gridVer || 0) + 1;
  rgbChannelNorms();
  S.meta = { era: r.headers.get("X-Detector-Era") || "" };
  // G8: the mesh RGB declares a free aspect + per-axis label/unit (its x
  // axis is energy, y gap - two different units, like the mesh map); the
  // lattice/nxs RGB keeps the equal-aspect default with the stage-axis
  // labels. The headers ride every fetch, so a mode switch can not leave
  // them stale.
  S.freeAspect = r.headers.get("X-Grid-Aspect") === "free";
  S.axis = {
    xLabel: r.headers.get("X-Grid-X-Label") || "",
    xUnit: r.headers.get("X-Grid-X-Unit") || "",
    yLabel: r.headers.get("X-Grid-Y-Label") || "",
    yUnit: r.headers.get("X-Grid-Y-Unit") || "",
  };
  const sh = r.headers.get("X-Shift");
  S.shift = sh ? JSON.parse(sh) : null;
  syncSlipHint();
  sizeCanvasToMap();
  renderMap();
  // the shared ?z= view rides the RGB fetch too (RGB has no manual colour
  // scale - its channels normalise per-plane)
  if (urlView) {
    S.view = { scale: urlView.scale, ox: urlView.ox, oy: urlView.oy };
    drawMap();
  } else fitView();
}

// stacks have no energy slider in the map window: everything that used to
// pin one excitation energy now covers the whole Σ window. The window is
// the dual-slider selection (S.eroi) or all completed energies.
function stackEroiQ() {
  if (!S.info || S.info.kind !== "stack") return "";
  const es = (S.info.completed_energies || []);
  if (!es.length) return "";
  const lo = S.eroi ? S.eroi[0] : es[0];
  const hi = S.eroi ? S.eroi[1] : es[es.length - 1];
  return `&eroi=${lo},${hi}`;
}

// stream-shift fine-tuning: the user's offset (stream samples) is added to
// the measured lag server-side; the estimate itself never changes. The
// buttons live in the map toolbar (dataset.html), the handlers in
// cluster.js (next to the shift/frac checkboxes they tune).
function shiftOffQ() {
  return S.shiftOff ? `&soff=${S.shiftOff}` : "";
}
function setShiftOff(v) {
  S.shiftOff = Math.max(-12, Math.min(12, Math.round((+v || 0) * 100) / 100));
  const el = $("shiftOffVal");
  if (el) el.textContent =
    (S.shiftOff > 0 ? "+" : S.shiftOff < 0 ? "-" : "±") +
    Math.abs(S.shiftOff).toFixed(2);
  pushUrlState();            // the nudge offset is shareable (?soff=)
}

// slip (drift) term: the correction ramps the nudge linearly across the
// image height - +slp/2 at the bottom edge, -slp/2 at the top, so slp is
// the full bottom-vs-top difference in mm of stage travel - for scans
// where the stage slipped during the scan. Same wiring as the nudge, its
// own URL param (?slp=, mm).
function slipQ() {
  return S.slip ? `&slp=${S.slip}` : "";
}
function setSlip(v) {
  S.slip = Math.max(-5, Math.min(5, Math.round((+v || 0) * 1000) / 1000));
  const el = $("slipVal");
  if (el) el.textContent =
    (S.slip > 0 ? "+" : S.slip < 0 ? "-" : "±") +
    Math.abs(S.slip).toFixed(3);
  syncSlipHint();
  pushUrlState();            // the slip term is shareable (?slp=)
}

// electronic baseline: the mean of the lowest N detector channels is each
// spectrum's baseline, subtracted from every higher channel (N = 0: off).
// Its own URL param (?bl=); independent of the stream-shift checkbox.
function baselineQ() {
  return S.baseline ? `&bl=${S.baseline}` : "";
}
function setBaseline(v) {
  S.baseline = Math.max(0, Math.min(64, Math.round(+v || 0)));
  const el = $("blTxt");
  if (el && document.activeElement !== el) el.value = S.baseline || "";
  pushUrlState();            // the baseline depth is shareable (?bl=)
}

// the measured drift suggestion (slip_hint) rides the last grid fetch's
// X-Shift header: a single detector sends one report, a composite one per
// detector. The hint is stream samples of half-amplitude ramp; the slider
// is the full bottom-vs-top difference in mm, so the conversion is
// 2 * hint * step_x_mm (the scan's measured x step, also in the header).
// The median of the finite hints is the scan's suggestion. It is a
// suggestion only - the button applies it on click, nothing else.
let slipHintVal = null;      // in mm, or null when not measurable
function shiftHints() {
  const out = [];
  let step = 0;
  const walk = (o) => {
    if (!o || typeof o !== "object") return;
    if (isFinite(o.slip_hint)) out.push(+o.slip_hint);
    if (!step && isFinite(o.step_x_mm) && o.step_x_mm > 0) {
      step = +o.step_x_mm;
    }
    for (const k in o) {
      if (o[k] && typeof o[k] === "object") walk(o[k]);
    }
  };
  walk(S.shift);
  return {hints: out.sort((a, b) => a - b), step};
}
function syncSlipHint() {
  const btn = $("slipUse");
  if (!btn) return;
  const {hints, step} = shiftHints();
  slipHintVal = (hints.length && step > 0)
      ? 2 * hints[Math.floor(hints.length / 2)] * step : null;
  // show when the measurement implies a real ramp the current slip does
  // not already cover (0.005 mm ~ 0.1 samples at a 0.05 mm step,
  // 0.002 mm = "already there")
  if (slipHintVal != null && Math.abs(slipHintVal) >= 0.005 &&
      Math.abs(slipHintVal - S.slip) >= 0.002) {
    btn.style.display = "";
    btn.textContent =
      "hint " + (slipHintVal > 0 ? "+" : "") + slipHintVal.toFixed(3);
    btn.title = "the row-wise drift of this scan implies a slip of " +
      slipHintVal.toFixed(3) + " mm (full bottom-vs-top nudge difference " +
      "across the image height) - click to apply it to the slider";
  } else {
    btn.style.display = "none";
  }
}

// Placeholder for scans without a spatial summary (gen1/2 .nxs, GEN12_PLAN
// G1): honest note on the canvas, in the page's dim colour, sized with dpr
// like every other canvas label.
function drawNoSpatialNote() {
  sizeCanvas();
  const dpr = window.devicePixelRatio || 1;
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = "#8b98a9";
  ctx.font = `${Math.round(13 * dpr)}px system-ui, -apple-system, sans-serif`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText("gen1/2 scan — no spatial summary yet; the XAS panel has the data",
               canvas.width / 2, canvas.height / 2);
  ctx.textAlign = "start";
  ctx.textBaseline = "alphabetic";
}

function refreshMap() {
  const bins = MAP_BINS;
  // gen1/2 .nxs (GEN12_PLAN G1): single-spot energy scans have no spatial
  // summary/map - and the endpoints would only answer an honest 422. Say so
  // on the canvas instead of fetching; the XAS panel is the data.
  // G2: a cmesh raster falls through instead - the server bins the
  // fly-raster points into the same grid payload gen3 flat scans use.
  if (S.info && S.info.source === "nxs" && S.info.kind !== "map") {
    busy("");
    drawNoSpatialNote();
    return;
  }
  // NB: the selected map region (S.mroi / S.mpoly) does NOT restrict this
  // fetch - the full map stays visible and the region is dimmed client-side
  // (rebuildGridRaster); only the spectrum/XAS endpoints get the region.
  if (S.rgbMode) { refreshRgbMap(bins); return; }
  const xroi = S.xroi ? `&xlo=${S.xroi[0]}&xhi=${S.xroi[1]}` : "";
  const stack = S.info && S.info.kind === "stack";
  let url;
  if (S.mode === "summary") {
    if (!stack) return;
    const eroi = S.eroi ? `&eroi=${S.eroi[0]},${S.eroi[1]}` : "";
    // the summary integrates the Σ window; with shift on, the scan-wide
    // stream lag resamples each detector's integrated value stream before
    // binning (SDD rasters only - the endpoint ignores shift for MCC frame
    // channels)
    const shiftQ = $("shiftChk").checked ? "&shift=1" : "";
    const fracQ = $("fracChk").checked ? "&frac=1" : "";
    const soffQ = $("shiftChk").checked ? shiftOffQ() + slipQ() : "";
    // every detector option lives here: SDDs, MCC frame channels and the
    // SDD composite (with its combination view)
    const det = S.det === "composite"
      ? `det=composite&comp=${S.comp}` : `det=${S.det}`;
    url = `/api/dataset/${SCAN_ID}/summary?${det}&bins=${bins}${xroi}${eroi}${shiftQ}${fracQ}${soffQ}${baselineQ()}`;
  } else {
    // energy mode: flat scans read their single excitation energy; stacks
    // cover the Σ window (fit maps sum the per-energy amplitudes)
    const ev = (!stack && S.ev != null) ? `&ev=${S.ev}` : "";
    const eroi = stack ? stackEroiQ() : "";
    // the fit map must request the same selection the fit was run with,
    // otherwise the backend looks up the default-selection cache key
    const fit = S.valueMode === "fit"
      ? `&mode=fit&line=${S.fitLine}${fitLinesParam(S.fitLinesApplied)}` : "";
    const shiftQ = $("shiftChk").checked ? "&shift=1" : "";
    const fracQ = $("fracChk").checked ? "&frac=1" : "";
    const soffQ = $("shiftChk").checked ? shiftOffQ() + slipQ() : "";
    // MCC channels have no line fit: the fit map anchors to a real SDD
    const det = S.det === "composite"
      ? (S.valueMode === "fit" ? "det=composite"
                               : `det=composite&comp=${S.comp}`)
      : (stack && S.valueMode === "fit" && isMccDet(S.det)
         ? `det=${specDet()}` : `det=${S.det}`);
    // the baseline is an ROI-sum view option: fit mode serves raw counts
    // (the endpoint 422s bl + mode=fit), so it is not sent there
    const blQ = S.valueMode === "fit" ? "" : baselineQ();
    url = `/api/dataset/${SCAN_ID}/map?${det}${ev}${eroi}${xroi}&bins=${bins}${shiftQ}${fracQ}${soffQ}${blQ}${fit}`;
  }
  const my = ++mapFetchSeq;
  busy("loading map…");
  pendingOn("map", "updating map…");
  fetchGrid(url).then(() => { S._fitRetryFor = null; busy("");
                              if (my === mapFetchSeq) pendingOff("map"); })
               .catch(e => {
                 if (my === mapFetchSeq) pendingOff("map");
                 // fits only run from the run-fit button; if this selection
                 // has no cached fit yet, say so instead of starting one
                 if (S.valueMode === "fit" && /not ready/.test(e.message)) {
                   busy("fit not ready for this selection — click Run fit", true);
                   return;
                 }
                 busy("map error: " + e.message, true);
               });
}

// RGB composite map fetch. ROI mode sends one eV window per channel; fit
// mode sends the fit-component names and reuses the cached NNLS result.
// Stacks integrate the Σ excitation window (no energy slider in the map
// window); det="composite" computes every colour channel on all SDDs and
// combines them with the selected view.
function refreshRgbMap(bins) {
  const stack = S.info && S.info.kind === "stack";
  const ev = (!stack && S.ev != null) ? `&ev=${S.ev}` : "";
  const eroi = stack ? stackEroiQ() : "";
  const fit = S.valueMode === "fit";
  const lines = fit ? fitLinesParam(S.fitLinesApplied) : "";
  const shiftQ = $("shiftChk").checked ? "&shift=1" : "";
  const fracQ = $("fracChk").checked ? "&frac=1" : "";
  const soffQ = $("shiftChk").checked ? shiftOffQ() + slipQ() : "";
  // MCC channels have no spectrum-derived products: anchor to a real SDD.
  // The SDD composite combines each colour channel across all SDDs (view
  // selector in ROI mode; fit mode combines onto one fluorescence scale)
  let det = specDet();
  if (S.det === "composite") det = "composite";
  let url = `/api/dataset/${SCAN_ID}/map/rgb?det=${det}${ev}${eroi}&bins=${bins}` +
    `&mode=${fit ? "fit" : "roi"}${lines}${shiftQ}${fracQ}${soffQ}` +
    (fit ? "" : baselineQ()) +
    (det === "composite" ? `&comp=${S.comp}` : "") +
    `&r=${encodeURIComponent(S.rgb.r.line)}&g=${encodeURIComponent(S.rgb.g.line)}` +
    `&b=${encodeURIComponent(S.rgb.b.line)}`;
  if (!fit) {
    for (const c of RGB_CH) {
      const roi = rgbChannelRoi(c);
      if (roi) url += `&${c}roi=${roi[0]},${roi[1]}`;
    }
  }
  const my = ++mapFetchSeq;
  busy("loading RGB map…");
  pendingOn("map", "updating RGB map…");
  fetchRgbGrid(url).then(() => { busy("");
                                 if (my === mapFetchSeq) pendingOff("map"); })
    .catch(e => {
      if (my === mapFetchSeq) pendingOff("map");
      if (S.valueMode === "fit" && /not ready/.test(e.message)) {
        busy("fit not ready for this selection — click Run fit", true);
        return;
      }
      busy("RGB map error: " + e.message, true);
    });
}

// ---------------- per-point spectrum inspector (gen1/2 cmesh, G2) ---- //
// A stationary press on the map (not a pan, not a region/lasso drag) asks
// the server for the spectrum of the nearest measured fly-raster point -
// the raster is irregular, so nearest-neighbour is the honest answer and
// the payload carries the distance the click travelled.
let ptDownAt = null;
function nxsMapActive() {
  return !!(S.info && S.info.source === "nxs" && S.info.kind === "map");
}
async function inspectPoint(xmm, ymm) {
  const q = new URLSearchParams({ x: xmm.toFixed(6), y: ymm.toFixed(6),
                                  det: S.det });
  if (S.xroi) { q.set("xlo", S.xroi[0]); q.set("xhi", S.xroi[1]); }
  const r = await fetch(`/api/dataset/${SCAN_ID}/point?${q}`);
  if (!r.ok) {
    const j = await r.json().catch(() => ({}));
    busy("point: " + (j.detail || r.status), true);
    return;
  }
  drawPointSpectrum(await r.json());
}
function drawPointSpectrum(j) {
  const el = $("ptPanel");
  if (!el) return;
  el.style.display = "block";
  $("ptTitle").textContent =
    `point #${j.index} · ${detName(j.detector)} · ` +
    `(${j.x.toFixed(3)}, ${j.y.toFixed(3)}) mm · ` +
    `ROI ${fmtEv(j.xrf_roi[0])}–${fmtEv(j.xrf_roi[1])} eV = ` +
    `${fmtVal(j.roi_sum)} · nearest within ${j.distance_mm.toFixed(3)} mm`;
  Plotly.react("ptPlot",
    [{ x: j.energy, y: j.spectrum, name: j.detector, mode: "lines",
       line: { color: DET_COLORS[j.detector] || "#888", width: 1.4 } }],
    {
      paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
      font: { color: "#d7deec", size: 12 },
      margin: { l: 70, r: 16, t: 8, b: 40 },
      xaxis: { title: { text: "emission energy (eV, nominal)" },
               gridcolor: "#2a3450", zeroline: false, hoverformat: ".1f" },
      yaxis: { title: { text: "counts" }, gridcolor: "#2a3450",
               zeroline: false },
      showlegend: false, hovermode: "x unified",
    }, { responsive: true, displaylogo: false });
}
canvas.addEventListener("mousedown", e => {
  ptDownAt = { x: e.clientX, y: e.clientY };
});
window.addEventListener("mouseup", e => {
  if (!ptDownAt) return;
  const moved = Math.hypot(e.clientX - ptDownAt.x, e.clientY - ptDownAt.y);
  ptDownAt = null;
  if (moved > 4 || !nxsMapActive() || !S.extent || !S_base) return;
  if (S.regionMode || S.lassoMode) return;
  const { u, v } = mapFrac(e);
  if (u < 0 || u > 1 || v < 0 || v > 1) return;
  const [x, y] = fracXY(u, v);
  busy("reading point spectrum…");
  inspectPoint(x, y).then(() => busy(""));
});
$("ptClose").addEventListener("click", () => {
  const el = $("ptPanel");
  if (el) el.style.display = "none";
});
