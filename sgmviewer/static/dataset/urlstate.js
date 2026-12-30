"use strict";

// ---------------- shareable URL state (phase 3c) ----------------
// Everything that defines the view lives in the query string, so the
// "Copy link" button in the header reproduces it exactly:
//   tab   - right-column tab (cal | cl | info; xas is the default and
//           carries the XRF panel too - old ?tab=xrf links land there)
//   det   - map detector
//   nsrc  - F(E) source when chosen: "inline:<ch>" | "offline:<id>" |
//           "mon:<name>" (a gen1/2 .nxs file's own in-line monitor)
//   flux  - legacy flux method (bn_bpfy | pd_axuv100) from old links;
//           the three-mode box no longer offers them
//   view  - normalized XAS view when on
//   ev    - single excitation energy (maps/surveys, energy mode)
//   eroi  - dual excitation-energy window "lo,hi" (stacks)
//   mroi  - map ROI "x0,x1,y0,y1"
//   yscale- XRF spectrum y axis ("linear"; the default "log" is not written)
//   xview  - XRF panel view ("heatmap" on stacks; the default "spectrum"
//            is not written)
// Exact-view state (copy-link fidelity - every one only written when it
// differs from the default, so plain links stay clean):
//   vm    - map value mode ("fit"; the default "roi" is not written)
//   rgb   - RGB composite map on ("1")
//   rgbch - RGB channel lines "r,g,b" (default Fe_La,Ca_La,S_Ka)
//   rgbw  - RGB ROI windows "rlo,rhi;glo,ghi;blo,bhi" eV (only when a
//           channel window was set explicitly and the mode is not fit)
//   tone  - RGB tone curve (sqrt/linear/log/eq; the default "sqrt" is not
//           written)
//   cmap  - map colormap (the default "viridis" is not written)
//   log   - colour-scale log transform ("1" when checked)
//   inv   - colour-scale invert ("1" when checked)
//   sc    - manual colour-scale window "lo,hi" (user-dragged; dblclick
//           back to auto removes it)
//   z     - map pan/zoom "scale,ox,oy" (the identity view is not written)
//   poly  - lasso region "x0,y0;x1,y1;..." in map units
//   soff  - stream-shift nudge offset (samples; 0 is not written)
//   slp   - stream-shift slip/drift term (mm of stage travel: the full
//           bottom-vs-top nudge difference across the image height;
//           0 is not written)
//   bl    - electronic baseline: number of lowest detector channels
//           averaged into the per-spectrum baseline offset (0 is not
//           written)
//   shift - stream-shift correction off ("0" when unchecked; the default
//           checked state is not written - the gating block force-unchecks
//           it on scans that cannot serve it)
//   frac  - fractional resampling off ("0" when unchecked)
//   ck    - cluster k (only written while a cluster view is on screen)
//   cn    - cluster feature normalisation (the default "shape" is not
//           written)
//   cd    - cluster PCA depth, maps/surveys (the default 8 is not written)
//   cl    - selected cluster ids "0,2,3" (spectra combine over the union)
// Written debounced on user changes; applied once at boot (applyUrlState,
// applyUrlMapView, and - for the cluster - a re-run at the end of boot).
// Old ?flux= links still resolve: i0_inline maps to the scan's I0 channel,
// bn_bpfy / pd_axuv100 keep working through the legacy method path.

function urlParams() { return new URLSearchParams(location.search); }

let urlTimer = null;
// Only rewrite the URL once applyUrlState has consumed it. A premature
// rewrite (the load-time showViz tab mirror schedules one 200ms out) would
// otherwise fire during boot's awaits and strip params - view=, nsrc=, … -
// before applyUrlState ever reads them.
let urlArmed = false;
function pushUrlState() {
  if (!urlArmed) return;
  clearTimeout(urlTimer);
  urlTimer = setTimeout(() => {
    const p = urlParams();
    const set = (k, v) => {
      if (v == null || v === "") p.delete(k); else p.set(k, v);
    };
    set("tab", typeof vizCur === "string" && vizCur !== "xas" ? vizCur : "");
    set("det", S.det || "");
    // composite view: only written when it differs from the default (sum),
    // so plain links stay clean
    set("comp", S.det === "composite" && S.comp && S.comp !== "sum"
        ? S.comp : "");
    // the three-mode F(E) source; the old ?flux= only round-trips the
    // legacy methods the box no longer offers (auto/none never written)
    set("nsrc", S.normSource || "");
    set("flux", S.legacyMethod && S.legacyMethod !== "auto" &&
                S.legacyMethod !== "none" ? S.legacyMethod : "");
    set("view", S.xasNorm ? "norm" : "");
    // XRF y axis: only written when it differs from the default (log), so
    // plain links stay clean
    set("yscale", S.yscale && S.yscale !== "log" ? S.yscale : "");
    // XRF panel view: only written when it differs from the default
    // (spectrum), so plain links stay clean
    set("xview", S.xrfView === "heatmap" ? "heatmap" : "");
    set("ev", S.ev != null && S.mode === "energy" ? S.ev : "");
    set("eroi", S.eroi ? S.eroi.map(v => +v.toFixed(3)).join(",") : "");
    set("mroi", S.mroi ? S.mroi.map(v => +v.toFixed(3)).join(",") : "");
    // the XRF emission window: only written when it differs from the
    // server's edge-based default for this scan (boot stores that in
    // S.xroiDefault), so plain links stay clean
    const xd = S.xroiDefault;
    const xDef = xd && S.xroi && S.xroi[0] === xd[0] && S.xroi[1] === xd[1];
    set("xroi", S.xroi && !xDef
        ? S.xroi.map(v => +v.toFixed(2)).join(",") : "");
    // exact-view state (pure encode - see urlStateParams): map mode, RGB
    // composite, display transforms, manual scale window, pan/zoom, lasso,
    // shift nudge and the cluster spec
    const rgbOn = S.rgbMode && S.valueMode !== "fit";
    // a hidden shift/frac control (the gating block) has off as its
    // default: null, so a link from such a scan stays clean
    const chkQ = id => {
      const el = $(id);
      if (!el) return null;
      const lab = el.closest("label");
      return lab && lab.style.display === "none" ? null : el.checked;
    };
    const q = urlStateParams(S, {
      cmap: $("cmapSel") ? $("cmapSel").value : "",
      log: $("logChk") ? $("logChk").checked : false,
      inv: $("invChk") ? $("invChk").checked : false,
      clNorm: $("clNorm") ? $("clNorm").value : "",
      clD: S.info && S.info.kind !== "stack" && $("clD")
          ? $("clD").value : null,
      scale: urlScale,
      view: [S.view.scale, S.view.ox, S.view.oy],
      rgbEff: rgbOn ? RGB_CH.map(c => rgbChannelRoi(c)) : null,
      rgbExplicit: rgbOn && RGB_CH.some(c => S.rgb[c].roi),
      shift: chkQ("shiftChk"),
      frac: chkQ("fracChk"),
    });
    for (const k in q) set(k, q[k]);
    const qs = p.toString();
    history.replaceState(null, "", location.pathname + (qs ? "?" + qs : ""));
  }, 200);
}

// Apply the query string once the scan info is on screen. Called from
// boot() at the points where the affected controls exist; each parameter
// is validated against the data before it is applied.
let urlEroi = null;   // pending Σ window, applied after initEvRange()
let urlTab = null;    // pending right-column tab, applied after boot knows
                      // which tabs are available
// Exact-view pending state (copy-link fidelity). urlScale and urlView ride
// every grid fetch (fetchGrid/fetchRgbGrid re-apply them after their
// auto-scale/fit reset, so the shared window and zoom survive a mode
// switch); urlCl runs as a cluster re-run at the end of boot; urlVm/urlRgb
// apply through applyUrlMapView once boot has hidden the controls this scan
// cannot serve (valFit / rgbToggle gating).
let urlScale = null;  // [lo, hi] colour-scale window from ?sc= (null = auto)
let urlView = null;   // {scale, ox, oy} from ?z= (null = fit-to-map)
let urlCl = null;     // {k, norm, d, sel} from ?ck=&cn=&cd=&cl= (null = none)
let urlVm = null;     // "roi" | "fit" from ?vm= (null = the default)
let urlRgb = null;    // {on, ch, w, tone} from ?rgb=&rgbch=&rgbw=&tone=

// ---------------- pure shareable-state encode/decode ----------------
// The defaults that never ride the URL (plain links stay clean): value mode
// roi, RGB off, channels Fe_La/Ca_La/S_Ka with their ±50 eV default windows,
// tone sqrt, colormap viridis, log/inv off, no manual scale window, identity
// view, no lasso, no shift nudge, no cluster. The two functions below are
// pure (state in, params out / params in, validated state out) so
// tests/test_urlstate_js.py round-trips them under node without a DOM.
const URL_RGB_DEF = { r: "Fe_La", g: "Ca_La", b: "S_Ka" };
const URL_RGB_CH = ["r", "g", "b"];
const URL_TONES = ["sqrt", "linear", "log", "eq"];
const URL_CMAPS = ["viridis", "inferno", "plasma", "turbo", "gray"];
const URL_CL_NORMS = ["shape", "zscore", "logz"];

// st: the viewer state (S or a look-alike); ui: the control mirrors -
// {cmap, log, inv, clNorm, clD (null on stacks), scale ([lo,hi] | null),
//  view ([scale,ox,oy]), rgbEff ([[lo,hi] x3] | null), rgbExplicit (bool),
//  shift (bool | null), frac (bool | null)}. Returns {param: value}; ""
// means "do not write" (the default state). shift/frac are null on scans
// whose controls are hidden (the gating block): their default is off there
// and a link must not resurrect them.
function urlStateParams(st, ui) {
  const q = {};
  q.vm = st.valueMode && st.valueMode !== "roi" ? st.valueMode : "";
  q.rgb = st.rgbMode ? "1" : "";
  const lines = URL_RGB_CH.map(c => (st.rgb && st.rgb[c] && st.rgb[c].line) || "");
  q.rgbch = st.rgbMode && lines.some((v, i) => v !== URL_RGB_DEF[URL_RGB_CH[i]])
      ? lines.join(",") : "";
  // the windows ride as the EFFECTIVE per-channel windows (explicit, else
  // the line's default ±50 eV) - but only when at least one was set
  // explicitly, so a stock RGB view keeps its clean link
  q.rgbw = st.rgbMode && st.valueMode !== "fit" && ui.rgbExplicit && ui.rgbEff
      ? ui.rgbEff.map(w => +w[0].toFixed(2) + "," + +w[1].toFixed(2)).join(";")
      : "";
  q.tone = st.rgbMode && st.rgbTone && st.rgbTone !== "sqrt" ? st.rgbTone : "";
  q.cmap = ui.cmap && ui.cmap !== "viridis" ? ui.cmap : "";
  q.log = ui.log ? "1" : "";
  q.inv = ui.inv ? "1" : "";
  q.sc = ui.scale && isFinite(ui.scale[0]) && isFinite(ui.scale[1]) &&
         ui.scale[1] > ui.scale[0]
      ? +ui.scale[0].toPrecision(6) + "," + +ui.scale[1].toPrecision(6) : "";
  const v = ui.view || [1, 0, 0];
  q.z = (v[0] !== 1 || v[1] || v[2])
      ? +v[0].toFixed(4) + "," + +v[1].toFixed(4) + "," + +v[2].toFixed(4) : "";
  q.poly = st.mpoly && st.mpoly.length >= 3
      ? st.mpoly.map(p => +p[0].toFixed(3) + "," + +p[1].toFixed(3)).join(";")
      : "";
  q.soff = st.shiftOff ? (+st.shiftOff).toFixed(2) : "";
  q.slp = st.slip ? (+st.slip).toFixed(3) : "";
  q.bl = st.baseline ? String(Math.round(+st.baseline)) : "";
  // shift/frac: checked is the default; only an explicit uncheck on a scan
  // whose controls are visible rides the URL (null = hidden/gated: off is
  // the default there, nothing to share)
  q.shift = ui.shift === false ? "0" : "";
  q.frac = ui.frac === false ? "0" : "";
  // the cluster spec: ck rides whenever a cluster view is on screen (it is
  // the re-run's essential parameter); cn/cd/cl only off their defaults
  q.ck = st.cl ? String(st.cl.k) : "";
  q.cn = st.cl && ui.clNorm && ui.clNorm !== "shape" ? ui.clNorm : "";
  q.cd = st.cl && ui.clD != null && String(ui.clD) !== "8" ? String(ui.clD) : "";
  q.cl = st.cl && st.clSel && st.clSel.length ? st.clSel.join(",") : "";
  return q;
}

// Decode + validate a query string's exact-view params. Everything is
// checked against the control's own ranges; anything malformed is dropped
// (a hand-edited link degrades to the default view, never to a crash).
function parseUrlView(p) {
  const out = {};
  const vm = p.get("vm");
  if (vm === "roi" || vm === "fit") out.vm = vm;
  out.rgb = p.get("rgb") === "1";
  const chs = (p.get("rgbch") || "").split(",").map(s => s.trim()).filter(Boolean);
  out.rgbch = chs.length === 3 ? chs : null;
  const ws = (p.get("rgbw") || "").split(";").map(s => s.split(",").map(parseFloat));
  out.rgbw = ws.length === 3 &&
      ws.every(w => w.length === 2 && w.every(isFinite) && w[1] > w[0])
      ? ws : null;
  const tone = p.get("tone");
  out.tone = URL_TONES.includes(tone) ? tone : null;
  const cmap = p.get("cmap");
  out.cmap = URL_CMAPS.includes(cmap) ? cmap : null;
  out.log = p.get("log") === "1";
  out.inv = p.get("inv") === "1";
  const sc = (p.get("sc") || "").split(",").map(parseFloat);
  out.sc = sc.length === 2 && sc.every(isFinite) && sc[1] > sc[0] ? sc : null;
  // the zoom scale obeys the wheel handler's 1..40 clamp
  const z = (p.get("z") || "").split(",").map(parseFloat);
  out.z = z.length === 3 && z.every(isFinite) && z[0] >= 1 && z[0] <= 40
      ? z : null;
  const poly = p.get("poly") || "";
  if (poly) {
    const pts = poly.split(";").map(s => s.split(",").map(parseFloat));
    out.poly = pts.length >= 3 &&
        pts.every(q => q.length === 2 && q.every(isFinite)) ? pts : null;
  }
  const soff = parseFloat(p.get("soff"));
  out.soff = isFinite(soff)
      ? Math.max(-12, Math.min(12, Math.round(soff * 100) / 100)) : null;
  const slp = parseFloat(p.get("slp"));
  out.slp = isFinite(slp)
      ? Math.max(-5, Math.min(5, Math.round(slp * 1000) / 1000)) : null;
  const bl = parseInt(p.get("bl"), 10);
  out.bl = isFinite(bl)
      ? Math.max(0, Math.min(64, bl)) : null;
  // shift/frac: only an explicit "0" rides (checked is the default); null
  // means "leave the control alone"
  out.shift = p.get("shift") === "0" ? false : null;
  out.frac = p.get("frac") === "0" ? false : null;
  const ck = parseInt(p.get("ck"), 10);
  if (isFinite(ck) && ck >= 2 && ck <= 12) {
    const norm = p.get("cn");
    const cd = parseInt(p.get("cd"), 10);
    // the selection: deduped, sorted, and only ids this k can have
    const sel = [...new Set((p.get("cl") || "").split(",")
        .map(v => parseInt(v, 10))
        .filter(v => isFinite(v) && v >= 0 && v < ck))].sort((a, b) => a - b);
    out.cl = { k: ck,
               norm: URL_CL_NORMS.includes(norm) ? norm : "shape",
               d: isFinite(cd) ? Math.max(0, Math.min(64, cd)) : 8,
               sel };
  }
  return out;
}

// Keep the pending view + the URL in step with the live pan/zoom: the
// wheel handler, the drag pan and the fit button all funnel through here.
function syncViewQ() {
  const v = S.view;
  urlView = (v.scale !== 1 || v.ox || v.oy)
      ? { scale: v.scale, ox: v.ox, oy: v.oy } : null;
  pushUrlState();
}

function applyUrlState(d) {
  const p = urlParams();

  // detector (only one this scan actually has - SDD, MCC frame channel
  // when the scan carries MCC frames, or the SDD composite)
  const det = p.get("det");
  if (det && ((d.detectors || []).includes(det) || det === "composite" ||
              (isMccDet(det) && d.has_mcc))) {
    S.det = det;
    if ($("detSel")) $("detSel").value = det;
  }
  // composite view (validated against the four combination views)
  const comp = p.get("comp");
  if (comp && ["sum", "normsum", "max", "normmax"].includes(comp)) {
    S.comp = comp;
    if ($("compSel")) $("compSel").value = comp;
  }
  syncCompWrap();   // the URL may have landed on the composite detector

  // F(E) source: the new nsrc= wins; old ?flux= links resolve -
  //   i0_inline            -> the scan's I0 channel (its per-scan override
  //                           included, from the info payload)
  //   bn_bpfy / pd_axuv100 -> the legacy method path (the server still
  //                           computes them; the three-mode box no longer
  //                           offers them, so shared links keep working)
  //   none / auto / absent -> the default: nothing chosen
  // An nsrc= the data cannot serve (no MCC frames, no such monitor,
  // entry gone) becomes a one-shot note instead of a silently dead
  // selection.
  const nsrc = p.get("nsrc");
  let srcApplied = false;
  if (nsrc) {
    const im = /^inline:([1-8])$/.exec(nsrc);
    const mm = /^mon:([A-Za-z0-9_]+)$/.exec(nsrc);
    const om = /^offline:(\d+)$/.exec(nsrc);
    if (im && d.has_mcc) { S.normSource = nsrc; srcApplied = true; }
    else if (mm && (d.monitors || []).includes(mm[1])) {
      S.normSource = nsrc; srcApplied = true;
    }
    else if (om && (S.offlineEntries || []).some(
        e => `offline:${e.id}` === nsrc && !e.curve_missing)) {
      S.normSource = nsrc; srcApplied = true;
    } else {
      S.urlNote = `the flux source "${nsrc}" is no longer available`;
    }
  }
  if (!srcApplied) {
    const flux = p.get("flux");
    if (flux === "i0_inline" && d.has_mcc) {
      // the old I0 method is exactly the inline I0 channel now
      S.normSource = `inline:${(d.i0_column || 0) + 1}`;
      srcApplied = true;
    } else if (flux === "bn_bpfy" || flux === "pd_axuv100") {
      S.legacyMethod = flux;
      srcApplied = true;
    } else if (flux === "none") {
      S.urlNote = "this link set the flux method to none — choose a source";
    }
    // flux=auto or absent: the default state (nothing chosen)
  }
  if (S.normSource || S.legacyMethod) {
    $("inlineSel").value =
      S.normSource && (S.normSource.startsWith("inline:") ||
                       S.normSource.startsWith("mon:")) ? S.normSource : "";
    $("offlineSel").value =
      S.normSource && S.normSource.startsWith("offline:") ? S.normSource : "";
    normBoxActive();
    syncNormButton();
  }
  if (p.get("view") === "norm" && d.kind === "stack") {
    // auto resolution is retired (phase 4): a bare ?view=norm link with no
    // usable source applies nothing - stay on raw and point at the source
    // chooser. Only an explicit nsrc=/flux= link (handled above) opens the
    // normalized view.
    if (S.normSource || S.legacyMethod) {
      S.xasNorm = true;
      $("xasViewRaw").classList.remove("on");
      $("xasViewNorm").classList.add("on");
    } else if (!S.urlNote) {
      S.urlNote = "?view=norm without a flux source — choose an In-line " +
                  "channel or an Off-line I0 to normalize";
    }
  }

  // single excitation energy (maps/surveys)
  const ev = parseFloat(p.get("ev"));
  const es = d.completed_energies || [];
  if (isFinite(ev) && es.length && ev >= es[0] && ev <= es[es.length - 1]) {
    const sl = $("evSlider");
    sl.value = ev;
    S.ev = ev;
    $("evLabel").textContent = ev.toFixed(2) + " eV";
  }

  // map ROI (applied silently: the initial loads below pick it up)
  const mroi = (p.get("mroi") || "").split(",").map(parseFloat);
  if (mroi.length === 4 && mroi.every(isFinite)) {
    S.mroi = mroi;
    $("mroiTxt").value = mroi.map(v => +v.toFixed(3)).join(",");
  }

  // Σ energy window (stacks): applied after initEvRange() in boot
  urlEroi = (p.get("eroi") || "").split(",").map(parseFloat);
  if (urlEroi.length !== 2 || !urlEroi.every(isFinite)) urlEroi = null;

  // XRF panel view (stacks only): ?xview=heatmap opens on the excitation x
  // emission heatmap instead of the summed spectrum. Off stacks the heatmap
  // has no excitation axis to serve - the link falls back to the spectrum.
  if (p.get("xview") === "heatmap" && d.kind === "stack") S.xrfView = "heatmap";

  // XRF y axis (phase E): validated; the buttons mirror it when the XRF
  // panel first draws (setYscaleButtons). Also written to localStorage so
  // the fit-config window seeds from it.
  const ys = p.get("yscale");
  if (ys === "linear" || ys === "log") {
    S.yscale = ys;
    setYscaleButtons();
    try { localStorage.setItem("sgm-yscale", ys); } catch { /* private mode */ }
  }

  // ---- exact-view params (copy-link fidelity) ----
  // Display transforms, the manual scale window, pan/zoom, the lasso and
  // the shift nudge apply here (their controls exist by now, and the fetches
  // ride later). The scale window and the view are re-applied by every grid
  // fetch (fetchGrid/fetchRgbGrid) after the auto-scale/fit reset. The map
  // mode + RGB state apply through applyUrlMapView (once boot knows which
  // controls this scan can serve); the cluster spec runs at the end of boot.
  const uv = parseUrlView(p);
  urlVm = uv.vm || null;
  urlRgb = { on: uv.rgb, ch: uv.rgbch, w: uv.rgbw, tone: uv.tone };
  if (uv.cmap && $("cmapSel")) $("cmapSel").value = uv.cmap;
  if ($("logChk")) $("logChk").checked = uv.log;
  if ($("invChk")) $("invChk").checked = uv.inv;
  urlScale = uv.sc;
  urlView = uv.z ? { scale: uv.z[0], ox: uv.z[1], oy: uv.z[2] } : null;
  if (uv.poly) {
    S.mpoly = uv.poly.map(pt => [pt[0], pt[1]]);
    S.mroi = null;                       // lasso replaces the rectangle
    if ($("mroiTxt")) $("mroiTxt").value = "";
  }
  if (uv.soff != null) setShiftOff(uv.soff);
  if (uv.slp != null) setSlip(uv.slp);
  if (uv.bl != null) setBaseline(uv.bl);
  // shift/frac overrides: uncheck before the boot's fetches read them (the
  // gating block below re-forces them off on scans that cannot serve them;
  // syncShiftNudge keeps the nudge buttons honest about the state)
  if (uv.shift === false && $("shiftChk")) $("shiftChk").checked = false;
  if (uv.frac === false && $("fracChk")) $("fracChk").checked = false;
  if (uv.shift === false || uv.frac === false) syncShiftNudge();
  urlCl = uv.cl || null;

  // right-column tab (validated again in boot once XAS availability is known)
  urlTab = p.get("tab");
  // URL state is now applied: arm pushUrlState so later changes (and the
  // boot's own follow-up rewrites) may update the address bar.
  urlArmed = true;
}

// Apply the URL's map mode + RGB composite once boot knows which controls
// this scan can serve (the gating block has hidden valFit / rgbToggle where
// they cannot work). Quiet by design: no fetch here - the boot's own
// setMode/refreshMap calls follow and read the restored state, and a
// stack's summary view is nudged to the energy view in main.js (the RGB
// map is energy-resolved, like the toggle's own flow).
function applyUrlMapView() {
  if (urlVm === "fit" && $("valFit").style.display !== "none")
    S.valueMode = "fit";
  const on = !!(urlRgb && urlRgb.on) &&
             $("rgbToggle").style.display !== "none";
  if (on) {
    if (urlRgb.ch)
      urlRgb.ch.forEach((nm, i) => { if (nm) S.rgb[RGB_CH[i]].line = nm; });
    // fit mode hides the per-channel windows (and the fetch ignores them)
    if (urlRgb.w && S.valueMode !== "fit")
      urlRgb.w.forEach((w, i) => { S.rgb[RGB_CH[i]].roi = w; });
    if (urlRgb.tone) S.rgbTone = urlRgb.tone;
  }
  if (on || S.valueMode !== "roi") {
    setRgbMode(on, true);       // quiet: UI sync only, no fetch
    syncCompWrap();
    applyXrfModeUi();
  }
}

// commit a URL-provided Σ window onto the dual slider (stacks only)
function applyUrlEroi() {
  const w = urlEroi;
  if (!w) return;
  const lo = $("evLo"), hi = $("evHi");
  const min = parseFloat(lo.min), max = parseFloat(lo.max);
  if (!(max > min)) return;
  lo.value = Math.min(Math.max(w[0], min), max);
  hi.value = Math.min(Math.max(w[1], min), max);
  const eps = (max - min) * 1e-6 + 1e-9;
  S.eroi = (lo.value <= min + eps && hi.value >= max - eps) ? null : [lo.value, hi.value];
  evRangeUpdateLabel();
}