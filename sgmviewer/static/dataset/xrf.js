"use strict";

// ---------------- line fit (NNLS) ----------------
let fitTimer = null;
let fitPollTicks = 0;       // pollFit retry budget (see pollFit)
let fitIdleTicks = 0;       // consecutive "idle" fit statuses (see pollFit)
let xrfSumSeq = 0;          // generation token for loadXrfSum fetches
const FIT_DEFAULT = ["C_Ka","N_Ka","O_Ka","Mn_La","Fe_La","Ni_La","Cu_La","Zn_La","Ca_La","Na_Ka","Mg_Ka","Al_Ka","Si_Ka","P_Ka","S_Ka","ELASTIC","BACKGROUND","NOISE","PILEUP"];
S.fitLines = [...FIT_DEFAULT];          // user's selected lines/features (editable)
S.fitLinesApplied = [...FIT_DEFAULT];   // selection requested for the current/last run
S.fitLinesFitted = [...FIT_DEFAULT];    // selection the last completed fit result corresponds to
S.fitLinesCatalog = null;                // {lines, default, order}
S.fitLinesGuess = null;                  // initial per-dataset element guess (4-detector coincidence)
S.fitUserTouched = false;                // user edited the selection: stop auto-seeding from the guess
S.fitStale = false;

function fitLinesParam(lines) {
  const arr = (lines && lines.length ? lines : (S.fitLinesFitted.length ? S.fitLinesFitted : S.fitLinesApplied));
  return arr && arr.length ? `&lines=${encodeURIComponent(arr.join(","))}` : "";
}
function fitQuery(lines, det) {
  // stacks: no energy slider in the map window - the fit covers the whole
  // Σ excitation window and the backend fans it out to per-(det, ev) jobs
  // feeding the shared per-energy fit cache
  const evq = (S.info && S.info.kind === "stack") ? stackEroiQ()
            : (S.ev != null ? `&ev=${S.ev}` : "");
  return `det=${det || specDet()}${evq}${fitLinesParam(lines)}`;
}
// The XRF spectrum follows the excitation window: a stack in summary mode
// integrates S.eroi (all energies at full range); the single-eV slider only
// drives the spectrum in energy-resolved modes.
function spectrumEvQ() {
  if (S.info && S.info.kind === "stack" && S.mode === "summary") return "";
  return (S.info && S.info.kind === "stack" && S.ev != null) ? `&ev=${S.ev}` : "";
}
function fitIsValid() {
  return S.fitState === "done" && !S.fitStale && sameLines(S.fitLines, S.fitLinesFitted);
}
function setFitButtonState() {
  const b = $("runFitBtn");
  const running = S.fitState === "running";
  const valid = fitIsValid();
  // orange when not valid (including while running/stale); green when valid.
  // Only the run-fit button carries these colours - the big FIT mode button
  // stays neutral (the mode buttons never claim a fit state).
  const invalid = !valid;
  if (b) {
    b.style.background = invalid ? "#b36a00" : "#1f7a4a";
    b.style.color = "#fff";
    b.style.borderColor = invalid ? "#f0a33a" : "#57d68d";
    b.textContent = running ? "fitting…"
      : (invalid && S.fitEverRun ? "run fit (stale)" : "run fit");
  }
  const note = $("fitSelNote");
  if (note) note.textContent = invalid
    ? (S.fitEverRun ? "selection changed — fit is stale" : "no fit yet — run fit to overlay components")
    : `${(S.fitLinesFitted||[]).length} items in fit`;
}
function markFitStale(stale=true) {
  S.fitStale = stale;
  setFitButtonState();
  renderFitSelChip();   // the chip carries the "changed" suffix
}
function sameLines(a,b) {
  if (!a || !b || a.length !== b.length) return false;
  for (let i=0;i<a.length;i++) if (a[i]!==b[i]) return false;
  return true;
}

// ---- y-scale helpers (phase E: log default | linear) ----
// The three spectrum plots (single fit view, data-only view, four-SDD view)
// share these, so the log/linear toggle lands everywhere at once.
// log (default): sub-count channels are nulled - plotly would otherwise
// autorange to the ~1e-30 component tails and squash all the peaks.
// linear: raw counts (the toggle is shared with the fit-config window and
// remembered in the URL, ?yscale=linear).
function xrfYVals(arr) {
  if (S.yscale === "linear") return arr;
  return arr.map(v => (v > 0.5 ? v : null));
}
// Main-spectrum y axis following the data extent (lowest populated channel
// to ~2.5x the tallest peak). ``extra`` merges domain/title overrides (the
// fit view reserves a residual strip below the main panel).
function xrfMainYAxis(d, extra) {
  const pos = d.data.filter(v => v > 0.5);
  let axis;
  if (S.yscale === "linear") {
    const hi = pos.length ? Math.max(...pos) : 1;
    axis = { title: { text: "counts (sum over pixels)" }, type: "linear",
             range: [0, hi * 1.15], gridcolor: "#2a3450", zeroline: false };
  } else {
    const yLo = pos.length ? Math.log10(Math.max(Math.min(...pos), 0.5) * 0.7) : -3;
    const yHi = pos.length ? Math.log10(Math.max(...pos) * 2.5) : 3;
    axis = { title: { text: "counts (sum over pixels, log)" }, type: "log",
             range: [yLo, yHi], gridcolor: "#2a3450", zeroline: false };
  }
  return Object.assign(axis, extra || {});
}
function startFit() {
  S.fitEverRun = true;
  S.fitLinesApplied = [...S.fitLines];
  S.fitStale = false;
  S.fitState = "running";
  fitPollTicks = 0;
  fitIdleTicks = 0;
  setFitButtonState();
  pendingOn("fit", "fitting XRF spectra…");
  // With the four-SDD view open, fit all four SDDs at once: the backend
  // fans det="composite" out to every SDD, so the four plots re-fit in
  // parallel instead of one after another. Otherwise fit the selected one
  // (S.det may itself be "composite": the composite fit map combines the
  // per-detector amplitudes).
  const det = S.sdd4 ? "composite" : S.det;
  fetch(`/api/dataset/${SCAN_ID}/fit?${fitQuery(S.fitLinesApplied, det)}`, { method: "POST" }).catch(() => {});
  pollFit();
}
function pollFit() {
  clearTimeout(fitTimer);
  const det = S.sdd4 ? "composite" : S.det;
  fetch(`/api/dataset/${SCAN_ID}/fitstatus?${fitQuery(S.fitLinesApplied, det)}`)
    .then(r => r.json()).then(st => {
      fitPollTicks++;
      S.fitState = st.state;
      // per-detector progress: the composite status reports every SDD, so
      // "fitting… 2/4" tells how many of the four fits have landed
      const per = st.detectors || null;
      const vals = per ? Object.values(per) : [st];
      const n = vals.length;
      const doneN = vals.filter(p => p.state === "done").length;
      const errN = vals.filter(p => p.state === "error").length;
      // "idle" can mean the status landed before the POST /fit registered
      // (two independent fetches): keep polling briefly in that case, so a
      // race does not kill the poller while the fits run. But a *persistent*
      // idle means nobody is fitting this key at all (POST lost, server
      // restarted, or the selection was swapped underneath the poller):
      // stop after a few tries instead of spinning for the whole 400-tick
      // budget - the run-fit button stays clickable to retry.
      fitIdleTicks = st.state === "idle" ? fitIdleTicks + 1 : 0;
      const pending = st.state === "running" ||
                      (st.state === "idle" && fitIdleTicks <= 5);
      $("fitState").textContent =
        pending ? (n > 1 ? `fitting… ${doneN}/${n}` : "fitting…") :
        st.state === "done" ? (errN ? `fit ready · ${errN} failed` : "fit ready") :
        st.state === "error" ? "fit failed" : "";
      // with four detectors fitting in parallel, show each plot as soon as
      // its own fit is ready instead of waiting for the slowest one
      if (S.sdd4 && pending) loadSdd4Fits();
      if (pending && fitPollTicks < 400) {
        setFitButtonState(); fitTimer = setTimeout(pollFit, 1500);
      } else {
        pendingOff("fit");       // done, failed, or the poller gave up
        if (st.state === "done") {
          S.fitLinesFitted = [...S.fitLinesApplied];
          markFitStale(!sameLines(S.fitLines, S.fitLinesFitted));
          if (S.valueMode === "fit") refreshMap();
          refreshFitSpectrum();
        } else {
          setFitButtonState();
        }
      }
    })
    .catch(() => { fitTimer = setTimeout(pollFit, 3000); });
}
// ---- the three big mode buttons (ROI | FIT | RGB): exclusive ----
// Exactly one button is "on" at any time. FIT mode is valueMode "fit" with
// no RGB overlay; RGB is an overlay display whose channel source follows
// the value mode it was entered from (fit components when entered from
// FIT, catalog lines + windows when entered from ROI).
function fitMode() { return S.valueMode === "fit" && !S.rgbMode; }
function xrfModeButtons() {
  $("valRoi").classList.toggle("on", S.valueMode === "roi" && !S.rgbMode);
  $("valFit").classList.toggle("on", fitMode());
  $("rgbToggle").classList.toggle("on", !!S.rgbMode);
}
// Fit furniture (fit toolbar, fit status, guess/peak notes, component row)
// is visible in FIT mode only; the XRF ROI window belongs to ROI and RGB
// modes (the fit map integrates no emission window). The ROI window stays
// visible in heatmap view too - the heatmap draws the same window as a band
// on its emission axis (heatRoiShapes), so the two views agree - while the
// other spectrum-only furniture (fit status, guess/peak notes) hides;
// applyXrfViewUi routes the plot area.
function applyXrfModeUi() {
  const fit = fitMode();
  const heat = xrfHeatActive();
  const show = (id, on, disp) => {
    const el = $(id); if (el) el.style.display = on ? (disp || "") : "none";
  };
  show("fitControls", fit, "inline-flex");
  show("fitState", fit && !heat);
  show("xroiWrap", !fit, "inline-flex");
  show("guessNote", fit && !heat);
  show("peakNote", fit && !heat);
  show("compRow", fit);
  applyXrfViewUi();
  xrfModeButtons();
}

// One ROI|fit selector for the whole page (map toolbar): drives the map
// values, the XAS panel and the XRF spectrum highlight together.
function setViz(mode) {
  S.valueMode = mode;
  syncCompWrap();
  applyXrfModeUi();
  if (S.rgbMode) renderRgbSelects();   // ROI windows <-> fit components
  redrawXrf();   // ROI box / peak highlight
  // The fit map is energy-resolved; the stack's summary view integrates
  // over all energies and has no fit counterpart. Entering fit from the
  // summary view moves to the energy view; going back to ROI restores the
  // summary view (unless the user picked a view manually in between).
  // The RGB composite is energy-resolved as well, so it stays on the
  // energy view in both directions.
  if (S.info && S.info.kind === "stack") {
    if (mode === "fit" && S.mode === "summary") {
      S.vizAutoView = true;
      setMode("energy");                       // refreshes map with fit params
    } else if (mode === "roi" && S.vizAutoView && S.mode === "energy" && !S.rgbMode) {
      S.vizAutoView = false;
      setMode("summary");
    } else {
      refreshMap();
    }
  } else {
    refreshMap();
  }
  loadXas();                                   // no-op off stacks
  if (mode === "fit" && S.fitState !== "done") pollFit();
  pushUrlState();            // the value mode is shareable (?vm=)
}
function updateXasHeader() {
  // describe the payload on screen: S.xasFit is non-null exactly when the
  // plot holds a fit-intensity curve (the ROI branch of loadXas clears it)
  $("xasModeTxt").textContent =
    (S.xasFit ? `${compLabel(S.xasFit.line)} fit intensity`
              : (S.xasNorm ? "normalized XAS" : "ROI sum")) +
    (S.ipfy && !S.xasFit ? " · IPFY (1/x)" : "");
}
$("valRoi").addEventListener("click", () => {
  if (S.rgbMode) setRgbMode(false, true);   // exclusive: leave RGB quietly
  setViz("roi");
});
$("valFit").addEventListener("click", () => {
  if (S.rgbMode) setRgbMode(false, true);
  setViz("fit");
});

// ---------------- RGB composite map ----------------
// ``quiet`` skips the refresh: the caller (a mode-button switch) drives the
// refresh itself right after.
function setRgbMode(on, quiet) {
  S.rgbMode = on;
  $("rgbRow").style.display = on ? "" : "none";
  applyXrfModeUi();               // exclusive buttons + fit furniture
  if (on) renderRgbSelects();
  pushUrlState();                 // the RGB state is shareable (?rgb=…)
  if (quiet) return;
  // the composite element map is energy-resolved (like the fit map): leave
  // the stack's all-energy summary view for a single excitation
  if (on && S.info && S.info.kind === "stack" && S.mode === "summary") {
    S.vizAutoView = true;
    setMode("energy");                    // refreshes the map with RGB params
  } else {
    refreshMap();
  }
  redrawXrf();                            // channel boxes / peak highlight
}
$("rgbToggle").addEventListener("click", () => setRgbMode(!S.rgbMode));

function rgbOptions() {
  // fit mode: the components the completed fit resolved; ROI mode: every
  // calibrated emission line in the catalog
  if (S.valueMode === "fit" && S.xrfData && S.xrfData.lines) {
    return [...fitGroups(S.xrfData).keys()];
  }
  const cat = S.fitLinesCatalog;
  if (cat && cat.lines) return Object.keys(cat.lines);
  return FIT_DEFAULT.filter(x => !isFeatureId(x));
}
function renderRgbSelects() {
  const opts = rgbOptions();
  const fit = S.valueMode === "fit";
  for (const c of RGB_CH) {
    const up = c.toUpperCase();
    const sel = $("rgb" + up);
    if (!sel) continue;
    if (opts.length && !opts.includes(S.rgb[c].line)) S.rgb[c].line = opts[0];
    if (!fit) applyRgbGuess(c);  // name the line the current window sits on
    sel.innerHTML = opts.map(n =>
      `<option value="${n}">${n.replace("_", " ")}</option>`).join("");
    if (opts.length) sel.value = S.rgb[c].line;
    setRgbRoiInputs(c);
  }
  document.querySelectorAll(".rgbRoiWrap").forEach(el => {
    el.style.display = fit ? "none" : "";
  });
  const note = $("rgbNote");
  if (note) note.textContent = fit
    ? "fit components — per-pixel NNLS amplitudes"
    : "ROI windows — drag the coloured boxes on the spectrum";
}
let rgbTimer = null;
function rgbMapDebounced() {
  clearTimeout(rgbTimer);
  rgbTimer = setTimeout(refreshMap, 250);
}
for (const c of RGB_CH) {
  const up = c.toUpperCase();
  $("rgb" + up).addEventListener("change", () => {
    S.rgb[c].line = $("rgb" + up).value;
    if (S.valueMode !== "fit") {
      // new element: default its window to the line energy ± 50 eV
      S.rgb[c].roi = defaultRgbRoi(S.rgb[c].line);
      setRgbRoiInputs(c);
    }
    redrawXrf();
    rgbMapDebounced();
    pushUrlState();            // channels/windows are shareable (?rgbch=…)
  });
  for (const suf of ["Lo", "Hi"]) {
    $("rgb" + up + suf).addEventListener("change", () => {
      const lo = parseFloat($("rgb" + up + "Lo").value);
      const hi = parseFloat($("rgb" + up + "Hi").value);
      if (isFinite(lo) && isFinite(hi) && hi > lo) {
        S.rgb[c].roi = [lo, hi];
        applyRgbGuess(c);       // name the line the window moved onto
        redrawXrf();
        rgbMapDebounced();
        pushUrlState();         // the window is shareable (?rgbw=)
      }
    });
  }
}
$("rgbTone").addEventListener("change", () => {
  S.rgbTone = $("rgbTone").value;
  renderMap();
  pushUrlState();               // the tone curve is shareable (?tone=)
});
$("rgbApply").addEventListener("click", () => {
  renderRgbSelects();
  redrawXrf();
  refreshMap();
});
// clicking a channel swatch makes it the active one: the spectrum-box drag
// and the arrow-key nudge then act on that channel's window
document.querySelectorAll("[data-rgbch]").forEach(el => {
  el.addEventListener("click", () => {
    S.rgbActive = el.dataset.rgbch;
    redrawXrf();
  });
});

// ---- fit element picker (periodic-table-ish grid of available lines) ----
const FIT_FEATURES = [
  { id: "ELASTIC", label: "Elastic scatter", title: "Elastic scatter peaks at excitation harmonics" },
  { id: "BACKGROUND", label: "Background", title: "Smooth non-negative background" },
  { id: "NOISE", label: "Noise", title: "Low-channel noise / pile-up continuum model" },
  { id: "PILEUP", label: "Pile-up", title: "Pulse pile-up peaks (sum peaks)" },
];

async function loadFitLinesCatalog() {
  if (S.fitLinesCatalog) return S.fitLinesCatalog;
  try {
    S.fitLinesCatalog = await api("/api/fit_lines");
  } catch (e) {
    S.fitLinesCatalog = { lines: {}, default: [...FIT_DEFAULT], order: [...FIT_DEFAULT] };
  }
  return S.fitLinesCatalog;
}

// ---- initial element guess (per dataset) ----
// A sample can be anything, so the fit selection is seeded per dataset from a
// cross-detector analysis of its spectra (/element_guess): every SDD's
// pixel-summed spectrum is fitted with the full line library and a line is
// kept only when several detectors agree - element lines appear at the same
// energy in all four detectors, scatter/pile-up artifacts do not. The server
// default line set is the fallback.
function defaultFitConfig(cat) {
  cat = cat || S.fitLinesCatalog;
  if (!cat || !cat.default || !cat.default.length) return null;
  const order = cat.order || Object.keys(cat.lines || {});
  const def = new Set(cat.default);
  const feats = (cat.features || ["ELASTIC", "BACKGROUND", "NOISE"]).filter(x => def.has(x));
  return [...order.filter(x => def.has(x)), ...feats];
}
function guessFitConfig(g) {
  const cat = S.fitLinesCatalog;
  if (!cat || !cat.order || !g.lines || !g.lines.length) return null;
  const guessed = new Set(g.lines.map(r => r.line));
  // keep the standard model features alongside the guessed element lines;
  // PILEUP matters: sum peaks (~1050 eV PU_OO, ~E+525 PUE1_O ...) are common
  // and unmodelled they get mis-attributed to Na_Ka/Mg_Ka or left as
  // unexplained humps
  return [...cat.order.filter(x => guessed.has(x)), "ELASTIC", "BACKGROUND", "NOISE", "PILEUP"];
}
function applyFitSelection(cfg) {
  if (!cfg) return;
  S.fitLines = [...cfg];
  S.fitLinesApplied = [...cfg];
  // fitLinesFitted describes the last *completed* fit: a swapped selection
  // must not claim to be fitted - mark the mismatch instead, so the button
  // and the spectrum view stay honest until a fit runs for the new lines.
  S.fitStale = !sameLines(S.fitLines, S.fitLinesFitted);
  setFitButtonState();
  renderFitSelChip();
  persistFitSelection();
  redrawXrf();
}
function renderGuessNote() {
  const el = $("guessNote"); if (!el) return;
  const g = S.fitLinesGuess;
  if (!g) { el.textContent = ""; el.title = ""; return; }
  if (!g.lines || !g.lines.length) {
    el.textContent = "initial element guess found no lines — using the default fit configuration";
    el.title = "";
    return;
  }
  const nd = (g.detectors || []).length;
  el.textContent = `initial guess (${nd}-detector coincidence` +
    `${g.n_energies > 1 ? `, ${g.n_energies} energies` : ""}): ` +
    g.lines.map(r => r.line.replace("_", " ")).join(", ") +
    " — adjust in Fit Configuration";
  el.title = "each line was fitted in every SDD's pixel-summed spectrum with the full line library; " +
    `a line is kept when at least ${g.min_detectors} detectors see it at ≥${g.z_min}σ` +
    `${g.min_energies > 1 ? ` at at least ${g.min_energies} energies` : ""}. ` +
    "Element lines appear at the same energy in all four detectors; elastic / pile-up / background artifacts do not.";
}
async function applyElementGuess() {
  const el = $("guessNote");
  if (el) { el.textContent = "analysing all detectors for an initial element guess…"; el.title = ""; }
  let g = null;
  try { g = await api(`/api/dataset/${SCAN_ID}/element_guess`); } catch (e) {
    if (el && !S.fitLinesGuess) el.textContent = "";
    return;
  }
  S.fitLinesGuess = g;
  renderGuessNote();
  // seed the selection only while the user has not touched it, and never
  // over a saved per-scan fit configuration (phase E): the user saved that
  // explicitly, so the guess must not clobber it
  if (!g || !g.lines || !g.lines.length || S.fitUserTouched || S.fitCfgName) return;
  const cfg = guessFitConfig(g);
  if (!cfg || sameLines(S.fitLines, cfg)) return;
  // A fit may already be running (or done) against the previous selection:
  // boot normally waits for this guess before starting the fit, but a slow
  // guess (> the bounded wait) lands mid-fit. Restart so the poller tracks
  // the key that is actually being fitted instead of an idle one forever.
  const refit = S.fitState === "running" || S.fitState === "done";
  applyFitSelection(cfg);
  if (refit) startFit();
}

// ---- per-peak element assignment (phase C) ----
// /peaks runs the peak-search engine (sgmcore.xrf_peaks) on one detector's
// pixel-summed spectrum: every significant peak is assigned to an element
// line, to elastic/Compton scatter, or listed as unassigned - nothing is
// silently dropped. The spectrum markers show which peak is which element and
// highlight the unassigned ones; the note summarises the counts.
let peakReportKey = null;
async function loadPeakReport() {
  const det = specDet();
  if (!det) return;
  const evQ = spectrumEvQ();
  const key = det + "|" + evQ;
  if (key === peakReportKey && S.peakReport) { renderPeakNote(); return; }
  let r = null;
  try {
    r = await api(`/api/dataset/${SCAN_ID}/peaks?det=${encodeURIComponent(det)}${evQ}`);
  } catch (e) {
    return;   // uncalibrated detector / no spectrum: stay quiet
  }
  S.peakReport = r;
  peakReportKey = key;
  renderPeakNote();
  redrawXrf();
}
function renderPeakNote() {
  const el = $("peakNote"); if (!el) return;
  const r = S.peakReport;
  if (!r || !r.peaks) { el.textContent = ""; el.title = ""; return; }
  const nLine = r.peaks.filter(p => p.role === "line").length;
  const nScat = r.peaks.filter(p => p.role === "scatter").length;
  const un = r.unassigned || [];
  const els = (r.elements || []).map(e => e.element).join(", ");
  const evTxt = r.excitation != null ? `, ${fmtEv(r.excitation)} eV` : "";
  el.textContent =
    `peaks (${r.detector}${evTxt}): ${nLine} element` + (els ? ` · ${els}` : "") +
    ` · ${nScat} scatter · ${un.length} unassigned` +
    (un.length ? ` — ${un.map(p => fmtEv(p.energy) + " eV").join(", ")}` : "");
  el.title = "every significant peak of this detector's summed spectrum is assigned " +
    "to an element line, to elastic/Compton scatter, or listed as unassigned; " +
    "unassigned peaks are not explained by any modelled line.";
}
function isFeatureId(nm) { return FIT_FEATURES.some(f => f.id === nm); }
// ---- fit-configuration window (phase E) ----
// The periodic table, trial fit, start intensities and saved configurations
// live in /static/fitconfig.html (opened with window.open); this page keeps
// the selection summary chip + run fit. The two windows sync over one
// BroadcastChannel ("sgm-fitconfig"): every message carries its source
// ("popup" | "main") and the receiver applies but never rebroadcasts, so a
// message can never loop between the two. The pop-up seeds the current
// selection / y scale from localStorage (written here on every change), so
// opening it never clobbers what this page shows.
const fitBC = ("BroadcastChannel" in window)
  ? new BroadcastChannel("sgm-fitconfig") : null;

function fitSelStoreKey() { return "sgm-fitcfg-sel-" + SCAN_ID; }

// Persist the current selection so the pop-up can seed from it (and so it
// survives a reload of either window). Best-effort: private mode / quota.
function persistFitSelection() {
  try {
    localStorage.setItem(fitSelStoreKey(), JSON.stringify({
      lines: S.fitLines.filter(x => !isFeatureId(x)),
      features: S.fitLines.filter(isFeatureId),
    }));
  } catch { /* private mode / quota: seeding is best-effort */ }
}

// {lines, features} (BroadcastChannel message vocabulary) -> S.fitLines
// vocabulary: catalog order for the element lines, then the features in
// FIT_FEATURES order. Unknown names are dropped, never silently kept.
function selectionFromMsg(m) {
  const cat = S.fitLinesCatalog;
  if (!cat || !m || !Array.isArray(m.lines)) return null;
  const order = cat.order || Object.keys(cat.lines || {});
  const lines = new Set(m.lines);
  const feats = (Array.isArray(m.features) ? m.features : [])
    .filter(f => FIT_FEATURES.some(x => x.id === f));
  return [...order.filter(x => lines.has(x)), ...feats];
}

// A saved per-scan fit configuration -> S.fitLines vocabulary (same shape as
// selectionFromMsg; the library can shrink, unknown lines are dropped).
function savedFitSelection(cfg, cat) {
  if (!cfg || !cat) return null;
  return selectionFromMsg({ lines: cfg.elements || [],
                            features: cfg.features || [] });
}

if (fitBC) fitBC.onmessage = (ev) => {
  const m = ev.data;
  // never react to our own broadcasts, and never to another scan's window
  if (!m || m.src === "main" || String(m.scan) !== String(SCAN_ID)) return;
  if (m.type === "selection") {
    const cfg = selectionFromMsg(m);
    if (!cfg) return;
    // the user edited the selection in the pop-up: it is theirs now, and it
    // no longer matches any saved configuration by name
    S.fitUserTouched = true;
    S.fitCfgName = null;
    applyFitSelection(cfg);
    renderGuessNote();
  } else if (m.type === "yscale") {
    setYscale(m.yscale, false);          // applied, never rebroadcast
  } else if (m.type === "saved") {
    S.fitCfgName = m.name || S.fitCfgName;
    renderFitSelChip();
    renderGuessNote();
    (window.toast || (() => {}))(`fit configuration "${m.name}" saved`, "success");
  } else if (m.type === "deleted") {
    // the pop-up deleted a config: drop the name from the chip when it was
    // the one shown (the selection itself stays - it is the user's now)
    if (S.fitCfgName === m.name) { S.fitCfgName = null; renderFitSelChip(); }
  }
};

function openFitCfgWindow() {
  const q = new URLSearchParams({ scan: String(SCAN_ID) });
  const det = specDet();
  if (det) q.set("det", det);
  // the excitation energy the spectrum panel shows (stacks: the slider's
  // energy in energy-resolved modes; the summary view sums all energies)
  if (S.info && S.info.kind === "stack" && S.mode !== "summary" && S.ev != null)
    q.set("ev", String(S.ev));
  window.open("/static/fitconfig.html?" + q.toString(), "sgmFitConfig",
              "width=1300,height=900,menubar=no,toolbar=no");
}
$("cfgFitBtn").addEventListener("click", openFitCfgWindow);

function renderFitSelChip() {
  const el = $("fitSelChip");
  if (!el) return;
  const lines = S.fitLines.filter(x => !isFeatureId(x));
  const feats = S.fitLines.filter(isFeatureId);
  el.textContent = `${lines.length} lines · ${feats.length} features` +
    (S.fitCfgName ? ` · "${S.fitCfgName}"` : "") +
    (S.fitStale ? " · changed" : "");
  el.title = "current fit selection: " + (S.fitLines.join(", ") || "(empty)") +
    "\nedit it in the fit-configuration window (Configure fit…)";
}

// ---- y axis: log (default) | linear ----
// Shared with the fit-configuration window (BroadcastChannel) and remembered
// in the URL (?yscale=linear). The three spectrum plots build their y axis
// through xrfYVals / xrfMainYAxis so the toggle lands everywhere at once.
function setYscaleButtons() {
  const a = $("yscaleLog"), b = $("yscaleLin");
  if (a) a.classList.toggle("on", S.yscale !== "linear");
  if (b) b.classList.toggle("on", S.yscale === "linear");
}
function setYscale(mode, broadcast = true) {
  S.yscale = mode === "linear" ? "linear" : "log";
  setYscaleButtons();
  try { localStorage.setItem("sgm-yscale", S.yscale); } catch { /* private mode */ }
  pushUrlState();
  redrawXrf();
  // the calibration tab's four-detector overlay (caltab.js, loaded later)
  // follows the same setting - re-render it wherever the toggle lives
  if (typeof refreshCalOverlay === "function") refreshCalOverlay();
  if (broadcast && fitBC)
    fitBC.postMessage({ src: "main", scan: SCAN_ID,
                        type: "yscale", yscale: S.yscale });
}
$("yscaleLog").addEventListener("click", () => setYscale("log"));
$("yscaleLin").addEventListener("click", () => setYscale("linear"));
setYscaleButtons();
applyXrfModeUi();          // initial mode furniture (default: ROI mode)
$("runFitBtn").addEventListener("click", () => {
  if (!S.fitLines.length) { busy("select at least one element/feature to fit", true); return; }
  S.fitUserTouched = true;
  // invalidate current fitted display so we don't show old result as current
  S.xrfFitted = false;
  startFit();
});

// ---- XRF spectrum with the fit model and individual peaks overlaid ----
const COMP_COLORS = ["#e37a7a", "#67d3a5", "#4fa3e3", "#e3d34f", "#9a67d3",
                     "#e3a56a", "#6ab7e3", "#d3679a", "#7ae3b8", "#b8d367",
                     "#e3b84f", "#8f9fe3"];
const PU_COLOR = "#e39ab5";
const ELASTIC_COLOR = "#c9d4ea";
const BG_COLOR = "#8a8f9c", NOISE_COLOR = "#6b7280";
function fmtK(v) {
  if (v >= 1e6) return (v / 1e6).toFixed(2) + "M";
  if (v >= 1e3) return (v / 1e3).toFixed(1) + "k";
  return String(Math.round(v));
}
function compLabel(n) {
  if (n === "pileup") return "pile-up";
  return n.replace(/_/g, " ");
}
// ---- RGB composite map helpers (RGB_CH / RGB_COLORS are declared with the
// page state near the top: they are used by top-level listener setup) ----
function hexToRgba(hex, a) {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
}
function rgbLineEnergy(line) {
  const cat = S.fitLinesCatalog;
  const meta = cat && cat.lines && cat.lines[line];
  return meta ? meta.energy : null;
}
function defaultRgbRoi(line) {
  const e = rgbLineEnergy(line);
  return e != null ? [e - 50, e + 50] : null;
}
function rgbChannelRoi(ch) {
  // explicit window if set, else the line's default ±50 eV
  return S.rgb[ch].roi || defaultRgbRoi(S.rgb[ch].line);
}
function setRgbRoiInputs(ch) {
  const up = ch.toUpperCase();
  // show the effective window (explicit, else the line's default ±50 eV)
  const roi = S.rgb[ch].roi || defaultRgbRoi(S.rgb[ch].line);
  if (!roi) return;
  const loIn = $("rgb" + up + "Lo"), hiIn = $("rgb" + up + "Hi");
  if (loIn) loIn.value = +roi[0].toFixed(1);
  if (hiIn) hiIn.value = +roi[1].toFixed(1);
}
// Guess the emission line a channel's ROI window is centred on: the
// catalog line whose energy falls inside the effective window and lies
// closest to the window centre. Windows usually straddle one peak; when
// they also catch a neighbour (a V_Ka window picking up Ti_Kb, say) the
// centre distance decides. No line inside the window -> null: keep the
// current line rather than guess at nothing.
function guessRgbLine(ch) {
  const roi = rgbChannelRoi(ch);
  const cat = S.fitLinesCatalog;
  if (!roi || !cat || !cat.lines) return null;
  const mid = (roi[0] + roi[1]) / 2;
  let best = null, bestD = Infinity;
  for (const name of Object.keys(cat.lines)) {
    const e = cat.lines[name] && cat.lines[name].energy;
    if (e == null || e < roi[0] || e > roi[1]) continue;
    const d = Math.abs(e - mid);
    if (d < bestD) { bestD = d; best = name; }
  }
  return best;
}
// Apply the guess to one channel: S.rgb[c].line and the select follow the
// window; the user's ROI window is preserved (they drew it - the guess
// only names it). Called on ROI changes (Lo/Hi inputs, arrow-key nudge,
// drag end) and when the RGB selects render - never from the line select
// itself (there the user names the line and the window re-centres on it,
// so a guess would only agree).
function applyRgbGuess(ch) {
  if (S.valueMode === "fit") return false;
  const guess = guessRgbLine(ch);
  if (!guess || guess === S.rgb[ch].line) return false;
  S.rgb[ch].line = guess;
  const sel = $("rgb" + ch.toUpperCase());
  if (sel) sel.value = guess;
  return true;
}
// Group design-matrix columns exactly like the server's map components:
// element lines individually; elastic* -> "elastic"; PU_*/PUE* -> "pileup";
// bg* -> "background"; noise* -> "noise". Design order preserved.
function fitGroups(d) {
  const out = new Map();
  let elIdx = 0;
  for (const n of d.lines) {
    const amp = d.amps[n] || 0;
    if (amp <= 0) continue;
    const c = d.components[n];
    let id, label, color;
    if (/^bg/.test(n)) { id = "background"; label = "background"; color = BG_COLOR; }
    else if (/^noise/.test(n)) { id = "noise"; label = "noise"; color = NOISE_COLOR; }
    else if (/^(PU_|PUE)/.test(n)) { id = "pileup"; label = "pile-up"; color = PU_COLOR; }
    else if (/^elastic/.test(n)) { id = "elastic"; label = "elastic"; color = ELASTIC_COLOR; }
    else { id = n; label = n.replace("_", " ");
           color = COMP_COLORS[elIdx++ % COMP_COLORS.length]; }
    let g = out.get(id);
    if (!g) out.set(id, g = { label, color, curve: c.slice(), amp: 0 });
    else for (let i = 0; i < c.length; i++) g.curve[i] += c[i];
    g.amp += amp;
  }
  return out;
}
function refreshFitSpectrum() {
  if (S.sdd4) loadSdd4Fits();   // keep the four-detector fits in sync
  fetch(`/api/dataset/${SCAN_ID}/fitspectrum?det=${specDet()}${spectrumEvQ()}${fitLinesParam(S.fitLinesApplied)}${regionQ()}${eroiQ()}${clQ()}`)
    .then(r => { if (!r.ok) throw new Error("not ready"); return r.json(); })
    .then(d => {
      S.xrfData = d;
      S.xrfFitted = true;             // the fit result is the freshest spectrum
      revealXrfPanel();
      // FIT mode draws the fit view; ROI/RGB keep the raw spectrum on screen
      if (fitMode()) drawXrfSpectrum(d);
      else redrawXrf();
    })
    .catch(() => {});            // fit not ready yet; pollFit will retry
}
function guessLineCurves(d, lineNames) {
  // Rough preview shapes for selected lines/features not yet fitted.
  // Element lines: Gaussian at known energy. Features: simple heuristic shapes.
  const lines = (S.fitLinesCatalog && S.fitLinesCatalog.lines) || {};
  const e = d.energy || [];
  const ydata = (d.data || []).map(v => (isFinite(v) && v>0 ? v : 0));
  if (!e.length) return [];
  const n = e.length;
  let gain = 10;
  if (n > 10) gain = Math.abs(e[n-1]-e[0]) / Math.max(1, n-1);
  const sigma = Math.max(gain*1.5, 12);
  const maxY = Math.max(...ydata, 1);
  const ampGuess = maxY * 0.15;
  const out = [];
  for (const nm of (lineNames||[])) {
    if (nm === "BACKGROUND") {
      // smooth low background guess
      const base = Math.max(1, maxY * 0.02);
      out.push({ name: "background (guess)", x: e, y: e.map(() => base), color: "#b0b8c8" });
      continue;
    }
    if (nm === "NOISE") {
      // low-energy decaying noise guess
      const e0 = e[0];
      out.push({ name: "noise (guess)", x: e, y: e.map(x => Math.max(1, maxY*0.2*Math.exp(-Math.max(0,x-e0)/120))), color: "#8fd3a8" });
      continue;
    }
    if (nm === "ELASTIC") {
      // elastic scatter is AT the excitation energy: the slider value on a
      // stack, info.excitation on a map/survey. The energy axis runs well
      // past the excitation energy (harmonic / pile-up coverage), so never
      // fall back to the axis end - that put the guess near 2200 eV.
      const mu = (S.ev != null && isFinite(S.ev)) ? S.ev
               : (S.info && isFinite(S.info.excitation)) ? S.info.excitation
               : null;
      if (mu == null) continue;
      if (mu < e[0]-50 || mu > e[n-1]+200) continue;
      out.push({ name: "elastic (guess)", x: e, y: e.map(x => ampGuess*1.2*Math.exp(-0.5*Math.pow((x-mu)/sigma,2))), color: "#ffd37a" });
      continue;
    }
    if (nm === "PILEUP") {
      // simple pileup guess: small bump at 2*O Ka / high energy region as placeholder
      const mu = 1050;
      if (mu < e[0]-50 || mu > e[n-1]+50) continue;
      out.push({ name: "pile-up (guess)", x: e, y: e.map(x => ampGuess*0.4*Math.exp(-0.5*Math.pow((x-mu)/(sigma*1.5),2))), color: "#e39ab5" });
      continue;
    }
    const meta = lines[nm];
    if (!meta) continue;
    const mu = meta.energy;
    if (mu < e[0]-50 || mu > e[n-1]+50) continue;
    const y = e.map(x => ampGuess * Math.exp(-0.5*Math.pow((x-mu)/sigma,2)));
    out.push({ name: nm.replace('_',' ') + ' (guess)', x: e, y, color: '#caa6ff' });
  }
  return out;
}

// Raw pixel-summed XRF spectrum, NO fit: the 'data (sum)' curve on its own.
// Fetched the moment a map opens (and on detector change) so the spectrum is
// visible by default instead of only after a fit runs; refreshFitSpectrum
// overlays the component/fit view once the NNLS fit is ready. The ROI box is
// fully interactive here too (drag + arrow keys), so the emission window can
// be set before any fit exists.
function loadXrfSum() {
  if (xrfHeatActive()) { loadXrfHeat(); return; }  // heatmap view: its own fetch
  if (S.sdd4) loadSdd4();     // keep the four-detector view in sync
  loadPeakReport();           // per-peak element assignment for this detector
  const my = ++xrfSumSeq;
  pendingOn("xrf", "updating XRF spectrum…");
  fetch(`/api/dataset/${SCAN_ID}/xrftot?det=${specDet()}${spectrumEvQ()}${fitLinesParam(S.fitLinesApplied)}${eroiQ()}${spatialQ()}`)
    .then(r => { if (!r.ok) throw new Error("no spectrum"); return r.json(); })
    .then(d => {
      if (my === xrfSumSeq) pendingOff("xrf");
      if (S.xrfFitted) return;        // a fit spectrum is already on screen
      S.xrfData = d;
      S.xrfFitted = false;
      revealXrfPanel();
      drawXrfSpectrumRaw(d);
    })
    .catch(() => {                    // no spectrum for this detector; stay quiet
      if (my === xrfSumSeq) pendingOff("xrf");
    });
}

// ---------------- XRF heatmap (stacks): excitation x emission ----------------
// The matrix the summed spectrum collapses: x = excitation energy, y = XRF
// energy, colour = mean intensity. The view shows every SDD's matrix at
// once - a 2x2 grid, one fetch per (detector, Σ window, map region):
// binary float32 [n_exc, n_ch] row-major plus the grid/axis in X-Heat-*
// headers. The server leaves NaN holes where no measured row landed in a
// display bin - they render as gaps, never filled or interpolated. The y
// log/linear toggle drives the colour scales (the same >0.5-counts
// convention as the spectrum's log axis); each cell scales to its own
// matrix, because detector brightnesses differ by orders of magnitude and
// a shared scale would flatten the weaker ones. Toggled from the panel's
// toolbar; a stack feature - every stack source serves it (gen3, gen1/2
// .nxs incl. EEMs, synthesized groups); maps/surveys have no excitation
// axis.
let xrfHeatSeq = 0;

function xrfHeatAvailable() {
  return !!(S.info && S.info.kind === "stack");
}
function xrfHeatActive() {
  return xrfHeatAvailable() && S.xrfView === "heatmap";
}
// gen3 restricts the spectrum and the heatmap by the map region / cluster
// mask (those endpoints serve them); gen1/2 .nxs and synthesized sources
// have no spatial selection - the synthesized endpoints ignore spatial
// params (the group sums every member; mpoly=hex is a gen3 map client's
// region marker, a no-op there) and gen1/2 refuses them - so the query
// stays clean for both.
function spatialQ() {
  const src = S.info && S.info.source;
  return (src === "nxs" || src === "sample") ? "" : `${regionQ()}${clQ()}`;
}
function xrfHeatQ() {
  return `${eroiQ()}${spatialQ()}`;
}
// One heatmap cell's layout. ``err`` annotates the empty plot (red = a real
// failure); ``loading`` draws the same annotation in the dim waiting colour.
// ``title`` names the cell's detector (every grid cell carries one). The ROI
// window rides as a band on the emission axis (heatRoiShapes) whenever the
// cell holds a matrix - loading/error/empty plots stay clean.
function xrfHeatLayout(err, title, loading) {
  const layout = {
    paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
    font: { color: "#d7deec", size: 10 },
    margin: { l: 62, r: 8, t: title ? 30 : 16, b: 46 },
    xaxis: { title: { text: "excitation energy (eV)" },
             gridcolor: "#2a3450", zeroline: false },
    yaxis: { title: { text: "XRF energy (eV)" },
             gridcolor: "#2a3450", zeroline: false },
    showlegend: false,
  };
  if (title) layout.title = { text: title, font: { size: 12 } };
  const msg = err || (loading ? "loading…" : null);
  if (msg) layout.annotations = [{ text: msg, showarrow: false,
    font: { color: loading ? "#8291ad" : "#e37a7a", size: 12 },
    xref: "paper", yref: "paper", x: 0.5, y: 0.5 }];
  else layout.shapes = heatRoiShapes();
  return layout;
}
// The ROI window on the heatmap: the emission axis is y here (the spectrum
// draws it as x), so the window is a horizontal band spanning the full
// width - the same window the spectrum's box marks, so the views agree.
// Colours follow the spectrum's box (brighter fill + solid edges while the
// ROI visualisation is active, recessed in fit mode); in RGB mode the three
// channel windows ride instead, as on the spectrum. layer "above": the
// heatmap trace fills the plot, so a below band would hide beneath it.
function heatRoiShapes() {
  const shapes = [];
  const band = (lo, hi, fill, edge, w, dash) => {
    if (!isFinite(lo) || !isFinite(hi) || hi <= lo) return;
    shapes.push(
      { type: "rect", xref: "paper", yref: "y", x0: 0, x1: 1, y0: lo, y1: hi,
        fillcolor: fill, line: { width: 0 }, layer: "above" },
      { type: "line", xref: "paper", yref: "y", x0: 0, x1: 1, y0: lo, y1: lo,
        line: { color: edge, width: w, dash }, layer: "above" },
      { type: "line", xref: "paper", yref: "y", x0: 0, x1: 1, y0: hi, y1: hi,
        line: { color: edge, width: w, dash }, layer: "above" });
  };
  if (S.rgbMode) {
    // one coloured band per channel window (ROI value mode only - in fit
    // mode the map comes from amplitudes and no window is integrated)
    if (S.valueMode !== "roi") return [];
    for (const c of RGB_CH) {
      const roi = rgbChannelRoi(c);
      if (!roi) continue;
      const hot = S.rgbActive === c;
      const col = RGB_COLORS[c];
      band(roi[0], roi[1], hexToRgba(col, hot ? 0.20 : 0.09), col,
           hot ? 2 : 1, hot ? "solid" : "dot");
    }
    return shapes;
  }
  const roi = S.xroi;
  if (roi && roi.length === 2) {
    const hot = S.valueMode === "roi";
    band(roi[0], roi[1],
         hot ? "rgba(79,163,227,0.18)" : "rgba(79,163,227,0.09)",
         hot ? "#7fc4ff" : "#4fa3e3", hot ? 2 : 1.5, hot ? "solid" : "dot");
  }
  return shapes;
}
// The response body: float32 [Height, Width] matrix, then the Height
// excitation column centres as float64 (uneven scan steps -> non-uniform
// axis); the grid/axis/window ride in X-Heat-* headers.
async function heatFetchParse(r) {
  const buf = await r.arrayBuffer();
  const h = r.headers;
  const win = h.get("X-Heat-Window") || "";
  const w = +h.get("X-Heat-Width"), hh = +h.get("X-Heat-Height");
  const nz = w * hh;
  return {
    z: new Float32Array(buf, 0, nz),
    exc: new Float64Array(buf.slice(nz * 4, nz * 4 + hh * 8)),
    w, h: hh,
    energy: JSON.parse(h.get("X-Heat-Energy")),
    det: h.get("X-Heat-Detector") || "", era: h.get("X-Heat-Era") || "",
    rows: +h.get("X-Heat-Rows") || 0,
    window: win ? JSON.parse(win) : null,
  };
}
function loadXrfHeat() {
  const my = ++xrfHeatSeq;
  pendingOn("xrf", "updating XRF heatmap…");
  // every SDD at once: the heatmap view is the four-detector picture (the
  // heatmap answer to the four-SDD spectrum view). Each cell fetches its
  // own matrix and lands as soon as it is ready; a failing detector leaves
  // an honest hole in its own cell, never in the others.
  if (xrfHeatGridOn()) {
    S.xrfHeatAll = {};
    xrfHeatPurgeGrid();
    xrfHeatBuild();
    drawXrfHeatGrid();
    const dets = sddList();
    let left = dets.length;
    for (const det of dets) {
      fetch(`/api/dataset/${SCAN_ID}/xrfheat?det=${encodeURIComponent(det)}${xrfHeatQ()}`)
        .then(async r => {
          if (!r.ok) {
            const e = await r.json().catch(() => ({}));
            throw new Error(e.detail || ("HTTP " + r.status));
          }
          return heatFetchParse(r);
        })
        .then(d => {
          if (my !== xrfHeatSeq) return;
          S.xrfHeatAll[det] = d;
          drawXrfHeatGrid();
        })
        .catch(e => {
          if (my !== xrfHeatSeq) return;
          S.xrfHeatAll[det] = { error: String(e.message || e) };
          drawXrfHeatGrid();
        })
        .finally(() => {
          if (my !== xrfHeatSeq) return;
          if (--left <= 0) pendingOff("xrf");
        });
    }
    return;
  }
  // fallback: a stack whose detectors are not SDDs keeps the single-plot
  // view on the anchored detector, exactly as before the grid
  fetch(`/api/dataset/${SCAN_ID}/xrfheat?det=${specDet()}${xrfHeatQ()}`)
    .then(async r => {
      if (!r.ok) {
        const e = await r.json().catch(() => ({}));
        throw new Error(e.detail || ("HTTP " + r.status));
      }
      return heatFetchParse(r);
    })
    .then(d => {
      if (my !== xrfHeatSeq) return;      // a newer selection superseded it
      pendingOff("xrf");
      S.xrfHeat = d;
      drawXrfHeatmap();
    })
    .catch(e => {
      if (my !== xrfHeatSeq) return;
      pendingOff("xrf");
      S.xrfHeat = null;
      // honest error: say why on the plot, keep the panel usable
      revealXrfPanel();
      applyXrfViewUi();
      Plotly.react($("xrfHeatPlot"), [], xrfHeatLayout(String(e.message || e)),
                   { responsive: true, displaylogo: false, scrollZoom: true });
      $("xrfHeatNote").textContent = "the heatmap could not be loaded";
    });
}
// plotly's z is [y][x]: emission rows x excitation columns. The served
// matrix is [excitation, emission] row-major - X-Heat-Height counts the
// excitation bins (rows), X-Heat-Width the emission channels (columns) -
// so one pass reads d.z[r * d.w + c] (bin r, channel c) and writes it to
// the transposed position. NaN holes stay null: gaps, never fills.
function heatTransform(d) {
  const lg = S.yscale !== "linear";
  const z = [];
  let zmin = Infinity, zmax = -Infinity;
  for (let c = 0; c < d.w; c++) {          // emission channel -> plotly y
    const row = new Array(d.h);
    for (let r = 0; r < d.h; r++) {        // excitation bin -> plotly x
      const v = d.z[r * d.w + c];
      let t = null;
      if (isFinite(v)) {
        if (lg) { if (v > 0.5) t = Math.log10(v); }   // <=0.5 counts: gap
        else t = v;
      }
      row[r] = t;
      if (t !== null) { if (t < zmin) zmin = t; if (t > zmax) zmax = t; }
    }
    z.push(row);
  }
  return { z, zmin, zmax, lg };
}
// colour range: linear keeps zero anchored; log spans the populated cells.
// Colourbar ticks in log mode: powers of ten, labelled as counts.
function heatColorbar(lg, zmin, zmax) {
  const cmin = lg ? zmin : Math.min(0, zmin);
  let cmax = zmax;
  if (cmax <= cmin) cmax = cmin + (lg ? 1 : Math.max(1, Math.abs(cmin) * 0.1));
  let cb = { outlinewidth: 0, ticklen: 4,
             title: { text: lg ? "log₁₀ counts (bin mean)"
                                : "counts (bin mean)",
                      side: "right", font: { size: 11 } } };
  if (lg) {
    const t0 = Math.ceil(zmin - 1e-9), t1 = Math.floor(zmax + 1e-9);
    if (t1 >= t0) {
      const tv = [], tt = [];
      for (let t = t0; t <= t1; t++) { tv.push(t); tt.push(fmtK(Math.pow(10, t))); }
      cb = Object.assign(cb, { tickvals: tv, ticktext: tt });
    }
  }
  return { cmin, cmax, cb };
}
// One detector's heatmap trace (null when nothing finite: an honest empty).
// The excitation columns sit at their measured energies (non-uniform when
// the scan steps unevenly: plotly spans each cell to its neighbours'
// midpoints, so a coarse region leaves no blank band); the emission axis
// (Width of them) rides as the y positions.
function heatTrace(d) {
  const t = heatTransform(d);
  if (t.zmax < t.zmin) return null;
  const { cmin, cmax, cb } = heatColorbar(t.lg, t.zmin, t.zmax);
  return {
    type: "heatmap", z: t.z, x: Array.from(d.exc), y: d.energy,
    colorscale: "Viridis", zmin: cmin, zmax: cmax, colorbar: cb,
  };
}
function drawXrfHeatmap() {
  const d = S.xrfHeat;
  if (!d) return;
  revealXrfPanel();
  applyXrfViewUi();
  const trace = heatTrace(d);
  if (!trace) {           // nothing finite: an honest empty plot
    Plotly.react($("xrfHeatPlot"), [],
                 xrfHeatLayout("no measured data in this selection"),
                 { responsive: true, displaylogo: false, scrollZoom: true });
    $("xrfHeatNote").textContent = "";
    return;
  }
  Plotly.react($("xrfHeatPlot"), [trace], xrfHeatLayout(),
               { responsive: true, displaylogo: false, scrollZoom: true });
  // what the matrix holds: detector/era, the binning, the window, the gaps
  const win = d.window && d.window.length === 2
    ? `Σ window ${fmtEv(d.window[0])}–${fmtEv(d.window[1])} eV`
    : "all excitation energies";
  $("xrfHeatNote").textContent =
    `${d.det}${d.era ? " · " + d.era + " era" : ""} · ${d.rows} measured ` +
    `rows → ${d.h} excitation columns at the measured energies (neighbours ` +
    `merge only past 1024) · ${win} · gaps = energies with no spectrum`;
}

// ---- the four-detector heatmap grid ----
// One matrix per SDD in a 2x2 grid (one column under 1100px), each cell its
// own plot, colour scale and loading/error state - the heatmap answer to
// the four-SDD spectrum view. Cell titles are the detectors'
// scattering-geometry names (detName), never bare file labels where the
// geometry is known; the per-cell line carries what that matrix holds
// (rows, era), because a truncated detector's rows differ from its
// neighbours'.
function xrfHeatGridOn() { return sddList().length > 0; }
function xrfHeatBuild() {
  $("xrfHeatGrid").innerHTML = sddList().map(det =>
    `<div class="xrfHeatCell">` +
    `<div class="xrfHeatPlot" id="xrfHeatPlot-${det}" tabindex="0"></div>` +
    `<div class="xrfHeatInfo" id="xrfHeatInfo-${det}"></div></div>`).join("");
}
function xrfHeatPurgeGrid() {
  document.querySelectorAll("#xrfHeatGrid .xrfHeatPlot")
    .forEach(el => Plotly.purge(el));
}
function xrfHeatCellInfo(d) {
  if (!d) return "loading…";
  if (d.error) return "could not load: " + d.error;
  const era = d.era && d.era !== "current" ? " · pre-2026-07-01 layout" : "";
  return `${d.rows} measured rows → ${d.h} cols${era}`;
}
function drawXrfHeatGrid() {
  if (!xrfHeatGridOn()) return;
  revealXrfPanel();
  applyXrfViewUi();
  if (!$("xrfHeatGrid").children.length) xrfHeatBuild();
  for (const det of sddList()) {
    const el = $("xrfHeatPlot-" + det);
    if (!el) continue;
    const info = $("xrfHeatInfo-" + det);
    const d = S.xrfHeatAll[det];
    if (info) info.textContent = xrfHeatCellInfo(d);
    const title = detName(det);
    if (!d) {
      Plotly.react(el, [], xrfHeatLayout(null, title, true),
                   { responsive: true, displaylogo: false, scrollZoom: true });
    } else if (d.error) {
      Plotly.react(el, [], xrfHeatLayout(d.error, title),
                   { responsive: true, displaylogo: false, scrollZoom: true });
    } else {
      const trace = heatTrace(d);
      Plotly.react(el, trace ? [trace] : [],
                   xrfHeatLayout(trace ? null
                                       : "no measured data in this selection",
                                 title),
                   { responsive: true, displaylogo: false, scrollZoom: true });
    }
  }
  // the shared note: the window + binning conventions (the same measured
  // rows feed every detector) and the per-cell colour-scale caveat
  const any = sddList().map(x => S.xrfHeatAll[x]).find(x => x && !x.error);
  const win = any && any.window && any.window.length === 2
    ? `Σ window ${fmtEv(any.window[0])}–${fmtEv(any.window[1])} eV`
    : "all excitation energies";
  $("xrfHeatNote").textContent = any
    ? `${any.h} excitation columns at the measured energies (neighbours ` +
      `merge only past 1024) · ${win} · gaps = energies with no measured ` +
      `spectrum · one matrix per detector, each with its own colour scale`
    : "";
}
// the view toggle: both directions refetch - the data (and its window /
// region) may have changed while the other view was on screen
function setXrfView(v) {
  if (!xrfHeatAvailable()) return;
  S.xrfView = v === "heatmap" ? "heatmap" : "spectrum";
  applyXrfViewUi();
  pushUrlState();
  if (S.xrfView === "heatmap") loadXrfHeat();
  else { xrfHeatPurgeGrid(); loadXrfSum(); }
}
$("xrfViewSpectrum").addEventListener("click", () => setXrfView("spectrum"));
$("xrfViewHeatmap").addEventListener("click", () => setXrfView("heatmap"));
// view toggle + plot area: the heatmap replaces the spectrum plots and their
// spectrum-only furniture; the log/linear toggle stays (it drives the
// heatmap's colour scale). Off stacks there is no heatmap - the toggle hides
// itself and the spectrum view is the only one.
// The XRF panel is the lower half of the XAS tab now: a draw must not force
// it open over another tab (it used to, back when it was its own tab). Show
// it only when the merged XAS/XRF tab is the active one; showViz re-applies
// the display when the user switches back.
function revealXrfPanel() {
  if ($("xrfPanel").dataset.avail !== "0" && vizCur === "xas")
    $("xrfPanel").style.display = "";
}
function applyXrfViewUi() {
  const heat = xrfHeatActive();
  // the heatmap view shows every SDD in its grid; the single plot is the
  // fallback for a stack whose detectors are not SDDs
  const grid = heat && xrfHeatGridOn();
  const seg = $("xrfViewSeg");
  if (seg) seg.style.display = xrfHeatAvailable() ? "inline-flex" : "none";
  $("xrfViewSpectrum").classList.toggle("on", !heat);
  $("xrfViewHeatmap").classList.toggle("on", heat);
  $("xrfPlot").style.display = heat ? "none" : (S.sdd4 ? "none" : "");
  $("sdd4Grid").style.display = heat ? "none" : (S.sdd4 ? "grid" : "none");
  $("xrfHint").style.display = heat ? "none" : (S.sdd4 ? "none" : "");
  $("xrfTitle").style.display = heat ? "none" : (S.sdd4 ? "none" : "");
  $("xrfHeatPlot").style.display = heat && !grid ? "block" : "none";
  $("xrfHeatGrid").style.display = grid ? "grid" : "none";
  $("xrfHeatNote").style.display = heat ? "block" : "none";
}

// Redraw whichever XRF spectrum is currently on screen - the raw sum, or the
// fit view once it has landed. Every ROI/mode/detector update routes through
// here so a data-only spectrum is never handed to the fit renderer (which
// needs model/components) and vice versa. In heatmap view it re-renders the
// heatmap instead (the colour scale follows the y log/linear toggle).
function redrawXrf() {
  if (xrfHeatActive()) {
    // the colour scales follow the y log/linear toggle: re-render from the
    // cached matrices, no refetch (the grid or the single plot, whichever
    // the view is showing)
    if (xrfHeatGridOn()) drawXrfHeatGrid();
    else drawXrfHeatmap();
    return;
  }
  if (S.sdd4) renderSdd4();      // ROI-window shapes etc. in the 4-SDD view
  if (!S.xrfData) return;
  // The fit view (components + residual) belongs to FIT mode only; ROI and
  // RGB always show the raw pixel-summed spectrum.
  if (fitMode() && S.xrfFitted && !S.fitStale) drawXrfSpectrum(S.xrfData);
  else drawXrfSpectrumRaw(S.xrfData);
}

// ---------------- four-SDD XRF view ----------------
// All four SDD spectra as separate plots, each labelled with its scattering
// geometry (position, scattering angle 2θ, elastic momentum transfer q) per
// x-ray scattering convention, plus its own per-detector NNLS fit and fit
// results. Follows the same region / excitation-window / cluster selection
// as the single spectrum; toggled from the XRF panel header.
const HC_EV_ANG = 12398.4193;    // ħc in eV·Å (q = 4π/λ · sin(2θ/2))
let sdd4FitTimer = null;
let sdd4FitTries = 0;

function sddList() {
  return ((S.info && S.info.detectors) || []).filter(x => x.startsWith("sdd"));
}
function sdd4Params() {
  // same restriction params as the single-detector spectrum endpoints
  return `${spectrumEvQ()}${fitLinesParam(S.fitLinesApplied)}${eroiQ()}${spatialQ()}`;
}
async function loadSddGeom() {
  if (S.sdd4Geom) return S.sdd4Geom;
  try { S.sdd4Geom = await api(`/api/dataset/${SCAN_ID}/sddgeom`); }
  catch (e) { S.sdd4Geom = []; }
  return S.sdd4Geom;
}
function sdd4GeomFor(det) {
  return (S.sdd4Geom || []).find(g => g.det === det) || null;
}
// Detectors are shown by the POSITION they occupied when the scan was taken:
// the file labels sdd1..sdd4 changed position on 2026-07-01, so a bare label
// is ambiguous across eras and the UI never displays one.
function posName(g) {
  if (!g || g.two_theta_deg == null || g.azimuth_deg == null) return null;
  const names = { "90,0": "side", "135,0": "side-front",
                  "90,90": "above", "135,90": "above-front" };
  return names[`${Math.round(g.two_theta_deg)},${Math.round(g.azimuth_deg)}`]
    || g.position || null;
}
function detName(det) { return posName(sdd4GeomFor(det)) || det; }
// The scatter-free in-plane detector (Thomson scattering vanishes there):
// best for light-element XRF. Which file label sits there depends on the era.
function scatterFreeDet() {
  const g = (S.sdd4Geom || []).find(g => g.two_theta_deg === 90 && g.azimuth_deg === 0);
  return g ? g.det : null;
}
// Excitation energy the momentum-transfer label uses: the loaded spectrum's
// own value (handles stack windows), else the current selection.
function sdd4ExcEv(d) {
  if (d && d.excitation != null && isFinite(d.excitation)) return d.excitation;
  if (S.info && S.info.kind === "stack" && S.mode === "summary") {
    if (S.eroi) return (S.eroi[0] + S.eroi[1]) / 2;
    const es = evRangeEnergies();
    return es.length ? es.reduce((a, b) => a + b, 0) / es.length : null;
  }
  if (S.ev != null) return S.ev;
  return (S.info && S.info.excitation) || null;
}
// Elastic momentum transfer |k_in − k_out| = (4π/λ_exc)·sin(2θ/2) in Å⁻¹
// (x-ray scattering convention; 2θ is the polar angle from the beam axis).
function sdd4Q(det, d) {
  const g = sdd4GeomFor(det);
  const e = sdd4ExcEv(d);
  if (!g || g.two_theta_deg == null || e == null || !isFinite(e) || e <= 0)
    return null;
  return 4 * Math.PI * e / HC_EV_ANG * Math.sin(g.two_theta_deg * Math.PI / 360);
}
// "SIDE · 2θ 90° · q 0.50 Å⁻¹" - position name, no file label
function sdd4Label(det, d) {
  const g = sdd4GeomFor(det);
  const nm = (posName(g) || det).toUpperCase();
  if (!g || g.two_theta_deg == null) return nm;
  const q = sdd4Q(det, d);
  const qs = q != null ? ` · q ${q.toFixed(2)} Å⁻¹` : "";
  return `${nm} · 2θ ${g.two_theta_deg.toFixed(0)}°${qs}`;
}
function loadSdd4() {
  const dets = sddList();
  if (!dets.length) return;
  sdd4FitTries = 0;             // new selection: allow fit warm-up again
  for (const det of dets) {
    fetch(`/api/dataset/${SCAN_ID}/xrftot?det=${det}${sdd4Params()}`)
      .then(r => { if (!r.ok) throw new Error("no spectrum"); return r.json(); })
      .then(d => { S.sdd4Raw[det] = d; renderSdd4(); })
      .catch(() => { S.sdd4Raw[det] = null; renderSdd4(); });
  }
}
function loadSdd4Fits() {
  const dets = sddList();
  if (!dets.length) return;
  Promise.allSettled(dets.map(det =>
    fetch(`/api/dataset/${SCAN_ID}/fitspectrum?det=${det}${sdd4Params()}`)
      .then(r => { if (!r.ok) throw new Error("not ready"); return r.json(); })
      .then(d => { S.sdd4Fit[det] = d; })
      .catch(() => { S.sdd4Fit[det] = null; })))
    .then(() => {
      renderSdd4();
      const missing = dets.filter(det => !S.sdd4Fit[det]);
      // Stacks synthesise the spectrum-panel fit server-side (always
      // available); maps need the per-pixel NNLS fit cached, so warm it -
      // same query as the single-detector view, capped so a persistently
      // failing detector cannot spin forever.
      if (missing.length && S.info && S.info.kind !== "stack" &&
          sdd4FitTries < 120) {
        sdd4FitTries++;
        for (const det of missing)
          fetch(`/api/dataset/${SCAN_ID}/fit?${fitQuery(S.fitLinesApplied, det)}`,
                { method: "POST" }).catch(() => {});
        clearTimeout(sdd4FitTimer);
        sdd4FitTimer = setTimeout(loadSdd4Fits, 3000);
      }
    });
}
function sdd4Build() {
  // no title tooltip on the cells: the hover box crowded the plot
  $("sdd4Grid").innerHTML = sddList().map(det =>
    `<div class="sdd4Cell">` +
    `<div class="sdd4Plot" id="sdd4plot-${det}" tabindex="0"></div>` +
    `<div class="sdd4Info" id="sdd4info-${det}"></div></div>`).join("");
  // the ROI window is shared: each cell gets the same drag + arrow-key
  // interaction as the single spectrum plot
  for (const det of sddList()) {
    const el = $("sdd4plot-" + det);
    if (el) roiBindPlot(el);
  }
}
// shared x range, so the four detectors can be compared at a glance
function sdd4XRange() {
  let xmin = Infinity, xmax = -Infinity;
  for (const det of sddList()) {
    for (const d of [S.sdd4Raw[det], S.sdd4Fit[det]]) {
      if (!d || !d.energy || !d.energy.length) continue;
      xmin = Math.min(xmin, d.energy[0]);
      xmax = Math.max(xmax, d.energy[d.energy.length - 1]);
    }
  }
  if (!isFinite(xmin)) return null;
  const pad = (xmax - xmin) * 0.03 || 1;
  return [xmin - pad, xmax + pad];
}
function sdd4InfoText(det) {
  const raw = S.sdd4Raw[det], f = S.sdd4Fit[det];
  if (!fitMode()) {
    // ROI/RGB modes: no fit information on the spectra - raw counts only
    if (!raw) return "no data for this detector";
    const era0 = raw.era && raw.era !== "current" ? " · pre-2026-07-01 layout" : "";
    return `${raw.n} px summed${era0}`;
  }
  const d = f || raw;
  if (!d) return "no data for this detector";
  const era = d.era && d.era !== "current" ? " · pre-2026-07-01 layout" : "";
  if (!f) return `${d.n} px summed${era} — ` +
    (S.fitState === "running" ? "fit pending…" : "no fit yet — click run fit");
  const parts = [...fitGroups(f).entries()]
    .filter(([n, g]) => !/^(background|noise|pileup)$/.test(n) && g.amp > 0)
    .sort((a, b) => b[1].amp - a[1].amp).slice(0, 4)
    .map(([n, g]) => {
      const e = f.errs[n];
      const es = e != null && isFinite(e) ? ` ± ${fmtK(e)}` : "";
      return `${g.label} ${fmtK(g.amp)}${es}`;
    });
  const ex = f.excitation != null && isFinite(f.excitation)
    ? ` · ${(+f.excitation).toFixed(1)} eV exc.` : "";
  return `${f.n} px${era} · χ²/dof ${f.chi2.toFixed(2)}${ex} · ` +
    (parts.length ? parts.join(" · ") : "no components above 0");
}
function renderSdd4() {
  if (!S.sdd4) return;
  const dets = sddList();
  if (!dets.length) return;
  if (!$("sdd4Grid").children.length) sdd4Build();
  const xr = sdd4XRange();
  for (const det of dets) {
    const el = $("sdd4plot-" + det);
    if (!el) continue;
    const info = $("sdd4info-" + det);
    if (info) info.textContent = sdd4InfoText(det);
    const f0 = fitMode() ? S.sdd4Fit[det] : null;  // fit hidden outside FIT mode
    // with a fit the plot mirrors the single-spectrum view (main spectrum +
    // residual strip), so the ROI box covers the main domain only; without
    // one it is a single full-height panel and the box spans the plot
    const shapes = f0 ? xrfShapes(XRF_MAIN_Y) : xrfShapes([0, 1]);
    const base = {
      paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
      font: { color: "#d7deec", size: 10 },
      margin: { l: 52, r: 8, t: 30, b: 32 },
      title: { text: sdd4Label(det, S.sdd4Fit[det] || S.sdd4Raw[det]),
               font: { size: 12 } },
      showlegend: false, dragmode: "zoom",
    };
    const d = f0 || S.sdd4Raw[det];
    if (!d) {
      Plotly.react(el, [], Object.assign(base, {
        xaxis: { title: { text: "energy (eV)" } },
        yaxis: { type: S.yscale === "linear" ? "linear" : "log" },
        annotations: [{ text: "loading…", showarrow: false,
                        font: { color: "#8291ad" } }],
      }), { responsive: true, displaylogo: false, scrollZoom: true });
      continue;
    }
    // log y: sub-count channels are nulled (as in the single-detector view)
    const lg = xrfYVals;
    const traces = [
      { x: d.energy, y: lg(d.data), name: "data (sum)", mode: "markers",
        marker: { size: 3, color: "#c8d2e4" } },
    ];
    const f = f0;
    // same fit language as the single-spectrum view: in fit mode the selected
    // component (the one the map / XAS draw) stays highlighted and the rest
    // are faint; the residual strip shows how well the fit tracks the data
    const fitViz = fitMode();
    const groups = f ? fitGroups(f) : null;
    const sel = fitViz && groups && groups.has(S.fitLine) ? S.fitLine : null;
    if (f) {
      for (const [n, g] of groups) {
        const isSel = n === sel;
        traces.push({ x: f.energy, y: lg(g.curve), name: g.label,
                      mode: "lines",
                      line: { color: isSel ? g.color : g.color + "55",
                              width: isSel ? 2.4 : 1 } });
      }
      traces.push({ x: f.energy, y: lg(f.model), name: "fit", mode: "lines",
                    line: { color: "#ffffff", width: 1.8 } });
      // dotted previews for lines added since the last completed fit
      if (S.fitStale) {
        const current = new Set(S.fitLinesFitted || f.lines || []);
        const added = S.fitLines.filter(n => !current.has(n));
        for (const g of guessLineCurves({ energy: f.energy, data: f.data },
                                        added))
          traces.push({ x: g.x, y: lg(g.y), name: g.name, mode: "lines",
                        line: { color: g.color, width: 1.4, dash: "dot" } });
      }
      const resid = f.data.map((v, i) => v - f.model[i]);
      traces.push({ x: f.energy, y: resid, name: "residual", mode: "lines",
                    line: { color: "#67d3a5", width: 1 }, yaxis: "y2" });
    } else if (fitMode() && (S.fitStale || !fitIsValid())) {
      // no fit for this detector yet: draw the currently selected
      // elements/features as guessed peaks, so picking one in the Fit
      // Configuration shows that peak on every detector plot
      for (const g of guessLineCurves({ energy: d.energy, data: d.data },
                                      S.fitLines))
        traces.push({ x: g.x, y: lg(g.y), name: g.name, mode: "lines",
                      line: { color: g.color, width: 1.4, dash: "dot" },
                      hovertemplate: g.name + " %{x:.0f} eV<extra></extra>" });
    }
    // y range follows this detector's data (counts differ greatly between
    // detectors, so each plot keeps its own range)
    const xaxis = { title: { text: "energy (eV)" }, gridcolor: "#2a3450",
                    zeroline: false };
    if (xr) { xaxis.autorange = false; xaxis.range = xr; }
    const yaxis = xrfMainYAxis(d);
    const axes = { xaxis, yaxis, shapes };
    if (f) {   // residual strip under the main spectrum, as in the single view
      xaxis.anchor = "y2";
      yaxis.domain = XRF_MAIN_Y;
      axes.yaxis2 = { title: { text: "residual" }, gridcolor: "#2a3450",
                      zeroline: false, domain: [0, 0.18] };
    }
    // phase C: per-peak element markers on the detector the report covers
    // (fit-mode information only)
    if (fitMode()) {
      const pkT = peakMarkerTrace(d, det);
      if (pkT) traces.push(pkT);
    }
    Plotly.react(el, traces, Object.assign(base, axes),
                 { responsive: true, displaylogo: false, scrollZoom: true });
  }
}
// The four-SDD view is always on (no toggle button any more). It loads the
// raw pixel-summed spectra only: the fits are fetched after an explicit
// "run fit" (the server synthesises stack fits synchronously on a cold
// cache, so calling the fit endpoints here would fit by default).
function setSdd4(on) {
  S.sdd4 = on;
  $("sdd4Grid").style.display = on ? "grid" : "none";
  $("xrfPlot").style.display = on ? "none" : "";
  $("xrfHint").style.display = on ? "none" : "";
  // the single-spectrum title describes a plot that is hidden now; each of
  // the four plots carries its own fit summary line instead
  $("xrfTitle").style.display = on ? "none" : "";
  if (on) {
    sdd4FitTries = 0;
    loadSddGeom().then(() => { loadSdd4(); });
  } else {
    clearTimeout(sdd4FitTimer);
    for (const det of sddList()) {
      const el = $("sdd4plot-" + det);
      if (el) Plotly.purge(el);
    }
    $("sdd4Grid").innerHTML = "";
  }
}
// Component buttons (in the XRF panel) and curve clicks select an element.
// Selecting one is a request to see that element: the whole page moves to
// the fit visualization with it - map contrast = the element's per-pixel
// NNLS amplitude, XAS = its fit intensity, spectrum highlights its peak.
// The ROI|fit selector remains the way back to ROI sums.
function selectComp(id) {
  S.fitLine = id;
  document.querySelectorAll("#compBtns button").forEach(x =>
    x.classList.toggle("on", x.dataset.comp === id));
  if (S.valueMode !== "fit") {
    setViz("fit");      // refreshes map + XAS + spectrum with the new line
    return;
  }
  redrawXrf();
  if (S.mode === "summary") setMode("energy");   // fit maps are energy-resolved
  else refreshMap();
  loadXas();            // re-plot fit-intensity XAS for the new element
}
function drawXrfSpectrum(d) {
  xrfMainY = XRF_MAIN_Y;             // fit view: main spectrum + residual strip
  const resid = d.data.map((v, i) => v - d.model[i]);
  const groups = fitGroups(d);
  // The default selection (O Ka) may be absent from this fit (e.g. a C-K
  // edge stack): fall back to the strongest real component so the fit
  // view always shows something physical.
  if (groups.size && !groups.has(S.fitLine)) {
    let best = null;
    for (const [id, g] of groups)
      if (id !== "background" && id !== "noise" &&
          (!best || g.amp > best[1].amp)) best = [id, g];
    if (best) {
      S.fitLine = best[0];
      // keep map / XAS consistent with the fallback selection
      if (S.valueMode === "fit") { refreshMap(); loadXas(); }
    }
  }
  const sel = groups.has(S.fitLine) ? S.fitLine : "O_Ka";
  const fitViz = S.valueMode === "fit";
  // buttons replace the plotly legend
  const span = $("compBtns");
  span.innerHTML = "";
  for (const [id, g] of groups) {
    const b = document.createElement("button");
    b.textContent = g.label;
    b.title = `${g.label}: ${fmtK(g.amp)} counts summed over pixels - ` +
      `click to select it for the fit visualization`;
    b.dataset.comp = id;
    if (id === sel) b.classList.add("on");
    b.addEventListener("click", () => selectComp(id));
    span.appendChild(b);
  }
  const parts = [...groups.entries()]
    .filter(([n, g]) => !/^(background|noise|pileup)$/.test(n) && g.amp > 1e3)
    .sort((a, b) => b[1].amp - a[1].amp).slice(0, 10)
    .map(([n, g]) => {
      const e = d.errs[n];
      const es = e != null && isFinite(e) ? ` ± ${fmtK(e)}` : "";
      return `${g.label} ${fmtK(g.amp)}${es}`;
    });
  $("xrfTitle").textContent =
    `XRF spectrum — pixel-summed data, weighted NNLS fit ` +
    `(${detName(d.detector)}${d.era && d.era !== "current" ? " · pre-2026-07-01 layout" : ""}` +
    `${d.ev != null ? ", " + d.ev + " eV" : ` @ ${d.excitation} eV excitation`}, ` +
    `${d.n} px, χ²/dof ${d.chi2.toFixed(2)}) — ` +
    `showing: ${fitViz ? `${compLabel(sel)} fit intensity` : "XRF ROI sum"} · ` +
    parts.join(" · ");
  // log y: sub-count channels are nulled (plotly would otherwise autorange
  // to the ~1e-30 component tails and squash all the peaks)
  const lg = xrfYVals;
  const traces = [
    { x: d.energy, y: lg(d.data), name: "data (sum)", mode: "markers",
      marker: { size: 3, color: "#c8d2e4" }, xaxis: "x", yaxis: "y" },
  ];
  let selTrace = null;
  xrfCurves.clear();
  for (const [n, g] of groups) {
    // in fit mode the selected component's curve is highlighted (it is
    // what the map and XAS draw); in ROI mode no peak is highlighted -
    // the ROI box takes over that role
    const isSel = fitViz && n === sel;
    const t = {
      x: d.energy, y: lg(g.curve), name: g.label, mode: "lines",
      line: { color: isSel ? g.color : g.color + "55",
              width: isSel ? 3 : 1.1 },
      xaxis: "x", yaxis: "y",
    };
    xrfCurves.set(n, g);   // curve store for the click-to-select hit test
    if (isSel) selTrace = t; else traces.push(t);
  }
  if (selTrace) traces.push(selTrace);   // selected component on top
  traces.push({ x: d.energy, y: lg(d.model), name: "fit", mode: "lines",
                line: { color: "#ffffff", width: 2 }, xaxis: "x", yaxis: "y" });
  // Guessed preview peaks for lines added since last completed fit.
  if (S.fitStale) {
    const current = new Set(S.fitLinesFitted || d.lines || []);
    const added = S.fitLines.filter(n => !current.has(n));
    for (const g of guessLineCurves({energy: d.energy, data: d.data}, added)) {
      traces.push({ x: g.x, y: lg(g.y), name: g.name, mode: "lines",
        line: { color: g.color, width: 1.5, dash: "dot" }, xaxis: "x", yaxis: "y",
        hovertemplate: g.name + " %{x:.0f} eV<extra></extra>" });
    }
  }
  traces.push({ x: d.energy, y: resid, name: "residual", mode: "lines",
                line: { color: "#67d3a5", width: 1 }, xaxis: "x", yaxis: "y2" });
  // Pin the x range to the data extent (small symmetric pad) and turn
  // autoranging off. Every drag step relayouts the ROI annotation, and a
  // relayout carrying an xref-"x" annotation makes Plotly re-autorange the
  // x axis - rescaling it under the cursor so the box runs away. A fixed
  // range keeps the drag 1:1 with the pointer.
  const xs = d.energy || [];
  const xAxisCfg = { title: { text: "energy (eV)" }, gridcolor: "#2a3450",
                     zeroline: false, anchor: "y2" };
  if (xs.length) {
    let xmin = Infinity, xmax = -Infinity;
    for (const v of xs) { if (v < xmin) xmin = v; if (v > xmax) xmax = v; }
    const pad = (xmax - xmin) * 0.04 || 1;
    xAxisCfg.autorange = false;
    xAxisCfg.range = [xmin - pad, xmax + pad];
  }
  // Mark the emission window the map colors integrate on the spectrum so
  // the shaded slice lines up with the peaks feeding it; edges are
  // draggable. Always shown (the window is a property of the ROI setting);
  // highlighted while the ROI visualization is active.
  const roi = S.xroi ? S.xroi : null;
  xrfRoiBox = roi ? { roi: [roi[0], roi[1]] } : null;
  Plotly.react("xrfPlot", traces, {
    paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
    font: { color: "#d7deec", size: 11 },
    margin: { l: 70, r: 16, t: 8, b: 44 },
    xaxis: xAxisCfg,
    yaxis: xrfMainYAxis(d, { domain: XRF_MAIN_Y }),
    yaxis2: { title: { text: "residual" }, gridcolor: "#2a3450",
              zeroline: false, domain: [0, 0.2] },
    shapes: xrfShapes(),
    annotations: roiBoxAnnotations(xrfRoiBox, !fitViz),
    showlegend: false,
    dragmode: "zoom",
  }, { responsive: true, displaylogo: false, scrollZoom: true });
}

// Data-only XRF spectrum (no fit yet): pixel-summed counts vs energy with the
// ROI window drawn, draggable and arrow-key adjustable. A single full-height
// panel (no residual strip), so the ROI box spans xrfMainY = [0, 1]. Shown the
// moment a map opens; refreshFitSpectrum replaces it with the fit view.
// Peak-assignment marker trace (phase C), shared by the single-spectrum and
// four-SDD views: green triangle-up = element line, yellow diamond =
// elastic/Compton scatter, red x = unassigned. Returns null when there is no
// report for this detector or the spectrum is empty, so callers can
// `if (t) traces.push(t)`.
function peakMarkerTrace(d, detId) {
  const pr = S.peakReport;
  const xs = (d && d.energy) || [];
  if (!pr || pr.detector !== detId || !pr.peaks || !pr.peaks.length || !xs.length)
    return null;
  const mx = [], my = [], mc = [], ms = [], mt = [];
  for (const p of pr.peaks) {
    let bi = 0, bd = Infinity;
    for (let i = 0; i < xs.length; i++) {
      const dd = Math.abs(xs[i] - p.energy);
      if (dd < bd) { bd = dd; bi = i; }
    }
    mx.push(p.energy);
    my.push(d.data[bi] > 0.5 ? d.data[bi] : 0.5);
    if (p.role === "line") { mc.push("#57d68d"); ms.push("triangle-up"); }
    else if (p.role === "scatter") { mc.push("#ffd37a"); ms.push("diamond"); }
    else { mc.push("#ff5252"); ms.push("x"); }
    mt.push((p.assigned ? p.assigned.replace("_", " ") : "unassigned") +
      (p.element ? ` (${p.element})` : "") +
      ` · ${fmtEv(p.energy)} eV · ${p.sigma}σ`);
  }
  return { x: mx, y: my, mode: "markers", name: "peaks", text: mt,
    marker: { size: 8, color: mc, symbol: ms },
    xaxis: "x", yaxis: "y", hovertemplate: "%{text}<extra></extra>" };
}

function drawXrfSpectrumRaw(d) {
  xrfMainY = [0, 1];
  xrfCurves.clear();               // no component curves to hit-test yet
  const era = d.era && d.era !== "current" ? " · pre-2026-07-01 layout" : "";
  const evTxt = d.ev != null ? `, ${+d.ev.toFixed(2)} eV`
              : (d.excitation != null ? ` @ ${+d.excitation.toFixed(2)} eV exc.` : "");
  $("xrfTitle").textContent =
    `XRF spectrum — ${detName(d.detector)}${era}${evTxt}, ${d.n} px (summed)` +
    (fitMode() && S.fitStale ? " · selection changed (refit to update)" : "");
  const lg = xrfYVals;
  const traces = [
    { x: d.energy, y: lg(d.data), name: "data (sum)", mode: "markers",
      marker: { size: 3, color: "#c8d2e4" }, xaxis: "x", yaxis: "y" },
  ];
  // Guessed preview for currently selected elements/features when the fit is
  // stale - fit-mode information only (ROI/RGB show the raw signal alone).
  if (fitMode() && (S.fitStale || !fitIsValid())) {
    const guesses = guessLineCurves({energy: d.energy, data: d.data}, S.fitLines);
    for (const g of guesses) {
      traces.push({ x: g.x, y: lg(g.y), name: g.name, mode: "lines",
        line: { color: g.color, width: 1.5, dash: "dot" }, xaxis: "x", yaxis: "y",
        hovertemplate: g.name + " %{x:.0f} eV<extra></extra>" });
    }
  }
  // Pin the x range like the fit view so the ROI drag stays 1:1 with the
  // pointer (a relayout carrying an xref-"x" annotation re-autoranges).
  const xs = d.energy || [];
  const xAxisCfg = { title: { text: "energy (eV)" }, gridcolor: "#2a3450",
                     zeroline: false };
  if (xs.length) {
    let xmin = Infinity, xmax = -Infinity;
    for (const v of xs) { if (v < xmin) xmin = v; if (v > xmax) xmax = v; }
    const pad = (xmax - xmin) * 0.04 || 1;
    xAxisCfg.autorange = false;
    xAxisCfg.range = [xmin - pad, xmax + pad];
  }
  // Peak-assignment markers (phase C): which peak is which element. Fit-mode
  // information - ROI/RGB show the raw signal without peak markers.
  if (fitMode()) {
    const pkT = peakMarkerTrace(d, d.detector);
    if (pkT) traces.push(pkT);
  }
  const roi = S.xroi ? S.xroi : null;
  xrfRoiBox = roi ? { roi: [roi[0], roi[1]] } : null;
  Plotly.react("xrfPlot", traces, {
    paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
    font: { color: "#d7deec", size: 11 },
    margin: { l: 70, r: 16, t: 8, b: 44 },
    xaxis: xAxisCfg,
    yaxis: xrfMainYAxis(d),
    shapes: xrfShapes(),
    annotations: roiBoxAnnotations(xrfRoiBox, true),
    showlegend: false,
    dragmode: "zoom",
  }, { responsive: true, displaylogo: false, scrollZoom: true });
}

// ---- click a peak's curve to select it (same as its component button) ----
// Only peaks that took part in the fit have curves, so only those can be
// selected. Line-only traces have no Plotly hover regions, so the hit test
// is manual: nearest component curve at the clicked energy (log10-y in log
// mode, raw counts in linear mode).
const xrfCurves = new Map();   // group id -> { label, curve }
const PEAK_GRAB_LOG = 0.12;    // ~1.3x in linear counts at the click energy
let xrfDown = null;            // { x, y } client coords at mousedown

function xrfPeakHit(gd, clientX, clientY) {
  const d = S.xrfData;
  const fl = gd && gd._fullLayout;
  if (!d || !xrfCurves.size || !fl) return null;
  const xa = fl.xaxis, ya = fl.yaxis;
  if (!xa || !ya || !xa._length || !ya._length) return null;
  const rect = gd.getBoundingClientRect();
  const x = xa.range[0] + ((clientX - rect.left - xa._offset) / xa._length) *
    (xa.range[1] - xa.range[0]);
  if (x < xa.range[0] || x > xa.range[1]) return null;
  const lin = S.yscale === "linear";
  const yVal = ya.range[1] - ((clientY - rect.top - ya._offset) / ya._length) *
    (ya.range[1] - ya.range[0]);
  // grab window: ~1.3x in counts (log10 units) in log mode; a small fraction
  // of the visible range in linear mode
  const grab = lin ? (ya.range[1] - ya.range[0]) * 0.08 : PEAK_GRAB_LOG;
  if (yVal < ya.range[0] - grab || yVal > ya.range[1] + grab) return null;
  // nearest energy index of the (uniform) spectrum grid
  const step = d.energy.length > 1 ? d.energy[1] - d.energy[0] : 1;
  const i = Math.max(0, Math.min(d.energy.length - 1,
                                 Math.round((x - d.energy[0]) / step)));
  let id = null, bestD = grab;
  for (const [gid, g] of xrfCurves) {
    const v = g.curve[i];
    if (lin ? !(v > 0) : !(v > 0.5)) continue;   // skip empty channels
    const dv = lin ? Math.abs(v - yVal)
                   : Math.abs(Math.log10(v) - yVal);
    if (dv < bestD) { bestD = dv; id = gid; }
  }
  return id;
}

// ---- interactive ROI edges on the XRF spectrum ----
// The shaded window's edges are grabbed with the mouse; dragging one edge
// re-shapes it live and commits (map, XAS, spinbuttons) on release.
// Dragging inside the window slides the whole box side to side.
let xrfRoiBox = null;      // { roi: [lo, hi] } of the last draw
let roiDrag = null;        // { ch, part } while a box is grabbed: channel
                           // (null = single XRF ROI) + "lo"|"hi"|"move"
let roiDragStart = null;   // { x, lo, hi } data coords at "move" start
const ROI_GRAB_PX = 8;
// The main spectrum subplot occupies this paper domain. Shapes/annotations
// anchor to it with yref "paper": the y axis is logarithmic, so log10 data
// values passed as yref "y" coordinates land outside the range and Plotly
// silently drops the shapes (the window stayed invisible while the drag
// hit-testing, which is pure layout math, kept working).
const XRF_MAIN_Y = [0.34, 1];
// The paper domain the ROI box currently spans. The fit view keeps the main
// spectrum at XRF_MAIN_Y with a residual strip below; the data-only (no-fit)
// view uses a single full-height panel, so the box follows whichever is drawn
// (roiBoxShapes / roiBoxAnnotations read this, not the constant).
let xrfMainY = XRF_MAIN_Y;
// The box marks the emission window the map/XAS integrate. It is drawn
// in every mode (it stays draggable), but highlighted - brighter fill
// and solid edges - while the ROI visualization is active; in fit mode
// it recedes so the selected peak's curve takes over the highlight.
function roiBoxShapes(box, hot, ydom) {
  if (!box) return [];
  const [lo, hi] = box.roi;
  // ydom overrides the paper span: the four-SDD plots have no residual
  // strip, so their box must cover the full plot height like the data
  const y0 = ydom ? ydom[0] : xrfMainY[0];
  const y1 = ydom ? ydom[1] : xrfMainY[1];
  const edge = hot ? "#7fc4ff" : "#4fa3e3";
  return [
    { type: "rect", xref: "x", yref: "paper", x0: lo, x1: hi,
      y0, y1,
      fillcolor: hot ? "rgba(79,163,227,0.32)" : "rgba(79,163,227,0.14)",
      line: { width: 0 }, layer: "below" },
    { type: "line", xref: "x", yref: "paper", x0: lo, x1: lo,
      y0, y1,
      line: { color: edge, width: hot ? 3 : 1.5, dash: hot ? "solid" : "dot" } },
    { type: "line", xref: "x", yref: "paper", x0: hi, x1: hi,
      y0, y1,
      line: { color: edge, width: hot ? 3 : 1.5, dash: hot ? "solid" : "dot" } },
  ];
}
function roiBoxAnnotations() {
  // ROI info is shown in the toolbar; keep the box but not its text label.
  return [];
}
// RGB mode: one coloured window per channel (ROI mode only - in fit mode
// the map comes from per-pixel amplitudes and no window is integrated).
// The active channel (spectrum-box drag / arrow keys target) is highlighted.
function rgbBoxShapes(ydom) {
  const shapes = [];
  const y0 = ydom ? ydom[0] : xrfMainY[0];
  const y1 = ydom ? ydom[1] : xrfMainY[1];
  for (const c of RGB_CH) {
    const roi = rgbChannelRoi(c);
    if (!roi) continue;
    const [lo, hi] = roi;
    const hot = S.rgbActive === c;
    const col = RGB_COLORS[c];
    shapes.push(
      { type: "rect", xref: "x", yref: "paper", x0: lo, x1: hi,
        y0, y1,
        fillcolor: hexToRgba(col, hot ? 0.26 : 0.10),
        line: { width: 0 }, layer: "below" },
      { type: "line", xref: "x", yref: "paper", x0: lo, x1: lo,
        y0, y1,
        line: { color: col, width: hot ? 3 : 1.5, dash: hot ? "solid" : "dot" } },
      { type: "line", xref: "x", yref: "paper", x0: hi, x1: hi,
        y0, y1,
        line: { color: col, width: hot ? 3 : 1.5, dash: hot ? "solid" : "dot" } },
    );
  }
  return shapes;
}
// The spectrum's ROI shapes for the current mode: RGB channel windows, or
// the single XRF ROI window (highlighted while the ROI visualisation is on).
// ``ydom`` overrides the paper span (the four-SDD plots are full height).
function xrfShapes(ydom) {
  if (S.rgbMode) return S.valueMode === "roi" ? rgbBoxShapes(ydom) : [];
  return roiBoxShapes(xrfRoiBox, S.valueMode === "roi", ydom);
}
function xrfAxis(gd) {
  return gd && gd._fullLayout && gd._fullLayout.xaxis ? gd._fullLayout.xaxis : null;
}
function xrfPxToData(gd, clientX) {
  const xa = xrfAxis(gd);
  if (!xa || !xa._length) return null;
  const px = clientX - gd.getBoundingClientRect().left;
  return xa.range[0] + ((px - xa._offset) / xa._length) * (xa.range[1] - xa.range[0]);
}
function xrfDataToPx(gd, v) {
  const xa = xrfAxis(gd);
  if (!xa || !xa._length) return null;
  return xa._offset + ((v - xa.range[0]) / (xa.range[1] - xa.range[0])) * xa._length;
}
// "lo"|"hi" near an edge (resize), "move" strictly inside, null elsewhere.
// In RGB mode the three channel windows are tested (active channel first so
// overlapping windows resolve to the grabbed one) and the hit reports which
// channel it belongs to: { ch: "r"|"g"|"b"|null, part: "lo"|"hi"|"move" }.
function roiBoxesForHit() {
  if (S.rgbMode && S.valueMode === "roi") {
    const order = [S.rgbActive, ...RGB_CH.filter(c => c !== S.rgbActive)];
    const out = [];
    for (const c of order) {
      const roi = rgbChannelRoi(c);
      if (roi) out.push({ ch: c, roi });
    }
    return out;
  }
  return xrfRoiBox ? [{ ch: null, roi: xrfRoiBox.roi }] : [];
}
function roiHitOne(gd, box, px) {
  const pLo = xrfDataToPx(gd, box.roi[0]);
  const pHi = xrfDataToPx(gd, box.roi[1]);
  if (pLo == null || pHi == null) return null;
  const left = Math.min(pLo, pHi), right = Math.max(pLo, pHi);
  const dLo = Math.abs(pLo - px), dHi = Math.abs(pHi - px);
  // The ROI is a thin slice of a wide spectrum, so the box can be only a
  // few px wide - narrower than the edge-grab zone, leaving no interior to
  // grab (a "move" grab got misread as a resize). Shrink the resize zone on
  // narrow boxes so a move strip always survives inside; wide boxes keep
  // the full ROI_GRAB_PX edges.
  const grab = Math.min(ROI_GRAB_PX, (right - left) * 0.35);
  if (Math.min(dLo, dHi) <= grab) return dLo <= dHi ? "lo" : "hi";
  if (px >= left && px <= right) return "move";
  return null;
}
function roiHit(gd, clientX) {
  const px = clientX - gd.getBoundingClientRect().left;
  for (const b of roiBoxesForHit()) {
    const part = roiHitOne(gd, b, px);
    if (part) return { ch: b.ch, part };
  }
  return null;
}
// the box object the current drag is reshaping (channel state or the
// single XRF ROI box)
function roiDragBox() {
  return roiDrag && roiDrag.ch ? S.rgb[roiDrag.ch] : xrfRoiBox;
}
function xrfRoiRelayout() {
  // the ROI window is shared: live-dragging it on any spectrum (single or
  // one of the four SDD plots) re-shapes the box on every visible plot
  const single = $("xrfPlot");
  if (single && single.style.display !== "none")
    Plotly.relayout(single, {
      shapes: xrfShapes(),
      annotations: roiBoxAnnotations(xrfRoiBox, S.valueMode === "roi"),
    });
  if (S.sdd4) {
    const shapes = xrfShapes([0, 1]);
    for (const det of sddList()) {
      const el = $("sdd4plot-" + det);
      if (el) Plotly.relayout(el, { shapes });
    }
  }
  // the heatmap shows the same window as a band on its emission axis:
  // re-shape it live too, so arrow-key nudges track it (cells that already
  // hold a matrix; the rest pick the band up on their own draw)
  if (xrfHeatActive()) {
    const shapes = heatRoiShapes();
    const hp = $("xrfHeatPlot");
    if (hp && hp.style.display !== "none" && hp.data && hp.data.length)
      Plotly.relayout(hp, { shapes });
    for (const det of sddList()) {
      const el = $("xrfHeatPlot-" + det);
      if (el && el.data && el.data.length) Plotly.relayout(el, { shapes });
    }
  }
}
// Keyboard nudge of the ROI window: left/right slide it, up/down resize it
// about its centre; Shift for a coarser step. The base step is one energy
// channel so it matches the spectrum's own resolution element. Called by the
// global arrow-key handler in main.js (works with or without plot focus).
let xrfKbdTimer = null;
// The plot whose x axis the arrow-key nudge clamps against: the focused
// spectrum. In the four-SDD view the single plot is hidden, so any of the
// four (they share one x range) serves as the reference.
function xrfNudgePlot() {
  if (S.sdd4) {
    for (const det of sddList()) {
      const el = $("sdd4plot-" + det);
      if (el && xrfAxis(el)) return el;
    }
  }
  return $("xrfPlot");
}
function xrfRoiNudge(key, coarse) {
  const gd = xrfNudgePlot();
  const xa = xrfAxis(gd);
  if (!xa || !xa._length) return;
  // RGB mode nudges the active channel's window; otherwise the single ROI
  const ch = (S.rgbMode && S.valueMode === "roi") ? S.rgbActive : null;
  const box = ch ? S.rgb[ch] : xrfRoiBox;
  const cur = box && box.roi ? box.roi
            : ch ? rgbChannelRoi(ch)
            : (S.xroi ? S.xroi : null);
  if (!cur) return;
  let d = S.xrfData;
  if (S.sdd4 && !ch) {
    // the channel step should match the detectors on screen
    for (const det of sddList()) {
      const dd = S.sdd4Fit[det] || S.sdd4Raw[det];
      if (dd) { d = dd; break; }
    }
  }
  let chan = 1;
  if (d && d.energy && d.energy.length > 1)
    chan = Math.abs(d.energy[1] - d.energy[0]);
  if (!isFinite(chan) || chan <= 0) chan = 1;
  const step = chan * (coarse ? 10 : 1);
  const r0 = xa.range[0], r1 = xa.range[1], span = r1 - r0;
  const minW = span * 0.005;             // same floor the edge drag uses
  let lo = cur[0], hi = cur[1];
  if (key === "ArrowLeft" || key === "ArrowRight") {
    const w = hi - lo;
    lo += (key === "ArrowRight" ? step : -step);
    lo = Math.min(Math.max(lo, r0), r1 - w);   // keep the window on-axis
    hi = lo + w;
  } else {
    const c = (lo + hi) / 2;
    let w = (hi - lo) + (key === "ArrowUp" ? step : -step);
    w = Math.min(Math.max(w, minW), span);
    lo = c - w / 2; hi = c + w / 2;
    lo = Math.min(Math.max(lo, r0), r1 - w);
    hi = lo + w;
  }
  if (ch) {
    if (!box.roi) box.roi = defaultRgbRoi(box.line) || [lo, hi];
    box.roi = [lo, hi];
    applyRgbGuess(ch);          // the window may have moved onto another line
    xrfRoiRelayout();
    setRgbRoiInputs(ch);
    clearTimeout(xrfKbdTimer);
    xrfKbdTimer = setTimeout(() => { setRgbRoiInputs(ch); rgbMapDebounced(); }, 350);
  } else {
    xrfRoiBox = { roi: [lo, hi] };
    xrfRoiRelayout();
    setXroiInputs(lo, hi);
    clearTimeout(xrfKbdTimer);
    xrfKbdTimer = setTimeout(() => commitXroi(lo, hi), 350);
  }
}
// Bind the ROI-box interaction (edge/move drag + arrow-key nudge + focus)
// to one spectrum plot. Used for the single plot and for each of the four
// SDD plots: the window is shared state, so editing it on any plot moves
// it everywhere (xrfRoiRelayout / redrawXrf fan out).
function roiBindPlot(gd) {
  // Capture phase on purpose: Plotly's own drag handler sits on the
  // subplot's drag layer - a *child* of this node - and starts its
  // box-zoom drag on mousedown. Stopping propagation here, before the
  // event descends, keeps a grab on the ROI box from also drawing a zoom
  // box; a press elsewhere falls through and zooms as usual. (The ROI drag
  // itself lives in this same listener, so it runs either way.)
  gd.addEventListener("mousedown", e => {
    gd.focus({ preventScroll: true });   // arrows act on the focused spectrum
    xrfDown = { x: e.clientX, y: e.clientY, gd };   // for the click hit tests
    const hit = roiHit(gd, e.clientX);
    if (!hit) return;
    e.stopPropagation();
    roiDrag = { ch: hit.ch, part: hit.part, gd };
    if (hit.ch) {
      S.rgbActive = hit.ch;    // grabbed channel becomes active
      // A channel can be drawn from its line's default window (±50 eV)
      // while S.rgb[ch].roi is still null - materialise the displayed
      // window (same as the arrow-key nudge) so dragging reshapes real
      // state instead of dying on the null roi.
      const box = S.rgb[hit.ch];
      if (box && !box.roi) box.roi = defaultRgbRoi(box.line);
    }
    redrawXrf();                         // highlight the active channel box
    gd.style.cursor = hit.part === "move" ? "move" : "ew-resize";
    if (hit.part === "move") {
      const box = roiDragBox();
      const v = xrfPxToData(gd, e.clientX);
      roiDragStart = v == null || !box
        ? null : { x: v, lo: box.roi[0], hi: box.roi[1] };
    }
    e.preventDefault();
  }, true);
  // NOTE: arrow-key nudging is handled by the single global listener in
  // main.js (it covers the focused spectrum too), so there is no
  // per-plot keydown here - two handlers would double the step.
  gd.addEventListener("mousemove", e => {
    if (roiDrag) return;
    const hit = roiHit(gd, e.clientX);
    if (hit) {
      gd.style.cursor = hit.part === "move" ? "move" : "ew-resize";
      return;
    }
    // peak selection lives on the single-detector plot only (its component
    // curves are the shared ones)
    gd.style.cursor =
      (gd === $("xrfPlot") && xrfPeakHit(gd, e.clientX, e.clientY))
        ? "pointer" : "";
  });
}
{
  const windowMove = e => {
    if (!roiDrag) return;
    const g = roiDrag.gd || $("xrfPlot");
    const box = roiDragBox();
    if (!box || !box.roi) return;
    let v = xrfPxToData(g, e.clientX);
    const xa = xrfAxis(g);
    if (v == null || !xa) return;
    v = Math.min(Math.max(v, xa.range[0]), xa.range[1]);
    if (roiDrag.part === "move") {
      // slide the whole box, keeping its width, inside the axis range
      if (!roiDragStart) return;
      const w = roiDragStart.hi - roiDragStart.lo;
      let lo = roiDragStart.lo + (v - roiDragStart.x);
      lo = Math.min(Math.max(lo, xa.range[0]), xa.range[1] - w);
      box.roi = [lo, lo + w];
    } else {
      const minGap = (xa.range[1] - xa.range[0]) * 0.005;
      if (roiDrag.part === "lo") box.roi[0] = Math.min(v, box.roi[1] - minGap);
      else box.roi[1] = Math.max(v, box.roi[0] + minGap);
    }
    xrfRoiRelayout();
    if (roiDrag.ch) setRgbRoiInputs(roiDrag.ch);
    else setXroiInputs(box.roi[0], box.roi[1]);
  };
  const windowUp = e => {
    const down = xrfDown;
    xrfDown = null;
    const moved = down
      ? Math.hypot(e.clientX - down.x, e.clientY - down.y) : 999;
    if (roiDrag) {
      const g = roiDrag.gd || $("xrfPlot");
      const wasClick = moved < 4;      // a click on the box, not a drag
      const box = roiDragBox();
      if (!box || !box.roi) { roiDrag = null; return; }
      const ch = roiDrag.ch;
      roiDrag = null;
      roiDragStart = null;
      g.style.cursor = "";
      // a stationary press only re-shapes nothing: don't refetch, but let
      // the click still select a peak under the box (e.g. O Ka in the
      // default window)
      if (!wasClick) {
        if (ch) {
          applyRgbGuess(ch);    // the drag may have landed on another line
          setRgbRoiInputs(ch);
          clearTimeout(xrfKbdTimer);
          xrfKbdTimer = setTimeout(() => { setRgbRoiInputs(ch); rgbMapDebounced(); }, 350);
        } else {
          commitXroi(box.roi[0], box.roi[1]);
        }
      }
      if (wasClick && g === $("xrfPlot")) {
        const id = xrfPeakHit(g, e.clientX, e.clientY);
        if (id) selectComp(id);
      }
      return;
    }
    if (!down || moved > 4) return;    // not a click
    if (down.gd !== $("xrfPlot")) return;
    const id = xrfPeakHit(down.gd, e.clientX, e.clientY);
    if (id) selectComp(id);
  };
  window.addEventListener("mousemove", windowMove);
  window.addEventListener("mouseup", windowUp);
  roiBindPlot($("xrfPlot"));
}

// ---------------- map interaction ----------------
// client coords -> grid fraction, consistent with drawMap's transform
// (S_base is the map rect in device px - letterboxed equal-aspect, or the
// full plot area for a free-aspect mesh grid; both are rect-relative, so
// this works unchanged for either. The old hover formula ignored the
// rect's offset, so this generalizes it: identical when bx=0, bw=cw)
function mapFrac(e) {
  const rect = canvas.getBoundingClientRect();
  const b = S_base;
  const fx = (e.clientX - rect.left) * (canvas.width / rect.width);
  const fy = (e.clientY - rect.top) * (canvas.height / rect.height);
  return { u: ((fx - b.bx) / b.bw - S.view.ox) / S.view.scale,
           v: ((fy - b.by) / b.bh - S.view.oy) / S.view.scale };
}
function fracXY(u, v) {
  const e0 = S.extent;
  return [e0[0] + u * (e0[1] - e0[0]), e0[3] - v * (e0[3] - e0[2])];
}
function regionQ() {
  if (S.mroi) return `&mroi=${S.mroi.join(",")}`;
  if (S.mpoly) return "&mpoly=" + S.mpoly
    .map(p => p[0].toFixed(4) + "," + p[1].toFixed(4)).join(";");
  return "";
}
function eroiQ() { return S.eroi ? `&eroi=${S.eroi[0]},${S.eroi[1]}` : ""; }
