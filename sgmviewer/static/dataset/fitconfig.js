"use strict";

// ---------------- fit-configuration window (phase E) ----------------
// /static/fitconfig.html?scan=<id>[&det=<det>][&ev=<ev>] — the periodic
// table of library elements (greyed when this scan's excitation energy
// cannot reach their absorption edge), the trial fit with per-line start
// intensities, and the saved per-scan configurations.
//
// Deliberately a preview only: the trial fit runs through the dedicated
// /fit_trial endpoint with optional Tikhonov-style start priors; the
// production spectrum fit and the per-pixel map fit stay plain NNLS until
// the user presses "run fit" on the dataset page (XRF_VIEWER_PLAN.md Phase
// E). Nothing here ever writes to scan data.
//
// Sync with the dataset page: one BroadcastChannel ("sgm-fitconfig"); every
// message carries its source ("popup" | "main") and the receiver applies
// but never rebroadcasts, so messages cannot loop. The selection also goes
// to localStorage (the same keys the dataset page writes) so a reload of
// either window seeds from what the other last showed.

const $ = id => document.getElementById(id);
// Energies carry at most two decimals (same convention as the dataset page)
function fmtEv(v) { return String(+(+v).toFixed(2)); }

const Q = new URLSearchParams(location.search);
const SCAN = Q.get("scan");
let DET = Q.get("det") || "";
let EV = Q.get("ev") != null && isFinite(parseFloat(Q.get("ev")))
  ? parseFloat(Q.get("ev")) : null;

async function api(path, opts = {}) {
  const init = { headers: { Accept: "application/json" }, ...opts };
  if (init.body != null && typeof init.body !== "string") {
    init.body = JSON.stringify(init.body);
    init.headers["Content-Type"] = "application/json";
  }
  const r = await fetch(path, init);
  if (!r.ok) {
    let detail = `${r.status} ${r.statusText}`;
    try {
      const j = await r.json();
      if (j && j.detail)
        detail = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail);
    } catch { /* keep the status text */ }
    const err = new Error(detail);
    err.status = r.status;
    throw err;
  }
  return r.json();
}

function toast(msg, kind) {
  const box = $("toasts");
  if (!box) return;
  const t = document.createElement("div");
  t.className = "toast" + (kind ? " " + kind : "");
  const s = document.createElement("span");
  s.textContent = msg;
  t.appendChild(s);
  box.appendChild(t);
  setTimeout(() => t.remove(), 4200);
}

// ---------------- periodic-table layout ----------------
// All 118 elements in atomic-number order; positions follow the standard
// layout with the f-block (La–Lu, Ac–Lr) pulled out to rows 9–10 at
// columns 3–17 (the main table's group-3 cells carry a pointer label).
const SYMBOLS = ("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar " +
  "K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr " +
  "Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe " +
  "Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu " +
  "Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn " +
  "Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr " +
  "Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og").split(" ");

function ptPos(z) {                       // z = atomic number, 1-based
  if (z === 1) return [1, 1];
  if (z === 2) return [1, 18];
  if (z <= 4) return [2, z - 2];
  if (z <= 10) return [2, z + 8];
  if (z <= 12) return [3, z - 10];
  if (z <= 18) return [3, z];
  if (z <= 36) return [4, z - 18];
  if (z <= 54) return [5, z - 36];
  if (z <= 56) return [6, z - 54];
  if (z <= 71) return [9, z - 54];        // lanthanides: row 9, cols 3–17
  if (z <= 86) return [6, z - 68];
  if (z <= 88) return [7, z - 86];
  if (z <= 103) return [10, z - 86];      // actinides: row 10, cols 3–17
  return [7, z - 100];
}

// Model features (same ids/labels/titles as the dataset page's picker)
const FIT_FEATURES = [
  { id: "ELASTIC", label: "Elastic scatter", title: "Elastic scatter peaks at excitation harmonics" },
  { id: "BACKGROUND", label: "Background", title: "Smooth non-negative background" },
  { id: "NOISE", label: "Noise", title: "Low-channel noise / pile-up continuum model" },
  { id: "PILEUP", label: "Pile-up", title: "Pulse pile-up peaks (sum peaks)" },
];
const FEAT_ORDER = FIT_FEATURES.map(f => f.id);

// ---------------- state ----------------
const st = {
  cat: null,            // /api/fit_lines (+ ?ev= excitation info)
  elLines: {},          // element symbol -> [line names] (catalog order)
  elColor: {},          // element symbol -> css color
  lines: new Set(),     // selected emission lines
  feats: new Set(),     // selected model features
  starts: {},           // line -> start-intensity multiplier (UI 0–3)
  yscale: "log",
  plainAmps: {},        // last plain-fit amplitudes (the x1.0 baseline)
  trial: null,          // last trial-fit response
  suggest: new Set(),   // elements the Phase C peak report assigned
  saved: {},            // saved configs for this scan {name: cfg}
  tplRows: [],          // template rows (all visible scans, newest first)
};

let refitTimer = null;
let refitSeq = 0;

// ---------------- broadcast channel ----------------
const bc = ("BroadcastChannel" in window)
  ? new BroadcastChannel("sgm-fitconfig") : null;
function bcPost(msg) {
  if (bc) bc.postMessage(Object.assign({ src: "popup", scan: SCAN }, msg));
}
if (bc) bc.onmessage = (ev) => {
  const m = ev.data;
  // never react to our own broadcasts, nor to another scan's window. The
  // dataset page only ever sends yscale (selection edits start here).
  if (!m || m.src !== "main" || String(m.scan) !== String(SCAN)) return;
  if (m.type === "yscale") setYscale(m.yscale, false);
};

// ---------------- helpers ----------------
function catalogOrder() { return (st.cat && st.cat.order) || []; }
function knownLines() { return new Set(catalogOrder()); }
function linesOf(el) { return st.elLines[el] || []; }

function elementColor(el) { return st.elColor[el] || "#c8d2e4"; }

// component curve colour/dash: element lines get the element's colour;
// scatter / pile-up / background / noise get the dataset page's conventions
function compStyle(nm) {
  if (/^PUE\d+_/.test(nm)) return { color: "#c9d4ea", dash: "dash" };
  if (/^PU_/.test(nm)) return { color: "#e39ab5", dash: "dot" };
  if (nm === "BACKGROUND") return { color: "#8291ad", dash: "dot" };
  if (nm === "NOISE") return { color: "#6b7a99", dash: "dot" };
  return { color: elementColor(nm.split("_")[0]), dash: "solid" };
}
function compLabel(nm) {
  let m;
  if ((m = nm.match(/^PUE(\d)_(.)$/))) return `elastic ${m[1]}× +${m[2]}`;
  if ((m = nm.match(/^PU_(..)$/))) return `pile-up ${m[1][0]}+${m[1][1]}`;
  if (nm === "BACKGROUND" || nm === "NOISE") return nm.toLowerCase();
  return nm.replace("_", " ");
}

// log y: sub-count channels are nulled (plotly would otherwise autorange to
// the ~1e-30 component tails and squash the peaks); linear: raw counts.
function tyv(arr) {
  if (st.yscale === "linear") return arr;
  return arr.map(v => (v > 0.5 ? v : null));
}
function trialYAxis(d) {
  const pos = d.data.filter(v => v > 0.5);
  if (st.yscale === "linear") {
    const hi = pos.length ? Math.max(...pos) : 1;
    return { title: { text: "counts" }, type: "linear", range: [0, hi * 1.15],
             gridcolor: "#2a3450", zeroline: false };
  }
  const yLo = pos.length ? Math.log10(Math.max(Math.min(...pos), 0.5) * 0.7) : -3;
  const yHi = pos.length ? Math.log10(Math.max(...pos) * 2.5) : 3;
  return { title: { text: "counts (log)" }, type: "log", range: [yLo, yHi],
           gridcolor: "#2a3450", zeroline: false };
}

function setFitNote(txt) { $("fitNote").textContent = txt || ""; }

// ---------------- periodic table ----------------
function renderTable() {
  const grid = $("ptGrid");
  grid.innerHTML = "";
  const ex = st.cat && st.cat.excitation;      // {ev, tolerance_ev, elements}
  for (let z = 1; z <= SYMBOLS.length; z++) {
    const el = SYMBOLS[z - 1];
    const [r, c] = ptPos(z);
    const ln = linesOf(el);
    const cell = document.createElement("button");
    cell.className = "ptCell";
    cell.style.gridRow = r;
    cell.style.gridColumn = c;
    const sym = document.createElement("span");
    sym.className = "sym";
    sym.textContent = el;
    cell.appendChild(sym);
    if (ln.length) {
      const shl = document.createElement("span");
      shl.className = "shl";
      // Fe_La -> "Lα"
      shl.textContent = ln[0].split("_")[1].replace("a", "α").replace("b", "β");
      cell.appendChild(shl);
    }
    const info = ex && ex.elements ? ex.elements[el] : null;
    const selected = ln.length > 0 && ln.every(x => st.lines.has(x));
    if (!ln.length) {
      // no emission line in the fit library: shown, disabled
      cell.classList.add("ptNone");
      cell.disabled = true;
      cell.title = `${el} — no emission line in the fit library.`;
    } else if (info && !info.fundamental) {
      // has a line but this scan's fundamental cannot reach its edge:
      // greyed with the reason, still selectable (harmonics / Phase C
      // evidence can matter)
      cell.classList.add("ptGrey");
      const ord = info.order != null
        ? `${info.order}× (${fmtEv(info.order * ex.ev)} eV)`
        : "none up to 5×";
      cell.title =
        `${el} — ${ln.map(x => `${x} at ${fmtEv(st.cat.lines[x].energy)} eV`).join(", ")}.\n` +
        `The ${fmtEv(ex.ev)} eV fundamental cannot reach the ${el} edge ` +
        `at ${fmtEv(info.edge)} eV (allowance ${fmtEv(ex.tolerance_ev)} eV).\n` +
        `Lowest reaching harmonic: ${ord}. Greyed, but still selectable.`;
    } else {
      cell.title =
        `${el} — ${ln.map(x => `${x} at ${fmtEv(st.cat.lines[x].energy)} eV`).join(", ")}.\n` +
        (ex && info ? `Excitable at ${fmtEv(ex.ev)} eV (edge ${fmtEv(info.edge)} eV).\n` : "") +
        `Click to ${selected ? "deselect" : "select"}.`;
    }
    if (selected) cell.classList.add("ptSel");
    if (st.suggest.has(el)) {
      const star = document.createElement("span");
      star.className = "sug";
      star.textContent = "★";
      cell.appendChild(star);
      cell.title += "\n★ assigned by the Phase C peak report.";
    }
    if (ln.length) {
      cell.addEventListener("click", () => {
        // toggle every line of this element (the library has one line per
        // element today, but stay generic)
        const all = ln.every(x => st.lines.has(x));
        for (const x of ln) { if (all) st.lines.delete(x); else st.lines.add(x); }
        afterSelectionChanged();
      });
    }
    grid.appendChild(cell);
  }
  // group-3 pointers to the pulled-out f-block rows
  for (const [r, txt, tip] of [
    [6, "57–71", "lanthanides — row below"],
    [7, "89–103", "actinides — row below"],
  ]) {
    const p = document.createElement("div");
    p.className = "ptPtr";
    p.style.gridRow = r;
    p.style.gridColumn = 3;
    p.textContent = txt;
    p.title = tip;
    grid.appendChild(p);
  }
  $("evNote").textContent = ex
    ? `at ${fmtEv(ex.ev)} eV excitation — greyed: fundamental below edge ` +
      `(allowance ${fmtEv(ex.tolerance_ev)} eV)`
    : "no single excitation energy — excitability not evaluated";
}

function renderFeatures() {
  const row = $("featRow");
  row.innerHTML = "";
  for (const f of FIT_FEATURES) {
    const b = document.createElement("button");
    b.className = "featChip" + (st.feats.has(f.id) ? " on" : "");
    b.textContent = f.label;
    b.title = f.title;
    b.addEventListener("click", () => {
      if (st.feats.has(f.id)) st.feats.delete(f.id); else st.feats.add(f.id);
      afterSelectionChanged();
    });
    row.appendChild(b);
  }
}

// selection changed here: re-render, persist, tell the dataset page, refit
function afterSelectionChanged() {
  renderTable();
  renderFeatures();
  renderSliders();
  persistSelection();
  bcPost({ type: "selection", lines: [...st.lines], features: [...st.feats] });
  scheduleRefit();
}

function persistSelection() {
  try {
    localStorage.setItem("sgm-fitcfg-sel-" + SCAN, JSON.stringify({
      lines: catalogOrder().filter(x => st.lines.has(x)),
      features: FEAT_ORDER.filter(f => st.feats.has(f)),
    }));
  } catch { /* private mode: seeding is best-effort */ }
}

// ---------------- y axis ----------------
function updateYscaleButtons() {
  $("yscaleLog").classList.toggle("on", st.yscale !== "linear");
  $("yscaleLin").classList.toggle("on", st.yscale === "linear");
}
function setYscale(mode, broadcast = true) {
  st.yscale = mode === "linear" ? "linear" : "log";
  updateYscaleButtons();
  try { localStorage.setItem("sgm-yscale", st.yscale); } catch { /* private */ }
  if (st.trial) drawTrial(st.trial);
  if (broadcast) bcPost({ type: "yscale", yscale: st.yscale });
}
$("yscaleLog").addEventListener("click", () => setYscale("log"));
$("yscaleLin").addEventListener("click", () => setYscale("linear"));

// ---------------- start-intensity sliders ----------------
// Multiplier of the plain-fit amplitude per line (the auto-estimated start).
// UI range 0–3 (a start beyond that is a different fit, not a nudge); the
// server accepts up to 100, so loaded templates may show values above the
// slider — the text keeps the true number and dragging brings it back.
function renderSliders() {
  const box = $("startRows");
  box.innerHTML = "";
  const sel = catalogOrder().filter(x => st.lines.has(x));
  if (!sel.length) {
    box.innerHTML = `<div class="dim" style="font-size:var(--fs-xs)">` +
      `select elements in the table to set start intensities</div>`;
    $("startNote").textContent = "";
    return;
  }
  let nSteered = 0;
  for (const ln of sel) {
    const m = st.starts[ln] != null ? st.starts[ln] : 1;
    if (Math.abs(m - 1) > 1e-9) nSteered++;
    const row = document.createElement("div");
    row.className = "startRow";
    const lab = document.createElement("span");
    lab.innerHTML = `<span style="display:inline-block;width:9px;height:9px;` +
      `border-radius:2px;background:${elementColor(ln.split("_")[0])};` +
      `margin-right:5px"></span>`;
    lab.appendChild(document.createTextNode(compLabel(ln)));
    lab.title = `${ln} at ${fmtEv(st.cat.lines[ln].energy)} eV`;
    const rng = document.createElement("input");
    rng.type = "range";
    rng.min = "0"; rng.max = "3"; rng.step = "0.05";
    rng.value = String(Math.min(Math.max(m, 0), 3));
    rng.title = "start-intensity multiplier (×1.00 = plain NNLS amplitude)";
    const val = document.createElement("span");
    val.className = "val";
    val.textContent = m.toFixed(2) + "×";
    rng.addEventListener("input", () => {
      const v = parseFloat(rng.value);
      st.starts[ln] = v;
      val.textContent = v.toFixed(2) + "×";
      nSteered = sel.filter(x => Math.abs((st.starts[x] != null ? st.starts[x] : 1) - 1) > 1e-9).length;
      $("startNote").textContent = startNoteText(sel.length, nSteered);
      scheduleRefit();
    });
    row.appendChild(lab);
    row.appendChild(rng);
    row.appendChild(val);
    box.appendChild(row);
  }
  $("startNote").textContent = startNoteText(sel.length, nSteered);
}
function startNoteText(n, steered) {
  return steered
    ? `${steered} of ${n} starts differ from ×1 — the trial fit is steered; ` +
      `×1.00 everywhere reproduces the plain fit exactly`
    : `${n} starts, all ×1.00 — the trial fit equals the plain NNLS fit`;
}
function scaleAll(factor) {
  for (const ln of catalogOrder()) {
    if (!st.lines.has(ln)) continue;
    const m = st.starts[ln] != null ? st.starts[ln] : 1;
    st.starts[ln] = Math.min(Math.max(m * factor, 0), 100);
  }
  renderSliders();
  scheduleRefit();
}
$("scaleHalf").addEventListener("click", () => scaleAll(0.5));
$("scaleDbl").addEventListener("click", () => scaleAll(2));
$("startReset").addEventListener("click", () => {
  for (const ln of [...st.lines]) st.starts[ln] = 1;
  renderSliders();
  scheduleRefit();
});

// ---------------- trial fit ----------------
function scheduleRefit() {
  clearTimeout(refitTimer);
  refitTimer = setTimeout(refit, 350);
}

async function refit() {
  const seq = ++refitSeq;
  const lines = catalogOrder().filter(x => st.lines.has(x));
  const features = FEAT_ORDER.filter(f => st.feats.has(f));
  if (!lines.length && !features.length) {
    st.trial = null;
    Plotly.react("trialPlot", [], {
      paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
      font: { color: "#d7deec", size: 11 },
      xaxis: { visible: false }, yaxis: { visible: false },
      annotations: [{ text: "select elements or features to trial-fit",
                      showarrow: false, font: { color: "#8291ad" } }],
      margin: { l: 40, r: 10, t: 10, b: 10 },
    }, { responsive: true, displaylogo: false });
    setFitNote("nothing selected");
    return;
  }
  // start priors: multiplier × the plain-fit amplitude, sent only where it
  // deviates from ×1 (the priors' identity property makes ×1.00 a no-op)
  const priors = {};
  for (const ln of lines) {
    const m = st.starts[ln] != null ? st.starts[ln] : 1;
    const base = st.plainAmps[ln];
    if (base != null && base > 0 && Math.abs(m - 1) > 1e-9) priors[ln] = m * base;
  }
  const body = { det: DET, ev: EV, lines, features };
  if (Object.keys(priors).length) body.priors = priors;
  setFitNote("fitting…");
  let r;
  try {
    r = await api(`/api/dataset/${SCAN}/fit_trial`, { method: "POST", body });
  } catch (e) {
    if (seq !== refitSeq) return;
    setFitNote("trial fit failed");
    toast("trial fit failed: " + e.message, "error");
    return;
  }
  if (seq !== refitSeq) return;      // a newer refit superseded this one
  st.plainAmps = r.plain_amps || {};
  st.trial = r;
  drawTrial(r);
}

function drawTrial(r) {
  const traces = [];
  traces.push({ x: r.energy, y: tyv(r.data), name: "data (sum)",
                mode: "markers", marker: { size: 3, color: "#c8d2e4" },
                xaxis: "x", yaxis: "y" });
  const selEls = new Set(r.fit_lines.map(x => x.split("_")[0]));
  for (const nm of r.lines) {
    if (!(r.amps[nm] > 0)) continue;      // nothing to draw at zero amplitude
    const cs = compStyle(nm);
    const isFeat = !selEls.has(nm.split("_")[0]);
    traces.push({ x: r.energy, y: tyv(r.components[nm]), name: compLabel(nm),
                  mode: "lines", showlegend: !isFeat,
                  line: { color: cs.color, width: 1.6, dash: cs.dash },
                  xaxis: "x", yaxis: "y",
                  hovertemplate: compLabel(nm) + " %{x:.0f} eV<extra></extra>" });
  }
  traces.push({ x: r.energy, y: tyv(r.model), name: "fit", mode: "lines",
                line: { color: "#ffffff", width: 2 }, xaxis: "x", yaxis: "y" });
  const resid = r.data.map((v, i) => v - r.model[i]);
  traces.push({ x: r.energy, y: resid, name: "residual", mode: "lines",
                line: { color: "#67d3a5", width: 1 }, xaxis: "x", yaxis: "y2" });
  const era = r.era && r.era !== "current" ? " · pre-2026-07-01 layout" : "";
  setFitNote(`χ²/dof ${r.chi2.toFixed(2)} · ${r.detector}${era}` +
    (r.excitation != null ? ` · ${fmtEv(r.excitation)} eV excitation` : "") +
    ` · ${r.n} px · ${r.fit_lines.length} lines` +
    (Object.keys(st.starts).some(k => st.lines.has(k) &&
        Math.abs((st.starts[k] != null ? st.starts[k] : 1) - 1) > 1e-9)
      ? " · steered" : ""));
  Plotly.react("trialPlot", traces, {
    paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
    font: { color: "#d7deec", size: 11 },
    margin: { l: 70, r: 16, t: 30, b: 44 },
    xaxis: { title: { text: "energy (eV)" }, gridcolor: "#2a3450",
             zeroline: false, anchor: "y2" },
    yaxis: Object.assign(trialYAxis(r), { domain: [0.28, 1] }),
    yaxis2: { title: { text: "residual" }, gridcolor: "#2a3450",
              zeroline: false, domain: [0, 0.16] },
    showlegend: true,
    legend: { orientation: "h", yanchor: "bottom", y: 1.01, x: 0,
              font: { size: 10 } },
    // keep the user's zoom across refits
    uirevision: "trial",
    dragmode: false,
  }, { responsive: true, displaylogo: false });
}

// ---------------- saved configurations ----------------
function renderSavedChips() {
  const box = $("cfgChips");
  box.innerHTML = "";
  const names = Object.keys(st.saved).sort();
  if (!names.length) {
    box.innerHTML = `<span class="dim" style="font-size:var(--fs-xs)">` +
      `nothing saved for this scan yet</span>`;
    return;
  }
  for (const name of names) {
    const cfg = st.saved[name];
    const chip = document.createElement("span");
    chip.className = "cfgChip";
    if (cfg.note) chip.title = cfg.note;
    const load = document.createElement("button");
    load.className = "load";
    load.textContent = name;
    load.title = `load "${name}" into the editor ` +
      `(${(cfg.elements || []).length} lines, ` +
      `${(cfg.features || []).length} features` +
      `${cfg.note ? "; " + cfg.note : ""}) — saving stays explicit`;
    load.addEventListener("click", () => applyConfig(cfg, true));
    const del = document.createElement("button");
    del.className = "del";
    del.textContent = "×";
    del.title = `delete "${name}"`;
    del.addEventListener("click", async () => {
      try {
        await api(`/api/dataset/${SCAN}/fitconfig/${encodeURIComponent(name)}`,
                  { method: "DELETE" });
        toast(`deleted "${name}"`, "success");
        // tell the dataset page the name it shows is gone (it only ever
        // learns names through this channel)
        bcPost({ type: "deleted", name });
        await Promise.all([loadSaved(), loadTemplates()]);
      } catch (e) { toast("delete failed: " + e.message, "error"); }
    });
    chip.appendChild(load);
    chip.appendChild(del);
    box.appendChild(chip);
  }
}

// Load a saved config / template into the editor. The selection is applied
// and broadcast to the dataset page; the y scale follows the config (also
// broadcast); saving stays a separate, explicit action.
function applyConfig(cfg, prefName) {
  const known = knownLines();
  st.lines = new Set((cfg.elements || []).filter(x => known.has(x)));
  st.feats = new Set((cfg.features || []).filter(f => FEAT_ORDER.includes(f)));
  st.starts = Object.assign({}, cfg.starts || {});
  if (cfg.yscale === "log" || cfg.yscale === "linear") setYscale(cfg.yscale);
  if (prefName) $("cfgName").value = cfg.name || "";
  renderTable();
  renderFeatures();
  renderSliders();
  persistSelection();
  bcPost({ type: "selection", lines: [...st.lines], features: [...st.feats] });
  scheduleRefit();
}

async function loadSaved() {
  try {
    const r = await api(`/api/dataset/${SCAN}/fitconfig`);
    st.saved = (r && r.configs) || {};
  } catch { st.saved = {}; }
  renderSavedChips();
}

async function loadTemplates() {
  const sel = $("tplSel");
  try {
    const r = await api("/api/fitconfig/templates");
    st.tplRows = (r && r.configs) || [];
  } catch { st.tplRows = []; }
  sel.innerHTML = "";
  const ph = document.createElement("option");
  ph.value = "";
  ph.textContent = "— pick a saved configuration from any scan —";
  sel.appendChild(ph);
  st.tplRows.forEach((cfg, i) => {
    const o = document.createElement("option");
    o.value = String(i);
    const where = (cfg.project ? "prj" + cfg.project + " · " : "") +
      (cfg.scan_name || "scan " + cfg.scan_id);
    o.textContent = `${where} · ${cfg.name}`;
    o.title = (cfg.note ? cfg.note + "\n" : "") +
      `${(cfg.elements || []).length} lines, ` +
      `${(cfg.features || []).length} features · saved ` +
      (cfg.created_at || "").slice(0, 10);
    sel.appendChild(o);
  });
}
$("tplSel").addEventListener("change", () => {
  const i = parseInt($("tplSel").value, 10);
  if (!isFinite(i) || !st.tplRows[i]) return;
  applyConfig(st.tplRows[i], false);
  toast(`template "${st.tplRows[i].name}" loaded into the editor`, "success");
});

$("cfgSave").addEventListener("click", async () => {
  const name = $("cfgName").value.trim();
  if (!name) { toast("give the configuration a name first", "error"); return; }
  const body = {
    name,
    elements: catalogOrder().filter(x => st.lines.has(x)),
    features: FEAT_ORDER.filter(f => st.feats.has(f)),
    // starts keys must be a subset of the selection (server-validated)
    starts: Object.fromEntries(
      Object.entries(st.starts).filter(([k]) => st.lines.has(k))),
    yscale: st.yscale,
    note: $("cfgNote").value.trim() || null,
  };
  try {
    await api(`/api/dataset/${SCAN}/fitconfig`, { method: "POST", body });
    toast(`saved "${name}"`, "success");
    bcPost({ type: "saved", name });
    $("cfgNote").value = "";
    await Promise.all([loadSaved(), loadTemplates()]);
  } catch (e) { toast("save failed: " + e.message, "error"); }
});

// ---------------- Phase C suggestions ----------------
// The peak report's element assignments badge the table (★). Best-effort:
// an uncalibrated detector or a missing report simply shows no badges.
async function loadSuggestions() {
  try {
    const q = `det=${encodeURIComponent(DET)}` + (EV != null ? `&ev=${EV}` : "");
    const r = await api(`/api/dataset/${SCAN}/peaks?${q}`);
    st.suggest = new Set(((r && r.elements) || [])
      .map(e => (typeof e === "string" ? e : e.element)));
    renderTable();
  } catch { /* no report: no badges */ }
}

// ---------------- selection seeding ----------------
// Precedence mirrors the dataset page: what the page last showed
// (localStorage seed) > the per-scan element guess > the server defaults.
async function seedSelection() {
  try {
    const raw = localStorage.getItem("sgm-fitcfg-sel-" + SCAN);
    if (raw) {
      const m = JSON.parse(raw);
      if (m && Array.isArray(m.lines)) {
        const known = knownLines();
        st.lines = new Set(m.lines.filter(x => known.has(x)));
        st.feats = new Set((m.features || []).filter(f => FEAT_ORDER.includes(f)));
        if (st.lines.size || st.feats.size) {
          renderTable(); renderFeatures();
          return;
        }
      }
    }
  } catch { /* corrupt seed: fall through */ }
  try {
    const g = await api(`/api/dataset/${SCAN}/element_guess`);
    if (g && g.lines && g.lines.length) {
      const known = knownLines();
      st.lines = new Set(g.lines.map(r => r.line).filter(x => known.has(x)));
      st.feats = new Set(FEAT_ORDER);
      renderTable(); renderFeatures();
      return;
    }
  } catch { /* no guess available */ }
  const def = new Set((st.cat && st.cat.default) || []);
  st.lines = new Set(catalogOrder().filter(x => def.has(x)));
  st.feats = new Set(((st.cat && st.cat.features) || []).filter(f => def.has(f)));
  renderTable(); renderFeatures();
}

// ---------------- init ----------------
async function init() {
  if (!SCAN) {
    document.body.innerHTML =
      `<p style="padding:24px">missing ?scan= parameter — open this window ` +
      `from the dataset page ("Configure fit…").</p>`;
    return;
  }
  // y scale seed (the dataset page writes it on every change)
  let ys = null;
  try { ys = localStorage.getItem("sgm-yscale"); } catch { /* private */ }
  st.yscale = ys === "linear" ? "linear" : "log";
  updateYscaleButtons();

  // line catalog + (with ?ev=) per-element excitation info
  try {
    st.cat = await api("/api/fit_lines" + (EV != null ? `?ev=${EV}` : ""));
  } catch (e) {
    toast("cannot load the fit-line catalog: " + e.message, "error");
    return;
  }
  // element index + a stable colour per library element
  st.elLines = {};
  for (const nm of catalogOrder()) {
    const el = nm.split("_")[0];
    (st.elLines[el] = st.elLines[el] || []).push(nm);
  }
  const palette = ["#e37a7a", "#67d3a5", "#4fa3e3", "#e3d34f", "#9a67d3",
                   "#e3a56a", "#6ab7e3", "#d3679a", "#7ae3b8", "#b8d367",
                   "#e3b84f", "#8f9fe3", "#7ad3e3", "#d37ae3", "#a5e36a",
                   "#e36a9a", "#6ae3c8", "#b867e3"];
  Object.keys(st.elLines).sort().forEach((el, i) => {
    st.elColor[el] = palette[i % palette.length];
  });

  // scan info: breadcrumbs + detector sanity
  let info = null;
  try { info = await api(`/api/dataset/${SCAN}/info`); } catch { /* optional */ }
  $("crumbs").textContent = `scan ${SCAN}` +
    (info && info.scan_name ? ` · ${info.scan_name}` : "");
  if (info && Array.isArray(info.detectors) && info.detectors.length) {
    if (DET && !info.detectors.includes(DET)) {
      toast(`detector ${DET} is not in this scan — falling back`, "error");
      DET = "";
    }
    if (!DET)
      DET = info.detectors.find(d => String(d).startsWith("sdd")) ||
            info.detectors[0];
  }
  if (!DET) DET = "sdd3";
  const exc = (st.cat.excitation && st.cat.excitation.ev != null)
    ? st.cat.excitation.ev : (info && info.excitation != null ? info.excitation : null);
  $("scanInfo").textContent =
    `${DET}${info && info.kind ? " · " + info.kind : ""}` +
    (exc != null ? ` · ${fmtEv(exc)} eV excitation` : "") +
    (EV == null && info && info.kind === "stack"
      ? " · all energies summed" : "");

  renderTable();
  renderFeatures();
  await seedSelection();
  renderSliders();
  loadSaved();
  loadTemplates();
  loadSuggestions();
  scheduleRefit();
}

init();