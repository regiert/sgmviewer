"use strict";

// ---------------- phase G: automatic detector energy calibration tab ----------------
// The four SDDs view the same sample, so the element lines must land at the
// same energy in all of them. /calibration/auto runs the assignment-free
// cross-detector consensus (sgmcore.calibevidence) and applies a detector's
// estimate only when it is trusted; detectors without trusted evidence keep
// their stored calibration - labelled unverified, never ok - and the reason
// is shown. The applied values feed every energy conversion of the scan -
// spectra, peak assignment, ROI channels, map fits. Nothing is ever written
// to the scan data or the stored detector profiles. This tab keeps everything
// visible: what was applied, why, and the per-line residuals before/after,
// the four spectra overlaid on one set of axes (the direct visual comparison
// the cross-detector check is built on), plus a peak-agreement table -
// element lines in every detector, elastic/Compton rows only where the
// geometry allows them (the scatter-free detector never sees elastics and is
// never counted as missing one).

const CAL_STATE_COL = { "ok": "#57d68d", "inferred": "#6ab7ff",
                        "unverified": "#ffd37a", "suspect": "#ff5252",
                        "cannot tell": "#8291ad" };

// Phase G dot semantics (CALIBRATION_PLAN.md 4.6): a detector is "ok" only
// when its applied value is evidence-backed (source "own"); an epoch-inherited
// value (G3) reads "inferred"; a stored fallback is "unverified" - never "ok"
// - and a detector the cross-detector check flags suspect while uncorrected
// reads "suspect".
function calDetState(dc, repDet) {
  if (dc.applied) return dc.source === "epoch" ? "inferred" : "ok";
  if ((repDet && repDet.state) === "suspect") return "suspect";
  return "unverified";
}

// The determination always runs at the scan's canonical energy (the server's
// resolution: the scan's excitation, the middle completed energy of a stack,
// the name-parsed energy) - never at the transiently selected one, so the
// result is deterministic per scan and a recheck cannot flip a borderline
// decision just because a different energy point is on screen.

// residual (eV) of one line under a given gain/offset: true energy minus the
// energy the calibration assigns to that sub-channel.
// energy = offset + gain*ch (same linear convention as sgmcore.detectors).
function calibResidual(trueEv, ch, gain, offset) {
  return trueEv - (offset + gain * ch);
}

// a peak's energy under the applied calibration: the determination report
// carries energies measured under the *stored* profiles, so re-map each one
// through the decision's gain/offset via its vertex channel (the residual's
// `channel`). Detectors whose stored calibration was kept map to themselves.
function calAppliedEnergy(detRec, dec, ev) {
  if (ev == null || !isFinite(ev)) return null;
  if (!dec || !dec.applied || dec.gain == null || dec.offset == null ||
      !detRec || !detRec.current_gain)
    return ev;                       // stored kept: the measured energy stands
  const ch = (ev - detRec.current_offset) / detRec.current_gain;
  return dec.offset + dec.gain * ch;
}

async function loadCalibAuto(refresh) {
  const body = $("calBody");
  if (!(S.info && S.info.detectors)) return;
  if (!S.info.detectors.some(d => d.startsWith("sdd"))) return;  // no SDD: no check
  let before = S.calibAuto ? JSON.stringify(S.calibAuto.applied || {}) : null;
  setCalDot(null);
  if (body && !S.calibAuto)
    body.innerHTML = `<div class="dim" style="font-size:12px">determining the
      cross-detector calibration…</div>`;
  try {
    const q = new URLSearchParams();
    if (refresh) q.set("refresh", "1");
    S.calibAuto = await api(`/api/dataset/${SCAN_ID}/calibration/auto` +
                            (q.toString() ? `?${q}` : ""));
  } catch (e) {
    if (S.calibAuto && !S.calibAuto.error) {
      // a recheck failed: keep the previous determination on screen
      if (window.toast) window.toast(`calibration recheck failed: ${e.message}`,
                                     "error");
      return;
    }
    // uncalibrated era / no lines: stay quiet, the tab says why if opened
    S.calibAuto = { error: e.message };
    renderCalibTab();
    return;
  }
  renderCalibTab();
  // refresh the spectra/peaks only when the applied calibration moved under
  // them: an explicit recheck that changed the applied map, or a first access
  // whose determination this very request created (the spectra fetched at
  // boot ran before it existed). A cached determination is already in force
  // for every energy conversion - the web layer registers it - so those
  // spectra need no re-fetch.
  const appliedAny = Object.keys(S.calibAuto.applied || {}).length > 0;
  const after = JSON.stringify(S.calibAuto.applied || {});
  const changed = before !== null && before !== after;
  const firstAccess = before === null && S.calibAuto.determined_now
                      && appliedAny;
  if (changed || firstAccess) {
    peakReportKey = null;
    loadXrfSum();
    if (window.toast) window.toast("calibration applied - spectra refreshed",
                                   "success");
  }
}

function setCalDot(state) {
  const dot = $("calDot");
  if (!dot) return;
  dot.hidden = false;
  dot.style.background = CAL_STATE_COL[state] || "#8291ad";
  dot.title = state
    ? `detector energy calibration: ${state}`
    : "detector energy calibration: checking…";
}

function renderCalibTab() {
  const body = $("calBody"), summ = $("calSummary");
  if (!body) return;
  const j = S.calibAuto;
  if (!j || j.error || !j.decisions || !Object.keys(j.decisions).length) {
    setCalDot(null);
    if (summ) { summ.textContent = ""; summ.title = ""; }
    body.innerHTML = j && j.error
      ? `<div class="dim" style="font-size:12px">no automatic calibration:
         ${String(j.error).replace(/</g, "&lt;")}<br>
         <span style="font-size:11px">the scan keeps its stored detector
         calibration.</span></div>`
      : `<div class="dim" style="font-size:12px">no automatic calibration
         yet.</div>`;
    return;
  }
  const dec = j.decisions, rep = j.report || {};
  const dets = (rep.detectors || []).map(d => d.det)
    .filter(d => dec[d]).concat(
      Object.keys(dec).filter(d => !(rep.detectors || []).some(x => x.det === d)));
  const recByDet = {};
  for (const d of (rep.detectors || [])) recByDet[d.det] = d;
  const nApp = dets.filter(d => dec[d].applied).length;
  const states = dets.map(d => calDetState(dec[d], recByDet[d]));
  const rank = { suspect: 3, unverified: 2, inferred: 1, ok: 0 };
  const worst = states.reduce((a, s) =>
    (rank[s] || 0) > (rank[a] || 0) ? s : a, "ok");
  setCalDot(worst);
  if (summ) {
    summ.textContent =
      `${nApp}/${dets.length} detector${dets.length === 1 ? "" : "s"} ` +
      `auto-calibrated` +
      (j.ev != null ? ` · at ${fmtEv(j.ev)} eV` : "") +
      (j.created_at ? ` · ${j.created_at}` : "");
    summ.title = "the cross-detector determination: a detector's fit is " +
      "applied when the shared element lines support it; otherwise the " +
      "stored calibration is kept and labelled unverified - never ok. " +
      "The applied values feed every energy conversion of this scan; scan " +
      "data and stored profiles are never modified.";
  }
  body.innerHTML =
    dets.map(d => calDetRow(recByDet[d] || { det: d }, dec[d])).join("") +
    `<div id="calOverlay" style="margin-top:12px; border-top:1px solid var(--line); padding-top:8px"></div>` +
    calAgreeTable(rep, dec, dets) +
    `<div id="calTimeline" style="margin-top:12px; border-top:1px solid var(--line); padding-top:8px"></div>`;
  loadCalOverlay(j, dets);
  loadCalTimeline();
  const rb = $("calRecheck");
  if (rb && !rb._wired) {
    rb._wired = true;
    rb.addEventListener("click", () => loadCalibAuto(true));
  }
}

function calDetRow(d, dc) {
  const nm = detName(d.det);
  const state = calDetState(dc, d);
  const col = CAL_STATE_COL[state] || "#8291ad";
  const fmtG = v => (v == null || !isFinite(v)) ? "—" : (+v).toFixed(3);
  const fmtO = v => (v == null || !isFinite(v)) ? "—" : (+v).toFixed(1);
  const dg = (dc.applied && dc.stored_gain) ? dc.gain - dc.stored_gain : null;
  const dofs = (dc.applied && dc.stored_offset != null)
    ? dc.offset - dc.stored_offset : null;
  // per-line energy error under the stored vs the applied calibration. The
  // fit's residual carries the line's vertex channel, so both errors come
  // from the same measured peak: "before" is what the stored calibration
  // assigns, "after" what the decision applies (identical when the stored
  // calibration was kept).
  const fmtR = v => (v == null || !isFinite(v)) ? "—"
    : (v >= 0 ? "+" : "") + v.toFixed(1);
  const tol = dc.tol_ev;
  const chips = (d.calibration && d.calibration.residuals || [])
    .filter(r => r.channel != null)
    .map(r => {
      const b = calibResidual(r.true, r.channel, d.current_gain, d.current_offset);
      const a = calibResidual(r.true, r.channel, dc.gain, dc.offset);
      const good = tol == null || Math.abs(a) <= tol;
      const c = good ? "#57d68d" : "#ff5252";
      return `<span style="color:${c};white-space:nowrap" ` +
        `title="${(r.line || fmtEv(r.true) + " eV")}: ${fmtR(b)} eV under the stored calibration, ` +
        `${fmtR(a)} eV under the applied one">${r.line || fmtEv(r.true) + " eV"} ${fmtR(b)}→${fmtR(a)}</span>`;
    }).join(' <span class="dim">·</span> ');
  return `<div style="display:grid; grid-template-columns: 150px 1fr; gap:4px 12px;
       padding:6px 0; border-top:1px solid var(--line); align-items:start">
    <div>
      <div style="font-weight:600; font-size:12px">${nm}</div>
      <div style="font-size:11px; color:${col}" title="${(d.why || "").replace(/"/g, "&quot;")}">
        ● ${state}${d.scatter_free ? " · scatter-free" : ""}</div>
      <div class="dim" style="font-size:11px">${dc.n_agree != null
        ? `${dc.n_agree}/${dc.n_lines} lines agree${tol != null ? ` within ${tol.toFixed(0)} eV` : ""}`
        : ""}${dc.applied && dc.sigma500 != null && isFinite(dc.sigma500)
        ? `<br>σ ≈ ${dc.sigma500.toFixed(1)} eV @ 500 eV` : ""}</div>
      ${calResLine(d.det, dc)}
    </div>
    <div style="font-size:12px; line-height:1.5">
      <div>
        <span class="dim">stored</span> gain ${fmtG(dc.stored_gain)} eV/ch · offset ${fmtO(dc.stored_offset)} eV
        ${dc.applied
          ? ` <span class="dim">→ applied</span> gain ${fmtG(dc.gain)} · offset ${fmtO(dc.offset)}` +
            (dg != null ? ` <span class="dim">(Δ ${dg >= 0 ? "+" : ""}${dg.toFixed(3)} gain, ${dofs >= 0 ? "+" : ""}${dofs.toFixed(1)} offset)</span>` : "")
          : ` <span class="dim">(kept)</span>`}
      </div>
      <div style="margin-top:2px; font-size:11px; color:${dc.applied ? "#57d68d" : "#ffd37a"}"
           title="why this decision was made">${dc.reason || ""}</div>
      ${chips ? `<div style="margin-top:2px">
        <div><span class="dim" style="font-size:11px">line energy error (stored → applied, eV)</span></div>
        <div style="font-size:11px; line-height:1.8">${chips}</div>
        ${(dc.outliers || []).length
          ? `<div class="dim" style="font-size:11px">fit outliers: ${dc.outliers.map(o => o.line || fmtEv(o.resid) + " eV").join(", ")} — excluded from the decision</div>`
          : ""}
      </div>` : ""}
      ${(d.missing && d.missing.length)
        ? `<div class="dim" style="font-size:11px">missing shared lines: ${d.missing.join(", ")} (intensity, not calibration)</div>` : ""}
    </div>
  </div>`;
}

// what this detector's calibration *resolves to* (phase G3/G4) - advisory:
// the dot above still shows what is APPLIED (the phase F agreement rule).
// own = this scan's trusted estimate; epoch = pooled from the project's
// scans (with its n and sigma); stored = no usable evidence. A deviating
// scan says so instead of silently taking the epoch's value.
function calResLine(det, dc) {
  const rs = dc.resolved_source;
  if (!rs) return "";
  const eps = ((S.calibAuto || {}).epochs || {})[det] || [];
  const ep = eps.find(x => x.seq === dc.epoch_seq);
  let txt;
  if (rs === "epoch") {
    txt = ep
      ? `project epoch (${ep.n_scans} scan${ep.n_scans === 1 ? "" : "s"}` +
        (ep.sigma500 != null && isFinite(ep.sigma500)
          ? `, σ ≈ ${(+ep.sigma500).toFixed(1)} eV @ 500 eV` : "") +
        (ep.weak ? ", weak" : "") + ")"
      : "project epoch";
  } else if (rs === "own") {
    txt = "this scan's own estimate";
  } else {
    txt = "stored profile — no usable evidence";
  }
  if (dc.deviates) txt += " — deviates from the project epoch";
  const c = CAL_STATE_COL[dc.resolution_state] || "#8291ad";
  return `<div style="font-size:11px; color:${c}" ` +
    `title="advisory resolution (project epochs): own = this scan's trusted ` +
    `estimate; epoch = pooled from the project's scans; stored = no usable ` +
    `evidence. The dot shows what is applied (the phase F agreement rule).">` +
    `→ ${txt}</div>`;
}

// peak agreement: element lines must land at the same energy in every
// detector; elastic/Compton rows appear only for the detectors whose geometry
// sees them (the scatter-free detector is marked "not expected", never
// "missing"). Energies are shown under the applied calibration.
function calAgreeTable(rep, dec, dets) {
  const shared = rep.shared_lines || [];
  const recByDet = {};
  for (const d of (rep.detectors || [])) recByDet[d.det] = d;
  const sf = new Set(rep.scatter_free || []);
  // scatter names: the union across detectors, in a stable order
  const scatNames = [];
  for (const d of dets)
    for (const nm of Object.keys((recByDet[d] || {}).scatter || {}))
      if (!scatNames.includes(nm)) scatNames.push(nm);
  scatNames.sort((a, b) => a.localeCompare(b));
  const fmt = v => (v == null || !isFinite(v)) ? "—" : fmtEv(v);
  const cell = (ev, d, isScat) => {
    // the scatter-free detector sits in the polarization plane: it never sees
    // elastic peaks, so a scatter row reads "not expected" there even when the
    // peak engine happened to assign one (noise the design says to ignore)
    if (isScat && sf.has(d))
      return `<td class="dim" style="text-align:right" title="scatter-free geometry: no elastic peaks expected at this detector">not expected</td>`;
    if (ev == null)
      return `<td class="dim" style="text-align:right">—</td>`;
    return `<td style="text-align:right">${fmt(ev)}</td>`;
  };
  const rows = [];
  for (const s of shared) {
    const evs = dets.map(d => s.energies[d] != null
      ? calAppliedEnergy(recByDet[d], dec[d], s.energies[d]) : null);
    const seen = evs.filter(v => v != null);
    const spread = seen.length > 1 ? Math.max(...seen) - Math.min(...seen) : null;
    const hot = spread != null && spread > 15;   // ~ one channel at typical gain
    rows.push(`<tr${hot ? ` title="spread ${spread.toFixed(1)} eV across detectors"` : ""}>
      <td>${s.line.replace("_", " ")}</td>
      ${dets.map((d, i) => cell(evs[i], d, false)).join("")}
      <td class="dim" style="text-align:right">${spread != null ? spread.toFixed(1) : ""}</td>
    </tr>`);
  }
  for (const nm of scatNames) {
    const evs = dets.map(d => {
      const sm = ((recByDet[d] || {}).scatter || {})[nm];
      return sm ? calAppliedEnergy(recByDet[d], dec[d], sm.energy) : null;
    });
    rows.push(`<tr>
      <td>${nm.replace("_", " ")} <span class="dim" style="font-size:10px">(scatter)</span></td>
      ${dets.map((d, i) => cell(evs[i], d, true)).join("")}
      <td></td>
    </tr>`);
  }
  if (!rows.length) return "";
  return `<div style="margin-top:10px; border-top:1px solid var(--line); padding-top:6px">
    <div class="dim" style="font-size:11px; margin-bottom:4px">
      peak agreement under the applied calibration (eV) - element lines belong
      at the same energy in every detector; scatter rows only where the geometry
      allows them</div>
    <table style="border-collapse:collapse; font-size:11px; width:100%">
      <thead><tr class="dim">
        <th style="text-align:left; padding:2px 8px 2px 0">peak</th>
        ${dets.map(d => `<th style="text-align:right; padding:2px 6px">${detName(d)}</th>`).join("")}
        <th style="text-align:right; padding:2px 0" title="spread across detectors (eV)">Δ</th>
      </tr></thead>
      <tbody>${rows.join("")}</tbody>
    </table>
  </div>`;
}

// ---------------- four-detector overlay ----------------
// The cross-detector check as one picture: all four SDD spectra on the same
// axes, at the canonical energy the determination ran at. All detectors view
// the same sample, so every element line must land at the same energy in all
// four traces; a line that lands differently, or a strong line one detector
// is missing, is what the agreement table below quantifies. These are the
// full-pixel spectra the determination consumed (no ROI / cluster
// restriction); the x-axis is the *applied* energy scale, so the overlay is
// re-fetched when the applied calibration moves.

let calOverlayCache = null;    // { key, results } - survives tab re-renders
let calOverlayLast = null;     // { j, dets } - last render's inputs

// The overlay's y axis follows the shared log/linear setting (the same
// S.yscale the XRF spectrum plots use); setYscale in xrf.js calls this so
// the overlay re-renders wherever the setting changes - the XRF panel's
// buttons, the fit-config window's broadcast, or the overlay's own pair.
function refreshCalOverlay() {
  if (calOverlayLast) loadCalOverlay(calOverlayLast.j, calOverlayLast.dets);
}

async function loadCalOverlay(j, dets) {
  const host = $("calOverlay");
  if (!host) return;
  calOverlayLast = { j, dets };
  const key = JSON.stringify([SCAN_ID, j.ev, j.applied || {}]);
  if (calOverlayCache && calOverlayCache.key === key) {
    renderCalOverlay(host, dets, calOverlayCache.results, j);
    return;
  }
  host.innerHTML = `<div class="dim" style="font-size:11px">four-detector overlay…</div>`;
  await loadSddGeom();        // position labels for the legend (cached)
  const evq = (j.ev != null && isFinite(j.ev)) ? `&ev=${j.ev}` : "";
  const results = await Promise.all(dets.map(async d => {
    try {
      const r = await fetch(`/api/dataset/${SCAN_ID}/xrftot?det=${d}${evq}`);
      if (!r.ok) throw new Error((await r.text()).slice(0, 120) || r.statusText);
      return await r.json();
    } catch (e) {
      return { detector: d, error: e.message };
    }
  }));
  // cache only when at least one spectrum landed; an all-fail run retries on
  // the next render
  if (results.some(r => !r.error)) calOverlayCache = { key, results };
  renderCalOverlay(host, dets, results, j);
}

function renderCalOverlay(host, dets, results, j) {
  const traces = [], errs = [];
  for (const r of results) {
    if (!r || r.error || !Array.isArray(r.energy) || !Array.isArray(r.data)) {
      if (r) errs.push(`${r.detector}: ${r.error || "no spectrum"}`);
      continue;
    }
    const nm = detName(r.detector);
    traces.push({
      x: r.energy, y: xrfYVals(r.data), mode: "lines",
      name: nm && nm !== r.detector ? `${r.detector} · ${nm}` : r.detector,
      line: { color: CAL_TL_COL[r.detector] || "#8b98a9", width: 1.2 },
      hovertemplate: "%{y:.4s} counts<extra></extra>",
    });
  }
  const evTxt = (j && j.ev != null && isFinite(j.ev))
    ? ` at ${fmtEv(j.ev)} eV` : "";
  // y axis follows the shared log/linear setting; the pair below drives the
  // same setYscale the XRF panel uses, so every surface stays in sync
  const isLog = S.yscale !== "linear";
  const note =
    `<div style="display:flex; align-items:center; gap:10px; margin-bottom:2px">` +
    `<div class="dim" style="font-size:11px">` +
    `four SDD spectra${evTxt} — same sample, same axes: every element line ` +
    `must land at the same energy in all four traces` +
    (errs.length ? ` · unavailable: ${calEsc(errs.join("; "))}` : "") +
    `</div>` +
    `<span style="margin-left:auto; display:inline-flex; align-items:center; gap:8px"` +
    ` title="y axis of the overlay — the shared log/linear setting of the ` +
    `XRF spectrum plots; log nulls sub-count channels so weak lines stay ` +
    `visible next to the elastic">` +
    `<span class="dim" style="font-size:11px">y&nbsp;axis</span>` +
    `<span style="display:inline-flex; border:1px solid var(--line); ` +
    `border-radius:6px; overflow:hidden">` +
    `<button id="calOvLog" class="${isLog ? "on" : ""}" ` +
    `style="border:0; border-radius:0" ` +
    `title="logarithmic counts axis (default)">log</button>` +
    `<button id="calOvLin" class="${isLog ? "" : "on"}" ` +
    `style="border:0; border-left:1px solid var(--line); border-radius:0" ` +
    `title="linear counts axis">linear</button>` +
    `</span></span></div>`;
  host.innerHTML = note + (traces.length
    ? `<div id="calOverlayPlot" style="height:340px"></div>` : "");
  const ovLog = $("calOvLog"), ovLin = $("calOvLin");
  if (ovLog) ovLog.addEventListener("click", () => setYscale("log"));
  if (ovLin) ovLin.addEventListener("click", () => setYscale("linear"));
  if (!traces.length) return;
  const grid = "rgba(139,152,169,.14)";
  const layout = {
    paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
    font: { color: "#d7deec", size: 11 },
    margin: { l: 62, r: 14, t: 24, b: 40 }, height: 340,
    hovermode: "x unified", showlegend: true,
    legend: { orientation: "h", x: 0, y: 1.06, font: { size: 10 } },
    xaxis: { title: { text: "energy (eV)", font: { size: 11 } },
             gridcolor: grid, zeroline: false, linecolor: grid,
             tickfont: { size: 10 } },
    yaxis: { type: isLog ? "log" : "linear",
             title: { text: "counts (pixel sum)", font: { size: 11 } },
             gridcolor: grid, zeroline: false, linecolor: grid,
             tickfont: { size: 10 } },
  };
  Plotly.newPlot($("calOverlayPlot"), traces, layout,
                 { displayModeBar: false, responsive: true });
}

// ---------------- project timeline (phase G4) ----------------
// The project's evidence pooled into epochs: gain and offset per detector
// vs scan time. Evidence points sized by quality (hollow = untrusted, ✕ =
// deviating), dotted spans = the pooled epochs, dotted vertical line = this
// scan. Pure display: the resolution is advisory (CALIBRATION_PLAN.md 4.6)
// and nothing here changes what is applied.

// same fixed per-detector colours as the XRF/XAS plots (shared/plot.js)
const CAL_TL_COL = { sdd1: "#4fa3e0", sdd2: "#e0a44f", sdd3: "#6fbf73",
                     sdd4: "#e06c60" };

// local HTML-escape (shared/app.js's esc is module-scoped; this file is a
// classic script like the rest of the dataset scripts)
const calEsc = s => String(s ?? "")
  .replace(/&/g, "&amp;").replace(/</g, "&lt;")
  .replace(/>/g, "&gt;").replace(/"/g, "&quot;");

async function loadCalTimeline() {
  const host = $("calTimeline");
  const prj = S.calibAuto && S.calibAuto.project;
  if (!host || !prj || host.dataset.loaded) return;
  host.dataset.loaded = "1";
  host.innerHTML = `<div class="dim" style="font-size:11px">project timeline…</div>`;
  let j;
  try {
    j = await api(`/api/project/${encodeURIComponent(prj)}/calibration`);
  } catch (e) {
    delete host.dataset.loaded;      // a failed fetch retries on re-render
    host.innerHTML = "";
    return;
  }
  renderCalTimeline(host, j);
}

function renderCalTimeline(host, j) {
  const pts = j.points || [], eps = j.epochs || {};
  if (!pts.length || typeof Plotly === "undefined") {
    host.innerHTML = `<div class="dim" style="font-size:11px">no detector
      calibration evidence in this project yet — the project page's
      "Calibrate project" button pools every scan's evidence into
      epochs.</div>`;
    return;
  }
  const dets = [...new Set(pts.map(p => p.det))].sort();
  const col = d => CAL_TL_COL[d] || "#8b98a9";
  const traces = [], shapes = [];
  // epoch shading + the pooled mean as a dotted span, per detector
  for (const d of dets) {
    for (const e of (eps[d] || [])) {
      if (e.t0 && e.t1 && e.t0 !== e.t1)
        shapes.push({ type: "rect", xref: "x", yref: "paper",
                      x0: e.t0, x1: e.t1, y0: 0, y1: 1,
                      fillcolor: col(d), opacity: 0.06,
                      line: { width: 0 }, layer: "below" });
      if (e.t0) {
        traces.push({ x: [e.t0, e.t1 || e.t0], y: [e.gain, e.gain],
                      mode: "lines", xaxis: "x", yaxis: "y",
                      line: { color: col(d), width: 1, dash: "dot" },
                      hoverinfo: "skip", showlegend: false });
        traces.push({ x: [e.t0, e.t1 || e.t0], y: [e.offset, e.offset],
                      mode: "lines", xaxis: "x", yaxis: "y2",
                      line: { color: col(d), width: 1, dash: "dot" },
                      hoverinfo: "skip", showlegend: false });
      }
    }
  }
  // the evidence points themselves
  const shown = new Set();
  for (const p of pts) {
    const q = Math.max(0, Math.min(1, p.quality == null ? 0 : +p.quality));
    const mk = { size: 6 + 9 * q, color: col(p.det),
                 opacity: p.trusted ? 0.95 : 0.45,
                 symbol: p.deviates ? "x"
                       : (p.trusted ? "circle" : "circle-open"),
                 line: { width: 1, color: "rgba(0,0,0,0.4)" } };
    const hov = `<b>${detName(p.det)}</b> · ${calEsc(p.name || "")}<br>` +
      `${p.ts || ""}<br>` +
      `gain ${p.gain != null ? (+p.gain).toFixed(3) : "—"} eV/ch · ` +
      `offset ${p.offset != null ? (+p.offset).toFixed(1) : "—"} eV<br>` +
      (p.sigma500 != null && isFinite(p.sigma500)
        ? `σ ≈ ${(+p.sigma500).toFixed(1)} eV @ 500 eV · ` : "") +
      `quality ${p.quality != null ? (+p.quality).toFixed(2) : "—"}` +
      `${p.trusted ? "" : " · untrusted"}<br>` +
      `resolves to: ${p.source || "—"} (${p.state || "—"})` +
      `${p.deviates ? " — deviates from the epoch" : ""}` +
      `<extra></extra>`;
    traces.push({ x: [p.ts], y: [p.gain], mode: "markers",
                  xaxis: "x", yaxis: "y", name: detName(p.det),
                  legendgroup: p.det, showlegend: !shown.has(p.det),
                  marker: mk, hovertemplate: hov });
    shown.add(p.det);
    traces.push({ x: [p.ts], y: [p.offset], mode: "markers",
                  xaxis: "x", yaxis: "y2", marker: mk,
                  hovertemplate: hov, showlegend: false });
  }
  // this scan, marked on the time axis
  const cur = pts.find(p => p.scan_id === SCAN_ID);
  if (cur && cur.ts)
    shapes.push({ type: "line", xref: "x", yref: "paper",
                  x0: cur.ts, x1: cur.ts, y0: 0, y1: 1,
                  line: { color: "#d7dee8", width: 1, dash: "dot" } });
  const ax = { gridcolor: "rgba(139,152,169,.14)", zeroline: false,
               tickfont: { size: 10 } };
  const layout = {
    paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
    font: { color: "#d7deec", size: 11 },
    margin: { l: 58, r: 14, t: 6, b: 36 }, height: 330,
    hovermode: "closest", showlegend: true,
    legend: { orientation: "h", x: 0, y: 1.1, font: { size: 10 } },
    xaxis: Object.assign({}, ax, { anchor: "y2", type: "date" }),
    yaxis: Object.assign({}, ax, { domain: [0.55, 1],
      title: { text: "gain (eV/ch)", font: { size: 11 } } }),
    yaxis2: Object.assign({}, ax, { domain: [0, 0.40], anchor: "x",
      title: { text: "offset (eV)", font: { size: 11 } } }),
    shapes: shapes,
  };
  host.innerHTML =
    `<div class="dim" style="font-size:11px; margin-bottom:2px">project
      timeline — every scan's evidence (size = quality, hollow = untrusted,
      ✕ = deviates), dotted spans = pooled epochs, dotted vertical line =
      this scan</div><div id="calTimelinePlot" style="height:330px"></div>`;
  Plotly.newPlot($("calTimelinePlot"), traces, layout,
                 { displayModeBar: false, responsive: true });
}
