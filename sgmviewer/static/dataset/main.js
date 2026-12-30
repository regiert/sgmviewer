"use strict";

// ---------------- right-column tabs (phase 3) ----------------
// XAS | Detector calibration | Clustering | Info; panels toggle display, tabs
// mirror it. The XAS tab stacks two sections: the XAS plot on top, the XRF
// spectrum/heatmap panel below it (one tab since the merge - old ?tab=xrf
// links land here too). The XAS section is unavailable for non-stack scans
// (the tab stays, carrying the XRF section alone - and is labelled "XRF"
// there, since map scans have no excitation series to fold); Detector
// calibration is unavailable without SDD detectors.
const VIZ_PANELS = { xas: "xasPanel", xrf: "xrfPanel", cal: "calPanel",
                     cl: "clPanel", info: "infoPanel" };
let vizCur = null;

function showViz(name) {
  // pre-merge links (?tab=xrf) and the old fallback: the XRF panel now
  // lives inside the XAS tab, below the XAS plot
  if (name === "xrf") name = "xas";
  if (!VIZ_PANELS[name]) return;
  vizCur = name;
  for (const [k, panel] of Object.entries(VIZ_PANELS)) {
    const el = $(panel);
    // unavailable panels (e.g. XAS on a map) must be hidden, not merely
    // skipped: their initial inline style is "visible"
    if (el.dataset.avail === "0") { el.style.display = "none"; continue; }
    // the XAS tab stacks two sections (the XAS plot, the XRF panel below);
    // both show together, each behind its own availability flag
    el.style.display = (k === name || (name === "xas" && k === "xrf"))
      ? "" : "none";
  }
  document.querySelectorAll("#vizTabs [data-viz]").forEach(b =>
    b.classList.toggle("active", b.dataset.viz === name));
  pushUrlState();
}

function setVizAvailable(name, on) {
  $(VIZ_PANELS[name]).dataset.avail = on ? "1" : "0";
  // the XAS tab's button survives as long as any section it carries (the
  // XAS plot, the XRF panel below it) can still show: on a map XAS is
  // unavailable but the tab stays, carrying the XRF section alone
  const btn = document.querySelector(`#vizTabs [data-viz="${name}"]`);
  if (btn && name !== "xas") btn.hidden = !on;
  // map/survey scans have no excitation series - no XAS data exists -
  // so the tab is labelled for what it carries: XRF
  if (btn && name === "xas") {
    btn.textContent = on ? "XAS" : "XRF";
    btn.title = on
      ? "XAS plot, with the XRF spectrum / heatmap panel below it"
      : "XRF spectrum / heatmap (map scans carry no XAS data)";
  }
  // losing the tab you are on falls back to the XAS tab (it always carries
  // the XRF section); either way re-apply, so a section that just went
  // unavailable hides without a tab jump
  if (!on && vizCur === name && name !== "xas") showViz("xas");
  else showViz(vizCur);
}

$("vizTabs").addEventListener("click", e => {
  const b = e.target.closest("[data-viz]");
  if (b) showViz(b.dataset.viz);
});
showViz("xas");   // initial state mirrors the inline display styles

// ---------------- info tab ----------------

// Standard-role marking: the Standards page's lists read the same role this
// writes (PUT classify -> scan_class), so a scan marked here shows up in the
// project's list there. The basis text is the server's fixed vocabulary
// ("marked by a user", "compound: ...", "ref_ prefix", "default",
// "reference: bn") - no free text, no escaping needed.
function roleControl(d) {
  if (!d.role || !d.project) return "";
  const r = d.role;
  const btn = (role, text) =>
    `<button data-role="${role}" ` +
    `${r.overridden && r.role === role ? "disabled" : ""}>${text}</button>`;
  const basis = r.overridden ? r.basis : `${r.basis} (inferred)`;
  return `<span class="chip ${r.role === "standard" ? "info" : "neutral"}">${r.role}</span> ` +
    `<span class="dim" style="margin:0 6px">${basis}</span> ` +
    btn("standard", "mark standard") + " " +
    btn("sample", "mark sample") + " " +
    btn("", "clear (auto)");
}

// Header role control: the effective role as a chip (the basis on hover)
// plus the auto/standard/sample select - the same PUT classify write as
// the Info tab's buttons, so the two never disagree (fillInfo refreshes
// this control on every render). Hidden when the catalogue can't tell us
// the role (no project, no role row).
function fillHeaderRole(d) {
  const wrap = $("roleWrap");
  const r = d && d.role;
  if (!r || !d.project) { wrap.hidden = true; return; }
  wrap.hidden = false;
  const chip = $("roleChip");
  chip.textContent = r.role;
  chip.className = "chip " + (r.role === "standard" ? "info" : "neutral");
  chip.title = "role basis: " +
    (r.overridden ? r.basis : `${r.basis} (inferred)`);
  $("roleSel").value = r.overridden ? r.role : "";
}

function fillInfo(d) {
  const es = d.completed_energies || [];
  const rows = [
    ["scan", d.scan_name || (d.path || "").split("/").pop()],
    ["path", d.path],
    ["kind", d.kind],
    ["project", projKey(d)],
    ["standard role", roleControl(d)],
    ["detector(s)", (d.detectors || []).map(detName).join(", ")],
    ["points", d.n_points + (d.n_intended != null ? ` (of ${d.n_intended} intended)` : "")],
    ["acquired", d.acquired],
    ["excitation", d.excitation != null ? (+d.excitation).toFixed(2) + " eV" : ""],
    ["energy dirs", es.length ? `${es.length} (${fmtEv(es[0])} – ${fmtEv(es[es.length - 1])} eV)` : ""],
    ["complete", d.kind === "stack"
      ? (d.is_complete ? "yes" : `no (${d.n_completed}/${d.n_intended ?? "?"} eV)`)
      : "n/a"],
  ];
  $("infoTable").querySelector("tbody").innerHTML = rows
    .filter(([, v]) => v !== "" && v != null)
    .map(([k, v]) => `<tr><td class="dim nowrap">${k}</td><td>${v}</td></tr>`)
    .join("");
  fillHeaderRole(d);
}

$("infoTable").addEventListener("click", async ev => {
  const b = ev.target.closest("button[data-role]");
  if (!b || !S.info || !S.info.project) return;
  const role = b.dataset.role || null;   // "" clears back to the inference
  b.disabled = true;
  try {
    // the page's api() helper is GET-only - this is the one write on the
    // Info tab, so it goes out as a raw fetch (same error shape)
    const r = await fetch(
      `/api/normalization/${projKey(S.info)}/classify/${SCAN_ID}`,
      { method: "PUT", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ role }) });
    if (!r.ok) {
      throw new Error((await r.json().catch(() => ({}))).detail || r.status);
    }
    // refresh the whole info record: the role on it is what the next render
    // (and the button-disabled state) reads
    S.info = await api(`/api/dataset/${SCAN_ID}/info`);
    fillInfo(S.info);
    if (window.toast) window.toast(
      role ? `marked as ${role} — it joins the project's standards list`
           : "role override cleared — back to the name inference",
      "success");
  } catch (e) {
    if (window.toast) window.toast("could not update role: " + e.message, "error");
    b.disabled = false;
  }
});

// the header select is the same write as the Info tab's buttons; after it
// succeeds the whole info record is refreshed, so the Info tab, the header
// chip/select and the button-disabled states all come from the server
$("roleSel").addEventListener("change", async () => {
  const role = $("roleSel").value || null;   // "" clears back to the inference
  $("roleSel").disabled = true;
  try {
    const r = await fetch(
      `/api/normalization/${projKey(S.info)}/classify/${SCAN_ID}`,
      { method: "PUT", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ role }) });
    if (!r.ok) {
      throw new Error((await r.json().catch(() => ({}))).detail || r.status);
    }
    S.info = await api(`/api/dataset/${SCAN_ID}/info`);
    fillInfo(S.info);
    if (window.toast) window.toast(
      role ? `marked as ${role} — it joins the project's standards list`
           : "role override cleared — back to the name inference",
      "success");
  } catch (e) {
    if (window.toast) window.toast("could not update role: " + e.message, "error");
    fillHeaderRole(S.info);   // snap the select back to the stored state
  } finally {
    $("roleSel").disabled = false;
  }
});

// ---------------- previous / next scan in project ----------------

async function wireScanNav(d) {
  if (!d.project) return;
  let scans;
  try {
    scans = (await api(`/api/project/${projKey(d)}`)).scans;
  } catch { return; }
  if (!scans || !scans.length) return;
  const idx = scans.findIndex(s =>
    s.name === d.scan_name ||
    (d.path && (d.path.endsWith("/" + s.name) || d.path.includes(s.name))));
  const prev = idx > 0 ? scans[idx - 1] : null;
  const next = idx >= 0 && idx < scans.length - 1 ? scans[idx + 1] : null;
  const nav = (btn, s) => {
    if (!s) return;
    btn.disabled = false;
    btn.title = (btn.id === "prevScan" ? "previous: " : "next: ") + s.name;
    btn.addEventListener("click", () => { location.href = "/dataset/" + s.id; });
  };
  nav($("prevScan"), prev);
  nav($("nextScan"), next);
  // NOTE: no arrow-key navigation here on purpose - ←/→ belong to the ROI
  // (see the global handler below); dataset navigation stays on these two
  // buttons so a stray keypress can never switch to a different scan.
}

// ---------------- arrow keys = ROI nudging (never dataset navigation) ----
// ←/→ slide the XRF ROI window, ↑/↓ resize it - the same semantics as the
// drag handles, and they work without focusing the spectrum first. While a
// text control or a modal (tour / glossary) has the keyboard, arrows are
// left alone.
document.addEventListener("keydown", e => {
  if (e.key !== "ArrowLeft" && e.key !== "ArrowRight" &&
      e.key !== "ArrowUp" && e.key !== "ArrowDown") return;
  const t = e.target;
  if (t && (t.tagName === "INPUT" || t.tagName === "SELECT" ||
            t.tagName === "TEXTAREA" || t.isContentEditable)) return;
  if (document.querySelector(".glossary-back, #sgmTour")) return;
  if (typeof window.xrfRoiNudge !== "function") return;
  e.preventDefault();               // don't scroll the page
  window.xrfRoiNudge(e.key, e.shiftKey);
});

// ---------------- flux status chip + initial banner (phase 3b) ----------------

window.loadFluxChip = async function () {
  const chipEl = $("fluxChip");
  if (!S.info || S.info.kind !== "stack") return;
  if (S.info.source === "sample") {
    // a synthesized group has no flux products and no MCC frame
    // channels: say so instead of probing (the gate 422s /normstatus)
    setFluxBanner({ kind: "sample" });
    return;
  }
  try {
    const st = await api(`/api/dataset/${SCAN_ID}/normstatus`);
    S.fluxProbe = st;
    chipEl.innerHTML = st.source === "committed"
      ? `<span class="chip good" title="flux product committed — F(E): ` +
        `${st.method}${st.ref_scan_id ? ", reference scan " + st.ref_scan_id : ""}` +
        `">flux ✓ ${st.method}</span>`
      : `<span class="chip neutral" ` +
        `title="${st.hint || "no committed flux product"}">flux: none</span>`;
  } catch { /* chip stays empty */ }
};

// ---------------- boot ----------------
async function boot() {
  busy("loading scan info…");
  try {
    S.info = await api(`/api/dataset/${SCAN_ID}/info`);
  } catch (e) {
    busy("", false);
    // a virtual scan (-gid, GEN12_PLAN G5) whose group is not synthesized
    // yet: /info answers 422 - hand over to the synthesis flow instead of
    // an error page (unknown group: it renders the honest 404 itself)
    if (String(SCAN_ID).startsWith("-") && window.initVirtualScan) {
      window.initVirtualScan(e);
      return;
    }
    if (window.showError) {
      window.showError(document.querySelector("main") || document.body, e,
        { title: e.status === 404 ? "scan not found" : "could not load this scan",
          next: e.status === 404
            ? "the scan may have been moved or the catalogue rescanned — search for it again"
            : "check the server is running, then reload the page" });
    } else {
      busy("error: " + e.message, true);
    }
    return;
  }
  const d = S.info;
  await loadSddGeom();   // position names below depend on the era geometry
  $("title").textContent = `${projKey(d) ? projKey(d) + " · " : ""}${d.scan_name || d.path.split("/").pop()}`;
  if (projKey(d)) {
    const nl = $("normLink");
    nl.href = `/normalization/${projKey(d)}`;
    nl.style.display = "";
    const sl = $("stdLink");
    sl.href = `/standards/${projKey(d)}`;
    sl.style.display = "";
  }
  $("chipKind").textContent = d.kind;
  $("chipPts").textContent = `${d.n_points} pts`;
  $("chipDate").textContent = d.acquired || "";
  // no date anywhere (unreadable metadata and no catalogue ts): hide the
  // chip rather than show an empty pill
  $("chipDate").style.display = d.acquired ? "" : "none";
  if (d.kind === "stack") {
    $("chipComplete").textContent = d.is_complete ? "complete" :
      (d.n_intended ? `${d.n_completed}/${d.n_intended} eV` : `${d.n_completed} eV`);
  } else if (d.mesh) {
    // G6b mesh: no excitation-energy completion - the chip carries the
    // mesh's gap-step count instead (the energy span rides the energy chip)
    $("chipComplete").textContent = `× ${d.mesh.n_seg} gap steps`;
  } else {
    // a single map has no energy completion; the excitation energy (top
    // energy chip) is what matters here
    $("chipComplete").style.display = "none";
  }
  // gen1/2 (GEN12_PLAN): the XAS window names the dataset it draws - one
  // member file, or the group's combined view (source "sample" is the
  // synthesized group); gen3 pages carry no such label
  const srcTxt = $("xasSrcTxt");
  if (srcTxt) {
    srcTxt.textContent = d.source === "sample" ? " · combined view"
      : d.source === "nxs" ? " · single scan" : "";
  }
  document.title = $("title").textContent;
  if (window.setCrumbs) window.setCrumbs([
    { label: "Projects", href: "/" },
    ...(projKey(d) ? [{ label: projKey(d),
                        href: "/project/" + encodeURIComponent(projKey(d)) }] : []),
    { label: d.scan_name || d.path.split("/").pop() },
  ]);

  // detectors, named by the position they occupied in this scan's era
  // (default: the scatter-free in-plane detector - best for light-element XRF);
  // every MCC frame channel joins as a detector option (frame counts summed
  // over the excitation window - no spectrum, no fit), then the SDD composite.
  // A synthesized group (virtual scan) offers no MCC frames: its monitors are
  // counters as written (XAS panel), not spatial frame channels. The composite
  // serves gen3 rasters, gen1/2 cmesh rasters and synthesized groups alike;
  // a single-spot gen1/2 scan has no spatial grid, so it offers neither
  // (G5/G8 - both refuse honestly).
  const isSample = d.source === "sample";
  const canComposite = d.source !== "nxs" || d.kind === "map";
  $("detSel").innerHTML = d.detectors.map(x =>
    `<option value="${x}" title="${(posName(sdd4GeomFor(x)) || x)}">${detName(x)}</option>`).join("") +
    (!isSample && d.has_mcc ? MCC_CH_NAMES.map((nm, c) =>
      `<option value="mcc${c}" title="MCC frame channel ${c + 1}: per-pixel frame counts, summed over the excitation window (no XRF window, no fit)">MCC · ${nm}</option>`).join("") : "") +
    (canComposite ?
      `<option value="composite" title="all SDD rasters combined into one map: sum, normalized sum, max or norm max (view selector)">SDD composite</option>` : "");
  const sf = scatterFreeDet();
  S.det = d.detectors.includes(sf) ? sf : (d.detectors[0] || "");
  if (S.det) $("detSel").value = S.det;

  // XRF ROI: a URL ?xroi=lo,hi wins (shared links reproduce the exact
  // window); otherwise the scan's edge-based server default (the emission
  // line of this scan's edge), never the historic O K-alpha constant
  let roi = null;
  const up = (new URLSearchParams(location.search).get("xroi") || "")
    .split(",").map(parseFloat);
  if (up.length === 2 && up.every(isFinite) && up[1] > up[0]) roi = up;
  if (!roi && d.xrf_roi_info) roi = [d.xrf_roi_info.lo, d.xrf_roi_info.hi];
  S.xroi = roi || d.xrf_roi_default || [474.9, 574.9];
  // remember the server default so the URL only carries ?xroi= when the
  // window actually differs from it (pushUrlState)
  S.xroiDefault = d.xrf_roi_info ? [d.xrf_roi_info.lo, d.xrf_roi_info.hi]
    : (d.xrf_roi_default || null);
  setXroiInputs(S.xroi[0], S.xroi[1]);
  setXroiWhy(d.xrf_roi_info);
  // init fit-line selection: a saved per-scan fit configuration (phase E,
  // most recent one) wins over the server defaults; failing that the
  // per-dataset initial element guess (all four SDDs analysed for
  // coincidence) seeds the selection when it lands, unless a saved config
  // or a user edit is in play
  try {
    const cat = await api('/api/fit_lines');
    S.fitLinesCatalog = cat;
    let savedCfg = null;
    try {
      const fc = await api(`/api/dataset/${SCAN_ID}/fitconfig`);
      if (fc && fc.latest && fc.configs && fc.configs[fc.latest]) {
        savedCfg = fc.configs[fc.latest];
        S.fitCfgName = fc.latest;
      }
    } catch { /* no saved configs (or none visible) */ }
    applyFitSelection(savedFitSelection(savedCfg, cat) || defaultFitConfig(cat));
    // a saved config may carry its own y scale; an explicit ?yscale= in the
    // URL still wins (applyUrlState runs later and overwrites)
    if (savedCfg && savedCfg.yscale && savedCfg.yscale !== S.yscale &&
        !new URLSearchParams(location.search).get("yscale"))
      setYscale(savedCfg.yscale, false);
  } catch(e) { /* keep built-in defaults */ }
  setFitButtonState();
  applyElementGuess();   // async: seeds the selection when it lands

  // energies
  if (d.completed_energies && d.completed_energies.length) {
    const es = d.completed_energies;
    $("chipEnergy").textContent = `${fmtEv(es[0])} – ${fmtEv(es[es.length-1])} eV`;
    const sl = $("evSlider");
    sl.min = es[0]; sl.max = es[es.length-1]; sl.step = (es[1] ?? 1) - (es[0] ?? 0) || 1;
    sl.value = es[Math.floor(es.length / 2)];
    S.ev = parseFloat(sl.value);
    $("evLabel").textContent = S.ev.toFixed(2) + " eV";
    if (d.x_range && d.y_range) {
      $("mroiTxt").value = [d.x_range[0], d.x_range[1], d.y_range[0], d.y_range[1]]
        .map(v => +v.toFixed(3)).join(",");
      S.mroi = null;  // show full range by default
    }
  } else if (d.mesh) {
    // G6b: a synthesized 2D mesh - the map's x axis *is* energy, so the
    // chip carries the mesh's own energy span; there is no excitation
    // energy to pin (and no slider: evRow hides itself below)
    $("chipEnergy").textContent =
      `${fmtEv(d.mesh.lo)} – ${fmtEv(d.mesh.hi)} eV`;
  } else {
    $("chipEnergy").textContent = d.excitation != null
      ? `${+d.excitation.toFixed(2)} eV excitation`
      : "flat (no eV dirs)";
  }

  // the three-mode box's lists must be in place before applyUrlState
  // validates an nsrc= link against them: the In-line dropdown needs the
  // scan's resolved I0 column (d.i0_column), the Off-line dropdown the
  // approved entries (fetched here - a cheap catalogue read). Stacks only:
  // the XAS panel - and with it the box - is a stack feature.
  if (d.kind === "stack") {
    const off = await api(d.project
        ? `/api/offline_i0?project=${encodeURIComponent(projKey(d))}`
        : `/api/offline_i0`).catch(() => null);
    S.offlineEntries = (off && off.entries) || null;
  }
  fillInlineSel();
  fillOfflineSel();

  // shareable URL state (phase 3c): detector, F(E) source (nsrc=), legacy
  // flux method (?flux=), raw|normalized, single energy and map ROI are
  // applied here; the Σ window and the tab are applied below once their
  // controls exist
  applyUrlState(d);

  // cluster toolbar: stacks cluster excitation spectra, maps/surveys the
  // full per-pixel emission spectrum (PCA-reduced) - both get the row, the
  // PCA-depth input only appears for the latter. A synthesized group has
  // no clusters to run (the gate refuses /cluster; G5).
  if (!isSample) {
    $("clRow").style.display = "";
    if (d.kind !== "stack") $("clDWrap").style.display = "";
    // gen1/2 .nxs scans have no acquisition stream to resample: the
    // shift/frac controls refuse on their RGB maps (the API 422s them),
    // so hide them rather than ride them into an error. A single-spot
    // scan (kind != "map") has no spatial grid at all - the map panel
    // carries an honest note - so its RGB toggle has nothing to render
    // either (G8).
    if (d.source === "nxs") {
      for (const id of ["shiftChk", "fracChk"]) {
        const el = $(id);
        if (el) {
          el.checked = false;   // never ride the default fetches (they 422)
          const lab = el.closest("label");
          if (lab) lab.style.display = "none";
        }
      }
      $("shiftNudge").style.display = "none";
      if ($("slipNudge")) $("slipNudge").style.display = "none";
      if ($("blLbl")) {
        $("blLbl").style.display = "none";
        // a URL-restored depth would still ride the fetches into a 422:
        // the control is not offered here, so the state goes with it
        S.baseline = 0;
        if ($("blTxt")) $("blTxt").value = "0";
      }
      // every correction control is gone: the shift group box itself goes,
      // not an empty frame
      if ($("shiftGrp")) $("shiftGrp").style.display = "none";
      if (d.kind !== "map") $("rgbToggle").style.display = "none";
    }
  } else {
    // A synthesized group (virtual scan) serves no gen3 stream machinery:
    // the shift/frac controls and the map-region tools refuse honestly
    // (the API 422s them - a member *is* one raster cell, there is no
    // acquisition stream to resample), and FIT maps need gen3's era
    // tables. Hide those controls instead of offering buttons that can
    // only error; the XRF ROI window, the Σ energy window, the detector
    // composite and the RGB map all serve (G8).
    for (const id of ["shiftChk", "fracChk"]) {
      const el = $(id);
      if (el) {
        el.checked = false;   // never ride the default fetches (they 422)
        const lab = el.closest("label");
        if (lab) lab.style.display = "none";
      }
    }
    $("shiftNudge").style.display = "none";
    if ($("blLbl")) {
      $("blLbl").style.display = "none";
      S.baseline = 0;
      if ($("blTxt")) $("blTxt").value = "0";
    }
    // no stream machinery on a synthesized group: the shift group box
    // goes with its controls (not an empty frame)
    if ($("shiftGrp")) $("shiftGrp").style.display = "none";
    $("regRow").style.display = "none";
    $("valFit").style.display = "none";
  }

  // URL map mode + RGB composite: applied after the gating above, so a scan
  // that hides valFit/rgbToggle cannot be pushed into them by a link either
  applyUrlMapView();

  // stack → XAS + summary; survey/map → single map only
  if (d.kind === "stack") {
    // XAS defaults to ROI sums; the ROI|fit selector (map toolbar) is the
    // single place to switch the whole page to fit intensities
    xasProgress("");
    initEvRange();
    applyUrlEroi();   // URL-provided Σ window lands on the dual slider
    setMode("summary");
    // a URL-restored RGB view (or FIT mode) is energy-resolved, like the
    // toggle's own flow: leave the summary view for a single excitation
    if ((S.rgbMode || S.valueMode === "fit") && S.mode === "summary")
      setMode("energy");
    setFluxBanner({ kind: "loading" });
    window.loadFluxChip().then(() => {
      // the probe only informs - it never applies a normalization. Skip
      // it when the user already touched the source box, and never clobber
      // a banner the source selection or a view load already set (i.e.
      // anything that is no longer the initial "loading" state).
      if (window.fluxUserTouched || !S.fluxProbe) return;
      if (S.fluxStatus && S.fluxStatus.kind !== "loading") return;
      setFluxBanner(defaultBanner());
    });
    loadXas();
  } else {
    setVizAvailable("xas", false);
    busy("");
    setMode("energy");
    if (!d.completed_energies.length) {
      S.ev = null;
      $("evRow").style.display = "none";
    }
  }
  // restore the right-column tab from the URL, now that tab availability
  // (XAS needs a stack) is known
  if (urlTab && VIZ_PANELS[urlTab] &&
      $(VIZ_PANELS[urlTab]).dataset.avail !== "0")
    showViz(urlTab);
  fillInfo(d);
  wireScanNav(d);
  $("copyLink").addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(location.href);
      (window.toast || (() => {}))("link copied", "success");
    } catch { (window.toast || (() => {}))("could not copy the link", "error"); }
  });
  // show the pixel-summed XRF spectra (all four SDDs, no fit) right away;
  // the NNLS fit only runs from the run-fit button. A URL ?xview=heatmap
  // link (applied by applyUrlState above) opens on the heatmap instead:
  // route the plot area first, then loadXrfSum fetches the heatmap.
  setSdd4(true);
  applyXrfViewUi();
  loadXrfSum();
  // phase F: automatic detector energy calibration - the determination runs on first
  // access (cached afterwards); loaded after the spectra so it never blocks
  // them. The tab only makes sense for scans with SDD detectors.
  // A synthesized group (virtual scan) has neither the calibration
  // machinery nor clusters to offer - both tabs hide (G5).
  const hasSdd = (d.detectors || []).some(x => x.startsWith("sdd"));
  setVizAvailable("cal", hasSdd && !isSample);
  setVizAvailable("cl", !isSample);
  // URL cluster restore: re-run with the linked spec (the server's label
  // cache makes a repeat run cheap) and carry the linked selection -
  // runCluster's keep-filter drops ids the new k no longer has. Runs last:
  // it reads the restored ev/Σ window and the (restored) shift treatment.
  if (urlCl && !isSample && $("clRow").style.display !== "none") {
    $("clK").value = urlCl.k;
    if ($("clNorm")) $("clNorm").value = urlCl.norm;
    if ($("clD")) $("clD").value = urlCl.d;
    S.clSel = urlCl.sel.length ? urlCl.sel.slice() : null;
    runCluster(false);
  }
  if (!isSample) loadCalibAuto();
}

boot();   // start the page (was the last line of the old inline script)
