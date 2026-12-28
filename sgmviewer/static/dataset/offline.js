// "Create off-line I0" popup (normalization phase 3).
//
// Pick one of the traces currently drawn in the XAS window (a detector ROI
// sum or an MCC channel, exactly as plotted - same region / energy window),
// name it, look at the curve, Save. No conversion: the plotted series is
// stored verbatim (only its shape matters to the flux division). Saving IS
// the approval and the curve is immutable from there on, hence the preview
// first. The new entry becomes the Off-line source right away. Partial
// coverage is allowed: non-positive / missing points stay gaps.

const CREATOR_KEY = "sgmCreator";

function ofCreator() {
  try { return localStorage.getItem(CREATOR_KEY) || ""; } catch { return ""; }
}

// the traces on the plot: {value, label, y[]}
function ofTraces() {
  const out = [];
  const x = S.xas && S.xas.energies;
  if (!x || !x.length) return out;
  for (const det of Object.keys(S.xas.intensities || {}))
    out.push({ value: `det:${det}`, label: detName(det),
               y: S.xas.intensities[det] });
  const rows = S.xas.has_mcc ? (S.xas.mcc_cols || []) : [];
  const nCh = rows.length ? Math.max(...rows.map(r => r.length)) : 0;
  for (let c = 0; c < nCh; c++)
    out.push({ value: `mcc:${c}`,
               label: MCC_CH_NAMES[c] || `ch${c + 1}`,
               y: rows.map(r => (c < r.length ? r[c] : null)) });
  return out;
}

function ofSelected() {
  return ofTraces().find(t => t.value === $("ofTrace").value) || null;
}

function ofBody() {
  const t = ofSelected();
  return {
    name: $("ofName").value.trim(),
    creator: $("ofCreator").value.trim(),
    trace: { kind: "plot", label: t.label,
             energies: S.xas.energies, values: t.y },
    conversion: { preset: "as_is" },
  };
}

function ofClearPreview() {
  $("ofMsg").textContent = "";
  $("ofSave").disabled = true;
  const el = $("ofPlot");
  el.style.display = "none";
  try { Plotly.purge(el); } catch { /* not plotted yet */ }
}

function ofOpen() {
  const usable = !S.xasNorm && S.valueMode !== "fit";
  const traces = usable ? ofTraces() : [];
  $("ofTrace").innerHTML = traces.map(t =>
    `<option value="${escH(t.value)}">${escH(t.label)}</option>`).join("");
  $("ofCreator").value = ofCreator();
  $("ofName").value = "";
  ofClearPreview();
  $("ofPreview").disabled = !traces.length;
  if (!traces.length)
    $("ofMsg").textContent = usable
      ? "no XAS traces are drawn yet"
      : "switch to the raw XAS view (not normalized / fit) to pick a trace";
  $("ofModal").style.display = "flex";
}

function ofClose() { $("ofModal").style.display = "none"; }

async function ofPost(extra) {
  const r = await fetch(`/api/dataset/${SCAN_ID}/offline_i0`, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(Object.assign(ofBody(), extra || {})),
  });
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.detail || `HTTP ${r.status}`);
  return j;
}

async function ofPreview() {
  if (!ofSelected()) return;
  $("ofMsg").textContent = "computing…";
  $("ofSave").disabled = true;
  try {
    const p = await ofPost({ preview: true });
    const el = $("ofPlot");
    el.style.display = "block";
    Plotly.react(el, [{ x: p.energies, y: p.flux, mode: "lines",
                        line: { color: "#e39a63", width: 1.6 } }], {
      paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
      font: { color: "#d7deec", size: 11 },
      margin: { l: 60, r: 12, t: 6, b: 34 },
      xaxis: { title: { text: "energy (eV)" }, gridcolor: "#2a3450",
               hoverformat: ".2f" },
      yaxis: { title: { text: "trace as plotted" }, gridcolor: "#2a3450" },
      showlegend: false,
    }, { responsive: true, displaylogo: false });
    const cov = p.ev_min == null ? "no coverage"
      : `covers ${fmtEv(p.ev_min)}–${fmtEv(p.ev_max)} eV`;
    $("ofMsg").textContent = `${cov}` +
      (p.n_nan ? ` · ${p.n_nan} gap${p.n_nan === 1 ? "" : "s"}` : "") +
      " — saving makes it a live off-line I0 source; the curve cannot be changed afterwards";
    $("ofSave").disabled = p.ev_min == null;
  } catch (e) {
    $("ofMsg").textContent = "cannot build: " + e.message;
  }
}

async function ofSave() {
  const creator = $("ofCreator").value.trim();
  try { localStorage.setItem(CREATOR_KEY, creator); } catch { /* private mode */ }
  $("ofSave").disabled = true;
  try {
    const e = await ofPost();
    const off = await api(projKey(S.info)
      ? `/api/offline_i0?project=${encodeURIComponent(projKey(S.info))}`
      : `/api/offline_i0`).catch(() => null);
    S.offlineEntries = (off && off.entries) || S.offlineEntries;
    ofClose();
    fillOfflineSel();
    setNormSource(`offline:${e.id}`);
  } catch (err) {
    $("ofMsg").textContent = "save failed: " + err.message;
    $("ofSave").disabled = false;
  }
}

$("createOfflineBtn").addEventListener("click", ofOpen);
$("createOfflineBtn").disabled = false;
$("ofTrace").addEventListener("change", ofClearPreview);
$("ofPreview").addEventListener("click", ofPreview);
$("ofSave").addEventListener("click", ofSave);
$("ofCancel").addEventListener("click", ofClose);
$("ofModal").addEventListener("mousedown", e => { if (e.target === $("ofModal")) ofClose(); });
