"use strict";

// ---------------- exports (phase 3c) ----------------
// Plotly's modebar already offers PNG for the XAS and XRF plots, so this
// file only adds what the modebar cannot do:
//   - the map as PNG (it is a canvas, not a Plotly figure)
//   - the XAS curves as CSV, raw and/or normalized, with column headers,
//     units and provenance comment lines

function downloadBlob(blob, name) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}

function exportMapPng() {
  const canvas = $("mapCanvas");
  if (!canvas.toBlob) return;
  canvas.toBlob(b => {
    if (b) downloadBlob(b, `sgm_scan${SCAN_ID}_map.png`);
  }, "image/png");
}

// CSV of what is currently on the XAS plot. Raw view: ROI-sum curves per
// detector. Normalized view: the flux-divided (and, when available,
// edge-step-normalised) curves plus F(E) itself.
function exportXasCsv() {
  const d = S.info || {};
  const name = (d.scan_name || `scan${SCAN_ID}`).replace(/[^\w.-]+/g, "_");
  const lines = [];
  const comment = t => lines.push("# " + t);
  comment("SGM dataset export");
  comment(`scan: ${d.scan_name || SCAN_ID} (id ${SCAN_ID})` +
          (projKey(d) ? `, project ${projKey(d)}` : ""));
  comment(`generated: ${new Date().toISOString()}`);
  if (S.xroi) comment(`xrf roi: ${fmtEv(S.xroi[0])}-${fmtEv(S.xroi[1])} eV`);
  if (S.mroi) comment(`map roi: ${S.mroi.map(v => +v.toFixed(3)).join(",")}`);
  if (S.eroi) comment(`excitation window: ${S.eroi[0]}-${S.eroi[1]} eV`);

  const ni = S.xasNormInfo;
  if (S.xasNorm && ni) {
    comment(`view: normalized - F(E) method ${ni.method} (${ni.source || "?"})` +
            (ni.ref_scan_id ? `, reference scan ${ni.ref_scan_id}` : ""));
    if (S.ipfy)
      comment("IPFY: detector columns are the raw sums inverted (1/x) before " +
              "F(E) division / edge step - the server applied the inversion");
    const dets = Object.keys(ni.intensity_flux || {});
    const hasEdge = Object.keys(ni.intensity_edge || {}).length > 0;
    comment(hasEdge
      ? "columns: energy_eV, flux(eV^-1 s^-1), then <det>_flux and <det>_edge per detector"
      : "columns: energy_eV, flux(eV^-1 s^-1), then <det>_flux per detector (no monotonic edge)");
    const header = ["energy_eV", "flux"];
    for (const det of dets) {
      header.push(`${det}_flux`);
      if (hasEdge) header.push(`${det}_edge`);
    }
    lines.push(header.join(","));
    const n = (ni.energies || []).length;
    for (let i = 0; i < n; i++) {
      const row = [ni.energies[i], (ni.flux || [])[i]];
      for (const det of dets) {
        row.push((ni.intensity_flux[det] || [])[i]);
        if (hasEdge) row.push((ni.intensity_edge[det] || [])[i]);
      }
      lines.push(row.map(v => (v == null || !isFinite(v)) ? "" : v).join(","));
    }
  } else if (S.xas) {
    const inv = S.ipfy && !S.xasNorm && !S.xasFit;
    comment(inv
      ? "view: raw XRF ROI sums, inverted - IPFY (1/x); SDD points with x <= 0 omitted"
      : "view: raw XRF ROI sums (counts)");
    const dets = Object.keys(S.xas.intensities || {});
    comment(inv
      ? "columns: energy_eV, then one column per SDD detector (1/counts)"
      : "columns: energy_eV, then one column per detector (counts)");
    lines.push(["energy_eV", ...dets].join(","));
    const es = S.xas.energies || [];
    for (let i = 0; i < es.length; i++) {
      const row = [es[i]];
      for (const det of dets) row.push(ipfyY(det, (S.xas.intensities[det] || [])[i]));
      lines.push(row.map(v => (v == null || !isFinite(v)) ? "" : v).join(","));
    }
  } else {
    return;
  }
  downloadBlob(new Blob([lines.join("\n") + "\n"], { type: "text/csv" }),
               `sgm_${name}_xas.csv`);
}

$("expMapPng").addEventListener("click", exportMapPng);
$("expXasCsv").addEventListener("click", exportXasCsv);