"use strict";

// ---------------- virtual scans (GEN12_PLAN G5/G7) ----------------
// /dataset/{-gid}: a synthesized group served through the gen3 viewer.
// A group that is not synthesized yet answers /info with 422 and main.js
// hands over here. The page then shows the group's FIRST FILE in the
// ordinary viewer (/dataset/{first member}?group={gid}) with the group
// box on top: the member file list - a table with the project's Scans-tab
// columns (sample · type · command · energy range · size · date), a
// checkbox per file (which scans the virtual dataset pools) and a link
// from each row into that file's own XAS/XRF view - plus the Synthesize
// job (bin-width choice from the server), progress, cancel and, when a
// run started here finishes built, the combined view opening itself.
// Once synthesized, /dataset/{-gid} is the ordinary viewer and the group
// box mounts above it (G7), so the file list and the selection stay one
// click away from the analysis surface. A group without any member row
// falls back to a standalone panel.
//
// Classic script: shares the page's globals ($, api, SCAN_ID, toast,
// showError, errorToast). Wrapped in an IIFE so none of its helpers can
// collide with the other dataset modules.

(function () {

  const esc = s => String(s == null ? "" : s)
    .replace(/[&<>"']/g, c => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    }[c]));

  // the page's api() helper is GET-only; the job endpoints are not
  async function apiWrite(path, method) {
    const r = await fetch(path, { method });
    if (!r.ok) {
      const err = new Error(
        (await r.json().catch(() => ({}))).detail || r.status);
      err.status = r.status;
      throw err;
    }
    return r.json();
  }

  // the viewer's own bytes label (state.js loads before this script)
  function bytesOf(n) {
    if (n == null) return "";
    return typeof fmtBytesShort === "function" ? fmtBytesShort(n)
                                               : `${n} B`;
  }

  let pollTimer = null;
  let API = "";            // /api/sample/{project}/{gid} of this group
  let PROJECT = "";
  let GID = 0;
  let MODE = "panel";      // panel | viewer (member page) | combined
  let BAR = false;         // true: the box sits over a viewer
  let LAST_SAMP = null;
  let MEMBERS = [];        // the members with an id (the file list)
  let appliedSel = null;   // the persisted selection last applied to boxes
  let seenKey = null;      // combined mode: the cache the view below has
  let autoOpen = false;    // a run this page started: when it finishes
                           // built, the combined view opens itself

  async function loadGroup(gid) {
    return api(`/api/group/${gid}`);
  }

  // ---------------- entry 1: /dataset/{-gid}, not synthesized --------- #

  window.initVirtualScan = async function (exc) {
    const gid = -Number(SCAN_ID);
    const main = document.querySelector("main");
    if (!(gid > 0) || !main) return;
    // the group's identity first: an unknown (or out-of-scope) group is
    // the honest 404, rendered like any missing scan
    let G;
    try {
      G = await loadGroup(gid);
    } catch (e) {
      if (window.showError) {
        window.showError(main, e, {
          title: e.status === 404 ? "group not found"
                                  : "could not load this group",
          next: e.status === 404
            ? "the group may have been recomputed - open the project's Groups tab again"
            : "check the server is running, then reload the page",
        });
      }
      return;
    }
    // show the first file: the ordinary viewer on the group's first
    // member, the group box on top carries the file list + synthesis
    const first = MEMBERS_FIRST(G);
    if (first) {
      location.replace(`/dataset/${first.id}?group=${gid}`);
      return;
    }
    // no member row to show: the standalone panel
    const name = G.sample_name || G.sample || `group ${gid}`;
    if (window.setCrumbs && G.project) {
      window.setCrumbs([
        { label: "Projects", href: "/" },
        { label: G.project,
          href: "/project/" + encodeURIComponent(G.project) },
        { label: `${name} (group ${gid})` },
      ]);
    }
    const t = $("title");
    if (t) t.textContent = `${name} — group ${gid}`;
    document.title = `${name} — group ${gid}`;
    main.innerHTML = `<section class="panel" id="groupBar"
        style="max-width:760px;margin:24px auto;grid-column:1/-1"></section>`;
    mountBar(G, "panel");
  };

  // ---------------- entry 2: a member's page with ?group= ------------- #

  async function initGroupBar() {
    const gid = Number(new URLSearchParams(location.search).get("group"));
    if (!(gid > 0) || !(Number(SCAN_ID) > 0)) return;
    let G;
    try { G = await loadGroup(gid); } catch { return; }   // no bar, no harm
    if (!(G.members || []).some(m => m.id === Number(SCAN_ID))) return;
    const main = document.querySelector("main") || document.body;
    const bar = document.createElement("section");
    bar.className = "panel";
    bar.id = "groupBar";
    bar.style.margin = "0 0 10px";
    bar.style.gridColumn = "1 / -1";      // main is a 2-column grid
    main.insertBefore(bar, main.firstChild);
    mountBar(G, "viewer");
  }

  // ---------------- entry 3: the combined view of a built group ------- #
  // /dataset/{-gid} once synthesized is the ordinary viewer; the group
  // box (file list + selection + rebuild) mounts above it, so switching
  // the selection never means navigating away from the analysis. Not
  // synthesized: this exits quietly and main.js's 422 handover runs.

  async function initVirtualBuilt() {
    if (!(Number(SCAN_ID) < 0)) return;
    const gid = -Number(SCAN_ID);
    if (!(gid > 0)) return;
    let G;
    try { G = await loadGroup(gid); } catch { return; }
    const main = document.querySelector("main");
    if (!main || document.getElementById("groupBar")) return;
    let SAMP;
    try {
      SAMP = await api(`/api/sample/${encodeURIComponent(G.project)}/${gid}`);
    } catch { return; }
    if (!SAMP.built) return;    // the 422 handover owns the unbuilt page
    const bar = document.createElement("section");
    bar.className = "panel";
    bar.id = "groupBar";
    bar.style.margin = "0 0 10px";
    bar.style.gridColumn = "1 / -1";
    main.insertBefore(bar, main.firstChild);
    mountBar(G, "combined");
  }

  function MEMBERS_FIRST(G) {
    return (G.members || []).find(m => m && m.id != null);
  }

  // ---------------- the group box -------------------------------------- #

  function mountBar(G, mode) {
    GID = G.id;
    MODE = mode;
    BAR = mode !== "panel";
    MEMBERS = (G.members || []).filter(m => m && m.id != null);
    const name = G.sample_name || G.sample || `group ${GID}`;
    const idx = MEMBERS.findIndex(m => m.id === Number(SCAN_ID));
    const shown = mode === "viewer" && idx >= 0
      ? `showing file ${idx + 1} of ${G.n_files}` : "";
    $("groupBar").innerHTML = `
      <div class="row" style="gap:10px;flex-wrap:wrap;align-items:baseline">
        <b>group · ${esc(name)}</b>
        <span class="dim" style="font-size:12.5px">
          ${G.n_files} files · ${esc(G.command || "(no command)")} ·
          ${esc((G.first_ts || "").slice(0, 16))} –
          ${esc((G.last_ts || "").slice(0, 16))}
          ${G.lims_type ? `· <span class="chip">${esc(G.lims_type)}</span>`
                        : ""}
          ${shown ? "· " + shown : ""}
        </span>
      </div>
      ${MEMBERS.length ? `
      <div id="virtFiles" style="margin-top:8px"></div>` : ""}
      <div id="virtAct" class="toolbar" style="margin:8px 0 0"></div>
      <div id="virtBody" style="margin-top:8px"></div>
      <div class="hint dim" id="virtHint" style="margin-top:8px;font-size:12px">
        The combined view bins every member file onto one energy grid,
        keeping each detector's full XRF spectrum and the analog
        channels, and averages per measured point - the independent scans
        add up to a much better signal-to-noise. Uncheck a file to leave
        it out of the synthesis; the table carries the project's Scans-tab
        columns (hover a row for its file name) and each row's sample
        opens that file on its own.
      </div>`;
    if (MEMBERS.length) renderFiles();
    refresh(G.project);
  }

  // the file list: a table with the project's Scans-tab columns (G7:
  // sample · type · command · energy range · size · date - status left
  // out, every gen1/2 member resolves to "n/a" there) plus the leading
  // selection checkbox. The sample cell links into the file's own view,
  // the file name rides as the row tooltip like the Scans tab. All
  // checked by default; the persisted selection (the last successful
  // build) is applied by refresh() once it arrives.
  function renderFiles() {
    const cur = Number(SCAN_ID);
    $("virtFiles").innerHTML =
      `<div style="max-height:42vh;overflow:auto;border:1px solid var(--line);border-radius:6px">` +
      `<table class="tbl">
        <thead><tr>
          <th style="width:26px" title="include the file in the synthesis"></th>
          <th>sample</th><th>type</th><th>command</th>
          <th>energy range</th><th class="num">size</th><th>date</th>
        </tr></thead>
        <tbody>` +
      MEMBERS.map(m => fileRow(m, cur)).join("") +
      `</tbody></table></div>` +
      `<div class="toolbar" style="margin:6px 0 0;gap:10px">` +
      `<span class="dim" style="font-size:12px" id="vCount"></span>` +
      `<button class="btn sm" id="vAll" title="put every file back into the selection">all</button>` +
      `</div>`;
    $("virtFiles").addEventListener("change", onSelectionChange);
    $("vAll").onclick = () => {
      $("virtFiles").querySelectorAll("input[type=checkbox]")
        .forEach(b => { b.checked = true; });
      onSelectionChange();
    };
  }

  // one member row - the same cells the project's Scans tab renders for
  // a gen1/2 scan (project.html scanRow), minus the status column
  function fileRow(m, cur) {
    const isCur = m.id === cur;
    const label = m.sample_name || m.sample || m.name;
    const k = m.nxs_kind;
    const kTxt = k === "stack" ? "Stack" : k === "map" ? "Map"
      : k === "other" ? "OTH" : "·";
    const tip = `${m.kind || "?"}${m.lims_type ? " · " + m.lims_type : ""}` +
      `${k ? " · " + k : " · not inspected yet"}`;
    const en = m.ev_min != null
      ? `${(+m.ev_min).toFixed(2)} – ${(+m.ev_max).toFixed(2)} eV` : "";
    return `<tr${isCur ? ' class="cur"' : ""} title="${esc(m.name)}">
      <td><input type="checkbox" data-mid="${m.id}" checked
          title="include ${esc(m.name)} in the synthesis"></td>
      <td class="name-cell"><a href="/dataset/${m.id}?group=${GID}"` +
      `${isCur ? ' style="font-weight:600;color:inherit"' : ""}>` +
      `${esc(label)}</a></td>
      <td class="nowrap" title="${esc(tip)}">${kTxt}</td>
      <td class="cmd-cell" title="${esc(m.command || "")}">` +
      `${m.command ? esc(m.command) : '<span class="dim">–</span>'}</td>
      <td class="dim nowrap">${en}</td>
      <td class="num dim nowrap" title="${m.bytes != null
        ? m.bytes + " bytes on disk" : "size unknown"}">` +
      `${esc(bytesOf(m.bytes) || "-")}</td>
      <td class="dim nowrap">${esc((m.ts || "").slice(0, 16))}</td>
    </tr>`;
  }

  function boxes() {
    return $("virtFiles")
      ? [...$("virtFiles").querySelectorAll("input[type=checkbox]")]
      : [];
  }

  function selectedIds() {
    return boxes().filter(b => b.checked).map(b => Number(b.dataset.mid));
  }

  function onSelectionChange() {
    updateCount();
    renderActions();
  }

  function updateCount() {
    const el = $("vCount");
    if (!el) return;
    const n = selectedIds().length;
    el.textContent = `${n} of ${MEMBERS.length} selected` +
      (n < MEMBERS.length ? " - the rest stay out of the synthesis" : "");
  }

  // snap the boxes to a persisted selection - but only when it actually
  // changed (polling must not fight the user's in-flight toggles; the
  // persisted selection moves only when a build succeeds)
  function applyPersisted(excluded) {
    const key = [...excluded].map(Number).sort((a, b) => a - b).join(",");
    if (key === appliedSel) return;
    appliedSel = key;
    const ex = new Set(excluded.map(Number));
    boxes().forEach(b => { b.checked = !ex.has(Number(b.dataset.mid)); });
    updateCount();
  }

  // ---------------- synthesis state ----------------------------------- #

  async function refresh(project) {
    PROJECT = project;
    API = `/api/sample/${encodeURIComponent(project)}/${GID}`;
    let SAMP;
    try { SAMP = await api(API); }
    catch (e) {
      $("virtBody").innerHTML =
        `<div class="banner error"><div class="title">synthesis state</div>` +
        esc(e.message) + "</div>";
      return;
    }
    clearTimeout(pollTimer);
    LAST_SAMP = SAMP;
    if (!BAR && SAMP.built) {
      // standalone panel: straight into the real view
      location.reload();
      return;
    }
    // a run this page started, finished and built: the combined view is
    // the point of the job - open it instead of waiting for a click; a
    // failed, cancelled or refused run leaves the user on their page
    const j = SAMP.job || {};
    if (MODE === "viewer" && autoOpen && SAMP.built && !j.running &&
        !j.error && !j.cancelled && !j.meta_only) {
      location.href = `/dataset/${-GID}`;
      return;
    }
    applyPersisted(SAMP.excluded || []);
    // combined mode: the viewer below rendered a particular cache (the
    // first refresh pins it - even mid-job, /info then answered with
    // the cache that was there); when a rebuild replaces it, reload so
    // the analysis shows the new data
    if (MODE === "combined" && SAMP.built) {
      if (seenKey === null) seenKey = SAMP.cache_key;
      else if (!(SAMP.job && SAMP.job.running) &&
               SAMP.cache_key !== seenKey) {
        location.reload();
        return;
      }
    }
    renderActions();
    renderBody(SAMP);
    if (SAMP.job && SAMP.job.running) {
      pollTimer = setTimeout(() => refresh(project), 1000);
    }
  }

  // the action row: Synthesize / Rebuild (with the bin-width choice) -
  // it stays available once the group is built (G7b: rebuilding at
  // another spacing keeps the earlier dataset, so there is always
  // something to switch between), plus - when built and the selection
  // matches - the way into the combined view. Re-rendered on every
  // selection change, never clobbering the file list.
  function renderActions() {
    const box = $("virtAct");
    if (!box) return;
    const S = LAST_SAMP;
    if (!S || (S.job && S.job.running)) { box.innerHTML = ""; return; }
    const total = MEMBERS.length;
    const ids = selectedIds();
    const persisted = new Set((S.excluded || []).map(Number));
    const sorted = a => [...a].sort((x, y) => x - y).join(",");
    const dirty = sorted(ids) !==
      sorted(MEMBERS.map(m => m.id).filter(i => !persisted.has(i)));
    const near = (a, b) => a != null && b != null && Math.abs(a - b) < 1e-9;
    const activeW = S.built && S.meta ? S.meta.bin_w : null;
    // G7b: the spacings with a cache for this selection. The choices are
    // the server's nice widths plus any cached width outside them (a
    // dataset that exists must stay reachable); a cached one switches
    // instantly, the active one is what the view below shows.
    const choices = (S.nice_widths || []).slice();
    for (const x of (S.widths || []))
      if (!choices.some(c => near(c, x.bin_w))) choices.push(x.bin_w);
    const opts = [`<option value="">auto</option>`].concat(
      choices.map(w => {
        const rec = (S.widths || []).find(x => near(x.bin_w, w));
        const mark = rec && rec.cached
          ? (near(activeW, w) ? " · in use" : " · cached") : "";
        return `<option value="${w}"${near(activeW, w)
          ? " selected" : ""}>${w} eV${mark}</option>`;
      }));
    const label = !S.built
      ? (ids.length < total
          ? `Synthesize ${ids.length} of ${total} files` : "Synthesize")
      : (ids.length < total
          ? `Rebuild with ${ids.length} of ${total} files`
          : "Rebuild");
    const open = S.built && !dirty && MODE !== "combined"
      ? `<a class="btn primary" href="/dataset/${-GID}">Open combined ` +
        `view</a>` : "";
    const builtN = S.built
      ? total - [...persisted].filter(i =>
          MEMBERS.some(m => m.id === i)).length : 0;
    const hint = !S.built
      ? `<span class="dim" style="font-size:12px">reads each selected member file once, bins every detector onto the common grid, caches the result - a second open is instant</span>`
      : dirty
        ? `<span class="dim" style="font-size:12px">the selection differs from the built dataset - rebuilding caches the new selection separately, the built one stays</span>`
        : `<span class="dim" style="font-size:12px">built for ${builtN} of ${total} file${builtN === 1 ? "" : "s"} at ${activeW != null ? activeW + " eV" : "auto spacing"}${
            MODE === "combined" ? " - the view below shows it" : ""}; ` +
          `each spacing is cached separately, switching back is instant</span>`;
    box.innerHTML = `${open}
      <button class="btn primary" id="vSynth"${
        ids.length ? "" : " disabled"}>${label}</button>
      <label title="excitation bin width of the synthesized grid - auto picks the first that keeps the energy coverage honest; a cached spacing switches without rebuilding">bin width
        <select id="vBinW">
          ${opts.join("")}
        </select></label>
      ${hint}`;
    const btn = $("vSynth");
    if (btn) btn.onclick = startRun;
  }

  function renderBody(SAMP) {
    const box = $("virtBody");
    const job = SAMP.job || {};
    if (job.running) {
      const pct = job.total ? Math.round(100 * job.done / job.total) : 0;
      box.innerHTML = `
        <div class="toolbar"><b>synthesizing…</b>
          <span class="dim">${esc(job.stage || "")} ${job.done}/${job.total}` +
          `${job.current ? " · " + esc(job.current) : ""}` +
          `${job.eta_s != null ? " · eta " + job.eta_s + "s" : ""}</span></div>
        <div style="height:8px;background:var(--panel2);border-radius:4px;overflow:hidden">
          <div style="height:100%;width:${pct}%;background:var(--acc)"></div></div>
        <div class="toolbar" style="margin-top:8px">
          <button class="btn sm" id="vCancel">Cancel</button>
          <span class="dim" style="font-size:12px">a cancelled pass stores
          nothing - the group stays as it was</span></div>`;
      $("vCancel").onclick = () =>
        apiWrite(API + "/run", "DELETE")
          .then(() => (window.toast || (() => {}))("cancelling between files…"))
          .catch(e => (window.errorToast || console.error)(e));
      return;
    }
    box.innerHTML = "";
    if (SAMP.built) {
      const m = SAMP.meta || {};
      // G6b: a 2D en x gap mesh builds instead of a stack - the combined
      // view is the energy x gap map (x axis *is* energy), so the hint
      // stops describing the stack's energy grid
      if (m.kind === "mesh") {
        const h = $("virtHint");
        if (h) h.textContent =
          "The combined view pools every selected member onto one energy " +
          "× gap mesh: each cell keeps the summed spectra of the measured " +
          "points that fell into it (its energy bin × its undulator-gap " +
          "step), and cells no point fell into stay honest holes - never " +
          "interpolated. The individual files stay in the project's Scans " +
          "tab.";
      }
      box.innerHTML = `<div class="dim" style="font-size:12px">${
        m.kind === "mesh"
          ? `2D energy × gap mesh: ${m.n_seg} gap steps × ${m.n_bins} ` +
            `energy bins · ${m.bin_w} eV`
          : `synthesized: ${
              m.n_bins != null ? m.n_bins + " bins · " : ""}${
              m.bin_w != null ? m.bin_w + " eV · " : ""}${
              esc(m.classification || "")}`}</div>`;
      return;
    }
    if (job.error) {
      box.innerHTML =
        `<div class="banner error"><div class="title">synthesis failed</div>` +
        esc(job.error) + "</div>";
    } else if (job.meta_only) {
      box.innerHTML =
        `<div class="banner warn"><div class="title">nothing usable in this group</div>` +
        `every member was excluded (unreadable file, no SDD detectors, or ` +
        `disjoint energy windows) - the group stays listed, nothing to serve.</div>`;
      return;   // re-running the same pass would exclude the same members
    }
  }

  async function startRun() {
    const q = [];
    const sel = $("vBinW");
    if (sel && sel.value) q.push(`bin_w=${encodeURIComponent(sel.value)}`);
    const ids = new Set(selectedIds());
    const excluded = MEMBERS.map(m => m.id).filter(i => !ids.has(i));
    if (excluded.length) q.push(`exclude=${excluded.join(",")}`);
    const btn = $("vSynth");
    if (btn) btn.disabled = true;
    try {
      await apiWrite(API + "/run" + (q.length ? "?" + q.join("&") : ""),
                     "POST");
      autoOpen = true;             // finished built -> combined view
      await refresh(PROJECT);      // the job is up: show its progress
    } catch (e) {
      (window.errorToast || console.error)(e);
      if (btn) btn.disabled = false;
    }
  }

  // a member's page opened from a group: mount the box once the page's
  // own boot has had the DOM (this script loads after main.js); the
  // built group's combined view gets its box too (G7)
  initGroupBar();
  initVirtualBuilt();

})();
