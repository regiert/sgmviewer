/* Shared app foundation (UI_PLAN.md phase 1).
   ES module imported by every page. Provides:
   - config loading (/api/config: mode, data dir state, version)
   - api() fetch wrapper with consistent error handling
   - toast + skeleton + banner helpers
   - header/breadcrumb renderer with mode indicator and help menu
   - status chip system (icon + text + colour, never colour alone)
   - URL-state helpers (view state in the query string, shareable URLs)

   Pages must not redefine the palette or re-implement any of this. */

import { startTour, showGlossary } from "./help.js";

// ---------------------------------------------------------------------------
// small utilities
// ---------------------------------------------------------------------------

export function esc(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
}

export function fmtBytes(n) {
  if (n == null) return "-";
  const u = ["B", "KiB", "MiB", "GiB", "TiB"];
  let i = 0;
  let v = Number(n);
  while (v >= 1024 && i < u.length - 1) { v /= 1024; i++; }
  return `${v.toFixed(i ? 1 : 0)} ${u[i]}`;
}

// ---------------------------------------------------------------------------
// config (mode / data dir / version) - loaded once per page
// ---------------------------------------------------------------------------

export const config = { mode: "staff", layout: "beamline", data_root: "",
                     needs_data_dir: false, version: "",
                     sgmcore_version: "", profiles_latest: null,
                     recents: [] };

export async function loadConfig() {
  try {
    const r = await fetch("/api/config");
    if (r.ok) Object.assign(config, await r.json());
  } catch { /* offline / test client: keep defaults */ }
  return config;
}

// ---------------------------------------------------------------------------
// api() fetch wrapper: JSON in/out, error detail extracted, toast on failure.
// Errors carry .status / .path so banners can explain and diagnostics can
// quote the failing request (UI_PLAN.md phase 4).
// ---------------------------------------------------------------------------

export const lastRequest = { path: null, status: null, ts: null };

export async function api(path, opts = {}) {
  const init = { headers: { "Accept": "application/json" }, ...opts };
  if (init.body != null && typeof init.body !== "string") {
    init.body = JSON.stringify(init.body);
    init.headers["Content-Type"] = "application/json";
  }
  let resp;
  try {
    resp = await fetch(path, init);
  } catch (exc) {
    lastRequest.path = path; lastRequest.status = "network error";
    lastRequest.ts = new Date().toISOString();
    throw new Error(`network error: ${exc.message}`);
  }
  lastRequest.path = path; lastRequest.status = resp.status;
  lastRequest.ts = new Date().toISOString();
  if (!resp.ok) {
    let detail = `${resp.status} ${resp.statusText}`;
    try {
      const j = await resp.json();
      if (j && j.detail) detail = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail);
    } catch { /* keep status text */ }
    const err = new Error(detail);
    err.status = resp.status;
    err.path = path;
    throw err;
  }
  if (resp.status === 204) return null;
  const ct = resp.headers.get("content-type") || "";
  return ct.includes("json") ? resp.json() : resp.text();
}

// ---------------------------------------------------------------------------
// toasts
// ---------------------------------------------------------------------------

let toastHost = null;

export function toast(msg, kind = "info", ms = 4500) {
  if (!toastHost) {
    toastHost = document.createElement("div");
    toastHost.id = "toasts";
    document.body.appendChild(toastHost);
  }
  const el = document.createElement("div");
  el.className = `toast ${kind}`;
  el.textContent = msg;
  toastHost.appendChild(el);
  setTimeout(() => el.remove(), ms);
}

// ---------------------------------------------------------------------------
// banners (inline messages inside a container)
// ---------------------------------------------------------------------------

export function banner(container, html, kind = "", title = "") {
  const el = document.createElement("div");
  el.className = `banner ${kind}`;
  el.innerHTML = (title ? `<div class="title">${esc(title)}</div>` : "") + html;
  container.prepend(el);
  return el;
}

// ---------------------------------------------------------------------------
// errors + diagnostics (UI_PLAN.md phase 4): every visible error says what
// happened, what to do next, and offers a copy-paste diagnostics bundle.
// ---------------------------------------------------------------------------

export function diagnosticsText(extra = {}) {
  const lines = [
    "SGM diagnostics",
    `time:        ${new Date().toISOString()}`,
    `app:         version ${config.version || "?"}, ${config.mode} mode`,
    `data root:   ${config.data_root || "(none)"}`,
    `sgmcore:     ${config.sgmcore_version || "?"}` +
      (config.profiles_latest ? `, profiles latest ${config.profiles_latest}` : ""),
    `browser:     ${navigator.userAgent}`,
    `page:        ${location.href}`,
    `last request:${lastRequest.path ? ` ${lastRequest.path} -> ${lastRequest.status} @ ${lastRequest.ts}` : " (none)"}`,
  ];
  for (const [k, v] of Object.entries(extra)) lines.push(`${k}: ${v}`);
  return lines.join("\n");
}

export async function copyToClipboard(text) {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    // clipboard API needs a secure context; fall back to a temp textarea
    try {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      const ok = document.execCommand("copy");
      ta.remove();
      return ok;
    } catch {
      return false;
    }
  }
}

function diagButton(extra) {
  const b = document.createElement("button");
  b.className = "btn sm ghost diag-copy";
  b.textContent = "Copy diagnostics";
  b.title = "copy version / browser / last-request info to the clipboard";
  b.addEventListener("click", async () => {
    const ok = await copyToClipboard(diagnosticsText(extra));
    b.textContent = ok ? "copied ✓" : "copy failed";
    setTimeout(() => { b.textContent = "Copy diagnostics"; }, 2500);
  });
  return b;
}

/**
 * Render an error inside `container` as a banner: what happened, the
 * server's message, an optional next step, and Copy diagnostics.
 * `exc` is what api() threw (or any Error). Returns the banner element.
 */
export function showError(container, exc, { title = "", next = "" } = {}) {
  const msg = exc && exc.message ? exc.message : String(exc ?? "unknown error");
  const el = document.createElement("div");
  el.className = "banner error";
  const head = document.createElement("div");
  head.className = "title";
  head.textContent = title || "something went wrong";
  el.appendChild(head);
  const body = document.createElement("div");
  body.textContent = msg;
  el.appendChild(body);
  if (next) {
    const nx = document.createElement("div");
    nx.className = "hint";
    nx.style.marginTop = "6px";
    nx.textContent = next;
    el.appendChild(nx);
  }
  const row = document.createElement("div");
  row.style.marginTop = "8px";
  row.appendChild(diagButton({ error: msg }));
  el.appendChild(row);
  container.prepend(el);
  return el;
}

/** Error as a toast with a Copy diagnostics action (for non-fatal spots). */
export function errorToast(exc, { next = "" } = {}) {
  if (!toastHost) {
    toastHost = document.createElement("div");
    toastHost.id = "toasts";
    document.body.appendChild(toastHost);
  }
  const msg = exc && exc.message ? exc.message : String(exc ?? "unknown error");
  const el = document.createElement("div");
  el.className = "toast error";
  const span = document.createElement("span");
  span.textContent = next ? `${msg} — ${next}` : msg;
  el.appendChild(span);
  el.appendChild(diagButton({ error: msg }));
  toastHost.appendChild(el);
  setTimeout(() => el.remove(), 12000);
  return el;
}

// ---------------------------------------------------------------------------
// skeleton loaders
// ---------------------------------------------------------------------------

export function skeleton(container, rows = 4, height = 22) {
  container.innerHTML = "";
  for (let i = 0; i < rows; i++) {
    const el = document.createElement("div");
    el.className = "skeleton";
    el.style.height = `${height}px`;
    el.style.marginBottom = "8px";
    container.appendChild(el);
  }
}

// ---------------------------------------------------------------------------
// status chip system
// One vocabulary, icon + text + colour. `kind` maps to the CSS chip class.
// ---------------------------------------------------------------------------

const CHIP_ICONS = {
  good: "✓", warn: "!", bad: "✕", info: "i", neutral: "–",
};

// status keys used across the app (normalization verdicts, scan states)
export const STATUSES = {
  good:          { label: "good",           kind: "good" },
  committed:     { label: "normalized",     kind: "good" },
  contaminated:  { label: "contaminated",   kind: "bad" },
  unverified:    { label: "unverified",     kind: "warn" },
  needs_review:  { label: "needs review",   kind: "warn" },
  not_applicable:{ label: "not applicable", kind: "neutral" },
  incomplete:    { label: "incomplete",     kind: "info" },
  not_analysed:  { label: "not analysed",   kind: "neutral" },
  error:         { label: "error",          kind: "bad" },
};

export function chip(statusOrLabel, kindOverride) {
  const st = STATUSES[statusOrLabel] || {
    label: statusOrLabel, kind: kindOverride || "neutral",
  };
  const kind = kindOverride || st.kind;
  return `<span class="chip ${kind}"><span class="dot">${CHIP_ICONS[kind] || ""}</span>${esc(st.label)}</span>`;
}

// ---------------------------------------------------------------------------
// header + breadcrumb renderer
// ---------------------------------------------------------------------------

export function renderHeader(crumbs = []) {
  const host = document.getElementById("app-header");
  if (!host) return;
  const modeBadge = config.mode === "staff"
    ? `<span class="mode-badge staff" data-tip="on-site staff: full catalogue visible">staff</span>`
    : `<span class="mode-badge" data-tip="user mode: only your data directory">user</span>`;
  const crumbsHtml = crumbs.map((c, i) => {
    const sep = i ? `<span class="sep">&rsaquo;</span>` : "";
    return sep + (c.href && i < crumbs.length - 1
      ? `<a href="${esc(c.href)}">${esc(c.label)}</a>`
      : `<span class="current">${esc(c.label)}</span>`);
  }).join("");
  host.className = "app-header";
  host.innerHTML = `
    <a class="brand" href="/">SGM Data</a>
    <nav class="crumbs" aria-label="breadcrumb">${crumbsHtml}</nav>
    ${modeBadge}
    <span class="help-wrap">
      <button class="help-btn" id="help-btn" aria-label="help" aria-haspopup="true">?</button>
      <div class="menu" id="help-menu" hidden role="menu">
        <div class="menu-title">Help</div>
        <a href="/" role="menuitem">Browse projects</a>
        <button class="menu-item" id="help-tour" role="menuitem">Take the tour</button>
        <button class="menu-item" id="help-glossary" role="menuitem">Glossary…</button>
        ${config.mode === "user" ? `<a href="/settings" role="menuitem">Settings…</a>` : ""}
        <button class="menu-item" id="help-diag" role="menuitem">Copy diagnostics</button>
        <hr>
        <div class="menu-title">About</div>
        <div class="menu-title" style="text-transform:none">version ${esc(config.version || "?")} &middot; ${esc(config.mode)} mode</div>
        ${config.needs_data_dir ? `<div class="menu-title" style="text-transform:none">choose a data directory to begin</div>` : ""}
      </div>
    </span>`;
  const btn = host.querySelector("#help-btn");
  const menu = host.querySelector("#help-menu");
  btn.addEventListener("click", (e) => {
    e.stopPropagation();
    menu.hidden = !menu.hidden;
  });
  const diag = host.querySelector("#help-diag");
  if (diag) diag.addEventListener("click", async () => {
    const ok = await copyToClipboard(diagnosticsText({ source: "help menu" }));
    menu.hidden = true;
    toast(ok ? "diagnostics copied to the clipboard" : "copy failed", ok ? "good" : "bad");
  });
  const tour = host.querySelector("#help-tour");
  if (tour) tour.addEventListener("click", () => {
    menu.hidden = true;
    startTour();
  });
  const gloss = host.querySelector("#help-glossary");
  if (gloss) gloss.addEventListener("click", () => {
    menu.hidden = true;
    showGlossary();
  });
  document.addEventListener("click", () => { menu.hidden = true; });
}

// ---------------------------------------------------------------------------
// URL state helpers: view state lives in the query string so every view is
// shareable/bookmarkable.
// ---------------------------------------------------------------------------

export function getUrlState() {
  return Object.fromEntries(new URLSearchParams(location.search));
}

export function setUrlState(patch, replace = true) {
  const p = new URLSearchParams(location.search);
  for (const [k, v] of Object.entries(patch)) {
    if (v == null || v === "") p.delete(k);
    else p.set(k, String(v));
  }
  const qs = p.toString();
  const url = location.pathname + (qs ? `?${qs}` : "") + location.hash;
  if (replace) history.replaceState(null, "", url);
  else history.pushState(null, "", url);
}

export function onUrlChange(fn) {
  window.addEventListener("popstate", fn);
  return fn;
}

// ---------------------------------------------------------------------------
// project / scan context for the current page
// ---------------------------------------------------------------------------

export const context = { project: null, scanId: null };

export function setContext({ project = null, scanId = null } = {}) {
  if (project != null) context.project = project;
  if (scanId != null) context.scanId = Number(scanId);
}

// ---------------------------------------------------------------------------
// bootstrap: pages call this instead of duplicating init
// ---------------------------------------------------------------------------

export async function initPage({ crumbs = [] } = {}) {
  await loadConfig();
  renderHeader(typeof crumbs === "function" ? crumbs() : crumbs);
}