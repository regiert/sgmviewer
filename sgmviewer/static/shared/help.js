// ---------------------------------------------------------------------------
// shared/help.js - first-run tour + glossary (UI_PLAN.md phase 4).
//
// Self-contained on purpose: app.js imports from here, never the reverse
// (no import cycle). No framework, no dependencies.
// ---------------------------------------------------------------------------

const TOUR_KEY = "sgm.tour.v1";

const esc = (s) => String(s ?? "")
  .replace(/&/g, "&amp;").replace(/</g, "&lt;")
  .replace(/>/g, "&gt;").replace(/"/g, "&quot;");

// ---------------------------------------------------------------------------
// glossary: the terms a visiting user meets in the UI. Wording follows the
// scanner/normalization docstrings (sgmviewer.scanner.classify,
// sgmviewer.normalization, sgmcore.flux).
// ---------------------------------------------------------------------------

export const GLOSSARY = [
  ["edge",
   "The absorption edge of an element (e.g. Fe K, N K, C K): the energy " +
   "range where its core electrons get excited. Scans are grouped, " +
   "analysed and normalized per edge."],
  ["I0",
   "Incident beam intensity measured with the gas ion chambers (charge in " +
   "nC per energy). Dividing the sample signal by I0 corrects beam drift - " +
   "the i0_inline normalization method."],
  ["BN reference",
   "A boron nitride (hBN) reference measurement used as a flux standard. " +
   "The bn_bpfy method normalizes with the detector ROI rate on the BN " +
   "reference (B PFY window, ~200 eV)."],
  ["PD reference",
   "The AXUV100 photodiode at the end of the beamline. The pd_axuv100 " +
   "method normalizes with its count rate; a scan can also be normalized " +
   "with its own PD channel."],
  ["contaminated",
   "The I0 channel shows contaminant-edge features or excess noise inside " +
   "the scan window: its I0 cannot be trusted for inline normalization. " +
   "Flagged for review - never silently normalized."],
  ["unverified",
   "Automatic I0 quality assessment was inconclusive. A human has to " +
   "review the scan before it can be normalized."],
  ["stack",
   "Spectroscopy scan: energy-resolved - two or more energy directories. " +
   "An interrupted stack is still a stack; its completeness shows up as a " +
   "health finding."],
  ["map",
   "Spatial scan at one energy: an image across the sample surface " +
   "(single energy directory, or a flat directory). A quick overview " +
   "scan without energy directories (a 'survey') is a map."],
  ["detector energy calibration",
   "The gain/offset applied to an SDD detector's channels so a channel " +
   "number maps to an X-ray energy. Determined per scan from the element " +
   "lines the SDDs share, pooled over time into epochs. This is what the " +
   "Detector calibration tab and the project's calibration card refer to."],
  ["incident energy calibration",
   "Calibration of the beamline monochromator: the incident photon energy " +
   "vs the monochromator encoder (e.g. against a Si 111 reference). Not " +
   "yet implemented in this tool - until then 'energy calibration' in the " +
   "UI always means the detector one."],
];

// ---------------------------------------------------------------------------
// tour: 4 steps on the home page (the entry point). Dismissible, replayable
// from the help menu, auto-runs once per browser.
// ---------------------------------------------------------------------------

export const TOUR_STEPS = [
  {
    target: "#q",
    title: "Find your project",
    text: "Search by project name, PI, or edge. Press Enter to open the " +
          "first match.",
  },
  {
    target: "#projTable",
    title: "Open a project",
    text: "Click a row to see all of its scans - stacks and maps, " +
          "with their normalization state.",
  },
  {
    target: null,
    title: "Look inside a scan",
    text: "Each scan opens in a viewer: XAS spectra, maps and XRF, with " +
          "PNG/CSV export and shareable links.",
  },
  {
    target: "#help-btn",
    title: "Help is here",
    text: "The glossary explains the terms (edge, I0, BN/PD reference, " +
          "verdicts...). You can replay this tour from here too.",
  },
];

function tourDone() {
  try { return localStorage.getItem(TOUR_KEY) === "1"; }
  catch { return true; }   // storage blocked: never nag
}

function markTourDone() {
  try { localStorage.setItem(TOUR_KEY, "1"); } catch { /* fine */ }
}

/** Run the tour once per browser (call after the home page has rendered). */
export function maybeAutoTour(steps = TOUR_STEPS) {
  if (tourDone()) return;
  if (!document.querySelector(steps[0].target || "main")) return;
  startTour(steps);
}

/** Overlay tour: dims the page, highlights each step's target, and walks
 *  through *steps* ({target, title, text}). Esc / Skip ends it. */
export function startTour(steps = TOUR_STEPS) {
  stopTour();
  const overlay = document.createElement("div");
  overlay.id = "sgmTour";
  overlay.className = "tour-overlay";
  document.body.appendChild(overlay);

  const hl = document.createElement("div");
  hl.className = "tour-highlight";
  overlay.appendChild(hl);
  const card = document.createElement("div");
  card.className = "tour-card";
  overlay.appendChild(card);

  let i = 0;
  const close = () => { markTourDone(); stopTour(); };

  function renderStep() {
    const s = steps[i];
    const target = s.target ? document.querySelector(s.target) : null;
    if (target) {
      const r = target.getBoundingClientRect();
      hl.hidden = false;
      hl.style.left = `${r.left - 6}px`;
      hl.style.top = `${r.top - 6}px`;
      hl.style.width = `${r.width + 12}px`;
      hl.style.height = `${r.height + 12}px`;
      // scroll the target into view so the highlight lands on it
      target.scrollIntoView({ block: "nearest", inline: "nearest" });
    } else {
      hl.hidden = true;
    }
    card.innerHTML = `
      <div class="tour-step">step ${i + 1} of ${steps.length}</div>
      <div class="tour-title">${esc(s.title)}</div>
      <div class="tour-text">${esc(s.text)}</div>
      <div class="tour-row">
        <button class="btn sm ghost" id="tourSkip">Skip tour</button>
        <span style="flex:1"></span>
        ${i > 0 ? `<button class="btn sm" id="tourBack">Back</button>` : ""}
        <button class="btn sm primary" id="tourNext">
          ${i === steps.length - 1 ? "Done" : "Next"}</button>
      </div>`;
    // position: below the highlight when it fits, else centered
    requestAnimationFrame(() => {
      const cr = card.getBoundingClientRect();
      if (target) {
        const r = target.getBoundingClientRect();
        let top = r.bottom + 14;
        if (top + cr.height > innerHeight - 12) top = Math.max(12, r.top - cr.height - 14);
        let left = Math.min(Math.max(12, r.left), innerWidth - cr.width - 12);
        card.style.top = `${top}px`;
        card.style.left = `${left}px`;
      } else {
        card.style.top = `${Math.max(12, (innerHeight - cr.height) / 2)}px`;
        card.style.left = `${Math.max(12, (innerWidth - cr.width) / 2)}px`;
      }
    });
    card.querySelector("#tourSkip").addEventListener("click", close);
    const back = card.querySelector("#tourBack");
    if (back) back.addEventListener("click", () => { i--; renderStep(); });
    card.querySelector("#tourNext").addEventListener("click", () => {
      if (i === steps.length - 1) close();
      else { i++; renderStep(); }
    });
  }

  const onKey = (e) => { if (e.key === "Escape") close(); };
  document.addEventListener("keydown", onKey);
  overlay._cleanup = () => document.removeEventListener("keydown", onKey);
  overlay._onResize = () => renderStep();
  window.addEventListener("resize", overlay._onResize);
  renderStep();
}

export function stopTour() {
  const el = document.getElementById("sgmTour");
  if (!el) return;
  el._cleanup && el._cleanup();
  el._onResize && window.removeEventListener("resize", el._onResize);
  el.remove();
}

// ---------------------------------------------------------------------------
// glossary modal
// ---------------------------------------------------------------------------

export function showGlossary() {
  const back = document.createElement("div");
  back.className = "glossary-back";
  const dlg = document.createElement("div");
  dlg.className = "glossary";
  dlg.innerHTML = `
    <div class="glossary-head">
      <div class="tour-title">Glossary</div>
      <button class="btn sm ghost" id="glossaryClose" aria-label="close">✕</button>
    </div>
    <dl>
      ${GLOSSARY.map(([term, def]) =>
        `<dt>${esc(term)}</dt><dd>${esc(def)}</dd>`).join("")}
    </dl>`;
  back.appendChild(dlg);
  document.body.appendChild(back);
  const close = () => {
    back.remove();
    document.removeEventListener("keydown", onKey);
  };
  const onKey = (e) => { if (e.key === "Escape") close(); };
  document.addEventListener("keydown", onKey);
  back.addEventListener("click", (e) => { if (e.target === back) close(); });
  dlg.querySelector("#glossaryClose").addEventListener("click", close);
}