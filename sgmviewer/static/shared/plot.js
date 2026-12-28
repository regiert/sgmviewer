/* Shared Plotly template (UI_PLAN.md phase 1).
   One dark template for every plot: transparent paper/plot background over
   the app background, app grid colour, consistent fonts, axis titles always
   { text: ... } objects. Plus the fixed per-detector colour used by both
   the XRF and XAS plots (detector identity must keep the same colour
   everywhere). */

const css = (name, fallback) => {
  const v = getComputedStyle(document.documentElement)
    .getPropertyValue(name).trim();
  return v || fallback;
};

// fixed colour per SDD detector, in detector order (sdd1..sdd4)
export const DETECTOR_COLORS = ["#4fa3e0", "#e0a44f", "#6fbf73", "#e06c60"];

export function detectorColor(indexOrName) {
  if (typeof indexOrName === "number") return DETECTOR_COLORS[indexOrName % 4];
  const m = /sdd\s*(\d+)/i.exec(String(indexOrName || ""));
  return m ? DETECTOR_COLORS[(Number(m[1]) - 1) % 4] : "#8b98a9";
}

// extra colours that stay stable across plots
export const SERIES = {
  i0: "#d7dee8",
  flux: "#67d3a5",
  fit: "#e0a44f",
  residual: "#8b98a9",
  reference: "#4fa3e0",
  target: "#e06c60",
};

/**
 * Base layout for every Plotly chart on the site. Merge page-specific keys
 * over it: `Object.assign(baseLayout(), { title: ... })`.
 */
export function baseLayout(extra = {}) {
  const grid = css("--line", "#2e3947");
  const text = css("--text", "#d7dee8");
  const dim = css("--dim", "#8b98a9");
  const axis = {
    gridcolor: grid,
    zeroline: false,
    title: { text: "" },
    tickfont: { color: dim, size: 11 },
    linecolor: grid,
  };
  return Object.assign({
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    font: { color: text, size: 12,
            family: '-apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif' },
    margin: { l: 70, r: 16, t: 8, b: 44 },
    hovermode: "x unified",
    xaxis: { ...axis },
    yaxis: { ...axis },
    legend: { font: { color: dim, size: 11 }, bgcolor: "rgba(0,0,0,0)" },
  }, extra);
}

/** Axis config with a titled axis merged into the base style. */
export function axis(title, extra = {}) {
  return { title: { text: title }, ...extra };
}

export const PLOT_CONFIG = {
  responsive: true,
  displaylogo: false,
  modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"],
};