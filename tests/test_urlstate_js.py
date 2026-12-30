"""Shareable URL state: the exact-view encode/decode round-trip.

The dataset page's "Copy link" reproduces the on-screen plot from the query
string alone. The encode (urlStateParams) and decode (parseUrlView) halves
of that are pure functions in sgmviewer/static/dataset/urlstate.js, so this
test loads the file under node (vm context, no DOM) and checks:

  * the clean-link rule - a default view writes none of the new params,
  * a rich view (RGB channels/windows/tone, colormap, log, manual scale
    window, pan/zoom, lasso, shift nudge, cluster spec + selection) encodes
    exactly,
  * decode validates: malformed or out-of-range values drop to the default
    instead of crashing, and the cluster selection is deduped, sorted and
    filtered to ids the linked k can have,
  * encode -> decode round-trips every field.

Run via the normal gate (pytest tests); needs `node` on PATH (the JS syntax
gate uses it too).
"""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
URLSTATE = ROOT / "sgmviewer" / "static" / "dataset" / "urlstate.js"

pytestmark = pytest.mark.skipif(shutil.which("node") is None,
                                reason="node not on PATH")

# The harness: load urlstate.js into a vm context (its top-level function
# declarations become sandbox globals), then assert the encode/decode
# contract. Any failure throws -> non-zero exit -> pytest fails.
HARNESS = r"""
const fs = require("fs");
const vm = require("vm");
const code = fs.readFileSync(process.argv[2], "utf8");
const sandbox = { URLSearchParams, console };
vm.createContext(sandbox);
vm.runInContext(code, sandbox);
const urlStateParams = sandbox.urlStateParams;
const parseUrlView = sandbox.parseUrlView;
if (typeof urlStateParams !== "function" || typeof parseUrlView !== "function")
  throw new Error("urlstate.js did not expose the pure helpers");

function eq(a, b, msg) {
  const ja = JSON.stringify(a), jb = JSON.stringify(b);
  if (ja !== jb) throw new Error(`${msg}: ${ja} != ${jb}`);
}

// ---- the clean-link rule: a default view writes nothing new ----
const defSt = {
  valueMode: "roi", rgbMode: false,
  rgb: { r: { line: "Fe_La", roi: null }, g: { line: "Ca_La", roi: null },
         b: { line: "S_Ka", roi: null } },
  rgbTone: "sqrt", mpoly: null, shiftOff: 0, slip: 0, baseline: 0,
  cl: null, clSel: null,
};
const defUi = {
  cmap: "viridis", log: false, inv: false, clNorm: "shape", clD: null,
  scale: null, view: [1, 0, 0], rgbEff: null, rgbExplicit: false,
};
const q0 = urlStateParams(defSt, defUi);
for (const k of ["vm", "rgb", "rgbch", "rgbw", "tone", "cmap", "log", "inv",
                 "sc", "z", "poly", "soff", "slp", "bl", "shift", "frac",
                 "ck", "cn", "cd", "cl"])
  if (q0[k] !== "") throw new Error(`default state wrote ${k}=${q0[k]}`);

// ---- shift/frac: an uncheck on a visible control rides; a hidden (gated)
// control keeps off as its default and rides nothing ----
const q2 = urlStateParams(defSt, { ...defUi, shift: false, frac: true });
eq(q2.shift, "0", "shift off rides");
eq(q2.frac, "", "frac checked is the default");
eq(urlStateParams(defSt, { ...defUi, shift: null, frac: null }).shift, "",
   "gated shift rides nothing");
const uv2 = parseUrlView(new URLSearchParams({ shift: "0", frac: "0" }));
eq(uv2.shift, false, "shift decodes");
eq(uv2.frac, false, "frac decodes");
eq(parseUrlView(new URLSearchParams()).shift, null, "absent shift is null");

// ---- a rich view encodes exactly ----
const st = {
  valueMode: "roi", rgbMode: true,
  rgb: { r: { line: "V_Ka", roi: [5400, 5500] }, g: { line: "Ca_La", roi: null },
         b: { line: "S_Ka", roi: [2250, 2350] } },
  rgbTone: "eq", mpoly: [[1.5, 2.25], [3, 4], [5.125, 0.5]], shiftOff: -1.25,
  slip: 0.4, baseline: 16,
  cl: { k: 5 }, clSel: [0, 3],
};
const ui = {
  cmap: "turbo", log: true, inv: false, clNorm: "zscore", clD: "12",
  scale: [0.5, 120.25], view: [2.5, -0.125, 0.5],
  rgbEff: [[5400, 5500], [6400, 6500], [2250, 2350]], rgbExplicit: true,
};
const q = urlStateParams(st, ui);
eq(q.vm, "", "roi is the default and must not ride");
eq(q.rgb, "1", "rgb");
eq(q.rgbch, "V_Ka,Ca_La,S_Ka", "rgbch");
eq(q.rgbw, "5400,5500;6400,6500;2250,2350", "rgbw");
eq(q.tone, "eq", "tone");
eq(q.cmap, "turbo", "cmap");
eq(q.log, "1", "log");
eq(q.inv, "", "inv off is the default");
eq(q.sc, "0.5,120.25", "sc");
eq(q.z, "2.5,-0.125,0.5", "z");
eq(q.poly, "1.5,2.25;3,4;5.125,0.5", "poly");
eq(q.soff, "-1.25", "soff");
eq(q.slp, "0.400", "slp");
eq(q.bl, "16", "bl");
eq(q.ck, "5", "ck");
eq(q.cn, "zscore", "cn");
eq(q.cd, "12", "cd");
eq(q.cl, "0,3", "cl");

// ---- encode -> decode round-trip ----
const p = new URLSearchParams();
for (const k in q) if (q[k] !== "") p.set(k, q[k]);
const uv = parseUrlView(p);
eq(uv.rgb, true, "rt rgb");
eq(uv.rgbch, ["V_Ka", "Ca_La", "S_Ka"], "rt rgbch");
eq(uv.rgbw, [[5400, 5500], [6400, 6500], [2250, 2350]], "rt rgbw");
eq(uv.tone, "eq", "rt tone");
eq(uv.cmap, "turbo", "rt cmap");
eq(uv.log, true, "rt log");
eq(uv.inv, false, "rt inv");
eq(uv.sc, [0.5, 120.25], "rt sc");
eq(uv.z, [2.5, -0.125, 0.5], "rt z");
eq(uv.poly, [[1.5, 2.25], [3, 4], [5.125, 0.5]], "rt poly");
eq(uv.soff, -1.25, "rt soff");
eq(uv.slp, 0.4, "rt slp");
eq(uv.bl, 16, "rt bl");
eq(uv.cl, { k: 5, norm: "zscore", d: 12, sel: [0, 3] }, "rt cluster");

// ---- validation: malformed / out-of-range values drop to the default ----
const bad = new URLSearchParams({
  ck: "1", cn: "nope", cl: "9,3,3,-1,x",   // k out of range, bad ids
  z: "0,0,0",                                // scale below the 1..40 clamp
  sc: "5,2",                                 // hi <= lo
  poly: "1,2;3,4",                           // too few points
  tone: "x", cmap: "x", rgbch: "a", rgbw: "1,2;3",
});
const vb = parseUrlView(bad);
if (vb.cl) throw new Error("ck=1 must not restore a cluster");
eq(vb.z, null, "z out of clamp");
eq(vb.sc, null, "sc inverted");
eq(vb.poly, null, "poly too short");
eq(vb.tone, null, "tone unknown");
eq(vb.cmap, null, "cmap unknown");
eq(vb.rgbch, null, "rgbch wrong count");
eq(vb.rgbw, null, "rgbw wrong shape");

// the cluster selection is deduped, sorted and filtered to ids < k
const p2 = new URLSearchParams({ ck: "4", cl: "9,3,3,-1,2" });
eq(parseUrlView(p2).cl.sel, [2, 3], "sel filtered/sorted/deduped");
// the zoom scale accepts the clamp edges
eq(parseUrlView(new URLSearchParams({ z: "40,1,1" })).z, [40, 1, 1], "z max");
// the slip term (mm of stage travel) clamps at the request-side bound
eq(parseUrlView(new URLSearchParams({ slp: "99" })).slp, 5, "slp clamp hi");
eq(parseUrlView(new URLSearchParams({ slp: "-50" })).slp, -5, "slp clamp lo");
eq(parseUrlView(new URLSearchParams({ slp: "abc" })).slp, null, "slp bad");
// the baseline depth clamps into the channel-count window; 0 is the
// default and drops out
eq(parseUrlView(new URLSearchParams({ bl: "999" })).bl, 64, "bl clamp hi");
eq(parseUrlView(new URLSearchParams({ bl: "-3" })).bl, 0, "bl clamp lo");
eq(parseUrlView(new URLSearchParams({ bl: "abc" })).bl, null, "bl bad");
// a missing cluster param yields no cluster spec
eq(parseUrlView(new URLSearchParams()).cl, undefined, "no cl key");

console.log("OK");
"""


def _run_harness(tmp_path):
    h = tmp_path / "urlstate_harness.js"
    h.write_text(HARNESS, encoding="utf-8")
    r = subprocess.run(["node", str(h), str(URLSTATE)],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, f"node harness failed:\n{r.stderr}"
    assert "OK" in r.stdout


def test_urlstate_roundtrip(tmp_path):
    _run_harness(tmp_path)


def test_urlstate_helpers_are_pure(tmp_path):
    """The helpers must not touch the DOM: calling them in a bare vm
    context (no $, no S, no location) is the test above - this one pins
    that urlstate.js still loads standalone (no boot-time side effects
    beyond declarations)."""
    h = tmp_path / "urlstate_load.js"
    h.write_text(
        "const fs = require('fs'); const vm = require('vm');\n"
        "const sandbox = { URLSearchParams, console };\n"
        "vm.createContext(sandbox);\n"
        "vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), sandbox);\n"
        "console.log('LOADED');\n",
        encoding="utf-8")
    r = subprocess.run(["node", str(h), str(URLSTATE)],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, f"urlstate.js failed to load standalone:\n{r.stderr}"
    assert "LOADED" in r.stdout