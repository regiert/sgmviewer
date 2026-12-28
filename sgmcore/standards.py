"""Edge and role inference for scan classification (M3).

Two independent, individually fallible signals:

* name tokens - ``c_k``, ``as_l3l2``, ``fe_l3l2``, ``o1s``, ... The
  beamline naming is consistent enough to parse but names may omit the
  edge entirely (or carry a stale one).
* the scanned energy window against a known-edge table - a window that
  contains an edge onset is *evidence*, not proof: several edges overlap
  or sit in one window (C K and B K regions, K vs L edges of different
  elements), and a window can miss the edge it was meant to cover.

So nothing here decides: :func:`guess_edge` reports a label plus a
confidence and the full candidate list, and the server layer persists
whatever the user overrides it to. (Scientist, 2026-12-14.)
"""

from __future__ import annotations

import re
from types import SimpleNamespace

from . import flux

# Known absorption edges (onset energies in eV, xraydb-scale values) and
# their display labels. Deliberately small and extensible: add an entry
# when the beamline measures a new edge. Multi-onset entries (L3/L2 pairs)
# match when the window contains ANY of their onsets.
EDGE_TABLE: list[tuple[str, tuple[float, ...]]] = [
    ("B K", (188.0,)),
    ("C K", (284.0,)),
    ("N K", (398.0,)),
    ("O K", (543.0,)),
    ("F K", (685.0,)),
    ("Na K", (1071.0,)),
    ("Mg K", (1306.0,)),
    ("Al K", (1559.6,)),
    ("Si K", (1839.0,)),
    ("P K", (2145.5,)),
    ("S K", (2472.0,)),
    ("Cl K", (2822.0,)),
    ("K K", (3607.0,)),
    ("Ca K", (4038.0,)),
    ("Ti K", (4966.0,)),
    ("V K", (5465.0,)),
    ("Cr K", (5989.0,)),
    ("Mn K", (6539.0,)),
    ("Fe L3L2", (706.9, 711.1)),
    ("Fe K", (7112.0,)),
    ("Co K", (7709.0,)),
    ("Ni K", (8333.0,)),
    ("Cu K", (8979.0,)),
    ("Zn K", (9659.0,)),
    ("Ga K", (10367.0,)),
    ("As L3", (1187.1,)),
    ("As L2", (1266.8,)),
    ("As K", (11871.0,)),
    ("Se K", (12658.0,)),
    ("Br K", (13474.0,)),
    ("Rb K", (15200.0,)),
    ("Sr K", (16105.0,)),
    ("Y K", (17038.0,)),
    ("Zr K", (17998.0,)),
    ("Mo K", (20000.0,)),
    ("Ag K", (25514.0,)),
]

# Element symbols accepted in name tokens (validated, so "D1_C_RA2" cannot
# parse "C R" as anything and random two-letter words stay out).
_ELEMENTS = {s for s in
             "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr "
             "Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh "
             "Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Nd Sm Eu Gd Tb Dy Ho Er "
             "Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi".split()}

# name token -> edge label. Shell names from the beamline vocabulary:
# k == K edge, l3/l2 == L edges, 1s == K edge (core-level naming),
# 2s == L edge, 2p/3s == M edge.
_SHELL = {"k": "K", "1s": "K", "l3l2": "L3L2", "l2l3": "L3L2",
          "l3": "L3", "l2": "L2", "2s": "L", "2p": "M", "3s": "M"}

_TOKEN_RE = re.compile(
    r"(?<![a-z0-9])([a-z]{1,2})[_\-]?(k|l3l2|l2l3|l3|l2|1s|2s|2p|3s)(?![a-z0-9])")

# Standards vocabulary beyond the inline reference patterns (flux.
# REFERENCE_PATTERNS covers BN / photodiode / carbon tape). Compound names
# and the ref_ prefix mark routine standard measurements; everything else
# is a sample unless the user says otherwise.
STANDARD_COMPOUNDS = re.compile(
    r"citric[_ \-]?acid|arsen[ \-_]?(it|ate)|sodium[_ \-]?arsen"
    r"|na[_ \-]?tetraborate|jf[_\-]?782|ammonium[_ \-]?sulfate", re.I)
REF_PREFIX = re.compile(r"(?:^|[_\-.])ref(?:$|[_\-.])", re.I)


def edge_from_name(name: str) -> list[str]:
    """Edge labels suggested by element+shell tokens in the scan name."""
    out: list[str] = []
    for sym, shell in _TOKEN_RE.findall(name.lower()):
        if sym not in {e.lower() for e in _ELEMENTS}:
            continue
        label = f"{sym.capitalize()} {_SHELL[shell]}"
        if label not in out:
            out.append(label)
    return out


def edges_in_window(ev_min: float | None, ev_max: float | None,
                    margin: float = 5.0) -> list[str]:
    """Edge labels whose onset falls inside the scanned energy window."""
    if ev_min is None or ev_max is None:
        return []
    return [label for label, onsets in EDGE_TABLE
            if any(ev_min - margin <= o <= ev_max + margin for o in onsets)]


def guess_edge(name: str, ev_min: float | None, ev_max: float | None) -> dict:
    """Best edge guess for a scan plus confidence and candidates.

    Confidence ladder (best first):
      name+energy - name tokens and the energy window agree;
      name        - only the name says something;
      energy      - only the window says something (single candidate);
      ambiguous   - the window contains several edges (user decides);
      conflict    - name and window disagree (user decides);
      none        - no information.
    ``edge`` is the suggested label (None when there is nothing to
    suggest); ``candidates`` lists every plausible label for the override
    UI. The suggestion is never enforced.
    """
    from_name = edge_from_name(name)
    in_window = edges_in_window(ev_min, ev_max)
    if from_name and in_window:
        agree = [l for l in from_name if l in in_window]
        if agree:
            rest = [l for l in in_window if l not in agree]
            return {"edge": agree[0], "confidence": "name+energy",
                    "candidates": agree + rest}
        return {"edge": from_name[0], "confidence": "conflict",
                "candidates": from_name + [l for l in in_window if l not in from_name]}
    if from_name:
        return {"edge": from_name[0], "confidence": "name",
                "candidates": from_name + in_window}
    if len(in_window) == 1:
        return {"edge": in_window[0], "confidence": "energy",
                "candidates": in_window}
    if len(in_window) > 1:
        return {"edge": None, "confidence": "ambiguous", "candidates": in_window}
    return {"edge": None, "confidence": "none", "candidates": []}


def guess_role(name: str) -> dict:
    """Standard-vs-sample suggestion from the name (user may override).

    Basis string says why, so the UI can show it on hover: reference
    pattern (BN / photodiode / carbon tape), a compound from the standards
    vocabulary, a ``ref_`` name token, or the default ("sample").
    """
    kind = flux.classify_scan(SimpleNamespace(name=name))
    if kind:
        return {"role": "standard", "basis": f"reference: {kind}"}
    m = STANDARD_COMPOUNDS.search(name)
    if m:
        return {"role": "standard", "basis": f"compound: {m.group(0)}"}
    if REF_PREFIX.search(name):
        return {"role": "standard", "basis": "ref_ prefix"}
    return {"role": "sample", "basis": "default"}


# --------------------------------------------------------------------------- #
# default XRF window: the emission line the scan is about
#
# A C K-edge scan is measured to look at carbon, so the XRF view should open
# on the carbon K-alpha line, not on some fixed window. The line of interest
# is the one belonging to the edge the scan is classified for: name tokens
# first (a name says what the sample is), then the scanned window.
#
# Line energies are K-alpha / L-alpha (the strongest, lowest line of each
# series) in eV, xraydb scale.
# --------------------------------------------------------------------------- #

#: edge label (standards.EDGE_TABLE vocabulary) -> (line name, energy eV)
EDGE_LINE: dict[str, tuple[str, float]] = {
    "B K": ("B_Ka", 183.3),
    "C K": ("C_Ka", 277.0),
    "N K": ("N_Ka", 392.4),
    "O K": ("O_Ka", 524.9),
    "F K": ("O_Ka", 524.9),         # F K-alpha 676.8 eV is not in the fit library yet
    "Na K": ("Na_Ka", 1041.0),
    "Mg K": ("Mg_Ka", 1253.6),
    "Al K": ("Al_Ka", 1486.7),
    "Si K": ("Si_Ka", 1740.0),
    "P K": ("P_Ka", 2013.7),
    "S K": ("S_Ka", 2307.8),
    "Cl K": ("S_Ka", 2307.8),       # Cl K-alpha 2622.2 eV: outside the detector library
    "Fe L3L2": ("Fe_La", 705.0),
    "Fe L3": ("Fe_La", 705.0),
    "Fe L2": ("Fe_La", 705.0),
}
#: window half-width (eV) around the line; L lines are broader and sit in a
#: busier neighbourhood than K lines
L_LINE_HALF_EV = 60.0
K_LINE_HALF_EV = 50.0
#: fallback window when no edge can be identified (the historic default)
FALLBACK_LINE = ("O_Ka", 524.9)


def default_xrf_roi(name: str | None = None,
                    ev_min: float | None = None,
                    ev_max: float | None = None) -> dict:
    """Default XRF window (eV) for a scan, with the reason it was chosen.

    Returns ``{"lo", "hi", "line", "energy", "edge", "basis", "half_ev"}``.
    ``basis`` is the source of the edge ("name", "energy") or "fallback";
    the window is the line energy +/- L/K_LINE_HALF_EV, clipped so it never
    crosses zero. The line must also be reachable by this scan's excitation
    (an edge scanned above the line is fine; an emission below the edge onset
    is the normal case, one *above* the scanned range is not checked here -
    the caller decides whether to clamp).
    """
    edge = basis = None
    from_name = edge_from_name(name or "")
    in_window = edges_in_window(ev_min, ev_max)
    if from_name and in_window:
        agree = [l for l in from_name if l in in_window]
        if agree:
            edge, basis = agree[0], "name"
    if edge is None and from_name:
        edge, basis = from_name[0], "name"
    if edge is None and len(in_window) == 1:
        edge, basis = in_window[0], "energy"
    line_name, energy = FALLBACK_LINE
    shell = ""
    if edge is not None and edge in EDGE_LINE:
        line_name, energy = EDGE_LINE[edge]
        shell = edge.split()[-1]          # "K", "L3L2", ...
        basis = f"{basis}: {edge}"
    half = L_LINE_HALF_EV if shell.startswith("L") else K_LINE_HALF_EV
    lo = round(max(0.0, energy - half), 1)
    hi = round(energy + half, 1)
    # keep the whole window inside the scanned range when the scan tells us
    # where it is: the XRF view opens on the line, not on dead range outside
    # the measurement (a stack scanned 284-300 eV has no C K-alpha to show)
    if ev_min is not None and ev_max is not None and ev_max > ev_min:
        lo = min(max(lo, round(float(ev_min), 1)), hi)
        hi = max(min(hi, round(float(ev_max), 1)), lo)
    return {"lo": lo, "hi": hi, "line": line_name, "energy": energy,
            "edge": edge, "basis": basis or "fallback", "half_ev": half}
