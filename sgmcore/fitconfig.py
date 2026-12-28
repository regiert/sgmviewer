"""Fit-configuration helpers: element edges and excitability (Phase E).

Pure tables and functions only - no I/O, no beamline state. The fit-configuration
window uses them to decide, for the scan's excitation energy, which elements'
lines *could* be excited and which cannot.

Excitability physics: an element's XRF line appears when an incident photon
ionises the core level that produces it, i.e. when the photon energy reaches
the corresponding absorption edge. The relevant edge depends on the modelled
line (see ``sgmcore.xrf.LINES``):

* K-line elements (C ... S, modelled as K-alpha) -> the K edge;
* L-line elements (Ca ... Zr, modelled as L-alpha) -> the L3 edge.

The monochromator delivers the fundamental plus weak harmonics (k*E), and the
higher orders genuinely excite edges above the fundamental (Mg K-alpha is seen
at a 706 eV excitation through the second harmonic), so "excitable" is defined
per order: order k reaches an edge when k*E >= edge. ``exciting_order`` reports
the lowest order that does, which is what the UI shows to explain a greyed-out
or harmonic-excited element.

One honest caveat the greying must respect: a scan tuned *at* an edge can sit
a fraction of an eV below the tabulated onset (monochromator calibration and
the finite edge onset width) and still excite it - the 706.6 eV Fe-L scan is
0.2 eV under the 706.8 eV Fe L3 edge and Fe is unambiguously present. So the
UI's grey-out test carries a small documented allowance
(:func:`greyout_tolerance`) rather than pretending the comparison is exact.
"""
from __future__ import annotations

# Lowest absorption edge (eV) that produces each element's modelled line.
# K entries agree with standards.EDGE_TABLE (the beamline's curated,
# xraydb-scale table); L3 entries are xraydb 4.5.8 values. Deliberately only
# the elements the line library models - an element without a modelled line
# has no excitability to speak of.
ELEMENT_EDGE: dict[str, float] = {
    # K lines -> K edge
    "C": 284.0, "N": 398.0, "O": 543.0, "F": 685.0,
    "Na": 1071.0, "Mg": 1306.0, "Al": 1559.6, "Si": 1839.0,
    "P": 2145.5, "S": 2472.0,
    # L lines -> L3 edge
    "Ca": 346.2, "Ti": 453.8, "V": 512.1, "Cr": 574.1, "Mn": 638.7,
    "Fe": 706.8, "Co": 778.1, "Ni": 852.7, "Cu": 932.7, "Zn": 1021.8,
    "Y": 2080.0, "Zr": 2223.0,
}

#: Elements whose modelled line is a K-alpha line (the rest are L-alpha).
K_LINE_ELEMENTS = frozenset(
    el for el in ELEMENT_EDGE
    if el in {"C", "N", "O", "F", "Na", "Mg", "Al", "Si", "P", "S"})


def element_of_line(line: str) -> str:
    """Element symbol of a line name: the prefix before the first '_'
    ('Na_Ka' -> 'Na'). The whole LINES vocabulary follows this convention."""
    return line.split("_", 1)[0]


def is_excitable(element: str, excitation_ev: float,
                 orders: tuple[int, ...] = (1,), tol_ev: float = 0.0) -> bool:
    """True when light at ``excitation_ev`` (or one of its harmonics
    ``orders``) reaches the element's absorption edge and can excite its
    line. ``orders=(1,)`` (the default) tests the fundamental only; the
    largest order dominates, since k*E grows with k. ``tol_ev`` relaxes the
    comparison (see :func:`greyout_tolerance`). Raises ``KeyError`` for an
    element with no tabulated edge - excitability is only defined where the
    line library and the edge table agree."""
    edge = ELEMENT_EDGE[element]
    return edge <= max(orders) * excitation_ev + tol_ev


def exciting_order(element: str, excitation_ev: float,
                   max_order: int = 5, tol_ev: float = 0.0) -> int | None:
    """Lowest harmonic order k (1 = fundamental) whose energy ``k *
    excitation_ev`` reaches the element's edge (within ``tol_ev``, so a scan
    tuned a fraction of an eV under the tabulated onset still reads as order
    1), or None when no order up to ``max_order`` does. Order 1 means the
    fundamental alone excites it; order >= 2 means only harmonics do (weak -
    the UI says so)."""
    edge = ELEMENT_EDGE[element]
    for k in range(1, max_order + 1):
        if k * excitation_ev + tol_ev >= edge:
            return k
    return None


def greyout_tolerance(excitation_ev: float) -> float:
    """Allowance (eV) for the fit-window grey-out test.

    A scan tuned at an edge can sit below the tabulated onset and still
    excite it (the 706.6 eV Fe-L scan vs the 706.8 eV Fe L3 edge), so the
    grey-out must not compare energies as if they were exact. The allowance
    scales with the excitation energy (1%, covering monochromator calibration
    and the energy spread across a stack) with a 5 eV floor at low energies
    (edge-onset width and calibration dominate there)."""
    return max(5.0, 0.01 * excitation_ev)


def excitable_elements(excitation_ev: float, elements=None,
                       orders: tuple[int, ...] = (1,),
                       tol_ev: float | None = None) -> set[str]:
    """Subset of ``elements`` (default: every element with a tabulated edge)
    excitable at ``excitation_ev``. ``tol_ev`` defaults to
    :func:`greyout_tolerance` - the UI's grey-out policy."""
    if tol_ev is None:
        tol_ev = greyout_tolerance(excitation_ev)
    els = ELEMENT_EDGE.keys() if elements is None else elements
    return {e for e in els if is_excitable(e, excitation_ev, orders, tol_ev)}