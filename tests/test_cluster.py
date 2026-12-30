"""Clustering semantics: which pixels enter the k-means, and why.

Validity is read off the RAW feature spectrum (stacks: counts inside the
ROI; maps: total emission counts) - a pixel with counts has a fingerprint
to group, a pixel without counts has nothing. It must be evaluated before
the map's PCA projection centres the rows: a centred row's sum compares
against the mean pixel, so using it would silently drop every
below-average pixel (about half of a Poisson-like map) from the clusters
and leave black holes in the cluster view. The cache token carries the
math version so labels computed under older math are never served.
"""
import base64

import numpy as np
import pytest
from fastapi import HTTPException

from sgmviewer import viewer, web
from sgmviewer.viewer import ScanInfo


def test_parse_extent_guard():
    # the cluster overlay's display layout: empty = derive from the label
    # stream, four increasing numbers = bin onto that layout, anything else
    # is an honest 400 naming the parameter
    assert web._parse_extent("") is None
    assert web._parse_extent("-1,1,-1,1") == (-1.0, 1.0, -1.0, 1.0)
    for bad in ("1,0,0,1", "0,1,1,0", "0,1,1", "0,1,1,1,1", "a,b,c,d"):
        with pytest.raises(HTTPException):
            web._parse_extent(bad)


def _map_run(tmp_path, monkeypatch, X, n, k=2, d=8, **kw):
    """run_cluster on a synthetic map: features and geometry are injected;
    the cache stays in memory (the tmp path has no ``raw/`` ancestor, so
    no disk cache is touched)."""
    monkeypatch.setattr(viewer, "_map_cluster_features",
                        lambda info, det, ev: (X, n, None, 1.0))
    monkeypatch.setattr(viewer, "get_xy",
                        lambda info: (np.arange(n, dtype=float),
                                      np.zeros(n)))
    info = ScanInfo(path=str(tmp_path), kind="map", h5_file=None,
                    detectors=["sdd1"])
    return viewer.run_cluster(info, "sdd1", k=k, d=d, **kw)


def _counts_of(X):
    return X.sum(1)


def test_raw_valid_reads_the_spectrum_not_the_projection():
    X = np.array([[0.0, 0.0],        # empty: invalid
                  [1.0, 0.0],        # carries signal: valid
                  [np.nan, 1.0]])    # unreadable: invalid
    v = viewer._raw_valid(X)
    assert v.tolist() == [False, True, False]


def test_map_pixels_below_the_mean_total_still_cluster(tmp_path, monkeypatch):
    # regression: validity used to be read off the centred PCA rows, whose
    # sums compare against the mean pixel - every pixel with a below-average
    # total (about half of the map) was dropped from the clusters
    n, chans = 200, 16
    X = np.zeros((n, chans))
    X[1:, 0] = np.arange(1, n, dtype=float)   # total counts = i (i >= 1)
    X[:, 1] = 1.0                             # every spectrum multi-channel
    X[0, :] = 0.0                             # the one genuinely empty pixel
    below_mean = (_counts_of(X)[1:] < _counts_of(X).mean()).sum()
    assert below_mean > n // 4                # the trap is well populated
    out = _map_run(tmp_path, monkeypatch, X, n)
    assert out["n_total"] == n
    assert out["n_valid"] == n - 1            # only the empty pixel is out
    assert sum(out["counts"]) == n - 1        # every valid pixel clustered
    grid = np.frombuffer(base64.b64decode(out["grid"]), dtype=np.int8)
    assert (grid >= 0).any()                  # the view has cluster colours


def test_map_raw_channels_d_0_same_validity(tmp_path, monkeypatch):
    # d <= 0 clusters the raw channels (no projection): same raw validity
    n, chans = 60, 8
    X = np.zeros((n, chans))
    X[:, 0] = np.arange(1, n + 1, dtype=float)
    out = _map_run(tmp_path, monkeypatch, X, n, d=0)
    assert out["n_valid"] == n
    assert sum(out["counts"]) == n


def test_map_elbow_uses_the_same_mask(tmp_path, monkeypatch):
    # the elbow curve runs k-means on exactly the clustered pixels
    n, chans = 80, 8
    X = np.zeros((n, chans))
    X[:, 0] = np.arange(1, n + 1, dtype=float)
    X[0, :] = 0.0
    out = _map_run(tmp_path, monkeypatch, X, n, elbow=1, kmax=4)
    curve = out["elbow"]
    assert len(curve) == 4                    # [k=0 anchor] + k=2..4
    assert all(np.isfinite(curve))
    assert curve[0] == 0.0
    assert all(a >= b for a, b in zip(curve[1:], curve[2:]))  # inertia falls


def test_parse_cl_takes_a_union_list():
    # cl= is a comma-separated id list: "0,3" selects the UNION of both
    # clusters on the spectrum endpoints
    assert web._parse_cl("0,3") == [0, 3]
    assert web._parse_cl("2") == [2]
    assert web._parse_cl("") == []
    with pytest.raises(HTTPException):
        web._parse_cl("x")


def test_cluster_point_mask_unions_the_selected_ids(monkeypatch):
    labels = np.array([0, 1, 2, 0, -1, 2], dtype=np.int8)
    monkeypatch.setattr(viewer, "_cluster_mem", lambda tok: {"labels": labels})
    monkeypatch.setattr(viewer, "get_xy",
                        lambda info: (np.arange(len(labels), dtype=float),
                                      np.zeros(len(labels))))
    info = ScanInfo(path="/nowhere", kind="map", h5_file=None,
                    detectors=["sdd1"])
    tok = "0123456789abcdef"          # matches the cluster-token shape
    m = viewer.cluster_point_mask(info, tok, [0, 2])
    assert m.tolist() == [True, False, True, True, False, True]
    m = viewer.cluster_point_mask(info, tok, [1])
    assert m.tolist() == [False, True, False, False, False, False]


def test_map_too_few_valid_pixels_refuses(tmp_path, monkeypatch):
    n, chans = 30, 8
    X = np.zeros((n, chans))
    X[0, 0] = 1.0                             # a single pixel with counts
    out = None
    try:
        out = _map_run(tmp_path, monkeypatch, X, n)
    except viewer.UnsupportedScan as exc:
        assert "not enough valid pixels" in str(exc)
        return
    raise AssertionError("clustering should have refused")
