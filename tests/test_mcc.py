"""parse_mcc: all 8 MCC frame columns for the XAS plot.

The XAS view plots every MCC channel in its own strip under the detectors
(I0/ch1 and TEY/ch4 by default), so the parser must keep every column,
pad short frames, and stay aligned across columns.
"""
import os

from sgmviewer.viewer import MCC_N_CH, parse_mcc


def _write(tmp_path, name, lines, mtime=1_000_000):
    p = tmp_path / name
    p.write_text("\n".join(lines) + "\n")
    os.utime(p, (mtime, mtime))
    return p


def test_no_file(tmp_path):
    assert parse_mcc(str(tmp_path), 10) is None


def test_all_columns_kept_and_aligned(tmp_path):
    rows = [",".join(str(i * 10 + c) for c in range(MCC_N_CH))
            for i in range(4)]
    _write(tmp_path, "mcc_flyer_0.csv", rows)
    d = parse_mcc(str(tmp_path), 10)
    assert d is not None
    assert d["is_map"]                      # > 2 rows counts as a map
    for c in range(MCC_N_CH):
        assert d["cols"][c] == [float(i * 10 + c) for i in range(4)]


def test_short_rows_padded(tmp_path):
    # an older frame carries only 4 columns: ch5..ch8 read as 0
    _write(tmp_path, "mcc_flyer_0.csv",
           ["1,2,3,4", "5,6,7,8", "9,10,11,12"])
    d = parse_mcc(str(tmp_path), 10)
    assert d["cols"][0] == [1.0, 5.0, 9.0]
    assert d["cols"][3] == [4.0, 8.0, 12.0]
    assert d["cols"][4] == [0.0, 0.0, 0.0]
    assert all(len(c) == 3 for c in d["cols"])


def test_bad_rows_skipped(tmp_path):
    _write(tmp_path, "mcc_flyer_0.csv",
           ["# comment header", "junk,row", "1,2,3,4,5,6,7,8"])
    d = parse_mcc(str(tmp_path), 10)
    assert d is not None
    assert d["cols"][0] == [1.0]


def test_map_truncated_to_n_points(tmp_path):
    rows = [",".join(str(c) for c in range(MCC_N_CH))] * 10
    _write(tmp_path, "mcc_flyer_0.csv", rows)
    d = parse_mcc(str(tmp_path), 4)
    assert d["is_map"]
    assert all(len(c) == 4 for c in d["cols"])


def test_single_row_not_truncated(tmp_path):
    # a 1-row frame is a scalar readout, not an image: no n_points clamp
    _write(tmp_path, "mcc_flyer_0.csv",
           [",".join(str(c) for c in range(MCC_N_CH))])
    d = parse_mcc(str(tmp_path), 256)
    assert not d["is_map"]
    assert d["cols"][0] == [0.0]


def test_newest_file_wins(tmp_path):
    _write(tmp_path, "mcc_flyer_old.csv", ["1"] * 4, mtime=1_000)
    _write(tmp_path, "mcc_flyer_new.csv", ["2"] * 4, mtime=2_000)
    d = parse_mcc(str(tmp_path), 10)
    assert d["cols"][0] == [2.0, 2.0, 2.0, 2.0]


# --- vectorised fast path vs the tolerant reference parser -------------------

import numpy as np
import pytest

from sgmviewer import viewer


def _frame(tmp_path, rows, header=True):
    lines = (["# ch1,ch2,ch3,ch4,ch5,ch6,ch7,ch8"] if header else []) + rows
    return _write(tmp_path, "mcc_flyer_100.csv", lines)


def test_fast_path_matches_reference_on_well_formed_frame(tmp_path):
    rng = np.random.default_rng(3)
    data = rng.normal(size=(500, MCC_N_CH)) * 10.0 ** rng.integers(-4, 4, 500)[:, None]
    p = _frame(tmp_path, [",".join(f"{v:.6f}" for v in r) for r in data])
    fast = viewer._mcc_cols_fast(str(p))
    slow = viewer._mcc_cols_slow(str(p))
    assert fast is not None
    assert fast == slow                          # exact, column for column


def test_fast_path_is_used_for_well_formed_frames(tmp_path, monkeypatch):
    _frame(tmp_path, [",".join(str(i + c) for c in range(MCC_N_CH))
                      for i in range(5)])

    def boom(path):
        raise AssertionError("tolerant parser must not run")

    monkeypatch.setattr(viewer, "_mcc_cols_slow", boom)
    d = parse_mcc(str(tmp_path), 10)
    assert d["is_map"] and len(d["cols"][0]) == 5


@pytest.mark.parametrize("rows", [
    ["1,2,3,4,5,6,7,8", "1,2,3", "1,2,3,4,5,6,7,8"],      # ragged
    ["hdr,x,y", "1,2,3,4,5,6,7,8", "2,3,4,5,6,7,8,9"],    # text head row
    ["1,2,3,4,5,6,7,8", "2,oops,4,5,6,7,8,9", "3,4,5,6,7,8,9,10"],
])
def test_irregular_frames_fall_back_to_the_tolerant_parser(tmp_path, rows):
    p = _frame(tmp_path, rows)
    assert viewer._mcc_cols_fast(str(p)) is None
    d = parse_mcc(str(tmp_path), 10)
    assert d is not None and d["cols"] == [
        c[:10] for c in viewer._mcc_cols_slow(str(p))]


def test_narrow_frame_is_padded_like_the_reference(tmp_path):
    p = _frame(tmp_path, ["1,2,3", "4,5,6", "7,8,9"])
    fast = viewer._mcc_cols_fast(str(p))
    assert fast == viewer._mcc_cols_slow(str(p))
    assert fast[5] == [0.0, 0.0, 0.0]


def test_empty_frame_falls_back_and_returns_none(tmp_path):
    _frame(tmp_path, [])
    assert viewer._mcc_cols_fast(str(tmp_path / "mcc_flyer_100.csv")) is None
    assert parse_mcc(str(tmp_path), 10) is None
