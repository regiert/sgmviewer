from dataclasses import replace

from sgmcore import tracking
from sgmcore.detectors import DetectorProfile


def test_epoch_selection_and_drift(tmp_path):
    log = tmp_path / "log.json"
    a = {"sdd1": DetectorProfile(detector="sdd1", gain_ev_per_ch=10.0, offset_ev=0.0)}
    b = {"sdd1": replace(a["sdd1"], gain_ev_per_ch=10.03, offset_ev=0.5)}      # stable
    c = {"sdd1": replace(a["sdd1"], gain_ev_per_ch=10.6)}                      # 6% gain change
    tracking.register("e1", "2026-10-01", "d1", a, path=log)
    tracking.register("e3", "2026-12-01", "d3", c, path=log)
    tracking.register("e2", "2026-11-01", "d2", b, path=log)
    assert tracking.epoch_for("2026-09-01", log) is None
    assert tracking.epoch_for("2026-11-15", log) == "e2"
    assert tracking.epoch_for("2026-12-01", log) == "e3"
    entries = {e["epoch"]: e["detectors"] for e in tracking.read_log(log)}
    assert not any(bad for *_, bad in tracking.compare(entries["e1"], entries["e2"])["sdd1"].values())
    assert tracking.compare(entries["e1"], entries["e3"])["sdd1"]["gain_ev_per_ch"][2]
