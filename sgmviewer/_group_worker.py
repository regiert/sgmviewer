"""Internal worker process for the grouping pass' lightweight HDF5 reads.

Started by ``grouping._subprocess_slice`` as a plain child interpreter
(``python -m sgmviewer._group_worker TASKS.json``), avoiding the
multiprocessing forkserver/spawn machinery that can deadlock or stall at
shutdown inside the threaded uvicorn server.

Reads a JSON list of ``[scan_id, path]`` pairs and writes one JSON line per
file: ``{"sid": <scan_id>, "ent": <entry dict or null>}``.
"""
from __future__ import annotations

import json
import sys

from . import nxsread


def inspect_one(sid: int, path: str) -> dict:
    try:
        doc = nxsread.inspect_nxs_light(path)
        ent = (doc.get("entries") or [None])[0]
        if doc.get("error") or not ent or ent.get("error"):
            return {"sid": sid, "ent": None}
        return {"sid": sid, "ent": ent}
    except Exception:                       # noqa: BLE001 - corrupt file
        return {"sid": sid, "ent": None}


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        return 2
    with open(argv[1], "r", encoding="utf-8") as fh:
        tasks = json.load(fh)
    out = sys.stdout
    for sid, path in tasks:
        out.write(json.dumps(inspect_one(int(sid), path)) + "\n")
        out.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
