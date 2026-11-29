"""8 kWp per home: the hand-lowered tap (2 x 2.5 % = 5 %) with inverter Volt-Watt 246-252 V (matrix_sweep scheme tap2_vw,
explore.py) against the final TaoGrid design (taogrid_A2 on B2, taogrid_B2 on B1: learned table and map), 2025, every
home at 11 kV -5 %, nominal and +5 %, and half the homes (draws 1-3) at nominal (report request, 28 November 2026).
Cells results/lite/HD90TAP_<net>_<scheme>_<cond>.jsonl (matrix_sweep.py --kw 8 on the laptop). A cell without a row
did not run: Package A at +5 % (no-load voltage 262.5 V, no probing possible, as T58).  Writes results/hd90/tap8kwp.json.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
F = ("ok", "ov_community_h", "uv_community_h", "phase_overload_h", "transformer_overload_h", "vmax_V", "vmin_V",
     "pv_available_MWh", "pv_delivered_MWh", "curtailed_pct")
out = {"note": __doc__.split("\n\n")[0].replace("\n", " "), "cells": {}}
for net, schemes in (("B2", ("tap2_vw", "taogrid_A2")), ("B1", ("tap2_vw", "taogrid_B2"))):
    for s in schemes:
        for c in ("mv95", "nominal", "mv105", "half1", "half2", "half3"):
            p = HERE / "results" / "lite" / f"HD90TAP_{net}_{s}_{c}.jsonl"
            rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []
            out["cells"][f"{net}_{s}_{c}"] = {k: rows[-1].get(k) for k in F} if rows else {"ran": False, "reason": "no row (see note)"}
(HERE / "results" / "hd90" / "tap8kwp.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
for k, v in out["cells"].items():
    print(k, [v.get(x) for x in F[:5]] + [v.get("pv_delivered_MWh")] if "ok" in v else v)
