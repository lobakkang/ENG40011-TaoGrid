"""lite.py with every inverter clipped at a fixed AC rating (report request, 28 November 2026): the NEM single-phase cap
of 10 kWac with a 16 kWp DC array. The available AC output of every home is min(available, cap) at every step, for the
commissioning (learning) and for the year alike, and each inverter's AC rating is set to the cap.

Usage: python hd90_cap10.py --cap 10000 <lite.py arguments>   (the job queue appends --out)
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lite  # noqa: E402

i = sys.argv.index("--cap")
CAP = float(sys.argv[i + 1])
del sys.argv[i:i + 2]

_load, _inputs = lite.ts.load_network, lite.ts.year_inputs


def load_network(kw):
    cfg = _load(kw)
    for h in cfg["houses"]:
        h["pv"]["AC_W"] = min(h["pv"]["AC_W"], CAP)
        h["pv"]["max_phase_A"] = min(h["pv"]["max_phase_A"], CAP / 230.0)
    cfg["pv"] = cfg["houses"][0]["pv"]
    return cfg


def year_inputs(cfg, year, kw):
    p, q, pv, dur, ph, t = _inputs(cfg, year, kw)
    return p, q, np.minimum(pv, CAP), dur, ph, t


lite.ts.load_network, lite.ts.year_inputs = load_network, year_inputs

if __name__ == "__main__":
    lite.main()
