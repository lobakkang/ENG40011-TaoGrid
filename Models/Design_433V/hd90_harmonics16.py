"""T28 harmonic study at 16 kWp per home on both 433 V networks (report request, 28 November 2026).

Tier1_Validation/harmonics_study.py unchanged (linear harmonic analysis of the 4-wire network, 100 MVA 11 kV source,
loads left out), run on Models/Baselines/networks/B1.json and B2.json instead of the benchmark, at 4, 8 and 16 kWp
per home (16 kWp: four SB4.0-size units, rated current 16 kW / 230 V), with the data-sheet spectrum (3 % current THD,
IEC 61727 shape) and the IEC 61727 limit spectrum, arithmetic sum and IEC TR 61000-3-6 summation. Every home on PV.

Writes results/hd90/harmonics16.json.  Usage: python hd90_harmonics16.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
M = HERE.parent
sys.path.insert(0, str(M / "Tier1_Validation"))
import harmonics_study as hs  # noqa: E402


def study(net, kws=(4, 8, 16)):
    hs.ts.NETWORK = M / "Baselines" / "networks" / f"{net}.json"
    out = {}
    thd_limit = np.sqrt(sum(v ** 2 for v in hs.LIMIT_61727.values()))
    for kw in kws:
        cfg = hs.ts.load_network(kw)
        irated = kw * 1000 / 230.0
        T = {h: hs.transfer(cfg, h) for h in hs.H}
        for spec, scale in (("datasheet", 3.0 / thd_limit), ("limit", 1.0)):
            for agg in ("summation", "arithmetic"):
                vh = {}
                for h in hs.H:
                    ih = hs.LIMIT_61727[h] / 100 * scale * irated
                    a = 1.0 if agg == "arithmetic" else hs.alpha(h)
                    vh[h] = (np.sum((T[h] * ih) ** a, axis=1) ** (1 / a)) / hs.U0 * 100
                thd = np.sqrt(sum(v ** 2 for v in vh.values()))
                worst = {h: round(float(vh[h].max()), 3) for h in hs.H}
                out[f"{kw}kWp_{spec}_{agg}"] = {
                    "thd_max_pct": round(float(thd.max()), 2), "thd_mean_pct": round(float(thd.mean()), 2),
                    "worst_h_pct": worst,
                    "above_compatibility": {h: {"level_pct": round(hs.COMPAT_61000_2_2[h], 3), "worst_pct": worst[h],
                                                "homes_above": int((vh[h] > hs.COMPAT_61000_2_2[h]).sum())}
                                            for h in hs.H if worst[h] > hs.COMPAT_61000_2_2[h]},
                    "homes_above_thd_8": int((thd > hs.THD_COMPAT).sum())}
                print(net, kw, spec, agg, out[f"{kw}kWp_{spec}_{agg}"]["thd_max_pct"],
                      {h: x["worst_pct"] for h, x in out[f"{kw}kWp_{spec}_{agg}"]["above_compatibility"].items()}, flush=True)
    return out


def main():
    res = {"note": __doc__.split("\n\n")[0].replace("\n", " "), "U0_V": hs.U0,
           "compatibility_IEC_61000_2_2_pct": {h: round(v, 3) for h, v in hs.COMPAT_61000_2_2.items()},
           "B1": study("B1"), "B2": study("B2")}
    out = HERE / "results" / "hd90" / "harmonics16.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
