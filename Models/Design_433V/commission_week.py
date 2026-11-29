"""The commissioning week itself (deck request, 18 November 2026): PV delivered while learn_s2.py probes for 7 days,
against what the controller delivers over the same 7 days once it has a table (the learned one, and the true one),
and the highest and lowest home voltage of the probing. 2025, 16 kWp on every home, nominal 11 kV, 0.5 V reading noise,
the same control settings as the TaoGrid matrix (lite.py --design V --K 70 --margins 0 --fix 1 --rho 0 --headexact 1
--guard pred).

Writes results/commission_week.json.  Usage: python commission_week.py
"""
import json
from pathlib import Path

import numpy as np

import learn_s2
import lite
from lite import ts, ex, M, feeder_groups, RNG

HERE = Path(__file__).resolve().parent
CASES = {"B1B": ("B1", "reg_l1t", 1.0), "B2B": ("B2", "reg_l1t", 1.0), "B2A": ("B2", "l1t", 0.9)}
DAYS = 7


def main():
    out = {"note": __doc__.split("\n\n")[0].replace("\n", " "), "days": DAYS, "cases": {}}
    for name, (net, ctrl, pf) in CASES.items():
        ts.NETWORK = M / "Baselines" / "networks" / f"{net}.json"
        ex.STATE["tan"] = float(np.tan(np.arccos(pf))) if pf < 1 else 0.0
        cfg = ts.load_network(16.0); cfg["source_line_V"] = ex.V433
        p, q, pv, dur, ph, _ = ts.year_inputs(cfg, 2025, 16.0)
        ex.STATE["ph"] = ph
        feeder, heads, grp = feeder_groups(cfg, ph)
        kc = 0.93 if RNG[ctrl] else 1.0
        S0 = lite.sensitivity(cfg, p, q, pv, ph)
        S, g, rec = learn_s2.learned(cfg, p, q, pv, ph, grp, heads, DAYS, 0.5, kc=kc, seed=0, variant="all")
        # the probing itself (true outputs and voltages, the same draw as the learning)
        v, o, _, _, _, in_band, base, _ = learn_s2.probe_data(cfg, p, q, pv, ph, heads, DAYS, kc=kc, seed=0, probe="feeder",
                                                             feeder_of=g // 3, cap=1.0)
        sl = slice(0, 96 * DAYS)
        h = dur[sl][:, None]
        avail = float((pv[sl] * h).sum() / 1e6)
        probe = float((o * h).sum() / 1e6)
        row = {"pv_available_MWh": round(avail, 3), "probing_pv_delivered_MWh": round(probe, 3),
               "probing_in_band": bool(in_band), "probing_vmax_V": round(float(np.nanmax(v)), 2), "probing_vmin_V": round(float(np.nanmin(v)), 2),
               "probing_mean_base": base, "learn_corr": round(float(np.corrcoef(S[:, pv.max(0) > 0].ravel(), S0[:, pv.max(0) > 0].ravel())[0, 1]), 4),
               "map_accuracy": round(float((g == grp).mean()), 3)}
        for lab, SS, gg in (("learned", S, g), ("true", S0, grp)):
            r, k = lite.chunked(cfg, p[sl], q[sl], pv[sl], ph, grp=gg, feeder=gg // 3, heads=heads, metered=np.arange(70),
                                report=False, rng=RNG[ctrl], margin=0.0, S=SS, rho=0.0, headexact=True, guard="pred", sest=None,
                                vwlocal=None)
            m = ts.metrics(r, pv[sl], None, dur[sl], ph)
            row[f"control_{lab}_pv_delivered_MWh"] = round(float(m["pv_delivered_MWh"]), 3)
            row[f"control_{lab}_ov_h"] = m["ov_community_h"]
            row[f"control_{lab}_uv_h"] = m["uv_community_h"]
            row[f"control_{lab}_phase_overload_h"] = m["phase_overload_h"]
            row[f"control_{lab}_transformer_overload_h"] = m["transformer_overload_h"]
        row["probing_share_of_learned_control_pct"] = round(100 * probe / row["control_learned_pv_delivered_MWh"], 1)
        out["cases"][name] = row
        print(name, json.dumps(row), flush=True)
    (HERE / "results" / "commission_week.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
