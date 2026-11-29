"""Safety arbitration on the FINAL rule (T27 rerun for FS10, review r17, 28 November 2026).

safety.py unchanged except the expiry fallback: the final design stops an inverter whose device has missed updates
for 3 minutes (zero output), where T27 tested a fallback to 50 % of the rating. FALLBACK is set to 0 here.
Part A, rule by rule, on safety.Safety directly (deterministic):
  R1 range      a ratio off the step grid / outside +/-10 % is snapped; export limits below 0 or above the rating clipped
  R2 rate       three steps up requested on a phase: one applied; three steps down: all applied
  R3 data age   more than half of the homes silent: a step up is blocked and limits may only tighten
  R4 expiry     no renewal for more than 3 min: every limit in force falls to 0 (inverters stop); renewal restores them
  R5 rollback   a step up followed by more homes outside the band: the previous ratio is restored
  logging       every decision above appears in the log with time, rule and outcome
  permission    the harness applies to the field only what Safety.check and Safety.field_caps return
Part B, closed loop on the prototype's twin: network B2 at 433 V, Tier 1, 16 kWp on every home, l2.L2Adaptive with the
table and map learned by learn_s2.py on the twin's year (7 days, 0.5 V), through safety.py every minute, 06:00-20:00 on
the clearest and the cloudiest day of 2025, with and without events: 10:00 feeder 2 phase B silent, 11:30 a random
20 % silent, 12:00-12:08 cloud on feeder 3, 13:00-13:10 L2 link lost, 14:00 all reporting again. A device that is
silent (no exchange with L2) misses its updates too, so after 3 min its inverter stops (the final rule); when the
link is lost every limit expires and every inverter stops after 3 min. Reported: minutes outside 216-252 V, minutes
over a rating, PV delivered and available, minutes with inverters stopped, and the decisions by rule.
Output: Models/Design_433V/results/hd90/safety_final.json.  Usage: python hd90_safety_final.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "Design_433V"))
import safety as safemod  # noqa: E402
import l2 as l2mod  # noqa: E402
import hd90_proto_b1 as P  # noqa: E402
import learn_s2  # noqa: E402
import lite  # noqa: E402
from sparse import feeder_groups  # noqa: E402

safemod.FALLBACK = 0.0
RATING = 16000.0


def part_a():
    res = {}
    s = safemod.Safety(RATING)
    k_now = np.ones(3); caps_now = np.full(70, RATING)
    k, caps = s.check(0, {"k": [1.2, 0.905, 1.0], "caps": np.r_[[-5.0, 2 * RATING], np.full(68, 8000.0)]}, k_now, caps_now, 0.0, 0)
    res["R1_range"] = {"ok": bool(np.allclose(k[[1, 2]], [0.9, 1.0]) and np.all(k <= 1.1 + 1e-9) and caps.min() >= 0 and caps.max() <= RATING),
                       "k_out": k.tolist(), "caps_min": float(caps.min()), "caps_max": float(caps.max())}
    s = safemod.Safety(RATING)
    k, _ = s.check(1, {"k": [1.075, 0.925, 1.0], "caps": np.full(70, 8000.0)}, np.ones(3), caps_now, 0.0, 0)
    res["R2_rate"] = {"ok": bool(np.isclose(k[0], 1.025) and np.isclose(k[1], 0.925)), "k_out": k.tolist(),
                      "requested": [1.075, 0.925, 1.0]}
    s = safemod.Safety(RATING)
    k, caps = s.check(2, {"k": [1.025, 1.0, 1.0], "caps": np.full(70, 12000.0)}, np.ones(3), np.full(70, 8000.0), 0.6, 0)
    res["R3_data_age"] = {"ok": bool(np.allclose(k, 1.0) and caps.max() <= 8000.0), "k_out": k.tolist(), "caps_max": float(caps.max())}
    s = safemod.Safety(RATING)
    k, caps = s.check(10, {"k": [1.0, 1.0, 1.0], "caps": np.full(70, 9000.0)}, np.ones(3), caps_now, 0.0, 0)
    in_time = s.field_caps(12, caps); expired = s.field_caps(14, caps)
    s.check(15, {"k": [1.0, 1.0, 1.0], "caps": np.full(70, 9000.0)}, np.ones(3), caps_now, 0.0, 0)
    renewed = s.field_caps(16, caps)
    res["R4_expiry_final_rule"] = {"ok": bool(in_time.min() == 9000.0 and expired.max() == 0.0 and renewed.min() == 9000.0),
                                   "within_3_min_W": float(in_time.min()), "after_3_min_W": float(expired.max()), "after_renewal_W": float(renewed.min())}
    s = safemod.Safety(RATING)
    k1, _ = s.check(20, {"k": [1.025, 1.0, 1.0], "caps": np.full(70, 9000.0)}, np.ones(3), caps_now, 0.0, 0)
    k2, _ = s.check(21, {"k": k1.tolist(), "caps": np.full(70, 9000.0)}, k1, caps_now, 0.0, 3)
    res["R5_rollback"] = {"ok": bool(np.isclose(k1[0], 1.025) and np.isclose(k2[0], 1.0)), "after_step_up": k1.tolist(), "after_rollback": k2.tolist()}
    rules = Counter(e["rule"] for e in s.log)
    res["logging"] = {"ok": all(set(e) >= {"t", "rule", "msg", "outcome"} for e in s.log) and rules["R5"] >= 1, "entries": len(s.log)}
    res["all_ok"] = all(v["ok"] for v in res.values() if isinstance(v, dict))
    return res


def part_b(day, events, S, g):
    tw = P.TwinVW(16.0, "B2", uneven=False, seed=1, day=day)
    ctl = l2mod.L2Adaptive(tw, S, grp=g)
    sf = safemod.Safety(tw.rating_w); rng = np.random.default_rng(7)
    tw.reset(360); tw.step()
    link = True
    last_upd = np.full(70, 360)                     # last minute each device received a renewal
    sc = {"minutes": 0, "out_min": 0, "ol_min": 0, "kWh": 0.0, "kWh_av": 0.0, "vmax": 0.0, "vmin": 999.0, "stopped_inverter_min": 0}
    for _ in range(360, 1200):
        t = tw.t
        if events:
            if t == 600: tw.silent |= (tw.feeder == 2) & (tw.ph == 1)
            if t == 690: tw.silent |= rng.random(70) < 0.2
            if t == 720: tw.cloud[3] = (t + 8, 0.25)
            if t == 780: link = False
            if t == 790: link = True
            if t == 840: tw.silent[:] = False
        last = tw.step()
        v = last["v"]
        sc["minutes"] += 1
        sc["out_min"] += int((v > 252.0).any() or (v < 216.0).any())
        sc["ol_min"] += int(float(last["edge_loading"].max()) > 1.0 or last["tx"] > 1.0)
        sc["kWh"] += float(last["pv_out"].sum()) / 6e4; sc["kWh_av"] += float(last["pv_av"].sum()) / 6e4
        sc["vmax"] = max(sc["vmax"], float(v.max())); sc["vmin"] = min(sc["vmin"], float(v.min()))
        if link:
            cmd = ctl.update(tw.measurements(rng), last["vbus"], last["S"], tw.k, last["edge_loading"])
            viol = int((v > 252).sum() + (v < 216).sum())
            k, caps = sf.check(last["t"], cmd, tw.k, ctl.caps, float(tw.silent.mean()), viol)
            tw.k = k; ctl.caps = caps
            last_upd[~tw.silent] = t                    # a silent device receives nothing either
        field = sf.field_caps(last["t"], ctl.caps)
        dev_stop = (t - last_upd) > safemod.EXPIRY_MIN  # the final rule, per device
        field = np.where(dev_stop, 0.0, field)
        sc["stopped_inverter_min"] += int(dev_stop.any() or field.max() == 0.0)
        tw.cap = field
    sc["rules"] = dict(Counter(f"{e['rule']}:{e['outcome']}" for e in sf.log))
    sc["date"] = tw.date; sc["events"] = events
    return {k: (round(v, 2) if isinstance(v, float) else v) for k, v in sc.items()}


def main():
    out = {"note": __doc__.split("\n\n")[0].replace("\n", " "), "fallback": "stop (0 W) after 3 min", "part_a": part_a()}
    print(json.dumps(out["part_a"]), flush=True)
    tw0 = P.TwinVW(16.0, "B2", uneven=False, seed=1)
    p, q, pv, ph = tw0.year
    lite.ex.STATE["tan"] = 0.0; lite.ex.STATE["ph"] = ph
    _, heads, grp = feeder_groups(tw0.cfg, ph)
    S, g, _ = learn_s2.learned(tw0.cfg, p, q, pv, ph, grp, heads, 7, 0.5, kc=0.93, seed=1, variant="all")
    pvd = pv.sum(axis=1).reshape(-1, 96).sum(axis=1)
    days = {"clear": int(np.argmax(pvd)), "cloudy": int(np.argmin(np.where(pvd > 0, pvd, np.inf)))}
    out["part_b"] = []
    for name, day in days.items():
        for ev in (False, True):
            r = part_b(day, ev, S, g); r["day"] = name
            out["part_b"].append(r); print(json.dumps(r), flush=True)
    path = HERE.parent / "Design_433V" / "results" / "hd90" / "safety_final.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
