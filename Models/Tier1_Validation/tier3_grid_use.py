"""Tier 3 station storage in grid-connected operation: which daily use gives the most value (T50).

The Tier 3 unit (150 kVA grid-forming converter, 233 kWh, round trip 90 %) sits on the LV bus of the substation.
When the 11 kV supply is healthy it can either stand idle as a backup reserve or work every day. Four policies:

  reserve   idle, held full for island operation (the Tier 3 design so far)
  absorb    charge from the PV that L1t would curtail, discharge 17:00-08:00 at most the community's net import
            (same rules as the pillar storage of Tier 2, but at the LV bus)
  peak      charge from midday export (08:00-17:00), discharge in the evening to flatten the import peak
            (water-filling against the community import each night)
  both      charge from curtailed PV, and from export only into the room not needed for the rest of the
            day's curtailment (ideal day-ahead forecast of curtailment), discharge as in peak

Each policy is applied as fixed terminals at the LV bus and L1t is re-run (Tier 1a on B2, Tier 1b on B1), so every
voltage and thermal limit is still enforced and any PV the storage makes room for is restored.

Value per year, from published Sarawak Energy prices only:
  energy  additional useful PV (PV delivered minus storage losses and energy left in store) at the domestic tariff of
          18-31.5 sen/kWh, the yardstick of the report
  peak    reduction of each month's highest 15-min import at the substation, priced at the maximum demand charges of
          RM16-20 per kW per month (tariffs C2/I2 and C3/I3) as the market price of peak capacity in Sarawak
Backup cost of daily use: share of 2025 time steps at which the island could carry every home for 2 h from the actual
state of charge (dedicated reserve: always full).

Usage: python tier3_grid_use.py [--network B1|B2] [--kw 8 12 16] [--year 2025]
Appends to results/tier3_grid_use.jsonl and skips finished runs (resumable).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "benchmark" / "steady" / "python"))
import tier1_study as ts  # noqa: E402
import pillar_study as ps  # noqa: E402

P_KW, C_KWH, ETA = 150.0, 233.0, np.sqrt(0.90)
PPH = P_KW * 1000 / 3                              # W per phase
TARIFF = (0.18, 0.315)                             # RM/kWh, Sarawak Energy domestic tariff D, lowest and highest block
MD = (16.0, 20.0)                                  # RM/kW/month, maximum demand charge C2/I2 and C3/I3
OUT = HERE / "results" / "tier3_grid_use.jsonl"
NETS = {"B1": (HERE.parent / "Baselines" / "networks" / "B1.json", 0.10),
        "B2": (HERE.parent / "Baselines" / "networks" / "B2.json", 0.0)}


def station_cfg(kw):
    cfg = ts.load_network(kw)
    tpl = cfg["edges"][1]
    for a in range(3):
        new = len(cfg["edges"]) + 1
        cfg["edges"].append({"parent": 1, "child": new, "kind": "station_link", "feeder": 0, "label": f"Station storage {'ABC'[a]}",
                             "R_ohm": (np.asarray(tpl["R_ohm"]) * 0.01).tolist(), "X_ohm": (np.asarray(tpl["X_ohm"]) * 0.01).tolist()})
        cfg["houses"].append({"id": f"T3{'ABC'[a]}", "node": new, "feeder": 0, "phase": "ABC"[a], "supply": "single_phase",
                              "pv": {"model": "storage", "phases": "single_phase", "phase": "ABC"[a], "AC_W": 1e6, "DC_W": 1e6, "max_phase_A": 1e4}})
    return cfg


def dispatch(policy, curt_ph, net_ph, hours, dur):
    """Sequential state of charge. curt_ph, net_ph: (T, 3) W per phase (net = load - PV used, >0 import)."""
    T = len(dur)
    ch = np.zeros((T, 3)); dis = np.zeros((T, 3)); soc = np.zeros(T + 1)
    s = 0.0
    day = (hours >= 8) & (hours < 17)
    night_start = np.flatnonzero((hours == 17) & np.r_[True, hours[1:] != hours[:-1]])
    imp = net_ph.clip(min=0)
    level = np.full(T, np.inf)
    starts = set(night_start.tolist())
    # remaining curtailed energy of the day from t to 17:00 (kWh into the battery), the room the
    # 'both' policy keeps free with an ideal day-ahead forecast of curtailment
    cin = np.minimum(curt_ph, PPH).sum(axis=1) * dur / 1000 * ETA
    rem = np.zeros(T)
    acc_ = 0.0
    for i in range(T - 1, -1, -1):
        acc_ = 0.0 if hours[i] >= 17 else acc_ + cin[i]
        rem[i] = acc_
    t = 0
    while t < T:
        if policy in ("peak", "both") and t in starts:
            end = t
            while end < T and not day[end]:
                end += 1
            tot = imp[t:end].sum(axis=1)
            # water-filling level L: sum(min(max(tot - L, 0), P)) * dur = s * ETA (kWh)
            lo, hi = 0.0, float(tot.max()) if len(tot) else 0.0
            for _ in range(50):
                mid = 0.5 * (lo + hi)
                e = (np.minimum(np.clip(tot - mid, 0, None), P_KW * 1000) * dur[t:end]).sum() / 1000
                if e > s * ETA:
                    lo = mid
                else:
                    hi = mid
            level[t:end] = hi
        if policy == "reserve":
            soc[t + 1] = C_KWH; t += 1; s = C_KWH; continue
        c = np.zeros(3)
        if day[t] or policy == "absorb":
            src = curt_ph[t] if policy in ("absorb", "both") else np.zeros(3)
            exp_ = (-net_ph[t]).clip(min=0)
            if policy == "peak" and day[t]:
                src = src + exp_
            c = np.minimum(src, PPH)
            if policy == "both" and day[t]:
                free = max(C_KWH - s - (rem[t] - min(c.sum(), 3 * PPH) * dur[t] / 1000 * ETA), 0.0)
                extra = np.minimum(exp_, PPH - c)
                e_x = extra.sum() * dur[t] / 1000 * ETA
                if e_x > free:
                    extra *= free / e_x if e_x > 0 else 0
                c = c + extra
            e_in = c.sum() * dur[t] / 1000 * ETA
            room = max(C_KWH - s, 0.0)
            if e_in > room:
                c *= room / e_in if e_in > 0 else 0
            s += c.sum() * dur[t] / 1000 * ETA
        d = np.zeros(3)
        if c.sum() == 0 and not day[t]:
            if policy == "absorb":
                d = np.minimum(imp[t], PPH)
            elif np.isfinite(level[t]):
                tot = imp[t].sum()
                want = min(max(tot - level[t], 0.0), P_KW * 1000)
                d = imp[t] / tot * want if tot > 0 else np.zeros(3)
            e_out = d.sum() * dur[t] / 1000 / ETA
            if e_out > s:
                d *= s / e_out if e_out > 0 else 0
            s = max(s - d.sum() * dur[t] / 1000 / ETA, 0.0)
        ch[t], dis[t] = c, d
        soc[t + 1] = s
        t += 1
    return ch, dis, soc[:-1]


def island_share(load_kw, pv_kw, soc, steps=8):
    """Share of starts at which the island carries every home for `steps` x 15 min from the given state of charge."""
    n = len(load_kw) - steps
    e = soc[:n].copy(); ok = np.ones(n, bool)
    for k in range(steps):
        net = load_kw[k:k + n] * 1.03 - pv_kw[k:k + n]
        dis = np.clip(net, 0, None); chg = np.clip(-net, 0, P_KW)
        need = dis * 0.25 / ETA
        ok &= (dis <= P_KW + 1e-9) & (need <= e + 1e-9)
        e = np.minimum(C_KWH, np.maximum(e - need, 0) + chg * 0.25 * ETA)
    return float(ok.mean())


def monthly_md(grid_w, months):
    return np.array([grid_w[months == m].max() / 1e3 for m in np.unique(months)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--network", nargs="+", default=["B2", "B1"])
    ap.add_argument("--kw", nargs="+", type=float, default=[8, 12, 16])
    ap.add_argument("--year", type=int, default=2025)
    a = ap.parse_args()
    done = set()
    if OUT.exists():
        for line in OUT.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line); done.add((r["network"], r["year"], r["kw"], r["policy"]))
            except (json.JSONDecodeError, KeyError):
                pass
    for net in a.network:
        path, rng = NETS[net]
        ts.NETWORK = path; ps.RNG = rng
        for kw in a.kw:
            todo = [p_ for p_ in ("none", "reserve", "absorb", "peak", "both") if (net, a.year, kw, p_) not in done]
            if not todo:
                continue
            cfg0 = ts.load_network(kw)
            p, q, pv, dur, ph, times = ts.year_inputs(cfg0, a.year, kw)
            hours = np.array([int(x[11:13]) for x in times.astype(str)])
            months = np.array([x[:7] for x in times.astype(str)])
            t0 = time.time()
            base = ps.run_l1t(cfg0, p, q, pv, ph, 0.98)
            sb = ps.summarise(base, dur)
            curt = np.clip(pv - base["used"], 0, None)
            load = p[:, np.arange(70), ph]
            curt_ph = np.stack([curt[:, ph == k].sum(axis=1) for k in range(3)], axis=1)
            net_ph = np.stack([(load - base["used"])[:, ph == k].sum(axis=1) for k in range(3)], axis=1)
            md0 = monthly_md(base["grid"], months)
            load_kw = load.sum(axis=1) / 1e3
            pv_kw = pv.sum(axis=1) / 1e3
            cfg = station_cfg(kw)
            for pol in todo:
                t1 = time.time()
                if pol in ("none", "reserve"):
                    s, md, soc, e_ch, e_dis, res = sb, md0, np.zeros(len(p)), 0.0, 0.0, base
                else:
                    ch, dis, soc = dispatch(pol, curt_ph, net_ph, hours, dur)
                    n = len(p)
                    p_ext = np.zeros((n, 3, 3)); pv_ext = np.zeros((n, 3))
                    for k in range(3):
                        p_ext[:, k, k] = ch[:, k]; pv_ext[:, k] = dis[:, k]
                    res = ps.run_l1t(cfg, p, q, pv, ph, 0.98, extra=(p_ext, pv_ext))
                    s = ps.summarise(res, dur)
                    md = monthly_md(res["grid"], months)
                    e_ch = float((ch.sum(axis=1) * dur).sum() / 1e6); e_dis = float((dis.sum(axis=1) * dur).sum() / 1e6)
                useful = s["pv_home_MWh"] - (e_ch - e_dis)
                gain = useful - sb["pv_home_MWh"]
                md_cut = float((md0 - md).sum())                       # kW-months a year
                row = {"network": net, "year": a.year, "kw": kw, "policy": pol, "tier": "1b" if rng else "1a",
                       **s, "charged_MWh": round(e_ch, 1), "discharged_MWh": round(e_dis, 1), "useful_MWh": round(useful, 1),
                       "gain_MWh": round(gain, 1), "md_mean_kW": round(float(md.mean()), 1), "md_cut_kW_months": round(md_cut, 1),
                       "value_energy_RM": [round(gain * 1000 * x) for x in TARIFF],
                       "value_peak_RM": [round(md_cut * x) for x in MD],
                       "island_2h_share": round(island_share(load_kw, pv_kw, C_KWH * np.ones(len(p)) if pol == "reserve" else soc), 3)
                       if pol != "none" else None,
                       "runtime_s": round(time.time() - t1)}
                row["value_total_RM"] = [row["value_energy_RM"][i] + row["value_peak_RM"][i] for i in range(2)]
                print(json.dumps({k: row[k] for k in ("network", "kw", "policy", "pv_home_MWh", "gain_MWh", "md_mean_kW",
                                                       "md_cut_kW_months", "value_total_RM", "island_2h_share", "ov_h", "uv_h",
                                                       "line_overload_h", "tx_overload_h", "runtime_s")}), flush=True)
                with open(OUT, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row) + "\n")
            print(f"{net} {kw} kWp done in {round(time.time() - t0)} s", flush=True)


if __name__ == "__main__":
    main()
