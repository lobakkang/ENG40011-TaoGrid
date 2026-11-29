"""Fewer home devices: export limits per feeder-phase group, set from a few sentinel homes and the station currents.

Question: how many homes need a metering L1 for the export-limit control (tier1_study.l1t_joint) to keep its result?

Controller knowledge in this study (nothing else from the network model is used by the controller):
  sentinels   n homes per group (group = one phase of one feeder, 9 groups) report their voltage. They are the homes
              with the highest voltage at peak PV in an uncontrolled run, which in a radial feeder are the last homes
  station     per-phase current of the transformer secondary and of each feeder head, measured at the station
  groups      which feeder and phase each home is on (the limit is sent to a group, every PV home of the group gets
              the same fraction)
Homes without a sentinel are not measured. Their voltage is assumed not higher than the group's sentinels plus
`margin` volts. The regulator (when present) is set from the sentinel voltages only.
The result is judged on the true voltages and loadings of every home and conductor.

--adopt 0.5 --seeds 1 2 3 gives PV to a random half of the homes only (uneven uptake scenario), the sentinels stay
the feeder-end homes whether or not they have PV.

Usage: python sparse.py B2 --ctrls l1t reg_l1t --n 1 2 --margins 0 1 --kws 8 16 [--out results/sparse/x.jsonl]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
M = HERE.parent
sys.path.insert(0, str(M / "Tier1_Validation")); sys.path.insert(0, str(M / "Tier1_Validation" / "benchmark" / "steady" / "python"))
import tier1_study as ts  # noqa: E402
from powerflow import Network  # noqa: E402

V433 = 433.0
RNG = {"l1t": 0.0, "reg_l1t": 0.10}


def feeder_groups(cfg, ph):
    """Feeder index and feeder-head edge of every home, and the group index feeder * 3 + phase."""
    c = Network(cfg)
    heads = [e for e in range(c.edges) if c.parent[e] == c.child[0]]
    feeder = np.zeros(70, int)
    for h, node in enumerate(c.hnode[:70]):
        n = node
        while True:
            e = c.incoming[n]
            if e in heads:
                feeder[h] = heads.index(e)
                break
            n = c.parent[e]
    return feeder, np.array(heads), feeder * 3 + ph


def pick_sentinels(cfg, p, q, pv, ph, grp, n):
    """The n homes of each group with the highest voltage at peak PV in an uncontrolled run (the feeder end)."""
    t = np.argsort(pv.sum(axis=1))[-96:]
    v = ts.house_v(ts.run(cfg, p[t], q[t], pv[t]), ph).mean(axis=0)
    sent = []
    for g in np.unique(grp):
        m = np.flatnonzero(grp == g)
        sent += list(m[np.argsort(v[m])[-n:]])
    return np.array(sorted(sent))


def sparse_l1t(cfg, p, q, pv, ph, grp, feeder, heads, sent, rng, margin, tx_cap=0.98, line_cap=0.98, iters=60):
    """tier1_study.l1t_joint with group limits: voltages from the sentinels, loadings from the station only."""
    T = len(p)
    sg = grp[sent]

    def seen(r):
        """Voltage and path loading the controller assigns to every home: its group's worst sentinel, and the
        worse of the transformer phase and its feeder-head phase."""
        vs = ts.house_v(r, ph)[:, sent]
        vg = np.full((T, 9), -np.inf)
        for g in np.unique(grp):
            vg[:, g] = vs[:, sg == g].max(axis=1)
        load = r["phase_loading"]
        worst = np.maximum(load[:, 0, :][:, ph] / tx_cap, load[:, heads[feeder], ph] / line_cap)
        return vg[:, grp] + margin, worst

    frac = np.ones_like(pv)
    k = np.ones((T, 3))
    r = ts.run(cfg, p, q, pv, k)
    k = ts.regulate(ts.house_v(r, ph)[:, sent], ph[sent], k, rng, margin=1.0 + margin)
    r = ts.run(cfg, p, q, pv, k)
    for it in range(iters):
        v, worst = seen(r)
        has_pv = pv > 0
        cut_v = np.where(v > ts.VMAX, np.clip(1 - (v - ts.VMAX) / 8.0, 0.7, 0.98), 1.0)
        cut_t = np.where(worst > 1.0, np.clip(1 - 1.2 * (worst - 1.0) / worst, 0.7, 0.99), 1.0)
        cut = np.minimum(cut_v, cut_t)
        room = has_pv & (frac < 1) & (v < ts.VMAX - 1.5) & (worst < 0.97) & (cut >= 1)
        new = np.where(cut < 1, frac * cut, np.where(room, np.minimum(1.0, frac + 0.05), frac))
        if np.max(np.abs(new - frac)) < 1e-4 and (cut >= 1).all():
            break
        frac = new
        r = ts.run(cfg, p, q, pv * frac, k)
        k = ts.regulate(ts.house_v(r, ph)[:, sent], ph[sent], k, rng, margin=1.0 + margin, protect="lower")
        r = ts.run(cfg, p, q, pv * frac, k)
    for _ in range(40):  # safety pass: cut only, regulator frozen
        v, worst = seen(r)
        cut = np.minimum(np.where(v > ts.VMAX, np.clip(1 - (v - ts.VMAX) / 8.0, 0.5, 0.98), 1.0),
                         np.where(worst > 1.0, np.clip(1 - 1.5 * (worst - 1.0), 0.5, 0.99), 1.0))
        if (cut >= 1).all():
            break
        frac = frac * cut
        r = ts.run(cfg, p, q, pv * frac, k)
    return r, pv * frac, k


def chunked(cfg, p, q, pv, ph, **kw):
    keys = ["house_voltage_RMS", "pv_actual_W", "phase_loading", "transformer_VA", "loss_W", "grid_W"]
    out = {x: [] for x in keys}; st = {"phase_capacity_ok": [], "transformer_ok": []}; ks = []
    for s in range(0, len(p), ts.CHUNK):
        sl = slice(s, s + ts.CHUNK)
        r, used, k = sparse_l1t(cfg, p[sl], q[sl], pv[sl], ph, **kw)
        for x in keys:
            out[x].append(r[x])
        for x in st:
            st[x].append(r["status"][x])
        ks.append(k)
    out = {x: np.concatenate(out[x]) for x in keys}
    out["status"] = {x: np.concatenate(st[x]) for x in st}
    return out, np.concatenate(ks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("net")
    ap.add_argument("--ctrls", nargs="+", default=["l1t", "reg_l1t"])
    ap.add_argument("--n", nargs="+", type=int, default=[1, 2])
    ap.add_argument("--margins", nargs="+", type=float, default=[0.0, 1.0])
    ap.add_argument("--kws", nargs="+", type=float, default=[8, 16, 12, 4])
    ap.add_argument("--year", type=int, default=2025)
    ap.add_argument("--adopt", type=float, default=1.0, help="share of homes with PV")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0], help="random draws of the homes with PV (used when adopt < 1)")
    ap.add_argument("--out")
    a = ap.parse_args()
    out = Path(a.out) if a.out else HERE / "results" / "sparse" / f"sparse_{a.net}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    key = lambda r: (r["net"], r["ctrl"], r["n"], r["margin"], r["kw"], r["year"], r.get("adopt", 1.0), r.get("seed", 0))  # noqa: E731
    have = {key(json.loads(l)) for l in out.read_text().splitlines() if l.strip()} if out.exists() else set()
    ts.NETWORK = M / "Baselines" / "networks" / f"{a.net}.json"
    for kw, seed in [(x, y) for x in a.kws for y in a.seeds]:
        cfg = ts.load_network(kw); cfg["source_line_V"] = V433
        p, q, pv_all, dur, ph, _ = ts.year_inputs(cfg, a.year, kw)
        feeder, heads, grp = feeder_groups(cfg, ph)
        pv = pv_all
        if a.adopt < 1:
            has = np.zeros(70, bool)
            has[np.random.default_rng(seed).choice(70, int(round(70 * a.adopt)), replace=False)] = True
            pv = pv_all * has[None, :]
        for n in a.n:
            sent = pick_sentinels(cfg, p, q, pv_all, ph, grp, n)
            for ctrl in a.ctrls:
                for margin in a.margins:
                    row = {"net": a.net, "ctrl": ctrl, "n": n, "sentinels": int(len(sent)), "margin": margin, "kw": kw, "year": a.year,
                           "adopt": a.adopt, "seed": seed}
                    if key(row) in have:
                        continue
                    t0 = time.time()
                    r, k = chunked(cfg, p, q, pv, ph, grp=grp, feeder=feeder, heads=heads, sent=sent, rng=RNG[ctrl], margin=margin)
                    m = ts.metrics(r, pv, None, dur, ph)
                    v = ts.house_v(r, ph)
                    hid = np.delete(v, sent, axis=1).max(axis=1) - v[:, sent].max(axis=1)   # unseen homes above every sentinel
                    e_av = (pv * dur[:, None]).sum(axis=0)
                    on = e_av > 0
                    cut = 100 * (1 - (r["pv_actual_W"] * dur[:, None]).sum(axis=0)[on] / e_av[on])
                    row.update({x: m[x] for x in ("vmax_V", "vmin_V", "ov_community_h", "ov_house_h", "ov_homes_ever", "uv_community_h",
                                                  "phase_overload_h", "transformer_overload_h", "max_phase_loading",
                                                  "pv_available_MWh", "pv_delivered_MWh", "curtailed_pct", "loss_MWh")})
                    row.update({"ok": m["ov_community_h"] == 0 and m["uv_community_h"] == 0 and m["phase_overload_h"] == 0
                                and m["transformer_overload_h"] == 0,
                                "unseen_above_sentinel_max_V": round(float(hid.max()), 3),
                                "home_curtailed_pct_min": round(float(cut.min()), 2), "home_curtailed_pct_max": round(float(cut.max()), 2),
                                "k_min": float(k.min()), "k_max": float(k.max()), "runtime_s": round(time.time() - t0, 1)})
                    print(json.dumps({x: row[x] for x in ("net", "ctrl", "n", "margin", "kw", "adopt", "seed", "ok", "ov_community_h", "uv_community_h",
                                                          "phase_overload_h", "vmax_V", "pv_delivered_MWh", "curtailed_pct",
                                                          "unseen_above_sentinel_max_V", "runtime_s")}), flush=True)
                    with open(out, "a", encoding="utf-8") as f:
                        f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
