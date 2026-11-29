"""Power quality on the benchmark network: harmonic voltages from the PV inverters, and flicker from regulator taps.

Harmonics (T28)
  Linear harmonic analysis of the 4-wire benchmark network. Every home's inverter injects harmonic current on its
  own phase, returned in the neutral. Branch impedance at harmonic h: R + j h X (benchmark 90 C matrices,
  skin effect ignored). Source: Trihal 400 kVA transformer (benchmark edge) and a weak 100 MVA 11 kV source with
  X/R = 10, which carries only the positive- and negative-sequence part of the current (Dyn transformer).
  Loads are left out, which ignores their damping (conservative).
  Injection spectra, in % of the inverter's rated current (4 kWp: one SB4.0, 17.4 A; 8 kWp: two):
    limit      the IEC 61727 (2004) maximum for every odd harmonic: h3-h9 4 %, h11-h15 2 %, h17-h21 1.5 %,
               h23-h33 0.6 % (current THD 8.1 %)
    datasheet  the same shape scaled to the 3 % current THD that SMA states for the Sunny Boy 3.0-6.0
  Aggregation of the 70 sources: arithmetic sum (worst case, all in phase) and the IEC TR 61000-3-6 summation law
  (exponent 1 below h5, 1.4 for h5-h10, 2 above h10).
  Assessment: house voltage harmonics against the IEC 61000-2-2 compatibility levels for public LV networks.

Flicker (T28)
  Each tap step changes the house voltages by about 5 V (2.1 %). IEC 61000-3-3 Annex B analytic method for
  rectangular steps: t_f = 2.3 (F d_max)^3.2 s with F = 1, Pst = (sum t_f / 600 s)^(1/3.2). Worst case: one step
  in every 60 s L2 update. Simulated case: the stepped regulator's 15-minute tap series, 2025, 8 kWp.

Output: results/power_quality.json
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "benchmark" / "steady" / "python"))
import tier1_study as ts  # noqa: E402
from powerflow import Network  # noqa: E402

H = [3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 33]
LIMIT_61727 = {h: (4.0 if h <= 9 else 2.0 if h <= 15 else 1.5 if h <= 21 else 0.6) for h in H}
# IEC 61000-2-2 compatibility levels, % of the fundamental. Odd non-triplen orders 17-49: 2.27 x 17 / h - 0.27.
# Triplen orders: h3 5, h9 1.5, h15 0.4, h21 0.3, above 21: 0.2
COMPAT_61000_2_2 = {3: 5.0, 5: 6.0, 7: 5.0, 9: 1.5, 11: 3.5, 13: 3.0, 15: 0.4, 21: 0.3, 27: 0.2, 33: 0.2,
                    **{h: 2.27 * 17 / h - 0.27 for h in (17, 19, 23, 25, 29, 31)}}
THD_COMPAT = 8.0
U0 = 240.0


def alpha(h):
    return 1.0 if h < 5 else 1.4 if h <= 10 else 2.0


def transfer(cfg, h, sk_mva=100.0):
    """|V| at every home (phase to neutral) for 1 A injected by each home: array (70 victims, 70 sources)."""
    c = Network(cfg)
    E = c.edges
    Zh = c.R + 1j * h * c.X
    z = 1.1 * 433.0 ** 2 / (sk_mva * 1e6); r = z / np.sqrt(101)
    zmv = complex(r, h * 10 * r)
    P = np.eye(3) - np.ones((3, 3)) / 3                      # removes the zero sequence (Dyn)
    Zmv = np.zeros((4, 4), complex); Zmv[:3, :3] = zmv * P
    ph = np.array(["ABC".index(x["phase"]) for x in cfg["houses"]])
    n = c.houses
    J = np.zeros((E + 1, 4, n), complex)
    for j in range(n):
        J[c.hnode[j], ph[j], j] += 1.0
        J[c.hnode[j], 3, j] -= 1.0
    acc = J.copy()
    I = np.zeros((E, 4, n), complex)
    for k in range(E - 1, -1, -1):
        ch, pa = c.child[k], c.parent[k]
        I[k] = -acc[ch]
        acc[pa] += acc[ch]
    V = np.zeros((E + 1, 4, n), complex)
    V[0] = -np.einsum("ab,bn->an", Zmv, I[0])
    for k in range(E):
        V[c.child[k]] = V[c.parent[k]] - np.einsum("ab,bn->an", Zh[k], I[k])
    vh = V[c.hnode, ph, :] - V[c.hnode, 3, :]                # (victim, source)
    return np.abs(vh)


def harmonics():
    out = {}
    for kw in (4, 8):
        cfg = ts.load_network(kw)
        irated = kw * 1000 / 230.0
        thd_limit = np.sqrt(sum(v ** 2 for v in LIMIT_61727.values()))
        for spec, scale in (("limit", 1.0), ("datasheet", 3.0 / thd_limit)):
            for agg in ("arithmetic", "summation"):
                vh = {}
                for h in H:
                    T = transfer(cfg, h)
                    ih = LIMIT_61727[h] / 100 * scale * irated
                    a = 1.0 if agg == "arithmetic" else alpha(h)
                    vh[h] = (np.sum((T * ih) ** a, axis=1) ** (1 / a)) / U0 * 100   # % at each home
                thd = np.sqrt(sum(v ** 2 for v in vh.values()))
                worst = {h: float(vh[h].max()) for h in H}
                exceed = {h: worst[h] for h in H if worst[h] > COMPAT_61000_2_2[h]}
                key = f"{kw}kWp_{spec}_{agg}"
                out[key] = {"thd_max_pct": float(thd.max()), "thd_mean_pct": float(thd.mean()),
                            "worst_h_pct": worst, "above_compatibility": exceed,
                            "homes_above_thd_8": int((thd > THD_COMPAT).sum())}
                print(key, round(float(thd.max()), 2), {h: round(v, 2) for h, v in exceed.items()}, flush=True)
    out["current_thd_limit_spectrum_pct"] = float(np.sqrt(sum(v ** 2 for v in LIMIT_61727.values())))
    return out


def pst(steps_per_10min, d_pct):
    tf = 2.3 * d_pct ** 3.2
    return (steps_per_10min * tf / 600.0) ** (1 / 3.2)


def flicker():
    d = 5.0 / U0 * 100
    out = {"step_V": 5.0, "d_pct": d, "worst_case_one_step_per_min": {"Pst": pst(10, d), "Plt": pst(10, d)},
           "limits_IEC_61000_3_3": {"Pst": 1.0, "Plt": 0.65, "dmax_pct": 4.0}}
    # simulated tap series: stepped +/-10 % / 2.5 % regulator, 1.5 V lower allowance, revised L1t, 2025, 8 kWp
    sys.path.insert(0, str(HERE.parent / "Test_Protocol"))
    import extra_tests as et
    base = et.make_stepped(0.025)

    def regulate_15(vh, ph, k_prev, rng, margin=1.0, protect="upper"):
        vh_adj = vh.copy()
        for a in range(3):
            m = ph == a
            idx = np.flatnonzero(m)[np.argmin(vh[:, m], axis=1)]
            vh_adj[np.arange(len(vh)), idx] = vh[:, m].min(axis=1) - 0.5
        return base(vh_adj, ph, k_prev, rng, margin=margin, protect=protect)

    ts.regulate = regulate_15
    cfg = ts.load_network(8.0)
    p, q, pv, dur, ph, _ = ts.year_inputs(cfg, 2025, 8.0)
    _, k = ts.chunked(cfg, p, q, pv, ph, "taogrid_l1t2", rng=0.1 + 1e-9)
    steps = np.rint(np.abs(np.diff(k, axis=0)) / 0.025).astype(int)       # tap steps per phase per 15 min
    days = steps[: (len(steps) // 96) * 96].reshape(-1, 96, 3).sum(axis=1)
    worst15 = int(steps.max())
    out["simulated_2025_8kWp"] = {
        "tap_steps_per_phase_year": steps.sum(axis=0).tolist(),
        "max_steps_per_phase_day": int(days.max()), "mean_steps_per_phase_day": float(days.mean()),
        "max_steps_in_one_15min": worst15,
        "Pst_worst_10min": pst(worst15, d),
        "Plt_worst_2h": float(np.max([(np.mean([pst(x, d) ** 3 for x in steps[i:i + 8, a].tolist() + [0] * 4])) ** (1 / 3)
                                      for a in range(3) for i in range(0, len(steps) - 8, 4)])),
    }
    return out


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "harmonics":       # refresh the harmonic part only
        res = json.loads((HERE / "results" / "power_quality.json").read_text())
        res["harmonics"] = harmonics()
    else:
        res = {"harmonics": harmonics(), "flicker": flicker()}
    (HERE / "results" / "power_quality.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["flicker"], indent=1))
