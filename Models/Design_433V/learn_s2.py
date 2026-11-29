"""Self-commissioning, version 2 (18 November 2026): the sensitivity table S and the feeder-phase map are both learned
from reported data only, with no network model and no records.

What the controller is given is the same as in learn_s.py (no home load measurements):
  homes     the voltage of every home and the output of every inverter, one reading per 15-min step
  station   the bus voltage and the real power into each feeder phase (9 values)
Reading errors as learn_s.py: normal noise of `noise_v` volts on each voltage reading and 1 % on each inverter power
reading. `--noise_station` adds normal noise of that fraction to each station power reading (default 0, as learn_s.py).

Six changes from learn_s.py (1-5 switchable for the ablation, 6 always on with the learned map):
  1. map (--map learned)  The feeder-phase group of every home is learned, not taken from the network model.
       A home with PV: the station power of its own feeder phase falls by the inverter output when the inverter is
       switched on (energy balance, coefficient -1 apart from losses). Each inverter is put in the feeder phase whose
       station power change is best explained with it, one inverter at a time with the others held, until no inverter
       moves (the load changes of the homes are what is left in each channel). This needs no fitted coefficients, but
       one day of probing (47 daylight steps) is not enough for 70 inverters, two days are.
       A home without PV, or whose inverter does not follow the probing commands (item 6): its voltage is regressed on
       the outputs of the inverters that follow and on the nine station powers, and the home is put in the feeder phase
       whose station power (its household loads) pulls its voltage down most.
  2. gls (--gls 1)  Each voltage reading carries its own noise, so the difference of two consecutive readings has
       noise correlated -0.5 with the next difference. The fit whitens each run of consecutive daylight differences
       with that covariance (generalised least squares) instead of treating the differences as independent.
  3. structure (--struct 1)  An inverter on another feeder changes the voltage of home i only through the transformer
       and the station bus, which the station power of its feeder phase already measures. So for home i the fit keeps
       one coefficient per inverter of its own feeder and one per station power of the six feeder phases of the other
       feeders (about 35 unknowns instead of 80). For a home j on another feeder, S[i, j] is minus the coefficient of
       the station power of j's group. Uses the learned map.
  4. probing (--probe feeder)  The probing amplitude is chosen per feeder (the largest base that keeps every home of
       that feeder in 216-252 V, lowered further where the feeders together leave the band) instead of one value for
       the whole network. The first two days probe with one value for the whole network, and the map learned from them
       sets the feeders for the following days, so the per-feeder amplitude needs no records either (one day is not
       enough to learn the map: 47 daylight steps for 70 inverters).
  6. An inverter that does not follow the probing commands (still exporting when commanded off) is detected from the
       controller's own commands and readings and placed in the map from its voltage response, like a home without PV.
  5. cap (--variant cap, all)  The on-state of the probing is up to the full available output (learn_s.py: at most
       60 %) wherever the band allows, so the probing steps are larger and less PV is lost during commissioning.

Usage: python learn_s2.py B2 --pf 0.9 --kc 1 --days 3 7 14 --noise 0.5 --variant all [--adopt 0.5 --seed 1]
Variants (each adds to the one before, except map): base (learn_s.py method), gls (2), map (1 alone), struct (1-3),
cap (1-3 and 5), all (1-5).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import learn_s as L  # noqa: E402
from learn_s import lite, ts, ex, M, feeder_groups, Network  # noqa: E402

BASES_06 = L.BASES                                              # learn_s.py: on-state at most 60 % of the available output
BASES_10 = (1.0, 0.8) + L.BASES                                 # version 2: up to the full output where the band allows
REST_MODE = "station"       # homes without a probing inverter: "station" (load response) or "pv" (response to the inverters)
ID_DAYS = 2                                                     # days of whole-network probing before the map is used
VARIANTS = {"base": dict(gls=0, struct=0, map="model", probe="global", cap=0.6),
            "gls": dict(gls=1, struct=0, map="model", probe="global", cap=0.6),
            "map": dict(gls=0, struct=0, map="learned", probe="global", cap=0.6),
            "struct": dict(gls=1, struct=1, map="learned", probe="global", cap=0.6),
            "cap": dict(gls=1, struct=1, map="learned", probe="global", cap=1.0),
            "all": dict(gls=1, struct=1, map="learned", probe="feeder", cap=1.0)}


def _run(cfg, pp, qq, pa, ph, kc):
    k = np.ones((len(pp), 3))
    r = ts.run(cfg, pp, qq, pa, k)
    if kc != 1.0:
        seen = np.ones(pa.shape, bool)
        for _ in range(3):
            k = lite.regulate_seen(ts.house_v(r, ph), seen, ph, k, 0.10, 1.0, "lower")
            r = ts.run(cfg, pp, qq, pa, k)
    return r, ts.house_v(r, ph)


def _in_band(v, members):
    if not len(members):
        return np.ones(len(v), bool)
    return (v[:, members].max(axis=1) <= ts.VMAX + 1e-6) & (v[:, members].min(axis=1) >= ts.VMIN - 1e-6)


def probe_data(cfg, p, q, pv, ph, heads, days, kc=1.0, seed=0, probe="global", feeder_of=None, start_day=0, deaf=None,
               cap=0.6):
    """As learn_s.probe_data, with the amplitude per feeder when probe == 'feeder' (feeder_of: learned feeder of every
    home, used after the first ID_DAYS days) and the on-state up to `cap` of the available output. Returns voltages,
    inverter outputs, station feeder-phase powers, bus voltages, the daylight pairs, in-band flag and mean base."""
    BASES = BASES_10 if cap >= 1.0 else BASES_06
    rng = np.random.default_rng(1000 + seed)
    sl = slice(96 * start_day, 96 * (start_day + days))
    pp, qq, pa = p[sl], q[sl], pv[sl]
    T = len(pp)
    on = rng.random(pa.shape) >= 0.5
    cmd_on = on.copy()                                          # the commands sent (an inverter may not follow them)
    if deaf is not None:
        on[:, deaf] = True
    day = pa.max(axis=1) > 0
    nb = len(BASES)
    # uniform runs, one per base (the global choice, and the start of the per-feeder choice)
    uni = [_run(cfg, pp, qq, pa * b * on, ph, kc) for b in BASES]
    ok_all = np.array([_in_band(v, np.arange(70)) for _, v in uni])                  # (bases, T)
    lvl_global = np.full(T, nb - 1)
    for i in range(nb - 1, -1, -1):
        lvl_global = np.where(ok_all[i], i, lvl_global)
    lvl = np.repeat(lvl_global[:, None], 3, axis=1)                                     # (T, feeder) index into BASES
    if probe == "feeder" and feeder_of is not None:
        late = np.arange(T) >= 96 * ID_DAYS                                             # the first days stay global
        for f in range(3):
            okf = np.array([_in_band(v, np.flatnonzero(feeder_of == f)) for _, v in uni])
            lf = np.full(T, nb - 1)
            for i in range(nb - 1, -1, -1):
                lf = np.where(okf[i], i, lf)
            lvl[late, f] = lf[late]
    homes_f = [np.flatnonzero(feeder_of == f) for f in range(3)] if feeder_of is not None else None

    def mixed(lvl):
        frac = np.array(BASES)[lvl]                                                     # (T, 3)
        if homes_f is None:
            fr = np.repeat(frac[:, :1], 70, axis=1)
        else:
            fr = np.zeros((T, 70))
            for f in range(3):
                fr[:, homes_f[f]] = frac[:, [f]]
        return _run(cfg, pp, qq, pa * fr * on, ph, kc), fr

    (r, v), fr = mixed(lvl)
    for _ in range(3 * nb):                                                             # lower the feeders still out of band
        bad = ~_in_band(v, np.arange(70))
        if not bad.any() or homes_f is None:
            break
        for f in range(3):
            badf = bad & ~_in_band(v, homes_f[f])
            lvl[badf, f] = np.minimum(lvl[badf, f] + 1, nb - 1)
        stuck = bad & np.all([~_in_band(v, homes_f[f]) <= (lvl[:, f] == nb - 1) for f in range(3)], axis=0)
        lvl[stuck] = np.minimum(lvl[stuck] + 1, nb - 1)                                  # a feeder at zero still out: lower all
        (r, v), fr = mixed(lvl)
    if homes_f is not None and not _in_band(v, np.arange(70))[day].all():               # fall back to the global base there
        badt = ~_in_band(v, np.arange(70))
        lvl[badt] = lvl_global[badt, None]
        (r, v), fr = mixed(lvl)
    in_band = bool(_in_band(v, np.arange(70))[day].all())
    out = r["pv_actual_W"]
    c = Network(cfg)
    bus = r["node_voltage"][:, c.child[0], :]
    vb = bus[:, :3] - bus[:, 3:4]
    station = np.stack([np.real(vb * np.conj(r["edge_current"][:, h, :3])) for h in heads], axis=1).reshape(T, 9)
    pair = day[:-1] & day[1:]
    v = np.where(day[:, None], v, np.nan)
    js = pa.max(axis=0) > 0
    base_mean = float(np.round(fr[np.ix_(day, js)].mean(), 3)) if day.any() else 0.0
    off = day[:, None] & ~cmd_on & (fr > 0)                                                 # commanded off in daylight
    return v, out, station, np.abs(vb), pair, in_band, base_mean, off


def not_following(om, off):
    """Inverters that do not follow the probing commands: still exporting (above 5 % of their highest reading) in more
    than half of the daylight steps where they were commanded off. The controller knows its own commands."""
    top = np.maximum(om.max(axis=0), 1.0)
    n_off = np.maximum(off.sum(axis=0), 1)
    return np.flatnonzero(((om > 0.05 * top) & off).sum(axis=0) / n_off > 0.5)


def _runs(pair):
    idx = np.flatnonzero(pair)
    return [r for r in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1) if len(r)]


def _design(cols, y, pair, gls):
    """Stack consecutive-step differences of the regressors `cols` and of `y`, whitened per run when gls."""
    X, Y = [], []
    for r in _runs(pair):
        dx = np.concatenate([c[r + 1] - c[r] for c in cols], axis=1)
        dy = y[r + 1] - y[r]
        if gls:
            n = len(r)
            Li = np.linalg.inv(np.linalg.cholesky(2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)))
            dx, dy = Li @ dx, Li @ dy
        X.append(dx); Y.append(dy)
    return np.concatenate(X), np.concatenate(Y)


def _ridge(x, y, lam=1e-3):
    a = x.T @ x
    return np.linalg.solve(a + lam * np.trace(a) / len(a) * np.eye(len(a)), x.T @ y)


def measure(v, out, station, noise_v, noise_station, seed):
    rng = np.random.default_rng(2000 + seed)
    vm = np.nan_to_num(v, nan=0.0)
    vm = vm + rng.normal(0.0, noise_v, vm.shape) if noise_v > 0 else vm
    om = out * (1 + rng.normal(0.0, 0.01, out.shape))
    sm = station * (1 + rng.normal(0.0, noise_station, station.shape)) if noise_station > 0 else station
    return vm, om, sm


def learn_map(vm, om, sm, bus, pair, gls=True, exclude=()):
    """Feeder-phase group (0-8) of every home from the reported data only. exclude: inverters that do not follow the
    probing commands, placed from their voltage response like homes without PV."""
    js_all = np.flatnonzero(om.max(axis=0) > 0)
    js = np.setdiff1d(js_all, exclude)
    X, Y = _design([om[:, js] / 1e3], sm / 1e3, pair, False)       # (n, js) inverter changes, (n, 9) station changes
    X = X - X.mean(axis=0); Y = Y - Y.mean(axis=0)
    a = np.argmin(X.T @ Y, axis=1)                                   # start: the station power that falls most with it
    for _ in range(30):                                              # then assign one at a time with the known coefficient
        R = Y + np.stack([X[:, a == k].sum(axis=1) for k in range(9)], axis=1)       # load change left in each channel
        moved = 0
        for c in range(len(js)):
            R[:, a[c]] -= X[:, c]                                    # take inverter c out of its channel
            cost = ((R + X[:, [c]]) ** 2).sum(axis=0) - (R ** 2).sum(axis=0)
            k = int(np.argmin(cost))
            moved += k != a[c]
            a[c] = k
            R[:, k] += X[:, c]
        if not moved:
            break
    g = np.full(70, -1)
    g[js] = a
    rest = np.setdiff1d(np.arange(70), js)
    if len(rest):                                                    # homes without PV: from their voltage response
        X, Y = _design([om[:, js_all] / 1e3, sm / 1e3, bus], vm[:, rest], pair, gls)
        W = _ridge(X, Y)
        Sraw = W[np.searchsorted(js_all, js)] - W[len(js_all):len(js_all) + 9][g[js]]   # (js, rest) volts per kW
        Wst = W[len(js_all):len(js_all) + 9]                         # (9, rest) volts per kW of station power, outputs held
        for c, i in enumerate(rest):
            if REST_MODE == "station":                               # its own feeder phase's load pulls it down most
                g[i] = int(np.argmin(Wst[:, c]))
            else:
                g[i] = int(np.argmax([Sraw[g[js] == k, c].mean() if (g[js] == k).any() else -np.inf for k in range(9)]))
    return g


def fit(vm, om, sm, bus, pair, g, gls=True, struct=True):
    """S (70 x 70, volts per watt). g: feeder-phase group of every home (learned or from the model)."""
    js = np.flatnonzero(om.max(axis=0) > 0)
    S = np.zeros((70, 70))
    if not struct:
        X, Y = _design([om[:, js] / 1e3, sm / 1e3, bus], vm, pair, gls)
        W = _ridge(X, Y)
        S[:, js] = (W[:len(js)] - W[len(js):len(js) + 9][g[js]]).T / 1e3      # coefficient on output = S + a_group
        return S
    f = g // 3
    for fi in range(3):
        rows = np.flatnonzero(f == fi)
        if not len(rows):
            continue
        own = js[f[js] == fi]
        ownk = [k for k in range(9) if k // 3 == fi]
        oth = [k for k in range(9) if k // 3 != fi]
        X, Y = _design([om[:, own] / 1e3, sm[:, oth] / 1e3, sm[:, ownk] / 1e3, bus], vm[:, rows], pair, gls)
        W = _ridge(X, Y)                                              # (features, rows)
        a_own = W[len(own) + len(oth):len(own) + 9]                   # (3, rows), per own feeder phase
        S[np.ix_(rows, own)] = (W[:len(own)] - a_own[[ownk.index(g[j]) for j in own]]).T / 1e3
        for kk, k in enumerate(oth):
            S[np.ix_(rows, js[g[js] == k])] = -W[len(own) + kk][:, None] / 1e3
    return S


def learned(cfg, p, q, pv, ph, grp_model, heads, days, noise_v, kc=1.0, seed=0, variant="all", noise_station=0.0, deaf=None):
    """Learned S, the map used and a record of the commissioning, for lite.py (--learn)."""
    o = VARIANTS[variant]
    feeder_of = None
    if o["probe"] == "feeder" and days > ID_DAYS:
        v1, out1, st1, bus1, pair1, _, _, off1 = probe_data(cfg, p, q, pv, ph, heads, ID_DAYS, kc=kc, seed=seed, deaf=deaf, cap=o["cap"])
        vm1, om1, sm1 = measure(v1, out1, st1, noise_v, noise_station, seed)
        feeder_of = learn_map(vm1, om1, sm1, bus1, pair1, exclude=not_following(om1, off1)) // 3
        if np.bincount(feeder_of, minlength=3).min() == 0:            # no usable map (no probing was possible): stay global
            feeder_of = None
    v, out, st, bus, pair, in_band, base, off = probe_data(cfg, p, q, pv, ph, heads, days, kc=kc, seed=seed, probe=o["probe"],
                                                      feeder_of=feeder_of, deaf=deaf, cap=o["cap"])
    vm, om, sm = measure(v, out, st, noise_v, noise_station, seed)
    nf = not_following(om, off)
    g = learn_map(vm, om, sm, bus, pair, exclude=nf if o["map"] == "learned" else ()) if o["map"] == "learned" else grp_model
    S = fit(vm, om, sm, bus, pair, g, gls=bool(o["gls"]), struct=bool(o["struct"]))
    rec = {"not_following_detected": [int(i) for i in nf],
           "learn_variant": variant, "learn_base": base, "learn_in_band": in_band, "learn_samples": int(pair.sum()),
           "learn_vmax_V": round(float(np.nanmax(v)), 2), "learn_vmin_V": round(float(np.nanmin(v)), 2),
           "map_accuracy": float((g == grp_model).mean()), "map_feeder_accuracy": float((g // 3 == grp_model // 3).mean()),
           "map_phase_accuracy": float((g % 3 == grp_model % 3).mean())}
    if feeder_of is not None:
        rec["map_first_days_feeder_accuracy"] = float((feeder_of == grp_model // 3).mean())
    return S, g, rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("net")
    ap.add_argument("--kw", type=float, default=16)
    ap.add_argument("--adopt", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pf", type=float, default=1.0)
    ap.add_argument("--kc", type=float, default=1.0)
    ap.add_argument("--days", nargs="+", type=int, default=[3, 7, 14, 28])
    ap.add_argument("--noise", nargs="+", type=float, default=[0.5])
    ap.add_argument("--noise_station", type=float, default=0.0)
    ap.add_argument("--variant", nargs="+", default=["all"], choices=list(VARIANTS))
    ap.add_argument("--deaf", type=float, default=0.0, help="share of inverters that ignore the probing commands")
    ap.add_argument("--save", help="directory: save the learned S and map of every row as <net>_<variant>_<days>d_<noise>V.npz")
    ap.add_argument("--out")
    a = ap.parse_args()
    ts.NETWORK = M / "Baselines" / "networks" / f"{a.net}.json"
    ex.STATE["tan"] = float(np.tan(np.arccos(a.pf))) if 0 < a.pf < 1 else 0.0
    cfg = ts.load_network(a.kw); cfg["source_line_V"] = ex.V433
    p, q, pv, dur, ph, _ = ts.year_inputs(cfg, 2025, a.kw)
    ex.STATE["ph"] = ph
    _, heads, grp = feeder_groups(cfg, ph)
    if a.adopt < 1:
        has = np.zeros(70, bool)
        has[np.random.default_rng(a.seed).choice(70, int(round(70 * a.adopt)), replace=False)] = True
        pv = pv * has[None, :]
    deaf = np.random.default_rng(500 + a.seed).choice(70, int(round(70 * a.deaf)), replace=False) if a.deaf else None
    S0 = lite.sensitivity(cfg, p, q, pv, ph)
    for variant in a.variant:
        for days in a.days:
            for nv in a.noise:
                S, g, rec = learned(cfg, p, q, pv, ph, grp, heads, days, nv, kc=a.kc, seed=a.seed, variant=variant,
                                    noise_station=a.noise_station, deaf=deaf)
                row = {"net": a.net, "kw": a.kw, "adopt": a.adopt, "seed": a.seed, "pf": a.pf, "kc": a.kc, "days": days,
                       "noise_v": nv, "noise_station": a.noise_station, "deaf_share": a.deaf, **rec,
                       **{k: round(x, 4) for k, x in L.errors(S, S0).items()}}
                print(json.dumps(row), flush=True)
                if a.out:
                    with open(a.out, "a", encoding="utf-8") as f:
                        f.write(json.dumps(row) + "\n")
                if a.save:
                    Path(a.save).mkdir(parents=True, exist_ok=True)
                    np.savez(Path(a.save) / f"{a.net}_{variant}_{days}d_{nv:g}V.npz", S=S, g=g)


if __name__ == "__main__":
    main()
