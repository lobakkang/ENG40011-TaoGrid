"""One cell of the test matrix (deck request, 16 November 2026): every scheme compared in the deck under the same
conditions, B1 and B2, 0 h above 252 V, 0 h below 216 V, 0 h phase or transformer overload.

  --scheme  existing | tap1 | tap2 | vv | tap1_vv | vw | tap1_vw | tap2_vw | ldc | ldc_vw | reg | reg_vw |
            platform | platform_reg | reinforce | taogrid_A | taogrid_B | taogrid_A2 | taogrid_B2 (learn_s2.py)
  --cond    nominal | mv1025 | mv105 | mv95 | half1-3 | third1-3 | ph1 | z1 | year2021-2024 | measured | measured_pooled
            (measured_pooled: measured.py variant 'pooled', each home the sum of a few households, see measured.py)
            | miss5 | miss10 | feed12 | feed8 | zm40 | ph1m2-ph1m5   (record errors for the platform, record_errors.py, 17 Nov)
  --kw      run this size only (years and measured loads are run at the largest size that passed in the nominal sweep)

Without --kw the largest passing size is found by bisection on a 0.5 kWp grid, 0.5-16 kWp for schemes that do not
curtail and 4-16 kWp for schemes that curtail, assuming that a size passes only if every smaller size passes. 16 kWp is
run first, then the smallest grid size, then the bisection, so the result is always a passing size next to a failing
one. When the smallest size fails, the hours outside the band in the hours without PV (ov_house_h_without_pv, evening
undervoltage) show whether the network fails before any PV is added.

The model runs are the project's scripts, unchanged: explore.py (taps, Volt-Var, Volt-Watt, LDC, regulator),
model_doe.py (export-limit platform on a network model: ph1 = 9 % of phase records wrong, z1 = every impedance off by
up to 20 %, seed 1), reinforce.py (conventional reinforcement), lite.py (TaoGrid final design, learned tables). Measured
loads through run_measured.py. Rows are appended to --out with the fields matrix_net, matrix_scheme, matrix_cond.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable

# scheme: (script, arguments that define it, curtails)
EXPLORE = {"existing": (0, 1.0, "none", False), "tap1": (1, 1.0, "none", False), "tap2": (2, 1.0, "none", False),
           "vv": (0, 0.0, "none", False), "tap1_vv": (1, 0.0, "none", False),
           "vw": (0, 1.0, "vw", True), "tap1_vw": (1, 1.0, "vw", True), "tap2_vw": (2, 1.0, "vw", True),
           "ldc": (0, 1.0, "ldc", False), "ldc_vw": (0, 1.0, "ldc_vw", True),
           "reg": (0, 1.0, "reg", False), "reg_vw": (0, 1.0, "reg_vw", True)}
PLATFORM = {"platform": ("l1t", 0.9), "platform_reg": ("reg_l1t", 1.0)}
REINFORCE = {"B2": "--tx 1000 --cables 2 2 2 --tap 2",
             "B1": None}        # set from the B1 design study (REINF_B1_summary.json)
TAOGRID = {("B1", "taogrid_B"): "B1 --ctrl reg_l1t", ("B2", "taogrid_B"): "B2 --ctrl reg_l1t", ("B2", "taogrid_A"): "B2 --ctrl l1t --pf 0.9"}
TAOGRID.update({(n, s + "2"): v + " --learnv 2" for (n, s), v in list(TAOGRID.items())})   # learn_s2.py: table and map learned (18 November 2026)
TG_COMMON = "--design V --K 70 --margins 0 --fix 1 --rho 0 --headexact 1 --guard pred --learn 7 --noise 0.5"


def b1_reinforce():
    p = HERE / "results" / "lite" / "REINF_B1_summary.json"
    d = json.loads(p.read_text(encoding="utf-8"))["recommended"]
    return f"--cond abc185 --tx {d['tx_kVA']:g} --cables {' '.join(map(str, d['cables']))} --tap {d['tap']}"


def cond_args(cond):
    """(mv, adopt, seed, year, measured, phase_err, z_err, ...). A suffix _mg<V> gives the platform a margin of V volts below
    252 V on the regulator only, a suffix _vc<V> the platform's limits and regulator computed against 252 - V (the
    real margin), and a suffix _s<N> a model seed N for miss/feed (17 November 2026)."""
    c = dict(mv=1.0, adopt=1.0, seed=0, year=2025, measured=False, pe=0.0, ze=0.0, zs=1.0, miss=0.0, feed=0.0, mseed=None, margin=0.0, vc=0.0)
    if "_vc" in cond:
        cond, vc = cond.split("_vc")
        c["vc"] = float(vc)
    if "_mg" in cond:
        cond, mg = cond.split("_mg")
        c["margin"] = float(mg)
    if "_s" in cond and cond.split("_s")[-1].isdigit():
        cond, sd = cond.rsplit("_s", 1)
        c["mseed"] = int(sd)
    if cond.startswith("mv"):
        c["mv"] = {"mv1025": 1.025, "mv105": 1.05, "mv95": 0.95}[cond]
    elif cond.startswith("half") or cond.startswith("third"):
        c["adopt"] = 0.5 if cond.startswith("half") else 0.3
        c["seed"] = int(cond[-1])
    elif cond.startswith("year"):
        c["year"] = int(cond[4:])
    elif cond in ("measured", "measured_pooled"):
        c["measured"] = "pooled" if cond == "measured_pooled" else "scaled"
    elif cond == "ph1":
        c["pe"] = 0.09
    elif cond == "z1":
        c["ze"] = 0.2
    elif cond.startswith("ph1m"):
        c["pe"], c["mseed"] = 0.09, int(cond[4:])
    elif cond in ("miss5", "miss10"):
        c["miss"] = int(cond[4:]) / 100
    elif cond in ("feed12", "feed8"):
        c["feed"] = int(cond[4:]) / 100
    elif cond == "zm40":
        c["zs"] = 0.6
    else:
        assert cond == "nominal", cond
    return c


def command(net, scheme, c, kw, raw):
    if scheme in EXPLORE:
        tap, pf, ctrl, _ = EXPLORE[scheme]
        args = (f"explore.py {net} hosting --taps {tap} --pfs {pf} --ctrls {ctrl} --kws {kw} --mvs {c['mv']} "
                f"--adopt {c['adopt']} --seeds {c['seed']} --years {c['year']}")
    elif scheme in PLATFORM:
        ctrl, pf = PLATFORM[scheme]
        args = (f"model_doe.py {net} --ctrl {ctrl} --pf {pf} --kws {kw} --adopt {c['adopt']} --seeds {c['seed']} --mv {c['mv']} "
                f"--year {c['year']} --phase_err {c['pe']} --z_err {c['ze']} "
                f"--mseed {c['mseed'] or (1 if (c['pe'] or c['ze'] or c['miss'] or c['feed'] or c['zs'] != 1.0) else 0)}")
        if c["zs"] != 1.0 or c["miss"] or c["feed"]:
            args += f" --zscale {c['zs']} --miss {c['miss']} --feed {c['feed']}"
        if c["margin"]:
            args += f" --margin {c['margin']}"
        if c["vc"]:
            args += f" --limmargin {c['vc']}"
    elif scheme == "reinforce":
        d = REINFORCE[net] or b1_reinforce()
        args = f"reinforce.py --net {net} {d} --kws {kw} --mv {c['mv']} --adopt {c['adopt']} --seed {c['seed']} --years {c['year']}"
    else:
        args = (f"lite.py {TAOGRID[(net, scheme)]} --kws {kw} --year {c['year']} --mv {c['mv']} "
                + (f"--adopt {c['adopt']} --seeds {c['seed']} " if c["adopt"] < 1 else "") + TG_COMMON)
    words = args.split()
    if c["measured"]:
        words = ["run_measured.py"] + words
    return [PY] + words + ["--out", str(raw)]


def curtails(scheme):
    return scheme in PLATFORM or scheme.startswith("taogrid") or (scheme in EXPLORE and EXPLORE[scheme][3])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True)
    ap.add_argument("--scheme", required=True)
    ap.add_argument("--cond", default="nominal")
    ap.add_argument("--kw", type=float)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    c = cond_args(a.cond)
    out = Path(a.out)
    raw = out.with_suffix(".raw.jsonl")
    done = {}
    if out.exists():                                   # resumable
        for l in out.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                done[r["kw"]] = r

    def run(kw):
        if kw in done:
            return done[kw]["ok"]
        n0 = len(raw.read_text(encoding="utf-8").splitlines()) if raw.exists() else 0
        env = dict(os.environ, MEASURED_VARIANT=c["measured"]) if c["measured"] else None
        subprocess.run(command(a.net, a.scheme, c, kw, raw), cwd=HERE, check=True, env=env)
        lines = [json.loads(l) for l in raw.read_text(encoding="utf-8").splitlines()[n0:] if l.strip()]
        assert len(lines) == 1, (a.net, a.scheme, a.cond, kw, len(lines))
        r = lines[0]
        r = r if "ok" in r else {**r, "ok": r["ov_community_h"] == 0 and r["uv_community_h"] == 0 and r["phase_overload_h"] == 0 and r["transformer_overload_h"] == 0}
        r.update({"matrix_net": a.net, "matrix_scheme": a.scheme, "matrix_cond": a.cond, "kw": kw})
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(r) + "\n")
        done[kw] = r
        print(a.net, a.scheme, a.cond, kw, "ok" if r["ok"] else "FAIL", flush=True)
        return r["ok"]

    if a.kw is not None:
        run(a.kw)
        return
    lo_kw = 4.0 if curtails(a.scheme) else 0.5
    grid = [lo_kw + 0.5 * i for i in range(int(round((16.0 - lo_kw) / 0.5)) + 1)]
    if run(grid[-1]):
        return
    if not run(grid[0]):
        return
    lo, hi = 0, len(grid) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if run(grid[mid]):
            lo = mid
        else:
            hi = mid


if __name__ == "__main__":
    main()
