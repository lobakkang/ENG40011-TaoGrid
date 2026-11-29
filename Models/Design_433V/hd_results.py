"""One place that reads every result of the 433 V redesign for the report, the costing, the deck and the demo.

Files (Models/Design_433V/results):
  lite/<job>.jsonl    one file per job of jobq.py, the job name tells what it is:
      FV1_<pkg>_<kw>_<uptake>_L      final design, 2025, sensitivities learned in 7 days with 0.5 V noise
      V1_<pkg>_<kw>_<uptake>_P       final design, 2025, sensitivities from the plant (reference)
      FV5_<pkg>_<kw>_<uptake>_<year> final design, 2021-2024, learned sensitivities
      FVM_<pkg>_<kw>_<uptake>_mv<95|105> final design, 11 kV -5 % / +5 %, learned sensitivities
      FMD_<pkg>_... and MD_B2A_...   model-based competitor (model_doe.py), exact model or record errors
      RV_<net>_<kw>_<uptake>         regulator from every home voltage plus inverter Volt-Watt
      C_<net>_<kw>_s<seed>_<kind>    competitors and substitutes with PV on a random half of the homes
      S_<pkg>_<kw>_<uptake>_K<k>     sentinel sweep, fewer metered homes, earlier group rule
      SUB_<net><pkg>_<kw>_<uptake>   one-second cloud transients (subminute_lite.py), JSON not JSONL
  <pkg> is B1B (weak feeder, Package B), B2B (strong feeder, Package B) or B2A (strong feeder, Package A).
  <uptake> is all0 (every home with PV) or half<seed> / third<seed> (a random share of the homes).
  learn_accuracy.jsonl, price_fewer_meters.json, opendss433/, ../acc433/results/ (acceptance matrix at 433 V).
The F prefix marks the runs of the final controller (regulator set from the lower limit first, adaptive probing).
"""
import glob
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
LITE = RES / "lite"


def _rows(path):
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def job(name):
    """Rows of one job (list, usually one row per kWp and seed)."""
    return _rows(LITE / f"{name}.jsonl")


def one(name):
    rs = job(name)
    assert len(rs) == 1, (name, len(rs))
    return rs[0]


def jobs(pattern):
    """{job name: rows} for the jobs matching a glob pattern."""
    return {Path(f).stem: _rows(f) for f in sorted(glob.glob(str(LITE / f"{pattern}.jsonl")))}


PKG = {"B1B": ("B1", "Package B", "weak feeder"), "B2B": ("B2", "Package B", "strong feeder"), "B2A": ("B2", "Package A", "strong feeder")}


def violations(r):
    return {"ov_h": r["ov_community_h"], "uv_h": r["uv_community_h"], "line_h": r["phase_overload_h"], "tx_h": r["transformer_overload_h"]}


def clean(r):
    return r["ov_community_h"] == 0 and r["uv_community_h"] == 0 and r["phase_overload_h"] == 0 and r["transformer_overload_h"] == 0


def final(pkg, kw, uptake="all0", learned=True):
    """Final design, 2025: one row."""
    if learned:
        return one(f"FV1_{pkg}_{kw}_{uptake}_L")
    return one(f"FV1_{pkg}_{kw}_{uptake}_P") if job(f"FV1_{pkg}_{kw}_{uptake}_P") else one(f"V1_{pkg}_{kw}_{uptake}_P")


def final_uneven(pkg, kw, kind="half"):
    """Final design, 2025, every random draw of a share of the homes: list of rows."""
    out = []
    for s in (1, 2, 3):
        rs = job(f"FV1_{pkg}_{kw}_{kind}{s}_L")
        out += rs
    return out


def five_years(pkg, kw, uptake="all0"):
    """{year: row} 2021-2025 for the final design with learned sensitivities."""
    out = {2025: final(pkg, kw, uptake)}
    for y in (2021, 2022, 2023, 2024):
        rs = job(f"FV5_{pkg}_{kw}_{uptake}_{y}")
        if rs:
            out[y] = rs[0]
    return out


def mv(pkg, kw, uptake="all0"):
    """{0.95: row, 1.0: row, 1.05: row} where computed."""
    out = {1.0: final(pkg, kw, uptake)}
    for f, tag in ((0.95, "mv95"), (1.05, "mv105")):
        rs = job(f"FVM_{pkg}_{kw}_{uptake}_{tag}")
        if rs:
            out[f] = rs[0]
    return out


def model_competitor(pkg, kw, uptake="all0"):
    """{error case: row} for the model-based competitor: exact, ph1, ph2, z1, both1."""
    pre = "MD" if pkg == "B2A" else "FMD"
    out = {}
    for e in ("exact", "ph1", "ph2", "z1", "both1"):
        rs = job(f"{pre}_{pkg}_{kw}_{uptake}_{e}")
        if rs:
            out[e] = rs[0]
    return out


def reg_vw(net, kw, uptake="all0"):
    rs = job(f"RV_{net}_{kw}_{uptake}")
    return rs[0] if rs else None


def learning(net, kw, adopt=1.0, pf=1.0):
    """{(days, noise): row} from learn_accuracy.jsonl."""
    out = {}
    for r in _rows(RES / "learn_accuracy.jsonl"):
        if r["net"] == net and r["kw"] == kw and r["adopt"] == adopt and r["pf"] == pf:
            out[(r["days"], r["noise_v"])] = r
    return out


SNAME = {"B1B": "B1_reg", "B2B": "B2_reg", "B2A": "B2_l1t"}


def sentinel_sweep(pkg, kw, uptake="all"):
    """{K: row} of the sentinel-only design (no reports from other homes), 0.5 V margin, 2025."""
    out = {}
    for k in (3, 6, 9, 18, 27, 36, 70):
        rs = job(f"S_{SNAME[pkg]}_{kw}_{uptake}_K{k}")
        if rs:
            out[k] = rs[0]
    return out


def first_controller(pkg, kw, kind="half"):
    """The first TaoGrid controller (every home metered, a home curtailed only for its own voltage, conductors checked at
    the feeder head): rows of the three random draws."""
    out = []
    for s in (1, 2, 3):
        out += job(f"S_{SNAME[pkg]}_{kw}_{kind}{s}_K70")
    return out


def subminute(name):
    """Totals over the 60 days of one cloud-transient run, None if not computed."""
    p = LITE / f"{name}.jsonl"
    if not p.exists():
        return None
    st = json.loads(p.read_text(encoding="utf-8"))
    days = st["days"]
    if not days:
        return None
    t = {"days": len(days)}
    for k in next(iter(days.values())):
        vals = [d[k] for d in days.values()]
        if k in ("vmax", "max10", "tx_max", "tx10_max", "line_max", "line10_max"):
            t[k] = max(vals)
        elif k in ("vmin", "min10"):
            t[k] = min(vals)
        else:
            t[k] = sum(vals)
    return t


def acceptance():
    """Rows of the acceptance matrix at 433 V: {(network, kw, tier): row}."""
    out = {}
    for f in sorted(glob.glob(str(HERE / "acc433" / "results" / "acceptance_matrix_part_*.jsonl"))):
        for r in _rows(f):
            out[(r["network"], float(r["kw"]), str(r["tier"]))] = r
    return out


def opendss():
    p = RES / "opendss433"
    w = json.loads((p / "crosscheck_worst.json").read_text()) if (p / "crosscheck_worst.json").exists() else None
    c = json.loads((p / "crosscheck_controlled.json").read_text()) if (p / "crosscheck_controlled.json").exists() else []
    return w, c


def competitors_uneven(net, kw):
    """{scheme key: [rows over the three draws]} for PV on a random half of the homes (explore.py rows)."""
    keys = {"none0": ("plain", 0, 1.0, "none"), "reg0": ("plain", 0, 1.0, "reg"), "ldc0": ("plain", 0, 1.0, "ldc"),
            "tap1": ("tap", 1, 1.0, "none"), "tap2": ("tap", 2, 1.0, "none"),
            "vv0": ("vv", 0, 0.0, "none"), "vv1": ("vv", 1, 0.0, "none"),
            "vw0": ("vw", 0, 1.0, "vw"), "vw1": ("vw", 1, 1.0, "vw"), "vw2": ("vw", 2, 1.0, "vw"),
            "ldcvw": ("ldcvw", 0, 1.0, "ldc_vw")}
    out = {k: [] for k in keys}
    for s in (1, 2, 3):
        for k, (kind, tap, pf, ctrl) in keys.items():
            for r in job(f"C_{net}_{kw}_s{s}_{kind}"):
                if r["tap"] == tap and r["pf"] == pf and r["ctrl"] == ctrl and float(r["kw"]) == kw:
                    out[k].append(r)
    return out


def stage1_rows():
    """Every stage-1 row (explore.py, every home with PV), deduplicated, via summarise.load()."""
    import sys
    sys.path.insert(0, str(HERE))
    import summarise
    return summarise.load()


def price():
    return json.loads((RES / "price_fewer_meters.json").read_text(encoding="utf-8"))


def learn_real():
    """Commissioning with measured household loads (learn_real.py): {case: row}, and the closed-loop year runs with
    the learned tables {case: row} (LR_<case>)."""
    rows = {r["case"]: r for r in _rows(RES / "learn_real.jsonl")}
    loop = {}
    for c in rows:
        rs = job(f"LR_{c}")
        if rs:
            loop[c] = rs[0]
    return rows, loop


def subminute_final(key):
    """One-second cloud results with the final timing rule (key like 'B2A_16_all', SUBK_): the regulator from the
    present output, the limits for the 15-minute peak at that ratio, the inverters' Volt-Watt set to 251.5-254.5 V. Package
    A follows the target at once with a 1,000 W/m2 floor and the planned reactive set-points, Package B keeps the
    15-minute hold and a control limit of 249.5 V (SUBL_). Intermediate rules: SUBF_, SUBH_, SUBK_ (Volt-Watt 252-255 V)."""
    return subminute("SUBL_" + key)


def silent(pkg, case, uptake="all0"):
    """Year 2025, 16 kWp, with home devices that never report (lite.py --silent / --silentgrp), the final rule of
    Section 3.5: silent homes bounded by the reporting homes of their feeder phase with 2.5 V allowance (or, when the
    whole feeder phase is silent, by envelopes learned against the powers of all three phases of its feeder), every
    inverter with its own Volt-Watt, a silent home's inverter stopping its output, on every package (runs SIL..U_,
    lite.py --fallback 0.0001 --gballow 2.5 --envstop 2 --quietstuck 0, job files jobs_silu.txt and jobs_silua.txt).
    case: '20' (a random fifth of the devices) or 'G4' (feeder 2 phase B). Returns (row, reference)."""
    tag = "U"          # final rule (15 Nov 2026): every silent inverter stops, 2.5 V allowance, three-phase envelopes (SIL..U_)
    pre = "SIL20" if case == "20" else "SILG4"
    return one(f"{pre}{tag}_{pkg}_16_{uptake}"), one(f"FV1_{pkg}_16_{uptake}_L")
