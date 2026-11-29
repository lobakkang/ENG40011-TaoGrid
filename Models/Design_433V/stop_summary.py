"""Summary of the silent-device test T64 under the final rule (15 November 2026): every silent home device stops its
inverter, silent homes are bounded from the reporting homes of their feeder phase with 2.5 V allowance, and a dark
feeder phase from envelopes learned against the powers of all three phases of its feeder (lite.py --fallback 0.0001
--gballow 2.5 --envstop 2 --quietstuck 0). Runs SIL20U_* (a random fifth silent) and SILG4U_* (feeder 2 phase B silent)
for Packages B1B, B2B and B2A, plus SILG4V_B1B half2 and half3 (two more draws of the hardest case). loss_pct is the
year's PV against the same case with every device reporting (FV1_*_L). Writes results/lite/STOP_summary.json.

--quietstuck 0 (a silent home above 252 V is left to its own Volt-Watt) is not stored in the run rows: it is set in the
job files jobs_silu.txt (Package B and the SILG4V draws) and jobs_silua.txt (Package A), checked by this script.

Usage: python stop_summary.py
"""
import glob
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = HERE / "results" / "lite"


def last(f):
    return [json.loads(l) for l in Path(f).read_text(encoding="utf-8").splitlines() if l.strip()][-1]


def main():
    files = sorted(glob.glob(str(R / "SIL20U_*.jsonl")) + glob.glob(str(R / "SILG4U_*.jsonl"))) + \
        [str(R / "SILG4V_B1B_16_half2.jsonl"), str(R / "SILG4V_B1B_16_half3.jsonl")]
    out = {"rule": {"inverter": "stops its output after 3 min of missed updates (any device, any cause)",
                    "silent_home_allowance_V": 2.5,
                    "dark_feeder_phase": "envelopes on the powers of all three phases of the feeder (lite.py --envstop 2)",
                    "regulator_link_lost": "line-drop control 0.12 ohm, steps 2.5 %, +/-10 %, phases at most one step apart"},
           "t64": {}}
    for jf in ("jobs_silu.txt", "jobs_silua.txt"):
        for line in (HERE / jf).read_text(encoding="utf-8").splitlines():
            if line.strip():
                assert "--quietstuck 0" in line, line[:40]
    for f in files:
        r, n = last(f), Path(f).stem
        assert r.get("silent_fallback") == 0.0001 and r.get("envstop") == 2 and r.get("gballow") in (2.5, 3.0), n
        pkg, up = n.split("_")[1], n.split("_")[-1]
        ref = last(R / f"FV1_{pkg}_16_{up}_L.jsonl")
        out["t64"][n] = {"ov_h": r["ov_community_h"], "uv_h": r["uv_community_h"],
                         "overload_h": r["phase_overload_h"] + r["transformer_overload_h"], "vmin_V": r["vmin_V"],
                         "vmax_V": r["vmax_V"], "MWh": r["pv_delivered_MWh"], "ref_MWh": ref["pv_delivered_MWh"],
                         "loss_pct": round(100 * (1 - r["pv_delivered_MWh"] / ref["pv_delivered_MWh"]), 1)}
    out["note"] = ("gballow is 3.0 in the SILG4 runs, where it is never used: the only silent homes form a dark feeder "
                   "phase, which is bounded by the envelopes. loss_pct is the total drop in the year's PV against the run "
                   "with every device reporting.")
    (R / "STOP_summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for k, v in out["t64"].items():
        print(k, v["ov_h"], v["uv_h"], v["overload_h"], v["loss_pct"])


if __name__ == "__main__":
    main()
