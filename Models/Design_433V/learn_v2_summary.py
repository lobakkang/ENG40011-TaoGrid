"""Self-commissioning version 2 (learn_s2.py, 18 November 2026) against version 1 (learn_s.py, T56), in one file.

  accuracy      results/learn_accuracy_v2.jsonl (variant all) against results/learn_accuracy.jsonl (T56)
  stress        results/learn_real2.jsonl against results/learn_real.jsonl (measured loads, 1 V, 10 % not following)
  closed_loop   results/lite/MX_<net>_taogrid_<pkg>2_<cond>.jsonl (table AND map learned, the control uses the learned
                map) against the version 1 rows of results/lite/MATRIX_summary.json and MX/MXP files
Writes results/LEARN_v2_summary.json.  Usage: python learn_v2_summary.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = HERE / "results"
L = R / "lite"


def jl(p):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


def pkg(r):
    return "A" if r["kc"] == 1.0 else "B"


def curve():
    """Closed loop with tables (and maps) learned over 2, 3, 7, 14, 28 days, and with the true table (LC_<case>_*.jsonl,
    deck request 18 November 2026; commissioning stays 7 days in every claim, this is the curve only)."""
    out = {"note": ("2025, 16 kWp on every home, nominal 11 kV, 0.5 V reading noise, the TaoGrid matrix settings. "
                    "share_of_true_pct = PV delivered with the learned table and map over PV delivered with the true table "
                    "and the model map. 2 days is the least that learns the map.")}
    for c in ("B1B", "B2B", "B2A"):
        t = jl(L / f"LC_{c}_true.jsonl")
        if not t:
            continue
        t = t[-1]
        row = {"true": {"ok": t["ok"], "pv_delivered_MWh": round(t["pv_delivered_MWh"], 1)}}
        for d in (2, 3, 7, 14, 28):
            r = jl(L / f"LC_{c}_{d}d.jsonl")
            if r:
                r = r[-1]
                row[f"{d}d"] = {"ok": r["ok"], "ov_community_h": r["ov_community_h"], "uv_community_h": r["uv_community_h"],
                                "phase_overload_h": r["phase_overload_h"], "transformer_overload_h": r["transformer_overload_h"],
                                "pv_delivered_MWh": round(r["pv_delivered_MWh"], 1),
                                "share_of_true_pct": round(100 * r["pv_delivered_MWh"] / t["pv_delivered_MWh"], 1),
                                "learn_corr": r.get("learn_corr"), "map_accuracy": round(r.get("map_accuracy", 1.0), 3)}
        out[c] = row
    return out


def main():
    old = {(r["net"], r["kw"], r["adopt"], pkg(r), r["days"], r["noise_v"]): r for r in jl(R / "learn_accuracy.jsonl")}
    acc = []
    for r in jl(R / "learn_accuracy_v2.jsonl"):
        if r["learn_variant"] != "all":
            continue
        k = (r["net"], r["kw"], r["adopt"], pkg(r), r["days"], r["noise_v"])
        acc.append({"net": r["net"], "package": pkg(r), "kw": r["kw"], "adopt": r["adopt"], "days": r["days"], "noise_v": r["noise_v"],
                    "corr_v1": old[k]["corr"], "corr_v2": r["corr"], "rel_rms_used_v1": old[k]["rel_rms_used"],
                    "rel_rms_used_v2": r["rel_rms_used"], "map_accuracy": round(r["map_accuracy"], 3),
                    "probe_base_v1": old[k]["base"], "probe_base_v2": r["learn_base"], "in_band_v2": r["learn_in_band"]})
    old_s = {r["case"]: r for r in jl(R / "learn_real.jsonl")}
    stress = [{"case": r["case"], "corr_v1": old_s[r["case"]]["corr"], "corr_v2": r["corr"], "map_accuracy": round(r["map_accuracy"], 3),
               "map_wrong_homes": r["map_wrong_homes"], "not_following": r["deaf_homes"], "not_following_detected": r["not_following_detected"],
               "in_band_v1": old_s[r["case"]]["in_band"], "in_band_v2": r["learn_in_band"]} for r in jl(R / "learn_real2.jsonl")]
    mx = json.loads((L / "MATRIX_summary.json").read_text(encoding="utf-8"))["rows"]
    loop = {}
    for f in sorted(L.glob("MX_*_taogrid_?2_*.jsonl")):
        if f.name.endswith(".raw.jsonl"):
            continue
        net, scheme = f.stem.split("_")[1], "_".join(f.stem.split("_")[2:4])
        cond = f.stem.split(scheme + "_")[1]
        r = max(jl(f), key=lambda x: x["kw"])
        v1 = None
        s1 = scheme[:-1]
        if cond == "nominal":
            v1 = mx[f"{net}_{s1}"]["1_every_home"].get("pv_delivered_MWh_at_largest")
        else:
            for col in mx[f"{net}_{s1}"].values():
                if isinstance(col, dict) and isinstance(col.get(cond), dict):
                    v1 = col[cond].get("pv_delivered_MWh_at_largest")
        for pre in ("MX", "MXP"):
            p = L / f"{pre}_{net}_{s1}_{cond}.jsonl"
            if v1 is None and p.exists():
                v1 = round(max(jl(p), key=lambda x: x["kw"])["pv_delivered_MWh"], 3)
                v1_ok = max(jl(p), key=lambda x: x["kw"])["ok"]
                loop.setdefault("_v1_from_files", []).append(p.name)
        loop[f"{net}_{scheme}_{cond}"] = {
            "kw": r["kw"], "ok": r["ok"], "ov_community_h": r["ov_community_h"], "uv_community_h": r["uv_community_h"],
            "phase_overload_h": r["phase_overload_h"], "transformer_overload_h": r["transformer_overload_h"],
            "pv_delivered_MWh": round(r["pv_delivered_MWh"], 1), "pv_delivered_MWh_v1": round(v1, 1) if v1 else None,
            "learn_corr": r.get("learn_corr"), "map_accuracy": round(r.get("map_accuracy", 1.0), 3)}
    out = {"title": "Self-commissioning version 2 against version 1", "date": "2026-11-18",
           "method": ("learn_s2.py variant all: (1) the feeder-phase map is learned from the station powers (inverters, energy "
                      "balance) and, for homes without a probing inverter, from the station power that pulls their voltage down "
                      "most; (2) generalised least squares for the differenced voltage readings; (3) inverters on other feeders "
                      "through the station power of their feeder phase (about 35 unknowns per home instead of 80); (4) probing "
                      "amplitude per feeder after two days of whole-network probing; (5) on-state up to the full output where the "
                      "216-252 V band allows (version 1: at most 60 %); (6) inverters that do not follow the probing commands are "
                      "detected from the controller's own commands and readings. Same reading errors as version 1 (0.5 V default, "
                      "1 % on inverter power, station powers exact)."),
           "metric": "corr = correlation of every entry of the learned table with the table from the plant (lite.sensitivity), as T56",
           "accuracy": acc, "stress_7_days": stress, "closed_loop_16kWp_2025": loop,
           "learning_curve": curve(), "commission_week": json.loads((R / "commission_week.json").read_text(encoding="utf-8"))
           if (R / "commission_week.json").exists() else None,
           "not_applicable": "Package A at 11 kV +2.5 % and +5 %: above 252 V with no PV, so no probing step is in band (version 1 matrix: not applicable as well)",
           "limits": ["one day of probing is not enough to learn the map (47 daylight steps for 70 inverters), two days are",
                      "B2 Package A with measured loads: some commissioning steps above 252 V even with no probing (252.27-252.38 V), "
                      "the same as version 1",
                      "B1 Package B with measured loads: 21.5 h above 252 V in the year, the same as version 1 (not a learning effect)"]}
    (R / "LEARN_v2_summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(len(acc), "accuracy rows,", len(stress), "stress rows,", len([k for k in loop if not k.startswith("_")]), "closed-loop rows")


if __name__ == "__main__":
    main()
