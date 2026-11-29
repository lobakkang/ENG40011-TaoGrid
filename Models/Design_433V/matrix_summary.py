"""Test matrix (deck request, 16 November 2026): every scheme compared in the deck under the same conditions, the
single source for the deck. Reads the MX_* runs of matrix_sweep.py and, for TaoGrid, the final-design files
(hd_results.py), and Protection/results/PROT_matrix.json.

  python matrix_summary.py           writes results/lite/MATRIX_summary.json
  python matrix_summary.py --jobs    writes jobs_mxb.txt: years 2021-2024 and measured loads at each scheme's largest
                                     passing size of the nominal sweep (stage B)

Criterion everywhere: 0 h with any home above 252 V or below 216 V, 0 h with a conductor phase or the transformer above
rating, 2025 unless stated. Every cell has a status: ok (0 h), fail, not_applicable (with the reason) or not_run.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results" / "lite"
sys.path.insert(0, str(HERE.parent / "Protection"))
import hd_results as H  # noqa: E402

NETS = ("B1", "B2")
SCHEMES = {  # key: (label, who, reads records, keeps existing cable and fuse)
    "existing": ("Existing network, nothing done", "baseline", False, True),
    "tap1": ("Tap lowered 2.5 % at commissioning", "utility today", False, True),
    "tap2": ("Tap lowered 5 % at commissioning", "utility today", False, True),
    "vv": ("Inverter Volt-Var", "substitute", False, True),
    "tap1_vv": ("Tap -2.5 % + Volt-Var", "substitute", False, True),
    "vw": ("Inverter Volt-Watt", "substitute", False, True),
    "tap1_vw": ("Tap -2.5 % + Volt-Watt", "substitute", False, True),
    "tap2_vw": ("Tap -5 % + Volt-Watt", "substitute", False, True),
    "ldc": ("Series regulator, line-drop control", "competitor", False, True),
    "ldc_vw": ("Series regulator, line-drop control + Volt-Watt", "competitor", False, True),
    "reg": ("Series regulator set from home voltages", "competitor", False, True),
    "reg_vw": ("Series regulator set from home voltages + Volt-Watt", "competitor", False, True),
    "platform": ("Export-limit platform on a network model, no regulator (pf 0.9)", "competitor", True, True),
    "platform_reg": ("Export-limit platform on a network model, with regulator", "competitor", True, True),
    "reinforce": ("Conventional reinforcement", "utility", False, False),
    "taogrid_A": ("TaoGrid Package A (export limits, pf 0.9)", "TaoGrid", False, True),
    "taogrid_B": ("TaoGrid Package B (regulator + export limits)", "TaoGrid", False, True),
}
REINF_TEXT = {"B2": "1000 kVA (uk 5 %), a second LV ABC 3 x 185 + 120 mm2 Al circuit on every feeder (777 m), tap -5 %",
              "B1": "1000 kVA (uk 5 %), every feeder re-conductored with three LV ABC 3 x 185 + 120 mm2 Al circuits (4,200 m of circuit on the 1,400 m route), tap -5 %"}
UNEVEN = ("half1", "half2", "half3", "third1", "third2", "third3")
MVS = {"mv1025": 1.025, "mv105": 1.05, "mv95": 0.95}
PKG = {("B1", "taogrid_B"): "B1B", ("B2", "taogrid_B"): "B2B", ("B2", "taogrid_A"): "B2A"}
F = ("ok", "ov_community_h", "uv_community_h", "phase_overload_h", "transformer_overload_h", "vmax_V", "vmin_V",
     "pv_available_MWh", "pv_delivered_MWh", "curtailed_pct")


def rows(name):
    p = RES / f"{name}.jsonl"
    if not p.exists():
        return {}
    return {r["kw"]: r for r in (json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip())}


def brief(r):
    if r is None:
        return None
    d = {x: (round(r[x], 3) if isinstance(r.get(x), float) else r.get(x)) for x in F if x in r}
    d["ok"] = bool(r["ov_community_h"] == 0 and r["uv_community_h"] == 0 and r["phase_overload_h"] == 0 and r["transformer_overload_h"] == 0)
    if "ov_house_h_without_pv" in r:
        d["ov_house_h_without_pv"] = r["ov_house_h_without_pv"]
    return d


def sweep(name):
    """Largest passing size of a bisection sweep: the largest ok size below the smallest failing one."""
    s = rows(name)
    if not s:
        return {"status": "not_run"}
    ks = sorted(s)
    fail = [k for k in ks if not brief(s[k])["ok"]]
    ff = fail[0] if fail else None
    ok = [k for k in ks if brief(s[k])["ok"] and (ff is None or k < ff)]
    best = max(ok) if ok else None
    out = {"status": "ok" if best == 16.0 else ("fail" if best is None else "partial"), "largest_ok_kWp": best,
           "pv_delivered_MWh_at_largest": brief(s[best])["pv_delivered_MWh"] if best else None, "first_fail_kWp": ff,
           "at_first_fail": brief(s[ff]) if ff is not None else None, "sizes_run": ks, "source": f"results/lite/{name}.jsonl"}
    if best is None:
        out["reason"] = f"fails at the smallest size run ({ks[0]:g} kWp)"
    return out


def tg_row(net, scheme, cond):
    pkg = PKG[(net, scheme)]
    if cond == "nominal":
        return H.final(pkg, 16)
    if cond in UNEVEN:
        return H.final(pkg, 16, cond)
    if cond in ("mv95", "mv105"):
        return H.mv(pkg, 16).get(MVS[cond])
    if cond.startswith("year"):
        return H.five_years(pkg, 16).get(int(cond[4:]))
    s = rows(f"MX_{net}_{scheme}_{cond}")
    return s.get(16.0)


def taogrid_cell(net, scheme, cond):
    if scheme == "taogrid_A" and cond in ("mv1025", "mv105"):
        return {"status": "not_applicable", "reason": f"Package A is not offered: no-load voltage {250 * MVS[cond]:.1f} V above 252 V "
                                                    "without a regulator (T58 package rule, measured at commissioning)"}
    r = tg_row(net, scheme, cond)
    if r is None:
        return {"status": "not_run"}
    b = brief(r)
    return {"status": "ok" if b["ok"] else "fail", "largest_ok_kWp": 16.0 if b["ok"] else None, "kWp_run": 16.0,
            "pv_delivered_MWh_at_largest": b["pv_delivered_MWh"] if b["ok"] else None, "at_16kWp": b,
            "note": "TaoGrid is run at 16 kWp, the design size (also 8 and 12 kWp in T53/T58, 0 h)"}


def col1_size(net, scheme):
    if scheme.startswith("taogrid"):
        return 16.0
    return sweep(f"MX_{net}_{scheme}_nominal").get("largest_ok_kWp")


DIAG = ("Column 5 as built (one household per home scaled to the home's energy) multiplies appliance peaks by up to 12.85 "
        "(28 homes by more than 3), because RECON-SL households use about a third of the project's energy. On B1 this load set "
        "is outside the band with no PV at all: 44.5 h below 216 V (down to 194 V) and 29.75 h in which the voltage spread on one "
        "phase exceeds 252/216, so no regulator ratio per phase can hold every home. B1 Package B fails there at every size "
        "(21.5 h at 16 kWp, 22.0 h at 8, 22.5 h at 4): the lowest home is home 23 (feeder 1, phase c, peak 14.6 kW, scaled x3.2) "
        "at 81 of 86 steps, the homes above 252 V are phase c homes of feeders 2 and 3, mostly at night and dawn or dusk with no "
        "PV to cut. Protecting the upper limit first moves it to 26.25 h below 216 V. Clipping loads at the 63 A cutout leaves "
        "19.75 h. With the pooled variant (column 5b) the B1 network has no step outside the per-phase limit and Package B "
        "passes. Every scheme with one ratio per phase meets the same limit, copper does not (B1 reinforcement passes). "
        "Design_433V/diag_b1b_measured.py, results/lite/DIAG_B1B_*.json.")


def single(net, scheme, cond, kw):
    if scheme.startswith("taogrid"):
        return taogrid_cell(net, scheme, cond)
    if kw is None:
        return {"status": "not_applicable", "reason": "no size passes in the nominal 2025 sweep"}
    r = rows(f"MXB_{net}_{scheme}_{cond}").get(kw)
    if r is None:
        return {"status": "not_run", "kWp": kw}
    b = brief(r)
    return {"status": "ok" if b["ok"] else "fail", "kWp": kw, **b}


def reinforce_wrong(net):
    """Reinforcement planned from wrong records (reinf_wrong.py, RW_<net>_<case>)."""
    out = {"method": "the planner tries candidate designs in cost order (new circuit metres, then transformer rating, then tap) on its "
                     "network model and keeps the first with 0 h at 16 kWp; that design is then built on the true network and swept "
                     "down to its largest passing size. Cases: exact records, 9 % phase records wrong (seed 1), every existing cable "
                     "impedance 20 % low or 20 % high, and both. Transformer from its nameplate, new cable from its datasheet "
                     "(Design_433V/reinf_wrong.py)", "cases": {}}
    exact = None
    for case in ("exact", "ph1", "zm20", "zp20", "ph1_zm20", "ph1_zp20"):
        p = RES / f"RW_{net}_{case}.jsonl"
        if not p.exists():
            out["cases"][case] = {"status": "not_run"}
            continue
        r = json.loads(p.read_text(encoding="utf-8").splitlines()[-1])
        if case == "exact":
            exact = r["design"]
        same = exact is not None and all(r["design"][x] == exact[x] for x in ("tx_kVA", "cables", "tap"))
        out["cases"][case] = {"status": "ok" if r["true_largest_ok_kWp"] == 16.0 else "fail",
                              "design_on_records": r["design"], "same_as_exact_records": same if exact else None,
                              "on_true_network_16kWp": r["on_true_16kWp"], "true_largest_ok_kWp": r["true_largest_ok_kWp"],
                              "true_pv_delivered_MWh_at_largest": r["true_pv_delivered_MWh_at_largest"], "source": f"results/lite/{p.name}"}
    return out


def reinforce_reg(net):
    """Reinforcement designed for the 11 kV envelope -5 % to +5 % with local voltage control (reinf_reg.py, RR_<net>_<kind>)."""
    import prot_matrix as P
    out = {"label": "Conventional reinforcement designed for the whole 11 kV range (-5 %, nominal, +2.5 %, +5 %) with local voltage control",
           "who": "utility",
           "method": "Design_433V/reinf_reg.py: cheapest copper and transformer (cost order: new circuit metres, transformer rating, "
                     "offset tap) with no overload at 16 kWp, plus local voltage control with one line-drop setting Z (0-0.10 ohm) "
                     "fixed at commissioning, accepted when 16 kWp on every home has 0 h at 11 kV 0.95, 1.0, 1.025 and 1.05. No "
                     "remote data, no curtailment. Control every 15 min without deadband or delay (favourable to the scheme).",
           "variants": {}}
    for kind in ("oltc", "lvr"):
        p = RES / f"RR_{net}_{kind}.jsonl"
        if not p.exists():
            out["variants"][kind] = {"status": "not_run"}
            continue
        r = json.loads(p.read_text(encoding="utf-8").splitlines()[-1])
        mv = r["at_16kWp_by_11kV"]
        case = P.reinforced_case(net, r["tx_kVA"], r["cables"])
        m = P.margin(case, 16.0)
        best = {f: max(v.values(), key=lambda x: x["margin"]) for f, v in m.items()}
        fails = [f for f, v in best.items() if not v["clears_5s"]]
        lv_a = r["tx_kVA"] * 1000 / (3 ** 0.5 * 433)
        out["variants"][kind] = {
            "status": "ok" if all(v["ok"] for v in mv.values()) else "fail",
            "design": {"transformer": f"{r['tx_kVA']} kVA 11/0.433 kV" + (" with on-load tap changer" if kind == "oltc" else ""),
                       "control": r["control"], "ldc_z_ohm": r["ldc_z_ohm"], "cables": r["cables"],
                       "new_circuit_m": r["new_circuit_m"], "new_circuit_m_per_feeder": r["new_circuit_m_per_feeder"],
                       "regulator_rating": None if kind == "oltc" else f"at least the transformer LV current, {lv_a:,.0f} A per phase "
                                                                       "(product availability at this rating to be checked)"},
            "1_every_home_and_3_11kV": {"largest_ok_kWp_at_each_level": {lvl: (16.0 if v["ok"] else "fail at 16") for lvl, v in mv.items()},
                                        "at_16kWp": mv, "pv_delivered_MWh_nominal": r["pv_delivered_MWh_nominal"]},
            "2_uneven_16kWp": {u: {"status": "ok" if v["ok"] else "fail", **v} for u, v in r["uneven_16kWp"].items()},
            "7_protection": {"status": "ok" if not fails else "fail", "per_feeder_16kWp": m, "feeders_not_cleared_in_5s": fails,
                             "end_fault_min_A": {f: v["end_ik1_min_A"] for f, v in case["feeders"].items()},
                             "remedy": None if not fails else "feeder-head breakers with electronic trip set below the end fault",
                             "note": "an on-load tap changer does not change the fault loop; a series regulator adds about 1.6 milliohm (in every T62 loop)"},
            "source": f"results/lite/{p.name}"}
    return out


def protection(net, scheme, kw, prot):
    import prot_matrix as P
    if scheme.startswith("taogrid"):
        return {"status": "ok_with_condition", "source": "T62 (T10, T12, T42 repeated at 250 V no-load)",
                "device": "feeder relay and breaker (Package B design), not fuses",
                "text": "Relay settings clear every feeder-end fault on B1 and B2. On B2, Package B needs a short-time element on the "
                        "LV incomer (pickup 10 kA, 0.2 s) so that a bus fault clears within the regulator's 15 kA / 1 s rating"}
    if scheme == "reinforce":
        case = prot["cases"][f"{net}_reinforced"]
    else:
        case = prot["cases"][f"{net}_existing"]
    size = kw if kw is not None else 0.0
    m = P.margin(case, size)
    worst = {f: max(v.values(), key=lambda x: x["margin"]) for f, v in m.items()}      # best fuse option per feeder
    fails = [f for f, v in worst.items() if not v["clears_5s"]]
    return {"status": "ok" if not fails else "fail", "pv_kWp_for_blinding": size,
            "fuse_options": [x["label"] for x in case["fuses"]], "per_feeder": m,
            "feeders_not_cleared_in_5s": fails,
            "remedy": None if not fails else "feeder-head breaker with electronic trip set below the end fault (as the TaoGrid "
                                             "design), relay protection, or shorter feeders",
            "end_fault_min_A": {f: v["end_ik1_min_A"] for f, v in case["feeders"].items()}}


def build():
    prot = json.loads((HERE.parent / "Protection" / "results" / "PROT_matrix.json").read_text(encoding="utf-8"))
    out = {"title": "TaoGrid test matrix: every scheme under the same tests (deck single source)",
           "date": "2026-11-16",
           "criterion": "0 h with any home above 252 V or below 216 V, 0 h with a conductor phase or the transformer above rating",
           "columns": {
               "1_every_home": "every home on PV, 2025, nominal 11 kV: largest passing size (0.5 kWp grid, 0.5-16 kWp for schemes that do "
                               "not curtail, 4-16 kWp for schemes that curtail, by bisection) and the PV delivered there",
               "2_uneven": "PV on a random 50 % (half1-3) or 30 % (third1-3) of the homes, the T54 draws, 16 kWp per home with PV, and the "
                           "largest passing size if 16 kWp fails",
               "3_11kV": "11 kV supply +2.5 %, +5 %, -5 % all year, taps left where commissioning set them: largest passing size",
               "4_years": "2021-2025 at the scheme's largest passing size of column 1",
               "5_measured_loads": "2025 with measured household loads (RECON-SL, measured.py) at the scheme's column-1 size",
               "5b_measured_loads_pooled": "as column 5 with measured.py variant 'pooled': each home the sum of a few RECON-SL households "
                                           "(scale factors 0.06-1.0 instead of 0.13-12.85), loads clipped at the 63 A service cutout",
               "6_wrong_records": "9 % of phase records wrong (seed 1) and every impedance off by up to 20 % (seed 1): only schemes that read records",
               "7_protection": "feeder-end phase-earth fault cleared within 5 s by the feeder-head device the scheme would have (T62 method, "
                               "PV back-flow at the scheme's column-1 size)"},
           "measured_loads": json.loads((HERE / "inputs" / "measured_2025.json").read_text(encoding="utf-8")),
           "measured_loads_note": "70 RECON-SL households (no PV export, at least 180 complete days, mean import at least 0.1 kW), each "
                                  "scaled to its home's synthetic annual mean, days without data filled from the household's nearest measured "
                                  "day of the same weekday. Two measured homes peak at 21.6 and 23.9 kW, above the 16 mm2 service rating "
                                  "of B2 (91.8 A, about 22 kW): those hours count as phase overload in every B2 scheme, PV or not.",
           "measured_loads_pooled": json.loads((HERE / "inputs" / "measured_2025_pooled.json").read_text(encoding="utf-8")),
           "measured_loads_diagnosis": DIAG,
           "rows": {}}
    for net in NETS:
        for sk, (label, who, reads, keeps) in SCHEMES.items():
            cell = {"label": label if sk != "reinforce" else f"{label}: {REINF_TEXT[net]}", "who": who}
            if sk == "taogrid_A" and net == "B1":
                cell["not_applicable"] = "Package A is not offered on B1: the weak network needs the regulator (package rule)"
                out["rows"][f"{net}_{sk}"] = cell
                continue
            tg = sk.startswith("taogrid")
            c1 = taogrid_cell(net, sk, "nominal") if tg else sweep(f"MX_{net}_{sk}_nominal")
            kw = col1_size(net, sk)
            cell["1_every_home"] = c1
            cell["2_uneven"] = {u: (taogrid_cell(net, sk, u) if tg else sweep(f"MX_{net}_{sk}_{u}")) for u in UNEVEN}
            cell["3_11kV"] = {m: (taogrid_cell(net, sk, m) if tg else sweep(f"MX_{net}_{sk}_{m}")) for m in MVS}
            yrs = {y: single(net, sk, f"year{y}", kw) for y in (2021, 2022, 2023, 2024)}
            if kw is not None or tg:
                yrs[2025] = {"status": c1["status"] if tg else "ok", "kWp": kw,
                             "pv_delivered_MWh": c1.get("pv_delivered_MWh_at_largest")}
            mwh = [v.get("pv_delivered_MWh") or (v.get("at_16kWp") or {}).get("pv_delivered_MWh") for v in yrs.values()]
            mwh = [x for x in mwh if x is not None]
            cell["4_years"] = {"kWp": kw, "per_year": yrs, "years_ok": sum(v["status"] == "ok" for v in yrs.values()),
                               "pv_delivered_MWh_range": [min(mwh), max(mwh)] if mwh else None}
            cell["5_measured_loads"] = single(net, sk, "measured", kw)
            kp = 16.0 if tg else kw
            if kp is None:
                cell["5b_measured_loads_pooled"] = {"status": "not_applicable", "reason": "no size passes in the nominal 2025 sweep"}
            else:
                rp = rows(f"MXP_{net}_{sk}_measured_pooled").get(kp)
                cell["5b_measured_loads_pooled"] = ({"status": "not_run", "kWp": kp} if rp is None else
                                                    {"status": "ok" if brief(rp)["ok"] else "fail", "kWp": kp, **brief(rp)})
            if reads:
                cell["6_wrong_records"] = {"exact": c1, "ph1": sweep(f"MX_{net}_{sk}_ph1"), "z1": sweep(f"MX_{net}_{sk}_z1")}
            elif tg:
                cell["6_wrong_records"] = {"status": "not_applicable", "reason": "reads no records: learns the network from its own meters "
                                                                                 "(T56, measured loads T61)"}
            elif sk == "reinforce":
                cell["6_wrong_records"] = reinforce_wrong(net)
            else:
                cell["6_wrong_records"] = {"status": "not_applicable", "reason": "reads no network records"}
            cell["7_protection"] = protection(net, sk, kw, prot)
            out["rows"][f"{net}_{sk}"] = cell
    for net in NETS:
        out["rows"][f"{net}_reinforce_reg"] = reinforce_reg(net)
    (RES / "MATRIX_summary.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    for k, c in out["rows"].items():
        if "1_every_home" in c:
            print(k.ljust(18), "c1", c["1_every_home"].get("largest_ok_kWp"), c["1_every_home"].get("pv_delivered_MWh_at_largest"),
                  "| mv", {m: v.get("largest_ok_kWp", v["status"]) for m, v in c["3_11kV"].items()},
                  "| uneven", [v.get("largest_ok_kWp", v["status"]) for v in c["2_uneven"].values()],
                  "| prot", c["7_protection"]["status"])


def jobs():
    lines = []
    for net in NETS:
        for sk in SCHEMES:
            if sk.startswith("taogrid"):
                if (net, sk) in PKG and not rows(f"MX_{net}_{sk}_measured"):
                    lines.append(f"MX_{net}_{sk}_measured|matrix_sweep.py --net {net} --scheme {sk} --cond measured --kw 16")
                continue
            kw = col1_size(net, sk)
            if kw is None:
                continue
            for cond in ("measured", "year2021", "year2022", "year2023", "year2024"):
                if kw not in rows(f"MXB_{net}_{sk}_{cond}"):
                    lines.append(f"MXB_{net}_{sk}_{cond}|matrix_sweep.py --net {net} --scheme {sk} --cond {cond} --kw {kw:g}")
    (HERE / "jobs_mxb.txt").write_text("\n".join(lines) + "\n")
    print(len(lines), "jobs")


if __name__ == "__main__":
    jobs() if "--jobs" in sys.argv else build()
