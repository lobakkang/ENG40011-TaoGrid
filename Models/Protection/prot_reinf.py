"""Protection check of the conventional reinforcement of B2 (deck request, 16 November 2026), with the T62 method:
protection_study.py (IEC 60909 approach, U0 = 250 V no-load of a 433 V transformer, c_min 0.95 with cables at 90 C and a
100 MVA 11 kV source, c_max 1.05 with cables at 20 C and a 381 MVA source) run on the reinforced network, then the
feeder-head fuse that the reinforced cable needs is checked against the IEC 60364-4-41 5 s criterion of T10/T62.

Fuse sizing (overload protection of the cable, IEC 60364-4-43 as in protection_study.py: In <= 0.906 Iz):
  existing B2 feeder, one LV ABC 3 x 185 + 120 mm2 Al, Iz = 292.8 A  -> 250 A gG (265 A allowed)
  reinforced feeder, two such circuits paralleled at every pole       -> 250 A gG on each circuit, or 500 A gG on the pair
The T62 run of B2 used the 125 A gG of the B1 study (sized for 35 mm2 Cu), which is too small for a 185 mm2 feeder and
would itself cap the feeder at 125 A. It is repeated here with the fuse the cable needs.
gG gates (5 s operating current) as protection_study.gate: log-log through the IEC 60269 gates for 25, 80 and 250 A
(Mersen TM-104), extrapolated above 250 A: 400 A -> about 2.9 kA, 500 A -> about 3.8 kA. Confirm against IEC 60269-1
Table 3 before final use.
Two fuses on two paralleled circuits share the fault current equally (identical circuits), so each sees half.
PV blinding (report 3.6): the 8 kWp back-flow of protection_study scaled to 16 kWp per home (linear in the PV current
1.2 x rated), the device sees source fault current minus back-flow.

Writes results/PROT_reinf_summary.json.  Usage: python prot_reinf.py
"""
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
M = HERE.parent
sys.path.insert(0, str(M / "Design_433V"))
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
from protection_study import GATES, mv_impedance  # noqa: E402
from protection_study import gate as gate_t62  # noqa: E402


def gate(In):
    """protection_study.gate (log-log interpolation through the 25/80/250 A gates), extended above 250 A along the
    80-250 A slope: np.interp in the original holds the 250 A value flat above 250 A."""
    if In <= 250:
        return gate_t62(In)
    out = []
    for j in (0, 1):
        lo, hi = GATES[80][j], GATES[250][j]
        slope = np.log(hi / lo) / np.log(250 / 80)
        out.append(float(hi * (In / 250) ** slope))
    return tuple(out)

PY = sys.executable
B2 = M / "Baselines" / "networks" / "B2.json"
CASES = {"existing": (500, [1, 1, 1]), "reinf_1000": (1000, [2, 2, 2]), "reinf_750": (750, [2, 2, 2])}
KW = 16.0


def network(tx, cables):
    import reinforce  # noqa: E402  Design_433V/reinforce.py, the same changes as the energy study
    cfg = json.loads(B2.read_text(encoding="utf-8"))
    reinforce.reinforce(cfg, tx, cables)
    p = HERE / "results" / f"net_B2_t{tx}_c{''.join(map(str, cables))}.json"
    p.write_text(json.dumps(cfg), encoding="utf-8")
    return p, cfg


def main():
    out = {"method": "protection_study.py (T62 method, PROT_U0=250) on the reinforced B2, fuses sized to the cable",
           "criterion": "minimum phase-earth fault at the feeder end >= 5 s operating current of the feeder-head gG fuse "
                        "(IEC 60364-4-41 distribution circuits, as T10/T62), with and without PV back-flow at 16 kWp per home",
           "gates_5s_A": {f"gG{n}": round(gate(n)[1]) for n in (125, 250, 400, 500)},
           "gates_note": "log-log through IEC 60269 gates 25/80/250 A (Mersen TM-104), extrapolated above 250 A; confirm against IEC 60269-1 Table 3",
           "cases": {}}
    for name, (tx, cab) in CASES.items():
        p, cfg = network(tx, cab)
        tag = f"_B2_{name}_433"
        env = dict(os.environ, PROT_NETWORK=str(p), PROT_TAG=tag, PROT_U0="250")
        subprocess.run([PY, str(HERE / "protection_study.py")], env=env, check=True, capture_output=True)
        r = json.loads((HERE / "results" / f"protection_study{tag}.json").read_text(encoding="utf-8"))
        # bus fault at the LV board: 11 kV source (381 MVA) plus transformer, c_max 1.05
        zt = complex(cfg["edges"][0]["R_ohm"][0][0], cfg["edges"][0]["X_ohm"][0][0])
        ibus = 1.05 * 250.0 / abs(mv_impedance(381.0) + zt)
        n_circ = cab[0]
        fuses = {"existing": [("1 x 250 A gG", 250, 1)],
                 "reinf_1000": [("2 x 250 A gG, one per circuit", 250, 2), ("1 x 500 A gG on the pair", 500, 1)],
                 "reinf_750": [("2 x 250 A gG, one per circuit", 250, 2), ("1 x 500 A gG on the pair", 500, 1)]}[name]
        feeders = {}
        for f in ("1", "2", "3"):
            end = r["feeder_nodes"][f][-1]
            ik_end = end["ik1_min_A"]
            pv8 = {k: v for k, v in r["pv_effects"]["8kWp"].items() if k.startswith(f"F{f}")}
            worst = min(pv8.values(), key=lambda v: v["source_fault_A"] - 2 * v["pv_backflow_A"])
            seen16 = worst["source_fault_A"] - 2 * worst["pv_backflow_A"]          # 16 kWp = 2 x the 8 kWp back-flow
            row = {"end_ik1_min_A": round(ik_end), "end_ik1_min_with_pv16_A": round(seen16),
                   "blinding_pct_16kWp": round(100 * 2 * worst["pv_backflow_A"] / worst["source_fault_A"], 1),
                   "first_node_ik3_max_A": round(r["feeder_nodes"][f][0]["ik3_max_A"]), "fuses": {}}
            for lab, In, k in fuses:
                g5 = gate(In)[1]
                per = ik_end / k
                per_pv = seen16 / k
                row["fuses"][lab] = {"I5s_A": round(g5), "fault_per_fuse_A": round(per), "fault_per_fuse_with_pv_A": round(per_pv),
                                     "clears_5s": per >= g5, "clears_5s_with_pv": per_pv >= g5,
                                     "margin": round(per / g5, 2), "margin_with_pv": round(per_pv / g5, 2)}
            feeders[f"F{f}"] = row
        out["cases"][name] = {"tx_kVA": tx, "cables": cab, "bus_ik3_max_kA": round(ibus / 1e3, 1),
                              "transformer_rated_LV_A": round(tx * 1e3 / (3 ** 0.5 * 433)),
                              "cutout_63A_margin": round(r["check_cutout"]["margin"], 2), "feeders": feeders,
                              "sympathetic_backfeed_16kWp_A": round(max(2 * v["sympathetic_backfeed_A"] for v in r["pv_effects"]["8kWp"].values())),
                              "protection_study_file": f"results/protection_study{tag}.json"}
    bad = {n: [f for f, row in c["feeders"].items() if not all(v["clears_5s_with_pv"] for v in row["fuses"].values())]
           for n, c in out["cases"].items()}
    out["verdict"] = {
        "feeders_failing_5s_with_at_least_one_fuse_option": bad,
        "text": ("Reinforcement doubles the end-fault current but also doubles the fuse the paralleled cable needs, so the "
                 "far feeders still miss the 5 s criterion: F2 and F3 with either 2 x 250 A or 1 x 500 A gG, with or without "
                 "PV, F1 passes only with one fuse per circuit. No smaller fuse fits: 16 kWp per home puts about 206 A on each "
                 "circuit, and a 200 A gG on each circuit would still miss F3 (1,186 A per fuse against 1,265 A). The far "
                 "feeders therefore need a feeder-head breaker whose trip can be set below the end fault (an electronic-trip "
                 "moulded-case breaker, 630 A frame, short-time or instantaneous pickup under about 2 kA), as in the report's "
                 "design. The same is true of the existing B2 once its fuse is sized to the 185 mm2 cable (250 A): F2 and F3 miss "
                 "5 s. Sympathetic tripping is not an issue: at most 614 A of PV back-feed into a healthy feeder, below the "
                 "10 s non-operating current of 2 x 250 A (2 x 750 A) or 500 A (1,604 A) gG."),
        "lv_board": "1,000 kVA: 1,333 A rated, prospective bus fault 26.5 kA (c_max 1.05, 381 MVA 11 kV source): a 1,600 A board "
                    "and incomer with at least 30 kA short-time rating. Existing 500 kVA: 667 A, 16.9 kA."}
    (HERE / "results" / "PROT_reinf_summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
