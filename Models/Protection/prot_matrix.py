"""Protection column of the test matrix (deck request, 16 November 2026): feeder-end fault clearing within 5 s with the
feeder-head fuse each scheme would have, by the T62 method (protection_study.py, PROT_U0=250: IEC 60909 approach, c_min
0.95, cables at 90 C, 100 MVA 11 kV source).

Networks and fuses (sized to the cable, In <= 0.906 Iz, IEC 60364-4-43 as protection_study.py):
  B1 existing         35 mm2 Cu, Iz 147.4 A                       -> 125 A gG
  B2 existing         LV ABC 3 x 185 + 120 mm2 Al, Iz 292.8 A      -> 250 A gG
  B2 reinforced       1000 kVA, two ABC circuits per feeder        -> 2 x 250 A (one per circuit) or 1 x 500 A
  B1 reinforced       1000 kVA, three ABC circuits per feeder      -> 3 x 250 A (one per circuit) or 1 x 630 A
                      (3 x 292.8 A x 0.906 = 796 A, so 630 A is the largest standard size below)
Identical paralleled circuits share the fault current equally, so each of N fuses sees 1/N of it.
Every scheme that keeps the existing cable keeps the existing fuse. Tap, Volt-Var, Volt-Watt and the export-limit
platform do not change the fault loop. A series regulator (LDC, home-voltage regulator, platform with regulator) adds
about 1.6 milliohm at the LV bus: protection_study.py includes it in every loop, so these figures are those of the
regulator schemes and at most 1 % low for the others (end loops are 0.2-0.7 ohm).
PV blinding: the back-flow of protection_study at 8 kWp is linear in the PV current (1.2 x rated), so the back-flow
at size P is P/8 times it, on the worst phase of each feeder. The matrix summary applies it at each scheme's size.
gG 5 s gates: IEC 60269 gates for 25, 80 and 250 A (Mersen TM-104), log-log, extrapolated above 250 A along the
80-250 A slope (prot_reinf.gate); confirm against IEC 60269-1 Table 3 before final use.

Writes results/PROT_matrix.json.  Usage: python prot_matrix.py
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
from prot_reinf import gate  # noqa: E402

PY = sys.executable
CASES = {  # name: (network, transformer kVA, circuits, conductor change, fuse options [(label, In, fuses sharing the fault)])
    "B1_existing": ("B1", None, None, None, [("125 A gG", 125, 1)]),
    "B2_existing": ("B2", None, None, None, [("250 A gG", 250, 1)]),
    "B2_reinforced": ("B2", 1000, [2, 2, 2], None, [("2 x 250 A gG, one per circuit", 250, 2), ("1 x 500 A gG on the pair", 500, 1)]),
    "B1_reinforced": ("B1", 1000, [3, 3, 3], "abc185", [("3 x 250 A gG, one per circuit", 250, 3), ("1 x 630 A gG on the three", 630, 1)]),
}


def main():
    import reinforce
    out = {"method": "protection_study.py with PROT_U0=250 (T62), fuses sized to the cable, 5 s criterion of IEC 60364-4-41",
           "gates_5s_A": {f"gG{n}": round(gate(n)[1]) for n in (125, 250, 500, 630)},
           "gates_note": "IEC 60269 gates 25/80/250 A (Mersen TM-104), log-log, extrapolated above 250 A; confirm against IEC 60269-1 Table 3",
           "regulator_note": "series regulator impedance (about 1.6 milliohm) included in every loop, as T62",
           "cases": {}}
    for name, (net, tx, cab, cond, fuses) in CASES.items():
        cfg = json.loads((M / "Baselines" / "networks" / f"{net}.json").read_text(encoding="utf-8"))
        if tx:
            reinforce.reinforce(cfg, tx, cab, cond)
        p = HERE / "results" / f"net_{name}.json"
        p.write_text(json.dumps(cfg), encoding="utf-8")
        tag = f"_{name}_433m"
        env = dict(os.environ, PROT_NETWORK=str(p), PROT_TAG=tag, PROT_U0="250")
        subprocess.run([PY, str(HERE / "protection_study.py")], env=env, check=True, capture_output=True)
        r = json.loads((HERE / "results" / f"protection_study{tag}.json").read_text(encoding="utf-8"))
        feeders = {}
        for f in ("1", "2", "3"):
            pv8 = {k: v for k, v in r["pv_effects"]["8kWp"].items() if k.startswith(f"F{f}")}
            feeders[f"F{f}"] = {"end_ik1_min_A": round(r["feeder_nodes"][f][-1]["ik1_min_A"], 1),
                                "phases": {k: {"source_fault_A": round(v["source_fault_A"], 1), "backflow_per_kWp_A": round(v["pv_backflow_A"] / 8, 3)}
                                           for k, v in pv8.items()}}
        out["cases"][name] = {"fuses": [{"label": l, "In_A": In, "share": k, "I5s_A": round(gate(In)[1])} for l, In, k in fuses],
                              "feeders": feeders, "cutout_63A_margin": round(r["check_cutout"]["margin"], 2),
                              "protection_study_file": f"results/protection_study{tag}.json"}
    (HERE / "results" / "PROT_matrix.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for n, c in out["cases"].items():
        print(n, {f: v["end_ik1_min_A"] for f, v in c["feeders"].items()}, [(x["label"], x["I5s_A"]) for x in c["fuses"]])


STD = (250, 315, 400, 500, 630, 800)


def fuses_for(n):
    """Fuse options for n paralleled ABC 185 circuits (Iz 292.8 A each, In <= 0.906 Iz)."""
    if n == 1:
        return [("250 A gG", 250, 1)]
    big = max(x for x in STD if x <= 0.906 * 292.8 * n)
    return [(f"{n} x 250 A gG, one per circuit", 250, n), (f"1 x {big} A gG on the {n} circuits", big, 1)]


def reinforced_case(net, tx, cab):
    """Protection case for any reinforcement design (fuses per feeder from its number of circuits), cached in results/."""
    import reinforce
    name = f"{net}_t{tx}_c{''.join(map(str, cab))}"
    tag = f"_{name}_433m"
    f = HERE / "results" / f"protection_study{tag}.json"
    if not f.exists():
        cfg = json.loads((M / "Baselines" / "networks" / f"{net}.json").read_text(encoding="utf-8"))
        reinforce.reinforce(cfg, tx, cab, "abc185" if net == "B1" else None)
        p = HERE / "results" / f"net_{name}.json"
        p.write_text(json.dumps(cfg), encoding="utf-8")
        env = dict(os.environ, PROT_NETWORK=str(p), PROT_TAG=tag, PROT_U0="250")
        subprocess.run([PY, str(HERE / "protection_study.py")], env=env, check=True, capture_output=True)
    r = json.loads(f.read_text(encoding="utf-8"))
    feeders = {}
    for i, fd in enumerate(("1", "2", "3")):
        pv8 = {k: v for k, v in r["pv_effects"]["8kWp"].items() if k.startswith(f"F{fd}")}
        feeders[f"F{fd}"] = {"end_ik1_min_A": round(r["feeder_nodes"][fd][-1]["ik1_min_A"], 1),
                             "fuses": [{"label": l, "In_A": In, "share": k, "I5s_A": round(gate(In)[1])} for l, In, k in fuses_for(cab[i])],
                             "phases": {k: {"source_fault_A": round(v["source_fault_A"], 1), "backflow_per_kWp_A": round(v["pv_backflow_A"] / 8, 3)}
                                        for k, v in pv8.items()}}
    return {"feeders": feeders, "protection_study_file": f"results/protection_study{tag}.json"}


def margin(case, kw):
    """Per feeder and fuse option: fault current per fuse with PV back-flow at kw per home, and margin to the 5 s gate."""
    res = {}
    for f, d in case["feeders"].items():
        seen = min(v["source_fault_A"] - kw * v["backflow_per_kWp_A"] for v in d["phases"].values())
        res[f] = {fu["label"]: {"per_fuse_A": round(seen / fu["share"]), "margin": round(seen / fu["share"] / fu["I5s_A"], 2),
                                "clears_5s": seen / fu["share"] >= fu["I5s_A"]} for fu in d.get("fuses", case.get("fuses"))}
    return res


if __name__ == "__main__":
    main()
