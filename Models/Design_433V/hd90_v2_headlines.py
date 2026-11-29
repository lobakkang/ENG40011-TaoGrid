"""Headline results with the version-2 learned table AND the learned feeder-phase map (report request, 28 November 2026).

No new runs: the test-matrix cells results/lite/MX_<net>_taogrid_<pkg>2_<cond>.jsonl (matrix_sweep.py, scheme
taogrid_A2 / taogrid_B2 = lite.py --learnv 2: learn_s2.py table and map, the control uses the learned map, not the
network model; --design V --K 70 --margins 0 --fix 1 --rho 0 --headexact 1 --guard pred --learn 7 --noise 0.5) already
cover T58 (2021-2025, 16 kWp, every home) and the T54 draws (half and a third of the homes, draws 1-3, 2025).
This script only collects them.  Writes results/hd90/v2_headlines.json.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CASES = {"B2A": ("B2", "A2"), "B2B": ("B2", "B2"), "B1B": ("B1", "B2")}
F = ("kw", "ok", "ov_community_h", "uv_community_h", "phase_overload_h", "transformer_overload_h", "pv_available_MWh",
     "pv_delivered_MWh", "curtailed_pct", "learn_corr", "map_accuracy", "learnv")


def cell(net, pkg, cond):
    p = HERE / "results" / "lite" / f"MX_{net}_taogrid_{pkg}_{cond}.jsonl"
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    r = next(x for x in rows if x["kw"] == 16.0)
    assert r.get("learnv") == 2, p
    return {k: r.get(k) for k in F}


def main():
    out = {"note": __doc__.split("\n\n")[0].replace("\n", " "), "cases": {}}
    for name, (net, pkg) in CASES.items():
        years = {str(y): cell(net, pkg, "nominal" if y == 2025 else f"year{y}") for y in range(2021, 2026)}
        c = {"T58_years": years,
             "T58_summary": {"MWh_min": min(v["pv_delivered_MWh"] for v in years.values()),
                             "MWh_max": max(v["pv_delivered_MWh"] for v in years.values()),
                             "violation_h_max": max(v["ov_community_h"] + v["uv_community_h"] + v["phase_overload_h"] + v["transformer_overload_h"] for v in years.values())}}
        for share in ("half", "third"):
            d = {str(s): cell(net, pkg, f"{share}{s}") for s in (1, 2, 3)}
            c[f"T54_{share}"] = {"draws": d,
                                 "worst_draw_violation_h": max(v["ov_community_h"] + v["uv_community_h"] + v["phase_overload_h"] + v["transformer_overload_h"] for v in d.values()),
                                 "mean_MWh": round(sum(v["pv_delivered_MWh"] for v in d.values()) / 3, 1)}
        out["cases"][name] = c
    (HERE / "results" / "hd90" / "v2_headlines.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for k, c in out["cases"].items():
        print(k, c["T58_summary"], {s: (c[f"T54_{s}"]["worst_draw_violation_h"], c[f"T54_{s}"]["mean_MWh"]) for s in ("half", "third")})


if __name__ == "__main__":
    main()
