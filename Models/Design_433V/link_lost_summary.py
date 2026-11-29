"""Summary of link_lost.py (final link-loss fallback, 15 November 2026): the chosen setting over 2021-2025 on both
networks, the no-regulator reference, and the tuning grid on 2025. Writes results/lite/LL_summary.json, read by the
report (Sections 3.5 and 4.12, Tables 18 and 19) and the deck.

Usage: python link_lost_summary.py
"""
import glob
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results" / "lite"
Z, SPREAD = 0.12, 0.025


def main():
    rows = [json.loads(l) for f in sorted(glob.glob(str(RES / "LL_*.jsonl"))) for l in Path(f).read_text(encoding="utf-8").splitlines() if l.strip()]
    final = {f"{r['net']}_{r['year']}": r for r in rows
             if r["rule"] == "ldc" and abs(r["z"] - Z) < 1e-9 and r["spread"] == SPREAD and not r.get("kmax")}
    ref = {f"{r['net']}_{r['year']}": r for r in rows if r["rule"] == "none"}
    grid = [{x: r[x] for x in ("net", "z", "spread", "ov_h", "uv_h", "overload_h", "vmax_V", "vmin_V")} | {"kmax": r.get("kmax")}
            for r in rows if r["rule"] == "ldc" and r["year"] == 2025]
    for net in ("B1", "B2"):
        for y in range(2021, 2026):
            assert f"{net}_{y}" in final and f"{net}_{y}" in ref, (net, y)
    strip = lambda r: {x: r[x] for x in r if x != "bad_times"}
    out = {"z": Z, "spread": SPREAD, "step": 0.025, "range": 0.10,
           "final": {k: strip(v) for k, v in final.items()}, "reference_no_regulator": {k: strip(v) for k, v in ref.items()},
           "grid_2025": grid,
           "clock_out": sorted({c for v in final.values() for c in v["clock"]})}
    for net in ("B1", "B2"):
        f = [final[f"{net}_{y}"] for y in range(2021, 2026)]
        out[net] = {"ov_h": [min(r["ov_h"] for r in f), max(r["ov_h"] for r in f)],
                    "uv_h": max(r["uv_h"] for r in f), "overload_h": max(r["overload_h"] for r in f),
                    "vmax_V": max(r["vmax_V"] for r in f), "vmin_V": min(r["vmin_V"] for r in f),
                    "days": [min(r["steps_out"] for r in f), max(r["steps_out"] for r in f)],
                    "ref_ov_h": [min(ref[f"{net}_{y}"]["ov_h"] for y in range(2021, 2026)), max(ref[f"{net}_{y}"]["ov_h"] for y in range(2021, 2026))]}
    # an outage of d hours on every day, starting at hour h: worst year's hours outside the band (from the bad steps)
    out["outage_by_start_worst_h"] = {}
    for d in (4, 12):
        by = {}
        for h in range(24):
            worst = 0.0
            for r in final.values():
                mins = [int(t[11:13]) * 60 + int(t[14:16]) for t in r["bad_times"]]
                worst = max(worst, 0.25 * sum(1 for m in mins if (m - h * 60) % 1440 < d * 60))
            by[str(h)] = worst
        out["outage_by_start_worst_h"][f"{d}h"] = by
    (RES / "LL_summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("B1", "B2", "clock_out")}, indent=1))


if __name__ == "__main__":
    main()
