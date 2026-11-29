"""Stage-1 summary of the 433 V design exploration: merges every result file and writes results/stage1_summary.md.

Reads results/explore_*.jsonl, results/r3_*.jsonl, results/laptop/*.jsonl, results/fin/*.jsonl and results/cmp/*.jsonl (the test file is
skipped). Rows are deduplicated on (net, phase, tap, pf, ctrl, kw, year, mv), the first copy kept.

Tables:
  1  hosting without curtailment: the largest swept size at which that size and every smaller swept size has no
     violation, with the limit that binds at the next size (OV above 252 V, UV below 216 V, cable, transformer)
  2  controlled cases (export limits alone or with a regulator), 2025, nominal 11 kV: delivered PV and curtailment
  3  five years 2021-2025 for the finalists
  4  11 kV +/-5 % sensitivity, 2025
"""
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
FILES = sorted(RES.glob("explore_*.jsonl")) + sorted(RES.glob("r3_*.jsonl")) + sorted((RES / "laptop").glob("*.jsonl")) \
    + sorted((RES / "fin").glob("*.jsonl")) + sorted((RES / "cmp").glob("*.jsonl"))
CTRL_NAME = {"none": "existing", "reg": "regulator per phase", "oltc": "ganged OLTC", "ldc": "LDC regulator", "vw": "Volt-Watt alone",
             "ldc_vw": "LDC regulator + Volt-Watt",
             "l1t": "export limits (L1t)", "reg_l1t": "regulator per phase + L1t", "oltc_l1t": "ganged OLTC + L1t"}


def pf_name(pf):
    return "Volt-Var" if pf == 0.0 else f"pf {pf:.2f}"


def load():
    rows, seen = [], set()
    for f in FILES:
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            r["kw"] = float(r["kw"])
            r["mv"] = float(r.get("mv", 1.0))
            k = (r["net"], r["phase"], r["tap"], r["pf"], r["ctrl"], r["kw"], r["year"], r["mv"])
            if k in seen:
                continue
            seen.add(k)
            rows.append(r)
    return rows


def binding(r):
    out = []
    if r["ov_community_h"] > 0:
        out.append(f"OV {r['ov_community_h']:g} h")
    if r["uv_community_h"] > 0:
        out.append(f"UV {r['uv_community_h']:g} h")
    if r["phase_overload_h"] > 0:
        out.append(f"cable {r['phase_overload_h']:g} h")
    if r["transformer_overload_h"] > 0:
        out.append(f"transformer {r['transformer_overload_h']:g} h")
    return ", ".join(out) or "none"


def hosting_table(rows, years=(2025,), mvs=(1.0,)):
    groups = defaultdict(list)
    for r in rows:
        if r["ctrl"] in ("none", "reg", "oltc", "ldc") and r["year"] in years and r["mv"] in mvs:
            groups[(r["net"], r["tap"], r["pf"], r["ctrl"], r["mv"], r["year"])].append(r)
    lines = ["| Net | Tap | Source V | Inverter | Control | 11 kV | Year | Hosting kWp | Sizes swept | Next size fails on |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for g in sorted(groups):
        rs = sorted(groups[g], key=lambda r: r["kw"])
        host, nxt = 0.0, None
        for r in rs:
            if not r["ok"]:
                nxt = r
                break
            host = r["kw"]
        net, tap, pf, ctrl, mv, year = g
        fail = f"{nxt['kw']:g} kWp: {binding(nxt)}" if nxt else "no failure in sweep"
        lines.append(f"| {net} | {tap} | {rs[0]['source_V']:.1f} | {pf_name(pf)} | {CTRL_NAME[ctrl]} | {mv:.2f} | {year} | "
                     f"{host:g} | {rs[0]['kw']:g}-{rs[-1]['kw']:g} | {fail} |")
    return lines


def control_table(rows, year=2025, mv=1.0):
    groups = defaultdict(dict)
    for r in rows:
        if r["ctrl"] in ("l1t", "reg_l1t", "oltc_l1t", "vw", "ldc_vw") and r["year"] == year and r["mv"] == mv:
            groups[(r["net"], r["kw"])][(r["tap"], r["pf"], r["ctrl"])] = r
    lines = ["| Net | kWp | Tap | Inverter | Control | Delivered MWh | Curtailed % | Violations |", "|---|---|---|---|---|---|---|---|"]
    for net, kw in sorted(groups):
        for opt in sorted(groups[(net, kw)], key=lambda o: (o[2], o[0], -o[1] if o[1] else -2)):
            r = groups[(net, kw)][opt]
            lines.append(f"| {net} | {kw:g} | {opt[0]} | {pf_name(opt[1])} | {CTRL_NAME[opt[2]]} | {r['pv_delivered_MWh']:.1f} | "
                         f"{r['curtailed_pct']:.2f} | {binding(r)} |")
    return lines


def five_year_table(rows):
    fin_keys = {(r["net"], r["tap"], r["pf"], r["ctrl"], r["kw"]) for r in rows if r["year"] != 2025 and r["mv"] == 1.0}
    by = defaultdict(dict)
    for r in rows:
        k = (r["net"], r["tap"], r["pf"], r["ctrl"], r["kw"])
        if k in fin_keys and r["mv"] == 1.0:
            by[k][r["year"]] = r
    years = [2021, 2022, 2023, 2024, 2025]
    lines = ["| Net | Tap | Inverter | Control | kWp | " + " | ".join(str(y) for y in years) + " |",
             "|---|---|---|---|---|" + "---|" * len(years)]
    for k in sorted(by):
        cells = []
        for y in years:
            r = by[k].get(y)
            if r is None:
                cells.append("-")
            elif r["ctrl"] in ("none", "reg", "oltc", "ldc"):
                cells.append("ok" if r["ok"] else binding(r))
            else:
                cells.append(f"{r['pv_delivered_MWh']:.0f} MWh, {r['curtailed_pct']:.1f} %" + ("" if r["ok"] else f" ({binding(r)})"))
        lines.append(f"| {k[0]} | {k[1]} | {pf_name(k[2])} | {CTRL_NAME[k[3]]} | {k[4]:g} | " + " | ".join(cells) + " |")
    return lines


def mv_table(rows):
    mv_keys = {(r["net"], r["phase"], r["tap"], r["pf"], r["ctrl"], r["kw"]) for r in rows if r["mv"] != 1.0}
    by = defaultdict(dict)
    for r in rows:
        k = (r["net"], r["phase"], r["tap"], r["pf"], r["ctrl"], r["kw"])
        if k in mv_keys and r["year"] == 2025:
            by[k][r["mv"]] = r
    lines = ["| Net | Tap | Inverter | Control | kWp | 11 kV -5 % | nominal | 11 kV +5 % |", "|---|---|---|---|---|---|---|---|"]
    for k in sorted(by):
        cells = []
        for mv in (0.95, 1.0, 1.05):
            r = by[k].get(mv)
            if r is None:
                cells.append("-")
            elif r["ctrl"] in ("none", "reg", "oltc", "ldc"):
                cells.append(f"{r['source_V']:.1f} V: " + ("ok" if r["ok"] else binding(r)))
            else:
                cells.append(f"{r['source_V']:.1f} V: {r['pv_delivered_MWh']:.0f} MWh, {r['curtailed_pct']:.1f} %"
                             + ("" if r["ok"] else f" ({binding(r)})"))
        lines.append(f"| {k[0]} | {k[2]} | {pf_name(k[3])} | {CTRL_NAME[k[4]]} | {k[5]:g} | " + " | ".join(cells) + " |")
    return lines


def main():
    rows = load()
    out = ["# Stage-1 design exploration on the 433 V baselines", "",
           f"{len(rows)} unique cases from {len(FILES)} result files. Source 433 V line at tap 0, 422.4 V at tap 1, "
           "412.4 V at tap 2. Band 216-252 V. Thermal caps 98 % of rating.", "",
           "## 1. Hosting without curtailment, 2025, nominal 11 kV", ""] + hosting_table(rows) + \
          ["", "## 2. Controlled cases, 2025, nominal 11 kV", ""] + control_table(rows) + \
          ["", "## 3. Five years 2021-2025", ""] + five_year_table(rows) + \
          ["", "## 4. 11 kV +/-5 % sensitivity, 2025", ""] + mv_table(rows) + [""]
    (RES / "stage1_summary.md").write_text("\n".join(out), encoding="utf-8")
    print(f"{len(rows)} rows -> {RES / 'stage1_summary.md'}")


if __name__ == "__main__":
    main()
