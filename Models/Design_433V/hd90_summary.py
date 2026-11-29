"""Collects the hd90 laptop runs (results/lite/HD90_*.jsonl, copied back) into results/hd90/:
  causal_probing.json  rows of hd90_causal_probing.py, all cases (the oracle values of commission_week.json alongside)
  tier2_final.json     hd90_tier2.py rows
  cap10kwac.json       hd90_cap10.py rows at 16 kWp clipped at 10 kWac, and lite.py at 8 kWp unclipped
harmonics16.json is written by hd90_harmonics16.py directly.  Usage: python hd90_summary.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
LITE = HERE / "results" / "lite"
OUT = HERE / "results" / "hd90"
KEEP = ("ok", "ov_community_h", "uv_community_h", "phase_overload_h", "transformer_overload_h", "vmax_V", "vmin_V",
        "pv_available_MWh", "pv_delivered_MWh", "curtailed_pct", "learn_corr", "map_accuracy")


def rows(pattern):
    out = {}
    for f in sorted(LITE.glob(pattern)):
        text = f.read_text(encoding="utf-8").strip()
        if not text:
            continue
        out[f.stem.replace("HD90_", "")] = text
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cw = json.loads((HERE / "results" / "commission_week.json").read_text(encoding="utf-8"))["cases"]
    cp = []
    for name, text in rows("HD90_CP_*.jsonl").items():
        cp += json.loads(text)["rows"]
    cp.sort(key=lambda r: (r["case"], r["hist"], r["margin_V"], r["noise_V"], r["days"]))
    (OUT / "causal_probing.json").write_text(json.dumps({
        "note": "Causal probing (hd90_causal_probing.py): share of each 15-min interval chosen from the readings of the "
                "previous interval only, margin m below 252 V and above 216 V, hist = number of past daylight intervals "
                "of the day used for the load part (1 = the previous interval only). Minutes outside 216-252 V are true "
                "voltages during daylight probing. corr = correlation of the learned with the true table.",
        "oracle_commission_week_7d_0p5V": {k: {x: v[x] for x in ("probing_pv_delivered_MWh", "probing_vmax_V", "probing_vmin_V",
                                                                  "probing_mean_base", "learn_corr", "pv_available_MWh")} for k, v in cw.items()},
        "rows": cp}, indent=1), encoding="utf-8")
    t2 = [json.loads(t) for t in rows("HD90_T2_*.jsonl").values()]
    (OUT / "tier2_final.json").write_text(json.dumps({
        "note": "Tier 2 pillar storage (3 x P kW / C kWh, tap 9, pillar_study.dispatch) on the final controller "
                "(learned table and map, matrix_sweep TAOGRID settings), 2025, 16 kWp (hd90_tier2.py).", "rows": t2}, indent=1), encoding="utf-8")
    cap = {}
    for name, text in {**rows("HD90_CAP10_*.jsonl"), **rows("HD90_KW8_*.jsonl")}.items():
        r = json.loads(text.splitlines()[-1])
        cap[name] = {x: r.get(x) for x in KEEP + ("kw", "adopt", "seed", "ctrl", "pf")}
    (OUT / "cap10kwac.json").write_text(json.dumps({
        "note": "CAP10_*: every inverter clipped at 10 kWac with 16 kWp DC (hd90_cap10.py), KW8_*: 8 kWp unclipped, "
                "final design (lite.py, matrix_sweep TAOGRID settings), 2025, nominal 11 kV.", "rows": cap}, indent=1), encoding="utf-8")
    print("written", [p.name for p in OUT.glob("*.json")])


if __name__ == "__main__":
    main()
