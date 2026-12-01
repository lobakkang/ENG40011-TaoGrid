# TaoGrid models (ENG40011)

TaoGrid is a coordination layer for a low-voltage feeder with high rooftop PV uptake. A voltage node at every home reports its voltage. A station controller (L2) learns the network's voltage response during a commissioning week and then sets an export limit for each inverter and the ratio of a three-phase series regulator, so that every home stays within 216-252 V and no cable or the transformer is overloaded. Nothing in operation needs a person in the field.

This repository holds the models and the results behind the final report. It covers the final design only:

- the strong 70-home network B2 at 433 V (11/0.433 kV transformer)
- Tier 1, the single product: voltage nodes, station relays and the series regulator (±10 %)
- Tier 2 (pillar storage) and Tier 3 (station storage and islanding) as options

The layout follows the project's working folders, so every script runs with the relative paths it was written with.

## Contents

| Folder | What it holds |
|---|---|
| `Models/Tier1_Validation/benchmark/steady/python/powerflow.py` | Three-phase four-wire power flow solver used by every study |
| `Models/Tier1_Validation/` | Year runner (`tier1_study.py`), island energy balance, pillar storage dispatch, harmonics study |
| `Models/Baselines/networks/` | Network files. `B2.json` and `B2_433.json` are the final network. `B1*.json` is the weak network, used only in comparison scripts |
| `Models/Design_433V/lite.py` | The final controller (`lite.control`) and the year-long closed loop |
| `Models/Design_433V/learn_s2.py` | Self-commissioning: learns the sensitivity table and the feeder-phase map from reported data only |
| `Models/Design_433V/hd90_*.py` | The tests on the final design (closed loop with variations, commissioning, Tier 2 and Tier 3, island, harmonics, 10 kWac clipping) |
| `Models/Design_433V/matrix_sweep.py`, `link_lost.py`, `subminute_lite.py` | Acceptance matrix, loss of the station link, cloud transients at 1 s |
| `Models/Design_433V/opendss_433.py`, `opendss_regulator.py` | Cross-check of the solver against OpenDSS, including a different regulator ratio on each phase |
| `Models/Demo/` | The prototype: a minute-by-minute digital twin (`twin.py`), commissioning probe, L2 controller, safety layer, and the prototype runs `hd90_proto_b1.py`, `hd90_proto_week.py`, `hd90_safety_final.py` |
| `Models/EMT/` | Averaged-model electromagnetic transient cases (tap step, regulator bypass, island formation and faults, resynchronisation, PV blinding) |
| `Models/Protection/` | Protection study and incomer grading on the 433 V network |
| `Models/Validation_OpenDSS/` | OpenDSS build of the networks |
| `Models/AI_Models/vest/` | Voltage estimator for silent homes and meter data validation, with the trained weights |
| `Models/Design_433V/results/` | Every result the report cites (see below) |
| `Models/Design_433V/jobs_hd90*.txt` | The exact command lines of the batch runs, one job per line (`name|command`), run by `jobq.py` |

## Results of the final design

Each JSON file starts with a `note` or `provenance` field that states the method, the settings and the script that wrote it.

| Result file (`Models/Design_433V/results/hd90/`) | Script | What it shows |
|---|---|---|
| `acceptance_final_B2B.json` | `matrix_sweep.py`, `hd90_tier2.py`, `hd90_tier3.py` | Acceptance matrix of Tier 1, Tier 1 + 2 and Tier 1 + 3, 4-16 kWp, 2025 |
| `closed_loop_causal_B2B.json` | `hd90_closed_loop.py --tables` | Year-long closed loop with the tables learned in the twin's commissioning week |
| `fs07_final_B2B.json`, `vuf_final_B2B.json` | `hd90_closed_loop.py` | Meter noise, a delayed set-point, and voltage unbalance at every home |
| `proto_week_B2B_safe.json`, `prototype_B2B_safe.json` | `Demo/hd90_proto_week.py`, `Demo/hd90_proto_b1.py` | Commissioning week and learned days on the prototype's twin, minute by minute |
| `safety_final.json` | `Demo/hd90_safety_final.py` | Rule-by-rule safety tests and closed-loop days with silent devices and a lost link |
| `subminute_tier1.json` | `subminute_lite.py` | Cloud transients at 1 s |
| `tier2_final.json`, `tier3_use_final_B2B.json` | `hd90_tier2.py`, `hd90_tier3.py` | Storage options on the final controller |
| `island_final_B2B.json` | `hd90_island.py` | Island endurance and island fault current at 433 V |
| `emt_final_B2B.json` | `EMT/hd90_emt.py` | EMT cases at 8 and 16 kWp, and 30 s regulator bypass |
| `harmonics16.json`, `cap10kwac.json` | `hd90_harmonics16.py`, `hd90_cap10.py` | Harmonics at 16 kWp, inverters clipped at 10 kWac |
| `tap8kwp_tier1.json` | `hd90_tap8.py`, `matrix_sweep.py` | Tier 1 against a hand-lowered transformer tap at 8 kWp |
| `vest_final_B2B.json`, `metercheck_final_B2B.json` | `AI_Models/vest/gen_data_final.py`, `train_vest.py`, `anomaly_detection.py` | Voltage estimator and meter checks trained on final-design data |

Other files in that folder (`*_B1*`, `packageA_*`, `pkgA_*`, `proto_week.json`, `proto_week_remedy.json`, `causal_probing*.json`) are the comparison runs that led to dropping the weak network and Package A. They are kept because the report cites them as such. `results/lite/*_summary.json`, `results/LEARN_v2_summary.json`, `results/opendss433/` and `Protection/results/` hold the earlier summary results that the report still cites.

## Data

| Data | Where | Included | Licence |
|---|---|---|---|
| Five years of 15-minute loads and PV for 70 homes, `hybrid_2021_15min.npz` to `hybrid_2025_15min.npz` (5 x 54 MB) | `Models/Tier1_Validation/inputs/` | As assets of the release [`inputs-v1`](https://github.com/lobakkang/ENG40011-TaoGrid/releases/tag/inputs-v1), not in the git history | Loads derived from RECON-SL, CC BY 4.0. Weather and PV from NASA POWER. See `THIRD_PARTY_NOTICES.md` |
| NLR (formerly NREL) Oahu Solar Measurement Grid, 1-s GHI, `201011.zip` and `201104.zip` (100 MB) | `Research/Public_Data_Oahu_1s/raw/` | No. Download from the NLR Measurement and Instrumentation Data Center (Oahu Solar Measurement Grid) | NLR terms |

SHA-256 of the input files:

```
b80b5f7c76f36796b1517cee4660671a1b140f1c6877b1e5bfaf10509d743144  hybrid_2021_15min.npz
5ca6bccb3bbc228eb52a842ad3e58f69dd3fcab135a2eb71ee166d69982bb55f  hybrid_2022_15min.npz
4eb1b4d3cb5b8e3c87fceddfb8aa69168437a296d979156e32e1d095e369628a  hybrid_2023_15min.npz
de408e44e47afc2473fdbd5958e0694824745216e339346d4ababeea03abef0c  hybrid_2024_15min.npz
8f8afd810c8dcf5b41cadfcce5cfe09cddb3321c42f8662865a2667e3b915aee  hybrid_2025_15min.npz
cc854caa52490445d0c0cda638edb76a4b17f0b1d501051d6114cbae71d1a5af  201011.zip
5d4204b745026b8690a49f3e7578280b4e4f736f6b47337358ffc507b0bf6909  201104.zip
```

To fetch the inputs with the GitHub CLI, run this from the top of the repository:

```
gh release download inputs-v1 -R lobakkang/ENG40011-TaoGrid -D Models/Tier1_Validation/inputs
```

Only `subminute_lite.py` needs the Oahu files.

## Running

Python 3.12 with the packages in `requirements.txt`. PyTorch is needed only for the voltage estimator and for the twin's silent-home estimate. The OpenDSS cross-check needs Windows with OpenDSS registered as a COM server (`pywin32`).

Quick checks (seconds to two minutes each). Each script rewrites its own result file, so after running them `git status` should show no change:

```
cd Models/Design_433V
python hd90_island.py
python hd90_tap8.py
python hd90_v2_headlines.py
cd ../Protection
python incomer_check.py
cd ../Demo
python hd90_safety_final.py
```

The year-long closed loop of the final controller, 2025, 16 kWp on every home (under a minute). Every field of `year.json` except `runtime_s` should equal the row `base_all` of `results/hd90/vuf_final_B2B.json`:

```
cd Models/Design_433V
python hd90_closed_loop.py --out year.json
```

Full runs take from minutes to hours each. The command lines are in `Models/Design_433V/jobs_hd90*.txt`. Run one line directly from `Models/Design_433V` (add `--out name.jsonl`), or run a whole list N jobs at a time with `python jobq.py jobs_hd90r17.txt N`. Each job writes `results/lite/<name>.jsonl` with its log, and the `hd90_*.py` summary scripts combine those rows into the files in `results/hd90/`.

## Not included

- The Oahu 1-s data (see Data) and the raw public datasets used to train the earlier AI models
- Generated training data for the voltage estimator (`AI_Models/vest/data_B2final`, rebuilt by `gen_data_final.py`)
- Per-run files of the earlier design rounds, earlier controller versions, the Simulink and Simscape models, the report and the cost workbooks

## Licence

Code: MIT (see `LICENSE`). Result files: CC BY 4.0. Third-party data keep their own terms (see `THIRD_PARTY_NOTICES.md`).
