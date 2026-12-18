# When Does Fragmentation-Aware Placement Help?

**A trace-driven study of prediction-guided GPU scheduling on Alibaba OpenB and ASI production records**

Mohammad Alkhazaleh (corresponding author; Department of Computer Science, Faculty of Information Technology, Isra University), Mahmoud Baklizi (Department of Computer Science, Faculty of Information Technology, University of Petra), Musab Alzghoul (Department of Computer Science, Faculty of Information Technology, Isra University), Loui Al Sardy (Friedrich-Alexander-Universität Erlangen-Nürnberg)

This repository contains the simulator, experiment scripts, results, figures and the pre-registration behind the paper (submitted; see [`paper/`](paper/)). This is release **1.0.0**, the version that accompanies the submission.

## What the study does

The study introduces **PGFA**. It extends Fragmentation Gradient Descent (FGD, USENIX ATC '23) with:

- a forecast of the workload mix;
- lifetime alignment;
- a GPU-model scarcity term;
- a deterministic packing tie-break;
- a wait-versus-slowdown rule for moving a job to another GPU model.

It evaluates PGFA against nine baselines on:

- real OpenB v2023 data;
- hour-granular replays of real ASI v2026 records from ten clusters;
- an ASI-calibrated simulation.

A lifetime-led variant, **PGFA-L**, was specified and hashed before four held-out clusters were opened, then tested once.

Main results:

| Finding | Evidence |
| --- | --- |
| A tie-broken FGD reproduces the authors' implementation; a randomly tie-broken one does not | E1, external check with the authors' simulator |
| PGFA's scarcity term raises allocation at 100% arrived load from 87.4% to 93.7% under GPU-model constraints | E1 (`gpuspec33`, 20 seeds) |
| On ASI replays, lifetime-aware and best-fit packing beat FGD, also with cluster-level CIs; their lead over PGFA is not significant once windows of the same cluster are resampled together | E4 (15 cluster-windows), replicated in E5 (4 held-out clusters) |
| Pre-registered PGFA-L vs the lifetime-aware heuristic: −0.03% (CI [−0.30, 0.13]) as registered, **not supported**. With the corrected runtime predictor: +0.31% (CI [0.12, 0.50], 4/4) at the registered seed, but +0.09% (CI [0.04, 0.18]) averaged over three seeds, inside the ±0.25% equivalence margin | E5 (see [`CORRECTED_ANALYSIS.md`](CORRECTED_ANALYSIS.md)) |
| With assumed portability, predicted substitution beats no substitution (+1.09%, 4/4) and reactive substitution (+0.44%, CI [−0.15, 1.02], 3/4); under the same placement rule, predicted and reactive substitution differ by −0.25 to +0.10% (no CI excludes 0), and predicted substitution halves cross-vendor moves | E5b, corrected predictor |

Numbers in this table use the corrected runtime predictor unless marked "as registered". The registered analysis used a runtime predictor that saw part of the replayed days (a protocol deviation, see [`CORRECTED_ANALYSIS.md`](CORRECTED_ANALYSIS.md)); its results (for example +0.68% for predicted vs reactive substitution) are kept in `results_v2/` and reported in the paper next to the corrected ones.

## Repository layout

```
paper/                      link to the preprint or published version (to be added)
simulator/                  all code; run every command from this folder
├── core.py                 numba placement kernels for all policies (PGFA, PGFA-L, baselines)
├── cluster.py              cluster state, allocation, fragmentation metrics
├── exp_static.py           E1: FGD-protocol inflation on OpenB
├── asi_synth.py, run_asi_v2.py   E2: ASI-calibrated dynamic simulation
├── exp_dynamic.py          dynamic simulator, runtime and mix predictors, substitution rules
├── exp_asi_real.py         E3: static pilot on a real ASI slice
├── exp_asi_multi.py        E3b: static runs on five more ASI clusters
├── exp_asi_replay.py       E4/E5: hour-granular replay of real ASI records (+ E4b/E5b substitution), as frozen
├── exp_asi_replay_v2.py    the same replay with the causal runtime predictor and the placement × substitution grid
├── build_windows.py        builds per-window parquet files from extracted ASI data
├── stats_v2.py, agg_*.py   paired bootstrap CIs, exact Wilcoxon tests, Holm correction, tables
├── asi_extraction/         cluster selection and extraction scripts, selection outputs, SHA-256 manifest
├── preregistration/        pre-registration, amendments, recorded hashes, frozen code, verify_freeze.py
├── figures/                make_figures.py and the six paper figures (PNG and PDF)
├── scripts/                characterization and manifest verification
├── results_v2/             E1–E3 results and the registered E4–E5 analysis (raw JSONL, per-seed/per-unit CSV, statistics)
├── results_corrected/      E4–E5 with the corrected runtime predictor, cluster-level CIs, failure-key sensitivity
├── results/                early development runs, superseded by results_v2/ except the E3 pilot (Tables 5–6)
└── paths.py                data locations (set PGFA_DATA)
data/README.md              how to obtain and verify the data
```

## Installation

```bash
git clone <this repository>
cd pgfa-asi-scheduling
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The code was tested with Python 3.13 on Linux. The first run of each experiment compiles the numba kernels, which takes about a minute.

## Data

See [`data/README.md`](data/README.md). In short:

- OpenB is cloned from `alibaba/clusterdata`.
- ASI records are extracted with the scripts in `simulator/asi_extraction/` and checked against the SHA-256 manifests (2,160 development files and 720 held-out files).

## Reproducing the paper

Run from `simulator/`, with `PGFA_DATA` pointing to the data folder.

| Paper | Command | Output |
| --- | --- | --- |
| E1, Tables 3–4, Fig. 2 | `python3 exp_static.py default,gpuspec33,multigpu50,gpushare100 20 0,1,2,3,4,5,8 0.25 results_v2/static_main.jsonl pred` | `results_v2/static_main.jsonl` |
| E1 FGD-T and ablation (Table 19) | `python3 exp_static.py default,gpuspec33,multigpu50,gpushare100 20 8 0 results_v2/static_abl.jsonl oracle` (and `... pred`) | `results_v2/static_abl.jsonl` |
| E1 statistics | `python3 agg_v2.py e1` | `results_v2/e1_*.csv` |
| E2, Tables 16–18, 20–21, Fig. 6 | `python3 run_asi_v2.py main` and `python3 run_asi_v2.py rest`, then `python3 agg_v2.py e2` | `results_v2/asi.jsonl`, `e2_*.csv` |
| E3, Tables 5–6 | `python3 exp_asi_real.py 5 0,1,2,3,4,5,8 results/asi_real.jsonl` | `results/asi_real.jsonl` |
| E3b, Table 8 | `python3 exp_asi_multi.py 6d5f55ee,1f28e063,9089d80b,da8d7fb8,3f39b4b6 5 results_v2/asi_multi_static.jsonl` | `results_v2/asi_multi_static*.jsonl` |
| Characterization, Tables 7 and 12, Fig. 3 | `python3 scripts/char_window.py $PGFA_DATA/asi_windows <c8> <day>` (prints one cluster-window) | stored in `results_v2/char_*.csv` |
| E4 as registered | `python3 exp_asi_replay.py 6d5f55ee,1f28e063,9089d80b,da8d7fb8,3f39b4b6 30,90,150 0 "Best-Fit\|FGD-R\|FGD-T\|LAVA-style\|PGFA" 0.0 results_v2/replay.jsonl`, then `python3 agg_replay.py` | `results_v2/replay.jsonl` |
| E4b as registered | same clusters without `3f39b4b6`, `"FGD-R\|FGD-R + reactive spill\|PGFA + predictive spill"`, φ = `0.4` → `results_v2/replay_spill.jsonl` | |
| E5 as registered | `python3 exp_asi_replay.py 27dc4b08,4d6f06d0,70870b9a,87532e37 120 0 "Best-Fit\|FGD-R\|FGD-T\|LAVA-style\|PGFA\|PGFA-L" 0.0 results_v2/e5_main.jsonl` (also seeds 1 and 2) | `results_v2/e5_main.jsonl` |
| E5b as registered | same clusters, `"FGD-R\|FGD-R + reactive spill\|PGFA + predictive spill\|PGFA-L + predictive spill\|LAVA-style + predictive spill"`, φ = `0.4` → `results_v2/e5_spill.jsonl` | |
| Pre-registered decisions | `python3 agg_e5.py` | `results_v2/e5_decisions.json`, `e5_aggregate.txt` |
| E4–E5 with the corrected predictor, Tables 9–11 and 13–15 | `python run_corrected.py` (see [`CORRECTED_ANALYSIS.md`](CORRECTED_ANALYSIS.md)) | `results_corrected/` |
| All figures | `python3 figures/make_figures.py` (runs `figures/make_figures_corrected.py` for Figs. 4–5) | `figures/*.png`, `figures/*.pdf` |
| Figs. 4–5 from the registered analysis | `python3 figures/make_figures.py --registered` | `figures/fig4_*`, `figures/fig5_*` |

E1 runs and single ASI replays were re-executed from this repository and reproduce the stored results exactly. The external FGD check with the authors' Kubernetes simulator ([hkust-adsl/kubernetes-scheduler-simulator](https://github.com/hkust-adsl/kubernetes-scheduler-simulator)) is documented in `results_v2/fgd_authors_validation.md`.

## Pre-registration

`simulator/preregistration/` holds:

- `PREREG_heldout_v1.md`: the PGFA-L design, units, endpoints and decision rules, plus two dated amendments;
- `PREREG_heldout_v1.sha256`: the digest of the original text, recorded before any held-out file was opened;
- `CODE_FREEZE.sha256` and `frozen_code/`: the code that ran the held-out test;
- `heldout_manifest.json`: the SHA-256 manifest of the held-out extraction.

To check that the frozen code matches the recorded digests and see how the released code differs from it, run:

```bash
python3 preregistration/verify_freeze.py
```

The only difference is the default data path in `exp_asi_replay.py`. The hashes were recorded locally, not by a third-party registry.

## Corrected analysis

The runtime predictor of the frozen replay (`exp_asi_replay.py`) uses information from the replayed days when it builds its training labels. [`CORRECTED_ANALYSIS.md`](CORRECTED_ANALYSIS.md) describes the correction (a predictor trained only on rows before the replay starts), the placement × substitution runs that separate the two effects, and the pending-task metrics. These are new files (`exp_asi_replay_v2.py`, `exp_dynamic_v2.py`, `prepare_data.py`, `run_corrected.py`, `agg_corrected.py`, `tests/`); the frozen code and the registered results are unchanged.

```bash
python3 -m pytest tests -q              # from the repository root
cd simulator
python prepare_data.py                   # downloads and checks the ASI records (about 23 GB)
python run_corrected.py                  # writes results_corrected/
```

## Citation

See [`CITATION.cff`](CITATION.cff). Please also cite the trace providers: Alibaba's cluster trace program (cluster-trace-gpu-v2023 and v2026), Weng et al. (USENIX ATC '23) for FGD and OpenB, and Li et al. (OSDI '26) for ASI.

## Licence

MIT (see [`LICENSE`](LICENSE)). The Alibaba traces are not part of this repository and remain under their providers' terms.
