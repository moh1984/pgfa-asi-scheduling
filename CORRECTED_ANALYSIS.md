# Corrected analysis of the ASI replays (E4, E4b, E5, E5b)

This document describes the protocol deviation in the ASI replays and the corrected analysis that the paper reports beside the registered one. The pre-registered code is **not modified**: `preregistration/verify_freeze.py` passes, and the registered results in `simulator/results_v2/` are kept as they are. The corrected analysis uses new files only.

## What was corrected

| Issue | Problem in the frozen code | What the corrected analysis does |
|---|---|---|
| Temporal leakage in the runtime predictor | `exp_asi_replay.build()` (lines 54–56) trains on day-1 pods whose runtime (`eff_total`) and completion (`last_t < 71`) are read from the whole 72-hour window, i.e. partly from the replayed days 2–3. This contradicts Section 5.3 of the paper and `PREREG_heldout_v1.md` ("day 120 is history only"). | `exp_asi_replay_v2.py` trains the predictor only on rows with `t < 24`. Pods still running at hour 24 are treated as censored (`--predictor ipcw`, primary), with `lower` and `drop` as sensitivity modes. Everything else comes unchanged from the frozen `build()`. |
| Placement and substitution are confounded | E4b/E5b compare `PGFA + predictive spill` with `FGD-R + reactive spill`, so both the placement rule and the spill rule change. | Every placement rule (FGD-R, FGD-T, LAVA-style, PGFA, PGFA-L) runs with no spill, reactive spill and predictive spill (`--configs factorial`). |
| Tasks pending at the end of the replay | The simulator reports started and dropped tasks only; tasks still queued at the horizon are in neither group. | `exp_dynamic_v2.simulate` (same results as the frozen simulator with default arguments) also reports `pending_gpu_rate`, `n_pending`, `n_queued_end` and `started_gpu_rate`. |

The new replay also offers `--exact-shape-key` (unrounded predicted runtime in the per-tick failure key; see below) and refuses to overwrite an existing output file unless `--resume` or `--overwrite` is given.

## Files

| File | Purpose |
|---|---|
| `simulator/exp_asi_replay_v2.py` | causal predictor, placement × spill grid, command line |
| `simulator/exp_dynamic_v2.py` | simulator with pending-task metrics and optional exact failure key |
| `simulator/prepare_data.py` | downloads the ASI records, checks them against the recorded manifests, builds the windows |
| `simulator/run_corrected.py` | all runs, in steps (Windows, macOS, Linux) |
| `simulator/agg_corrected.py` | statistics and summary (`results_corrected/summary.txt` and CSVs, including cluster-level bootstrap CIs) |
| `simulator/tables_corrected.py` | every number in the paper's replay tables → `results_corrected/tables_corrected.json` (`registered` recomputes the registered analysis) |
| `simulator/sens_shapekey.py` | failure-key sensitivity |
| `simulator/figures/make_figures_corrected.py` | Figs. 4 and 5 |
| `tests/` | tests on small synthetic tables in the ASI window format (`python3 -m pytest tests -q`) |
| `requirements-lock.txt` | exact versions used for the tests and figures |

## How the causal training set is built

Only rows with `t < 24` are read. For each pod first seen in hours 1–23 (the same pods as the frozen history set):

* **Runtime label:** GPU-hours observed before hour 24, divided by `gpu_request`.
* **Finished by hour 24:**
  * the pod's last row is before hour 23; or
  * its last row is hour 23 with a partial hour of use, after at least one earlier row.
* **Censored at hour 24:** every other pod. Its follow-up is `24 − start`, where `start` follows the same late-start assumption as new pods.
* **Training modes:**
  * `ipcw`: finished pods, each weighted by 1/G(d). G(d) is the share of all history pods whose follow-up exceeds d, with a floor of 0.05 (weights at most 20).
  * `lower`: finished pods, plus censored pods labelled with their observed runtime (a lower bound).
  * `drop`: finished pods only. This mode is biased toward short runtimes and is reported as a bound.
* **Unavoidable limit:** runtimes longer than about 23 h cannot be learned from one day of history in any mode.

The test `test_training_set_uses_no_rows_after_cut` changes or deletes every row with `t ≥ 24` and checks that the training data and the trained predictor are bit-identical. `test_frozen_history_labels_depend_on_later_rows` documents the defect in the frozen code.

## Running

Works on Windows, macOS and Linux (Python 3.10+). From the repository root:

```bash
pip install -r requirements-lock.txt   # or requirements.txt
python -m pytest tests -q              # about 20 s
cd simulator
python prepare_data.py                 # about 23 GB of download; held-out set first
python run_corrected.py                # all steps; or e.g. python run_corrected.py check e5 e5b agg
```

`prepare_data.py` needs access to `tre-clusterdata.oss-cn-hangzhou.aliyuncs.com`. It extracts each set into its own folder under `PGFA_DATA` (default `data/`), resumes if interrupted, and stops if any hourly file differs from the recorded manifest in row count or source CRC-32. It then writes the window files to `data/asi_windows`. `python prepare_data.py --only heldout` fetches the held-out set alone (about 6 GB).

| Step | Runs | Output in `results_corrected/` |
|---|---|---|
| `check` | registered predictor on one E4 and one E5 unit; must equal `results_v2` exactly | `check_original_*.jsonl` (prints `CHECK PASSED`) |
| `e4` | 15 development units, 6 placement rules, corrected predictor | `e4_ipcw.jsonl` |
| `e4sens` | the 3 predictor-based rules with `lower` and `drop` | `e4_lower.jsonl`, `e4_drop.jsonl` |
| `e4b` | 12 units, 5 placements × 3 spill modes, φ = 0.4, corrected and registered predictor | `e4b_factorial_{ipcw,original}.jsonl` |
| `e5` | 4 held-out units, seeds 0–2, 6 placement rules | `e5_ipcw.jsonl` |
| `e5sens` | as `e4sens` on the held-out units | `e5_lower.jsonl`, `e5_drop.jsonl` |
| `e5b` | 4 held-out units, factorial, both predictors | `e5b_factorial_{ipcw,original}.jsonl` |
| `shapekey` | every predicted-substitution run of E4b and E5b with the exact failure key | `e4b_exactkey_{a,b}.jsonl`, `e5b_exactkey_ipcw.jsonl`, `shapekey_sensitivity.{csv,txt}` |
| `agg` | statistics | `summary.txt`, `comparisons.csv`, `predictor_sensitivity.csv`, `pending.csv`, `decisions_corrected.json` |

* **Volume:** about 850 simulations in total. Simulations take 10–90 s each, so expect several hours on one core.
* **Parallel runs:** steps write separate files, so different steps can run in separate terminals.
* **Interruptions:** an interrupted step continues where it stopped when rerun.
* **Test on synthetic data:** cluster lists and folders are environment variables (`DEV`, `HELD`, `OUT`, `PGFA_ASI_WINDOWS`, …). This is how the full pipeline was tested on synthetic clusters.

## Reporting (pre-registration)

The held-out results in `results_v2/e5_*.jsonl` were produced under the registered protocol and are kept and reported. The corrected runs are a **post-hoc re-analysis after a protocol deviation**: the predictor used information that the registered protocol excluded. The paper therefore:

* reports both sets of results;
* states the deviation and the correction;
* labels the factorial spill comparisons on held-out clusters as exploratory, since they were not registered.

The registration date and hashes are not changed.

## Runs in `results_corrected/` (December 2026)

* **Data:** extracted with `prepare_data.py`. All 2,880 hourly files (720 held-out, 2,160 development) are byte-identical to the recorded manifests (same SHA-256).
* **Reproduction:** `check` passed. The registered predictor reproduces `results_v2` exactly: 11 runs, zero difference in goodput, dropped demand and wait.
* **Corrected runs:**
  * `e4_ipcw` (15 units × 6 rules);
  * `e4b_factorial_ipcw` (12 units × 15 configurations);
  * `e5_ipcw` (4 units × 3 seeds × 6 rules);
  * `e5b_factorial_ipcw` and `e5b_factorial_original` (4 units × 15 configurations);
  * `e5_lower`, `e5_drop` (sensitivity);
  * `e4b_exactkey_{a,b}`, `e5b_exactkey_ipcw` (failure-key sensitivity, 80 runs).
* **Not run:** `e4sens` and the registered-predictor E4b grid (`e4b_factorial_original`). The paper does not use them.
* **Source of the paper's numbers:** the paper's replay tables come from `tables_corrected.json`, which re-seeds the bootstrap before each table. `summary.txt` and `decisions_corrected.json` (from `agg_corrected.py`) use one bootstrap stream, so their CIs can differ in the second decimal.

Main results (goodput, relative %, mean [95% CI]; units better):

| Comparison | As registered | Corrected predictor |
|---|---|---|
| E4 PGFA vs FGD-T (15 units) | +0.54 [0.19, 0.94]; 11/15 | +0.30 [0.03, 0.62]; 9/15 (cluster-level CI [−0.02, 0.85]) |
| E4 PGFA vs LAVA-style | −0.50 [−0.79, −0.22]; 3/15 | −0.63 [−1.12, −0.20]; 4/15 (cluster-level CI [−1.37, 0.01]) |
| E4 PGFA-L vs LAVA-style | −0.03 (in-sample) | −0.01 [−0.13, 0.10]; 7/15 |
| H1 PGFA-L vs LAVA-style (held-out, seed 0) | −0.03 [−0.30, 0.13]; 3/4, not supported | +0.31 [0.12, 0.50]; 4/4, rule met |
| H1, mean of 3 seeds | +0.09 [−0.02, 0.19]; 3/4 | +0.09 [0.04, 0.18]; 4/4 (inside ±0.25%) |
| H1 with `lower` / `drop` censoring | — | +0.03 / +0.02 (CIs include 0) |
| R5 LAVA-style vs PGFA | +0.37; 3/4, not replicated | +0.24 [0.04, 0.44]; 4/4, replicated |
| R7 PGFA + predictive vs FGD-R + reactive | +0.68 [0.26, 1.10]; 4/4 | +0.44 [−0.15, 1.02]; 3/4 |
| E5b predictive vs reactive, same placement | not run | −0.25 to +0.10 (no CI excludes 0) |
| E4b predictive vs reactive, same placement | not run | −0.70 to +0.42 (PGFA placement: −0.32 [−0.62, −0.02]) |

Best-Fit, FGD-R and FGD-T do not use runtime predictions, and their results are identical in both analyses.

## Cluster-level confidence intervals (E4, E4b)

The E4 units are three windows of each of five clusters (E4b: four clusters), so they are not independent. `agg_corrected.py` also resamples whole clusters with their windows (10,000 resamples); the intervals are in `summary.txt` (`cluster-CI`) and `comparisons.csv`, and the paper reports them in Sections 5.6 and 6.2.

| E4 comparison (corrected predictor) | Unit-level 95% CI | Cluster-level 95% CI |
|---|---|---|
| LAVA-style vs FGD-T | [0.42, 1.51] | [0.18, 1.70] |
| Best-Fit vs FGD-T | [0.33, 1.48] | [0.03, 1.74] |
| FGD-T vs FGD-R | [0.11, 0.55] | [0.03, 0.69] |
| PGFA vs FGD-T | [0.02, 0.62] | [−0.02, 0.85] |
| PGFA vs Best-Fit | [−1.09, −0.12] | [−1.44, 0.07] |
| PGFA vs LAVA-style | [−1.12, −0.19] | [−1.37, 0.01] |
| E4b PGFA + predictive vs PGFA + reactive | [−0.63, −0.02] | [−0.52, −0.02] |

Lifetime-aware and best-fit packing still beat FGD at the cluster level; PGFA's position between FGD and them is not conclusive on the development clusters. E5 units are distinct clusters and need no such correction. With four or five clusters, the cluster-level percentile intervals are approximate.

## Failure-key sensitivity (`--exact-shape-key`)

All main runs use the default key, which contains the predicted runtime rounded to 0.1 h. `python run_corrected.py shapekey` repeats every predicted-substitution run of E4b (60) and E5b (20) with the unrounded prediction and runs `sens_shapekey.py`.

With the unrounded key the skip is exact. The other inputs of the substitution decision are part of the key (requests, preferred and alternative models) or fixed within the tick (free capacity, queued demand, predicted departures). The task's own waiting time enters only through the patience test, and the queue is scanned in arrival order, so a later task with the same key has waited less and would fail as well.

Results:

* every run changes, by 0.19% (E4b) and 0.21% (E5b) on average in absolute value and by at most 0.95%, with no systematic shift (mean −0.004% and −0.04%); cross-vendor moves and dropped demand are unchanged on average;
* R6 and R7 still meet their registered rules: +1.14%, 4/4 and +0.49%, 2/4 (R7 needs only a non-negative mean);
* predicted vs reactive substitution under the same placement: −0.54 to +0.16% (E5b) and −0.67 to +0.30% (E4b), no CI excludes 0;
* the E4b result under PGFA placement that favoured reactive substitution (−0.32 [−0.62, −0.02]) becomes −0.11 [−0.43, 0.20], so it is not robust to this implementation detail.

## Figures

`figures/make_figures.py` draws all six figures; Figs. 4–5 come from the corrected runs (`--registered` draws them from the registered analysis instead). `make_figures_corrected.py` re-seeds the bootstrap, so both commands give byte-identical figures. Figs. 4–5 are drawn at the paper's text width, so their text prints at 8 pt or more.
