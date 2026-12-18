# Pre-registration: held-out ASI replay (E5) and lifetime-led variant PGFA-L

Written 2026-11-20, BEFORE any file of the held-out extraction was opened, listed or hashed.
The SHA-256 of this file is recorded in `PREREG_heldout_v1.sha256` at the time of writing.
Any later change to this plan is recorded as a dated amendment at the end of the file. The original text is never edited.

## 1. Motivation (from the development set only)

E4 (15 cluster-windows: clusters 6d5f, 1f28, 9089, da8d, 3f39 × windows starting on days 30, 90 and 150) gave this goodput ranking:
LAVA-style > Best-Fit > PGFA > FGD-T > FGD-R.
PGFA trailed LAVA-style by 0.50% (better on 3/15 units).
So in real replay the lifetime and packing keys carry more value than the fragmentation-gradient key.
PGFA-L tests whether fragmentation awareness still adds value when it is demoted to a tie-breaker under lifetime-led packing.

## 2. The variant PGFA-L (fixed now, no tuned parameters)

For each feasible node n, PGFA-L builds a score. The node with the lowest score wins.

```
cls  = 2                          if node n is empty
     = 0                          if the task's predicted remaining life <= node n's predicted remaining busy time
     = 1                          otherwise
ext  = task_life                  if cls = 2
     = max(0, task_life - node_rem)  otherwise
res  = (free GPU milli after placement) / (node GPU capacity milli)          # GPU best-fit residual, as in LAVA-style
dF   = fragmentation-gradient change (FGD measure, forecast-weighted mix) / (1000 * GPUs on node)
score = 1e4*cls + 10*ext + res + 1e-5*dF + 1e-7*U(0,1)
```

- The first three keys are identical to the LAVA-style baseline. The only differences from LAVA-style are:
  1. the fragmentation gradient breaks ties in the residual (its weight 1e-5 is below the smallest residual step of 1/16000 = 6.25e-5, so it acts only as a tie-breaker);
  2. for fractional tasks, the GPU inside the chosen node is the FGD choice (the minimum fragmentation increase) rather than the best-fit GPU;
  3. the target-workload mix for dF is the PGFA forecast mix (0.4 seasonal + 0.4 EWMA + 0.2 queue, refreshed hourly).
- Lifetimes, overdue re-prediction (predicted end := now + elapsed) and the runtime predictor are exactly those used by LAVA-style and PGFA in E4.
- Substitution variant "PGFA-L + predictive spill" uses the same spill rule as "PGFA + predictive spill" (pressure filter, H = 2 h, same-vendor alternatives first, κ = 1.25).

## 3. Data and units

- Held-out data: 5 clusters never used before (27dc4b08, 4d6f06d0, 70870b9a, 87532e37, 3330332f), days 120–122. These are all remaining clusters with at least 3,000 GPUs at day 0.
- The construction is identical to E4 (`exp_asi_replay.build`):
  - day 120 is history only;
  - residents are placed on their observed servers at t = 24;
  - new pods arrive at first hour + (1 − f);
  - Standby rows are excluded;
  - patience is 4 h.
- Unit of analysis: a cluster-window (here, one window per cluster, so n ≤ 5).
- Integrity: every file is checked against the SHA-256 values in `manifest.json` before use. A cluster whose files fail the check is excluded and reported.
- A unit is **unusable** (excluded and reported) if `build` fails or it has fewer than 1,000 new pods in t = 24..71.
- A unit is **oversubscribed** if FGD-T drops more than 20% of new GPU demand. This criterion is common to all policies. All analyses are reported both with and without oversubscribed units, as in E4. The primary analysis uses all usable units.

## 4. Configurations (no other configuration will be reported as part of E5)

- **E5 (pinned, φ = 0):** Best-Fit, FGD-R, FGD-T, LAVA-style, PGFA (β = 1, α = 0), PGFA-L.
- **E5b (substitution scenario, φ = 0.4, κ = 1.25, assumed):** FGD-R, FGD-R + reactive spill, PGFA + predictive spill, PGFA-L + predictive spill.
- **Seeds:** seed 0 is primary, as in E4. Seeds 1 and 2 (tie order and portability draw only) are run for E5 as a robustness check, reported as unit means.

## 5. Endpoints

- **Primary:** goodput (GPU-hours of new demand served within the window), as the relative difference PGFA-L vs LAVA-style in % per unit.
- **Secondary:**
  - dropped new GPU demand (pp);
  - mean wait (h);
  - mean wait of ≥ 8-GPU pods (h);
  - mean JCT (h);
  - cross-vendor rate (E5b only).

## 6. Hypotheses and decision rules

With n = 5 units, an exact two-sided Wilcoxon test cannot fall below p = 0.0625. Decisions therefore use the sign count and the paired bootstrap 95% CI. Wilcoxon p-values are reported as descriptive, with Holm correction within each family.

- **H1 (primary), PGFA-L vs LAVA-style, goodput:**
  - **supported** if the mean relative difference is > 0, the CI lower bound is > −0.10%, and PGFA-L is better or tied in ≥ 4/5 units;
  - **practically equivalent** if the CI lies within ±0.25%;
  - **not supported** otherwise.
- **H2, PGFA-L vs PGFA, goodput:** supported if the mean is > 0 and PGFA-L is better in ≥ 4/5 units.
- **Replication of E4 (each judged by the same ≥ 4/5 sign rule plus the sign of the mean):**
  - R1: LAVA-style > FGD-T;
  - R2: Best-Fit > FGD-T;
  - R3: PGFA > FGD-T;
  - R4: FGD-T > FGD-R;
  - R5: LAVA-style > PGFA.
- **Replication of E4b:**
  - R6: PGFA + predictive spill > FGD-R;
  - R7: PGFA + predictive spill ≥ FGD-R + reactive spill in mean goodput.
- **Pooled descriptive analysis:** PGFA-L vs LAVA-style over 20 units (15 development + 5 held-out). The development part is in-sample (the design was motivated by those units), and the paper labels it as such.

## 7. Procedure and freezes

1. Write this file and record its hash (done before any held-out data access).
2. Implement PGFA-L. Run it on the 15 development units as a sanity and in-sample check, reported as in-sample. **The design in Section 2 will not be changed in response to development results.** A code change is allowed only to fix a crash or an implementation error that contradicts Section 2, and it is logged as an amendment.
3. Record the SHA-256 of `core.py`, `cluster.py`, `exp_dynamic.py` and `exp_asi_replay.py` in `CODE_FREEZE.sha256`.
4. Only then open the held-out archives, verify hashes, build the units and run E5 and E5b once.
5. Report every result of Section 6, whichever way it comes out.

## Amendments

(none at time of writing)

### Amendment 1 — 2026-11-20, after the development run, before any held-out file was opened

- Development (in-sample) results, seed 0, 15 units:
  - PGFA-L vs LAVA-style: −0.03% goodput [−0.115, 0.059], better on 4/15 units with 2 ties;
  - PGFA-L vs PGFA: +0.48%;
  - PGFA-L + predictive spill vs FGD-R + reactive spill (12 units, φ = 0.4): +1.00%.
- The Section 2 design is unchanged.
- Added one **exploratory** configuration to E5b: "LAVA-style + predictive spill" (same spill rule, LAVA-style packing). It is not part of any hypothesis in Section 6. Its purpose is to show how much of the E5b effect comes from the spill rule rather than the packing rule. Its development results are also run and reported as in-sample.
- Added `build_windows.py`, which builds per-window files. It was verified to reproduce an existing development window file exactly (3f39, days 30–32: identical row sets).

### Amendment 2 — 2026-11-20, after hash verification, before any replay was run

- All 720 files match `manifest.json` (SHA-256 and row counts).
- Cluster 3330332f has 0 GPU pod rows (filter `gpu_request > 0`) on days 120–122 and 13,240 server-hour rows. Under Section 3 it is **unusable** (fewer than 1,000 new pods), so n = 4 held-out units.
- The Section 6 sign rule "≥ 4/5 units" is applied at the same proportion (≥ 80%), which for n = 4 means **4/4 units** (better or tied where the rule says so). The CI criteria are unchanged.
- The pooled descriptive analysis becomes 19 units (15 development + 4 held-out).
