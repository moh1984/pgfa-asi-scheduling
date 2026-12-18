# Paper

The manuscript has been submitted to The Computer Journal. A preprint or the published version will be linked here.

Until then:

- `../simulator/figures/` holds the paper's figures. `python3 figures/make_figures.py` (from `simulator/`) redraws all six; Figs. 4–5 come from the corrected runs.
- `../simulator/results_v2/` holds the E1–E3 results and the registered E4–E5 analysis: E1, E2, E3 and the trace characterization (Tables 3–8, 12 and 16–21) and the "as registered" columns of Table 14 (Table 13 shows only the corrected runs).
- `../simulator/results_corrected/` holds the analysis with the corrected runtime predictor: Tables 9–11 and 13–15, the cluster-level confidence intervals and the failure-key sensitivity run (Section 6.2). The paper's numbers for these tables come from `results_corrected/tables_corrected.json`.

See [`../CORRECTED_ANALYSIS.md`](../CORRECTED_ANALYSIS.md) for how each file was produced.
