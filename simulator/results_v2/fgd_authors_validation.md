# Validation against the FGD authors' Kubernetes simulator

Simulator: https://github.com/hkust-adsl/kubernetes-scheduler-simulator (built from source, go1.24, vendored deps)
Configuration: published FGD run line from experiments/run_scripts/expected_run_scripts_0511.sh
  (-FGD 1000 -gpusel FGD -dimext share -norm max -tune 1.3 -tuneseed 42 --shuffle-pod=true)
Runs were stopped after the points below were reached (saturation phase is slow); values parsed from the [Alloc] log lines.

| Trace | Authors' FGD (seed 42) | Our FGD-R (20 seeds) | Our FGD-T (20 seeds) | PGFA (20 seeds) |
|---|---|---|---|---|
| gpushare100: first failure (arrived load) | 86.4% | 80.2% (79.3-81.0) | 86.3% | 86.3% |
| gpushare100: allocation at 100% arrived | 86.59% | 80.74% | 86.54% | 86.55% |
| default: first failure (arrived load) | 94.9% | 92.7% (91.4-94.3) | 93.4% (92.4-94.7) | 94.1% (93.1-95.2) |
| default: allocation at ~96% arrived | 95.10% (at 95.6%) | 94.34% (max 94.75) | 94.56% (max 94.99) | 94.82% (max 95.28) |

Distributional comparison only (different inflation draws).
