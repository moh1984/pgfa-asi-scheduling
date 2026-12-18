"""Paired statistics for v2 results: per-seed differences (PGFA - baseline), percentile bootstrap 95% CI
(10,000 resamples of seeds), exact Wilcoxon signed-rank p, Holm correction within each family
(one family = one scenario x one metric, across all baselines)."""
import json
import numpy as np
import pandas as pd
from scipy import stats

RNG = np.random.default_rng(12345)


def boot_ci(d, B=10000):
    d = np.asarray(d, float)
    idx = RNG.integers(0, len(d), (B, len(d)))
    m = d[idx].mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def holm(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); adj = np.empty(n); run = 0
    for r, i in enumerate(o):
        run = max(run, (n - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def paired_table(df, key, ours, metric, higher_better=True, scale=1.0):
    """df has columns name, seed, metric; returns per-baseline paired comparison."""
    p = df[df[key] == ours].set_index("seed")[metric]
    rows = []
    for b in df[key].unique():
        if b == ours:
            continue
        q = df[df[key] == b].set_index("seed")[metric]
        common = p.index.intersection(q.index)
        d = (p[common] - q[common]).values * scale
        lo, hi = boot_ci(d)
        if np.allclose(d, 0):
            pw = 1.0
        else:
            pw = stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided", method="auto").pvalue
        wins = int((d > 0).sum() if higher_better else (d < 0).sum())
        rows.append(dict(baseline=b, n=len(d), mean_diff=d.mean(), ci_lo=lo, ci_hi=hi, p_wilcoxon=pw, wins=wins,
                         ties=int((d == 0).sum())))
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t.p_wilcoxon.values)
    return t
