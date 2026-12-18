"""Tests for the corrected analysis (exp_asi_replay_v2, exp_dynamic_v2). Run: python -m pytest tests -q"""
import json, math, shutil, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd
import pytest

import exp_asi_replay as frozen
import exp_asi_replay_v2 as v2
import exp_dynamic as dyn_frozen
import exp_dynamic_v2 as dyn_v2
from exp_dynamic import MixPredictor

C8, W = "synth001", 120
SIM_KEYS_FROZEN = None


def _same(a, b):
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


# ---------------------------------------------------------------- 1. no information after the cut
def _perturb_future(src, dst, seed=1):
    shutil.copytree(src, dst)
    p = pd.read_parquet(f"{dst}/pod_{C8}_w{W}.parquet")
    rng = np.random.default_rng(seed)
    fut = p.t >= v2.CUT
    p.loc[fut, "used_gpu_hours"] *= rng.uniform(0.3, 1.0, fut.sum())     # change every later usage value
    drop = fut & (rng.random(len(p)) < 0.3)                               # delete some later rows
    p = p[~drop]
    p.to_parquet(f"{dst}/pod_{C8}_w{W}.parquet", index=False)


@pytest.mark.parametrize("mode", ["ipcw", "lower", "drop"])
def test_training_set_uses_no_rows_after_cut(asi_dir, tmp_path, mode):
    alt = str(tmp_path / "alt")
    _perturb_future(asi_dir, alt)
    models = ["A100", "XPU-B"]
    t1, w1 = v2.training_set(v2.causal_history(C8, W, asi_dir, models), mode)
    t2, w2 = v2.training_set(v2.causal_history(C8, W, alt, models), mode)
    pd.testing.assert_frame_equal(t1, t2)
    if w1 is not None:
        np.testing.assert_array_equal(w1, w2)
    # identical training data -> identical model -> identical predictions on a fixed probe set
    p1 = v2.WeightedDurationPredictor(v2.FEATS, v2.CAT_FEATS).fit(t1, sample_weight=w1).predict(t1)
    p2 = v2.WeightedDurationPredictor(v2.FEATS, v2.CAT_FEATS).fit(t2, sample_weight=w2).predict(t2)
    np.testing.assert_array_equal(p1, p2)


def test_frozen_history_labels_depend_on_later_rows(asi_dir, tmp_path):
    """Documents the defect being fixed: the frozen labels for day-1 pods change when only rows with
    t >= 24 change (same lines as exp_asi_replay.build, lines 54-56)."""
    alt = str(tmp_path / "alt")
    _perturb_future(asi_dir, alt)

    def frozen_labels(d):
        p = pd.read_parquet(f"{d}/pod_{C8}_w{W}.parquet").sort_values(["pod_id", "t"])
        g = p.groupby("pod_id", sort=False)
        first, last_t = g.first(), g.t.max()
        eff = g.used_gpu_hours.sum() / first.gpu_request
        hist = first[(first.t >= 1) & (first.t < 24)]
        return eff[hist.index][last_t[hist.index] < 71]
    a, b = frozen_labels(asi_dir), frozen_labels(alt)
    common = a.index.intersection(b.index)
    assert (a.index.size != b.index.size) or not np.allclose(a[common], b[common])


def test_done_rule_and_labels(asi_dir):
    h = v2.causal_history(C8, W, asi_dir, ["A100", "XPU-B"])
    assert h.first_t.between(1, v2.CUT - 1).all()
    assert (h.last_t < v2.CUT).all()
    assert (h.follow_h > 0).all() and (h.follow_h <= v2.CUT).all()
    # a finished pod's runtime fits inside its follow-up (up to the partial first hour)
    assert (h[h.done].obs_h <= h[h.done].follow_h + 1.0 + 1e-9).all()
    # censored pods exist (pods running at the cut) and are excluded from 'drop' and 'ipcw'
    assert (~h.done).sum() > 0
    t, _ = v2.training_set(h, "ipcw")
    assert t.done.all() and len(t) == h.done.sum()


def test_ipcw_weights(asi_dir):
    h = v2.causal_history(C8, W, asi_dir, ["A100", "XPU-B"])
    t, w = v2.training_set(h, "ipcw")
    assert (w >= 1).all() and (w <= 1 / v2.G_FLOOR + 1e-9).all()
    order = np.argsort(t.obs_h.values)
    assert np.all(np.diff(w[order]) >= -1e-12)          # longer runtimes are never down-weighted


# ---------------------------------------------------------------- 2. defaults reproduce the frozen code
def test_original_mode_equals_frozen_build(asi_dir):
    a = frozen.build(C8, w=W, phi=0.4, seed=0, d=asi_dir)
    b = v2.build(C8, w=W, phi=0.4, seed=0, d=asi_dir, predictor="original")
    pd.testing.assert_frame_equal(a[1], b[1])
    np.testing.assert_array_equal(a[4], b[4])
    np.testing.assert_array_equal(a[3], b[3])


def test_causal_mode_changes_only_predictions(asi_dir):
    a = frozen.build(C8, w=W, phi=0.4, seed=0, d=asi_dir)
    b = v2.build(C8, w=W, phi=0.4, seed=0, d=asi_dir, predictor="ipcw")
    cols = [c for c in a[1].columns if c != "pred_h"]
    pd.testing.assert_frame_equal(a[1][cols], b[1][cols])
    assert not np.allclose(a[1].pred_h, b[1].pred_h)


CONFIGS_TO_CHECK = ["Best-Fit", "FGD-R", "FGD-T", "LAVA-style", "PGFA", "PGFA-L",
                    "FGD-R + reactive spill", "PGFA + predictive spill", "LAVA-style + predictive spill",
                    "PGFA + reactive spill", "LAVA-style + reactive spill"]


@pytest.mark.parametrize("name", CONFIGS_TO_CHECK)
def test_simulator_v2_matches_frozen(asi_dir, name):
    nodes, df, cat, p_hist, tidx, htidx, hh, info = frozen.build(C8, w=W, phi=0.4, seed=0, d=asi_dir)
    pol, kw, mix = v2.CONFIGS[name]
    r1, _ = dyn_frozen.simulate(pol, nodes, len(info["models"]), df, cat, p_hist, tidx,
                                mixpred=MixPredictor(cat.K, htidx, hh) if mix else None, seed=0, warmup=0.0, **kw)
    r2, _ = dyn_v2.simulate(pol, nodes, len(info["models"]), df, cat, p_hist, tidx,
                            mixpred=MixPredictor(cat.K, htidx, hh) if mix else None, seed=0, warmup=0.0, **kw)
    for k in r1:
        assert _same(r1[k], r2[k]), (name, k, r1[k], r2[k])
    # every new task is started, dropped or pending
    assert abs(r2["started_gpu_rate"] + r2["drop_gpu_rate"] + r2["pending_gpu_rate"] - 1) < 1e-9
    assert r2["n_pending"] >= r2["n_queued_end"] >= 0


def test_configs_extend_frozen():
    for n, c in frozen.CONFIGS.items():
        assert v2.CONFIGS[n] == c
    assert len(v2.GROUPS["factorial"]) == 15 and all(n in v2.CONFIGS for n in v2.GROUPS["factorial"])


def test_exact_shape_key_runs(asi_dir):
    nodes, df, cat, p_hist, tidx, htidx, hh, info = v2.build(C8, w=W, phi=0.4, seed=0, d=asi_dir)
    pol, kw, mix = v2.CONFIGS["PGFA + predictive spill"]
    r, _ = dyn_v2.simulate(pol, nodes, len(info["models"]), df, cat, p_hist, tidx,
                           mixpred=MixPredictor(cat.K, htidx, hh), seed=0, warmup=0.0, exact_shape_key=True, **kw)
    assert r["exact_shape_key"] and r["goodput"] > 0


# ---------------------------------------------------------------- 3. command line: no silent appends
def test_cli_resume_and_overwrite(asi_dir, tmp_path):
    out = str(tmp_path / "r.jsonl")
    args = ["--clusters", C8, "--windows", str(W), "--configs", "FGD-R|LAVA-style", "--data", asi_dir, "--out", out]
    v2.main(args)
    n1 = len(open(out).readlines())
    assert n1 == 2
    with pytest.raises(SystemExit):
        v2.main(args)                                   # refuses to append
    v2.main(args + ["--resume"])
    assert len(open(out).readlines()) == n1             # nothing duplicated
    v2.main(args + ["--overwrite"])
    recs = [json.loads(l) for l in open(out)]
    assert len(recs) == n1 and {r["predictor"] for r in recs} == {"ipcw"}


# ---------------------------------------------------------------- 4. frozen files untouched
def test_frozen_code_unchanged():
    sim = Path(v2.__file__).resolve().parent
    r = subprocess.run([sys.executable, "preregistration/verify_freeze.py"], cwd=sim, capture_output=True, text=True)
    out = r.stdout + r.stderr
    for f in ["build_windows.py", "cluster.py", "core.py", "exp_dynamic.py"]:
        assert f"{f}: identical to released version" in out, out
