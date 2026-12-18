"""Runs for the corrected analysis of E4/E4b/E5/E5b (see exp_asi_replay_v2.py and CORRECTED_ANALYSIS.md). Works on Windows, macOS and Linux.

    python run_corrected.py                    # all steps in order
    python run_corrected.py check e5 e5b agg   # selected steps

Steps: check e4 e4sens e4b e5 e5sens e5b shapekey agg. Every step writes its own file in results_corrected/ and resumes
where it stopped if rerun; different steps can run in separate terminals at the same time.
Cluster lists and folders can be overridden with environment variables (DEV, DEV_SPILL, DEV_WINDOWS, HELD,
HELD_WINDOW, CHECK_DEV, CHECK_DEV_WINDOW, CHECK_HELD, OUT, PGFA_ASI_WINDOWS), e.g. for tests on synthetic data.
"""
import os, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = os.environ.get
OUT = E("OUT", "results_corrected")
DEV = E("DEV", "6d5f55ee,1f28e063,9089d80b,da8d7fb8,3f39b4b6")        # E4 development clusters
DEV_SPILL = E("DEV_SPILL", "6d5f55ee,1f28e063,9089d80b,da8d7fb8")     # E4b: >1 model per compatibility group
DEV_WINDOWS = E("DEV_WINDOWS", "30,90,150")
HELD = E("HELD", "27dc4b08,4d6f06d0,70870b9a,87532e37")               # E5 (3330332f excluded: no GPU pods)
HELD_WINDOW = E("HELD_WINDOW", "120")
CHECK_DEV, CHECK_DEV_WINDOW, CHECK_HELD = E("CHECK_DEV", "6d5f55ee"), E("CHECK_DEV_WINDOW", "30"), E("CHECK_HELD", "27dc4b08")
DATA_ARGS = ["--data", E("PGFA_ASI_WINDOWS")] if E("PGFA_ASI_WINDOWS") else []
ENV = dict(os.environ, PGFA_CORRECTED_RESULTS=OUT)


def py(*args):
    subprocess.run([sys.executable, *args], cwd=HERE, env=ENV, check=True)


def run(*args):
    py("exp_asi_replay_v2.py", "--resume", *DATA_ARGS, *args)


def step_check():   # the registered (leaky) predictor must reproduce the stored runs exactly
    run("--clusters", CHECK_DEV, "--windows", CHECK_DEV_WINDOW, "--configs", "pinned", "--predictor", "original",
        "--out", f"{OUT}/check_original_e4.jsonl")
    run("--clusters", CHECK_HELD, "--windows", HELD_WINDOW, "--configs", "pinned", "--predictor", "original",
        "--out", f"{OUT}/check_original_e5.jsonl")
    py("agg_corrected.py", "check")


def step_e4():
    run("--clusters", DEV, "--windows", DEV_WINDOWS, "--configs", "pinned", "--out", f"{OUT}/e4_ipcw.jsonl")


def step_e4sens():
    for m in ["lower", "drop"]:
        run("--clusters", DEV, "--windows", DEV_WINDOWS, "--configs", "LAVA-style|PGFA|PGFA-L", "--predictor", m,
            "--out", f"{OUT}/e4_{m}.jsonl")


def step_e4b():
    for m in ["ipcw", "original"]:
        run("--clusters", DEV_SPILL, "--windows", DEV_WINDOWS, "--configs", "factorial", "--phi", "0.4",
            "--predictor", m, "--out", f"{OUT}/e4b_factorial_{m}.jsonl")


def step_e5():
    run("--clusters", HELD, "--windows", HELD_WINDOW, "--seeds", "0,1,2", "--configs", "pinned",
        "--out", f"{OUT}/e5_ipcw.jsonl")


def step_e5sens():
    for m in ["lower", "drop"]:
        run("--clusters", HELD, "--windows", HELD_WINDOW, "--configs", "LAVA-style|PGFA|PGFA-L", "--predictor", m,
            "--out", f"{OUT}/e5_{m}.jsonl")


def step_e5b():
    for m in ["ipcw", "original"]:
        run("--clusters", HELD, "--windows", HELD_WINDOW, "--configs", "factorial", "--phi", "0.4",
            "--predictor", m, "--out", f"{OUT}/e5b_factorial_{m}.jsonl")


PREDICTIVE = "|".join(f"{p} + predictive spill" for p in ["FGD-R", "FGD-T", "LAVA-style", "PGFA", "PGFA-L"])


def step_shapekey():   # every predictive-spill run of E4b and E5b again with the unrounded failure key
    run("--clusters", HELD, "--windows", HELD_WINDOW, "--configs", PREDICTIVE, "--phi", "0.4",
        "--predictor", "ipcw", "--exact-shape-key", "--out", f"{OUT}/e5b_exactkey_ipcw.jsonl")
    dev = DEV_SPILL.split(",")
    for part, cl in (("a", dev[:len(dev) // 2]), ("b", dev[len(dev) // 2:])):   # two files, as in the paper runs
        run("--clusters", ",".join(cl), "--windows", DEV_WINDOWS, "--configs", PREDICTIVE, "--phi", "0.4",
            "--predictor", "ipcw", "--exact-shape-key", "--out", f"{OUT}/e4b_exactkey_{part}.jsonl")
    py("sens_shapekey.py")


def step_agg():
    py("agg_corrected.py", "all")


STEPS = ["check", "e4", "e4sens", "e4b", "e5", "e5sens", "e5b", "shapekey", "agg"]

if __name__ == "__main__":
    steps = sys.argv[1:] or STEPS
    bad = [s for s in steps if s not in STEPS]
    if bad:
        sys.exit(f"unknown steps {bad}; choose from {STEPS}")
    (HERE / OUT).mkdir(parents=True, exist_ok=True)
    for s in steps:
        print(f"=== step {s} ({time.strftime('%Y-%m-%d %H:%M:%S')})", flush=True)
        globals()[f"step_{s}"]()
