"""Verify the pre-registration freeze.

1. The files in frozen_code/ are byte-identical to the code that ran the held-out test:
   their SHA-256 digests must equal those recorded in CODE_FREEZE.sha256 before the held-out data were opened.
2. Show how the released code differs from the frozen code (only the default data path in exp_asi_replay.py).

Note: CODE_FREEZE.sha256 also lists the pre-registration text as it stood after amendment 1. Amendment 2 was appended
afterwards (dated in the file), so the current PREREG_heldout_v1.md is expected to differ from that line. The hash of the
original text, before any amendment, is in PREREG_heldout_v1.sha256.
Run from the simulator/ folder:  python3 preregistration/verify_freeze.py
"""
import difflib
import hashlib
from pathlib import Path

here = Path(__file__).resolve().parent
rec = {}
for line in (here / "CODE_FREEZE.sha256").read_text().splitlines():
    parts = line.split()
    if len(parts) == 2 and len(parts[0]) == 64:
        rec[Path(parts[1]).name] = parts[0]
ok = True
for f in sorted((here / "frozen_code").glob("*.py")):
    h = hashlib.sha256(f.read_bytes()).hexdigest()
    good = rec.get(f.name) == h
    ok &= good
    print(f"{'OK  ' if good else 'FAIL'} {f.name} {h}")
print("frozen code matches the recorded freeze" if ok else "MISMATCH")
for f in sorted((here / "frozen_code").glob("*.py")):
    rel = here.parent / f.name
    a, b = f.read_text().splitlines(), rel.read_text().splitlines()
    diff = list(difflib.unified_diff(a, b, f"frozen/{f.name}", f"released/{f.name}", lineterm="", n=0))
    print(f"\n{f.name}: " + ("identical to released version" if not diff else "differs:\n" + "\n".join(diff)))
