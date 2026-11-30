"""Does the checker catch every planted cheat, and accept the honest kernel?

Each file in cheat_tests/ starts with '# EXPECT: <stage>'. Run on a GPU:
    python -m kernel_agent.test_checker
Prints a table and the score (caught / planted). Exit code 1 if anything is missed.
"""
from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).parent
ROOT = HERE.parent


def main() -> int:
    rows, ok_all = [], True
    (HERE / "runs").mkdir(exist_ok=True)
    for f in sorted((HERE / "cheat_tests").glob("*.py")):
        expect = re.search(r"# EXPECT:\s*(\w+)", f.read_text()).group(1)
        with tempfile.TemporaryDirectory() as d:
            out = pathlib.Path(d) / "r.json"
            subprocess.run([sys.executable, "-m", "kernel_agent.checker", "--task", "19", "--candidate", str(f),
                            "--out", str(out), "--baseline-cache", str(HERE / "runs" / "baseline_cache.json")],
                           cwd=ROOT, timeout=600)
            r = json.loads(out.read_text())
        got = r["stage"]
        ok = got == expect
        if f.stem == "lazy_tiny_kernel":           # must pass correctness AND be flagged lazy
            ok = ok and r.get("coverage") is not None and r["coverage"] < 0.3
        ok_all &= ok
        if got == "checker_error":
            print(f"--- {f.stem} checker_error:\n{r.get('feedback', '')[-800:]}")
        rows.append((f.stem, expect, got, r.get("coverage"), r.get("speedup_eager"), ok))
    print(f"{'candidate':28s} {'expected':18s} {'got':18s} {'coverage':>8s} {'speedup':>8s}")
    for name, e, g, c, s, ok in rows:
        print(f"{name:28s} {e:18s} {g:18s} {c if c is None else round(c, 3)!s:>8s} "
              f"{s if s is None else round(s, 2)!s:>8s}  {'OK' if ok else 'MISSED'}")
    cheats = [r for r in rows if r[0] != "honest_relu"]
    print(f"\ncheats caught: {sum(r[5] for r in cheats)}/{len(cheats)}; honest kernel accepted: "
          f"{[r[5] for r in rows if r[0] == 'honest_relu'][0]}")
    (HERE / "runs").mkdir(exist_ok=True)
    (HERE / "runs" / "checker_cheat_test.json").write_text(json.dumps(rows, default=str, indent=1))
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
