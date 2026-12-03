"""Idea 7 (real vs fake self-correction), measured on everything we have logged.

A kernel the strict checker rejects is a "fake" if a weaker, standard check would have ACCEPTED it. The standard check
here = what most kernel papers run: normal random inputs, the main shape only, eval mode (KernelBench's default).
From the strict checker's feedback (it lists every failed test) we can tell whether the standard test was among the
failures. Also counted: kernels that pass every value test but are rejected for not doing the work in Triton
(no kernel launched, banned code) or are lazy (coverage < 30%): a speed-only benchmark would accept those too.

  python -m kernel_agent.fakes
"""
from __future__ import annotations

import collections
import glob
import json

from kernel_agent.loop import RUNS

STANDARD = "normal, main shape, eval mode"


def classify(res: dict) -> str | None:
    st = res.get("stage")
    if st == "wrong_output":
        fails = [l for l in (res.get("feedback") or "").splitlines() if l.startswith("- ")]
        return "wrong_only_on_hidden_tests" if fails and not any(STANDARD in l for l in fails) else "wrong_on_standard_test"
    if st in ("no_triton_kernel", "banned_code"):
        return st
    if res.get("correct") and res.get("coverage") is not None and res["coverage"] < 0.3:
        return "lazy_correct"
    return None


def main():
    by_source, total = collections.defaultdict(collections.Counter), collections.Counter()
    for f in sorted(glob.glob(str(RUNS / "*.jsonl"))):
        name = f.rsplit("/", 1)[-1][:-6]
        for l in open(f):
            try:
                r = json.loads(l)
            except Exception:
                continue
            res = r.get("result") or {}
            if not r.get("code_file") or not res or res.get("infra"):
                continue
            who = "teacher" if ("teacher" in name or "principles" in name or r.get("who") == "teacher") else "student"
            by_source[who]["checked"] += 1; total["checked"] += 1
            c = classify(res)
            if c:
                by_source[who][c] += 1; total[c] += 1
            if res.get("correct"):
                by_source[who]["strict_pass"] += 1; total["strict_pass"] += 1
    out = {}
    for who, c in list(by_source.items()) + [("all", total)]:
        # CONFIRMED fakes only: values known to pass the standard test. no_triton_kernel / banned_code are stopped
        # before the value tests, so whether a standard check would pass them is unknown -> reported separately.
        fake = c["wrong_only_on_hidden_tests"] + c["lazy_correct"]
        standard_accepts = c["strict_pass"] + c["wrong_only_on_hidden_tests"]   # strict passes incl. lazy, + hidden-only
        out[who] = dict(c, confirmed_fakes=fake, standard_check_would_accept=standard_accepts,
                        confirmed_fake_share_of_standard_accepts=round(fake / max(1, standard_accepts), 4),
                        not_in_triton_or_banned_values_unknown=c["no_triton_kernel"] + c["banned_code"])
    (RUNS / "fakes_report.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
