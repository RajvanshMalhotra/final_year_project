"""Compare every result against the single-device baseline: python -m parallel.compare"""
import json
import pathlib
import sys

TOLERANCE = 1e-3  # largest allowed loss difference at any step


def main() -> None:
    out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "results/W2")
    base = json.loads((out / "single.json").read_text())
    ok = True
    print(f"{'method':22}{'procs':>6}{'max loss diff':>16}  verdict")
    for path in sorted(out.glob("*.json")):
        r = json.loads(path.read_text())
        same = all(r[k] == base[k] for k in
                   ("model", "seq_len", "global_batch_tokens", "precision", "settings"))
        diff = max(abs(a - b) for a, b in zip(r["losses"], base["losses"]))
        passed = same and diff <= TOLERANCE and r["weights_identical_on_all_ranks"]
        ok &= passed
        verdict = "PASS" if passed else ("FAIL" if same else "FAIL (different settings)")
        print(f"{r['method']:22}{r['hardware']['processes']:>6}{diff:>16.2e}  {verdict}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
