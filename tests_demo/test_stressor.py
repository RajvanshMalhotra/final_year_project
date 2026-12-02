import json
import os
import signal
import subprocess
import sys
import time

from demo.config import ROOT
from demo.stressor import LEVELS, bytes_to_add, level_at


def _run(*args, timeout=20):
    p = subprocess.run([sys.executable, "-m", "demo.stressor", "--device", "cpu", *args],
                       cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    return [json.loads(l) for l in p.stdout.splitlines() if l.strip()], p.returncode


def test_ramp_climbs_one_level_per_step_and_stops_at_3():
    assert [level_at(t, None, 10) for t in (0, 9.9, 10, 25, 999)] == [1, 1, 2, 3, 3]
    assert level_at(500, 2, 10) == 2          # a fixed level never changes


def test_levels_get_harder():
    duties = [LEVELS[i][0] for i in (1, 2, 3)]
    mems = [LEVELS[i][1] for i in (1, 2, 3)]
    assert duties == sorted(duties) and mems == sorted(mems)


def test_memory_never_goes_past_the_cap():
    total = 1000
    assert bytes_to_add(used=0, total=total, target=0.8, cap=0.9, chunk=300) == 300
    assert bytes_to_add(used=700, total=total, target=0.8, cap=0.9, chunk=300) == 100
    assert bytes_to_add(used=0, total=total, target=0.99, cap=0.5, chunk=10**9) == 500   # cap wins
    assert bytes_to_add(used=950, total=total, target=0.99, cap=0.9, chunk=300) == 0
    assert bytes_to_add(used=0, total=total, target=0.99, cap=1.5, chunk=10**9) <= 970   # cap clamped


def test_stops_by_itself_after_max_seconds_and_reports():
    t0 = time.time()
    lines, code = _run("--level", "1", "--max-s", "1.5", "--cpu-budget-mb", "16")
    assert code == 0 and time.time() - t0 < 10
    assert any("level" in l and l["level"] == 1 for l in lines)
    assert lines[-1]["stopped"] == "time limit"


def _wait_for_output(path, timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        if os.path.exists(path) and os.path.getsize(path) > 0:
            return
        time.sleep(0.1)
    raise AssertionError("stressor printed nothing")


def test_stops_when_its_parent_dies():
    # parent = a python process that starts the stressor and then sleeps; we kill the parent
    code = ("import subprocess,sys,time;"
            "p=subprocess.Popen([sys.executable,'-m','demo.stressor','--device','cpu','--level','1',"
            "'--max-s','60','--cpu-budget-mb','16'],stdout=open(sys.argv[1],'w'));"
            "print(p.pid,flush=True);time.sleep(60)")
    out = os.path.join(ROOT, "demo", "runs", "test-stressor-parent.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    parent = subprocess.Popen([sys.executable, "-c", code, out], cwd=ROOT, stdout=subprocess.PIPE, text=True)
    child = int(parent.stdout.readline())
    _wait_for_output(out)  # signal handlers are set once the first line is out (torch import can take >1.5 s)
    parent.send_signal(signal.SIGKILL)
    parent.wait()
    end = time.time() + 10
    while time.time() < end:
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            break
        time.sleep(0.2)
    else:
        os.kill(child, signal.SIGKILL)
        raise AssertionError("stressor kept running after its parent died")
    with open(out) as f:
        last = [json.loads(l) for l in f if l.strip()][-1]
    os.remove(out)
    assert last["stopped"] == "parent gone"


def test_sigterm_stops_cleanly():
    p = subprocess.Popen([sys.executable, "-m", "demo.stressor", "--device", "cpu", "--level", "2",
                          "--max-s", "60", "--cpu-budget-mb", "16"], cwd=ROOT, stdout=subprocess.PIPE, text=True)
    first = p.stdout.readline()  # handlers are set once the first line is out
    p.terminate()
    out, _ = p.communicate(timeout=10)
    last = [json.loads(l) for l in (first + out).splitlines() if l.strip()][-1]
    assert last["stopped"] == "stopped by user"
