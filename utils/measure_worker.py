"""Process helpers for utils/measure_port.py: worker boot, RSS, idle CPU."""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import tempfile
import threading
import time
from pathlib import Path

READY_TIMEOUT_S = 180.0
SETTLE_S = 2.0
IDLE_S = 10.0
CLK_TCK = os.sysconf("SC_CLK_TCK")


def median(xs: list[float]) -> float:
    return round(statistics.median(xs), 3)


def timed(cmd: list[str], runs: int, env: dict | None = None) -> dict:
    """Wall time of ``cmd`` to exit, ``runs`` times (first run included)."""
    ts, codes = [], set()
    for _ in range(runs):
        t0 = time.perf_counter()
        r = subprocess.run(cmd, capture_output=True, env=env, check=False)
        ts.append(time.perf_counter() - t0)
        codes.add(r.returncode)
    return {
        "median_s": median(ts),
        "all_s": [round(t, 3) for t in ts],
        "exit": sorted(codes),
    }


def worker_env(home: Path, extra: dict | None = None) -> dict:
    (home / "wl-dictate").mkdir(parents=True, exist_ok=True)
    cfg = {
        "engine": "parakeet",
        "hands_free": {"wake_word": False},
        "contextual": {"enabled": False},
        "audio": {"persistent_capture": False},
    }
    (home / "wl-dictate" / "config.json").write_text(json.dumps(cfg))
    return {
        **os.environ,
        "XDG_CONFIG_HOME": str(home),
        "WL_DICTATE_EMIT": "stdout",
        "WL_DICTATE_NO_AUTOSELECT": "1",
        "HF_HUB_OFFLINE": "1",
        **(extra or {}),
    }


def tree_pids(root: int) -> list[int]:
    """``root`` plus all live descendants (PyInstaller forks a child)."""
    kids: dict[int, list[int]] = {}
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            ppid = int((d / "stat").read_text().rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            continue
        kids.setdefault(ppid, []).append(int(d.name))
    out, todo = [], [root]
    while todo:
        p = todo.pop()
        out.append(p)
        todo.extend(kids.get(p, []))
    return out


def rss_mib(root: int) -> float:
    total_kb = 0
    for pid in tree_pids(root):
        try:
            for line in Path(f"/proc/{pid}/status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    total_kb += int(line.split()[1])
        except OSError:
            pass
    return round(total_kb / 1024, 1)


def cpu_ticks(root: int) -> int:
    total = 0
    for pid in tree_pids(root):
        try:
            f = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
            total += int(f[11]) + int(f[12])  # utime + stime
        except (OSError, IndexError):
            pass
    return total


def boot_worker(
    cmd: list[str], extra_env: dict | None = None, probe: bool = False
) -> dict:
    """Spawn ``cmd --worker``; time to ready; optionally RSS + idle CPU."""
    home = Path(tempfile.mkdtemp(prefix="wld-measure-"))
    env = worker_env(home, extra_env)
    t0 = time.monotonic()
    p = subprocess.Popen(
        [*cmd, "--worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        env=env,
    )
    ready = threading.Event()
    threading.Thread(target=_watch, args=(p, ready), daemon=True).start()
    res: dict = {"ready": ready.wait(READY_TIMEOUT_S)}
    res["ready_s"] = round(time.monotonic() - t0, 3)
    if probe and res["ready"]:
        time.sleep(SETTLE_S)
        res["rss_mib"] = rss_mib(p.pid)
        c0, t1 = cpu_ticks(p.pid), time.monotonic()
        time.sleep(IDLE_S)
        dt = time.monotonic() - t1
        res["idle_cpu_pct"] = round(100 * (cpu_ticks(p.pid) - c0) / CLK_TCK / dt, 2)
    try:
        assert p.stdin is not None
        p.stdin.write('{"cmd": "quit"}\n')
        p.stdin.flush()
        res["exit"] = p.wait(30)
    except (OSError, subprocess.TimeoutExpired):
        p.kill()
        res["exit"] = "killed"
    return res


def _watch(p: subprocess.Popen, ready: threading.Event) -> None:
    assert p.stdout is not None
    for line in p.stdout:
        if line.startswith("{") and json.loads(line).get("ev") == "ready":
            ready.set()


def worker_bench(cmd: list[str], runs: int, extra_env: dict | None) -> dict:
    """One unmeasured warm-up boot, then ``runs`` boots; last one probed."""
    boot_worker(cmd, extra_env)
    boots = [boot_worker(cmd, extra_env, probe=(i == runs - 1)) for i in range(runs)]
    ok = [b for b in boots if b["ready"]]
    out = {
        "runs": boots,
        "ready_median_s": median([b["ready_s"] for b in ok]) if ok else None,
    }
    for k in ("rss_mib", "idle_cpu_pct"):
        out[k] = boots[-1].get(k)
    return out


def tray_bench(cmd: list[str]) -> dict:
    """Tray RSS after 5 s. NOT VERIFIED: tray binary is not ported yet."""
    p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(5.0)
        return {"verified": False, "rss_mib": rss_mib(p.pid), "toggle_ms": None}
    finally:
        p.terminate()
