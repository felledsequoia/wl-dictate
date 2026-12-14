"""Final-phase measurement: Python (source, PyInstaller dist) vs Rust binary.

    uv run python utils/measure_port.py --rust PATH [--dist PATH] \\
        [--tray CMD...] [--only size,cli,worker,decode,e2e] [--runs N] [--out F]

Measures binary/install size, CLI cold start (median), worker time to ready
(median of warm boots), worker RSS and idle CPU, decode p50/p95 + WER on
the 320 LibriSpeech clips, and end-to-end live session timing. GPU phases
run only on a GPU that is idle right now (recorded); otherwise they are
marked "not verified". Writes JSON (stdout and --out); every number comes
from a command this script ran.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure_worker as mw

ROOT = Path(__file__).resolve().parent.parent
MAIN = Path("/mnt/nasirjones/py/wl-dictate")
PY = MAIN / ".venv/bin/python"  # has wldictate_native + onnxruntime
GPU_IDLE_UTIL = 5
GPU_IDLE_MIB = 500
NV = [
    "nvidia-smi",
    "--query-gpu=index,utilization.gpu,memory.used",
    "--format=csv,noheader,nounits",
]
BENCH = str(ROOT / "utils/bench_parakeet_port.py")
E2E = str(ROOT / "utils/live_session_e2e.py")


def gpu_state() -> dict:
    """Sample every GPU 3x; idle = util <= 5 % and < 500 MiB all samples."""
    seen: dict[int, list[tuple[int, int]]] = {}
    for _ in range(3):
        out = subprocess.run(NV, capture_output=True, text=True, check=False).stdout
        for ln in out.splitlines():
            i, u, m = (int(x) for x in ln.split(","))
            seen.setdefault(i, []).append((u, m))
        time.sleep(1)
    gpus = {
        i: {
            "util": [u for u, _ in s],
            "mib": [m for _, m in s],
            "idle": all(u <= GPU_IDLE_UTIL and m < GPU_IDLE_MIB for u, m in s),
        }
        for i, s in seen.items()
    }
    idle = [i for i, g in gpus.items() if g["idle"]]
    return {"gpus": gpus, "use": idle[0] if idle else None}


def wait_gpu(timeout_s: float) -> dict:
    """Poll until some GPU is idle (3 samples), up to ``timeout_s``."""
    end = time.monotonic() + timeout_s
    st = gpu_state()
    while st["use"] is None and time.monotonic() < end:
        time.sleep(20)
        st = gpu_state()
    return st


def loadavg() -> list[float]:
    return [float(x) for x in Path("/proc/loadavg").read_text().split()[:3]]


def du(p: Path) -> int:
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def targets(a) -> dict[str, list[str]]:
    t = {"python_src": [str(PY), str(ROOT / "wl_dictate.py")]}
    if a.dist and Path(a.dist).exists():
        t["python_dist"] = [a.dist]
    t["rust"] = [a.rust]
    return t


def size_phase(a, t) -> dict:
    out = {"rust_bytes": du(Path(a.rust))}
    if "python_dist" in t:
        out["python_dist_bytes"] = du(Path(a.dist))
    out["python_src_bytes"] = du(ROOT / "wl_dictate.py") + du(ROOT / "wldictate")
    out["python_venv_bytes"] = du(MAIN / ".venv")
    return out


def cli_phase(a, t) -> dict:
    flags = {"help": ["--help"], "check_models_json": ["--check-models", "--json"]}
    return {
        n: {k: mw.timed(c + f, a.cli_runs) for k, f in flags.items()}
        for n, c in t.items()
    }


def _pcts(secs: list[float]) -> dict:
    s = sorted(secs)
    return {
        "p50_ms": round(1000 * s[len(s) // 2], 1),
        "p95_ms": round(1000 * s[int(len(s) * 0.95)], 1),
    }


def decode_phase(gpu: dict, tmp: Path) -> dict:
    if gpu["use"] is None:
        return {"verified": False, "reason": "no idle GPU (nvidia-smi busy)"}
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu["use"])}
    res: dict = {
        "gpu": gpu["use"],
        "note": "ref = onnx-asr (pre-port Python); native = Rust engine crate "
        "(the one the binary links) via PyO3; the binary has no file-decode CLI",
    }
    files = {}
    for impl in ("ref", "native"):
        files[impl] = tmp / f"measure-{impl}.json"
        r = subprocess.run(
            [str(PY), BENCH, impl, str(files[impl])],
            env=env,
            capture_output=True,
            text=True,
            check=False,
            cwd=ROOT,
        )
        res[impl] = {"exit": r.returncode, "stderr_tail": r.stderr[-300:]}
    sc = subprocess.run(
        [
            "uv",
            "run",
            "--no-project",
            "--with",
            "numpy",
            "--with",
            "jiwer",
            "--with",
            "whisper-normalizer",
            "python",
            BENCH,
            "score",
            *map(str, files.values()),
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=ROOT,
        env=env,
    )
    res["score"] = sc.stdout.strip().splitlines() or sc.stderr[-300:]
    for impl, f in files.items():
        if f.exists():
            d = json.loads(f.read_text())
            per = _pcts([c["secs"] for c in d["clips"].values()])
            res[impl].update(meta=d["meta"], per_clip=per)
    return res


def _e2e_run(c: list[str], env: dict) -> dict:
    r = subprocess.run(
        [sys.executable, E2E, "--seconds", "20", "--", *c, "--worker"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    try:
        d = json.loads(r.stdout)
        tm = d["timing"]
        end = tm["speech_end_at"]  # approx: pacat buffering adds ~0.1 s
        return {
            "speech_end_to_last_commit_s": round(tm["commits"][-1] - end, 3),
            "stop_to_stopped_s": round(tm["stopped"] - tm["stop_sent"], 3),
            "commits": len(tm["commits"]),
            "errors": d["errors"],
        }
    except (ValueError, KeyError, IndexError):
        return {"failed": (r.stderr or r.stdout)[-200:]}


def _gpu_now(idx: int) -> str:
    q = [*NV[:1], f"--id={idx}", *NV[1:]]
    return subprocess.run(q, capture_output=True, text=True, check=False).stdout.strip()


def e2e_phase(a, t, gpu: dict) -> dict:
    """Interleaved rounds, so GPU contention hits all targets alike."""
    if gpu["use"] is None:
        return {"verified": False, "reason": "no idle GPU"}
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu["use"])}
    out: dict = {n: [] for n in t}
    for _ in range(a.e2e_runs):
        for n, c in t.items():
            before = _gpu_now(gpu["use"])
            r = _e2e_run(c, env)
            out[n].append(
                {**r, "gpu_before": before, "gpu_after": _gpu_now(gpu["use"])}
            )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rust", required=True)
    ap.add_argument("--dist", default=str(MAIN / "dist/wl-dictate"))
    ap.add_argument("--tray", nargs="*")
    ap.add_argument("--only", default="size,cli,worker,decode,e2e")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--cli-runs", type=int, default=7)
    ap.add_argument("--e2e-runs", type=int, default=2)
    ap.add_argument("--wait-gpu", type=float, default=0, help="seconds to wait")
    ap.add_argument("--out", default="measure_port.json")
    a = ap.parse_args()
    only, t = set(a.only.split(",")), targets(a)
    gpu = wait_gpu(a.wait_gpu)
    genv = {"CUDA_VISIBLE_DEVICES": str(gpu["use"])} if gpu["use"] is not None else {}
    res: dict = {"commands": t, "gpu": gpu, "loadavg_start": loadavg()}
    tmp = Path(os.environ.get("TMPDIR", "/tmp"))
    if "size" in only:
        res["size"] = size_phase(a, t)
    if "cli" in only:
        res["cli"] = cli_phase(a, t)
    if "worker" in only:
        res["worker"] = {n: mw.worker_bench(c, a.runs, genv) for n, c in t.items()}
    if "decode" in only:
        res["decode"] = decode_phase(gpu, tmp)
    if "e2e" in only:
        res["e2e"] = e2e_phase(a, t, gpu)
    res["loadavg_end"] = loadavg()
    res["gpu_after"] = gpu_state()
    res["tray"] = (
        mw.tray_bench(a.tray)
        if a.tray
        else {"verified": False, "reason": "no tray binary yet"}
    )
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
