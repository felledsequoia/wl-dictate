"""Python-vs-Rust contextual parity run against ``utils/llm_stub.py``.

    uv run python utils/ctx_parity.py NAME [live_session_e2e options...]

Starts a stub on a free port, runs the Python worker (``utils/py_worker_stub_url.py``
under the main venv) and the Rust release binary (``--rust BIN``, default
``$WLD_RUST_BIN``) through ``utils/live_session_e2e.py`` with the hyprctl/
wl-paste/grim shims, then compares commits, screen, errors, the stub request
log (headers + bodies, image bytes as length+hash) and the shim call log.
Results go to ``--out`` (default: scratch). Exit 1 on any difference.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
E2E = ROOT / "utils" / "live_session_e2e.py"
STUB = ROOT / "utils" / "llm_stub.py"
WRAPPER = ROOT / "utils" / "py_worker_stub_url.py"
VOLATILE_HEADERS = ()  # none: the bytes are compared too (raw)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def run_one(
    label: str, worker: list[str], out: Path, opts: list[str], faults: list[str]
) -> dict:
    port = free_port()
    log = out / f"{label}.requests.jsonl"
    shims = out / f"{label}.shims.jsonl"
    for f in (log, shims):
        f.unlink(missing_ok=True)
    stub = subprocess.Popen(
        [sys.executable, str(STUB), str(port), "--log", str(log)]
        + [x for f in faults for x in ("--fault", f)]
    )
    try:
        time.sleep(1.0)
        cmd = [sys.executable, str(E2E), *worker]
        cmd += ["--stub", str(port), "--shims", str(shims), *opts]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        (out / f"{label}.err").write_text(res.stderr)
        if res.returncode:
            raise SystemExit(f"{label} run failed:\n{res.stderr[-2000:]}")
        result = json.loads(res.stdout)
    finally:
        stub.kill()
    result["requests"] = lines(log)
    result["shims"] = lines(shims)
    (out / f"{label}.json").write_text(json.dumps(result, indent=1))
    return result


def lines(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines()]


def masked(req: dict) -> dict:
    h = {k: v for k, v in req["headers"].items() if k not in VOLATILE_HEADERS}
    return {**req, "headers": h}


def compare(py: dict, rs: dict) -> list[str]:
    diffs = []
    for k in ("commits", "errors", "screen", "exit"):
        if py[k] != rs[k]:
            diffs.append(f"{k}: py={py[k]!r} rs={rs[k]!r}")
    pr, rr = [masked(r) for r in py["requests"]], [masked(r) for r in rs["requests"]]
    key = lambda r: json.dumps(r, sort_keys=True)  # noqa: E731
    if sorted(map(key, pr)) != sorted(map(key, rr)):
        diffs.append(f"requests differ (py {len(pr)}, rs {len(rr)})")
        for a, b in zip(sorted(map(key, pr)), sorted(map(key, rr)), strict=False):
            if a != b:
                diffs.append(f"  py {a[:600]}\n  rs {b[:600]}")
                break
    elif list(map(key, pr)) != list(map(key, rr)):
        diffs.append("requests: same set, different order")
    sk = lambda r: json.dumps(r, sort_keys=True)  # noqa: E731
    if sorted(map(sk, py["shims"])) != sorted(map(sk, rs["shims"])):
        diffs.append(
            f"shim calls differ (py {len(py['shims'])}, rs {len(rs['shims'])})"
        )
    return diffs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--rust", default=os.environ.get("WLD_RUST_BIN"))
    ap.add_argument("--py", default=os.environ.get("WLD_PY"), help="main-venv python")
    ap.add_argument(
        "--fault", action="append", default=[], help="KIND:WORD, see llm_stub"
    )
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--out", default=os.environ.get("WLD_OUT"))
    a, opts = ap.parse_known_args()
    if not (a.rust and a.py and a.out):
        raise SystemExit("set --rust/--py/--out (or WLD_RUST_BIN/WLD_PY/WLD_OUT)")
    out = Path(a.out) / a.name
    out.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, a.retries + 1):
        py = run_one("py", [a.py, str(WRAPPER)], out, opts, a.fault)
        rs = run_one("rs", [a.rust], out, opts, a.fault)
        if py["commits"] == rs["commits"]:
            break
        # The commit events are the dictated words, before any transform: a
        # difference means the two workers heard different segmentations
        # (a loaded machine, ASR timing), not a transform divergence.
        print(f"attempt {attempt}: different dictated commits, rerunning")
    diffs = compare(py, rs)
    print(
        f"{a.name}: commits py={len(py['commits'])} rs={len(rs['commits'])}, "
        f"requests py={len(py['requests'])} rs={len(rs['requests'])}, "
        f"shim calls py={len(py['shims'])} rs={len(rs['shims'])}"
    )
    print("IDENTICAL" if not diffs else "DIFFERENT")
    for d in diffs:
        print(" ", d)
    return 1 if diffs else 0


if __name__ == "__main__":
    sys.exit(main())
