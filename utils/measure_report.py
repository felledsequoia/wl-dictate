"""Render measure_port.py JSON results as a markdown table.

    uv run python utils/measure_report.py main.json [e2e.json]

The optional second file replaces the ``e2e`` section (e2e is re-run on its
own, interleaved). Output goes to stdout.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

T = ("python_src", "python_dist", "rust")
MIB = 1048576


def row(name: str, vals: list) -> str:
    return f"| {name} | " + " | ".join(str(v) for v in vals) + " |"


def med(xs: list[float]) -> float:
    return round(statistics.median(xs), 2)


def main(argv: list[str]) -> int:
    d = json.loads(Path(argv[0]).read_text())
    if len(argv) > 1:
        d["e2e"] = json.loads(Path(argv[1]).read_text())["e2e"]
    s, c, w = d["size"], d["cli"], d["worker"]
    out = ["| | Python source | Python PyInstaller | Rust |", "|---|---|---|---|"]
    out.append(
        row(
            "Binary (MiB)",
            [
                "n/a",
                round(s["python_dist_bytes"] / MIB, 1),
                round(s["rust_bytes"] / MIB, 1),
            ],
        )
    )
    out.append(
        row(
            "Install: code / venv (MiB)",
            [
                f"{s['python_src_bytes'] / MIB:.1f} / {s['python_venv_bytes'] / MIB:.0f}",
                "(in binary)",
                "(in binary)",
            ],
        )
    )
    for k, label in (
        ("help", "--help median (s)"),
        ("check_models_json", "--check-models --json median (s)"),
    ):
        out.append(row(label, [c[t][k]["median_s"] for t in T]))
    out.append(row("Worker ready median (s)", [w[t]["ready_median_s"] for t in T]))
    out.append(row("Worker RSS at ready (MiB)", [w[t]["rss_mib"] for t in T]))
    out.append(row("Worker idle CPU 10 s (%)", [w[t]["idle_cpu_pct"] for t in T]))
    e = d.get("e2e", {})
    if "python_src" in e:
        for key, label in (
            (
                "speech_end_to_last_commit_s",
                "E2E speech end to last commit, median (s)",
            ),
            ("stop_to_stopped_s", "E2E stop to stopped, median (s)"),
        ):
            out.append(row(label, [med([r[key] for r in e[t] if key in r]) for t in T]))
    dec = d["decode"]
    if "ref" in dec:
        out += [
            "",
            "| Decode (GPU %s) | ref (onnx-asr, Python) | native (Rust engine) |"
            % dec["gpu"],
            "|---|---|---|",
        ]
        for sec in ("2", "5", "10", "20"):
            vals = [
                f"{dec[i]['meta']['latency_ms'][sec]['p50']} / {dec[i]['meta']['latency_ms'][sec]['p95']}"
                for i in ("ref", "native")
            ]
            out.append(row(f"{sec} s window p50 / p95 (ms)", vals))
        out.append(
            row(
                "per-clip p50 / p95 (ms), 320 clips",
                [
                    f"{dec[i]['per_clip']['p50_ms']} / {dec[i]['per_clip']['p95_ms']}"
                    for i in ("ref", "native")
                ],
            )
        )
        out.append(
            row("WER", [x.split("WER ")[1].split("%")[0] + " %" for x in dec["score"]])
        )
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
