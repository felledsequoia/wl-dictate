"""Parity for Parakeet model resolution (docs/rust-port-harness.md):
Rust wldictate-engines::{hf, parakeet_models} vs onnx-asr +
huggingface_hub, against a local fake Hub. Both must build the same
cache (refs, snapshot links, blobs) and each must read the other's."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

import wldictate_native as native

REPO = "istupakov/parakeet-tdt-0.6b-v2-onnx"
OTHER = "someone/my-tdt"
COMMIT = "0123456789abcdef0123456789abcdef01234567"
_LFS = b"\x00onnx" * 1000


def _files(model_type: str) -> dict[str, bytes]:
    return {
        "config.json": json.dumps(
            {"model_type": model_type, "features_size": 128}
        ).encode(),
        "encoder-model.onnx": _LFS,
        "encoder-model.onnx.data": _LFS * 2,
        "decoder_joint-model.onnx": _LFS + b"d",
        "vocab.txt": b"a 0\n<blk> 1\n",
        "README.md": b"not wanted",
        "sub/other.onnx": b"not wanted",
    }


REPOS = {
    REPO: _files("nemo-conformer-tdt"),
    OTHER: _files("nemo-conformer-tdt"),
    "x/ctc": _files("nemo-conformer-ctc"),
}


def _etag(data: bytes, lfs: bool) -> str:
    return hashlib.sha256(data).hexdigest() if lfs else hashlib.sha1(data).hexdigest()


class _Hub(BaseHTTPRequestHandler):
    def log_message(self, *a):  # quiet
        pass

    def _route(self):
        path = self.path.split("?")[0]
        if path.startswith("/api/models/") and "/tree/" in path:
            repo = path[len("/api/models/") :].split("/tree/")[0]
            if repo not in REPOS:
                return 404, {}, b"[]"
            entries = []
            for f, data in REPOS[repo].items():
                lfs = f.endswith((".onnx", ".data"))
                e = {
                    "type": "file",
                    "path": f,
                    "size": len(data),
                    "oid": _etag(data, False),
                }
                if lfs:
                    e["lfs"] = {
                        "oid": _etag(data, True),
                        "size": len(data),
                        "pointerSize": 130,
                    }
                entries.append(e)
            return (
                200,
                {"Content-Type": "application/json"},
                json.dumps(entries).encode(),
            )
        if path.startswith("/api/models/"):
            repo = path[len("/api/models/") :].split("/revision/")[0]
            if repo not in REPOS:
                return 404, {}, b"{}"
            body = {
                "id": repo,
                "sha": COMMIT,
                "siblings": [{"rfilename": f} for f in REPOS[repo]],
            }
            return (
                200,
                {"Content-Type": "application/json", "X-Repo-Commit": COMMIT},
                json.dumps(body).encode(),
            )
        if "/resolve/" in path:
            repo, rest = path[1:].split("/resolve/")
            name = rest.split("/", 1)[1]
            data = REPOS.get(repo, {}).get(name)
            if data is None:
                return 404, {}, b""
            lfs = name.endswith((".onnx", ".data"))
            head = {
                "X-Repo-Commit": COMMIT,
                "ETag": f'"{_etag(data, lfs)}"',
                "Content-Length": str(len(data)),
            }
            if lfs:
                head["X-Linked-Etag"] = head.pop("ETag")
                head["X-Linked-Size"] = str(len(data))
                head["Location"] = (
                    f"http://{self.headers['Host']}/cdn/{repo}/{name}"  # absolute, like the CDN
                )
                return 302, head, b""
            return 200, head, data
        if path.startswith("/cdn/"):
            repo_name = path[len("/cdn/") :]
            for repo, files in REPOS.items():
                if repo_name.startswith(repo + "/"):
                    data = files[repo_name[len(repo) + 1 :]]
                    return (
                        200,
                        {"Content-Length": str(len(data)), "ETag": '"cdn"'},
                        data,
                    )
        return 404, {}, b""

    def _send(self, body: bool):
        code, head, data = self._route()
        self.send_response(code)
        for k, v in head.items():
            self.send_header(k, v)
        if "Content-Length" not in head:
            self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if body:
            self.wfile.write(data)

    def do_GET(self):
        self._send(True)

    def do_HEAD(self):
        self._send(False)


@pytest.fixture(scope="module")
def hub():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Hub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


_PY = """
import json, sys
from onnx_asr.model_specs import create_asr_resolver
try:
    r = create_asr_resolver(sys.argv[1]).resolve_model()
    print(json.dumps({k: str(v) for k, v in r.items()}))
except Exception as e:
    print(json.dumps({"error": type(e).__name__}))
"""

_RS = """
import json, sys
import wldictate_native as n
try:
    print(json.dumps({k: str(v) for k, v in n.parakeet_model_files(sys.argv[1])}))
except Exception as e:
    print(json.dumps({"error": type(e).__name__}))
"""


def _resolve(code, model, cache, endpoint, offline=False):
    env = {**os.environ, "HF_HUB_CACHE": str(cache), "HF_ENDPOINT": endpoint}
    env.pop("HF_HUB_OFFLINE", None)
    env.pop("TRANSFORMERS_OFFLINE", None)
    if offline:
        env["HF_HUB_OFFLINE"] = "1"
    out = subprocess.run(
        [sys.executable, "-c", code, model],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    return json.loads(out.stdout.strip().splitlines()[-1])


def _tree(cache: Path) -> dict:
    out = {}
    for p in sorted(cache.rglob("*")):
        rel = p.relative_to(cache).as_posix()
        # huggingface_hub extras the Rust side does not write.
        if (
            rel.split("/")[1:2] == ["trees"]
            or rel.startswith(".locks")
            or rel == "CACHEDIR.TAG"
        ):
            continue
        if p.is_symlink():
            out[rel] = ("link", os.readlink(p))
        elif p.is_file():
            out[rel] = ("file", p.read_bytes())
    return out


def _rel(result: dict, cache: Path) -> dict:
    return {k: v.replace(str(cache), "<C>") for k, v in result.items()}


@pytest.mark.parametrize("model", ["nemo-parakeet-tdt-0.6b-v2", OTHER])
def test_download_builds_same_cache(tmp_path, hub, model):
    py = _resolve(_PY, model, tmp_path / "py", hub)
    rs = _resolve(_RS, model, tmp_path / "rs", hub)
    assert "error" not in py, py
    assert _rel(rs, tmp_path / "rs") == _rel(py, tmp_path / "py")
    assert _tree(tmp_path / "rs") == _tree(tmp_path / "py")


@pytest.mark.parametrize(
    "first,second",
    [(_RS, _PY), (_PY, _RS)],
    ids=["rust-then-python", "python-then-rust"],
)
def test_each_reads_the_others_cache_offline(tmp_path, hub, first, second):
    model = "nemo-parakeet-tdt-0.6b-v2"
    a = _resolve(first, model, tmp_path, hub)
    b = _resolve(second, model, tmp_path, "http://127.0.0.1:9", offline=True)
    assert a == b and "error" not in a


def test_errors_alike(tmp_path, hub):
    for model in ["x/ctc", "no/such-repo"]:
        py = _resolve(_PY, model, tmp_path / "py", hub)
        rs = _resolve(_RS, model, tmp_path / "rs", hub)
        assert "error" in py and "error" in rs, (model, py, rs)
    py = _resolve(_PY, "nemo-parakeet-tdt-0.6b-v3", tmp_path / "py2", hub, offline=True)
    rs = _resolve(_RS, "nemo-parakeet-tdt-0.6b-v3", tmp_path / "rs2", hub, offline=True)
    assert "error" in py and "error" in rs


def test_real_cache_offline_same_paths():
    from onnx_asr.model_specs import create_asr_resolver

    model = "nemo-parakeet-tdt-0.6b-v2"
    try:
        os.environ["HF_HUB_OFFLINE"] = "1"
        want = create_asr_resolver(model).resolve_model()
    except Exception:
        pytest.skip("model not in the local cache")
    finally:
        os.environ.pop("HF_HUB_OFFLINE", None)
    got = {k: Path(v) for k, v in native.parakeet_model_files(model)}
    assert got == want
