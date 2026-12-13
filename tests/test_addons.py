"""Add-on install: checksum gate, atomic install, unsafe-path refusal."""

import hashlib
import zipfile
from pathlib import Path

import sys

import pytest

from wldictate import addon_setup, addons


def _wheel(tmp_path: Path, members: dict[str, bytes], name="pkg-1.0-py3-none-any.whl"):
    path = tmp_path / name
    with zipfile.ZipFile(path, "w") as zf:
        for member, data in members.items():
            zf.writestr(member, data)
    data = path.read_bytes()
    return addons.Wheel(path.as_uri(), hashlib.sha256(data).hexdigest(), len(data))


@pytest.fixture(autouse=True)
def data_home(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))


def test_site_addon_unpacks_and_marks_installed(tmp_path):
    wheel = _wheel(tmp_path, {"demo_mod/__init__.py": b"X = 1\n"})
    addon = addons.AddOn("demo", "1", (wheel,))
    seen = []
    path = addons.install(addon, lambda n, d, t: seen.append((d, t)))
    assert (path / "site" / "demo_mod" / "__init__.py").read_text() == "X = 1\n"
    assert addons.installed(addon)
    assert seen[-1] == (wheel.size, wheel.size)
    assert addons.install(addon) == path  # second call: no download


def test_member_addon_checks_member_hash(tmp_path):
    lib = b"\x7fELF fake provider"
    wheel = _wheel(tmp_path, {"pkg/capi/libx.so": lib, "pkg/other.py": b""})
    good = addons.AddOn(
        "m", "1", (wheel,), (("pkg/capi/libx.so", hashlib.sha256(lib).hexdigest()),)
    )
    assert (addons.install(good) / "libx.so").read_bytes() == lib

    bad = addons.AddOn("m", "2", (wheel,), (("pkg/capi/libx.so", "0" * 64),))
    with pytest.raises(addons.AddOnError, match="after unpack"):
        addons.install(bad)
    assert not addons.addon_dir(bad).exists()


def test_wheel_hash_mismatch_installs_nothing(tmp_path):
    wheel = _wheel(tmp_path, {"m/__init__.py": b""})
    tampered = addons.Wheel(wheel.url, "f" * 64, wheel.size)
    addon = addons.AddOn("t", "1", (tampered,))
    with pytest.raises(addons.AddOnError, match="sha256 mismatch"):
        addons.install(addon)
    assert not addons.installed(addon)
    assert not any(p.name.startswith(".t-") for p in addons.root().iterdir())


def test_path_traversal_member_is_refused(tmp_path):
    wheel = _wheel(tmp_path, {"../evil.py": b"boom"})
    with pytest.raises(addons.AddOnError, match="unsafe path"):
        addons.install(addons.AddOn("e", "1", (wheel,)))
    assert not (tmp_path / "data" / "wl-dictate" / "evil.py").exists()


def test_download_retries_then_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(addons.time, "sleep", lambda s: None)
    missing = addons.Wheel((tmp_path / "nope.whl").as_uri(), "0" * 64, 1)
    with pytest.raises(addons.AddOnError, match=r"download of nope\.whl failed"):
        addons.install(addons.AddOn("r", "1", (missing,)))


def test_pinned_addons_match_the_lockfile():
    lock = (Path(__file__).resolve().parents[1] / "uv.lock").read_text()
    for addon in (addons.CUDA, addons.WHISPER, addons.HANDSFREE):
        for wheel in addon.wheels:
            assert wheel.url in lock and wheel.sha256 in lock, wheel.filename


def test_source_runs_never_download(monkeypatch):
    monkeypatch.setattr(addons, "install", lambda *a, **k: pytest.fail("downloaded"))
    assert addon_setup.ensure_cuda(print) is True
    addon_setup.ensure_whisper(print)
    addon_setup.ensure_handsfree(print)


def test_handsfree_engine_download_failure_is_handsfree_unavailable(monkeypatch):
    from wldictate import handsfree

    def fail(log):
        raise addons.AddOnError("sha256 mismatch")

    monkeypatch.setattr(addon_setup, "ensure_handsfree", fail)
    with pytest.raises(handsfree.HandsFreeUnavailable, match="engine download failed"):
        handsfree.build_spotter(object(), print)


def test_frozen_handsfree_installs_and_imports_from_site(tmp_path, monkeypatch):
    site = tmp_path / "handsfree" / "site"
    (site / "fake_kws_mod").mkdir(parents=True)
    (site / "fake_kws_mod" / "__init__.py").write_text("X = 1\n")
    monkeypatch.setattr(addons, "frozen", lambda: True)
    monkeypatch.setattr(addon_setup, "_install", lambda addon, label, log: site.parent)
    monkeypatch.setattr(sys, "path", list(sys.path))
    addon_setup._ensure_site(
        addons.HANDSFREE, "wake word engine", "fake_kws_mod", print
    )
    import fake_kws_mod

    assert fake_kws_mod.X == 1 and sys.path[0] == str(site)
