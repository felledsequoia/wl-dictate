"""parakeet.cpp + Vulkan backend: word mapping, backend choice, add-on pins."""

import hashlib
import io
import tarfile
from pathlib import Path

import pytest

from wldictate import addon_setup, addons
from wldictate.config import Config
from wldictate.parakeet_cpp import doc_to_words


def test_words_get_leading_space_and_spoken_end():
    # parakeet.cpp ends a word at the next word's start; the late "." token
    # (1.60) must not stretch "gospel." into the pause.
    doc = {
        "frame_sec": 0.08,
        "words": [
            {"w": "we", "start": 0.32, "end": 0.72, "conf": 0.98},
            {"w": "gospel.", "start": 0.72, "end": 2.40, "conf": 0.9},
        ],
        "tokens": [
            {"id": 1, "t": 0.32, "conf": 1.0},
            {"id": 2, "t": 0.72, "conf": 1.0},
            {"id": 3, "t": 0.88, "conf": 1.0},
            {"id": 4, "t": 1.60, "conf": 1.0},
        ],
    }
    words = doc_to_words(doc)
    assert [w.text for w in words] == [" we", " gospel."]
    assert words[0].end == pytest.approx(0.40)
    assert words[1].end == pytest.approx(0.96)
    assert words[1].prob == pytest.approx(0.9)


def test_word_of_only_punctuation_keeps_its_start():
    doc = {"words": [{"w": "?", "start": 1.0, "end": 1.5}], "tokens": [{"t": 1.0}]}
    (word,) = doc_to_words(doc)
    assert word.start == 1.0 and word.end == pytest.approx(1.08)


@pytest.mark.parametrize(
    ("device", "nvidia", "amd", "loader", "expected"),
    [
        ("auto", True, False, True, "cuda"),
        ("auto", True, True, True, "cuda"),
        ("auto", False, True, True, "vulkan"),
        ("auto", False, True, False, "cpu"),
        ("auto", False, False, True, "cpu"),
        ("vulkan", True, False, True, "vulkan"),
        ("cpu", True, True, True, "cpu"),
        ("cuda", False, True, True, "cuda"),
    ],
)
def test_parakeet_backend(monkeypatch, device, nvidia, amd, loader, expected):
    monkeypatch.setattr(addon_setup, "nvidia_gpu_present", lambda: nvidia)
    monkeypatch.setattr(addon_setup, "amd_gpu_present", lambda: amd)
    monkeypatch.setattr(addon_setup, "vulkan_loader_present", lambda: loader)
    assert addon_setup.parakeet_backend(device) == expected


def test_amd_gpu_detected_from_sysfs(tmp_path, monkeypatch):
    for card, vendor in (("card0", "0x10de"), ("card1", "0x1002")):
        d = tmp_path / card / "device"
        d.mkdir(parents=True)
        (d / "vendor").write_text(vendor + "\n")
    monkeypatch.setattr(addon_setup, "_DRM", tmp_path)
    assert addon_setup.amd_gpu_present()
    (tmp_path / "card1" / "device" / "vendor").write_text("0x8086\n")
    assert not addon_setup.amd_gpu_present()


def test_gguf_pins_cover_both_precisions():
    for model in ("nemo-parakeet-tdt-0.6b-v2", "nemo-parakeet-tdt-0.6b-v3"):
        for precision in ("f16", "q8_0"):
            addon = addons.gguf_model(model, precision)
            (wheel,) = addon.wheels
            assert wheel.filename.endswith(f"-{precision}.gguf")
            assert "/resolve/" in wheel.url and len(wheel.sha256) == 64
    with pytest.raises(addons.AddOnError, match="no Vulkan build"):
        addons.gguf_model("some-other-model", "f16")


def test_tarball_member_and_plain_file_install(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    lib = b"\x7fELF fake libparakeet"
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        info = tarfile.TarInfo("pk/libparakeet.so")
        info.size = len(lib)
        tf.addfile(info, io.BytesIO(lib))
    tar = tmp_path / "pk.tar.gz"
    tar.write_bytes(buf.getvalue())
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"GGUF weights")

    def pin(path: Path) -> addons.Wheel:
        data = path.read_bytes()
        return addons.Wheel(path.as_uri(), hashlib.sha256(data).hexdigest(), len(data))

    lib_sha = hashlib.sha256(lib).hexdigest()
    vk = addons.AddOn("vk", "1", (pin(tar),), (("pk/libparakeet.so", lib_sha),))
    assert (addons.install(vk) / "libparakeet.so").read_bytes() == lib
    model = addons.AddOn("gguf-m", "1", (pin(gguf),))
    assert (addons.install(model) / "m.gguf").read_bytes() == b"GGUF weights"


def test_config_accepts_vulkan_and_precision():
    cfg = Config.from_dict({"device": "vulkan", "vulkan_precision": "q8_0"})
    assert (cfg.device, cfg.vulkan_precision, cfg.warnings) == ("vulkan", "q8_0", [])
    bad = Config.from_dict({"vulkan_precision": "q4"})
    assert bad.vulkan_precision == "f16" and bad.warnings
    assert Config.from_dict(cfg.to_dict()).vulkan_precision == "q8_0"


def test_chosen_gpu_vendor_drives_auto(monkeypatch):
    monkeypatch.setattr(addon_setup, "nvidia_gpu_present", lambda: True)
    monkeypatch.setattr(addon_setup, "vulkan_loader_present", lambda: True)
    assert addon_setup.parakeet_backend("auto", "0x1002") == "vulkan"
    assert addon_setup.parakeet_backend("auto", "0x10de") == "cuda"
