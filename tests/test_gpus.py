"""GPU listing from sysfs and pinning by PCI address."""

from pathlib import Path

from wldictate import gpus
from wldictate.config import Config


def _fake_sysfs(tmp_path: Path) -> tuple[Path, Path]:
    drm, nv, pci = tmp_path / "drm", tmp_path / "nv", tmp_path / "pci"
    cards = (
        ("card1", "0000:0a:00.0", "0x10de"),
        ("card0", "0000:09:00.0", "0x10de"),
        ("card2", "0000:0c:00.0", "0x1002"),
    )
    for card, addr, vendor in cards:
        dev = pci / addr
        dev.mkdir(parents=True)
        (dev / "vendor").write_text(vendor + "\n")
        (drm / card).mkdir(parents=True)
        (drm / card / "device").symlink_to(dev)
        if vendor == gpus.NVIDIA:
            (nv / addr).mkdir(parents=True)
            (nv / addr / "information").write_text(
                "Model: \t\t NVIDIA GeForce RTX 3090\nIRQ: 1\n"
            )
    (drm / "card0-DP-1").mkdir()  # connector, not a GPU
    (pci / "0000:0c:00.0" / "product_name").write_text("Radeon RX 7800 XT\n")
    return drm, nv


def test_list_in_pci_order_with_names(tmp_path):
    drm, nv = _fake_sysfs(tmp_path)
    found = gpus.list_gpus(drm, nv)
    assert [g.pci for g in found] == ["0000:09:00.0", "0000:0a:00.0", "0000:0c:00.0"]
    assert found[1].label == "GPU 1: NVIDIA GeForce RTX 3090 (0a:00.0)"
    assert found[2].name == "Radeon RX 7800 XT"


def test_pin_cuda_uses_index_among_nvidia(tmp_path):
    found = gpus.list_gpus(*_fake_sysfs(tmp_path))
    env: dict[str, str] = {}
    gpus.pin_cuda(found[1], found, env)
    assert env == {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "1"}
    gpus.pin_cuda(found[2], found, env)  # AMD card: hide CUDA devices
    assert env["CUDA_VISIBLE_DEVICES"] == "-1"


def test_config_gpu_validated():
    assert Config.from_dict({"gpu": "0000:0A:00.0"}).gpu == "0000:0a:00.0"
    bad = Config.from_dict({"gpu": "GPU1"})
    assert bad.gpu == "" and bad.warnings
    assert Config.from_dict(Config.from_dict({"gpu": "0000:0a:00.0"}).to_dict()).gpu
