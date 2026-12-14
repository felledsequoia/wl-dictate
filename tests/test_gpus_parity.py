"""Parity for the gpus port (docs/rust-port-harness.md): the machine's real
sysfs, and fake trees with the edge cases (broken links, missing vendor,
upper-case addresses, empty names, connectors, non-PCI devices)."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.py_reference import gpus as ref
from wldictate import gpus


def _same(got: list, want: list) -> None:
    assert [(g.index, g.pci, g.vendor, g.name, g.label) for g in got] == [
        (g.index, g.pci, g.vendor, g.name, g.label) for g in want
    ]


def test_real_machine():
    _same(gpus.list_gpus(), ref.list_gpus())


def _card(drm: Path, pci_root: Path, card: str, addr: str, vendor: str | None) -> Path:
    dev = pci_root / addr
    dev.mkdir(parents=True, exist_ok=True)
    if vendor is not None:
        (dev / "vendor").write_text(vendor)
    (drm / card).mkdir(parents=True)
    (drm / card / "device").symlink_to(dev)
    return dev


@pytest.fixture
def tree(tmp_path):
    drm, nv, pci = tmp_path / "drm", tmp_path / "nv", tmp_path / "pci"
    drm.mkdir()
    _card(drm, pci, "card3", "0000:0A:00.0", "0X10DE\n")  # upper case
    _card(drm, pci, "card1", "0000:01:00.0", "0x1002\n")
    (pci / "0000:01:00.0" / "product_name").write_text("  \n")  # empty name
    _card(drm, pci, "card2", "0000:02:00.0", None)  # no vendor file
    _card(drm, pci, "card4", "platform-gpu", "0x8086\n")  # not PCI
    _card(drm, pci, "card5", "0000:05:00.0", "0x8086")
    _card(drm, pci, "card06", "0000:06:00.0", "0xabcd\n")
    (drm / "card7").mkdir()
    (drm / "card7" / "device").symlink_to(tmp_path / "missing")  # broken
    (drm / "card0-DP-1").mkdir()
    (drm / "renderD128").mkdir()
    for addr, text in [
        ("0000:0a:00.0", "IRQ: 1\nModel:\t \n"),  # Model empty -> fallback
        ("0000:05:00.0", "Model:  Arc A770 \r\nBus Type: PCIe\n"),
    ]:
        (nv / addr).mkdir(parents=True)
        (nv / addr / "information").write_text(text)
    return drm, nv


def test_fake_tree(tree):
    got, want = gpus.list_gpus(*tree), ref.list_gpus(*tree)
    _same(got, want)
    assert len(want) == 4
    for g in want:
        e1: dict[str, str] = {}
        e2: dict[str, str] = {}
        mine, theirs = gpus.find(g.pci.upper(), got), ref.find(g.pci.upper(), want)
        assert mine is not None and theirs is not None
        gpus.pin_cuda(mine, got, e1)
        ref.pin_cuda(theirs, want, e2)
        assert e1 == e2


def test_missing_dirs(tmp_path):
    _same(gpus.list_gpus(tmp_path / "x", tmp_path / "y"), [])
    assert ref.list_gpus(tmp_path / "x", tmp_path / "y") == []
