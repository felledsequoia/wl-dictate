"""A second tray must see the first one's lock; the lock dies with its owner."""

import subprocess
import sys

from wldictate import single_instance

HOLD = (
    "import sys, time; sys.path.insert(0, {root!r});"
    "from wldictate.single_instance import already_running;"
    "print(already_running({path!r}), flush=True); time.sleep(30)"
)


def test_second_instance_is_refused_and_lock_frees_on_exit(tmp_path):
    path = str(tmp_path / "wl-dictate.lock")
    root = str(__import__("pathlib").Path(__file__).resolve().parents[1])
    holder = subprocess.Popen(
        [sys.executable, "-c", HOLD.format(root=root, path=path)],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout.readline().strip() == "False"  # first one wins
        assert single_instance.already_running(path) is True
    finally:
        holder.kill()
        holder.wait()
    assert single_instance.already_running(path) is False  # lock freed by the kernel


def test_unknown_option_does_not_start_a_tray():
    root = __import__("pathlib").Path(__file__).resolve().parents[1]
    out = subprocess.run(
        [sys.executable, str(root / "wl_dictate.py"), "--bogus"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert out.returncode == 2
    assert "unknown option" in out.stderr
    help_out = subprocess.run(
        [sys.executable, str(root / "wl_dictate.py"), "--help"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert help_out.returncode == 0 and "--toggle" in help_out.stdout
