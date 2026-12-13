"""Unified entry point for wl-dictate.

Usage (source):
    python wl_dictate.py              # tray app
    python wl_dictate.py --worker     # dictation worker (spawned by the tray)
    python wl_dictate.py --toggle     # toggle standard dictation via Unix socket
    python wl_dictate.py --toggle-contextual  # toggle contextual (LLM) dictation
    python wl_dictate.py --hold-start[-contextual] / --hold-stop  # push-to-talk
    python wl_dictate.py --devices    # list input devices
    python wl_dictate.py --check-models  # report which contextual models fit this machine

    python wl_dictate.py --help       # this text

Usage (compiled binary):
    wl-dictate [--toggle|--toggle-contextual|--devices|--check-models|--help]
"""

from __future__ import annotations

import os
import sys

# System library dirs that must never be allowed to shadow the Python wheels'
# bundled libraries (RUNPATH loses to LD_LIBRARY_PATH). A stray
# "/usr/lib" entry there makes the PyQt5 wheel load the system Qt's
# libQt5WaylandClient; a private-ABI mismatch that kills the tray at startup.
_LD_BLOCKLIST = {"", ".", "/usr/lib", "/usr/lib64", "/lib", "/lib64"}


def _sanitize_ld_library_path() -> None:
    """Strip default/system dirs from LD_LIBRARY_PATH, re-execing if needed.

    The dynamic loader caches LD_LIBRARY_PATH at process start, so mutating
    os.environ is not enough; a clean re-exec is required.
    """
    raw = os.environ.get("LD_LIBRARY_PATH")
    if raw is None or os.environ.get("_WL_DICTATE_REEXEC") == "1":
        return
    parts = raw.split(":")
    cleaned = [p for p in parts if os.path.normpath(p) not in _LD_BLOCKLIST]
    if cleaned == parts:
        return
    env = os.environ.copy()
    env["_WL_DICTATE_REEXEC"] = "1"
    if cleaned:
        env["LD_LIBRARY_PATH"] = ":".join(cleaned)
    else:
        env.pop("LD_LIBRARY_PATH", None)
    compiled = "__compiled__" in globals() or getattr(sys, "frozen", False)
    argv = list(sys.argv) if compiled else [sys.executable, *sys.argv]
    try:
        os.execve(sys.executable, argv, env)
    except OSError:
        pass  # fall through and hope for the best


def main() -> None:
    # Frozen builds: multiprocessing helpers (the resource tracker that some
    # dependency starts) re-run this executable with "-c ...". Without this
    # call each helper ran a full tray app, which spawned its own worker and
    # cascaded into dozens of orphaned processes holding the GPU.
    import multiprocessing

    multiprocessing.freeze_support()
    _sanitize_ld_library_path()
    args = sys.argv[1:]

    if args and args[0] == "--worker":
        from wldictate.worker import exit_worker, run

        exit_worker(run())

    elif args and args[0] == "--toggle":
        from wldictate.toggle import main as toggle_main

        sys.exit(toggle_main())

    elif args and args[0] == "--toggle-contextual":
        from wldictate.toggle import main as toggle_main

        sys.exit(toggle_main("toggle-contextual"))

    elif args and args[0] in ("--hold-start", "--hold-start-contextual", "--hold-stop"):
        # Push-to-talk: bind press -> --hold-start, release (bindr) ->
        # --hold-stop. Release finalizes immediately (no VAD silence wait).
        from wldictate.toggle import main as toggle_main

        sys.exit(toggle_main(args[0].lstrip("-")))

    elif args and args[0] == "--check-models":
        from wldictate.hardware import main as hardware_main

        # Pass through --pick-model / --json; bare --check-models -> report.
        sys.exit(hardware_main(args[1:]))

    elif args and args[0] == "--devices":
        from wldictate.audio import list_input_devices

        print("Available input devices:")
        for idx, name, sr in list_input_devices():
            sr_str = str(sr) if sr > 0 else "??"
            print(f"  [{idx}] {name} -- {sr_str} Hz")

    elif args and args[0] in ("-h", "--help"):
        print(__doc__.strip())

    elif args:
        # Never fall through to the tray on a typo: that would start a
        # second tray next to the running one.
        print(
            f"wl-dictate: unknown option {args[0]!r}\n\n{__doc__.strip()}",
            file=sys.stderr,
        )
        sys.exit(2)

    else:
        from wldictate.single_instance import already_running

        if already_running():
            print("wl-dictate is already running.", file=sys.stderr)
            sys.exit(0)
        from wldictate.tray import DictationTrayApp

        DictationTrayApp().run()


if __name__ == "__main__":
    main()
