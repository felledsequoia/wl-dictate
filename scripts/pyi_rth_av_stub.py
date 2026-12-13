"""PyInstaller runtime hook: stand-in for the ``av`` (FFmpeg) package.

faster-whisper imports ``av`` at module load but only calls it to decode
audio files. wl-dictate always passes sample arrays, so the binary leaves
FFmpeg out (about 35 MB) and installs this stub. Any real use fails loudly.
"""

import sys
import types


class _Missing:
    def __getattr__(self, name):
        raise RuntimeError("audio file decoding (PyAV) is not included in this binary")


_av = types.ModuleType("av")
_av.__getattr__ = lambda name: _Missing()  # type: ignore[method-assign]
sys.modules.setdefault("av", _av)
