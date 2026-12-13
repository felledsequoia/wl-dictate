# PyInstaller spec for wl-dictate. Run through ../build-pyinstaller.sh.
#
# One binary for every machine. Heavy, optional engine parts are left out
# and downloaded on first use by wldictate/addons.py:
#   - ONNX Runtime's CUDA provider (NVIDIA GPUs only)
#   - the Whisper engine: faster-whisper, CTranslate2, tokenizers
# The CUDA toolkit itself (cuBLAS, cuDNN, ...) always comes from the system:
# the CUDA provider needs the system cuDNN anyway.
import os

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

ROOT = os.path.dirname(SPECPATH)  # noqa: F821 (defined by PyInstaller)
QT_PLUGINS = os.environ["WL_DICTATE_QT_PLUGINS"]

# Qt plugin groups the tray, the pill and the settings window use. The rest
# (3D, maps, multimedia, sensors, SQL, ...) pull in QtQuick/Qml and ~30 MB.
QT_PLUGIN_DIRS = (
    "platforms",
    "platformthemes",
    "platforminputcontexts",
    "iconengines",
    "imageformats",
    "xcbglintegrations",
    "wayland-decoration-client",
    "wayland-graphics-integration-client",
    "wayland-shell-integration",
)

import onnxruntime as _ort  # noqa: E402

ORT_LIB = f"libonnxruntime.so.{_ort.__version__}"

# Files never bundled: matched on the file name, or on a path prefix when
# the pattern ends in "/".
DROP = (
    "libcublas",
    "libcublasLt",
    "libcurand",
    "libcufft",
    "libcudart",
    "libcudnn",
    "libnvrtc",
    "libnvJitLink",
    "libonnxruntime_providers_tensorrt",
    "libonnxruntime_providers_cuda",  # GPU add-on, downloaded on demand
    # Stale ONNX Runtime C libraries left by older wheels in the same
    # directory; the current one is kept (see keep()).
    "libonnxruntime.so.1.",
    # libqwebgl is the only platform plugin that needs QtQuick/QtQml.
    "libqwebgl.so",
    "libQt5Quick",
    "libQt5Qml",
    "libQt5QmlModels",
    "libQt5WebSockets",
    # FFmpeg: faster-whisper only uses it to decode audio files. We always
    # pass arrays, and a stub module replaces av (see pyi_rth_av_stub.py).
    "av.libs/",
    "av/",
    "ctranslate2.libs/",  # Whisper add-on
)

# Python packages left out: the Whisper add-on, and packages that only
# optional code paths of other packages import.
EXCLUDES = [
    # Wake word engine: on-demand add-on (addons.HANDSFREE).
    "sherpa_onnx",
    "sentencepiece",
    "faster_whisper",
    "ctranslate2",
    "tokenizers",
    "av",
    "scipy",
    "cryptography",
    "hf_xet",
    "pygments",
    "mcp",
    "aiohttp",
    "jinja2",
    "websockets",
    "rich",
    "setuptools",
    "pkg_resources",
    "torch",
    "cv2",
    "PIL",
    "matplotlib",
    "PyQt6",
    "pytest",
    "tkinter",
    "IPython",
    "PyQt5.QtQuick",
    "PyQt5.QtQml",
    "PyQt5.QtWebEngineWidgets",
    "PyQt5.QtMultimedia",
    "PyQt5.Qt3DCore",
]

# huggingface_hub loads its submodules lazily, so list them. Skip the parts
# we never use (inference client, CLI): they import aiohttp, mcp and jinja2.
HF_SKIP = ("huggingface_hub.inference", "huggingface_hub.cli", "huggingface_hub.commands")

datas, binaries, hiddenimports = [], [], ["tqdm.auto"]
# sherpa_onnx + sentencepiece (wake word) are an on-demand add-on
# (addons.HANDSFREE), so they are excluded below.
for pkg in ("onnxruntime", "onnx_asr"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h
hiddenimports += collect_submodules("huggingface_hub", filter=lambda n: not n.startswith(HF_SKIP))
datas += collect_data_files("sounddevice")
datas += [
    (os.path.join(ROOT, "mic-on.png"), "."),
    (os.path.join(ROOT, "mic-off.png"), "."),
    # Lexicon: ordinary English words it must never "correct" (wldictate/lexicon.py).
    (os.path.join(ROOT, "wldictate", "data", "common_words.txt"), "wldictate/data"),
    (os.path.join(ROOT, "wldictate", "assets"), "wldictate/assets"),
]
for sub in QT_PLUGIN_DIRS:
    src = os.path.join(QT_PLUGINS, sub)
    if os.path.isdir(src):
        datas.append((src, f"PyQt5/Qt5/plugins/{sub}"))

a = Analysis(  # noqa: F821
    [os.path.join(ROOT, "wl_dictate.py")],
    pathex=[ROOT],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    runtime_hooks=[os.path.join(SPECPATH, "pyi_rth_av_stub.py")],  # noqa: F821
    excludes=EXCLUDES,
    noarchive=False,
)


def keep(entry) -> bool:
    name = entry[0]
    base = os.path.basename(name)
    # ONNX Runtime's shared C library: the Rust VAD (wldictate_native, `ort`
    # load-dynamic) loads it. Only the installed version (13 MB).
    if base == ORT_LIB:
        return True
    for pattern in DROP:
        if pattern.endswith("/"):
            if name.startswith(pattern):
                return False
        elif base.startswith(pattern):
            return False
    # Qt plugin dirs we did not ask for (the PyQt5 hook adds some itself).
    if name.startswith("PyQt5/Qt5/plugins/"):
        return name.split("/")[3] in QT_PLUGIN_DIRS
    return True


a.binaries = [e for e in a.binaries if keep(e)]
a.datas = [e for e in a.datas if keep(e)]

pyz = PYZ(a.pure)  # noqa: F821
exe = EXE(  # noqa: F821
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="wl-dictate",
    debug=False,
    strip=True,
    upx=False,
    console=True,
)
