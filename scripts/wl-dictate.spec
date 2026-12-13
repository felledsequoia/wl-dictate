# PyInstaller spec for wl-dictate. Run through ../build-pyinstaller.sh.
#
# WL_DICTATE_FLAVOR selects what goes in the binary:
#   gpu (default)  ONNX Runtime's CUDA provider is bundled. Parakeet runs on
#                  an NVIDIA GPU when the machine has CUDA 13 + cuDNN 9.
#   cpu            No CUDA provider. Smaller. Parakeet and Whisper run on the CPU.
#
# Both flavors leave the CUDA toolkit libraries (cuBLAS, cuDNN, ...) out. The
# CUDA provider needs cuDNN from the system anyway, so the target machine
# must have CUDA installed for GPU use. Bundling half of it only added size.
import os
import sys

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

FLAVOR = os.environ.get("WL_DICTATE_FLAVOR", "gpu")
if FLAVOR not in ("gpu", "cpu"):
    sys.exit(f"WL_DICTATE_FLAVOR must be gpu or cpu, not {FLAVOR!r}")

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

# Shared libraries never bundled (matched on the file name).
DROP_ALWAYS = (
    "libcublas",
    "libcublasLt",
    "libcurand",
    "libcufft",
    "libcudart",
    "libcudnn",
    "libnvrtc",
    "libnvJitLink",
    "libonnxruntime_providers_tensorrt",
    # Left over from the CPU onnxruntime wheel that shares the directory with
    # onnxruntime-gpu. The extension module links the newer one.
    "libonnxruntime.so.1.27",
    # FFmpeg: faster-whisper only uses it to decode audio files. We always
    # pass arrays, and a stub module replaces av (see pyi_rth_av_stub.py).
    "av.libs/",
    "av/",
)
DROP_CPU = ("libonnxruntime_providers_cuda",)

datas, binaries, hiddenimports = [], [], ["scipy.signal"]
for pkg in ("faster_whisper", "ctranslate2", "onnxruntime", "onnx_asr", "sherpa_onnx", "sentencepiece"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h
hiddenimports += collect_submodules("tokenizers") + collect_submodules("huggingface_hub")
datas += collect_data_files("sounddevice")
datas += [(os.path.join(ROOT, "mic-on.png"), "."), (os.path.join(ROOT, "mic-off.png"), ".")]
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
    excludes=[
        "av",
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
    ],
    noarchive=False,
)

drop = DROP_ALWAYS + (DROP_CPU if FLAVOR == "cpu" else ())


def keep(entry) -> bool:
    name = entry[0]
    base = os.path.basename(name)
    for pattern in drop:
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
    name="wl-dictate" if FLAVOR == "gpu" else "wl-dictate-cpu",
    debug=False,
    strip=True,
    upx=False,
    console=True,
)
