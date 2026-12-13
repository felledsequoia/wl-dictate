"""Convert Parakeet TDT ONNX (encoder + decoder_joint) to fp16, I/O kept fp32.

Writes ``*.fp16.onnx`` files that ``onnx_asr.load_model(..., path,
quantization="fp16")`` loads. Uses ONNX Runtime's converter: it inserts
casts where fp16 and fp32 meet (onnxconverter-common leaves mixed-type
Adds that ORT refuses to load). The source dir must hold real files, not
the Hugging Face cache symlinks (onnx refuses symlinked external data).

    uv run --with onnx --with sympy python utils/parakeet_fp16.py SRC_DIR OUT_DIR

Results: docs/fp16.md.
"""

import shutil
import sys
import time
from pathlib import Path
import onnx
from onnxruntime.transformers.onnx_model import OnnxModel

src = Path(sys.argv[1])
dst = Path(sys.argv[2])
dst.mkdir(exist_ok=True)
for name in ("vocab.txt", "config.json"):
    shutil.copy(src / name, dst / name)
for stem, external in (("decoder_joint-model", False), ("encoder-model", True)):
    t = time.time()
    m = OnnxModel(onnx.load(str(src / f"{stem}.onnx")))
    m.convert_float_to_float16(keep_io_types=True, use_symbolic_shape_infer=True)
    out = dst / f"{stem}.fp16.onnx"
    for f in dst.glob(f"{stem}.fp16.onnx*"):
        f.unlink()
    m.save_model_to_file(
        str(out), use_external_data_format=external, all_tensors_to_one_file=True
    )
    print(stem, "done in %.0fs" % (time.time() - t), flush=True)
