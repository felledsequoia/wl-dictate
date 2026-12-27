"""Quantize Parakeet TDT ONNX for CUDA: MatMul weights to 8 or 4 bits.

Weight-only, block-wise ``MatMulNBits`` (which has CUDA kernels, unlike the
``MatMulInteger`` / ``ConvInteger`` of the published int8 export). Everything
else in the encoder stays fp32 or goes to fp16; the small decoder is copied.
Writes ``encoder-model.<tag>.onnx`` for ``onnx_asr.load_model(..., path,
quantization="<tag>")``. SRC_DIR must hold real files, not HF symlinks.

    uv run --no-project --python 3.12 --with onnx --with onnx-ir --with sympy \
        --with onnxruntime==1.32.0 python utils/parakeet_nbits.py \
        SRC_DIR OUT_DIR {8|4} {fp32|fp16}
"""

import shutil
import sys
import time
from pathlib import Path

import onnx
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
from onnxruntime.transformers.onnx_model import OnnxModel

BLOCK_SIZE = 32


def main() -> None:
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    bits, rest = int(sys.argv[3]), sys.argv[4]
    tag = f"q{bits}-{rest}"
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("vocab.txt", "config.json"):
        shutil.copy(src / name, dst / name)
    shutil.copy(src / "decoder_joint-model.onnx", dst / f"decoder_joint-model.{tag}.onnx")
    start = time.time()
    quantizer = MatMulNBitsQuantizer(
        onnx.load(str(src / "encoder-model.onnx")),
        bits=bits,
        block_size=BLOCK_SIZE,
        is_symmetric=True,
        op_types_to_quantize=("MatMul",),
    )
    quantizer.process()
    model = OnnxModel(quantizer.model.model)
    if rest == "fp16":
        model.convert_float_to_float16(keep_io_types=True, use_symbolic_shape_infer=True)
    left = sum(n.op_type == "MatMulNBits" for n in model.model.graph.node)
    out = dst / f"encoder-model.{tag}.onnx"
    out.unlink(missing_ok=True)
    model.save_model_to_file(str(out), use_external_data_format=False)
    size = out.stat().st_size / 1e6
    print(f"{out.name}: {left} MatMulNBits, {size:.0f} MB, {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
