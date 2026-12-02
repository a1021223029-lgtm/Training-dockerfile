"""Miles quantize_params branch for DeepSeek-V4.1: BF16 trainer weights -> the engine's native fp8 (32x32 ue8m0) / fp4 (1x32 ue8m0) layout.
Tensor selection comes from the original checkpoint (v41_quant_map.json); everything else passes through unchanged."""
import json
import re
import sys

import torch

sys.path.insert(0, "/shared_nfs/USER/dsv41/tools")
import dsv41_quant as _Q  # noqa: E402

_MAP = None
_EXPERT = re.compile(r"^layers\.\d+\.ffn\.experts\.\d+\.w[123]$")


def _fp8_map():
    global _MAP
    if _MAP is None:
        _MAP = json.load(open("/shared_nfs/USER/dsv41/v41_quant_map.json"))["fp8"]
    return _MAP


def quantize_params_dsv41(args, megatron_name, converted_named_params, quantization_config):
    out = []
    fp8 = _fp8_map()
    for name, t in converted_named_params:
        if not name.endswith(".weight") or t.dtype != torch.bfloat16:
            out.append((name, t))
            continue
        base = name[:-7]
        if _EXPERT.match(base):
            q, s = _Q.quantize_fp4(t)
        elif base in fp8:
            bo, bi = fp8[base]
            q, s = _Q.quantize_fp8_block(t, bo, bi)
        else:
            out.append((name, t))
            continue
        out.append((name, q))
        out.append((base + ".scale", s))
    return out
