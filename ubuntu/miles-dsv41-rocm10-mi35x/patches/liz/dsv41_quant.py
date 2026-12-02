"""BF16 -> DeepSeek-V4.1 native formats (inverse of dsv41_cast_bf16.py dequant).
  fp8:  weight float8_e4m3fn [O, I] + scale float8_e8m0fnu [O/bo, I/bi]  (blocks bo x bi, default 32 x 32)
  fp4:  weight int8 [O, I/2] (two e2m1 per byte, LOW nibble first) + scale float8_e8m0fnu [O, I/32] (1 x 32 along K)
Scale = smallest power of two >= amax / max_representable (ue8m0)."""
import torch

_FP4_MID = None  # midpoints between e2m1 magnitudes {0, .5, 1, 1.5, 2, 3, 4, 6}


def _pow2_scale(amax: torch.Tensor, maxval: float) -> torch.Tensor:
    """float32 power-of-two scale (exact), 1.0 where the block is all zero."""
    e = torch.ceil(torch.log2((amax / maxval).clamp_min(2.0 ** -126)))
    e = torch.where(amax > 0, e.clamp(-127, 127), torch.zeros_like(e))
    return torch.pow(2.0, e)


def quantize_fp8_block(w: torch.Tensor, bo: int = 32, bi: int = 32):
    O, I = w.shape
    assert O % bo == 0 and I % bi == 0, (w.shape, bo, bi)
    x = w.to(torch.float32).reshape(O // bo, bo, I // bi, bi)
    amax = x.abs().amax(dim=(1, 3))
    s = _pow2_scale(amax, 448.0)
    q = (x / s[:, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(O, I)
    return q, s.to(torch.float8_e8m0fnu)


def quantize_fp4(w: torch.Tensor):
    global _FP4_MID
    O, I = w.shape
    assert I % 32 == 0, w.shape
    if _FP4_MID is None or _FP4_MID.device != w.device:
        _FP4_MID = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=w.device)
    x = w.to(torch.float32).reshape(O, I // 32, 32)
    amax = x.abs().amax(dim=-1)
    s = _pow2_scale(amax, 6.0)
    y = x / s[..., None]
    idx = torch.bucketize(y.abs().clamp(max=6.0), _FP4_MID)          # 0..7
    code = (idx + 8 * ((y < 0) & (idx > 0)).to(idx.dtype)).to(torch.uint8).reshape(O, I)
    packed = (code[:, 0::2] | (code[:, 1::2] << 4)).contiguous()
    # the checkpoint's own dtype (int8): the engine's loader copies it into its int8 loader-state param
    return packed.view(torch.int8), s.to(torch.float8_e8m0fnu)
