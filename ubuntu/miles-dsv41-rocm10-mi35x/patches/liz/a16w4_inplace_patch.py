# SGLang fp8.py, gfx95 aiter a16w4 (mxfp4 experts) postprocess: keep each param's storage (p2p publishes its address)
p = "/sgl-workspace/sglang/python/sglang/srt/layers/quantization/fp8.py"
s = open(p).read()
PAIRS = [
("            layer.w13_weight.data = shuffle_weight_a16w4(\n                layer.w13_weight.data.contiguous(), 16, True\n            )\n",
 "            _assign_keep_storage(\n                layer.w13_weight,\n                shuffle_weight_a16w4(layer.w13_weight.data.contiguous(), 16, True),\n            )\n"),
("            layer.w13_weight_scale_inv.data = shuffle_scale_a16w4(\n                w13_s3d.reshape(-1, w13_s3d.shape[-1]).contiguous(),\n                num_experts,\n                True,\n            )\n",
 "            _assign_keep_storage(\n                layer.w13_weight_scale_inv,\n                shuffle_scale_a16w4(\n                    w13_s3d.reshape(-1, w13_s3d.shape[-1]).contiguous(),\n                    num_experts,\n                    True,\n                ),\n            )\n"),
("            layer.w2_weight.data = shuffle_weight_a16w4(\n                layer.w2_weight.data.contiguous(), 16, False\n            )\n",
 "            _assign_keep_storage(\n                layer.w2_weight,\n                shuffle_weight_a16w4(layer.w2_weight.data.contiguous(), 16, False),\n            )\n"),
("            layer.w2_weight_scale_inv.data = fp4_utils.e8m0_shuffle(\n                w2_s3d.reshape(-1, w2_s3d.shape[-1]).contiguous()\n            )\n",
 "            _assign_keep_storage(\n                layer.w2_weight_scale_inv,\n                fp4_utils.e8m0_shuffle(w2_s3d.reshape(-1, w2_s3d.shape[-1]).contiguous()),\n            )\n"),
]
HELPER = '''

def _assign_keep_storage(param, new_value):
    """param.data = new_value, reusing param's existing storage when the bytes fit: p2p publishes its address."""
    old = param.data
    new_value = new_value.contiguous()
    if (
        old.numel() > 0
        and old.is_contiguous()
        and old.nbytes == new_value.nbytes
        and old.device == new_value.device
        and old.element_size() == 1
        and new_value.element_size() == 1
    ):
        old.view(torch.uint8).reshape(-1).copy_(new_value.view(torch.uint8).reshape(-1))
        param.data = old.view(new_value.dtype).view(new_value.shape)
    else:
        param.data = new_value
'''
if "_assign_keep_storage" not in s:
    for old, new in PAIRS:
        assert old in s, "anchor missing: " + old[:60]
        s = s.replace(old, new, 1)
    s += HELPER
    open(p, "w").write(s)
print("a16w4 inplace patch:", s.count("_assign_keep_storage"))
