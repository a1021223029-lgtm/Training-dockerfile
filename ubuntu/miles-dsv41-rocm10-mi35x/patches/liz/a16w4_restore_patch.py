# SGLang Fp8MoEMethod: undo the flat-scale layout of the gfx95 aiter a16w4 postprocess before a reload (views, same storage)
p = "/sgl-workspace/sglang/python/sglang/srt/layers/quantization/fp8.py"
s = open(p).read()
ANCHOR = "    def process_weights_after_loading_block_quant(self, layer: Module) -> None:\n"
METHOD = '''    def restore_weights_before_loading(self, layer: Module) -> None:
        # the gfx95 aiter a16w4 postprocess leaves the mxfp4 expert scales flat [E * N, K // 32]; the loader and a
        # second postprocess read them as [E, N, K // 32]: view them back (same storage)
        for scale_name, weight_name in (
            ("w13_weight_scale_inv", "w13_weight"),
            ("w2_weight_scale_inv", "w2_weight"),
        ):
            scale = getattr(layer, scale_name, None)
            weight = getattr(layer, weight_name, None)
            if scale is None or weight is None:
                continue
            if scale.data.dim() == 2 and weight.data.dim() == 3 and scale.data.is_contiguous():
                num_experts, num_rows = weight.data.shape[0], weight.data.shape[1]
                if scale.data.shape[0] == num_experts * num_rows:
                    scale.data = scale.data.view(num_experts, num_rows, scale.data.shape[-1])
        parent = super()
        if hasattr(parent, "restore_weights_before_loading"):
            parent.restore_weights_before_loading(layer)

'''
if "gfx95 aiter a16w4 postprocess leaves the mxfp4 expert scales flat" not in s:
    first = s.index(ANCHOR)
    second = s.index(ANCHOR, first + 1)   # the MoE method's (the linear method's comes first)
    s = s[:second] + METHOD + s[second:]
    open(p, "w").write(s)
print("a16w4 restore patch:", "gfx95 aiter a16w4 postprocess leaves the mxfp4 expert scales flat" in open(p).read())
