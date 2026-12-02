# restore must also undo the postprocess' fp4 view: the loader copies the checkpoint's int8 into the int8 loader-state param
p = "/sgl-workspace/sglang/python/sglang/srt/layers/quantization/fp8.py"
s = open(p).read()
ANCHOR = '        parent = super()\n        if hasattr(parent, "restore_weights_before_loading"):\n'
ADD = '''        # the postprocess views the packed fp4 weights as float4_e2m1fn_x2; the loader copies the checkpoint's int8
        for weight_name in ("w13_weight", "w2_weight"):
            weight = getattr(layer, weight_name, None)
            if weight is not None and weight.data.dtype == torch.float4_e2m1fn_x2:
                weight.data = weight.data.view(torch.int8)
'''
if "the postprocess views the packed fp4 weights as float4_e2m1fn_x2" not in s:
    assert ANCHOR in s, "restore anchor missing (restore patch must run first)"
    s = s.replace(ANCHOR, ADD + ANCHOR, 1)
    open(p, "w").write(s)
print("restore dtype patch:", "the postprocess views the packed fp4 weights as float4_e2m1fn_x2" in open(p).read())
