# SGLang Fp8MoEMethod._copy_or_rebind: when the dtype differs it rebinds (moving storage); keep the storage instead
p = "/sgl-workspace/sglang/python/sglang/srt/layers/quantization/fp8.py"
s = open(p).read()
OLD = """            if (
                param.data.shape == new_value.shape
                and param.data.dtype == new_value.dtype
            ):
                param.data.copy_(new_value)
            else:
                param.data = new_value
"""
NEW = """            if (
                param.data.shape == new_value.shape
                and param.data.dtype == new_value.dtype
            ):
                param.data.copy_(new_value)
            else:
                _assign_keep_storage(param, new_value)
"""
n = s.count(OLD)
if "_assign_keep_storage(param, new_value)\n" not in s.split("def _copy_or_rebind", 1)[-1][:700]:
    assert n >= 1, "copy_or_rebind anchor missing"
    s = s.replace(OLD, NEW)
    open(p, "w").write(s)
print("copy_or_rebind patch: sites", n, "applied:", s.count(NEW))
