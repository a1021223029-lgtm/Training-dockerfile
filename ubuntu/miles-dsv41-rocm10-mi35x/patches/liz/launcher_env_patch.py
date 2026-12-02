# engine env for the native fp8/fp4 checkpoint on gfx95: keep the AMD mxfp8 activation fusions off
# (the shared-experts linear cannot take Mxfp8Activation); one idempotent insertion per flag
p = "/root/miles/scripts/run_deepseek_v4_1.py"
s = open(p).read()
anchor = '        "SGLANG_DSV4_FP4_EXPERTS": "1",\n'
assert anchor in s, "anchor missing (FP4_EXPERTS patch must run first)"
for flag in ("SGLANG_HIP_FFN_NORM_MXFP8", "SGLANG_HIP_WO_A_MXFP8", "SGLANG_HIP_SHARED_ACT_MXFP8"):
    line = '        "' + flag + '": "0",\n'
    if line not in s:
        s = s.replace(anchor, anchor + line, 1)
open(p, "w").write(s)
print("launcher env flags:", [f for f in ("SGLANG_HIP_FFN_NORM_MXFP8", "SGLANG_HIP_WO_A_MXFP8", "SGLANG_HIP_SHARED_ACT_MXFP8") if f in s])
