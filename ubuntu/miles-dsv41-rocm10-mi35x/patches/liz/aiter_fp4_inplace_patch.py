# SGLang Fp8MoEMethod aiter fp4-expert postprocess: shuffle into the params' existing storage (p2p publishes the addresses)
p = "/sgl-workspace/sglang/python/sglang/srt/layers/quantization/fp8.py"
s = open(p).read()
SITES = [
("                        scale.data = shuffle_scale(\n                            scale_2d, num_experts, gu_intv, is_w13_scale\n                        )\n",
 "                        _assign_keep_storage(\n                            scale,\n                            shuffle_scale(scale_2d, num_experts, gu_intv, is_w13_scale),\n                        )\n"),
("                        layer.w13_weight.data = shuffle_weight(\n                            layer.w13_weight,\n                            is_guinterleave=shuffle_gu_intv,\n                            gate_up=True,\n                        )\n",
 "                        _assign_keep_storage(\n                            layer.w13_weight,\n                            shuffle_weight(\n                                layer.w13_weight,\n                                is_guinterleave=shuffle_gu_intv,\n                                gate_up=True,\n                            ),\n                        )\n"),
("                        layer.w2_weight.data = shuffle_weight(\n                            layer.w2_weight,\n                            is_guinterleave=shuffle_gu_intv,\n                            gate_up=False,\n                        )\n",
 "                        _assign_keep_storage(\n                            layer.w2_weight,\n                            shuffle_weight(\n                                layer.w2_weight,\n                                is_guinterleave=shuffle_gu_intv,\n                                gate_up=False,\n                            ),\n                        )\n"),
]
done = 0
for old, new in SITES:
    if old in s:
        s = s.replace(old, new, 1)
        done += 1
open(p, "w").write(s)
print("aiter fp4 inplace patch: sites patched now", done, "of", len(SITES), "| total keep_storage refs", s.count("_assign_keep_storage"))
