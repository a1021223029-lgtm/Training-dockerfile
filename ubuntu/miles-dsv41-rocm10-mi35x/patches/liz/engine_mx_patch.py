# do not publish engine-derived params (recomputed by the engine's own postprocess after each update) for p2p writes
p = "/sgl-workspace/sglang/python/sglang/srt/model_loader/remote_instance_weight_loader_utils.py"
s = open(p).read()
DEF = "def _collect_weight_blocks(model):\n"
LOOP = "    for name, weight in model.named_parameters():\n        weight_mr_dict[name] = (\n"
if "_DERIVED_PARAM_SUFFIXES" not in s:
    assert DEF in s and LOOP in s, "anchors missing"
    s = s.replace(DEF, '_DERIVED_PARAM_SUFFIXES = ("weight_scale_inv_mx",)\n\n\n' + DEF, 1)
    s = s.replace(LOOP, "    for name, weight in model.named_parameters():\n        if name.endswith(_DERIVED_PARAM_SUFFIXES):\n            continue\n        weight_mr_dict[name] = (\n", 1)
    open(p, "w").write(s)
print("engine mx patch:", "_DERIVED_PARAM_SUFFIXES" in open(p).read())
