# Miles p2p replica: a param whose engine restore leaves a post-load shape (e.g. flattened scales) is still loaded by the
# loader in its built shape; record the layout in the built shape when only the shape differs
p = "/root/miles/miles/backends/training_utils/weight_update/protocols/utils/model_replica.py"
s = open(p).read()
OLD = "        reload_layouts_by_param_id[id(param)] = TransferBufferParamLayout.from_tensor(param)\n"
NEW = """        layout = TransferBufferParamLayout.from_tensor(param)
        built_shape = tuple(built_shapes_by_param_id[id(param)])
        if tuple(layout.shape) != built_shape and param.is_contiguous() and torch.Size(built_shape).numel() == param.numel():
            layout = layout._replace(
                shape=torch.Size(built_shape),
                stride=torch.empty(built_shape, dtype=param.dtype, device="meta").stride(),
            )
        reload_layouts_by_param_id[id(param)] = layout
"""
if "built_shape = tuple(built_shapes_by_param_id" not in s:
    assert OLD in s, "anchor missing"
    s = s.replace(OLD, NEW, 1)
    open(p, "w").write(s)
print("replica shape patch:", "built_shape = tuple(built_shapes_by_param_id" in s)
