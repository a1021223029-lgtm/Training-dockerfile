# p2p: send each converted expert only to the trainer rank that sends it to the rollout engine, instead of all-gathering
# every expert batch to every rank (which moves nearly every expert byte to every node over TCP)
T = "/shared_nfs/USER/dsv41/tools"
R = "/root/miles/miles/backends/megatron_utils/update_weight"
p = R + "/expert_gather.py"
s = open(p).read()
if "class TargetedExpertGather" not in s:
    s += open(T + "/expert_scatter_class.py").read()
    open(p, "w").write(s)
q = R + "/hf_weight_iterator_direct.py"
t = open(q).read()
OLD_IMPORT = "from miles.backends.megatron_utils.update_weight.expert_gather import ExpertGather\n"
NEW_IMPORT = "from miles.backends.megatron_utils.update_weight.expert_gather import ExpertGather, TargetedExpertGather\n"
OLD_GATHER = "                    gathers=tuple(ExpertGather(group=group.group) for group in groups if group.size > 1),\n"
NEW_GATHER = "                    gathers=tuple(self._make_expert_gather(group.group) for group in groups if group.size > 1),\n"
ANCHOR = "    def _iter_hf_param_units(self, weights, *, materialize):\n"
if "_make_expert_gather" not in t:
    assert OLD_IMPORT in t and OLD_GATHER in t and ANCHOR in t, "anchors missing"
    t = t.replace(OLD_IMPORT, NEW_IMPORT, 1).replace(OLD_GATHER, NEW_GATHER, 1)
    t = t.replace(ANCHOR, open(T + "/expert_scatter_helper.txt").read() + ANCHOR, 1)
    open(q, "w").write(t)
print("expert scatter patch:", "class TargetedExpertGather" in open(p).read(), "_make_expert_gather" in open(q).read())
