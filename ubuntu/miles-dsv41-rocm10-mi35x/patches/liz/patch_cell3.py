"""Patch 3: never release/resume the CUDA-graph memory tag (ROCm memory saver does not preserve graph-pool contents).

Hypothesis: with --sglang-cuda-graph, Miles releases GPU_MEMORY_TYPE_CUDA_GRAPH together with the KV cache at the end
of every step and at startup; on ROCm the captured constants/buffers in that pool come back zeroed, so graph replays
generate garbage (None logprobs, reward collapse). Keep the pool resident; only weights and KV cache are released.
"""
R = "/root/miles/miles/ray/rollout/"

p = R + "inference_controller.py"
s = open(p).read()
if "dsv41 patch3" in s:
    print("inference_controller already patched")
else:
    old_on = "        await self._onload(tags=[GPU_MEMORY_TYPE_KV_CACHE, GPU_MEMORY_TYPE_CUDA_GRAPH])"
    new_on = "        await self._onload(tags=[GPU_MEMORY_TYPE_KV_CACHE])  # dsv41 patch3: keep cuda-graph pool resident"
    assert old_on in s, "onload_kv not found"
    s = s.replace(old_on, new_on)
    old_off = """        tags = [GPU_MEMORY_TYPE_CUDA_GRAPH]
        if "kv_cache" in self.args.offload_rollout_level:
            tags.append(GPU_MEMORY_TYPE_KV_CACHE)
        await self._offload(tags=tags)"""
    new_off = """        tags = []  # dsv41 patch3: never release the cuda-graph pool
        if "kv_cache" in self.args.offload_rollout_level:
            tags.append(GPU_MEMORY_TYPE_KV_CACHE)
        if tags:
            await self._offload(tags=tags)"""
    assert old_off in s, "offload_kv not found"
    s = s.replace(old_off, new_off)
    open(p, "w").write(s)
    print("patched inference_controller.py")

p = R + "server_cell.py"
s = open(p).read()
if "dsv41 patch3" in s:
    print("server_cell already patched")
else:
    old_imp = "from sglang.srt.constants import GPU_MEMORY_TYPE_WEIGHTS"
    assert old_imp in s, "import not found"
    s = s.replace(old_imp, "from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE, GPU_MEMORY_TYPE_WEIGHTS")
    old_rel = "                await api_client.release_memory_occupation()\n"
    new_rel = "                await api_client.release_memory_occupation(tags=[GPU_MEMORY_TYPE_WEIGHTS, GPU_MEMORY_TYPE_KV_CACHE])  # dsv41 patch3\n"
    assert old_rel in s, "startup release not found"
    s = s.replace(old_rel, new_rel)
    open(p, "w").write(s)
    print("patched server_cell.py")
