"""Patch Miles so the cell startup offload (release + resume weights) survives the 120 s tick timeout.

Root cause: inference_controller wraps cell.tick() in wait_for(..., 120 s). For a 1.2 TB model the
release/resume takes > 120 s, the tick is cancelled while the cell is still StateInitializing, the next
tick probes /health_generate (a real generation) against an engine whose KV memory is released ->
Triton pointer error -> scheduler dies. Run the offload once in an independent task, and do not probe
again once it started.
"""
import re
import sys

ROOT = "/root/miles/miles/ray/rollout/"
p = ROOT + "server_cell.py"
s = open(p).read()
if "_offload_task" in s:
    print("server_cell already patched")
else:
    old_head = """        addr_info = self._state.addr_info
        if not await probe_server_healthy(server_url=addr_info.server_url, api_key=self.meta.sglang_api_key):
            return

        if self.args.check_weight_update_equal and self.meta.update_weights:"""
    new_head = """        addr_info = self._state.addr_info
        _offload_task = getattr(self, "_offload_task", None)
        if _offload_task is not None:
            # offload already started in a detached task: never probe (a generation would hit released memory)
            if not _offload_task.done():
                return
            _offload_task.result()
        elif not await probe_server_healthy(server_url=addr_info.server_url, api_key=self.meta.sglang_api_key):
            return

        if _offload_task is None and self.args.check_weight_update_equal and self.meta.update_weights:"""
    assert old_head in s, "head block not found"
    s = s.replace(old_head, new_head)
    old_off = """        if self.meta.needs_offload:
            api_client = SGLangApiClient(server_url=addr_info.server_url)
            await api_client.release_memory_occupation()
            await api_client.resume_memory_occupation(tags=[GPU_MEMORY_TYPE_WEIGHTS])
"""
    new_off = """        if self.meta.needs_offload and _offload_task is None:
            api_client = SGLangApiClient(server_url=addr_info.server_url)

            async def _offload_once() -> None:
                await api_client.release_memory_occupation()
                await api_client.resume_memory_occupation(tags=[GPU_MEMORY_TYPE_WEIGHTS])

            self._offload_task = asyncio.ensure_future(_offload_once())
            return
"""
    assert old_off in s, "offload block not found"
    s = s.replace(old_off, new_off)
    s = s.replace("import dataclasses\n", "import asyncio\nimport dataclasses\n", 1)
    open(p, "w").write(s)
    print("patched server_cell.py")

p2 = ROOT + "inference_controller.py"
t = open(p2).read()
if "CELL_TICK_TIMEOUT_SECONDS = 120.0" in t:
    t = t.replace("CELL_TICK_TIMEOUT_SECONDS = 120.0", "CELL_TICK_TIMEOUT_SECONDS = 3600.0")
    open(p2, "w").write(t)
    print("raised CELL_TICK_TIMEOUT_SECONDS")
else:
    print("tick timeout already changed:", re.findall(r"CELL_TICK_TIMEOUT_SECONDS = .*", t))
sys.exit(0)
