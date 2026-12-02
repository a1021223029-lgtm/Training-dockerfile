"""Patch 2 for Miles server_cell startup offload.

A generation forward that reaches an engine after release_memory_occupation touches unmapped GPU memory
and (with aiter GEMMs) hangs the KFD driver in an ioctl -> scheduler watchdog kills the engine, and in the
worst case the whole node hangs (NODE_FAIL). The first probe_server_healthy (GET /health_generate) has a 5 s
client timeout, but the first forward after startup compiles kernels and can take longer, so probes pile up
inside the engine and are executed after the release. Fix: long probe timeout, abort whatever is queued,
settle, then release.
"""
p = "/root/miles/miles/ray/rollout/server_cell.py"
s = open(p).read()
if "abort_all_requests(timeout=120.0)" in s:
    print("patch2 already applied")
    raise SystemExit(0)
old_probe = "elif not await probe_server_healthy(server_url=addr_info.server_url, api_key=self.meta.sglang_api_key):"
new_probe = "elif not await probe_server_healthy(\n            server_url=addr_info.server_url, api_key=self.meta.sglang_api_key, timeout=900.0\n        ):"
assert old_probe in s, "probe line not found"
s = s.replace(old_probe, new_probe)
old_off = """            async def _offload_once() -> None:
                await api_client.release_memory_occupation()"""
new_off = """            async def _offload_once() -> None:
                try:
                    await api_client.abort_all_requests(timeout=120.0)
                except Exception:  # noqa: BLE001
                    pass
                await asyncio.sleep(10)
                await api_client.release_memory_occupation()"""
assert old_off in s, "offload block not found"
s = s.replace(old_off, new_off)
open(p, "w").write(s)
print("patch2 applied")
