"""GPU-free checks of patched sources and both RDMA userspace providers."""
import ast
import ctypes
import hashlib
import importlib.util
from pathlib import Path

EXPECTED = {
    "/root/miles/miles/backends/megatron_utils/actor.py": "3a29034aae6c0bb312b676fc8e6a4b1d0e4db173c9721a107c50a2b8efe3b662",
    "/root/miles/miles/backends/megatron_utils/megatron_to_hf/processors/__init__.py": "27245111f2f103403a5f6116eee51fd20ece5275379e2a81de36315c273f6b17",
    "/root/miles/miles/backends/megatron_utils/megatron_to_hf/processors/dsv41_quant.py": "7ae649d9da10ba3a7b8cc7898a0599063ed71047b145ba0eceb2d5f47577e8b4",
    "/root/miles/miles/backends/megatron_utils/megatron_to_hf/processors/quantizer_dsv41.py": "3aa81d6ce9af0334076e933a89bbfd0a37bff80e1c105c23c791c9e267dededc",
    "/root/miles/miles/backends/megatron_utils/update_weight/expert_gather.py": "b86ddeb3574a3502abc0ab7fb8b05898c20bb158aa1f9660872544b0bb9938d9",
    "/root/miles/miles/backends/megatron_utils/update_weight/hf_weight_iterator_direct.py": "0d29c6ca6475b5a6b0719d05031103184bacf90d642ecad0df13d7190d60126d",
    "/root/miles/miles/backends/training_utils/weight_update/checksum_utils.py": "affa20189337f079d5716fe1a3191f7474bb77b366bf6cd67858954d3d58ca25",
    "/root/miles/miles/backends/training_utils/weight_update/protocols/p2p.py": "592af7963340e87123640c9bea3b9bd004e66fdf3aa8a46c004d97c3f08c704b",
    "/root/miles/miles/backends/training_utils/weight_update/protocols/transports/mori.py": "f5882036fc9c9c1f9220644fb91c9f2a9f52d4e8ade9d6a1b46806b1bb750a31",
    "/root/miles/miles/backends/training_utils/weight_update/protocols/utils/model_replica.py": "34dce727565228168dff99cbb68cc5d49868827da27b57035b8f5c6a7bdb5ff9",
    "/root/miles/miles/ray/rollout/inference_controller.py": "647e912b70260407582839177f5adbb793e7756a9e12cb2d6b4d01023bf15fe3",
    "/root/miles/miles/ray/rollout/server_cell.py": "a60308e6340d48b619bb440ed7f8827d1cff48005ff4bf59cce6b9b4a25cdd4c",
    "/root/miles/miles/utils/args/configs/rollout.py": "5b032ac1dc41b1527fb458f2690c1776ce125cf8c83ae8d7851e0e896180ac3f",
    "/root/miles/miles/utils/arguments.py": "0260eee69152059a224b4b3a4d4b3363220f042543a9514bd16ed2735251f7bf",
    "/root/miles/scripts/run_deepseek_v4_1.py": "ed28b12393871e62c24ab1e7fbaf6259cfa10fb2d9206ba8b7984f51828759a1",
    "/sgl-workspace/sglang/python/sglang/srt/arg_groups/field_order.py": "b0eedf081ff35f18cc700a4739367636099d17973fa671be21fc0dfb46e70e39",
    "/sgl-workspace/sglang/python/sglang/srt/arg_groups/fields/model.py": "86914c7ddd39b2ee0194c32245fcd2a4317117420d1bce9d538e2e55b63fd355",
    "/sgl-workspace/sglang/python/sglang/srt/arg_groups/model_path_hook.py": "e4a8ed70a372caf0c9ac2e0fc6954b6ba25721054a5945130d5466117f75fa8e",
    "/sgl-workspace/sglang/python/sglang/srt/layers/quantization/fp8.py": "906643a32954f4fe329deceb163832e6ab89d26cd0c116f8f500e5f9b3f38c1f",
    "/sgl-workspace/sglang/python/sglang/srt/model_executor/model_runner_components/remote_instance_weight_transporter.py": "172a88804ae8f47568f089a4941591011b91a31bb6b2cc71aff5327861dc2757",
    "/sgl-workspace/sglang/python/sglang/srt/model_loader/remote_instance_weight_loader_utils.py": "4454ad9a1d99bb339025aa025cd4b4e665cdfa3f4cd609921a0e5c239990b07e",
    "/sgl-workspace/sglang/python/sglang/srt/server_args.py": "9404a772b3ee9393aecb4261dda1810b0f4b87b8f30d43993121971589291dfa",
    "/sgl-workspace/aiter/aiter/rotary_embedding.py": "4f2271715891f7fc4e1672890c89704ba2425c3ea485febbecaf86e2c48054ca"
}
for name in ('torch', 'ray', 'safetensors', 'transformers', 'triton', 'aiter', 'mori'):
    if importlib.util.find_spec(name) is None:
        raise RuntimeError(f'Base image is missing Python module: {name}')
for name, expected in EXPECTED.items():
    path = Path(name)
    data = path.read_bytes().replace(b'\r\n', b'\n')
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise RuntimeError(f'{path}: final source differs from reviewed version; expected {expected}, got {actual}')
    ast.parse(data, filename=name)
print(f'PASS: {len(EXPECTED)} final source files; GPU validation runs separately')

# Loading providers needs neither a GPU nor a physical NIC during docker build.
# This checks image-side linkage, not compatibility with every host driver/firmware.
rdma_libraries = [ctypes.CDLL(name) for name in ('libibverbs.so.1', 'libionic.so.1', 'libmlx5.so.1')]
provider_dir = Path('/usr/lib/x86_64-linux-gnu/libibverbs')
for vendor in ('ionic', 'mlx5'):
    providers = sorted(provider_dir.glob(f'lib{vendor}-rdmav*.so'))
    if not providers:
        raise RuntimeError(f'Missing {vendor} libibverbs provider in {provider_dir}')
    for provider in providers:
        rdma_libraries.append(ctypes.CDLL(str(provider)))
        print(f'PASS: {vendor} provider load: {provider.resolve()}')
print('PASS: ionic and mlx5 userspace providers; NIC/host and RDMA transfer tests remain separate')
