# syntax=docker/dockerfile:1
# Build from this single file: docker build -t dsv41-mori:clean - < Dockerfile
ARG BASE_IMAGE=rocm/sgl-dev:miles-rocm10-mi35x-20261117@sha256:643fcb97378ab456e6a06a34e02d850dccbfdc22ef2aa72d3c8098c53aa8afb1
FROM ${BASE_IMAGE}

USER root
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# Download Liz's uploaded changes at a fixed revision.
ARG DSV41_REPO=https://github.com/lizamd/AgenticRL_disagg.git
ARG DSV41_COMMIT=5044434bacc837022db9fbd452478e7833d7e74c
RUN git clone --filter=blob:none --no-checkout "${DSV41_REPO}" /opt/dsv41/src \
    && git -C /opt/dsv41/src checkout --detach "${DSV41_COMMIT}" \
    && test "$(git -C /opt/dsv41/src rev-parse HEAD)" = "${DSV41_COMMIT}"

# Apply Liz's MORI, quantization, offload and weight-reload patches.
RUN python3 - <<'PY_INSTALL'
"""Build-only installer embedded in the standalone Dockerfile."""
import ast
import os
from pathlib import Path
import shutil
import subprocess

PATCHES = Path('/opt/dsv41/src/miles/dsv41/patches')
MILES = Path('/root/miles')
SGLANG = Path('/sgl-workspace/sglang')


def replace(path, old, new):
    text = path.read_text()
    if old not in text:
        raise RuntimeError(f'{path}: expected source anchor missing')
    path.write_text(text.replace(old, new), newline='\n')


def apply(repo, filename, *exclude):
    command = ['git', '-c', f'safe.directory={repo}', '-C', str(repo), 'apply',
               '--exclude=tests/*', '--exclude=test/*', '--exclude=docs/*', '--exclude=examples/*',
               *[f'--exclude={name}' for name in exclude]]
    diff = str(PATCHES / 'upstream' / filename)
    if subprocess.run(command + ['--check', diff]).returncode == 0:
        subprocess.run(command + [diff], check=True)
    elif subprocess.run(command + ['--reverse', '--check', diff]).returncode != 0:
        raise RuntimeError(f'{filename}: incompatible or partially applied changes')


# Resolve helper inputs inside the cloned repository, never through a personal NFS path.
for name in ('dsv41q_patch.py', 'expert_scatter_patch.py'):
    replace(PATCHES / name, '/shared_nfs/USER/dsv41/tools', PATCHES.as_posix())

quantizer = PATCHES / 'quantizer_dsv41.py'
replace(quantizer, 'sys.path.insert(0, "/shared_nfs/USER/dsv41/tools")\nimport dsv41_quant as _Q  # noqa: E402',
        'from . import dsv41_quant as _Q')
replace(quantizer, 'import sys', 'import os')
replace(quantizer, '"/shared_nfs/USER/dsv41/v41_quant_map.json"',
        'os.environ.get("DSV41_QUANT_MAP", "/data/dsv41/v41_quant_map.json")')

apply(SGLANG, 'sglang_pr47890_remote_weight_loader_mori.diff',
      'python/sglang/srt/arg_groups/field_order.py')
field_order = SGLANG / 'python/sglang/srt/arg_groups/field_order.py'
if '"remote_instance_weight_loader_start_seed_via_mori"' not in field_order.read_text():
    anchor = '    "remote_instance_weight_loader_start_seed_via_nixl",\n'
    replace(field_order, anchor, anchor + '    "remote_instance_weight_loader_start_seed_via_mori",\n')
apply(MILES, 'miles_pr4607_mori_p2p_transport.diff')

rotary = Path('/sgl-workspace/aiter/aiter/rotary_embedding.py')
if 'def _yarn_linear_ramp_mask_cuda(' not in rotary.read_text():
    replace(rotary, '_yarn_linear_ramp_mask(low, high, self.rotary_dim // 2, dtype=dtypes.fp32)',
            '_yarn_linear_ramp_mask_cuda(low, high, self.rotary_dim // 2, dtype=dtypes.fp32)')
    with rotary.open('a') as output:
        output.write("\n\ndef _yarn_linear_ramp_mask_cuda(*a, **k):\n    with torch.device('cuda'):\n        return _yarn_linear_ramp_mask(*a, **k)\n")
launcher = MILES / 'scripts/run_deepseek_v4_1.py'
if '"SGLANG_DSV4_FP4_EXPERTS": "1"' not in launcher.read_text():
    replace(launcher, '"SGLANG_DSV4_FP4_EXPERTS": "0"', '"SGLANG_DSV4_FP4_EXPERTS": "1"')

# Preserve the tested order of the original source changes.
for name in ('patch_cell', 'patch_cell2', 'patch_cell3', 'dsv41q_patch',
             'launcher_env_patch', 'replica_path_patch', 'engine_mx_patch',
             'a16w4_inplace_patch', 'replica_shape_patch', 'a16w4_restore_patch',
             'a16w4_copyrebind_patch', 'aiter_fp4_inplace_patch',
             'a16w4_restore_dtype_patch', 'expert_scatter_patch'):
    subprocess.run(['python3', str(PATCHES / (name + '.py'))], check=True)

processors = MILES / 'miles/backends/megatron_utils/megatron_to_hf/processors'
shutil.copyfile(PATCHES / 'dsv41_quant.py', processors / 'dsv41_quant.py')
PY_INSTALL

# Verify patched sources without requiring a GPU during docker build.
RUN python3 - <<'PY_VERIFY'
"""GPU-free dependency and final source checks for the standalone image."""
import ast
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
PY_VERIFY

ENV DSV41_QUANT_MAP=/data/dsv41/v41_quant_map.json \
    PYTORCH_ALLOC_CONF=expandable_segments:False \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False

WORKDIR /root/miles
ENTRYPOINT []
CMD ["/bin/bash"]
