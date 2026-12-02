# syntax=docker/dockerfile:1
# Single-file build: no COPY/ADD and no other local files are required.
# docker build --progress=plain -f Dockerfile -t dsv41-mori:clean .
# Build requires Docker Hub and GitHub; models/data are mounted only at runtime.
# All source changes and optional libionic overrides happen at build time.

ARG DEFAULT_BASE=rocm/sgl-dev:miles-rocm10-mi35x-20261117@sha256:643fcb97378ab456e6a06a34e02d850dccbfdc22ef2aa72d3c8098c53aa8afb1
ARG BASE_IMAGE=${DEFAULT_BASE}
FROM ${BASE_IMAGE} AS rocm_base

USER root
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV PYTORCH_ROCM_ARCH=gfx950 \
    PYTORCH_ALLOC_CONF=expandable_segments:False \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False



# Install only missing command-line tools; keep the base's compiled Python/GPU stack.
RUN <<'SH_DEPS'
set -euo pipefail
missing=()
for item in git:git curl:curl ip:iproute2 ibv_devinfo:ibverbs-utils; do
  command_name=${item%%:*}
  package_name=${item#*:}
  command -v "$command_name" >/dev/null || missing+=("$package_name")
done
if ((${#missing[@]})); then
  apt-get update
  DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends --no-upgrade \
    ca-certificates "${missing[@]}"
  rm -rf /var/lib/apt/lists/*
fi
SH_DEPS

# Mellanox/mlx5 hosts use the base's mlx5 provider; no ionic override is needed.
# For an ionic cluster that needs Liz's external 2410 library, provide its trusted
# HTTPS URL (.so or .deb) and SHA256 at BUILD time. Never copy it from NFS at startup.
ARG LIBIONIC_URL=""
ARG LIBIONIC_SHA256=""
RUN <<'SH_LIBIONIC'
set -euo pipefail
if [[ -z "$LIBIONIC_URL" && -z "$LIBIONIC_SHA256" ]]; then
  echo 'RDMA providers inherited from base; no external libionic override requested'
  exit 0
fi
: "${LIBIONIC_URL:?Provide both LIBIONIC_URL and LIBIONIC_SHA256}"
[[ "$LIBIONIC_URL" = https://* ]]
[[ "$LIBIONIC_SHA256" =~ ^[[:xdigit:]]{64}$ ]]
mkdir -p /tmp/dsv41-ionic /opt/dsv41
curl --fail --location --retry 3 --proto '=https' --proto-redir '=https' \
  "$LIBIONIC_URL" -o /tmp/dsv41-ionic/artifact
printf '%s  %s\n' "$LIBIONIC_SHA256" /tmp/dsv41-ionic/artifact | sha256sum --check --strict
python3 - <<'PY_LIBIONIC'
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

artifact = Path('/tmp/dsv41-ionic/artifact')
data = artifact.read_bytes()
name = 'libionic.so.1.1.2410'
if data.startswith(b'!<arch>\n'):
    root = Path('/tmp/dsv41-ionic/extracted')
    subprocess.run(['dpkg-deb', '--extract', str(artifact), str(root)], check=True)
    candidates = [p for p in root.rglob(name) if p.is_file() and not p.is_symlink()]
    if len(candidates) != 1:
        raise RuntimeError(f'Expected exactly one {name} in the package, found {len(candidates)}')
    source = candidates[0]
else:
    source = artifact
header = source.read_bytes()[:20]
if len(header) < 20 or header[:6] != b'\x7fELF\x02\x01' or int.from_bytes(header[18:20], 'little') != 62:
    raise RuntimeError('Expected an x86_64 little-endian ELF shared library')
lib = Path('/usr/lib/x86_64-linux-gnu')
target = lib / name
shutil.copyfile(source, target)
target.chmod(0o755)
for link, destination in ((lib/'libionic.so.1', name), (lib/'libionic.so', 'libionic.so.1'),
                          (lib/'libibverbs/libionic-rdmav34.so', '../'+name)):
    link.unlink(missing_ok=True)
    link.symlink_to(destination)
subprocess.run(['ldconfig'], check=True)
result = subprocess.run(['ldd', '-r', str(target)], text=True, capture_output=True, check=True)
if 'not found' in result.stdout + result.stderr or 'undefined symbol' in result.stdout + result.stderr:
    raise RuntimeError(result.stdout + result.stderr)
Path('/opt/dsv41/libionic-override.json').write_text(json.dumps({
    'url': os.environ['LIBIONIC_URL'], 'artifact_sha256': os.environ['LIBIONIC_SHA256'],
    'library_sha256': hashlib.sha256(target.read_bytes()).hexdigest(),
    'path': str(target), 'method': 'verified build-time library override, matching original swap_ionic.sh',
}, indent=2) + '\n')
PY_LIBIONIC
rm -rf /tmp/dsv41-ionic
SH_LIBIONIC


FROM rocm_base AS fetch_sources

# Pin the uploaded changes instead of following a moving main branch.
ARG DSV41_REPO=https://github.com/lizamd/AgenticRL_disagg.git
ARG DSV41_COMMIT=5044434bacc837022db9fbd452478e7833d7e74c
RUN git clone --filter=blob:none --no-checkout "${DSV41_REPO}" /opt/dsv41/src \
    && git -C /opt/dsv41/src checkout --detach "${DSV41_COMMIT}" \
    && test "$(git -C /opt/dsv41/src rev-parse HEAD)" = "${DSV41_COMMIT}"


FROM fetch_sources AS install_dsv41

# Apply the uploaded MORI / FP8 / FP4 changes to the base's editable source installs.
# Compiled ROCm, torch, MoRI and kernel packages stay at the base image versions.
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


FROM install_dsv41 AS runtime

ENV SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python \
    DSV41_QUANT_MAP=/data/dsv41/v41_quant_map.json \
    HF_HOME=/data/hf-cache \
    PYTHONUNBUFFERED=1

# Portable model metadata preparation tools.
RUN <<'SH_TOOLS'
set -euo pipefail
mkdir -p /opt/dsv41/tools /opt/dsv41/scripts
cp /opt/dsv41/src/miles/dsv41/patches/dsv41_cast_bf16.py /opt/dsv41/tools/
cat > /opt/dsv41/tools/build_quant_map.py <<'PY_QUANT_MAP'
import argparse, json, re, struct, glob, collections
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument("--source", required=True)
p.add_argument("--output", required=True)
a = p.parse_args()
S = a.source
assert glob.glob(S + "/*.safetensors"), "No safetensors shards in " + S
hdrs = {}
for f in sorted(glob.glob(S + "/*.safetensors")):
    with open(f, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        h = json.loads(fh.read(n))
    h.pop("__metadata__", None)
    hdrs.update(h)
fp8, fp4, other = {}, 0, collections.Counter()
EXP = re.compile(r"^layers\.\d+\.ffn\.experts\.\d+\.w[123]$")
for name, m in hdrs.items():
    if not name.endswith(".weight") or name.startswith(("mtp.", "vision.", "aligner.", "image_")):
        continue
    base = name[:-7]
    sc = hdrs.get(base + ".scale")
    if sc is None:
        other[m["dtype"]] += 1
        continue
    if m["dtype"] == "I8":
        assert EXP.match(base), base
        fp4 += 1
    elif m["dtype"] == "F8_E4M3":
        if base.endswith(".engram.embed"):
            continue                    # engram tables stay fp8 as stored, never re-quantized
        bo, bi = m["shape"][0] // sc["shape"][0], m["shape"][1] // sc["shape"][1]
        fp8[base] = [bo, bi]
    else:
        other["scaled_" + m["dtype"]] += 1
assert fp8 and fp4, "Checkpoint must contain FP8 dense and FP4 expert tensors"
Path(a.output).parent.mkdir(parents=True, exist_ok=True)
json.dump({"fp8": fp8, "n_fp4_experts": fp4}, open(a.output, "w"), indent=2)
print("MAP fp8_bases", len(fp8), "fp4_expert_tensors", fp4, "blocks", dict(collections.Counter(tuple(v) for v in fp8.values())), "unscaled", dict(other))
print("MAP sample fp8", list(fp8.items())[:4])
PY_QUANT_MAP
cat > /opt/dsv41/tools/overlay_cfg.py <<'PY_OVERLAY'
"""Create an engine overlay without modifying either input checkpoint."""
import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--original", required=True, type=Path)
p.add_argument("--bf16", required=True, type=Path)
p.add_argument("--output", required=True, type=Path)
a = p.parse_args()
original, bf16, output = (x.resolve() for x in (a.original, a.bf16, a.output))
if output == original or output == bf16:
    p.error("output must differ from both input checkpoints")
o = json.loads((original / "config.json").read_text())
b = json.loads((bf16 / "config.json").read_text())
b["quantization_config"] = o["quantization_config"]
assert list(original.glob("*.safetensors")), "original checkpoint has no shards"
output.mkdir(parents=True, exist_ok=True)
config = output / "config.json"
if config.exists() or config.is_symlink():
    raise FileExistsError(f"{config}: use a new output directory; refusing to overwrite config")
for source in original.iterdir():
    if source.name == "config.json" or not source.is_file():
        continue
    target = output / source.name
    if target.is_symlink() and target.resolve() == source.resolve():
        continue
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    target.symlink_to(source)
config.write_text(json.dumps(b, indent=2) + "\n")
print("Engine overlay:", output)
PY_OVERLAY
SH_TOOLS

# Container-side startup, model preparation and training helpers.
RUN <<'SH_SCRIPTS'
set -euo pipefail
cat > /opt/dsv41/scripts/prepare_models.sh <<'SCRIPT_PREPARE_MODELS_SH'
#!/usr/bin/env bash
set -euo pipefail
# Run once; all nodes must see the same files at the same /data paths.
python3 /opt/dsv41/tools/build_quant_map.py \
  --source /data/original --output /data/dsv41/v41_quant_map.json
python3 /opt/dsv41/tools/overlay_cfg.py \
  --original /data/original --bf16 /data/bf16 --output /data/native-textonly
SCRIPT_PREPARE_MODELS_SH
cat > /opt/dsv41/scripts/start_ray.sh <<'SCRIPT_START_RAY_SH'
#!/usr/bin/env bash
# Inside each container: ROLE=head|worker NET_IF=ens3 HEAD_IP=x bash start_ray.sh
set -euo pipefail
: "${ROLE:?Set ROLE=head or worker}"
: "${NET_IF:?Set NET_IF to the TCP interface shared by the nodes}"
case "$ROLE" in head|worker) ;; *) echo 'Invalid ROLE' >&2; exit 1;; esac
ip_addr=$(ip -o -4 addr show "$NET_IF" | awk '{split($4,a,"/"); print a[1]; exit}')
test -n "$ip_addr"
# Trainer RCCL uses TCP; MORI uses verbs independently. Remove conflicting inherited settings.
unset NCCL_IB_HCA NCCL_IB_GID_INDEX NCCL_DMABUF_ENABLE
export NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME="$NET_IF" GLOO_SOCKET_IFNAME="$NET_IF"
export SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python
: "${MORI_RDMA_DEVICES:?Set actual RDMA device(s), e.g. mlx5_0 or ionic_0}"
: "${MORI_IB_GID_INDEX:?Set the GID index verified for this fabric}"
export MORI_RDMA_DEVICES MORI_IB_GID_INDEX
ulimit -n 1048576
if [[ "$ROLE" = head ]]; then
  ray start --head --node-ip-address "$ip_addr" --port 6379 --dashboard-port 8277 --num-gpus 8 --disable-usage-stats
else
  : "${HEAD_IP:?Set HEAD_IP to the head node TCP address}"
  ray start --address "$HEAD_IP:6379" --node-ip-address "$ip_addr" --num-gpus 8 --disable-usage-stats
fi
SCRIPT_START_RAY_SH
cat > /opt/dsv41/scripts/train.sh <<'SCRIPT_TRAIN_SH'
#!/usr/bin/env bash
# Inside the head container, after Ray reports 32 GPUs.
set -euo pipefail
: "${HEAD_IP:?Set HEAD_IP to the head node TCP address}"
: "${NET_IF:?Set NET_IF to the trainer TCP interface}"
# The original MI355X run uses --hardware H200; verify the base launcher's preset semantics.
: "${HARDWARE_PRESET:?Set HARDWARE_PRESET after checking run_deepseek_v4_1.py; original script used H200}"
: "${MORI_RDMA_DEVICES:?Set actual RDMA device(s), e.g. mlx5_0 or ionic_0}"
: "${MORI_IB_GID_INDEX:?Set the GID index verified for this fabric}"
test -f /data/bf16/config.json
test -f /data/native-textonly/config.json
test -f /data/dsv41/v41_quant_map.json
test -f /data/datasets/gsm8k/train.parquet
mkdir -p /work/offload /work/models /work/save
unset NCCL_IB_HCA NCCL_IB_GID_INDEX NCCL_DMABUF_ENABLE
export NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME="$NET_IF" GLOO_SOCKET_IFNAME="$NET_IF"
export MILES_SCRIPT_EXTERNAL_RAY=1 RAY_ADDRESS="$HEAD_IP:6379"
export HF_HOME=/data/hf-cache PYTHONUNBUFFERED=1 SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python
export DSV41_QUANT_MAP=/data/dsv41/v41_quant_map.json
rdma=$MORI_RDMA_DEVICES
gid=$MORI_IB_GID_INDEX
python3 - <<'PY_RAY_CHECK'
import os
import ray
ray.init(address=os.environ['RAY_ADDRESS'])
count = ray.cluster_resources().get('GPU', 0)
if count < 32:
    raise RuntimeError(f'This original 3+1 launch requires 32 Ray GPUs; found {count}')
ray.shutdown()
PY_RAY_CHECK
cat > /work/sglang_fp8.yaml <<'YAML'
sglang:
  - name: actor
    model_path: /data/native-textonly
    update_weights: true
    num_gpus_per_engine: 8
    server_groups:
      - worker_type: regular
        num_gpus: 8
        num_gpus_per_engine: 8
        overrides:
          fp8_gemm_runner_backend: triton
YAML
cd /root/miles
# Keep the original executable launch flags, including pp-size=1; README topology differs.
exec python3 scripts/run_deepseek_v4_1.py train --model-name DeepSeek-V4.1 \
  --hf-checkpoint /data/bf16 --model-dir /work/models --data-dir /data/datasets --save-dir /work/save \
  --num-nodes 4 --rollout-num-nodes 1 --num-gpus-per-node 8 --hardware "$HARDWARE_PRESET" --task gsm8k --mode debug_minimal \
  --num-rollout 3 --rollout-batch-size 12 --n-samples-per-prompt 8 --rollout-max-response-len 512 --max-tokens-per-gpu 2048 \
  --load-from-hf --disk-offload --offload-disk-dir /work/offload \
  --rollout-gpus-per-engine 8 --sglang-mem-fraction-static 0.8 \
  --pp-size 1 --recompute full --no-check-weight-update \
  --extra-env-vars "NCCL_SOCKET_IFNAME=$NET_IF GLOO_SOCKET_IFNAME=$NET_IF NCCL_IB_DISABLE=1 MILES_DSV41_QUANT=1 DSV41_QUANT_MAP=$DSV41_QUANT_MAP MILES_P2P_REPLICA_MODEL_PATH=/data/native-textonly MORI_RDMA_DEVICES=$rdma MORI_IB_GID_INDEX=$gid SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python MILES_P2P_TARGETED_GATHER=1 MILES_P2P_ENGINE_GPU_COUNTS=8 MILES_P2P_ENGINE_EP=8" \
  --extra-args "--stream-optimizer-state-moment-dtype bf16 --update-weight-transfer-mode p2p --p2p-transport mori --sglang-remote-instance-weight-loader-start-seed-via-mori --update-weight-buffer-size 4294967296 --sglang-config /work/sglang_fp8.yaml --sglang-watchdog-timeout 1800 --update-weight-engine-request-timeout 3600" "$@"
SCRIPT_TRAIN_SH
cat > /opt/dsv41/scripts/smoke_test.sh <<'SCRIPT_SMOKE_TEST_SH'
#!/usr/bin/env bash
# Packaging smoke test authored for this Dockerfile; not a full Liz training test.
set -euo pipefail
python3 /opt/dsv41/scripts/check_install.py
python3 /opt/dsv41/src/miles/dsv41/tests/imp_test.py
python3 - <<'PY'
import os
import torch
import ray
import safetensors
import aiter
import sglang
import miles
from mori.io import BackendType, IOEngine, IOEngineConfig, RdmaBackendConfig, EngineDesc, MemoryDesc, MemoryLocationType
from miles.backends.megatron_utils.megatron_to_hf.processors import quantizer_dsv41
from miles.backends.training_utils.weight_update.protocols.transports.mori import MoriTransport
import sglang.srt.model_executor.model_runner_components.weight_updater
import sglang.srt.server_args
assert torch.version.hip, 'A ROCm PyTorch build is required'
for name in ('float8_e4m3fn', 'float8_e8m0fnu', 'float4_e2m1fn_x2'):
    assert hasattr(torch, name), f'Missing torch dtype: {name}'
assert torch.cuda.is_available(), 'ROCm GPU unavailable'
count = torch.cuda.device_count()
expected = int(os.environ.get('EXPECTED_GPU_COUNT', '8'))
assert count == expected, f'Expected {expected} visible GPUs, found {count}'
for index in range(count):
    value = torch.arange(16, dtype=torch.float32, device=f'cuda:{index}').sum().item()
    assert value == 120.0, (index, value)
    print(f'GPU {index}: {torch.cuda.get_device_name(index)}; arithmetic PASS')
print('ROCm:', torch.version.hip, '| GPUs:', count)
PY
if [[ "${CHECK_RDMA:-1}" = 0 ]]; then
  echo 'PASS: GPU smoke only; RDMA explicitly skipped'
  exit 0
fi
: "${MORI_RDMA_DEVICES:?Set actual RDMA device(s), e.g. mlx5_0 or ionic_0}"
command -v ibv_devinfo >/dev/null
IFS=',' read -r -a devices <<< "$MORI_RDMA_DEVICES"
for device in "${devices[@]}"; do
  device=${device//[[:space:]]/}
  [[ "$device" =~ ^[[:alnum:]_.:-]+$ ]]
  ibv_devinfo -d "$device"
  grep -q 'ACTIVE' /sys/class/infiniband/"$device"/ports/*/state
done
echo 'PASS: GPU smoke and active RDMA device query; no multi-node writes or model loading tested'
SCRIPT_SMOKE_TEST_SH
cat > /opt/dsv41/scripts/check_install.py <<'PY_CHECK'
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
PY_CHECK
python3 /opt/dsv41/scripts/check_install.py
SH_SCRIPTS

WORKDIR /root/miles
ENTRYPOINT []
CMD ["/bin/bash"]
