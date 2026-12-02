"""Apply the vendored Liz changes during image build."""
import ast
import os
from pathlib import Path
import shutil
import subprocess

PATCHES = Path(__file__).resolve().parents[1] / 'patches' / 'liz'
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
