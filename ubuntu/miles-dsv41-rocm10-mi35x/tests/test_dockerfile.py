"""CPU-only checks of tools extracted from the single-file Dockerfile."""
import ast
import json
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import unittest

DOCKERFILE = Path(__file__).resolve().parents[1] / 'Dockerfile'
TEXT = DOCKERFILE.read_text(encoding='utf-8')


def body(marker):
    pattern = r"<<'" + re.escape(marker) + r"'\n(.*?)\n" + re.escape(marker) + r'(?:\n|$)'
    match = re.search(pattern, TEXT, re.S)
    if not match:
        raise AssertionError(f'Missing embedded block: {marker}')
    return match.group(1) + '\n'


def run_tool(root, marker, *args):
    script = root / (marker + '.py')
    script.write_text(body(marker), encoding='utf-8')
    return subprocess.run([sys.executable, str(script), *map(str, args)],
                          capture_output=True, text=True)


class DockerfileTest(unittest.TestCase):
    def test_singlefile_contract_and_embedded_python(self):
        self.assertIsNone(re.search(r'^(COPY|ADD)\s', TEXT, re.M))
        self.assertIn('5044434bacc837022db9fbd452478e7833d7e74c', TEXT)
        self.assertNotIn('cat > /opt/dsv41/scripts/install_ionic.sh', TEXT)
        for marker in ('PY_INSTALL', 'PY_QUANT_MAP', 'PY_OVERLAY', 'PY_CHECK',
                       'PY_LIBIONIC', 'PY_RAY_CHECK', 'PY'):
            ast.parse(body(marker), filename=marker)
        checker = ast.parse(body('PY_CHECK'))
        expected = next(ast.literal_eval(node.value) for node in checker.body
                        if isinstance(node, ast.Assign)
                        and any(isinstance(t, ast.Name) and t.id == 'EXPECTED' for t in node.targets))
        self.assertEqual(len(expected), 23)

    def test_quant_map_uses_headers_and_rejects_empty_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'checkpoint'
            source.mkdir()
            header = {
                'layers.0.attn.wq.weight': {'dtype': 'F8_E4M3', 'shape': [64, 96]},
                'layers.0.attn.wq.scale': {'dtype': 'F8_E8M0', 'shape': [2, 3]},
                'layers.0.ffn.experts.0.w1.weight': {'dtype': 'I8', 'shape': [64, 48]},
                'layers.0.ffn.experts.0.w1.scale': {'dtype': 'F8_E8M0', 'shape': [64, 3]},
                'mtp.0.weight': {'dtype': 'F8_E4M3', 'shape': [32, 32]},
            }
            payload = json.dumps(header).encode()
            (source / 'model.safetensors').write_bytes(struct.pack('<Q', len(payload)) + payload)
            output = root / 'map.json'
            result = run_tool(root, 'PY_QUANT_MAP', '--source', source, '--output', output)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(output.read_text()), {
                'fp8': {'layers.0.attn.wq': [32, 32]}, 'n_fp4_experts': 1})
            empty = root / 'empty'
            empty.mkdir()
            result = run_tool(root, 'PY_QUANT_MAP', '--source', empty, '--output', output)
            self.assertNotEqual(result.returncode, 0)

    def test_overlay_preserves_inputs_and_refuses_config_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original, bf16, output = (root / name for name in ('original', 'bf16', 'engine'))
            original.mkdir()
            bf16.mkdir()
            native = {'quantization_config': {'quant_method': 'fixture'}}
            trainer = {'architectures': ['TextModel'], 'hidden_size': 64}
            (original / 'config.json').write_text(json.dumps(native))
            (bf16 / 'config.json').write_text(json.dumps(trainer))
            shard = original / 'model.safetensors'
            shard.write_bytes(b'fixture')
            probe = root / 'symlink-probe'
            try:
                probe.symlink_to(shard)
                probe.unlink()
            except OSError as exc:
                self.skipTest(f'OS does not permit symlink creation: {exc}')
            args = ('--original', original, '--bf16', bf16, '--output', output)
            result = run_tool(root, 'PY_OVERLAY', *args)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual((output / shard.name).resolve(), shard.resolve())
            self.assertEqual(json.loads((output / 'config.json').read_text()),
                             dict(trainer, quantization_config=native['quantization_config']))
            self.assertEqual(json.loads((original / 'config.json').read_text()), native)
            self.assertEqual(json.loads((bf16 / 'config.json').read_text()), trainer)
            self.assertNotEqual(run_tool(root, 'PY_OVERLAY', *args).returncode, 0)


if __name__ == '__main__':
    unittest.main()
