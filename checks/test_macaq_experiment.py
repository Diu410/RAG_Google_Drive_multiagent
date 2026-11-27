"""Offline plan/integrity tests; not evidence of MACaQ inference quality."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location('macaq_experiment',
    Path(__file__).resolve().parents[1] / 'scripts/macaq_experiment.py')
MACAQ = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MACAQ)


class MACaQExperimentTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.model = self.root / 'model.gguf'
        self.model.write_bytes(b'GGUF fake offline test artifact')
        self.recipe = {'completed': True, 'format': 'IQ4_XS', 'vq': True,
            'method': 'MACAQ D1 + Hadamard + vector-codebook refinement',
            'hadamard_block': 64, 'output': {'bytes': self.model.stat().st_size,
            'sha256': hashlib.sha256(self.model.read_bytes()).hexdigest()}}

    def save_recipe(self):
        self.model.with_suffix('.recipe.json').write_text(json.dumps(self.recipe))

    def test_completed_recipe_and_integrity(self):
        self.save_recipe()
        self.assertEqual(MACAQ.validate_artifact(self.model)['sha256'], self.recipe['output']['sha256'])

    def test_plain_iq4_xs_without_recipe_rejected(self):
        with self.assertRaises(FileNotFoundError):
            MACAQ.validate_artifact(self.model)

    def test_wrong_method_codec_or_incomplete_rejected(self):
        for key, value in [('method', 'ordinary IQ4_XS'), ('format', 'Q4_K_M'),
                           ('completed', False), ('vq', False), ('hadamard_block', 32)]:
            with self.subTest(key=key):
                original = self.recipe[key]
                self.recipe[key] = value
                self.save_recipe()
                with self.assertRaises(ValueError):
                    MACAQ.validate_artifact(self.model)
                self.recipe[key] = original

    def test_modified_weights_rejected(self):
        self.save_recipe()
        self.model.write_bytes(b'GGUF changed')
        with self.assertRaises(ValueError):
            MACAQ.validate_artifact(self.model)

    def test_wrong_magic_rejected(self):
        self.model.write_bytes(b'fake')
        self.save_recipe()
        with self.assertRaises(ValueError):
            MACAQ.validate_artifact(self.model)

    def test_preparation_is_separate_and_defaults_to_cpu(self):
        before = sorted(self.root.iterdir())
        plan = MACAQ.preparation_plan(self.root, '/separate/python')
        self.assertEqual(plan['base_model'], 'Qwen/Qwen3-4B')
        quantize = plan['commands'][1]
        self.assertEqual(quantize[quantize.index('--device') + 1], 'cpu')
        self.assertEqual(quantize[quantize.index('--gpu-layers') + 1], '0')
        self.assertEqual(quantize[quantize.index('--format') + 1], 'IQ4_XS')
        self.assertNotIn('IQ4_XS', plan['commands'][2])
        self.assertIn('Q4_K_M', plan['commands'][2])
        self.assertEqual(sorted(self.root.iterdir()), before)

    def test_comparison_uses_same_runtime_and_arguments(self):
        plan = MACAQ.comparison_plan(self.root, '/separate/python', 'Real user question')
        first, second = plan['arms']
        self.assertTrue(plan['sequential'])
        for key in ('throughput_argv', 'answer_argv'):
            a, b = first[key].copy(), second[key].copy()
            flag = '-m' if key == 'throughput_argv' else '--model'
            a[a.index(flag) + 1] = b[b.index(flag) + 1] = 'MODEL'
            self.assertEqual(a, b)
        self.assertNotIn('--thinking', first['answer_argv'])

    def test_linux_plan_paths_do_not_depend_on_host_os(self):
        plan = MACAQ.preparation_plan('/opt/MACaQ', '/opt/MACaQ/.venv/bin/python')
        self.assertEqual(plan['commands'][0][1],
                         '/opt/MACaQ/llamacpp/llama.cpp/convert_hf_to_gguf.py')
        plan = MACAQ.comparison_plan('/opt/MACaQ', '/python', 'question')
        self.assertEqual(plan['arms'][0]['throughput_argv'][0],
                         '/opt/MACaQ/llamacpp/llama.cpp/build/bin/llama-bench')


if __name__ == '__main__':
    unittest.main()
