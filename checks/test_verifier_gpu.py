"""GPU experiment contract/scoring checks without CUDA, models or downloads."""
import ast
import inspect
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import evaluate_verifier_gpu as gpu


class GpuExperimentTests(unittest.TestCase):
    def test_no_cpu_fallback(self):
        fake = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
        with patch.dict(sys.modules, torch=fake), patch.object(gpu.VerdictModel, '__init__') as load:
            with self.assertRaisesRegex(RuntimeError, 'no CPU fallback'):
                gpu.GpuVerdictModel('.')
            load.assert_not_called()

    def test_low_vram_refuses_load(self):
        fake = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True,
            mem_get_info=lambda _: (1024, 6144*1024*1024)))
        with patch.dict(sys.modules, torch=fake), patch.object(gpu.VerdictModel, '__init__') as load:
            with self.assertRaisesRegex(RuntimeError, 'free VRAM'):
                gpu.GpuVerdictModel('.')
            load.assert_not_called()

    def test_generation_and_tokenization_contract_match_cpu(self):
        def keyword_calls(path):
            tree = ast.parse(path.read_text(encoding='utf-8'))
            methods = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'predict']
            self.assertEqual(len(methods), 1)
            return {call.func.attr: ast.dump(ast.Dict(
                keys=[ast.Constant(k.arg) for k in call.keywords], values=[k.value for k in call.keywords]))
                for call in ast.walk(methods[0]) if isinstance(call, ast.Call)
                and isinstance(call.func, ast.Attribute) and call.func.attr in {'generate', 'apply_chat_template'}}
        self.assertEqual(keyword_calls(ROOT/'api/evidence_verifier_worker.py'), keyword_calls(Path(gpu.__file__)))
        source = inspect.getsource(gpu.GpuVerdictModel.predict)
        self.assertIn('len(ids) + 64 > 1024', source)
        self.assertIn("device='cuda:0'", source)
        self.assertIn('self.torch.cuda.synchronize()', source)
        self.assertIn('self.model.disable_adapter() if base', source)

    def test_binary_and_three_class_are_different(self):
        labels = [dict(id='a', expected={'verdict': 'SUPPORTED'}),
                  dict(id='b', expected={'verdict': 'CONTRADICTED'}),
                  dict(id='c', expected={'verdict': 'INSUFFICIENT'})]
        rows = [dict(id='a', verdict='SUPPORTED', elapsed_seconds=1),
                dict(id='b', verdict='INSUFFICIENT', elapsed_seconds=3),
                dict(id='c', verdict='UNAVAILABLE', elapsed_seconds=2)]
        report = gpu.score_rows(labels, rows, 'lora')
        self.assertEqual(report['binary_correct'], 2)
        self.assertEqual(report['three_class_correct'], 1)
        self.assertEqual(report['unavailable'], 1)
        self.assertEqual(report['median_seconds'], 2)
        self.assertEqual(report['false_rejections'], 0)

    def test_invalid_primary_value_is_not_a_verdict(self):
        labels = [dict(id='a', expected={'verdict': 'SUPPORTED'})]
        report = gpu.score_rows(labels, [dict(id='a', supported='false')], 'primary')
        self.assertEqual(report['unavailable'], 1)
        self.assertEqual(report['binary_correct'], 0)

    def test_missing_duplicate_or_unknown_predictions_rejected(self):
        labels = [dict(id='a', expected={'verdict': 'SUPPORTED'})]
        for rows in ([], [dict(id='b')], [dict(id='a'), dict(id='a')]):
            with self.assertRaises(ValueError):
                gpu.score_rows(labels, rows, 'lora')


if __name__ == '__main__':
    unittest.main()
