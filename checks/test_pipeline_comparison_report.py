"""Report transport checks, not a claim of model correctness."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


SPEC = importlib.util.spec_from_file_location('pipeline_report',
    Path(__file__).resolve().parents[1] / 'scripts/report_pipeline_models.py')
REPORT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(REPORT)


class PipelineComparisonReportTests(unittest.TestCase):
    def test_empty_runs_do_not_claim_completed_manual_review(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            REPORT.report([root], root / 'report.md')
            text = (root / 'report.md').read_text(encoding='utf-8')
            self.assertIn('Не завершён', text)
            self.assertIn('не проверена', text)

    def test_factual_match_and_pipeline_completion_remain_separate(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run = root / 'round-1-model-complex'
            run.mkdir()
            data = {
                'execution.json': dict(model='candidate', model_path='model.gguf',
                    model_sha256='test', suite='complex', exit_code=1, seconds=5),
                'complex-results.json': [dict(phase='answers', id='case', seconds=3,
                    passed=False, checks=dict(completed=False, answer_supported=False,
                        review_completed=False, fact=True), response={})],
            }
            for filename, value in data.items():
                (run / filename).write_text(json.dumps(value), encoding='utf-8')
            REPORT.report([root], root / 'report.md')
            text = (root / 'report.md').read_text(encoding='utf-8')
            self.assertIn('| candidate | 0/1 | 1/1 |', text)
            self.assertIn('FAIL', text)
            self.assertIn('exit `1`', text)
            self.assertIn('| candidate | 0 | 0 | 0 | 0 | 0 | 0 |', text)
            data['complex-results.json'][0]['response'] = dict(task_status='COMPLETED',
                plan_status='INCOMPLETE', answer='Достигнут лимит времени задачи.')
            (run / 'complex-results.json').write_text(json.dumps(data['complex-results.json']), encoding='utf-8')
            REPORT.report([root], root / 'report.md')
            text = (root / 'report.md').read_text(encoding='utf-8')
            self.assertIn('| candidate | 0 | 1 | 1 | 0 | 0 | 0 |', text)


if __name__ == '__main__':
    unittest.main()
