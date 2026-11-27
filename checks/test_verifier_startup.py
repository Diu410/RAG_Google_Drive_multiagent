"""Startup profiling summary and process refusal without CUDA or model imports."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('verifier_startup_profile', ROOT/'scripts/profile_verifier_startup.py')
profile = importlib.util.module_from_spec(spec)
spec.loader.exec_module(profile)


class StartupProfileTests(unittest.TestCase):
    def sample(self, seconds):
        return dict(status='completed', ready_seconds=seconds+2, stages=[
            dict(stage='import_torch', seconds=seconds),
            dict(stage='warmup_verdict', seconds=2),
            dict(stage='hot_prediction_1', seconds=1)])

    def test_stage_medians_do_not_add_hot_predictions_to_startup(self):
        result = profile.summarize([self.sample(10), self.sample(20)])
        self.assertEqual(result['ready_seconds'], 17)
        self.assertEqual(result['stages'][0]['median_seconds'], 15)
        self.assertFalse(result['stages'][-1]['startup_stage'])

    def test_failed_or_empty_profiles_are_not_success(self):
        for profiles in ([], [dict(status='failed')]):
            with self.assertRaises(ValueError):profile.summarize(profiles)

    def test_different_stage_contracts_are_not_merged(self):
        first, second = self.sample(10), self.sample(20)
        second['stages'].pop()
        with self.assertRaises(ValueError):profile.summarize([first, second])

    def test_foreign_llama_refused_without_kill(self):
        with patch.object(profile.os, 'name', 'nt'), patch.object(profile.subprocess, 'run',
                return_value=SimpleNamespace(stdout='"llama-server.exe","123"')) as run:
            with self.assertRaisesRegex(RuntimeError, 'not stopping'):
                profile.refuse_servers()
            self.assertEqual(run.call_count, 1)
            self.assertEqual(run.call_args.args[0][0], 'tasklist')

    def test_no_torch_import_on_profiler_import(self):
        # No heavyweight dependencies are imported by loading this module.
        with patch.dict(sys.modules, {'torch': None, 'transformers': None, 'peft': None}):
            spec.loader.exec_module(profile)


if __name__ == '__main__':unittest.main()
