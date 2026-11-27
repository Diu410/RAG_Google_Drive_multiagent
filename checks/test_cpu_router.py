"""CPU-routing policy checks: stdlib only, no model downloads or inference."""
from pathlib import Path
import asyncio
from collections import OrderedDict
import os
import sys
import threading
import time
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'api'))
import cpu_router as router
from llm_contract import current_scope, GenerationScope, GenerationCancelled, GenerationDeadlineExceeded


class CPUIntentTests(unittest.TestCase):
    def test_uncertainty_and_margin_abstain(self):
        for scores in ({}, {'information': .9}, {'information': .65, 'create': .1},
                       {'information': .9, 'create': .86}, {'information': .8, 'create': .8}):
            self.assertIsNone(router.choose(scores))
        self.assertEqual(router.choose({'information': .8, 'create': .6}).label, 'information')

    def test_disabled_does_not_load_encoder(self):
        with patch.dict(os.environ, CPU_ROUTER_ENABLED='false'), patch.object(router, 'get_encoder') as load:
            self.assertIsNone(router.classify('Explain the requirements', 'test'))
        load.assert_not_called()

    def test_long_input_falls_back_without_truncation(self):
        with patch.dict(os.environ, CPU_ROUTER_ENABLED='true'), patch.object(router, 'get_encoder') as load:
            self.assertIsNone(router.classify('a' * 1601, 'test'))
        load.assert_not_called()

    def test_one_embedding_for_several_decisions_only_within_same_request(self):
        encoder = Mock()
        encoder.scores.return_value = {'information': .85, 'fact': .5}
        with patch.dict(os.environ, CPU_ROUTER_ENABLED='true'), patch.object(router, 'get_encoder', return_value=encoder):
            for _ in range(2):
                token = router.begin_trace()
                try:
                    router.classify('Explain the requirements', 'query')
                    router.classify('Explain the requirements', 'budget')
                    self.assertEqual([e['cache_hit'] for e in router.trace_info()['events']], [False, True])
                    self.assertNotIn('Explain the requirements', str(router.trace_info()))
                finally:
                    router.end_trace(token)
        self.assertEqual(encoder.scores.call_count, 2)
        self.assertIsNone(router.trace_info())

    def test_uncertain_results_are_also_request_cached(self):
        encoder = Mock()
        encoder.scores.return_value = {'information': .5, 'create': .49}
        with patch.dict(os.environ, CPU_ROUTER_ENABLED='true'), patch.object(router, 'get_encoder', return_value=encoder):
            token = router.begin_trace()
            try:
                self.assertIsNone(router.classify('ambiguous', 'query'))
                self.assertIsNone(router.classify('ambiguous', 'budget'))
            finally:
                router.end_trace(token)
        encoder.scores.assert_called_once()

    def test_failures_keep_fallback(self):
        with patch.dict(os.environ, CPU_ROUTER_ENABLED='true'), patch.object(router, 'get_encoder', side_effect=RuntimeError('private text')):
            self.assertIsNone(router.classify('question', 'query'))

    def test_missing_encoder_keeps_fallback(self):
        with patch.dict(os.environ, CPU_ROUTER_ENABLED='true'), patch.object(router, 'get_encoder', return_value=None):
            self.assertIsNone(router.classify('question', 'query'))

    def test_request_trace_is_shared_with_worker_thread(self):
        encoder = Mock()
        encoder.scores.return_value = {'information': .85, 'fact': .5}
        async def scenario():
            token = router.begin_trace()
            try:
                await asyncio.to_thread(router.classify, 'question', 'worker')
                router.classify('question', 'event_loop')
                self.assertEqual([row['cache_hit'] for row in router.trace_info()['events']], [False, True])
            finally:
                router.end_trace(token)
        with patch.dict(os.environ, CPU_ROUTER_ENABLED='true'), patch.object(router, 'get_encoder', return_value=encoder):
            asyncio.run(scenario())
        encoder.scores.assert_called_once()
        self.assertIsNone(router.trace_info())

    def test_cancel_and_deadline_propagate_without_encoder(self):
        with patch.dict(os.environ, CPU_ROUTER_ENABLED='true'), patch.object(router, 'get_encoder') as load:
            scope = GenerationScope('cancel')
            scope.cancelled.set()
            token = current_scope.set(scope)
            try:
                with self.assertRaises(GenerationCancelled):
                    router.classify('question', 'test')
            finally:
                current_scope.reset(token)
            token = current_scope.set(GenerationScope('deadline', deadline=time.perf_counter() - 1))
            try:
                with self.assertRaises(GenerationDeadlineExceeded):
                    router.classify('question', 'test')
            finally:
                current_scope.reset(token)
        load.assert_not_called()

    def test_name_comparison_is_optional_and_uses_shared_encoder(self):
        encoder = Mock()
        encoder.name_similarities.return_value = [.9]
        with patch.dict(os.environ, CPU_ROUTER_ENABLED='false'), patch.object(router, 'get_encoder') as load:
            self.assertIsNone(router.name_similarities('some title', ['existing title']))
        load.assert_not_called()
        with patch.dict(os.environ, CPU_ROUTER_ENABLED='true'), patch.object(router, 'get_encoder', return_value=encoder):
            self.assertEqual(router.name_similarities('some title', ['existing title']), [.9])
            self.assertIsNone(router.name_similarities('some title', ['title'] * 129))
        encoder.name_similarities.assert_called_once()

    def test_name_cache_is_bounded_and_queries_are_not_retained(self):
        class Vector:
            def __mul__(self, other):
                return self
            def sum(self):
                return 1.0
        encoder = router.IntentEncoder.__new__(router.IntentEncoder)
        encoder.lock = threading.RLock()
        encoder.name_vectors = OrderedDict()
        encoder.embed = Mock(side_effect=lambda _: Vector())
        for offset in range(0, 513, 100):
            encoder.name_similarities('query text', [f'name {i}' for i in range(offset, min(offset + 100, 513))])
        self.assertEqual(len(encoder.name_vectors), 512)
        self.assertNotIn('query text', encoder.name_vectors)
        self.assertNotIn('name 0', encoder.name_vectors)
        before = encoder.embed.call_count
        encoder.name_similarities('query text', ['name 512'])
        self.assertEqual(encoder.embed.call_count, before + 1)

    def test_deadline_inside_name_encoder_is_not_swallowed(self):
        encoder = Mock()
        encoder.name_similarities.side_effect = GenerationDeadlineExceeded('deadline')
        with patch.dict(os.environ, CPU_ROUTER_ENABLED='true'), patch.object(router, 'get_encoder', return_value=encoder):
            with self.assertRaises(GenerationDeadlineExceeded):
                router.name_similarities('some title', ['existing title'])


if __name__ == '__main__':
    unittest.main()
