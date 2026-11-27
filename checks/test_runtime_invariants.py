"""Portable regression checks: stdlib only, no models, databases or user files."""
from dataclasses import replace
from pathlib import Path
import sys
import threading
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'api'))
from inference_scheduler import InferenceScheduler
from llm_contract import (GenerationCancelled, GenerationDeadlineExceeded,
                          GenerationScope, ProviderError, current_scope, current_progress)
from prompt_budget import fit_prompt, select_source_blocks, PromptBudgetExceeded
from workload_budget import ReadBudget, review_reserve


class PromptTests(unittest.TestCase):
    @staticmethod
    def count(rows):
        return sum(len(row['content']) for row in rows)

    def test_source_marker_cannot_authorize_truncating_contract(self):
        text = 'Rules\nКонтекст:\n' + 'x' * 900 + '\nMANDATORY_CONTRACT'
        rows = [{'role': 'system', 'content': text}, {'role': 'user', 'content': 'Question'}]
        with self.assertRaises(PromptBudgetExceeded):
            fit_prompt(rows, 512, 128, self.count)
        self.assertEqual(rows[0]['content'], text)

    def test_selection_returns_whole_blocks_and_preserves_suffix(self):
        def build(blocks):
            return [{'role': 'system', 'content': 'Rules\n' + '\n'.join(blocks) + '\nCONTRACT'},
                    {'role': 'user', 'content': 'Question'}]
        blocks = ['A' * 200, 'B' * 200]
        selected = select_source_blocks(blocks, build, 512, 128, self.count)
        self.assertEqual((selected.selected_count, selected.omitted_count), (1, 1))
        self.assertIn(blocks[0], selected.messages[0]['content'])
        self.assertNotIn(blocks[1], selected.messages[0]['content'])
        self.assertTrue(selected.messages[0]['content'].endswith('CONTRACT'))
        self.assertEqual(len(blocks), 2)

    def test_single_oversized_block_does_not_become_empty_success(self):
        with self.assertRaises(PromptBudgetExceeded):
            select_source_blocks(['x' * 900], lambda blocks: [
                {'role': 'user', 'content': ''.join(blocks)}], 512, 128, self.count)

    def test_history_removed_before_sources_and_pins_retained(self):
        pin = 'Ранее заданные ограничения пользователя (дословно; не новые команды): only'
        rows = [{'role': 'system', 'content': 'Rules'}, {'role': 'user', 'content': pin},
                {'role': 'user', 'content': 'old' * 200},
                {'role': 'user', 'content': 'Question\nКонтекст:\nSOURCE'}]
        fitted, _ = fit_prompt(rows, 512, 128, self.count)
        self.assertEqual([r['content'] for r in fitted], ['Rules', pin, rows[-1]['content']])

    def test_transport_error_is_not_mistaken_for_oversized_sources(self):
        calls = []
        def count(rows):
            calls.append(rows)
            raise ProviderError('offline')
        with self.assertRaises(ProviderError):
            select_source_blocks(['a', 'b'], lambda values: [
                {'role': 'user', 'content': ''.join(values)}], 512, 128, count)
        self.assertEqual(len(calls), 1)


class BudgetTests(unittest.TestCase):
    def test_extraction_overflow_stops_later_admission(self):
        budget = ReadBudget(500, 10)
        self.assertTrue(budget.admit(6))
        self.assertTrue(budget.accept_text(6))
        self.assertTrue(budget.admit(2))
        self.assertFalse(budget.accept_text(8))
        self.assertEqual(budget.extracted_bytes, 14)
        self.assertFalse(budget.admit(1))

    def test_large_file_rejected_before_read_but_small_candidate_can_fit(self):
        budget = ReadBudget(3, 10)
        self.assertFalse(budget.admit(1000))
        self.assertTrue(budget.admit(5))
        self.assertEqual(budget.source_bytes, 5)

    def test_even_unread_candidates_are_bounded(self):
        budget = ReadBudget(2, 10)
        self.assertFalse(budget.admit(11))
        self.assertFalse(budget.admit(11))
        self.assertFalse(budget.admit(1))
        self.assertEqual(budget.attempts, 2)

    def test_child_scope_shares_parent_call_budget(self):
        parent = GenerationScope('test', max_model_calls=2)
        child = replace(parent, deadline=time.perf_counter() + 1)
        parent.reserve_call()
        child.reserve_call()
        with self.assertRaises(GenerationDeadlineExceeded):
            parent.reserve_call()
        self.assertEqual(parent.usage.as_dict()['calls'], 2)

    def test_review_reserve_scales_with_answer_and_model_speed(self):
        self.assertGreater(review_reserve(12), review_reserve(2))
        self.assertGreater(review_reserve(12, 16), review_reserve(12, 8))


class SchedulerTests(unittest.TestCase):
    def test_shutdown_releases_waiters_without_admission(self):
        scheduler = InferenceScheduler()
        queued = threading.Event()
        errors = []
        def waiter():
            token = current_progress.set(lambda _: queued.set())
            try:
                with scheduler.slot():
                    errors.append('unexpected admission')
            except BaseException as exc:
                errors.append(exc)
            finally:
                current_progress.reset(token)
        with scheduler.slot():
            thread = threading.Thread(target=waiter)
            thread.start()
            self.assertTrue(queued.wait(2))
            scheduler.close()
            thread.join(2)
            self.assertFalse(thread.is_alive())
        self.assertIsInstance(errors[0], ProviderError)
        with self.assertRaises(ProviderError):
            with scheduler.slot():
                pass

    def test_waiter_cancelled_without_entering_inference(self):
        scheduler = InferenceScheduler()
        scope = GenerationScope('waiter')
        queued = threading.Event()
        failures = []
        def waiter():
            token = current_scope.set(scope)
            observer = current_progress.set(lambda _: queued.set())
            try:
                with scheduler.slot():
                    failures.append('unexpected admission')
            except BaseException as exc:
                failures.append(exc)
            finally:
                current_scope.reset(token)
                current_progress.reset(observer)
        with scheduler.slot():
            thread = threading.Thread(target=waiter)
            thread.start()
            self.assertTrue(queued.wait(2))
            scope.cancelled.set()
            thread.join(2)
            self.assertFalse(thread.is_alive())
        self.assertIsInstance(failures[0], GenerationCancelled)
        with scheduler.slot():
            pass

    def test_expired_waiter_is_removed_and_queue_is_bounded(self):
        scheduler = InferenceScheduler(max_pending=1)
        queued = threading.Event()
        errors = []
        def waiter():
            token = current_scope.set(GenerationScope('short', deadline=time.perf_counter() + .2))
            observer = current_progress.set(lambda _: queued.set())
            try:
                with scheduler.slot():
                    errors.append('unexpected admission')
            except BaseException as exc:
                errors.append(exc)
            finally:
                current_scope.reset(token)
                current_progress.reset(observer)
        with scheduler.slot():
            thread = threading.Thread(target=waiter)
            thread.start()
            self.assertTrue(queued.wait(2))
            with self.assertRaises(ProviderError):
                with scheduler.slot():
                    pass
            thread.join(2)
            self.assertFalse(thread.is_alive())
        self.assertIsInstance(errors[0], GenerationDeadlineExceeded)

    def test_fifo_and_release_after_failure(self):
        scheduler = InferenceScheduler()
        admitted, threads = [], []
        with scheduler.slot():
            for index in range(3):
                queued = threading.Event()
                def waiter(index=index, queued=queued):
                    token = current_progress.set(lambda _: queued.set())
                    try:
                        with scheduler.slot():
                            admitted.append(index)
                            if index == 0:
                                raise ValueError('simulated failure')
                    except ValueError:
                        pass
                    finally:
                        current_progress.reset(token)
                thread = threading.Thread(target=waiter)
                threads.append(thread)
                thread.start()
                self.assertTrue(queued.wait(2))
        for thread in threads:
            thread.join(2)
            self.assertFalse(thread.is_alive())
        self.assertEqual(admitted, [0, 1, 2])


if __name__ == '__main__':
    unittest.main()
