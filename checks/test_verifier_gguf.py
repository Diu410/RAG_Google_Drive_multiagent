"""Native-verifier transport/build checks without CUDA, downloads or weights."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import evaluate_verifier_gguf as native


class NativeVerifierTests(unittest.TestCase):
    def test_restricted_prompt_preserves_source_text_and_disabled_thinking(self):
        messages = native.render_messages('Три карты?', [dict(id='s', text='Не две, а три.\nУсловие: если есть ключ.')])
        prompt = native.render_prompt(messages)
        self.assertIn(messages[1]['content'], prompt)
        self.assertTrue(prompt.startswith('<|im_start|>system\n'+native.SYSTEM))
        self.assertTrue(prompt.endswith('<|im_start|>assistant\n<think>\n\n</think>\n\n'))

    def test_altered_system_history_and_tools_are_not_silently_rendered(self):
        for messages in ([dict(role='user', content='x')],
                [dict(role='system', content='altered'), dict(role='user', content='x')],
                native.render_messages('x', [])+[dict(role='assistant', content='old')]):
            with self.assertRaises(ValueError):native.render_prompt(messages)

    def test_only_eos_can_confirm(self):
        text = '{"verdict":"SUPPORTED"}'
        self.assertEqual(native.validate_completion(dict(content=text, stop_type='eos')), 'SUPPORTED')
        for stop in ('limit', 'word', '', None):
            self.assertEqual(native.validate_completion(dict(content=text, stop_type=stop)), 'UNAVAILABLE')

    def test_json_extras_and_duplicate_verdict_cannot_confirm(self):
        for text in ('{"verdict":"SUPPORTED","explanation":"x"}',
                '{"verdict":"SUPPORTED","verdict":"SUPPORTED"}'):
            self.assertEqual(native.validate_completion(dict(content=text, stop_type='eos')), 'INVALID')

    def test_prediction_ids_must_match_exactly(self):
        row = dict(id='a', verdict='SUPPORTED', token_ids=[1])
        for rows, reference in (([row,row], [row]), ([row], []), ([], [row])):
            with self.assertRaises(ValueError):native.compare_predictions(rows, reference)

    def test_verdict_change_is_preserved_not_called_equivalent(self):
        old = dict(id='a', verdict='INSUFFICIENT', token_ids=[1])
        new = dict(id='a', verdict='SUPPORTED', token_ids=[2])
        self.assertEqual(native.compare_predictions([new], [old])[0]['native'], 'SUPPORTED')

    def test_archive_selects_only_conversion_sources(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp);archive = root/'source.zip'
            with zipfile.ZipFile(archive, 'w') as source:
                source.writestr('project/convert_hf_to_gguf.py', '# source')
                source.writestr('project/conversion/qwen.py', '# source')
                source.writestr('project/unrelated/big.c', '# not selected')
            native.extract_sources(archive, root/'out')
            self.assertTrue((root/'out/conversion/qwen.py').exists())
            self.assertFalse((root/'out/unrelated').exists())

    def test_archive_traversal_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp);archive = root/'source.zip'
            with zipfile.ZipFile(archive, 'w') as source:source.writestr('project/../escape.py', 'bad')
            with self.assertRaises(ValueError):native.extract_sources(archive, root/'out')
            self.assertFalse((root/'escape.py').exists())

    def test_archive_windows_drive_and_stream_paths_refused(self):
        for name in ('project/conversion/C:/escape.py', 'project/conversion/file.py:stream'):
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp);archive = root/'source.zip'
                with zipfile.ZipFile(archive, 'w') as source:source.writestr(name, 'bad')
                with self.assertRaises(ValueError):native.extract_sources(archive, root/'out')

    def fake_server(self, token_ids):
        server = native.NativeServer.__new__(native.NativeServer)
        server.url = 'http://127.0.0.1:1';calls = []
        class Client:
            def post(self, url, **kwargs):
                calls.append((url, kwargs))
                value = dict(tokens=token_ids) if url.endswith('/tokenize') else dict(
                    content='{"verdict":"SUPPORTED"}', stop_type='eos', tokens=[2], truncated=False,
                    tokens_evaluated=len(token_ids), timings=dict(cache_n=0))
                response = SimpleNamespace(json=lambda:value)
                response.raise_for_status = lambda:response
                return response
        server.client = Client()
        return server, calls

    def test_input_token_mismatch_never_generates(self):
        server, calls = self.fake_server([9])
        with self.assertRaisesRegex(ValueError, 'tokenizer differs'):
            server.predict(dict(id='a', prompt='x', token_ids=[1]))
        self.assertEqual(len(calls), 1)

    def test_context_overflow_refuses_without_truncation(self):
        tokens = [1]*961;server, calls = self.fake_server(tokens)
        with self.assertRaisesRegex(ValueError, 'Context overflow'):
            server.predict(dict(id='a', prompt='x', token_ids=tokens))
        self.assertEqual(len(calls), 1)

    def test_greedy_unconstrained_no_cache_contract(self):
        server, calls = self.fake_server([1])
        result = server.predict(dict(id='a', prompt='x', token_ids=[1]))
        body = calls[-1][1]['json']
        self.assertEqual(body['prompt'], [1]);self.assertEqual(body['n_predict'], 64)
        self.assertEqual(body['temperature'], 0);self.assertEqual(body['repeat_penalty'], 1)
        self.assertFalse(body['cache_prompt']);self.assertNotIn('json_schema', body)
        self.assertEqual(result['verdict'], 'SUPPORTED')

    def test_implicit_prompt_cache_or_shortened_input_is_refused(self):
        for response in (dict(truncated=False, tokens_evaluated=1, timings=dict(cache_n=1)),
                dict(truncated=False, tokens_evaluated=0, timings=dict(cache_n=0)),
                dict(truncated=True, tokens_evaluated=1, timings=dict(cache_n=0))):
            server, _ = self.fake_server([1])
            original = server.client.post
            def post(url, _response=response, **kwargs):
                if url.endswith('/tokenize'):return original(url, **kwargs)
                reply = SimpleNamespace(json=lambda:_response)
                reply.raise_for_status = lambda:reply
                return reply
            server.client.post = post
            with self.assertRaisesRegex(ValueError, 'coverage or no-cache'):
                server.predict(dict(id='a', prompt='x', token_ids=[1]))

    def test_import_does_not_need_torch_transformers_or_peft(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location('native_verifier_import_test', native.__file__)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {'torch':None, 'transformers':None, 'peft':None}):
            spec.loader.exec_module(module)


if __name__ == '__main__':unittest.main()
