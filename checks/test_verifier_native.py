"""Portable native runtime protocol checks: no weights, GPU or application DB."""
import json
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
from unittest.mock import patch
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'api'))
import verifier_native as native
from llm_contract import generation_scope, GenerationDeadlineExceeded


class NativeRuntimeProtocolTests(unittest.TestCase):
    def batch(self,response=None):
        batch=native.NativeBatch.__new__(native.NativeBatch)
        self.calls=[]
        def request(endpoint,body):
            self.calls.append((endpoint,body))
            return dict(tokens=[1]*8) if endpoint=='/tokenize' else response
        batch.request=request
        return batch

    def test_prompt_matches_frozen_builder(self):
        sys.path.insert(0,str(ROOT/'scripts'))
        from evaluate_verifier_gguf import render_prompt
        messages=native.render_messages('Есть три карты?', [dict(id='a',text='Три карты.\nЕсли есть ключ.')])
        self.assertEqual(native.prompt_for(messages),render_prompt(messages))
        self.assertNotIn('torch',sys.modules)

    def test_no_cache_full_token_coverage_and_eos_required(self):
        good=dict(content='{"verdict":"SUPPORTED"}',stop_type='eos',truncated=False,
                  tokens_evaluated=8,timings=dict(cache_n=0),tokens=[10,11])
        for changes in ({'stop_type':'limit'},{'truncated':True},{'tokens_evaluated':7},
                        {'timings':dict(cache_n=1)},{'content':'{"verdict":"SUPPORTED","extra":true}'}):
            with self.subTest(changes=changes),self.assertRaises(ValueError):
                self.batch({**good,**changes}).predict(native.render_messages('x',[]))
        batch=self.batch(good)
        with generation_scope('test') as scope:
            self.assertEqual(batch.predict(native.render_messages('x',[])),'SUPPORTED')
            self.assertEqual(scope.usage.calls,1)
            self.assertEqual(scope.usage.prompt_tokens,8)
            self.assertEqual(scope.usage.completion_tokens,2)
        self.assertIs(self.calls[-1][1]['cache_prompt'],False)
        self.assertEqual(self.calls[-1][1]['prompt'],[1]*8)

    def test_context_overflow_never_calls_completion_or_truncates(self):
        batch=self.batch();calls=[]
        def request(endpoint,body):calls.append(endpoint);return dict(tokens=[1]*961)
        batch.request=request
        with self.assertRaisesRegex(ValueError,'context_overflow'):
            batch.predict(native.render_messages('x',[]))
        self.assertEqual(calls,['/tokenize'])

    def test_invalid_manifest_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            for value in ([],None,{},dict(format='unknown',files=native.FILES)):
                (root/'manifest.json').write_text(json.dumps(value),encoding='utf-8')
                with self.assertRaises(ValueError):native.verify_assets(root,hashes=False)

    def test_shutdown_prevents_fallback_and_new_process_start(self):
        stopped=threading.Event();stopped.set()
        with patch.object(native,'_shutdown',stopped),self.assertRaises(GenerationDeadlineExceeded):
            native.check_running()

    def test_native_process_requires_cuda_and_ephemeral_authentication(self):
        class Child:
            stopped=False
            def poll(self):return 0 if self.stopped else None
            def terminate(self):self.stopped=True
            def wait(self,**kwargs):return 0
        with tempfile.TemporaryDirectory() as temp,patch.object(native,'_shutdown',threading.Event()), \
                patch.object(native,'_active',None),patch.object(native.subprocess,'Popen',return_value=Child()) as spawn, \
                patch.object(native,'_http_client') as client:
            client.return_value.get.return_value=SimpleNamespace(status_code=200)
            batch=native.NativeBatch(Path('server'),Path(temp),Path(temp)/'server.log',guard={})
            try:
                command=spawn.call_args.args[0]
                self.assertEqual(command[command.index('--device')+1],'CUDA0')
                key=spawn.call_args.kwargs['env']['LLAMA_API_KEY']
                self.assertNotIn('LLAMA_ARG_API_KEY_FILE',spawn.call_args.kwargs['env'])
                self.assertGreaterEqual(len(key),32)
                self.assertNotIn(key,command)
                self.assertEqual(client.call_args.kwargs['headers']['Authorization'],'Bearer '+key)
            finally:batch.close()


if __name__=='__main__':unittest.main()
