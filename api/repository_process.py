"""Project checks with fixed argv, bounded output and owned process lifetime.

Running tests executes project code with the user's account permissions. This
is an explicit repository-task capability, not an operating-system sandbox.
No arbitrary shell commands, installation, Git writes or background services.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

from llm_contract import check_execution


class ProjectChecks:
    def __init__(self, filesystem, timeout=45, output_limit=16000):
        self.filesystem = filesystem
        self.timeout = timeout
        self.output_limit = output_limit
        self._running = set()
        self._lock = threading.Lock()

    def root(self, workspace_id):
        return Path(self.filesystem.repository.get(workspace_id).root_path).resolve(strict=True)

    def discover(self, workspace_id):
        root = self.root(workspace_id)
        python = next((p for p in (root/'.venv/Scripts/python.exe', root/'.venv/bin/python')
                       if p.is_file() and not self.filesystem._is_link(p)), None)
        python = str(python) if python else (shutil.which('python') if getattr(sys, 'frozen', False) else sys.executable)
        checks = {}
        tests = root/'tests'
        if python and tests.is_dir() and not self.filesystem._is_link(tests):
            uses_pytest = False
            for test in list(tests.glob('test_*.py'))[:40]:
                try:
                    _, _, content = self.filesystem.read_text_file(workspace_id, test.relative_to(root).as_posix())
                    import re
                    uses_pytest = uses_pytest or bool(re.search(
                        r'(?m)^\s*(?:import pytest\b|from pytest\b)|^def test_\w*\(', content))
                except (OSError, ValueError):
                    continue
            command = ['-m', 'pytest', '-q', 'tests'] if uses_pytest else ['-m', 'unittest', 'discover', '-s', 'tests', '-v']
            checks['python-tests'] = {'title': 'Python pytest' if uses_pytest else 'Python unittest', 'argv': [python, *command]}
        # Read package metadata through the same credential/path policy as chat.
        if (root/'package.json').is_file():
            _, _, content = self.filesystem.read_text_file(workspace_id, 'package.json')
            scripts = json.loads(content).get('scripts', {})
            node, npm = shutil.which('node'), shutil.which('npm')
            cli = Path(npm).parent/'node_modules/npm/bin/npm-cli.js' if npm else None
            if node and cli and cli.is_file():
                for name in ('test', 'build', 'lint', 'typecheck'):
                    if isinstance(scripts.get(name), str) and scripts[name].strip():
                        checks['npm-'+name] = {'title': 'npm run '+name, 'argv': [node, str(cli), 'run', name]}
        return checks

    @staticmethod
    def _stop(process):
        if process.poll() is not None:
            return
        try:
            if os.name == 'nt':
                # Resolve the system binary independently of the project and PATH.
                windows = Path(os.environ.get('SystemRoot', ''))
                if windows.is_absolute():
                    subprocess.run([str(windows/'System32/taskkill.exe'), '/PID', str(process.pid), '/T', '/F'],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5,
                        creationflags=subprocess.CREATE_NO_WINDOW, check=False)
            else:
                os.killpg(process.pid, signal.SIGKILL)
        except (OSError, subprocess.TimeoutExpired):
            pass
        finally:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=5)

    def run(self, workspace_id, check_id, *, background_output=None):
        root = self.root(workspace_id)
        key = os.path.normcase(str(root))
        with self._lock:
            if key in self._running:
                raise ValueError('В этой рабочей папке уже выполняется проверка.')
            self._running.add(key)
        try:
            checks = self.discover(workspace_id)
            if check_id not in checks:
                raise ValueError('Выберите ID существующей проверки из каталога проекта.')
            if background_output is not None:
                return self._run(root, checks[check_id]['argv'], check_id, timeout=180, on_output=background_output)
            return self._run(root, checks[check_id]['argv'], check_id)
        finally:
            with self._lock:
                self._running.remove(key)

    def _run(self, root, argv, check_id, *, timeout=None, on_output=None):
        check_execution()
        started = time.perf_counter()
        env = dict(os.environ, CI='true', PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1',
                   GIT_TERMINAL_PROMPT='0', NO_COLOR='1')
        # Tool credentials are not automatically inherited by repository tests.
        for key in list(env):
            if any(word in key.upper() for word in ('TOKEN', 'SECRET', 'PASSWORD', 'API_KEY')):
                env.pop(key)
        isolated = tempfile.TemporaryDirectory(prefix='fortuna-project-check-')
        env.update(KONTUR_DATA_DIR=isolated.name, RAG_DB_PATH=str(Path(isolated.name)/'check.db'),
                   CHROMA_PATH=str(Path(isolated.name)/'chroma'), LLAMA_AUTOSTART='false',
                   PYTHONDONTWRITEBYTECODE='1', PYTHONPYCACHEPREFIX=str(Path(isolated.name)/'pycache'))
        try:
            process = subprocess.Popen(argv, cwd=root, env=env, stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0,
                start_new_session=os.name != 'nt')
        except OSError:
            isolated.cleanup()
            raise
        tail = bytearray()
        total = 0
        output_complete = False

        def drain():
            nonlocal total, output_complete
            for _ in range(16):
                chunk = process.stdout.read(4096)
                if chunk is None:  # Pipe still open with no data available.
                    if on_output:
                        on_output(bytes(tail))
                    return False
                if not chunk:
                    output_complete = True
                    if on_output:
                        on_output(bytes(tail))
                    return False
                total += len(chunk)
                tail.extend(chunk)
                del tail[:-self.output_limit]
            if on_output:
                on_output(bytes(tail))
            return True

        timed_out = False
        try:
            # Python 3.12 supports nonblocking pipes on Windows. A descendant
            # that inherits stdout cannot hold this task or a reader thread open.
            os.set_blocking(process.stdout.fileno(), False)
            while process.poll() is None:
                check_execution()
                if time.perf_counter()-started >= (self.timeout if timeout is None else timeout):
                    timed_out = True
                    break
                if output_complete or not drain():
                    time.sleep(.05)
            self._stop(process)
            drain_until = time.perf_counter() + 2
            while not output_complete and time.perf_counter() < drain_until:
                check_execution()
                if not drain() and not output_complete:
                    time.sleep(.02)
        finally:
            try:
                self._stop(process)
            finally:
                process.stdout.close()
                isolated.cleanup()
        output = bytes(tail).decode('utf-8', errors='replace')
        empty_tests = 'Ran 0 tests' in output or 'no tests ran' in output
        return {'check': check_id, 'argv': argv, 'pid': process.pid, 'exit_code': process.returncode,
            'passed': process.returncode == 0 and not timed_out and not empty_tests and output_complete,
            'timed_out': timed_out, 'seconds': round(time.perf_counter()-started, 3),
            'output': output, 'truncated': total > self.output_limit, 'output_complete': output_complete}
