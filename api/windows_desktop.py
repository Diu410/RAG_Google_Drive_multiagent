"""Start-menu and visible-window actions selected by a literal user request."""
import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import quote

from llm_contract import check_execution


_APP_FOLDER = r"shell:::{4234d49b-0245-4df3-b780-3893943456e1}"
_SHELL_ITEMS = (
    "$ErrorActionPreference='Stop'; "
    "[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false); "
    f"$items=(New-Object -ComObject Shell.Application).NameSpace('{_APP_FOLDER}').Items(); "
)
APP_ALIASES = {
    'vs code': ('visual studio code', 'code'), 'вс код': ('visual studio code', 'code'),
    'вскод': ('visual studio code', 'code'), 'vscode': ('visual studio code', 'code'),
    'visual studio code': ('visual studio code', 'code'),
    'блокнот': ('notepad',), 'калькулятор': ('calculator',),
    'блендер': ('blender',),
    'хром': ('google chrome', 'chrome'), 'chrome': ('google chrome', 'chrome'),
    'эдж': ('microsoft edge', 'msedge'), 'edge': ('microsoft edge', 'msedge'),
    'ворд': ('microsoft word', 'word', 'winword'), 'word': ('microsoft word', 'word', 'winword'),
    'эксель': ('microsoft excel', 'excel'), 'excel': ('microsoft excel', 'excel'),
    'пейнт': ('paint', 'mspaint'), 'paint': ('paint', 'mspaint'),
    'проводник': ('explorer', 'file explorer'),
}


def normalized(label):
    return ' '.join(re.findall(r'[^\W_]+', label.casefold().replace('ё', 'е')))


def select(rows, query, labels):
    query = normalized(query)
    if not query:
        return []
    names = {query, *APP_ALIASES.get(query, ())}
    exact, partial = [], []
    for row in rows:
        keys = [normalized(label) for label in labels(row)]
        if names.intersection(keys):
            exact.append(row)
        elif any(f' {name} ' in f' {key} ' for key in keys for name in names):
            partial.append(row)
    return exact or partial


@dataclass(frozen=True)
class InstalledApp:
    name: str
    app_id: str
    shortcut: Path | None = None
    signature: tuple[int, int] | None = None


@dataclass(frozen=True)
class Window:
    handle: int
    pid: int
    title: str
    process: str


class WindowsDesktop:
    @staticmethod
    def _require_windows():
        if sys.platform != 'win32':
            raise ValueError('Эта команда доступна на Windows.')

    def _powershell(self, script, *, app_id=''):
        self._require_windows()
        root = Path(os.environ.get('SystemRoot', ''))
        if not root.is_absolute():
            raise OSError('Windows directory unavailable')
        exe = root / 'System32' / 'WindowsPowerShell' / 'v1.0' / 'powershell.exe'
        env = {key: value for key, value in os.environ.items() if key.upper() in {
            'SYSTEMROOT', 'WINDIR', 'PATH', 'TEMP', 'TMP', 'USERPROFILE', 'APPDATA', 'LOCALAPPDATA', 'PROGRAMDATA',
            'COMPUTERNAME', 'USERNAME', 'USERDOMAIN'}}
        env['FORTUNA_SELECTED_APP_ID'] = app_id
        check_execution()
        try:
            result = subprocess.run([str(exe), '-NoLogo', '-NoProfile', '-NonInteractive', '-Command', script],
                                    cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                    stderr=subprocess.DEVNULL, timeout=8, creationflags=subprocess.CREATE_NO_WINDOW)
        except subprocess.TimeoutExpired as exc:
            raise ValueError('Меню «Пуск» не ответило вовремя.') from exc
        if result.returncode:
            raise ValueError('Windows не смогла выполнить действие через меню «Пуск».')
        return result.stdout.decode('utf-8-sig')

    def apps(self):
        self._require_windows()
        try:
            output = self._powershell(_SHELL_ITEMS +
                '$rows=@($items | Select-Object -First 2000 Name,Path); ConvertTo-Json -InputObject $rows -Compress')
            rows = json.loads(output)
        except (ValueError, OSError):
            rows = []
        apps = {row['Path']: InstalledApp(row['Name'], row['Path']) for row in rows
                if isinstance(row.get('Name'), str) and 0 < len(row['Name']) <= 250
                and isinstance(row.get('Path'), str) and 0 < len(row['Path']) <= 512 and row['Path'].isprintable()}
        return list(apps.values()) or self._shortcut_apps()

    @staticmethod
    def _shortcut_apps():
        apps = []
        for variable in ('APPDATA', 'ProgramData'):
            base = Path(os.environ.get(variable, ''))
            if not base.is_absolute():
                continue
            folder = base / 'Microsoft' / 'Windows' / 'Start Menu' / 'Programs'
            if not folder.is_dir() or folder.is_symlink() or folder.is_junction():
                continue
            for number, (directory, children, files) in enumerate(os.walk(folder, followlinks=False)):
                check_execution()
                if number == 200 or len(apps) >= 2000:
                    break
                parent = Path(directory)
                children[:] = [name for name in children if not (parent / name).is_symlink() and not (parent / name).is_junction()]
                for name in files:
                    path = parent / name
                    if path.suffix.casefold() != '.lnk' or path.is_symlink():
                        continue
                    try:
                        metadata = path.stat()
                    except OSError:
                        continue
                    apps.append(InstalledApp(path.stem, str(path), path, (metadata.st_ino, metadata.st_mtime_ns)))
                    if len(apps) >= 2000:
                        break
        return apps

    def launch(self, app, folder=None):
        if folder is not None:
            if normalized(app.name) != 'visual studio code':
                raise ValueError('Открывать рабочую папку через эту команду умеет Visual Studio Code.')
            self._require_windows()
            check_execution()
            os.startfile('vscode://file/' + quote(folder.as_posix(), safe='/:'))
            return
        if app.shortcut:
            if app not in self._shortcut_apps():
                raise ValueError('Ярлык изменился. Назовите приложение ещё раз.')
            check_execution()
            os.startfile(str(app.shortcut))
            return
        self._powershell(_SHELL_ITEMS +
            "$item=$items | Where-Object { $_.Path -ceq $env:FORTUNA_SELECTED_APP_ID } | Select-Object -First 1; "
            "if ($null -eq $item) { exit 2 }; $item.InvokeVerb()",
            app_id=app.app_id)

    def _user32(self):
        self._require_windows()
        library = ctypes.WinDLL('user32', use_last_error=True)
        callback = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        for name, args, result in (
            ('EnumWindows', [callback, wintypes.LPARAM], wintypes.BOOL),
            ('GetWindowTextW', [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int], ctypes.c_int),
            ('GetClassNameW', [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int], ctypes.c_int),
            ('IsWindowVisible', [wintypes.HWND], wintypes.BOOL),
            ('GetWindowThreadProcessId', [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)], wintypes.DWORD),
            ('SetForegroundWindow', [wintypes.HWND], wintypes.BOOL),
            ('IsIconic', [wintypes.HWND], wintypes.BOOL),
            ('ShowWindowAsync', [wintypes.HWND, ctypes.c_int], wintypes.BOOL),
            ('PostMessageW', [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM], wintypes.BOOL),
        ):
            function = getattr(library, name)
            function.argtypes, function.restype = args, result
        return library, callback

    def windows(self):
        import psutil

        library, callback = self._user32()
        cloaked_attribute = 14  # DWMWA_CLOAKED
        get_attribute = ctypes.WinDLL('dwmapi', use_last_error=True).DwmGetWindowAttribute
        get_attribute.argtypes = [wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD]
        get_attribute.restype = ctypes.c_long
        rows = []

        @callback
        def collect(handle, _):
            if library.IsWindowVisible(handle):
                cloaked = wintypes.DWORD()
                if get_attribute(handle, cloaked_attribute, ctypes.byref(cloaked), ctypes.sizeof(cloaked)) == 0 and cloaked.value:
                    return True
                buffer = ctypes.create_unicode_buffer(300)
                library.GetClassNameW(handle, buffer, len(buffer))
                if buffer.value in {'Progman', 'WorkerW', 'Shell_TrayWnd', 'Shell_SecondaryTrayWnd'}:
                    return True
                pid = wintypes.DWORD()
                if library.GetWindowTextW(handle, buffer, len(buffer)) and library.GetWindowThreadProcessId(handle, ctypes.byref(pid)):
                    rows.append((handle, pid.value, buffer.value.strip()))
            return len(rows) < 512

        library.EnumWindows(collect, 0)
        output = []
        for handle, pid, title in rows:
            check_execution()
            try:
                name = Path(psutil.Process(pid).name()).stem
            except psutil.Error:
                continue
            if (title and pid not in {os.getpid(), os.getppid()}
                    and name.casefold() not in {'fortuna', 'kontur-desktop', 'kontur-rag', 'textinputhost', 'searchhost'}):
                output.append(Window(handle, pid, title, name))
        return output

    def control(self, window, *, close):
        library, _ = self._user32()
        pid = wintypes.DWORD()
        title = ctypes.create_unicode_buffer(300)
        library.GetWindowThreadProcessId(window.handle, ctypes.byref(pid))
        library.GetWindowTextW(window.handle, title, len(title))
        if pid.value != window.pid or title.value.strip() != window.title or not library.IsWindowVisible(window.handle):
            raise ValueError('Окно изменилось. Назовите его ещё раз.')
        check_execution()
        if close:
            if not library.PostMessageW(window.handle, 0x0010, 0, 0):  # WM_CLOSE
                raise ValueError('Windows не приняла запрос на закрытие окна.')
            return True
        if library.IsIconic(window.handle):
            library.ShowWindowAsync(window.handle, 9)  # SW_RESTORE
        return bool(library.SetForegroundWindow(window.handle))
