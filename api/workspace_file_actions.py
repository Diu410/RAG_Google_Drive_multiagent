"""Bounded file inspection and reversible Windows rename batches."""
from collections import defaultdict, OrderedDict
from datetime import datetime
import hashlib
from pathlib import Path
import os
import re
import sys
import threading
import time

from file_revision import file_revision
from llm_contract import check_execution
from workspace_repository_tools import RepositoryIgnore


_FILE_BYTES = 32 * 1024 * 1024
_MONTHS = 'январь февраль март апрель май июнь июль август сентябрь октябрь ноябрь декабрь'.split()
_QUOTES = ' "' + chr(39) + '«»' + chr(96)


def scan_files(filesystem, root, directory, suffix=''):
    if not directory.is_dir():
        raise ValueError('Укажите папку в рабочей области.')
    ignore = RepositoryIgnore(root, filesystem._is_link)
    files = []
    limited = False
    with os.scandir(directory) as entries:
        for number, entry in enumerate(entries):
            check_execution()
            if number == 600:
                limited = True
                break
            path = Path(entry.path)
            if (suffix and path.suffix.casefold() != suffix or path.name.startswith('.')
                    or not entry.is_file(follow_symlinks=False) or filesystem._is_link(path) or ignore.ignored(path)):
                continue
            try:
                path = filesystem._resolve(root, path.relative_to(root).as_posix())
                files.append((path, path.stat()))
            except PermissionError:
                continue
            except FileNotFoundError:
                limited = True
    return files, limited


def duplicate_files(filesystem, root, directory):
    files, limited = scan_files(filesystem, root, directory)
    sizes = defaultdict(list)
    for path, metadata in files:
        sizes[metadata.st_size].append(path)
    groups = defaultdict(list)
    remaining = 128 * 1024 * 1024
    for size, paths in sizes.items():
        if len(paths) < 2:
            continue
        for path in paths:
            check_execution()
            if size > _FILE_BYTES or size > remaining:
                limited = True
                continue
            try:
                revision = file_revision(path, max_bytes=size)
                with path.open('rb') as stream:
                    raw = stream.read(size + 1)
                remaining -= len(raw)
                if len(raw) != size or file_revision(filesystem._resolve(root, path.relative_to(root).as_posix()),
                                                     max_bytes=size) != revision:
                    limited = True
                    continue
                groups[size, hashlib.blake2b(raw, digest_size=32).digest()].append(path.relative_to(root).as_posix())
            except (OSError, ValueError):
                limited = True
    matches = sorted(sorted(group) for group in groups.values() if len(group) > 1)
    return {'groups': [group[:12] for group in matches[:20]],
            'limited': limited or len(matches) > 20 or any(len(group) > 12 for group in matches)}


def _month(value, now):
    if not value:
        return None
    match = re.fullmatch(r'([а-яё]+)(?:\s+(\d{4})(?:\s+года)?)?', value, re.I)
    if not match or match[1].casefold() not in _MONTHS:
        raise ValueError('Укажите месяц, например «за октябрь 2025».')
    month = _MONTHS.index(match[1].casefold()) + 1
    year = int(match[2]) if match[2] else now.year - (month > now.month)
    return year, month


class FileMoves:
    def __init__(self, filesystem, documents):
        self.filesystem, self.documents = filesystem, documents
        self._pending, self._undo = OrderedDict(), OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def _remember(store, key, value):
        store[key] = value
        store.move_to_end(key)
        while len(store) > 64:
            store.popitem(last=False)

    def _paths(self, root, source, destination):
        src = self.documents._target(root, source)
        dst = self.documents._target(root, destination)
        ignore = RepositoryIgnore(root, self.filesystem._is_link)
        for path in (src, dst):
            relative = path.relative_to(root)
            if any(ignore.ignored(root.joinpath(*relative.parts[:i]), True) for i in range(1, len(relative.parts))) or ignore.ignored(path):
                raise PermissionError('Этот файл исключён правилами рабочей папки.')
        resolved = self.filesystem._resolve(root, source)
        if not resolved.is_file() or resolved.stat().st_size > _FILE_BYTES:
            raise ValueError('Поддерживаются файлы до 32 МиБ.')
        if dst.exists() or dst.is_symlink():
            raise ValueError('Один из путей назначения уже занят. Перенос остановлен.')
        return src, dst

    def prepare(self, key, root, directory, argument, *, rename=False):
        if sys.platform != 'win32':
            raise ValueError('Перемещение через чат доступно на Windows.')
        with self._lock:
            self._pending.pop(key, None)
        if rename:
            match = re.fullmatch(r'(.+?)\s+в\s+(.+)', argument, re.I)
            if not match:
                raise ValueError('Скажите «Переименуй файл старое.md в новое.md».')
            source, new_name = (part.strip(_QUOTES) for part in match.groups())
            if not source or '/' in new_name or '\\' in new_name:
                raise ValueError('Для нового имени укажите только имя файла.')
            src = directory / source
            pairs = [(src.relative_to(root).as_posix(), src.with_name(new_name).relative_to(root).as_posix())]
            period = None
        else:
            match = re.fullmatch(r'(?:все\s+)?(pdf|docx|md|txt|csv|tsv)(?:\s+за\s+(.+?))?\s+в\s+(?:папку\s+)?(.+)', argument, re.I)
            if not match:
                raise ValueError('Скажите «Перенеси PDF за октябрь в папку Архив» или «Перенеси все PDF в Архив».')
            extension, date, destination = match.groups()
            period = _month(date, datetime.now())
            try:
                target = self.filesystem._resolve(root, destination.strip(_QUOTES))
            except FileNotFoundError as exc:
                raise ValueError('Папка назначения не найдена. Укажите существующую папку в рабочей области.') from exc
            if not target.is_dir() or target == directory:
                raise ValueError('Выберите другую существующую папку внутри рабочей области.')
            paths, limited = scan_files(self.filesystem, root, directory, '.' + extension.casefold())
            if limited:
                raise ValueError('Не удалось полностью просмотреть папку. Выберите меньшую папку и повторите.')
            pairs = [(path.relative_to(root).as_posix(), (target / path.name).relative_to(root).as_posix())
                     for path, stat in paths if not period or period == datetime.fromtimestamp(stat.st_mtime).timetuple()[:2]]
        if not pairs or len(pairs) > 40:
            raise ValueError('Подходящих файлов нет.' if not pairs else 'За один перенос можно выбрать до 40 файлов.')
        entries = []
        for source, destination in sorted(pairs):
            check_execution()
            src, _ = self._paths(root, source, destination)
            entries.append((source, destination, file_revision(src, max_bytes=_FILE_BYTES)))
        with self._lock:
            self._remember(self._pending, key, (root, time.monotonic() + 300, entries))
        return {'files': [{'from': src, 'to': dst} for src, dst, _ in entries], 'period': period}

    def apply(self, key, root, *, undo=False):
        if sys.platform != 'win32':
            raise ValueError('Перемещение через чат доступно на Windows.')
        with self._lock:
            store = self._undo if undo else self._pending
            preview = self._pending.get(key)
            if undo and preview and preview[0] == root and preview[1] >= time.monotonic():
                self._pending.pop(key)
                return {'files': [], 'applied': False, 'unavailable': False, 'cancelled_preview': True}
            plan = store.get(key)
            if not plan or plan[0] != root or plan[1] < time.monotonic():
                store.pop(key, None)
                raise ValueError('В этом чате нет доступного переноса для отмены.' if undo
                                 else 'Сначала попросите показать, какие файлы перенести.')
            entries = plan[2]
            targets = []
            for source, destination, revision in entries:
                src, dst = self._paths(root, source, destination)
                if file_revision(src, max_bytes=_FILE_BYTES) != revision:
                    raise ValueError('Файл изменился после подготовки. Текущие файлы оставлены на месте.')
                targets.append((src, dst))
            check_execution()
            moved, reverse, failed = [], [], False
            store.pop(key, None)
            for (source, destination, revision), (src, dst) in zip(entries, targets):
                try:
                    src, dst = self._paths(root, source, destination)
                    if file_revision(src, max_bytes=_FILE_BYTES) != revision:
                        raise ValueError('File changed')
                    src.rename(dst)  # Windows refuses to replace an existing destination.
                    moved.append({'from': source, 'to': destination})
                    reverse.append((destination, source, file_revision(dst, max_bytes=_FILE_BYTES)))
                except (OSError, ValueError):
                    failed = True
                    break
            if undo and len(moved) < len(entries):
                self._remember(self._undo, key, (root, float('inf'), entries[len(moved):]))
            elif not undo and reverse:
                self._remember(self._undo, key, (root, float('inf'), reverse))
        if moved:
            from workspace import workspace_scan_cache
            cache = workspace_scan_cache.get()
            if cache is not None:
                cache.clear()
        return {'files': moved, 'applied': bool(moved), 'unavailable': failed, 'undoable': len(reverse)}
