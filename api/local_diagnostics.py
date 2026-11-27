"""Short host measurements without command lines, users or environment data."""
import os
import time

from llm_contract import check_execution


def _snapshot(psutil):
    rows = {}
    for pid in psutil.pids()[:4096]:
        check_execution()
        if pid == 0:  # Windows System Idle Process accounts for unused CPU.
            continue
        try:
            process = psutil.Process(pid)
            row = process.as_dict(attrs=['pid', 'ppid', 'name', 'cpu_times', 'memory_info', 'io_counters',
                                         'create_time'], ad_value=None)
            if row['name'] and row['create_time'] is not None:
                rows[pid, row['create_time']] = row
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return rows


def _delta(before, after, fields):
    if before is None or after is None:
        return None
    return max(0, sum(getattr(after, field) - getattr(before, field) for field in fields))


def _total(rows, field):
    values = [row[field] for row in rows if row[field] is not None]
    return sum(values) if values else None


def measure(seconds=1.5):
    import psutil

    before = _snapshot(psutil)
    disk_before = psutil.disk_io_counters()
    started = time.monotonic()
    cpu = psutil.cpu_percent(interval=seconds)
    check_execution()
    disk_after = psutil.disk_io_counters()
    disk_elapsed = time.monotonic() - started
    after = _snapshot(psutil)
    elapsed = time.monotonic() - started
    cores = psutil.cpu_count() or 1
    memory = psutil.virtual_memory()
    rows = []
    for identity, row in after.items():
        if row['pid'] == 0:
            continue
        prior = before.get(identity)
        used_cpu = _delta(prior['cpu_times'], row['cpu_times'], ('user', 'system')) if prior else None
        io = _delta(prior['io_counters'], row['io_counters'], ('read_bytes', 'write_bytes')) if prior else None
        rows.append({'pid': row['pid'], 'ppid': row['ppid'], 'name': row['name'][:160],
                     'cpu': round(100 * used_cpu / elapsed / cores, 1) if used_cpu is not None else None,
                     'rss': row['memory_info'].rss if row['memory_info'] else None,
                     'io': round(io / elapsed) if io is not None else None})
    fortuna_pids = {os.getpid()}
    parent = next((row for row in rows if row['pid'] == os.getppid()), None)
    if parent and parent['name'].casefold() in {'fortuna.exe', 'kontur-desktop.exe', 'kontur-rag.exe'}:
        fortuna_pids.add(parent['pid'])
    fortuna_pids.update(row['pid'] for row in rows if row['ppid'] == os.getpid()
                        and row['name'].casefold() in {'llama-server.exe', 'llama-server'})
    fortuna = [row for row in rows if row['pid'] in fortuna_pids]
    tops = {key: sorted((row for row in rows if row[key] is not None and row[key] > 0),
                        key=lambda item: (-item[key], item['pid']))[:3] for key in ('cpu', 'rss', 'io')}
    disk = _delta(disk_before, disk_after, ('read_bytes', 'write_bytes'))
    return {'seconds': round(elapsed, 1), 'cpu': cpu, 'ram_percent': memory.percent,
            'ram_available': memory.available, 'disk_bytes_per_second': round(disk / disk_elapsed) if disk is not None else None,
            'fortuna': {key: _total(fortuna, key) for key in ('cpu', 'rss', 'io')},
            'fortuna_processes': [row['name'] for row in fortuna], 'tops': tops}
