"""Install the two requested GGUFs, checking pinned upstream SHA-256 values."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
MODELS = [
    ('unsloth/NVIDIA-Nemotron-3-Nano-4B-GGUF',
     'NVIDIA-Nemotron-3-Nano-4B-UD-Q8_K_XL.gguf',
     '37f12696f0fbf3f206d2bd9de17a133cbddc01290ea408bdce82b4075f96b43f'),
    ('Tesslate/OmniCoder-9B-GGUF', 'omnicoder-9b-q4_k_m.gguf',
     '550e8f7253c8e07997fbce2570d37259b69b0d21faf77e5ed518d4ee4c73d8b3'),
]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def install(item):
    target = ROOT / 'api/models' / item[1]
    lock = target.with_suffix('.gguf.download-lock')
    # Prevent two invocations from appending to the same partial download.
    with lock.open('x', encoding='utf-8') as stream:
        stream.write(str(os.getpid()))
    try:
        return install_locked(item)
    finally:
        lock.unlink(missing_ok=True)


def install_locked(item):
    repo, name, expected = item
    target = ROOT / 'api/models' / name
    if target.exists():
        if digest(target) != expected:
            raise ValueError(f'Existing file has unexpected hash: {target}')
        print('ALREADY VERIFIED', name, flush=True)
        return
    with urllib.request.urlopen(f'https://huggingface.co/api/models/{repo}?blobs=true', timeout=60) as response:
        metadata = json.load(response)
    revision = metadata['sha']
    entry = next(row for row in metadata['siblings'] if row['rfilename'] == name)
    if entry['lfs']['sha256'] != expected:
        raise ValueError(f'Upstream hash changed: {name}')
    url = f'https://huggingface.co/{repo}/resolve/{revision}/{name}'
    partial = target.with_suffix('.gguf.part')
    total = entry['lfs']['size']
    last_progress = time.monotonic()
    while True:
        offset = partial.stat().st_size if partial.exists() else 0
        if offset == total:
            break
        if offset > total:
            raise ValueError(f'Partial file exceeds expected size: {partial}')
        end = min(offset + 32 * 1024 * 1024, total) - 1
        for attempt in range(5):
            try:
                # Bounded ranges avoid a single silent multi-GB response. A
                # distinct resolver URL prevents stale proxy range responses.
                request = urllib.request.Request(url + f'?download=true&offset={offset}',
                    headers={'Range': f'bytes={offset}-{end}'})
                with urllib.request.urlopen(request, timeout=30) as response:
                    if response.status == 206:
                        actual = response.headers.get('Content-Range', '')
                        if not actual.startswith(f'bytes {offset}-'):
                            raise ValueError(f'Unexpected response range: {actual}')
                    elif response.status != 200 or offset:
                        raise ValueError('Server ignored resume range')
                    with partial.open('ab') as stream:
                        while block := response.read(256 * 1024):
                            stream.write(block)
                if partial.stat().st_size <= offset:
                    raise ValueError('Empty download response')
                break
            except Exception as error:
                print('RETRY', name, attempt + 1, str(error), flush=True)
                if attempt == 4:
                    raise
                # A failed response may have written a valid prefix; resume it.
                offset = partial.stat().st_size if partial.exists() else 0
                end = min(offset + 32 * 1024 * 1024, total) - 1
                time.sleep(3)
        if time.monotonic() - last_progress >= 15 or partial.stat().st_size == total:
            print('DOWNLOAD', name, partial.stat().st_size, '/', total, flush=True)
            last_progress = time.monotonic()
    if partial.stat().st_size != entry['lfs']['size'] or digest(partial) != expected:
        raise ValueError(f'Download integrity failure: {partial}')
    # Never replace an existing model, including one created while downloading.
    partial.rename(target)
    target.with_suffix('.source.json').write_text(json.dumps({
        'repository': repo, 'revision': revision, 'file': name, 'url': url,
        'sha256': expected, 'bytes': target.stat().st_size,
    }, indent=2) + '\n', encoding='utf-8')
    print('INSTALLED AND VERIFIED', name, target.stat().st_size, flush=True)


if __name__ == '__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(install, MODELS))
