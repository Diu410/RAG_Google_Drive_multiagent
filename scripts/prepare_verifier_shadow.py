"""Explicit pinned base download and immutable saved 492-adapter installation."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request
import zipfile

REPO = 'Qwen/Qwen3-0.6B'
REVISION = 'c1899de289a04d12100db370d81485cdf75e47ca'
ARCHIVE_SHA256 = 'c21803d70eee34d1956830198602713fe297d55510a29d85686e21379ee183ff'
FILES = ('config.json', 'generation_config.json', 'model.safetensors',
         'tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt', 'LICENSE')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--directory', type=Path, default=Path('api/models/evidence-verifier-492'))
    args = parser.parse_args()
    if sha(args.archive) != ARCHIVE_SHA256:
        raise ValueError('Not the frozen 492 training archive')
    root = args.directory.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(f'https://huggingface.co/api/models/{REPO}/revision/{REVISION}?blobs=true', timeout=60) as r:
        metadata = json.load(r)
    assert metadata['sha'] == REVISION
    entries = {r['rfilename']: r for r in metadata['siblings']}
    base = root / 'base'
    base.mkdir(exist_ok=True)
    for name in FILES:
        entry = entries[name]
        target = base / name
        def valid(path):
            if not path.exists() or path.stat().st_size != entry['size']:
                return False
            if entry.get('lfs'):
                return sha(path) == entry['lfs']['sha256']
            raw = path.read_bytes()
            return hashlib.sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest() == entry['blobId']
        if target.exists():
            if not valid(target):
                raise ValueError('Existing unrecognized base file: ' + name)
            continue
        part = base / (name + '.part')
        with urllib.request.urlopen(f'https://huggingface.co/{REPO}/resolve/{REVISION}/{name}', timeout=180) as r, part.open('wb') as f:
            while chunk := r.read(1024 * 1024):
                f.write(chunk)
        if not valid(part):
            raise ValueError('Download hash mismatch: ' + name)
        part.replace(target)
        print('Verified', name, flush=True)
    adapter = root / 'adapter'
    adapter.mkdir(exist_ok=True)
    with zipfile.ZipFile(args.archive) as z:
        for name in ('adapter_config.json', 'adapter_model.safetensors', 'tokenizer.json',
                     'tokenizer_config.json', 'chat_template.jinja', 'README.md'):
            raw = z.read('adapter/' + name)
            target = adapter / name
            if target.exists() and target.read_bytes() != raw:
                raise ValueError('Existing unrecognized adapter file')
            target.write_bytes(raw)
    manifest = dict(repo=REPO, revision=REVISION, adapter_archive_sha256=ARCHIVE_SHA256,
                    files={str(p.relative_to(root)).replace('\\', '/'): sha(p)
                           for folder in (base, adapter) for p in folder.iterdir()})
    path = root / 'manifest.json'
    raw = json.dumps(manifest, indent=2).encode()
    if path.exists() and path.read_bytes() != raw:
        raise ValueError('Existing manifest differs')
    path.write_bytes(raw)
    print(root, flush=True)


if __name__ == '__main__':
    main()
