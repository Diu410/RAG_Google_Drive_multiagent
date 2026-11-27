"""Explicit, pinned download of the optional CPU router (about 128 MB)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'api'))
from cpu_router import MODEL_FILES, MODEL_REPO, MODEL_REVISION


def download(directory):
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    for name, (remote, expected) in MODEL_FILES.items():
        target = directory / name
        if target.exists():
            with target.open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() == expected:
                    continue
            raise FileExistsError('Refusing to replace an existing unrecognized router file: ' + name)
        temporary = target.with_suffix(target.suffix + '.part')
        url = f'https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/{remote}'
        digest = hashlib.sha256()
        with urllib.request.urlopen(url, timeout=120) as response, temporary.open('xb') as stream:
            while block := response.read(1024 * 1024):
                stream.write(block)
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError('Downloaded router checksum mismatch: ' + name)
        temporary.replace(target)
        print('Verified:', name, target.stat().st_size, 'bytes', flush=True)
    (directory / 'origin.json').write_text(json.dumps({'repository': MODEL_REPO,
        'revision': MODEL_REVISION, 'license': 'Apache-2.0',
        'files': {name: checksum for name, (_, checksum) in MODEL_FILES.items()}}, indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=Path(os.getenv('KONTUR_DATA_DIR', ROOT / 'api')) / 'models/router-minilm')
    download(parser.parse_args().directory)
