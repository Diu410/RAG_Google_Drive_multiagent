"""Install the pinned Windows llama.cpp build and the recommended GGUF files."""

import argparse
import hashlib
import os
import platform
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
RELEASE = 'https://github.com/ggml-org/llama.cpp/releases/download/b11060/'
HUB = 'https://huggingface.co/'


@dataclass(frozen=True)
class Asset:
    url: str
    size: int
    sha256: str


CPU = Asset(RELEASE + 'llama-b11060-bin-win-cpu-x64.zip', 18463147,
            'd0393b195149c4042349f8103cd6c7519546c71de4288a8a149de4c55366354b')
CUDA = Asset(RELEASE + 'llama-b11060-bin-win-cuda-12.4-x64.zip', 254222353,
             'baad8a4e4f083165aac446c3ad0d32d438980e6ece5a3a0a69cfb45b7b262916')
CUDA_DLLS = Asset(RELEASE + 'cudart-llama-bin-win-cuda-12.4-x64.zip', 391443627,
                  '8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6')
MODELS = {
    'gemma-4-E4B_q4_0-it.gguf': Asset(
        HUB + 'google/gemma-4-E4B-it-qat-q4_0-gguf/resolve/'
        '4b4a2c1d584be7264f87aac328a1bc739ce81b6c/gemma-4-E4B_q4_0-it.gguf',
        5154941280, '676c35070db6dbe52f93e9c864ee0fba4eddea94b9c875d9cb10daff453fbaee'),
    'nomic-embed-text.gguf': Asset(
        HUB + 'nomic-ai/nomic-embed-text-v1.5-GGUF/resolve/'
        '0188c9bf409793f810680a5a431e7b899c46104c/nomic-embed-text-v1.5.f16.gguf',
        274290560, 'f7af6f66802f4df86eda10fe9bbcfc75c39562bed48ef6ace719a251cf1c2fdb'),
}


def download(asset, destination):
    """Keep interrupted transfers resumable and publish only verified files."""
    if destination.is_file():
        print(f'Using existing {destination}', flush=True)
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + '.part')
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > asset.size:
        partial.unlink()
        offset = 0
    if offset < asset.size:
        print(f'Downloading {destination.name} ({offset:,} / {asset.size:,} bytes)', flush=True)
        headers = {'User-Agent': 'Fortuna-setup', 'Accept-Encoding': 'identity'}
        if offset:
            headers['Range'] = f'bytes={offset}-'
        with urlopen(Request(asset.url, headers=headers), timeout=90) as response:
            append = offset > 0 and response.status == 206
            if append:
                content_range = response.headers.get('Content-Range', '')
                if not content_range.startswith(f'bytes {offset}-') or not content_range.endswith(f'/{asset.size}'):
                    raise ValueError(f'Unexpected download range for {destination.name}')
            else:
                offset = 0
            last_progress = time.monotonic()
            with partial.open('ab' if append else 'wb') as stream:
                while block := response.read(4 * 1024 * 1024):
                    offset += len(block)
                    if offset > asset.size:
                        raise ValueError(f'Download exceeds the expected size for {destination.name}')
                    stream.write(block)
                    if time.monotonic() - last_progress >= 5:
                        print(f'  {offset * 100 // asset.size}% ({offset:,} bytes)', flush=True)
                        last_progress = time.monotonic()

    if partial.stat().st_size != asset.size:
        raise ValueError(f'Incomplete download for {destination.name}. Run setup again to resume.')
    with partial.open('rb') as stream:
        checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
    if checksum != asset.sha256:
        partial.unlink()
        raise ValueError(f'SHA-256 mismatch for {destination.name}. Run setup again for a fresh download.')
    partial.rename(destination)
    print(f'Installed and verified {destination.name}', flush=True)


def install_runtime(variant, data_dir):
    configured = os.getenv('LLAMA_SERVER_EXECUTABLE')
    if configured:
        path = Path(configured).expanduser()
        if not path.is_absolute():
            path = data_dir / path
        if not path.is_file():
            raise ValueError('LLAMA_SERVER_EXECUTABLE must point to an existing llama-server.exe.')
        print(f'Using configured llama-server at {path}', flush=True)
        return

    target = ROOT / 'runtime' / 'llama'
    if (target / 'llama-server.exe').is_file():
        print(f'Using existing llama-server in {target}', flush=True)
        return
    if target.exists() and any(target.iterdir()):
        raise ValueError(f'Move the incomplete runtime out of {target}, then retry setup.')

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='setup-', dir=target.parent) as temp:
        staging = Path(temp) / 'llama'
        staging.mkdir()
        for asset in (CUDA, CUDA_DLLS) if variant == 'cuda' else (CPU,):
            archive = Path(temp) / asset.url.rsplit('/', 1)[-1]
            download(asset, archive)
            with ZipFile(archive) as release:
                release.extractall(staging)
        if not (staging / 'llama-server.exe').is_file():
            raise ValueError('The verified archive does not contain llama-server.exe at its root.')
        if target.is_dir():
            target.rmdir()  # Only an empty destination directory may be replaced.
        staging.rename(target)
    print(f'llama.cpp b11060 ({variant}) is ready.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime', choices=('cpu', 'cuda'), required=True)
    args = parser.parse_args()
    if os.name != 'nt' or platform.machine().lower() not in {'amd64', 'x86_64'}:
        parser.error('This setup supports Windows x64.')
    try:
        data_dir = Path(os.getenv('KONTUR_DATA_DIR', ROOT / 'api')).resolve()
        install_runtime(args.runtime, data_dir)
        for filename, asset in MODELS.items():
            download(asset, data_dir / 'models' / filename)
    except (OSError, ValueError) as error:
        parser.exit(1, f'Setup failed. {error}\n')


if __name__ == '__main__':
    main()
