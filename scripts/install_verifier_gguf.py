"""Explicit local install of the verified experimental F16 pair; never enables it."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'api'))
from verifier_native import FILES, directory, verify_assets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=directory())
    args = parser.parse_args()
    if args.out.exists():raise RuntimeError('Destination exists; installation never overwrites user files')
    manifest = json.loads((args.build/'build.json').read_text(encoding='utf-8'))
    if manifest.get('status') != 'completed' or not manifest.get('protected_unchanged'):
        raise ValueError('Expected a completed preserved GGUF build')
    for name,expected in FILES.items():
        with (args.build/name).open('rb') as stream:
            if hashlib.file_digest(stream,'sha256').hexdigest() != expected:
                raise ValueError('Build checksum mismatch')
    args.out.mkdir(parents=True, exist_ok=False)
    for name in FILES:shutil.copyfile(args.build/name, args.out/name)
    license_path = ROOT/'api/models/evidence-verifier-492/base/LICENSE'
    if license_path.is_file():shutil.copyfile(license_path, args.out/'LICENSE')
    (args.out/'manifest.json').write_text(json.dumps(dict(format='fortuna-verifier-492-f16-v1',files=FILES,
        source='saved 492 adapter; no training',converter_commit=manifest['converter_commit']),indent=2),encoding='utf-8')
    verify_assets(args.out)
    print('Installed experimental F16 verifier (still disabled):', args.out.resolve())


if __name__ == '__main__':main()
