"""Offline integrity checks; never download weights or access user models."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


SPEC = importlib.util.spec_from_file_location('model_install',
    Path(__file__).resolve().parents[1] / 'scripts/install_comparison_models.py')
INSTALL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(INSTALL)


class Response(io.BytesIO):
    status = 200


class ComparisonModelInstallTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.models = self.root / 'api/models'
        self.models.mkdir(parents=True)
        self.patcher = patch.object(INSTALL, 'ROOT', self.root)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        self.payload = b'GGUF test payload'
        self.sha = hashlib.sha256(self.payload).hexdigest()
        self.item = ('owner/repo', 'test.gguf', self.sha)

    def metadata(self, sha=None):
        return Response(json.dumps(dict(sha='pinned-revision', siblings=[dict(
            rfilename='test.gguf', lfs=dict(sha256=sha or self.sha, size=len(self.payload)))])).encode())

    def test_download_checks_hash_and_saves_revision(self):
        with patch.object(INSTALL.urllib.request, 'urlopen', side_effect=[self.metadata(), Response(self.payload)]):
            INSTALL.install(self.item)
        self.assertEqual((self.models / 'test.gguf').read_bytes(), self.payload)
        source = json.loads((self.models / 'test.source.json').read_text())
        self.assertEqual(source['revision'], 'pinned-revision')
        self.assertEqual(source['sha256'], self.sha)

    def test_existing_different_model_is_never_overwritten(self):
        target = self.models / 'test.gguf'
        target.write_bytes(b'user weights')
        with patch.object(INSTALL.urllib.request, 'urlopen') as network:
            with self.assertRaises(ValueError):
                INSTALL.install(self.item)
            network.assert_not_called()
        self.assertEqual(target.read_bytes(), b'user weights')

    def test_second_invocation_cannot_write_the_same_download(self):
        lock = self.models / 'test.gguf.download-lock'
        lock.write_text('other-process')
        with patch.object(INSTALL.urllib.request, 'urlopen') as network:
            with self.assertRaises(FileExistsError):
                INSTALL.install(self.item)
            network.assert_not_called()
        self.assertEqual(lock.read_text(), 'other-process')

    def test_upstream_changed_hash_prevents_download(self):
        with patch.object(INSTALL.urllib.request, 'urlopen', return_value=self.metadata('different')) as network:
            with self.assertRaises(ValueError):
                INSTALL.install(self.item)
            self.assertEqual(network.call_count, 1)
        self.assertFalse((self.models / 'test.gguf').exists())

    def test_corrupt_payload_is_not_published_as_installed(self):
        with patch.object(INSTALL.urllib.request, 'urlopen', side_effect=[self.metadata(), Response(b'X' * len(self.payload))]):
            with self.assertRaises(ValueError):
                INSTALL.install(self.item)
        self.assertFalse((self.models / 'test.gguf').exists())
        self.assertTrue((self.models / 'test.gguf.part').exists())


if __name__ == '__main__':
    unittest.main()
