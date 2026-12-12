"""Check recovery and integrity of the setup download without network access."""

import hashlib
from io import BytesIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import setup_local_assets as setup


class SetupDownloadTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.target = Path(folder) / 'model.gguf'
        self.partial = self.target.with_name('model.gguf.part')
        self.content = b'GGUF demo'
        self.asset = setup.Asset('https://example.test/model.gguf', len(self.content),
                                 hashlib.sha256(self.content).hexdigest())

    def test_partial_download_resumes_at_validated_offset(self):
        self.partial.write_bytes(b'GGUF')
        response = BytesIO(b' demo')
        response.status = 206
        response.headers = {'Content-Range': 'bytes 4-8/9'}
        with patch.object(setup, 'urlopen', return_value=response) as urlopen:
            setup.download(self.asset, self.target)
        self.assertEqual(urlopen.call_args.args[0].get_header('Range'), 'bytes=4-')
        self.assertEqual(self.target.read_bytes(), self.content)
        self.assertFalse(self.partial.exists())

    def test_ignored_range_replaces_partial_data(self):
        self.partial.write_bytes(b'old')
        response = BytesIO(self.content)
        response.status = 200
        with patch.object(setup, 'urlopen', return_value=response):
            setup.download(self.asset, self.target)
        self.assertEqual(self.target.read_bytes(), self.content)

    def test_corrupt_download_never_becomes_a_model(self):
        self.partial.write_bytes(b'wrongdata')
        with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
            setup.download(self.asset, self.target)
        self.assertFalse(self.target.exists())
        self.assertFalse(self.partial.exists())

    def test_existing_model_is_preserved(self):
        self.target.write_bytes(b'locally selected model')
        with patch.object(setup, 'urlopen') as urlopen:
            setup.download(self.asset, self.target)
        urlopen.assert_not_called()
        self.assertEqual(self.target.read_bytes(), b'locally selected model')
