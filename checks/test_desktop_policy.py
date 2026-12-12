"""Portable desktop-only policy and launch configuration checks."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'api'))
from desktop_policy import browser_route_status


class DesktopPolicyTests(unittest.TestCase):
    def test_browser_entry_points_are_denied_regardless_of_build_or_token(self):
        self.assertEqual(browser_route_status('/access-token'), 403)
        for path in ('/', '/favicon.ico', '/assets', '/assets/index.js',
                     '/assets/\\\\audit.invalid\\share\\audit.png', '/assets/C:foo'):
            self.assertEqual(browser_route_status(path), 404)
        for path in ('/api/health', '/assistant/stream', '/chats', '/api/model-status'):
            self.assertIsNone(browser_route_status(path))

    def test_only_desktop_launch_commands_remain(self):
        root = json.loads((ROOT / 'package.json').read_text())['scripts']
        self.assertEqual(set(root), {'setup', 'desktop:dev', 'desktop:build'})
        self.assertTrue(root['setup'].endswith('-File scripts/setup.ps1'))
        frontend = json.loads((ROOT / 'frontend/package.json').read_text())['scripts']
        self.assertNotIn('dev', frontend)
        self.assertNotIn('preview', frontend)
        tauri = json.loads((ROOT / 'frontend/src-tauri/tauri.conf.json').read_text())
        self.assertEqual(tauri['build']['beforeDevCommand'], 'npm run desktop:ui')
        self.assertIn('desktop:ui', frontend)
        self.assertEqual(tauri['build']['devUrl'], 'http://127.0.0.1:5173')


if __name__ == '__main__':
    unittest.main()
