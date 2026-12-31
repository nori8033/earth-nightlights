"""Keep source addresses and shared values in the configuration files."""

import re
import unittest
from pathlib import Path

from earth_nightlights import settings

CODE = Path(settings.__file__).parent


class SettingsTest(unittest.TestCase):
    def test_modules_contain_no_source_addresses(self):
        for path in CODE.glob("*.py"):
            with self.subTest(module=path.name):
                self.assertIsNone(re.search(r"https?://", path.read_text()))
