"""Check pauses, blocks and the disk reserve shared between processes."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from earth_nightlights import transfer


class TransferTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_pause_and_block_survive_a_restart(self):
        with patch.object(transfer, "sleep") as wait:
            with transfer.turn(self.root, "example.org") as usage:
                usage["pause"] = 120
            with transfer.turn(self.root, "example.org") as usage:
                usage["blocked"] = True
        self.assertGreater(wait.call_args.args[0], 119)
        with (
            self.assertRaisesRegex(RuntimeError, "delete .*example.org.json"),
            transfer.turn(self.root, "example.org"),
        ):
            self.fail()

    def test_disk_reserve(self):
        usage = SimpleNamespace(free=100_000_000)
        with patch.object(transfer, "disk_usage", return_value=usage):
            transfer.require_space(self.root, 1)
            with self.assertRaisesRegex(RuntimeError, "Insufficient disk space"):
                transfer.require_space(self.root, 50_000_000, reserve=60_000_000)


if __name__ == "__main__":
    unittest.main()
