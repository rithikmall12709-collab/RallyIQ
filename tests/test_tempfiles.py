import os
import tempfile
import unittest
from pathlib import Path

from rallyiq.tempfiles import cleanup_stale_temp_files


class TemporaryFileCleanupTests(unittest.TestCase):
    def test_removes_old_files_and_result_directories_but_keeps_fresh_entries(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            old_file = root / "old-upload.mp4"
            fresh_file = root / "fresh-upload.mp4"
            old_directory = root / "old-result"
            old_file.write_bytes(b"old")
            fresh_file.write_bytes(b"fresh")
            old_directory.mkdir()
            (old_directory / "output.csv").write_text("x,y\n1,2\n")

            now = 10_000_000.0
            old_time = now - 48 * 60 * 60
            os.utime(old_file, (old_time, old_time))
            os.utime(old_directory, (old_time, old_time))

            report = cleanup_stale_temp_files([root], now=now)

            self.assertCountEqual(
                report["removed"],
                [str(old_file), str(old_directory)],
            )
            self.assertFalse(old_file.exists())
            self.assertFalse(old_directory.exists())
            self.assertTrue(fresh_file.exists())
            self.assertEqual(report["errors"], [])

    def test_does_not_follow_or_remove_a_symlink_target(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            outside = root / "outside.txt"
            outside.write_text("keep")
            link_root = root / "links"
            link_root.mkdir()
            link = link_root / "old-link"
            try:
                link.symlink_to(outside)
            except (OSError, NotImplementedError):
                self.skipTest("Symlinks are unavailable on this platform")
            old_time = 10_000_000.0 - 48 * 60 * 60
            os.utime(link, (old_time, old_time), follow_symlinks=False)

            report = cleanup_stale_temp_files([link_root], now=10_000_000.0)

            self.assertEqual(report["removed"], [str(link)])
            self.assertFalse(link.exists())
            self.assertTrue(outside.exists())

    def test_rejects_invalid_age_and_reference_time(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            for age in (0, -1, float("nan"), float("inf")):
                with self.subTest(age=age), self.assertRaises(ValueError):
                    cleanup_stale_temp_files([temp_dir], max_age_seconds=age)
            with self.assertRaises(ValueError):
                cleanup_stale_temp_files([temp_dir], now=float("nan"))


if __name__ == "__main__":
    unittest.main()
