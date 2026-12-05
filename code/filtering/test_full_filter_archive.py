"""Verify complete transfer inputs before any authenticated launch or GPU allocation."""
import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from start_full_filter import verify_archive


class FullArchiveTests(unittest.TestCase):
    def archive(self, directory, payload=b"complete fixture", stored=None, member="data/source.jsonl", train=4753):
        manifest = {"format": "ir646_full_filter_transfer_v1", "train_groups": train, "dev_groups": 485,
                    "searches": 127600, "corpus_documents": 100195,
                    "files": {member: {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}}}
        path = Path(directory) / "bundle.zip"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("full_manifest.json", json.dumps(manifest))
            archive.writestr(member, payload if stored is None else stored)
        return path, manifest

    def test_complete_archive_passes_and_tampered_payload_fails(self):
        with tempfile.TemporaryDirectory() as folder:
            path, expected = self.archive(folder)
            self.assertEqual(verify_archive(path), expected)
            path, _ = self.archive(folder, stored=b"corrupted")
            with self.assertRaisesRegex(ValueError, "checksum"):
                verify_archive(path)

    def test_partial_dataset_and_unsafe_member_fail_before_upload(self):
        with tempfile.TemporaryDirectory() as folder:
            path, _ = self.archive(folder, train=1000)
            with self.assertRaisesRegex(ValueError, "Partial"):
                verify_archive(path)
            path, _ = self.archive(folder, member="../outside")
            with self.assertRaisesRegex(ValueError, "Invalid"):
                verify_archive(path)


if __name__ == "__main__":
    unittest.main()
