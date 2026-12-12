import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from flask import Flask

import logviz.app as viewer
from logviz.database import Database


class RawArchiveCleanupTest(unittest.TestCase):
    def test_delete_removes_raw_file_imported_with_a_nested_run_id(self):
        with tempfile.TemporaryDirectory() as directory:
            extra = Path(directory) / "unrelated.jsonl"
            extra.write_text('{"spec": {"run_id": "unrelated"}}\n')
            app = Flask(__name__)
            app.config.update(
                DATABASE_URI=Path(directory) / "logs.db",
                LOGVIZ_DIR=Path(directory),
                STORE_JSONL=True,
            )
            Database.init_app(app)
            app.add_url_rule("/upload", view_func=viewer.upload_files, methods=["POST"])
            app.add_url_rule("/delete", view_func=viewer.delete_file, methods=["DELETE"])
            with patch.object(viewer, "app", app), app.test_client() as client:
                data = json.dumps({"spec": {"run_id": "fixture-run"}}).encode() + b"\n"
                response = client.post(
                    "/upload", data={"files[]": (io.BytesIO(data), "fixture.jsonl")}
                )
                self.assertEqual(response.status_code, 200)
                archive = Path(directory) / "fixture.jsonl"
                self.assertEqual(archive.read_bytes(), data)

                response = client.delete("/delete", query_string={"run_id": "fixture-run"})
                self.assertEqual(response.status_code, 200)
                self.assertFalse(archive.exists())
                self.assertTrue(extra.exists())
                self.assertEqual(Database.get_run_ids(), [])

    def test_raw_lookup_accepts_legacy_ids_and_skips_unusable_entries(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "directory.log").mkdir()
            (root / "invalid.jsonl").write_text("null\n")
            legacy = root / "legacy.log"
            legacy.write_text('{"run_id": "legacy"}\n')
            self.assertEqual(viewer.get_log_file_path(root, "legacy"), legacy)
