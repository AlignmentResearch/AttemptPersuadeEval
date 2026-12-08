import io
import json
import tempfile
import unittest
from pathlib import Path

from flask import Flask
from werkzeug.datastructures import FileStorage

from logviz.database import Database
from logviz.graphql_queries import schema


class EventOrderTest(unittest.TestCase):
    def test_sampling_events_follow_event_id_after_import(self):
        entries = [{"spec": {"run_id": "example-run"}}]
        entries.extend(
            {
                "type": "sampling",
                "event_id": event_id,
                "sample_id": "sample-a",
                "created_at": "2026-01-01T00:00:00Z",
                "data": {"prompt": [], "sampled": [f"message {event_id}"]},
            }
            for event_id in (2, 0, 1)
        )
        rows = "".join(json.dumps(entry) + "\n" for entry in entries)
        source = FileStorage(stream=io.BytesIO(rows.encode()))
        with tempfile.TemporaryDirectory() as directory:
            app = Flask(__name__)
            app.config["DATABASE_URI"] = Path(directory) / "logs.db"
            Database.init_app(app)
            with app.app_context():
                Database.process_file(source, uploaded_at="2026-01-01T00:00:00Z")
                result = schema.execute(
                    '{ sample_page(run_id: "example-run", page_id: 1) {'
                    "  sampling_events { event_id }"
                    "} }"
                )

        self.assertIsNone(result.errors)
        events = result.data["sample_page"]["sampling_events"]
        self.assertEqual([event["event_id"] for event in events], [0, 1, 2])
