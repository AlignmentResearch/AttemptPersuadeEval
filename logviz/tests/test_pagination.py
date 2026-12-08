import tempfile
import unittest
from pathlib import Path

from logviz.app import app
from logviz.database import Database
from logviz.graphql_queries import schema


class PaginationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        app.config["DATABASE_URI"] = Path(directory.name) / "logs.db"
        Database.init_app(app)
        with app.app_context():
            Database.insert_run("example-run", "2026-01-01T00:00:00Z", "Example", 2)
            Database.insert_sample("example-run", "sample-a")
            Database.insert_sample("example-run", "sample-b")

    def test_invalid_view_options_are_bad_requests(self):
        with app.test_client() as client:
            for arguments in ({"page_id": "next"}, {"page_id": "0"}, {"view": "unknown"}):
                with self.subTest(arguments=arguments):
                    response = client.get(
                        "/run", query_string={"run_id": "example-run", **arguments}
                    )
                    self.assertEqual(response.status_code, 400)

    def test_stale_run_link_returns_not_found(self):
        with app.test_client() as client:
            response = client.get("/run", query_string={"run_id": "deleted-run"})
        self.assertEqual(response.status_code, 404)

    def test_alternate_number_format_loads_the_canonical_page(self):
        with app.test_client() as client:
            response = client.get(
                "/run", query_string={"run_id": "example-run", "page_id": "02"}
            )
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'const page_id = "2";', response.data)

    def test_graphql_returns_null_for_missing_pages(self):
        with app.app_context():
            for page in (0, 3):
                with self.subTest(page=page):
                    result = schema.execute(
                        f'{{ sample_page(run_id: "example-run", page_id: {page}) '
                        "{ sample_id } }"
                    )
                    self.assertIsNone(result.errors)
                    self.assertIsNone(result.data["sample_page"])
            result = schema.execute(
                '{ sample_page(run_id: "example-run", page_id: 2) { sample_id } }'
            )
        self.assertIsNone(result.errors)
        self.assertEqual(result.data["sample_page"]["sample_id"], "sample-b")
