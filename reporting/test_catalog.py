import tempfile
import unittest
from pathlib import Path
import catalog


class CatalogTests(unittest.TestCase):
    def entry(self, path="README.md"):
        return dict(id="one", module="wind", protocol="old", status="unreviewed", record=path)

    def test_record_required_and_duplicates_rejected(self):
        self.assertEqual(catalog.check([self.entry()]), 1)
        with self.assertRaises(ValueError):
            catalog.check([self.entry(), self.entry()])
        with self.assertRaises(ValueError):
            catalog.check([self.entry("not-present.md")])

    def test_external_file_is_not_a_repo_record(self):
        with tempfile.NamedTemporaryFile(suffix=".md") as f:
            with self.assertRaises(ValueError):
                catalog.check([self.entry(str(Path(f.name).resolve()))])


if __name__ == "__main__":
    unittest.main()
