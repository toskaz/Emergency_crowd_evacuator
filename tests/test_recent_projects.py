import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from utils import recent_projects
from utils.recent_projects import (
    extract_project_preview,
    format_file_size,
    format_last_opened,
    load_recent_projects,
    record_recent_project,
)


class RecentProjectsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.index = self.root / "app" / "recent_projects.json"
        patcher = mock.patch.object(recent_projects, "get_recent_projects_path", return_value=self.index)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.tmp.cleanup)

    def project(self, name, data=None):
        path = self.root / name
        path.write_text(json.dumps(data if data is not None else {"floors": []}), encoding="utf-8")
        return path

    def test_format_file_size_units(self):
        self.assertEqual(format_file_size(-5), "0 B")
        self.assertEqual(format_file_size(1023), "1023 B")
        self.assertEqual(format_file_size(2048), "2.0 KB")
        self.assertEqual(format_file_size(3 * 1024 * 1024), "3.0 MB")

    def test_format_last_opened(self):
        self.assertEqual(format_last_opened(""), "UNKNOWN")
        self.assertEqual(format_last_opened("2026-12-02T09:48:36+01:00"), "2026-12-02 09:48")
        self.assertEqual(format_last_opened("not-a-date-but-long-text"), "not-a-date-but-l")

    def test_missing_or_corrupt_index_gives_empty_list(self):
        self.assertEqual(load_recent_projects(), [])
        self.index.parent.mkdir(parents=True)
        self.index.write_text("{broken", encoding="utf-8")
        self.assertEqual(load_recent_projects(), [])
        self.index.write_text(json.dumps({"path": "x"}), encoding="utf-8")
        self.assertEqual(load_recent_projects(), [])

    def test_record_puts_newest_first_without_duplicates(self):
        first = self.project("first.json")
        second = self.project("second.json")
        record_recent_project(first)
        record_recent_project(second)
        record_recent_project(first)
        names = [entry["filename"] for entry in load_recent_projects()]
        self.assertEqual(names, ["first.json", "second.json"])

    def test_record_ignores_missing_files_and_empty_paths(self):
        record_recent_project("")
        record_recent_project(self.root / "missing.json")
        self.assertFalse(self.index.exists())

    def test_record_keeps_at_most_max_items(self):
        for i in range(5):
            record_recent_project(self.project(f"p{i}.json"), max_items=3)
        names = [entry["filename"] for entry in load_recent_projects()]
        self.assertEqual(names, ["p4.json", "p3.json", "p2.json"])

    def test_load_skips_deleted_projects_and_reports_size(self):
        kept = self.project("kept.json")
        gone = self.project("gone.json")
        record_recent_project(gone)
        record_recent_project(kept)
        gone.unlink()
        entries = load_recent_projects()
        self.assertEqual([entry["filename"] for entry in entries], ["kept.json"])
        self.assertEqual(entries[0]["size_bytes"], kept.stat().st_size)

    def test_preview_counts_exits_stairs_and_evacuees(self):
        cells = [
            [1, 2, 2, 1],
            [1, 3, 5, 2],
            [1, 3, 0, 1],
        ]
        path = self.project("plan.json", {"floors": [{"width": 4, "height": 3, "cells": cells}]})
        preview = extract_project_preview(path)
        self.assertEqual((preview["width"], preview["height"]), (4, 3))
        self.assertEqual(preview["floor_count"], 1)
        self.assertEqual(preview["exits"], 2)
        self.assertEqual(preview["stairs"], 1)
        self.assertEqual(preview["evacuees"], 2)

    def test_preview_sums_exits_over_all_floors(self):
        floors = {
            "0": {"cells": [[2, 0, 2]]},
            "1": {"cells": [[2, 2, 0]]},
        }
        preview = extract_project_preview(self.project("multi.json", {"floors": floors}))
        self.assertEqual(preview["floor_count"], 2)
        self.assertEqual(preview["exits"], 3)
        self.assertEqual((preview["width"], preview["height"]), (3, 1))

    def test_preview_of_legacy_project(self):
        data = {"width": 3, "height": 1, "cells": [[2, 1, 2]]}
        preview = extract_project_preview(self.project("legacy.json", data))
        self.assertEqual(preview["floor_count"], 0)
        self.assertEqual(preview["exits"], 2)
        self.assertEqual((preview["width"], preview["height"]), (3, 1))

    def test_preview_rejects_unreadable_files(self):
        self.assertIsNone(extract_project_preview(self.root / "missing.json"))
        broken = self.root / "broken.json"
        broken.write_text("{nope", encoding="utf-8")
        self.assertIsNone(extract_project_preview(broken))
        self.assertIsNone(extract_project_preview(self.project("list.json", [1, 2])))


if __name__ == "__main__":
    unittest.main()
