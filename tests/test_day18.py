import tempfile
import unittest
import zipfile
from pathlib import Path

from artex.archives import ArchiveService
from artex.db import Repository


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.repo = Repository("sqlite:///:memory:")
        self.repo.setup()
        self.task = self.repo.create_task("x", "goal")
        self.service = ArchiveService(self.repo)

    def tearDown(self):
        self.repo.close()

    def test_restore_remaps_graph_and_scoped_records(self):
        goal = self.repo.create_node(
            self.task["id"], "goal", "g"
        )
        fact = self.repo.create_node(
            self.task["id"],
            "fact",
            "f",
            payload={"goal_id": goal["id"]},
        )
        self.repo.add_edge(
            self.task["id"],
            fact["id"],
            goal["id"],
            "proves",
        )
        self.repo.append_event(
            self.task["id"],
            "fact",
            {"node_id": fact["id"]},
        )
        self.repo.put_record(
            "evidence",
            "ev",
            {
                "task_id": self.task["id"],
                "body": "verified",
            },
            self.task["id"],
        )
        self.repo.transition_task(
            self.task["id"], "created", "paused"
        )

        with tempfile.TemporaryDirectory(dir=".") as folder:
            path = self.service.export(
                self.task["id"],
                Path(folder) / "archive.zip",
            )
            restored = self.service.restore(path)

        fresh_nodes = self.repo.list_nodes(restored["id"])
        identifiers = {node["id"] for node in fresh_nodes}
        self.assertNotIn(goal["id"], identifiers)
        edge = self.repo.list_edges(restored["id"])[0]
        self.assertTrue(
            {edge["source_id"], edge["target_id"]}
            <= identifiers
        )
        evidence = self.repo.get_record(
            "evidence", "ev", restored["id"]
        )
        self.assertEqual(evidence["value"]["body"], "verified")
        self.assertEqual(restored["status"], "paused")

    def test_running_task_is_rejected(self):
        self.repo.transition_task(
            self.task["id"], "created", "running"
        )
        with tempfile.TemporaryDirectory(dir=".") as folder:
            with self.assertRaises(ValueError):
                self.service.export(
                    self.task["id"],
                    Path(folder) / "archive.zip",
                )

    def test_path_traversal_and_corruption_are_rejected_before_restore(self):
        self.repo.transition_task(
            self.task["id"], "created", "paused"
        )
        before = len(self.repo.list_tasks())

        with tempfile.TemporaryDirectory(dir=".") as folder:
            bad = Path(folder) / "bad.zip"
            with zipfile.ZipFile(bad, "w") as archive:
                archive.writestr("../escape.json", "{}")
            with self.assertRaises(ValueError):
                self.service.restore(bad)

            valid = self.service.export(
                self.task["id"],
                Path(folder) / "valid.zip",
            )
            with zipfile.ZipFile(valid) as archive:
                body = archive.read("snapshot.json")
                manifest = archive.read("manifest.json")

            with zipfile.ZipFile(bad, "w") as archive:
                archive.writestr("snapshot.json", body + b" ")
                archive.writestr("manifest.json", manifest)
            with self.assertRaises(ValueError):
                self.service.restore(bad)

        self.assertEqual(len(self.repo.list_tasks()), before)
