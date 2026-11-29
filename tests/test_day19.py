import multiprocessing
import tempfile
import time
import unittest
from pathlib import Path

from artex.db import Repository
from artex.leases import LeaseStore, LeasedWorker, StaleLease


def contender(url, task_id, intent_id, owner, start, output):
    repo = Repository(url)
    start.wait(10)
    token = LeaseStore(repo).acquire(
        task_id, intent_id, owner, seconds=60
    )
    output.put(token)
    repo.close()


class LeaseTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(dir=".")
        self.url = (
            "sqlite:///"
            + str(
                (Path(self.folder.name) / "lease.db").resolve()
            ).replace("\\", "/")
        )
        self.repo = Repository(self.url)
        self.repo.setup()
        self.task = self.repo.create_task(
            "x", "goal", scope=["https://lab.example/private"]
        )
        self.repo.transition_task(
            self.task["id"], "created", "running"
        )
        self.intent = self.repo.create_node(
            self.task["id"],
            "intent",
            "observe",
            payload={"target": self.task["scope"][0]},
        )

    def tearDown(self):
        self.repo.close()
        self.folder.cleanup()

    async def test_expiry_fences_old_writer_in_same_transaction(self):
        now = [100.0]
        lease = LeaseStore(self.repo, lambda: now[0])
        old = lease.acquire(
            self.task["id"], self.intent["id"], "old", 1
        )
        now[0] += 2
        new = lease.acquire(
            self.task["id"], self.intent["id"], "new", 30
        )
        observation = {
            "target": self.task["scope"][0],
            "status": 200,
            "body": "proof",
            "issue": True,
        }
        with self.assertRaises(StaleLease):
            lease.commit(old, observation)
        self.assertEqual(
            self.repo.list_nodes(self.task["id"], kind="fact"),
            [],
        )
        lease.commit(new, observation)
        self.assertEqual(
            len(
                self.repo.list_nodes(
                    self.task["id"], kind="fact"
                )
            ),
            1,
        )
        self.assertEqual(
            self.repo.get_node(
                self.task["id"], self.intent["id"]
            )["state"],
            "done",
        )
        with self.assertRaises(StaleLease):
            lease.commit(new, observation)

    async def test_two_processes_only_one_owns_lease_then_failover(self):
        context = multiprocessing.get_context("spawn")
        start, output = context.Event(), context.Queue()
        processes = [
            context.Process(
                target=contender,
                args=(
                    self.url,
                    self.task["id"],
                    self.intent["id"],
                    owner,
                    start,
                    output,
                ),
            )
            for owner in ("one", "two")
        ]
        try:
            for process in processes:
                process.start()
            start.set()
            results = [
                output.get(timeout=20),
                output.get(timeout=20),
            ]
            for process in processes:
                process.join(10)
                self.assertEqual(process.exitcode, 0)
            winners = [item for item in results if item]
            self.assertEqual(len(winners), 1)

            # 获胜进程已退出；时间推进越过租约，由另一实例接管。
            leases = LeaseStore(
                self.repo, lambda: time.time() + 120
            )
            replacement = leases.acquire(
                self.task["id"],
                self.intent["id"],
                "replacement",
                30,
            )
            self.assertEqual(
                replacement["epoch"], winners[0]["epoch"] + 1
            )
        finally:
            for process in processes:
                if process.is_alive():
                    process.terminate()
                process.join(5)
            output.close()
            output.join_thread()

    async def test_worker_runtime_commits_trace_and_evidence(self):
        worker = LeasedWorker(self.repo, "instance-1")
        self.assertTrue(
            await worker.execute(
                self.task["id"], self.intent["id"]
            )
        )
        self.assertFalse(
            await worker.execute(
                self.task["id"], self.intent["id"]
            )
        )
        self.assertEqual(
            len(
                self.repo.list_nodes(
                    self.task["id"], kind="fact"
                )
            ),
            1,
        )
        self.assertTrue(self.repo.list_events(self.task["id"]))
        self.assertEqual(
            len(
                self.repo.list_records(
                    "evidence", self.task["id"]
                )
            ),
            1,
        )

    async def test_paused_task_rejects_fenced_commit(self):
        leases = LeaseStore(self.repo)
        token = leases.acquire(
            self.task["id"], self.intent["id"], "one"
        )
        self.repo.transition_task(
            self.task["id"], "running", "paused"
        )
        with self.assertRaises(StaleLease):
            leases.commit(
                token,
                {
                    "target": self.task["scope"][0],
                    "status": 200,
                    "body": "",
                    "issue": False,
                },
            )

    async def test_deadline_and_intent_stop_are_commit_barriers(self):
        now = [100.0]
        leases = LeaseStore(self.repo, lambda: now[0])
        self.repo.set_deadline(self.task["id"], 99.0)
        self.assertIsNone(
            leases.acquire(
                self.task["id"],
                self.intent["id"],
                "late",
            )
        )
        self.repo.set_deadline(self.task["id"], 110.0)
        token = leases.acquire(
            self.task["id"], self.intent["id"], "one"
        )
        self.repo.transition_node(
            self.task["id"],
            self.intent["id"],
            "running",
            "stopped",
        )
        with self.assertRaises(StaleLease):
            leases.commit(
                token,
                {
                    "target": self.task["scope"][0],
                    "status": 200,
                    "body": "x",
                    "issue": False,
                },
            )
