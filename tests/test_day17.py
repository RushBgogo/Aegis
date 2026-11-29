import unittest

from artex.db import Repository
from artex.orchestration import (
    DeliveryQueue,
    Orchestrator,
    TriggerService,
)


class OrchestrationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.repo = Repository("sqlite:///:memory:")
        self.repo.setup()
        self.task = self.repo.create_task(
            "source", "goal", scope=["https://lab.test"]
        )
        self.now = 100.0

    def tearDown(self):
        self.repo.close()

    async def test_spawn_and_event_replay_are_idempotent(self):
        service = Orchestrator(self.repo)
        first = service.spawn(
            "request-1", "child", "goal", self.task["scope"]
        )
        second = service.spawn(
            "request-1", "child", "goal", self.task["scope"]
        )
        self.assertEqual(first["id"], second["id"])
        with self.assertRaises(ValueError):
            service.spawn(
                "request-1", "different", "goal", []
            )

        trigger = TriggerService(self.repo, service)
        trigger.register(
            "x",
            self.task["id"],
            "finding",
            "child",
            "goal",
            self.task["scope"],
        )
        self.repo.create_node(
            self.task["id"], "finding", "submitted result"
        )
        self.assertEqual(len(trigger.step()), 1)
        self.assertEqual(trigger.step(), [])

    async def test_agent_tools_cannot_control_unbound_task(self):
        from runtime import ToolCall

        service = Orchestrator(self.repo)
        registry = service.tools([self.task["id"]])
        result = await registry.execute(
            ToolCall(
                "spawn-1",
                "spawn_task",
                {
                    "request_id": "agent-child",
                    "source_task": self.task["id"],
                    "description": "child",
                    "goal": "verify",
                    "scope": self.task["scope"],
                },
            ),
            lambda *args, **kwargs: None,
        )
        self.assertFalse(result.is_error)

        rejected = await registry.execute(
            ToolCall(
                "spawn-2",
                "spawn_task",
                {
                    "request_id": "agent-other",
                    "source_task": "not-bound",
                    "description": "child",
                    "goal": "verify",
                    "scope": [],
                },
            ),
            lambda *args, **kwargs: None,
        )
        self.assertTrue(rejected.is_error)

    async def test_stale_delivery_cannot_ack(self):
        queue = DeliveryQueue(self.repo, lambda: self.now)
        queue.enqueue("k", {"text": "x"})
        first = queue.claim("k", "one", lease_seconds=2)
        self.assertIsNone(queue.claim("k", "two"))
        self.now += 3
        second = queue.claim("k", "two")
        self.assertFalse(queue.settle(first))
        self.assertTrue(queue.settle(second))
        self.assertEqual(
            self.repo.get_record("delivery", "k")["value"][
                "state"
            ],
            "sent",
        )

    async def test_retry_and_send_without_ack(self):
        queue = DeliveryQueue(self.repo, lambda: self.now)
        queue.enqueue("k", {"text": "x"})

        async def broken(payload):
            raise OSError("offline")

        self.assertFalse(await queue.deliver("k", "one", broken))
        self.assertEqual(
            self.repo.get_record("delivery", "k")["value"][
                "attempts"
            ],
            1,
        )
        self.assertIsNone(queue.claim("k", "two"))
        self.now += 10
        claim = queue.claim("k", "one", lease_seconds=1)
        # 外部发送成功但进程崩溃，未 settle；租约到期后可重领。
        self.now += 2
        replacement = queue.claim("k", "two")
        self.assertIsNotNone(replacement)
        self.assertFalse(queue.settle(claim))

    async def test_interval_bucket_only_fires_once(self):
        trigger = TriggerService(
            self.repo,
            Orchestrator(self.repo),
            lambda: self.now,
        )
        trigger.register(
            "timer",
            self.task["id"],
            "",
            "child",
            "goal",
            [],
            interval=10,
        )
        self.assertEqual(len(trigger.step()), 1)
        self.assertEqual(trigger.step(), [])
        self.now += 10
        self.assertEqual(len(trigger.step()), 1)
