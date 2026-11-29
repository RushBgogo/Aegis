"""Day 17 跨任务编排、触发器与通知投递演示。"""
import argparse
import asyncio

from artex.db import Repository
from artex.engine import Engine
from artex.orchestration import (
    DeliveryQueue,
    Orchestrator,
    TriggerService,
)


def build_parser():
    return argparse.ArgumentParser(
        description="Aegis Day17 编排与通知演示"
    )


async def main():
    build_parser().parse_args()
    repo = Repository("sqlite:///:memory:")
    repo.setup()
    try:
        source = repo.create_task(
            "来源任务",
            "评估样例",
            scope=["https://lab.example/private"],
        )
        orchestrator = Orchestrator(repo)
        triggers = TriggerService(repo, orchestrator)
        triggers.register(
            "report",
            source["id"],
            "finding",
            "编写报告",
            "核验证据",
            source["scope"],
        )
        await Engine(repo).run(source["id"])

        first, second = triggers.step(), triggers.step()
        assert len(first) == 1 and second == []

        queue = DeliveryQueue(repo)
        queue.enqueue(
            "finding:example:local", {"text": "新增样例发现"}
        )

        async def sender(payload):
            print("本地假渠道收到:", payload)

        assert await queue.deliver(
            "finding:example:local", "dispatcher-1", sender
        )
        print("只创建一次子任务:", first[0])
    finally:
        repo.close()


if __name__ == "__main__":
    asyncio.run(main())
