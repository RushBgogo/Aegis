"""Day 19 多实例租约与最终证据闭环演示。"""
import argparse
import asyncio

from artex.db import Repository
from artex.leases import LeasedWorker
from artex.planner import Planner
from artex.reporting import ReportService


def build_parser():
    return argparse.ArgumentParser(
        description="Aegis Day19 租约与最终闭环演示"
    )


async def main():
    build_parser().parse_args()
    repo = Repository("sqlite:///:memory:")
    repo.setup()
    try:
        task = repo.create_task(
            "最终本地样例",
            "给出有证据的评估结论",
            scope=["https://lab.example/private"],
        )
        repo.transition_task(task["id"], "created", "running")
        planner = Planner(repo)
        await planner.plan(task["id"])

        worker = LeasedWorker(repo, "instance-1")
        for node in repo.list_nodes(
            task["id"], kind="intent", state="open"
        ):
            assert await worker.execute(task["id"], node["id"])

        await planner.plan(task["id"])
        report = ReportService(repo).build(task["id"])
        print("任务状态:", repo.get_task(task["id"])["status"])
        print(report["markdown"])
        assert repo.list_nodes(task["id"], kind="fact")
    finally:
        repo.close()


if __name__ == "__main__":
    asyncio.run(main())
