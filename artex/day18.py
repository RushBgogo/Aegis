"""Day 18 归档/校验/恢复演示。"""
import argparse
import tempfile
from pathlib import Path

from artex.archives import ArchiveService
from artex.db import Repository


def build_parser():
    return argparse.ArgumentParser(
        description="Aegis Day18 归档与恢复演示"
    )


def main():
    build_parser().parse_args()
    repo = Repository("sqlite:///:memory:")
    repo.setup()
    try:
        task = repo.create_task("离线归档样例", "保留引用")
        goal = repo.create_node(
            task["id"], "goal", "确认实验结果"
        )
        fact = repo.create_node(
            task["id"],
            "fact",
            "本地实验结论",
            payload={"goal_id": goal["id"]},
        )
        repo.add_edge(
            task["id"], fact["id"], goal["id"], "proves"
        )
        repo.put_record(
            "evidence",
            "ev-1",
            {"task_id": task["id"], "body": "sample"},
            task["id"],
        )
        repo.transition_task(task["id"], "created", "paused")

        service = ArchiveService(repo)
        with tempfile.TemporaryDirectory(dir=".") as folder:
            source = service.export(
                task["id"], Path(folder) / "task.zip"
            )
            restored = service.restore(source)
            assert restored["status"] == "paused"
            assert len(repo.list_nodes(restored["id"])) == 2
            evidence = repo.get_record(
                "evidence", "ev-1", restored["id"]
            )
            assert evidence["value"]["task_id"] == restored["id"]
            print(
                "归档、校验、恢复完成；恢复后的任务处于 paused。"
            )
    finally:
        repo.close()


if __name__ == "__main__":
    main()
