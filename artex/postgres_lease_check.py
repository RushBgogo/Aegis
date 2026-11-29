"""独立测试库中的真实 PostgreSQL 多进程租约检查；缺服务直接失败。"""
import multiprocessing
import os
import time

from artex.db import Repository
from artex.leases import LeaseStore, StaleLease


def contender(url, task_id, intent_id, owner, start, output):
    repo = Repository(url)
    try:
        start.wait(10)
        output.put(
            LeaseStore(repo).acquire(
                task_id, intent_id, owner, 60
            )
        )
    finally:
        repo.close()


def main():
    url = os.environ.get("ARTEX_DATABASE_URL", "")
    if not url.startswith("postgresql"):
        raise SystemExit(
            "必须配置独立 PostgreSQL 测试库；不可跳过或替换成 SQLite"
        )

    repo = Repository(url)
    task = repo.create_task(
        "PG lease check",
        "fencing",
        scope=["https://lab.example/public"],
    )
    repo.transition_task(task["id"], "created", "running")
    intent = repo.create_node(
        task["id"],
        "intent",
        "check",
        payload={"target": task["scope"][0]},
    )

    context = multiprocessing.get_context("spawn")
    start, output = context.Event(), context.Queue()
    processes = [
        context.Process(
            target=contender,
            args=(
                url,
                task["id"],
                intent["id"],
                owner,
                start,
                output,
            ),
        )
        for owner in ("pg-one", "pg-two")
    ]
    try:
        for process in processes:
            process.start()
        start.set()
        tokens = [
            output.get(timeout=20),
            output.get(timeout=20),
        ]
        for process in processes:
            process.join(10)
            assert process.exitcode == 0
        winners = [token for token in tokens if token]
        assert len(winners) == 1, (
            "PostgreSQL 竞争没有唯一胜者"
        )

        store = LeaseStore(
            repo, lambda: time.time() + 120
        )
        fresh = store.acquire(
            task["id"], intent["id"], "pg-replacement", 60
        )
        observation = {
            "target": task["scope"][0],
            "status": 200,
            "body": "pg fixture",
            "issue": False,
        }
        try:
            store.commit(winners[0], observation)
        except StaleLease:
            stale_rejected = True
        else:
            stale_rejected = False
        assert stale_rejected, "旧租约错误地提交了结果"

        store.commit(fresh, observation)
        assert (
            len(repo.list_nodes(task["id"], kind="fact"))
            == 1
        )
        repo.transition_task(task["id"], "running", "done")
        print(
            "PostgreSQL 双进程领取、失联接管、陈旧写入拦截全部通过"
        )
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            if process.pid is not None:
                process.join(5)
        output.close()
        output.join_thread()
        repo.close()


if __name__ == "__main__":
    main()
