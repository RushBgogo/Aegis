"""对迁移后的 PostgreSQL 做最小 CAS/迁移冒烟检查；SQLite 不算通过。"""
import os

from artex.db import Repository


def main():
    url = os.environ.get("ARTEX_DATABASE_URL", "")
    if not url.startswith("postgresql"):
        raise SystemExit(
            "PostgreSQL required: do not treat SQLite or "
            "skipped tests as success"
        )

    repo = Repository(url)
    # 不调用 setup，确保测试针对迁移后的 schema。
    task = repo.create_task(
        "CI migration smoke", "atomic claim"
    )
    repo.transition_task(task["id"], "created", "running")
    intent = repo.create_node(
        task["id"], "intent", "once"
    )
    assert repo.claim_intent(
        task["id"], intent["id"], "one"
    )
    assert not repo.claim_intent(
        task["id"], intent["id"], "two"
    )
    assert repo.put_record(
        "ci", "v", {"ok": True}, task["id"]
    )
    assert not repo.put_record(
        "ci", "v", {"ok": False}, task["id"]
    )
    repo.close()
    print("PostgreSQL migration and CAS smoke passed")


if __name__ == "__main__":
    main()
