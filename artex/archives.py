"""对已静止任务做一致快照；验证整个包后在一个事务中恢复。"""
import hashlib
import json
import time
import zipfile
from pathlib import Path
from uuid import uuid4

from sqlalchemy import select

from artex.db import edges, events, nodes, records, tasks


def _json(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
    ).encode("utf-8")


class ArchiveService:
    MAX_BYTES = 10 * 1024 * 1024

    def __init__(self, repo):
        self.repo = repo

    def export(self, task_id, destination):
        """只归档 paused/done/failed/cancelled 的静止任务。"""
        # 与任务写入保持相同锁顺序：task 行 -> 子对象。
        with self.repo.write() as conn:
            self.repo._task(conn, task_id)
            locked = conn.execute(
                select(tasks)
                .where(tasks.c.id == task_id)
                .with_for_update()
            ).mappings().one()
            if locked["status"] not in {
                "paused",
                "done",
                "failed",
                "cancelled",
            }:
                raise ValueError(
                    "归档前先暂停并等待所有在途操作停止"
                )
            snapshot = {
                "schema_version": 1,
                "exported_at": time.time(),
                "task": dict(locked),
            }
            for name, table in (
                ("nodes", nodes),
                ("edges", edges),
                ("events", events),
                ("records", records),
            ):
                snapshot[name] = [
                    dict(row)
                    for row in conn.execute(
                        select(table).where(
                            table.c.task_id == task_id
                        )
                    ).mappings()
                ]

        # 教学版证据正文内联在 records；外部路径先拒绝。
        for row in snapshot["records"]:
            if row["namespace"] == "evidence" and any(
                key in row["value"]
                for key in ("body_path", "blob_path")
            ):
                raise ValueError(
                    "需先将外部证据正文导入内联记录再归档"
                )

        body = _json(snapshot)
        if len(body) > self.MAX_BYTES:
            raise ValueError("快照超过教学版限制")
        manifest = _json(
            {
                "schema_version": 1,
                "sha256": hashlib.sha256(body).hexdigest(),
            }
        )

        destination = Path(destination)
        destination.parent.mkdir(
            parents=True, exist_ok=True
        )
        with zipfile.ZipFile(
            destination, "w", zipfile.ZIP_DEFLATED
        ) as archive:
            archive.writestr("snapshot.json", body)
            archive.writestr("manifest.json", manifest)
        return destination

    def inspect(self, source):
        """固定两个条目、体积上限、hash、引用完整性。"""
        with zipfile.ZipFile(source) as archive:
            names = archive.namelist()
            if (
                len(names) != 2
                or set(names)
                != {"snapshot.json", "manifest.json"}
            ):
                raise ValueError(
                    "归档只允许两个固定条目，拒绝路径与重复文件"
                )
            if (
                sum(
                    info.file_size
                    for info in archive.infolist()
                )
                > self.MAX_BYTES
            ):
                raise ValueError("解压体积超限")
            body = archive.read("snapshot.json")
            manifest = json.loads(
                archive.read("manifest.json")
            )

        if not isinstance(manifest, dict):
            raise ValueError("manifest 必须是对象")
        if (
            manifest.get("schema_version") != 1
            or manifest.get("sha256")
            != hashlib.sha256(body).hexdigest()
        ):
            raise ValueError("归档版本或校验和错误")

        snapshot = json.loads(body)
        if not isinstance(snapshot, dict):
            raise ValueError("快照必须是对象")
        if snapshot.get("schema_version") != 1:
            raise ValueError("不支持的快照版本")

        original = snapshot["task"]["id"]
        identifiers = {
            row["id"] for row in snapshot["nodes"]
        }
        if len(identifiers) != len(snapshot["nodes"]):
            raise ValueError("重复图节点")
        for name in ("nodes", "edges", "events", "records"):
            if any(
                row["task_id"] != original
                for row in snapshot[name]
            ):
                raise ValueError("归档包含其他任务记录")
        for edge in snapshot["edges"]:
            if (
                edge["source_id"] not in identifiers
                or edge["target_id"] not in identifiers
            ):
                raise ValueError("图引用不完整")
        return snapshot

    def restore(self, source, *, task_id=None):
        snapshot = self.inspect(source)
        original = snapshot["task"]["id"]
        target = task_id or uuid4().hex
        id_map = {
            original: target,
            **{
                row["id"]: uuid4().hex
                for row in snapshot["nodes"]
            },
        }

        def remap(value):
            if isinstance(value, str):
                return id_map.get(value, value)
            if isinstance(value, list):
                return [remap(item) for item in value]
            if isinstance(value, dict):
                return {
                    id_map.get(key, key): remap(item)
                    for key, item in value.items()
                }
            return value

        task = remap(snapshot["task"])
        task.update(
            status="paused", version=1, deadline=None
        )
        # 不把包解压到磁盘；所有数据按固定 schema 插入。
        with self.repo.write() as conn:
            conn.execute(tasks.insert().values(**task))
            for row in snapshot["nodes"]:
                value = remap(row)
                value["version"] = 1
                if value["state"] == "running":
                    value["state"] = "open"
                    value["payload"].pop("owner", None)
                conn.execute(nodes.insert().values(**value))
            for row in snapshot["edges"]:
                conn.execute(
                    edges.insert().values(
                        **{**remap(row), "id": uuid4().hex}
                    )
                )
            for row in snapshot["records"]:
                # 运行租约不跨恢复沿用；证据、报告与历史保留。
                if row["namespace"] == "execution_lease":
                    continue
                conn.execute(
                    records.insert().values(**remap(row))
                )
            for row in snapshot["events"]:
                value = remap(row)
                value.pop("id")  # 全局序号由目标数据库重新生成。
                conn.execute(
                    events.insert().values(**value)
                )
        return self.repo.get_task(target)
