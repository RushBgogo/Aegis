"""持久化请求键、触发器游标与通知租约；所有重复通过 CAS 收敛。"""
import asyncio
import hashlib
import json
import time
from uuid import NAMESPACE_URL, uuid5


def signature(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True).encode()
    ).hexdigest()


class Orchestrator:
    def __init__(self, repo, engine=None):
        self.repo, self.engine = repo, engine

    def spawn(
        self,
        request_id,
        description,
        goal,
        scope,
        *,
        source_task=None,
    ):
        """稳定请求键 + 确定性 task_id；同键不同内容必须冲突。"""
        if source_task is not None:
            source = self.repo.get_task(source_task)
            if not set(scope) <= set(source["scope"]):
                raise PermissionError(
                    "子任务不能扩大来源任务的范围"
                )

        body = {
            "description": description,
            "goal": goal,
            "scope": scope,
            "source_task": source_task,
        }
        key = signature(request_id)
        task_id = uuid5(
            NAMESPACE_URL, "artex:" + request_id
        ).hex
        value = {
            "request_hash": signature(body),
            "task_id": task_id,
            "body": body,
        }
        self.repo.put_record("spawn", key, value)
        existing = self.repo.get_record("spawn", key)["value"]
        if existing["request_hash"] != value["request_hash"]:
            raise ValueError("同一请求键不能提交不同任务")

        try:
            task = self.repo.get_task(task_id)
        except KeyError:
            from sqlalchemy.exc import IntegrityError

            try:
                task = self.repo.create_task(
                    description,
                    goal,
                    scope=scope,
                    task_id=task_id,
                )
            except IntegrityError:
                task = self.repo.get_task(task_id)

        if source_task is not None:
            self.repo.put_record(
                "inheritance",
                "source",
                {"source_task": source_task},
                task_id,
            )
        return task

    def inherited_facts(self, task_id):
        reference = self.repo.get_record(
            "inheritance", "source", task_id
        )
        if not reference:
            return []
        source = reference["value"]["source_task"]
        return [
            {
                "source_task": source,
                "read_only": True,
                **node,
            }
            for node in self.repo.list_nodes(
                source, kind="fact"
            )
        ]

    async def run(self, task_id):
        if self.engine is None:
            raise ValueError("未注入 Engine")
        await self.engine.run(task_id)

    def tools(self, allowed_tasks):
        """编排 Agent 只能查询绑定任务，并从绑定来源派生子任务。"""
        from runtime import ToolInput, ToolRegistry, ToolSpec

        allowed = set(allowed_tasks)
        service = self

        class Empty(ToolInput):
            unused: bool = False

        class Spawn(ToolInput):
            request_id: str
            source_task: str
            description: str
            goal: str
            scope: list[str]

        class Pause(ToolInput):
            task_id: str

        async def list_tasks(arguments):
            return [
                service.repo.get_task(key)
                for key in sorted(allowed)
            ]

        async def spawn_task(arguments):
            if arguments.source_task not in allowed:
                raise PermissionError(
                    "来源任务未绑定到此编排 Agent"
                )
            task = service.spawn(
                arguments.request_id,
                arguments.description,
                arguments.goal,
                arguments.scope,
                source_task=arguments.source_task,
            )
            allowed.add(task["id"])
            return task

        async def pause_task(arguments):
            if (
                arguments.task_id not in allowed
                or service.engine is None
            ):
                raise PermissionError(
                    "目标任务未绑定或未配置控制引擎"
                )
            await service.engine.pause(arguments.task_id)
            return service.repo.get_task(arguments.task_id)

        registry = ToolRegistry()
        for name, description, inputs, handler in (
            ("list_tasks", "查询已绑定任务", Empty, list_tasks),
            (
                "spawn_task",
                "在来源范围内派生任务，使用稳定请求键",
                Spawn,
                spawn_task,
            ),
            (
                "pause_task",
                "暂停已绑定任务并等待停止",
                Pause,
                pause_task,
            ),
        ):
            registry.register(
                ToolSpec(name, description, inputs, handler)
            )
        return registry


class TriggerService:
    """时间桶/发现 ID/事件游标先执行动作，再 CAS 推进。"""

    def __init__(self, repo, orchestrator, clock=time.time):
        self.repo = repo
        self.orchestrator = orchestrator
        self.clock = clock

    def register(
        self,
        name,
        source_task,
        kind,
        description,
        goal,
        scope,
        *,
        interval=0,
    ):
        self.repo.get_task(source_task)
        if interval < 0:
            raise ValueError("interval 不能为负数")
        value = {
            "source_task": source_task,
            "kind": kind,
            "description": description,
            "goal": goal,
            "scope": scope,
            "interval": interval,
            "cursor": 0,
            "bucket": -1,
        }
        if not self.repo.put_record("trigger", name, value):
            raise ValueError("触发器已存在")

    def step(self):
        created = []
        for row in self.repo.list_records("trigger"):
            name, value, version = (
                row["key"],
                row["value"],
                row["version"],
            )
            interval = value["interval"]

            if interval:
                bucket = int(self.clock() // interval)
                if bucket > value["bucket"]:
                    task = self._fire(
                        name + ":time:" + str(bucket), value
                    )
                    created.append(task["id"])
                    value["bucket"] = bucket
                    self.repo.put_record(
                        "trigger",
                        name,
                        value,
                        expected_version=version,
                    )
                continue

            if value["kind"] == "finding":
                # 图中已提交的 finding 才是权威来源，通知可以晚到。
                seen = set(value.get("finding_ids", []))
                for node in self.repo.list_nodes(
                    value["source_task"], kind="finding"
                ):
                    if node["id"] in seen:
                        continue
                    task = self._fire(
                        name + ":finding:" + node["id"],
                        value,
                    )
                    created.append(task["id"])
                    seen.add(node["id"])
                    value["finding_ids"] = sorted(seen)
                    if not self.repo.put_record(
                        "trigger",
                        name,
                        value,
                        expected_version=version,
                    ):
                        break
                    version += 1
                continue

            events = self.repo.list_events(
                value["source_task"],
                since=value["cursor"],
                limit=1000,
            )
            for event in events:
                if event["kind"] == value["kind"]:
                    task = self._fire(
                        name + ":event:" + str(event["id"]),
                        value,
                    )
                    created.append(task["id"])
                value["cursor"] = event["id"]
                if not self.repo.put_record(
                    "trigger",
                    name,
                    value,
                    expected_version=version,
                ):
                    break
                version += 1
        return created

    def _fire(self, request_id, trigger):
        return self.orchestrator.spawn(
            request_id,
            trigger["description"],
            trigger["goal"],
            trigger["scope"],
            source_task=trigger["source_task"],
        )


class DeliveryQueue:
    """至少一次投递：租约、版本与过期确认共同防止旧发送者覆盖。"""

    def __init__(self, repo, clock=time.time):
        self.repo = repo
        self.clock = clock

    def enqueue(self, key, payload):
        current = self.repo.get_record("delivery", key)
        if current:
            if current["value"]["payload"] != payload:
                raise ValueError("相同投递键的内容不同")
            return False
        return self.repo.put_record(
            "delivery",
            key,
            {
                "state": "pending",
                "payload": payload,
                "attempts": 0,
                "lease_until": 0,
                "next_at": 0,
                "owner": "",
                "error": "",
            },
        )

    def claim(self, key, owner, lease_seconds=30):
        if lease_seconds <= 0 or not owner:
            raise ValueError("租约时间和 owner 不合法")
        row = self.repo.get_record("delivery", key)
        if not row:
            return None
        value = row["value"]
        now = self.clock()
        if (
            value["state"] in ("sent", "dead")
            or value["next_at"] > now
        ):
            return None
        if (
            value["state"] == "sending"
            and value["lease_until"] > now
        ):
            return None

        value.update(
            state="sending",
            owner=owner,
            lease_until=now + lease_seconds,
            attempts=value["attempts"] + 1,
        )
        if self.repo.put_record(
            "delivery",
            key,
            value,
            expected_version=row["version"],
        ):
            return {
                "key": key,
                "value": value,
                "version": row["version"] + 1,
            }
        return None

    def settle(self, claim, error=None):
        current = self.repo.get_record("delivery", claim["key"])
        if (
            not current
            or current["version"] != claim["version"]
        ):
            return False
        value = current["value"]
        if (
            value["state"] != "sending"
            or value["lease_until"] <= self.clock()
        ):
            return False

        if error is None:
            value.update(state="sent", error="")
        else:
            value.update(
                state=(
                    "dead"
                    if value["attempts"] >= 3
                    else "pending"
                ),
                error=type(error).__name__,
                next_at=self.clock()
                + 2 ** value["attempts"],
            )
        return self.repo.put_record(
            "delivery",
            claim["key"],
            value,
            expected_version=current["version"],
        )

    async def deliver(self, key, owner, sender):
        claim = self.claim(key, owner)
        if claim is None:
            return False
        try:
            # 超时必须小于租约；崩溃后的 pending/sending 都可接管。
            await asyncio.wait_for(
                sender(claim["value"]["payload"]), 5
            )
        except asyncio.CancelledError:
            raise  # 未确认结果，租约到期后重试，可能外部重复。
        except Exception as exc:
            self.settle(claim, exc)
            return False
        return self.settle(claim)
