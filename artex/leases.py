"""专用多实例执行路径：租约 epoch 与业务结果在同一事务核对并提交。"""
import asyncio
import json
import time
from contextlib import AsyncExitStack
from copy import deepcopy
from uuid import NAMESPACE_URL, uuid4, uuid5

from sqlalchemy import select, update

from artex.db import edges, events, nodes, records, tasks
from artex.worker import DEFAULT_FIXTURES, FixtureModel, ObserveInput
from runtime import AgentRuntime, ToolRegistry, ToolSpec


class StaleLease(RuntimeError):
    """租约已过期、被接管或任务已经停止。"""


class LeaseStore:
    """epoch 是 fencing token；检查与业务写入必须在同一个事务。"""

    def __init__(self, repo, clock=time.time):
        self.repo = repo
        self.clock = clock

    def _key(self, task_id, intent_id):
        return (
            records.c.task_id == task_id,
            records.c.namespace == "execution_lease",
            records.c.key == intent_id,
        )

    def acquire(self, task_id, intent_id, owner, seconds=30):
        if seconds <= 0 or not owner:
            raise ValueError("无效的租约参数")

        with self.repo.write() as conn:
            task = self.repo._task(conn, task_id, write=True)
            if (
                task["status"] != "running"
                or (
                    task["deadline"] is not None
                    and task["deadline"] <= self.clock()
                )
            ):
                return None

            intent = conn.execute(
                select(nodes)
                .where(
                    nodes.c.id == intent_id,
                    nodes.c.task_id == task_id,
                    nodes.c.kind == "intent",
                )
                .with_for_update()
            ).mappings().first()
            if (
                not intent
                or intent["state"] not in {"open", "running"}
            ):
                return None

            current = conn.execute(
                select(records).where(
                    *self._key(task_id, intent_id)
                )
            ).mappings().first()
            if (
                current
                and current["value"]["state"] == "running"
                and current["value"]["expires"] > self.clock()
            ):
                return None

            epoch = (
                current["value"]["epoch"] + 1
                if current
                else 1
            )
            lease = {
                "owner": owner,
                "epoch": epoch,
                "expires": self.clock() + seconds,
                "state": "running",
            }
            if current:
                conn.execute(
                    update(records)
                    .where(*self._key(task_id, intent_id))
                    .values(
                        value=lease,
                        version=current["version"] + 1,
                    )
                )
            else:
                conn.execute(
                    records.insert().values(
                        task_id=task_id,
                        namespace="execution_lease",
                        key=intent_id,
                        value=lease,
                        version=1,
                    )
                )
            conn.execute(
                update(nodes)
                .where(nodes.c.id == intent_id)
                .values(
                    state="running",
                    payload={
                        **intent["payload"],
                        "owner": owner,
                        "epoch": epoch,
                    },
                    version=nodes.c.version + 1,
                )
            )
            return {
                "task_id": task_id,
                "intent_id": intent_id,
                **lease,
            }

    def _current(self, conn, token):
        task = self.repo._task(
            conn, token["task_id"], write=True
        )
        row = conn.execute(
            select(records).where(
                *self._key(
                    token["task_id"], token["intent_id"]
                )
            )
        ).mappings().first()
        value = row["value"] if row else {}
        intent = conn.execute(
            select(nodes).where(
                nodes.c.id == token["intent_id"],
                nodes.c.task_id == token["task_id"],
            )
        ).mappings().first()

        if (
            task["status"] != "running"
            or (
                task["deadline"] is not None
                and task["deadline"] <= self.clock()
            )
            or not intent
            or intent["state"] != "running"
            or intent["payload"].get("epoch") != token["epoch"]
            or intent["payload"].get("owner") != token["owner"]
            or value.get("state") != "running"
            or value.get("owner") != token["owner"]
            or value.get("epoch") != token["epoch"]
            or value.get("expires", 0) <= self.clock()
        ):
            raise StaleLease("执行租约失效，拒绝写回")
        return row

    def renew(self, token, seconds=30):
        if seconds <= 0:
            raise ValueError("无效租约时长")
        with self.repo.write() as conn:
            row = self._current(conn, token)
            value = {
                **row["value"],
                "expires": self.clock() + seconds,
            }
            conn.execute(
                update(records)
                .where(
                    *self._key(
                        token["task_id"], token["intent_id"]
                    )
                )
                .values(
                    value=value,
                    version=row["version"] + 1,
                )
            )

    def commit(self, token, observation, trace=None):
        task_id = token["task_id"]
        intent_id = token["intent_id"]
        with self.repo.write() as conn:
            lease = self._current(conn, token)
            task = self.repo._task(conn, task_id)
            intent = conn.execute(
                select(nodes).where(
                    nodes.c.id == intent_id,
                    nodes.c.task_id == task_id,
                )
            ).mappings().one()
            if (
                observation["target"] not in task["scope"]
                or observation["target"]
                != intent["payload"]["target"]
            ):
                raise ValueError(
                    "结果目标越过任务或意图范围"
                )

            evidence_id = "leased-evidence-" + intent_id
            fact_id = uuid5(
                NAMESPACE_URL,
                task_id + ":" + intent_id + ":fact",
            ).hex
            call_id = next(
                (
                    item.call_id
                    for item in reversed(trace or [])
                    if item.kind == "tool_finished"
                    and item.data.get("name") == "observe"
                ),
                None,
            )
            evidence = {
                **deepcopy(observation),
                "task_id": task_id,
                "intent_id": intent_id,
                "call_id": call_id,
                "epoch": token["epoch"],
            }
            conn.execute(
                records.insert().values(
                    task_id=task_id,
                    namespace="evidence",
                    key=evidence_id,
                    value=evidence,
                    version=1,
                )
            )
            conn.execute(
                nodes.insert().values(
                    id=fact_id,
                    task_id=task_id,
                    kind="fact",
                    text=f"Observed {observation['target']}",
                    state="confirmed",
                    priority=0,
                    dedup_key="leased-fact:" + intent_id,
                    payload={
                        "intent_id": intent_id,
                        "evidence_id": evidence_id,
                        "call_id": call_id,
                        "observation": observation,
                        "epoch": token["epoch"],
                    },
                    version=1,
                    created_at=self.clock(),
                )
            )
            conn.execute(
                edges.insert().values(
                    id=uuid4().hex,
                    task_id=task_id,
                    source_id=intent_id,
                    target_id=fact_id,
                    relation="yields",
                )
            )
            if observation.get("issue"):
                finding_id = uuid5(
                    NAMESPACE_URL,
                    task_id + ":" + intent_id + ":finding",
                ).hex
                conn.execute(
                    nodes.insert().values(
                        id=finding_id,
                        task_id=task_id,
                        kind="finding",
                        text="Fixture verified issue",
                        state="confirmed",
                        priority=0,
                        dedup_key="leased-finding:" + intent_id,
                        payload={
                            "intent_id": intent_id,
                            "evidence_id": evidence_id,
                            "finding_record_id": (
                                "finding-" + intent_id
                            ),
                        },
                        version=1,
                        created_at=self.clock(),
                    )
                )
                conn.execute(
                    edges.insert().values(
                        id=uuid4().hex,
                        task_id=task_id,
                        source_id=fact_id,
                        target_id=finding_id,
                        relation="proves",
                    )
                )

            for item in trace or []:
                conn.execute(
                    events.insert().values(
                        task_id=task_id,
                        kind=item.kind,
                        data={
                            "intent_id": intent_id,
                            "epoch": token["epoch"],
                            **item.data,
                        },
                        call_id=item.call_id,
                        created_at=self.clock(),
                    )
                )
            conn.execute(
                update(nodes)
                .where(nodes.c.id == intent_id)
                .values(
                    state="done",
                    version=nodes.c.version + 1,
                )
            )
            conn.execute(
                update(records)
                .where(*self._key(task_id, intent_id))
                .values(
                    value={
                        **lease["value"],
                        "state": "done",
                        "fact_id": fact_id,
                    },
                    version=lease["version"] + 1,
                )
            )
        return fact_id


class LeasedWorker:
    """LeaseStore + Runtime；心跳失败会停止本轮，不提交陈旧结果。"""

    def __init__(
        self,
        repo,
        owner,
        model_factory=FixtureModel,
        clock=time.time,
    ):
        self.repo = repo
        self.owner = owner
        self.model_factory = model_factory
        self.leases = LeaseStore(repo, clock)

    async def execute(self, task_id, intent_id):
        token = self.leases.acquire(
            task_id, intent_id, self.owner, seconds=30
        )
        if token is None:
            return False

        target = self.repo.get_node(
            task_id, intent_id
        )["payload"]["target"]
        observed, trace = [], []

        async def observe(arguments):
            if (
                arguments.target != target
                or target
                not in self.repo.get_task(task_id)["scope"]
            ):
                raise ValueError(
                    "目标不在意图和任务范围"
                )
            if target not in DEFAULT_FIXTURES:
                raise ValueError("fixture missing; no network fallback")
            value = {
                "target": target,
                **deepcopy(DEFAULT_FIXTURES[target]),
            }
            observed.append(value)
            return value

        registry = ToolRegistry()
        registry.register(
            ToolSpec(
                "observe",
                "读取本地实验响应",
                ObserveInput,
                observe,
            )
        )

        async def heartbeat():
            while True:
                await asyncio.sleep(5)
                self.leases.renew(token, 30)

        async with AsyncExitStack() as stack:
            model = self.model_factory()
            if hasattr(model, "__aenter__"):
                model = await stack.enter_async_context(model)

            # heartbeat 出错会取消模型循环；结束也必须清理心跳。
            async with asyncio.TaskGroup() as group:
                renewal = group.create_task(heartbeat())
                try:
                    result = await AgentRuntime(
                        model, registry
                    ).run(
                        json.dumps(
                            {
                                "target": target,
                                "intent_id": intent_id,
                                "task_id": task_id,
                            }
                        ),
                        events=trace,
                    )
                    if result.reason != "completed" or not observed:
                        raise RuntimeError(
                            "没有可提交的实际观察结果"
                        )
                    self.leases.commit(
                        token, observed[-1], trace
                    )
                finally:
                    renewal.cancel()
        return True
