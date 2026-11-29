"""工具发现与执行分开，Skill 仅解锁已绑定工具，脚本与 MCP 有关闭边界。"""
import asyncio
import json
import sys
from contextlib import AsyncExitStack
from pathlib import Path

import httpx
from pydantic import create_model

from runtime import ToolInput, ToolRegistry, ToolSpec


def input_model(name, schema):
    """教学版只接收 required 的标量对象；复杂 schema 显式拒绝。"""
    if schema.get("type") != "object":
        raise ValueError("tool schema 必须是 object")
    properties = schema.get("properties", {})
    if set(schema.get("required", [])) != set(properties):
        raise ValueError("本课要求全部字段 required")

    mapping = {
        "string": str,
        "integer": int,
        "number": float,
        "boolean": bool,
    }
    fields = {}
    for key, spec in properties.items():
        if set(spec) - {"type", "description", "title"}:
            raise ValueError(f"暂不支持的 schema 字段：{key}")
        if spec.get("type") not in mapping:
            raise ValueError(f"暂不支持的 schema 类型：{key}")
        fields[key] = (mapping[spec["type"]], ...)
    return create_model(name + "Input", __base__=ToolInput, **fields)


class ToolCatalog:
    """维护绑定关系与 Skill 解锁集合，不把“可见”当成“有权限”。"""

    def __init__(self):
        self.entries = {}
        self.unlocked = {}

    def register(
        self,
        name,
        description,
        schema,
        handler,
        agents,
        *,
        deferred=False,
    ):
        if name in self.entries:
            raise ValueError("工具名重复")
        self.entries[name] = {
            "description": description,
            "input": input_model(name, schema),
            "handler": handler,
            "agents": set(agents),
            "deferred": deferred,
        }

    def allowed(self, agent, name):
        entry = self.entries.get(name)
        return bool(
            entry
            and agent in entry["agents"]
            and (
                not entry["deferred"]
                or name in self.unlocked.get(agent, set())
            )
        )

    def load_skill(self, agent, root, skill_name):
        root = Path(root).resolve()
        folder = (root / skill_name).resolve()
        if not folder.is_relative_to(root) or folder == root:
            raise ValueError("Skill 路径越界")

        spec = json.loads(
            (folder / "tools.json").read_text(encoding="utf-8")
        )
        names = spec["tools"]
        if any(
            name not in self.entries
            or agent not in self.entries[name]["agents"]
            for name in names
        ):
            raise PermissionError("Skill 含未绑定工具，不能解锁")

        instruction = (folder / "SKILL.md").read_text(
            encoding="utf-8"
        )
        self.unlocked.setdefault(agent, set()).update(names)
        return instruction

    def runtime_registry(self, agent):
        registry = ToolRegistry()
        for name, entry in self.entries.items():
            if not self.allowed(agent, name):
                continue

            async def invoke(arguments, tool_name=name):
                # 注册表建好后也再检查，避免旧会话保留被撤销的工具。
                if not self.allowed(agent, tool_name):
                    raise PermissionError("工具执行权限已撤销")
                return await self.entries[tool_name]["handler"](
                    arguments.model_dump()
                )

            registry.register(
                ToolSpec(
                    name,
                    entry["description"],
                    entry["input"],
                    invoke,
                )
            )
        return registry


class ScriptTool:
    """固定解释器执行受信任脚本；stdin JSON，超时 kill 并等待退出。"""

    def __init__(self, script, root, timeout=3.0, output_limit=65536):
        self.root = Path(root).resolve()
        self.script = (self.root / script).resolve()
        if (
            not self.script.is_relative_to(self.root)
            or not self.script.is_file()
        ):
            raise ValueError("脚本路径不合法")
        self.timeout = timeout
        self.output_limit = output_limit

    async def __call__(self, arguments):
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-B",
            str(self.script),
            cwd=str(self.root),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(
                process.communicate(
                    json.dumps(arguments).encode()
                ),
                self.timeout,
            )
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()

        if process.returncode:
            raise RuntimeError(
                f"脚本退出码 {process.returncode}，"
                f"stderr 长度 {len(stderr)}"
            )
        if len(stdout) > self.output_limit:
            raise ValueError("脚本输出过大")
        return json.loads(stdout)


class HttpTool:
    """固定允许主机；拒绝重定向，避免自动扩域。"""

    def __init__(self, client, url, allowed_hosts):
        self.client = client
        self.url = httpx.URL(url)
        if (
            self.url.scheme not in ("http", "https")
            or self.url.host not in allowed_hosts
        ):
            raise PermissionError("HTTP 工具目的地址不在允许列表")

    async def __call__(self, arguments):
        response = await self.client.post(
            self.url,
            json=arguments,
            follow_redirects=False,
            timeout=5,
        )
        if response.is_redirect:
            raise PermissionError("不自动跟随到其他主机")
        response.raise_for_status()
        return response.json()


class MCPBridge:
    """MCP SDK 管协议；这里只把 list_tools/call_tool 接到 ToolCatalog。"""

    def __init__(self, server_name, catalog, agents):
        self.server_name = server_name
        self.catalog = catalog
        self.agents = agents
        self.session = None
        self.stack = None

    async def connect(self, command, args):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        self.stack = AsyncExitStack()
        await self.stack.__aenter__()
        try:
            reader, writer = await self.stack.enter_async_context(
                stdio_client(
                    StdioServerParameters(
                        command=command, args=args
                    )
                )
            )
            self.session = await self.stack.enter_async_context(
                ClientSession(reader, writer)
            )
            await self.session.initialize()
            await self.discover()
            return self
        except BaseException:
            await self.close()
            raise

    async def discover(self):
        listing = await asyncio.wait_for(
            self.session.list_tools(), 5
        )
        for tool in listing.tools:
            async def invoke(arguments, remote_name=tool.name):
                reply = await asyncio.wait_for(
                    self.session.call_tool(
                        remote_name, arguments
                    ),
                    5,
                )
                if reply.isError:
                    raise RuntimeError("MCP 工具返回错误")
                return {
                    "content": [
                        part.model_dump(mode="json")
                        for part in reply.content
                    ]
                }

            self.catalog.register(
                f"mcp__{self.server_name}__{tool.name}",
                tool.description or tool.name,
                tool.inputSchema,
                invoke,
                self.agents,
                deferred=True,
            )

    async def close(self):
        if self.stack is not None:
            await self.stack.aclose()
            self.stack = None
        self.session = None
