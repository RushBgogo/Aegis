import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import httpx

from artex.ecosystem import (
    HttpTool,
    MCPBridge,
    ScriptTool,
    ToolCatalog,
)
from runtime import ToolCall


SCHEMA = {
    "type": "object",
    "properties": {"value": {"type": "integer"}},
    "required": ["value"],
    "additionalProperties": False,
}


class EcosystemTests(unittest.IsolatedAsyncioTestCase):
    async def test_skill_cannot_grant_unbound_permission(self):
        catalog = ToolCatalog()

        async def handler(args):
            return args

        catalog.register(
            "double",
            "test",
            SCHEMA,
            handler,
            ["worker"],
            deferred=True,
        )

        with tempfile.TemporaryDirectory(dir=".") as folder:
            skill = Path(folder) / "arithmetic"
            skill.mkdir()
            (skill / "tools.json").write_text(
                '{"tools":["double"]}', encoding="utf-8"
            )
            (skill / "SKILL.md").write_text(
                "Use double.", encoding="utf-8"
            )

            with self.assertRaises(PermissionError):
                catalog.load_skill(
                    "planner", folder, "arithmetic"
                )
            catalog.load_skill("worker", folder, "arithmetic")
            registry = catalog.runtime_registry("worker")
            catalog.entries["double"]["agents"].clear()
            result = await registry.execute(
                ToolCall("a", "double", {"value": 2}),
                lambda *args, **kwargs: None,
            )
            self.assertTrue(result.is_error)

    async def test_script_and_timeout_cleanup(self):
        with tempfile.TemporaryDirectory(dir=".") as folder:
            root = Path(folder)
            (root / "ok.py").write_text(
                "import json,sys; "
                "print(json.dumps(json.load(sys.stdin)))",
                encoding="utf-8",
            )
            self.assertEqual(
                await ScriptTool("ok.py", root)({"value": 3}),
                {"value": 3},
            )

            (root / "slow.py").write_text(
                "import time; time.sleep(10)",
                encoding="utf-8",
            )
            with self.assertRaises(TimeoutError):
                await ScriptTool(
                    "slow.py", root, timeout=0.05
                )({})

    async def test_http_redirect_is_rejected(self):
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(
                    302,
                    headers={
                        "location": "https://other.test/"
                    },
                )
            )
        ) as client:
            with self.assertRaises(PermissionError):
                await HttpTool(
                    client,
                    "https://local.test/tool",
                    {"local.test"},
                )({})

    async def test_mcp_adapter_reuses_registry(self):
        catalog = ToolCatalog()

        class FakeSession:
            async def list_tools(self):
                return SimpleNamespace(
                    tools=[
                        SimpleNamespace(
                            name="double",
                            description="x",
                            inputSchema=SCHEMA,
                        )
                    ]
                )

            async def call_tool(self, name, arguments):
                self.arguments = arguments
                part = SimpleNamespace(
                    model_dump=lambda **kwargs: {
                        "type": "text",
                        "text": "42",
                    }
                )
                return SimpleNamespace(
                    isError=False, content=[part]
                )

        bridge = MCPBridge("local", catalog, ["worker"])
        bridge.session = FakeSession()
        await bridge.discover()
        name = "mcp__local__double"
        catalog.unlocked["worker"] = {name}
        result = await catalog.runtime_registry(
            "worker"
        ).execute(
            ToolCall("mcp-1", name, {"value": 21}),
            lambda *args, **kwargs: None,
        )
        self.assertEqual(
            result.content["content"][0]["text"], "42"
        )
