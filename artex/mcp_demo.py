"""真实 stdio MCP 演示：连接本地 server，调用一个工具后关闭。"""
import asyncio
import sys
from pathlib import Path

from artex.ecosystem import MCPBridge, ToolCatalog
from runtime import ToolCall


async def main():
    root = Path(__file__).resolve().parents[1]
    catalog = ToolCatalog()
    bridge = MCPBridge("local", catalog, ["worker"])
    try:
        await bridge.connect(
            sys.executable,
            [str(root / "tools/mcp_server.py")],
        )
        name = "mcp__local__double"
        # 本地演示显式解锁；生产由 Skill 解锁并接受绑定校验。
        catalog.unlocked["worker"] = {name}
        result = await catalog.runtime_registry(
            "worker"
        ).execute(
            ToolCall("mcp-demo-1", name, {"value": 21}),
            lambda *args, **kwargs: None,
        )
        print(result.content)
        assert not result.is_error
    finally:
        await bridge.close()


if __name__ == "__main__":
    asyncio.run(main())
