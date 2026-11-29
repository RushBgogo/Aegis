"""Day 16 Skill 与脚本工具演示：先解锁，再执行。"""
import argparse
import asyncio
from pathlib import Path

from artex.ecosystem import ScriptTool, ToolCatalog
from runtime import AgentRuntime, ModelReply, ToolCall


class DemoModel:
    async def complete(self, messages, tools):
        if messages[-1].role == "tool":
            return ModelReply(text=str(messages[-1].result.content))
        return ModelReply(
            tool_calls=(
                ToolCall("script-1", "double", {"value": 21}),
            )
        )


def build_parser():
    return argparse.ArgumentParser(
        description="Aegis Day16 Skill/脚本工具演示"
    )


async def main():
    build_parser().parse_args()
    root = Path(__file__).resolve().parents[1]
    catalog = ToolCatalog()
    schema = {
        "type": "object",
        "properties": {"value": {"type": "integer"}},
        "required": ["value"],
        "additionalProperties": False,
    }
    catalog.register(
        "double",
        "整数乘二",
        schema,
        ScriptTool("tools/double.py", root),
        ["worker"],
        deferred=True,
    )

    print("解锁前:", catalog.runtime_registry("worker").describe())
    instruction = catalog.load_skill(
        "worker", root / "skills", "arithmetic"
    )
    print(instruction)

    result = await AgentRuntime(
        DemoModel(), catalog.runtime_registry("worker")
    ).run("21 乘二")
    print(result.reason, result.text)
    assert result.reason == "completed"
    assert result.messages[2].result.content == {"value": 42}


if __name__ == "__main__":
    asyncio.run(main())
