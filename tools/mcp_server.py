from mcp.server.fastmcp import FastMCP

mcp = FastMCP("artex-local-learning")


@mcp.tool()
def double(value: int) -> int:
    """Return twice the supplied integer."""
    return value * 2


if __name__ == "__main__":
    mcp.run(transport="stdio")
