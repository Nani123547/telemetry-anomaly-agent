import sys
from pathlib import Path

import anyio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


def test_real_stdio_client_discovers_and_calls_tools():
    async def check():
        parameters = StdioServerParameters(
            command=sys.executable,
            args=["-m", "telemetry.mcp_server"],
            cwd=str(Path(__file__).resolve().parents[1]),
        )
        with anyio.fail_after(30):
            async with stdio_client(parameters) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    tools = await session.list_tools()
                    assert len(tools.tools) == 4
                    result = await session.call_tool(
                        "query_data", {"cycle": "cycle-001", "limit": 2},
                    )
                    assert not result.isError
                    assert result.structuredContent["returned_readings"] == 2

    anyio.run(check)
