"""End-to-end MCP client. The default demo needs no LLM, Qdrant or web API."""
import argparse
import asyncio
import json
import os
import sys
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parents[1]


@asynccontextmanager
async def connect():
    keys = ("QDRANT_URL", "HF_HOME", "HF_HUB_OFFLINE", "RAG_HYBRID", "NO_PROXY")
    config = StdioServerParameters(command=sys.executable, args=["-m", "analyst.mcp_server"],
                                   cwd=str(ROOT), env={k: os.environ[k] for k in keys if k in os.environ})
    async with stdio_client(config) as streams:
        async with ClientSession(*streams, read_timeout_seconds=timedelta(seconds=90)) as session:
            await session.initialize()
            yield session


async def demo(question):
    async with connect() as session:
        tools = await session.list_tools()
        catalog = await session.read_resource("analyst://skills/catalog")
        print("Tools:", ", ".join(t.name for t in tools.tools))
        print("Skills:", catalog.contents[0].text)
        if question:
            name, tool, args = "compare-reports", "compare_reports", {"question": question}
        else:
            name, tool, args = "brent-forecast", "forecast_brent", {"horizon": 3, "as_of": "2025-01-01"}
        prompt = await session.get_prompt(name)
        print(prompt.messages[0].content.text)
        result = await session.call_tool(tool, args)
        if result.isError:
            raise RuntimeError(result.content[0].text)
        data = result.structuredContent
        if question:
            data["items"] = [r["locator"] for r in data["items"]]
        print(json.dumps(data, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", help="Compare two reports using the configured Qdrant")
    asyncio.run(demo(parser.parse_args().compare))
