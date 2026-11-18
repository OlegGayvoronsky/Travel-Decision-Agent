import asyncio, json
from pathlib import Path
from mcp import ClientSession

try:
    from mcp.client.streamable_http import streamable_http_client as http_client
except ImportError:
    from mcp.client.streamable_http import streamablehttp_client as http_client

from travel_decision.config import settings

OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "mcp_samples"

async def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    async with http_client(settings.mcp_url) as streams:
        read, write = streams[:2]
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = (await session.list_tools()).tools

            for t in tools:
                print(t.name, "-", t.description)

            data = [t.model_dump(mode="json") for t in tools]
            path = OUT_DIR / "tools.json"
            path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"saved {len(tools)} tools to {path}")

asyncio.run(main())