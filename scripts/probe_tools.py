import asyncio, json, time
from pathlib import Path
from mcp import ClientSession

try:
    from mcp.client.streamable_http import streamable_http_client as http_client
except ImportError:
    from mcp.client.streamable_http import streamablehttp_client as http_client

from travel_decision.config import settings

OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "mcp_samples"
ARGS_PATH = OUT_DIR / "args.json"
TIMEOUT = 60 


async def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    args_map = json.loads(ARGS_PATH.read_text(encoding="utf-8")) if ARGS_PATH.exists() else {}
    template = {}
    report = []

    async with http_client(settings.mcp_url) as streams:
        read, write = streams[:2]
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = (await session.list_tools()).tools

            for t in tools:
                schema = t.model_dump(mode="json")["input_schema"] or {}
                required = schema.get("required", [])
                props = schema.get("properties", {})

                template[t.name] = args_map.get(t.name, {k: None for k in required})

                if t.name in args_map:
                    args = args_map[t.name]
                elif not required:
                    args = {}
                else:
                    report.append((t.name, "SKIPPED", f"нужны аргументы: {required}", 0))
                    continue

                start = time.time()
                try:
                    res = await asyncio.wait_for(session.call_tool(t.name, args), TIMEOUT)
                    out = res.model_dump(mode="json")
                    status = "ERROR" if res.isError else "OK"
                    note = ""
                except Exception as e:
                    out = {"exception": repr(e)}
                    status, note = "EXCEPTION", repr(e)[:80]
                elapsed = time.time() - start

                (OUT_DIR / f"{t.name}.json").write_text(
                    json.dumps({"args": args, "result": out}, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                report.append((t.name, status, note, elapsed))

    if not ARGS_PATH.exists():
        ARGS_PATH.write_text(json.dumps(template, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"создан шаблон аргументов: {ARGS_PATH}\n")

    for name, status, note, elapsed in report:
        print(f"{status:10} {name:35} {elapsed:5.1f}s  {note}")


asyncio.run(main())