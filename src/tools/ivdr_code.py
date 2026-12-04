from fastmcp import FastMCP

import config
from tools import common

DOMAIN = "ivdr_code"
mcp = FastMCP("IVDR code")


@mcp.tool(name="ivdr_code_lookup_code")
async def lookup_code(code: str) -> dict:
    return await common.lookup_code(DOMAIN, code)


@mcp.tool(name="ivdr_code_list_codes")
async def list_codes(code_type: str | None = None) -> dict:
    return await common.list_codes(DOMAIN, code_type)


@mcp.tool(name="ivdr_code_search_codes")
async def search_codes(query: str, top_k: int = config.TOOL_TOP_K) -> list[dict]:
    return await common.search(DOMAIN, query, top_k)

