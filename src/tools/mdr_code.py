from fastmcp import FastMCP

import config
from tools import common

DOMAIN = "mdr_code"
mcp = FastMCP("MDR code")

@mcp.tool(name="mdr_code_lookup_code")
async def lookup_code(code):
    return await common.lookup_code(DOMAIN, code)

@mcp.tool(name="mdr_code_list_codes")
async def list_codes(code_type=None):
    return await common.list_codes(DOMAIN, code_type)

@mcp.tool(name="mdr_code_search_codes")
async def search_codes(query, top_k=config.TOOL_TOP_K):
    return await common.search(DOMAIN, query, top_k)

