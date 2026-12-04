from fastmcp import FastMCP

import config
from tools import common

DOMAIN = "mdr"
mcp = FastMCP("MDR")

@mcp.tool(name="mdr_list_rules")
async def list_rules():
    return await common.list_rules(DOMAIN)

@mcp.tool(name="mdr_get_rule")
async def get_rule(rule_number, sub_rule=None):
    return await common.get_rule(DOMAIN, rule_number, sub_rule)

@mcp.tool(name="mdr_search")
async def search(query, top_k=config.TOOL_TOP_K):
    return await common.search(DOMAIN, query, top_k)

