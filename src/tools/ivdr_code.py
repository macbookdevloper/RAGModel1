import config
from tools import common

DOMAIN = "ivdr_code"


async def lookup_code(code):
    return await common.lookup_code(DOMAIN, code)


async def list_codes(code_type=None):
    return await common.list_codes(DOMAIN, code_type)


async def search_codes(query, top_k=config.TOOL_TOP_K):
    return await common.search(DOMAIN, query, top_k)


TOOLS = common.code_tools(DOMAIN, "the IVDR notified body codes guidance (MDCG 2021-14)")
FUNCTIONS = {"ivdr_code_lookup_code": lookup_code, "ivdr_code_list_codes": list_codes,
             "ivdr_code_search_codes": search_codes}
