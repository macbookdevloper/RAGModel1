import config
from tools import common

DOMAIN = "mdr_code"


async def lookup_code(code):
    return await common.lookup_code(DOMAIN, code)


async def list_codes(code_type=None):
    return await common.list_codes(DOMAIN, code_type)


async def search_codes(query, top_k=config.TOOL_TOP_K):
    return await common.search(DOMAIN, query, top_k)


TOOLS = common.code_tools(DOMAIN, "the MDR notified body codes guidance (MDCG 2019-14)")
FUNCTIONS = {"mdr_code_lookup_code": lookup_code, "mdr_code_list_codes": list_codes,
             "mdr_code_search_codes": search_codes}
