import config
from tools import common

DOMAIN = "mdr"


async def list_rules():
    return await common.list_rules(DOMAIN)


async def get_rule(rule_number, sub_rule=None):
    return await common.get_rule(DOMAIN, rule_number, sub_rule)


async def search(query, top_k=config.TOOL_TOP_K):
    return await common.search(DOMAIN, query, top_k)


TOOLS = common.rule_tools(DOMAIN, "MDR 2017/745 (MDCG 2021-24)", "Rules 1-22")
FUNCTIONS = {"mdr_list_rules": list_rules, "mdr_get_rule": get_rule, "mdr_search": search}
