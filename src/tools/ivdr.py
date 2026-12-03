import config
from tools import common

DOMAIN = "ivdr"


async def list_rules():
    return await common.list_rules(DOMAIN)


async def get_rule(rule_number, sub_rule=None):
    return await common.get_rule(DOMAIN, rule_number, sub_rule)


async def search(query, top_k=config.TOOL_TOP_K):
    return await common.search(DOMAIN, query, top_k)


TOOLS = common.rule_tools(DOMAIN, "IVDR 2017/746 (MDCG 2020-16)", "Rules 1-7",
                          "Optional sub-rule, e.g. '3(f)' or 'f'; for Rule 1 an indent: 'first', 'second' or 'third'.")
FUNCTIONS = {"ivdr_list_rules": list_rules, "ivdr_get_rule": get_rule, "ivdr_search": search}
