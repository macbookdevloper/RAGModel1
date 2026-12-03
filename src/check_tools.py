import asyncio
import json

from tools import FUNCTIONS, TOOLS

CALLS = [
    ("mdr_list_rules", {}),
    ("mdr_get_rule", {"rule_number": 11}),
    ("mdr_search", {"query": "software intended to monitor physiological processes", "top_k": 2}),
    ("ivdr_list_rules", {}),
    ("ivdr_get_rule", {"rule_number": 3, "sub_rule": "3(f)"}),
    ("ivdr_search", {"query": "self-testing devices", "top_k": 2}),
    ("mdr_code_lookup_code", {"code": "mda0315"}),
    ("mdr_code_list_codes", {"code_type": "MDN"}),
    ("mdr_code_search_codes", {"query": "stand-alone software", "top_k": 2}),
    ("ivdr_code_lookup_code", {"code": "IVR 0301"}),
    ("ivdr_code_list_codes", {"code_type": "IVP"}),
    ("ivdr_code_search_codes", {"query": "HIV viral load test", "top_k": 2}),
]


def shorten(value, limit=160):
    if isinstance(value, str):
        return value if len(value) <= limit else value[:limit] + "…"
    if isinstance(value, list):
        return [shorten(v, limit) for v in value[:4]] + ([f"... {len(value) - 4} more"] if len(value) > 4 else [])
    if isinstance(value, dict):
        return {k: shorten(v, limit) for k, v in value.items()}
    return value


async def main():
    print(f"{len(TOOLS)} tool definitions: {', '.join(t['function']['name'] for t in TOOLS)}\n")
    for name, arguments in CALLS:
        result = await FUNCTIONS[name](**arguments)
        print(f"===== {name}({arguments})")
        print(json.dumps(shorten(result), ensure_ascii=False, indent=2, default=str), "\n")


if __name__ == "__main__":
    asyncio.run(main())
