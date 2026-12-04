import json
from contextlib import AsyncExitStack

from fastmcp import Client

from llm_client import chat_with_tools 
from tools import ivdr, ivdr_code, mdr, mdr_code

MCP_SERVERS = {
    "mdr": mdr.mcp,
    "ivdr": ivdr.mcp,
    "mdr_code": mdr_code.mcp,
    "ivdr_code": ivdr_code.mcp,
}
MAX_STEPS = 6          
MAX_TOOL_CHARS = 8000

SYSTEM_PROMPT = """You are a retrieval agent for EU medical device regulations.
Your ONLY job is to call tools to collect the passages needed to answer the user's question.
Do NOT write the final answer yourself.

How to pick tools:
- Question about ALL rules / list of rules / "how many"  -> *_list_rules, then *_get_rule for the rules you need
- Question about one specific rule (e.g. "rule 8", "rule 5(a)") -> *_get_rule
- Question about one exact code (e.g. "MDA 0315")         -> *_lookup_code
- Question about all codes of a type                      -> *_list_codes
- Any other question                                      -> *_search or *_search_codes
- If the question covers several domains, call tools for each of them.

When you have everything you need, reply with just: DONE"""


def to_openai_tool(mcp_tool):
    return {
        "type": "function",
        "function": {
            "name": mcp_tool.name,
            "description": mcp_tool.description or "",
            "parameters": mcp_tool.inputSchema,
        },
    }


def read_result(result):
    data = getattr(result, "structured_content", None)
    if data is None:
        raw = "\n".join(c.text for c in result.content if getattr(c, "text", None))
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            data = raw
    if isinstance(data, dict) and set(data) == {"result"}:
        data = data["result"]
    return data


def make_chunk(source, page, text, heading=None, subheading=None, score=1.0):
    return {"source": source, "page_number": page, "heading": heading,
            "subheading": subheading, "text": text, "score": score}


def to_chunks(tool_name, data):
    if not data or isinstance(data, str):
        return []

    if isinstance(data, list):
        if "rule_number" in data[0]:
            lines = [f"Rule {r['sub_rule'] or r['rule_number']}: {r['title']} "
                     f"(pages {r['page']}-{r.get('page_end', r['page'])})" for r in data]
            return [make_chunk(data[0]["source"], data[0]["page"], "\n".join(lines),
                               heading=f"{tool_name}: all classification rules")]
        return [make_chunk(c["source"], c["page"], c["text"], c.get("heading"),
                           c.get("subheading"), c.get("score", 1.0))
                for c in data if "text" in c]

    if not data.get("found", True):
        return []

    if "passages" in data:
        heading = f"Rule {data['sub_rule'] or data['rule_number']}: {data['title']}"
        return [make_chunk(p["source"], p["page"], p["text"], heading, p.get("subheading"))
                for p in data["passages"]]

    if "matches" in data:
        return [make_chunk(m["source"], m["page"], f"{m['code']}: {m['context']}", m.get("heading"))
                for m in data["matches"]]

    if "codes" in data:
        first = data["codes"][0]
        lines = [f"{c['code']} (page {c['page']}): {c['context']}" for c in data["codes"]]
        return [make_chunk(first["source"], first["page"], "\n".join(lines),
                           heading=f"{tool_name}: {data['count']} codes")]

    return []


async def agent_chunks(question, domains):
    domains = [d for d in (domains or MCP_SERVERS) if d in MCP_SERVERS]
    if not domains:
        return []

    chunks, seen = [], set()

    async with AsyncExitStack() as stack:
        tools, owner = [], {} 
        for domain in domains:
            client = await stack.enter_async_context(Client(MCP_SERVERS[domain]))
            for t in await client.list_tools():
                tools.append(to_openai_tool(t))
                owner[t.name] = client

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]

        for step in range(MAX_STEPS):
            msg = await chat_with_tools(messages, tools)
            if not msg.tool_calls:
                break

            messages.append({
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [tc.model_dump() for tc in msg.tool_calls],
            })

            for tc in msg.tool_calls:
                name = tc.function.name
                print(f"Step {step + 1} tool call : {name}({tc.function.arguments})", flush=True)

                if name not in owner:
                    data = {"error": f"Unknown tool {name!r}."}
                else:
                    try:
                        args = json.loads(tc.function.arguments or "{}")
                        data = read_result(await owner[name].call_tool(name, args))
                    except Exception as e:
                        data = {"error": str(e)}

                for c in to_chunks(name, data):
                    key = (c["source"], c["page_number"], c["text"])
                    if key not in seen:
                        seen.add(key)
                        chunks.append(c)

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(data, ensure_ascii=False, default=str)[:MAX_TOOL_CHARS],
                })

    return chunks