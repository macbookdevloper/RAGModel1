import asyncio
import re

from qdrant_client import models

import config
from retriever import retrieve_async
from vector_store import DEFAULT_COLLECTION, get_client

CONTEXT_WORDS = 40
CODE_INPUT_RE = re.compile(r"^\s*([A-Za-z]{3})\s*[-_ ]?\s*(\d{4})\s*$")
SUB_RULE_INPUT_RE = re.compile(r"^(?:\d{1,2})?\s*\(?([a-m])\)?$")
INDENT_INPUT_RE = re.compile(r"\b(first|second|third)\b")
CODE_GAP = r"(?:\s|\*|<br>)*"
HTML_TAG_RE = re.compile(r"</?[a-z]+>")


def match(key, value):
    return models.FieldCondition(key=key, match=models.MatchValue(value=value))


def domain_filter(domain, *conditions):
    return models.Filter(must=[match("domain", domain), *conditions])


def scroll_all(query_filter):
    client = get_client()
    points, offset = [], None
    while True:
        batch, offset = client.scroll(DEFAULT_COLLECTION, scroll_filter=query_filter, limit=256,
                                      offset=offset, with_payload=True, with_vectors=False)
        points.extend(batch)
        if offset is None:
            break
    payloads = [p.payload for p in points]
    return sorted(payloads, key=lambda p: (p.get("page_number") or 0, p.get("chunk_index") or 0))


async def scroll_domain(domain, *conditions):
    return await asyncio.to_thread(scroll_all, domain_filter(domain, *conditions))


def preview(text, words=CONTEXT_WORDS):
    parts = text.split()
    return " ".join(parts[:words]) + (" …" if len(parts) > words else "")


async def search(domain, query, top_k=config.TOOL_TOP_K):
    chunks = await retrieve_async(query, top_k, query_filter=domain_filter(domain))
    return [
        {
            "source": c["source"],
            "page": c["page_number"],
            "heading": c["heading"],
            "subheading": c["subheading"],
            "score": round(c["score"], 4),
            "text": c["text"],
        }
        for c in chunks
    ]


def normalize_sub_rule(rule_number, value):
    text = str(value).strip().lower()
    indent = INDENT_INPUT_RE.search(text)
    if indent:
        return f"{rule_number}({indent.group(1)} indent)"
    letter = SUB_RULE_INPUT_RE.match(text)
    if letter:
        return f"{rule_number}({letter.group(1)})"
    return str(value).strip()


def rule_title(payload):
    return HTML_TAG_RE.sub("", payload.get("subheading") or preview(payload["text"], 15)).strip()


async def list_rules(domain):
    payloads = await scroll_domain(domain, models.FieldCondition(key="rule_number", range=models.Range(gte=0)))
    rules = {}
    for payload in payloads:
        key = (payload["rule_number"], payload.get("sub_rule"))
        if key not in rules:
            rules[key] = {
                "rule_number": payload["rule_number"],
                "sub_rule": payload.get("sub_rule"),
                "title": rule_title(payload),
                "source": payload["source"],
                "page": payload["page_number"],
                "page_end": payload["page_number"],
                "order": len(rules),
            }
        rules[key]["page_end"] = payload["page_number"]
    ordered = sorted(rules.values(), key=lambda r: (r["rule_number"], r["order"]))
    return [{k: v for k, v in rule.items() if k != "order"} for rule in ordered]


async def get_rule(domain, rule_number, sub_rule=None):
    rule_number = int(rule_number)
    conditions = [match("rule_number", rule_number)]
    wanted = normalize_sub_rule(rule_number, sub_rule) if sub_rule else None
    if wanted:
        conditions.append(match("sub_rule", wanted))
    payloads = await scroll_domain(domain, *conditions)
    if not payloads:
        return {"found": False, "rule_number": rule_number, "sub_rule": wanted,
                "message": f"No {domain.upper()} rule {wanted or rule_number} in the documents."}
    return {
        "found": True,
        "rule_number": rule_number,
        "sub_rule": wanted,
        "title": rule_title(payloads[0]),
        "source": payloads[0]["source"],
        "page": payloads[0]["page_number"],
        "page_end": payloads[-1]["page_number"],
        "passages": [
            {"sub_rule": p.get("sub_rule"), "source": p["source"], "page": p["page_number"],
             "subheading": p.get("subheading"), "text": p["text"]}
            for p in payloads
        ],
    }


def normalize_code(code):
    found = CODE_INPUT_RE.match(str(code))
    return f"{found.group(1).upper()} {found.group(2)}" if found else None


def code_context(text, code, domain):
    prefixes = "|".join(config.CODE_TYPES[domain])
    any_code = re.compile(rf"\b(?:{prefixes}){CODE_GAP}\d{{4}}\b")
    prefix, number = code.split()
    here = re.search(rf"\b{prefix}{CODE_GAP}{number}\b", text)
    if not here:
        return preview(text)
    following = any_code.search(text, here.end())
    end = following.start() if following else len(text)
    return preview(text[here.start() : end])


def code_entry(payload, code, domain):
    return {"code": code, "source": payload["source"], "page": payload["page_number"],
            "heading": payload.get("heading"), "context": code_context(payload["text"], code, domain)}


def bad_code_type(domain, code_type):
    return {"found": False, "message": f"Unknown code type {code_type!r} for {domain}; "
                                       f"use one of {', '.join(config.CODE_TYPES[domain])}."}


async def lookup_code(domain, code):
    normalized = normalize_code(code)
    if not normalized:
        return {"found": False, "code": code, "message": f"{code!r} is not a code like 'MDA 0315' or 'IVR 0301'."}
    if normalized.split()[0] not in config.CODE_TYPES[domain]:
        return bad_code_type(domain, normalized.split()[0]) | {"code": normalized}
    payloads = await scroll_domain(domain, match("codes", normalized))
    matches = []
    for payload in payloads:
        entry = code_entry(payload, normalized, domain)
        if all((m["page"], m["context"]) != (entry["page"], entry["context"]) for m in matches):
            matches.append(entry)
    return {"found": bool(matches), "code": normalized, "matches": matches}


async def list_codes(domain, code_type=None):
    code_type = code_type.strip().upper() if code_type else None
    if code_type and code_type not in config.CODE_TYPES[domain]:
        return bad_code_type(domain, code_type)
    conditions = [match("code_types", code_type)] if code_type else []
    first_seen = {}
    for payload in await scroll_domain(domain, *conditions):
        for code in payload.get("codes", []):
            if code not in first_seen and (not code_type or code.startswith(code_type)):
                first_seen[code] = code_entry(payload, code, domain)
    codes = [first_seen[code] for code in sorted(first_seen)]
    return {"found": bool(codes), "code_type": code_type, "count": len(codes), "codes": codes}


def tool(name, description, properties=None, required=()):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties or {}, "required": list(required)},
        },
    }


TOP_K = {"type": "integer", "description": "How many passages to return.", "default": config.TOOL_TOP_K,
         "minimum": 1, "maximum": 20}


def rule_tools(domain, document, rule_range, sub_rule_hint=None):
    return [
        tool(f"{domain}_list_rules",
             f"List every classification rule of {document} in order ({rule_range}), with title, source and pages."),
        tool(f"{domain}_get_rule",
             f"Get the full text of one classification rule of {document}, with source and pages.",
             {"rule_number": {"type": "integer", "description": f"Rule number ({rule_range})."},
              **({"sub_rule": {"type": "string", "description": sub_rule_hint}} if sub_rule_hint else {})},
             required=["rule_number"]),
        tool(f"{domain}_search",
             f"Semantic search in {document} only. Use for questions that are not about one specific rule.",
             {"query": {"type": "string", "description": "What to look for."}, "top_k": TOP_K},
             required=["query"]),
    ]


def code_tools(domain, document):
    code_types = list(config.CODE_TYPES[domain])
    example = f"{code_types[0]} 0101"
    return [
        tool(f"{domain}_lookup_code",
             f"Look up one notified body code in {document} by exact code, e.g. '{example}'. "
             "Input like 'mda0315' is normalized.",
             {"code": {"type": "string", "description": f"The code, e.g. '{example}'."}},
             required=["code"]),
        tool(f"{domain}_list_codes",
             f"List the notified body codes mentioned in {document}, optionally of one type.",
             {"code_type": {"type": "string", "enum": code_types, "description": "Only codes of this type."}}),
        tool(f"{domain}_search_codes",
             f"Semantic search in {document} only, e.g. to find which code fits a device.",
             {"query": {"type": "string", "description": "Device or topic to find codes for."}, "top_k": TOP_K},
             required=["query"]),
    ]
