import asyncio
import re

from qdrant_client import models

import config
from retriever import retrieve_async
from vector_store import DEFAULT_COLLECTION, get_client

PREVIEW_WORDS = 40
CODE_INPUT_RE = re.compile(r"^\s*([A-Za-z]{3})\s*[-_ ]?\s*(\d{4})\s*$")
SUB_RULE_LETTER_RE = re.compile(r"^(?:\d{1,2})?\s*\(?([a-m])\)?$")
SUB_RULE_INDENT_RE = re.compile(r"\b(first|second|third)\b")
CODE_GAP = r"(?:\s|\*|<br>)*"
HTML_TAG_RE = re.compile(r"</?[a-z]+>")


def match(key, value):
    return models.FieldCondition(key=key, match=models.MatchValue(value=value))

def domain_filter(domain, *conditions):
    return models.Filter(must=[match("domain", domain), *conditions])


async def fetch_all(domain, *conditions):
    def _scroll():
        client = get_client()
        payloads, offset = [], None
        while True:
            batch, offset = client.scroll(
                DEFAULT_COLLECTION,
                scroll_filter=domain_filter(domain, *conditions),
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            payloads.extend(p.payload for p in batch)
            if offset is None:
                break
        return sorted(payloads, key=lambda p: (p.get("page_number") or 0, p.get("chunk_index") or 0))

    return await asyncio.to_thread(_scroll)


def preview(text, words=PREVIEW_WORDS):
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
    if indent := SUB_RULE_INDENT_RE.search(text):
        return f"{rule_number}({indent.group(1)} indent)"
    if letter := SUB_RULE_LETTER_RE.match(text):
        return f"{rule_number}({letter.group(1)})"
    return str(value).strip()


def rule_title(payload):
    return HTML_TAG_RE.sub("", payload.get("subheading") or preview(payload["text"], 15)).strip()


async def list_rules(domain):
    has_rule = models.FieldCondition(key="rule_number", range=models.Range(gte=0))
    rules = {}
    for p in await fetch_all(domain, has_rule):
        key = (p["rule_number"], p.get("sub_rule"))
        if key not in rules:
            rules[key] = {
                "rule_number": p["rule_number"],
                "sub_rule": p.get("sub_rule"),
                "title": rule_title(p),
                "source": p["source"],
                "page": p["page_number"],
            }
        rules[key]["page_end"] = p["page_number"]

    return sorted(rules.values(), key=lambda r: r["rule_number"])


async def get_rule(domain, rule_number, sub_rule=None):
    rule_number = int(rule_number)
    wanted = normalize_sub_rule(rule_number, sub_rule) if sub_rule else None

    conditions = [match("rule_number", rule_number)]
    if wanted:
        conditions.append(match("sub_rule", wanted))

    payloads = await fetch_all(domain, *conditions)
    if not payloads:
        return {
            "found": False,
            "rule_number": rule_number,
            "sub_rule": wanted,
            "message": f"No {domain.upper()} rule {wanted or rule_number} in the documents.",
        }

    first, last = payloads[0], payloads[-1]
    return {
        "found": True,
        "rule_number": rule_number,
        "sub_rule": wanted,
        "title": rule_title(first),
        "source": first["source"],
        "page": first["page_number"],
        "page_end": last["page_number"],
        "passages": [
            {
                "sub_rule": p.get("sub_rule"),
                "source": p["source"],
                "page": p["page_number"],
                "subheading": p.get("subheading"),
                "text": p["text"],
            }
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
    nxt = any_code.search(text, here.end())
    return preview(text[here.start() : nxt.start() if nxt else len(text)])


def code_entry(payload, code, domain):
    return {
        "code": code,
        "source": payload["source"],
        "page": payload["page_number"],
        "heading": payload.get("heading"),
        "context": code_context(payload["text"], code, domain),
    }


def bad_code_type(domain, code_type):
    valid = ", ".join(config.CODE_TYPES[domain])
    return {"found": False, "message": f"Unknown code type {code_type!r} for {domain}; use one of {valid}."}


async def lookup_code(domain, code):
    normalized = normalize_code(code)
    if not normalized:
        return {"found": False, "code": code, "message": f"{code!r} is not a code like 'MDA 0315' or 'IVR 0301'."}
    if normalized.split()[0] not in config.CODE_TYPES[domain]:
        return bad_code_type(domain, normalized.split()[0]) | {"code": normalized}

    matches, seen = [], set()
    for p in await fetch_all(domain, match("codes", normalized)):
        entry = code_entry(p, normalized, domain)
        key = (entry["page"], entry["context"])
        if key not in seen:
            seen.add(key)
            matches.append(entry)
    return {"found": bool(matches), "code": normalized, "matches": matches}


async def list_codes(domain, code_type=None):
    code_type = code_type.strip().upper() if code_type else None
    if code_type and code_type not in config.CODE_TYPES[domain]:
        return bad_code_type(domain, code_type)

    conditions = [match("code_types", code_type)] if code_type else []
    first_seen = {}
    for p in await fetch_all(domain, *conditions):
        for code in p.get("codes", []):
            if code not in first_seen and (not code_type or code.startswith(code_type)):
                first_seen[code] = code_entry(p, code, domain)

    codes = [first_seen[c] for c in sorted(first_seen)]
    return {"found": bool(codes), "code_type": code_type, "count": len(codes), "codes": codes}