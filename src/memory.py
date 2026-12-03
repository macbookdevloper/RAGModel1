import asyncio
import json
import re

import config
from llm_client import chat
from mongo_store import get_answer_to, get_conversation, get_messages, save_summary
from prompt_templates import build_rewrite_messages, build_summary_messages
from vector_store import search_questions


def count_tokens(text):
    return -(-len(text) // config.CHARS_PER_TOKEN)


def truncate_to_tokens(text, max_tokens):
    max_chars = max_tokens * config.CHARS_PER_TOKEN
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    if " " in cut:
        cut = cut[: cut.rindex(" ")]
    return cut.rstrip() + "…"


def to_dict(message, max_tokens=None):
    content = message["content"]
    return {"role": message["role"], "content": truncate_to_tokens(content, max_tokens) if max_tokens else content}


def fits_as_is(messages):
    return (
        len(messages) <= config.RECENT_MESSAGES
        and all(count_tokens(m["content"]) <= config.MAX_MESSAGE_TOKENS for m in messages)
    )


def messages_after(messages, message_id):
    ids = [m["_id"] for m in messages]
    return messages[ids.index(message_id) + 1 :] if message_id in ids else messages


async def summarize(previous_summary, new_messages):
    messages = build_summary_messages(
        previous_summary, [to_dict(m, config.MAX_MESSAGE_TOKENS) for m in new_messages]
    )
    summary = await chat(messages, temperature=config.SUMMARY_TEMPERATURE,
                         max_tokens=config.SUMMARY_MAX_TOKENS + 50)
    return truncate_to_tokens(summary.strip(), config.SUMMARY_MAX_TOKENS)


async def update_summary(conversation, older):
    upto = conversation.get("summarized_upto_message_id")
    known = upto in {m["_id"] for m in older}

    previous_summary = conversation.get("summary", "") if known else ""
    new_older = messages_after(older, upto) if known else older
    if not new_older:
        return previous_summary

    summary = await summarize(previous_summary, new_older)
    if not summary:
        return previous_summary
    await asyncio.to_thread(save_summary, str(conversation["_id"]), conversation["user_id"],
                            summary, new_older[-1]["_id"])
    return summary


async def load_history(conversation_id, user_id):
    messages = await asyncio.to_thread(get_messages, conversation_id, user_id)
    if fits_as_is(messages):
        return "", [to_dict(m) for m in messages]

    older = messages[: -config.RECENT_MESSAGES]
    recent = [to_dict(m, config.MAX_MESSAGE_TOKENS) for m in messages[-config.RECENT_MESSAGES :]]
    if not older:
        return "", recent

    conversation = await asyncio.to_thread(get_conversation, conversation_id, user_id)
    return await update_summary(conversation, older), recent


def load_similar_questions(question_vector, user_id):
    hits = search_questions(config.QUESTIONS_COLLECTION, question_vector, user_id,
                            config.SIMILAR_QUESTIONS_LIMIT, config.SIMILAR_QUESTION_MIN_SCORE)
    similar = []
    for hit in hits:
        answer = get_answer_to(hit.payload["message_id"], user_id)
        similar.append({
            "question": hit.payload["question"],
            "answer": answer["content"] if answer else "",
            "score": round(hit.score, 4),
        })
    return similar


async def find_similar_questions(question_vector, user_id):
    return await asyncio.to_thread(load_similar_questions, question_vector, user_id)


def rag_route(question):
    return {"question": question, "route": "rag", "domains": []}


def extract_json(text):
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    return json.loads(text[start : end + 1] if start != -1 and end > start else text)


def parse_route(text, message):
    try:
        data = extract_json(text)
    except (ValueError, TypeError):
        return rag_route(message)
    if not isinstance(data, dict):
        return rag_route(message)

    question = data.get("question")
    question = question.strip() if isinstance(question, str) and question.strip() else message
    route = data.get("route")
    domains = data.get("domains")
    if route not in config.ROUTES or not isinstance(domains, list):
        return rag_route(question)
    if route == "rag":
        return rag_route(question)

    known = [d for d in config.DOMAINS if d in domains]
    if not known or len(known) != len(set(domains)):
        return rag_route(question)
    return {"question": question, "route": "agent", "domains": known}


async def rewrite_question(summary, recent, similar, message):
    try:
        reply = await chat(build_rewrite_messages(summary, recent, similar, message),
                           temperature=config.REWRITE_TEMPERATURE)
    except Exception as error:
        print(f"Rewrite failed, using the original message: {error}", flush=True)
        return rag_route(message)
    return parse_route(reply, message)
