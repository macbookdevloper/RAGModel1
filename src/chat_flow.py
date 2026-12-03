import asyncio
import json
import logging
import re
import time
import uuid

import config
from embedder import embed_query
from llm_client import chat
from memory import load_history
from prompt_templates import NOT_FOUND_MESSAGE, build_answer_messages, build_rewrite_messages
from retriever import retrieve_chunks
from vector_store import (
    ensure_chat_collection,
    load_answer_to,
    save_chat_message,
    search_user_questions,
)

log = logging.getLogger("chat_flow")


def debug(step, value):
    if config.DEBUG:
        log.info("%s: %s", step, json.dumps(value, ensure_ascii=False, default=str, indent=2))


# --- STEP 2 -------------------------------------------------------------------

def find_similar_questions(user_id, question_vector):
    """This user's most similar past questions (above the threshold) with the bot's answers."""
    hits = search_user_questions(config.CHAT_COLLECTION, user_id, question_vector,
                                 config.SIMILAR_QUESTIONS_LIMIT, config.SIMILAR_QUESTION_MIN_SCORE)
    similar = []
    for hit in hits:
        answer = load_answer_to(config.CHAT_COLLECTION, user_id, hit.payload["message_id"])
        similar.append({
            "question": hit.payload["content"],
            "answer": answer["content"] if answer else "",
            "score": hit.score,
        })
    return similar


# --- STEP 3 -------------------------------------------------------------------

def clean_rewrite(text):
    """Strip labels/quotes the LLM may wrap around the question."""
    text = text.strip().splitlines()[0] if text.strip() else ""
    text = re.sub(r"^(standalone question|question)\s*:\s*", "", text, flags=re.IGNORECASE)
    return text.strip().strip('"“”\'').strip()


async def rewrite_question(summary, recent, similar, message):
    """One standalone question. Falls back to the original message on empty output or error."""
    if not summary and not recent and not similar:
        return message  # nothing to resolve against: the message is already standalone

    try:
        messages = build_rewrite_messages(summary, recent, similar, message)
        rewritten = clean_rewrite(await chat(messages, temperature=config.REWRITE_TEMPERATURE))
    except Exception as error:
        log.warning("Rewrite failed, using the original message: %s", error)
        return message
    return rewritten or message


# --- STEP 5 -------------------------------------------------------------------

def to_source(label, chunk):
    """Source record saved with the answer and returned to the client."""
    return {
        "label": label,
        "file": chunk.get("source"),
        "page": chunk.get("page_number"),
        "heading": chunk.get("heading"),
        "snippet": chunk["text"],
        "score": chunk.get("score"),
    }


def cited_sources(answer, chunks):
    """Sources actually cited as [S#] in the answer (all chunks if none are cited)."""
    sources = [to_source(f"S{i}", chunk) for i, chunk in enumerate(chunks, start=1)]
    cited = {int(n) for n in re.findall(r"\[S(\d+)\]", answer)}
    return [s for i, s in enumerate(sources, start=1) if i in cited] or sources


async def generate_answer(summary, recent, chunks, rewritten_question, original_message):
    """Grounded answer from the chunks. Returns (answer, sources)."""
    if not chunks:
        return NOT_FOUND_MESSAGE, []

    messages = build_answer_messages(summary, recent, chunks, rewritten_question, original_message)
    answer = (await chat(messages, temperature=config.ANSWER_TEMPERATURE)).strip()

    # The model said it couldn't find it: return the exact message, without sources.
    if not answer or NOT_FOUND_MESSAGE.lower().rstrip(".") in answer.lower():
        return NOT_FOUND_MESSAGE, []
    return answer, cited_sources(answer, chunks)


# --- STEP 6 -------------------------------------------------------------------

def save_turn(user_id, conversation_id, message, question_vector, answer, sources):
    """Save the user message (with its question vector) and the assistant answer."""
    ensure_chat_collection(len(question_vector), config.CHAT_COLLECTION)

    question_id = str(uuid.uuid4())
    answer_id = str(uuid.uuid4())
    now = time.time()

    save_chat_message(config.CHAT_COLLECTION, user_id, conversation_id, question_id,
                      role="user", content=message, created_at=now, vector=question_vector)
    save_chat_message(config.CHAT_COLLECTION, user_id, conversation_id, answer_id,
                      role="assistant", content=answer, created_at=now + 0.001,
                      answer_to=question_id, sources=sources)
    return question_id, answer_id


# --- Pipeline -----------------------------------------------------------------

async def handle_message(user_id, conversation_id, message):
    summary, recent = await load_history(user_id, conversation_id)
    debug("STEP 1 summary", summary)
    debug("STEP 1 recent messages", [f"{m['role']}: {m['content']}" for m in recent])

    # STEP 2: similar past questions of this user (vector reused in STEP 6)
    question_vector = await embed_query(message)
    similar = await asyncio.to_thread(find_similar_questions, user_id, question_vector)
    debug("STEP 2 similar questions", [{"question": s["question"], "score": s["score"]} for s in similar])

    # STEP 3: standalone question
    rewritten = await rewrite_question(summary, recent, similar, message)
    debug("STEP 3 rewritten question", rewritten)

    # STEP 4: document chunks for the rewritten question
    chunks = await retrieve_chunks(rewritten, config.CHUNK_LIMIT, config.CHUNK_MIN_SCORE)
    debug("STEP 4 chunk scores", [
        {"source": c["source"], "page": c["page_number"], "score": round(c["score"], 4)} for c in chunks
    ])

    # STEP 5: grounded answer
    answer, sources = await generate_answer(summary, recent, chunks, rewritten, message)
    debug("STEP 5 answer", {"answer": answer, "sources": [s["label"] for s in sources]})

    # STEP 6: save
    question_id, answer_id = await asyncio.to_thread(
        save_turn, user_id, conversation_id, message, question_vector, answer, sources)
    debug("STEP 6 saved", {"question_id": question_id, "answer_id": answer_id})

    return {
        "answer": answer,
        "sources": sources,
        "rewritten_question": rewritten,
        "message_id": answer_id,
    }
