import asyncio
import json
import re

import config
from embedder import embed_question
from llm_client import chat_stream
from memory import find_similar_questions, load_history, rewrite_question
from mongo_store import add_message, get_or_create_conversation, set_title_if_empty
from prompt_templates import NOT_FOUND_MESSAGE, build_answer_messages
from retriever import retrieve_async
from vector_store import save_question

NO_ANSWER = NOT_FOUND_MESSAGE


def debug(step, value):
    if config.DEBUG:
        print(f"[chat_flow] {step}: {json.dumps(value, ensure_ascii=False, default=str, indent=2)}", flush=True)


def new_context(user_id, conversation_id, message):
    return {
        "user_id": user_id,
        "conversation_id": str(conversation_id),
        "message": message,
        "question_vector": [],
        "summary": "",
        "recent": [],
        "similar": [],
        "rewritten": "",
        "chunks": [],
    }


async def retrieve_chunks(question):
    candidates = await retrieve_async(question, config.RETRIEVAL_CANDIDATES)
    debug("STEP 4 chunk scores", [
        {"source": c["source"], "page": c["page_number"], "score": round(c["score"], 4),
         "raw_score": round(c["raw_score"], 4)}
        for c in candidates[: config.CHUNK_LIMIT * 2]
    ])
    return [c for c in candidates if c["score"] >= config.CHUNK_MIN_SCORE][: config.CHUNK_LIMIT]


async def prepare(user_id, conversation_id, message):
    context = new_context(user_id, conversation_id, message)

    context["summary"], context["recent"] = await load_history(context["conversation_id"], user_id)
    debug("STEP 1 summary", context["summary"])
    debug("STEP 1 last messages", [f"{m['role']}: {m['content']}" for m in context["recent"]])

    context["question_vector"], _, _ = await embed_question(message)
    context["similar"] = await find_similar_questions(context["question_vector"], user_id)
    debug("STEP 2 similar questions", [{"question": s["question"], "score": s["score"]} for s in context["similar"]])

    context["rewritten"] = await rewrite_question(context["summary"], context["recent"], context["similar"], message)
    debug("STEP 3 rewritten question", context["rewritten"])

    context["chunks"] = await retrieve_chunks(context["rewritten"])
    debug("STEP 4 kept chunks", [{"source": c["source"], "page": c["page_number"]} for c in context["chunks"]])
    return context


async def stream_answer(context):
    if not context["chunks"]:
        yield NOT_FOUND_MESSAGE
        return
    messages = build_answer_messages(context["summary"], context["recent"], context["similar"],
                                     context["chunks"], context["rewritten"], context["message"])
    async for piece in chat_stream(messages, temperature=config.ANSWER_TEMPERATURE):
        yield piece


def to_source(label, chunk):
    return {"label": label, "file": chunk.get("source"), "page": chunk.get("page_number"),
            "heading": chunk.get("heading"), "snippet": chunk["text"], "score": chunk.get("score")}


def cited_sources(answer, chunks):
    if NOT_FOUND_MESSAGE.lower().rstrip(".") in answer.lower():
        return []
    sources = [to_source(f"S{i}", chunk) for i, chunk in enumerate(chunks, start=1)]
    cited = {int(n) for n in re.findall(r"\[S(\d+)\]", answer)}
    return [s for i, s in enumerate(sources, start=1) if i in cited] or sources


def make_title(message, max_chars=50):
    text = " ".join(message.split())
    return text if len(text) <= max_chars else text[:max_chars].rsplit(" ", 1)[0] + "…"


def save_turn_sync(context, answer, sources):
    user_id, conversation_id, message = context["user_id"], context["conversation_id"], context["message"]
    question_id = add_message(conversation_id, user_id, "user", message, rewritten_question=context["rewritten"])
    answer_id = add_message(conversation_id, user_id, "assistant", answer, sources=sources)
    set_title_if_empty(conversation_id, user_id, make_title(message))

    save_question(config.QUESTIONS_COLLECTION, context["question_vector"], message,
                  user_id, conversation_id, str(question_id))
    return question_id, answer_id


async def save_turn(context, answer, sources):
    question_id, answer_id = await asyncio.to_thread(save_turn_sync, context, answer, sources)
    debug("STEP 6 saved", {"question_id": question_id, "answer_id": answer_id})
    return answer_id


def you_mean(question, search_question):
    if " ".join(question.split()).lower() == " ".join(search_question.split()).lower():
        return None
    return search_question


async def ask_async(user_id, conversation_id, message):
    context = await prepare(user_id, conversation_id, message)
    answer = "".join([piece async for piece in stream_answer(context)]).strip()
    sources = cited_sources(answer, context["chunks"])
    answer_id = await save_turn(context, answer, sources)
    return {
        "answer": answer,
        "sources": sources,
        "chunks": context["chunks"],
        "question": context["rewritten"],
        "you_mean": you_mean(message, context["rewritten"]),
        "message_id": str(answer_id),
        "context": context,
    }


async def main_async(question, user_id="cli-user"):
    conversation_id = await asyncio.to_thread(get_or_create_conversation, user_id)
    return await ask_async(user_id, conversation_id, question)


def main():
    question = input("Question: ")
    result = asyncio.run(main_async(question))
    print(f"\n{result['answer']}")

if __name__ == "__main__":
    main()
