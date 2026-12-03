import asyncio

from llm_client import chat, chat_stream
from memory import build_history, rewrite_question
from mongo_store import save_rewritten_question
from prompt_templates import build_messages
from retriever import retrieve

LIMIT = 20
MIN_SCORE = None
NO_ANSWER = "I could not find this information in the provided document."


async def prepare(question, conversation_id=None, previous_messages=None, message_id=None):
    history = await build_history(conversation_id, previous_messages) if conversation_id and previous_messages else None
    search_question = await rewrite_question(question, history)
    if message_id is not None:
        await asyncio.to_thread(save_rewritten_question, message_id, search_question)
    chunks = await asyncio.to_thread(retrieve, search_question, LIMIT, MIN_SCORE)
    return search_question, chunks, history


def you_mean(question, search_question):
    if " ".join(question.split()).lower() == " ".join(search_question.split()).lower():
        return None
    return search_question


async def ask_async(question, conversation_id=None, previous_messages=None, message_id=None):
    search_question, chunks, history = await prepare(question, conversation_id, previous_messages, message_id)
    result = {"question": search_question, "you_mean": you_mean(question, search_question)}
    if not chunks:
        return {**result, "answer": NO_ANSWER, "sources": []}

    answer = await chat(build_messages(search_question, chunks, history))
    return {**result, "answer": answer, "sources": chunks}


def ask(question, conversation_id=None, previous_messages=None, message_id=None):
    return asyncio.run(ask_async(question, conversation_id, previous_messages, message_id))


async def stream_answer(search_question, chunks, history):
    if not chunks:
        yield NO_ANSWER
        return

    async for piece in chat_stream(build_messages(search_question, chunks, history)):
        yield piece


def main():
    question = input("Question: ")
    result = ask(question)
    print(f"\n{result['answer']}")


if __name__ == "__main__":
    main()
