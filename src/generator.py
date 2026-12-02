import asyncio

from llm_client import chat, chat_stream
from prompt_templates import build_messages
from retriever import retrieve

LIMIT = 20
MIN_SCORE = None  # hybrid (RRF) scores are ~0.01–0.03, so a cosine-style 0.5 cutoff would drop everything
NO_ANSWER = "I could not find relevant information in the document."


def ask(question):
    chunks = retrieve(question, LIMIT, MIN_SCORE)

    if not chunks:
        return {"answer": NO_ANSWER, "sources": []}

    messages = build_messages(question, chunks)
    answer = asyncio.run(chat(messages))

    return {"answer": answer, "sources": chunks}

async def ask_stream(question):
    chunks = await asyncio.to_thread(retrieve, question, LIMIT, MIN_SCORE)

    if not chunks:
        yield NO_ANSWER
        return

    messages = build_messages(question, chunks)
    async for piece in chat_stream(messages):
        yield piece

def main():
    question = input("Question: ")
    result = ask(question)
    print(f"\n{result['answer']}")

if __name__ == "__main__":
    main()
