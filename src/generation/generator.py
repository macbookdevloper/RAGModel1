import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm.llm_client import LLMClient
from prompts.prompt_templates import build_messages
from retrieval.retriever import Retriever

LIMIT = 5 
MIN_SCORE = 0.5
NO_ANSWER = "I could not find relevant information in the document."


class RAGPipeline:

    def __init__(self):
        self.retriever = Retriever()
        self.llm = LLMClient()

    def ask(self, question):
        chunks = self.retriever.retrieve(question, LIMIT, MIN_SCORE)

        if not chunks:
            return {"answer": NO_ANSWER, "sources": []}

        messages = build_messages(question, chunks)
        answer = asyncio.run(self.llm.chat(messages))

        return {"answer": answer, "sources": chunks}


def main():
    question = input("Question: ")
    result = RAGPipeline().ask(question)
    print(f"\n{result['answer']}")


if __name__ == "__main__":
    main()
