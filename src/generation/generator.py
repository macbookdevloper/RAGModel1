import argparse
import sys
from pathlib import Path

# Lets us import our other folders when running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm.llm_client import LLMClient
from prompts.prompt_templates import build_messages
from retrieval.retriever import Retriever
from vectordb.vector_store import DEFAULT_COLLECTION

# Chunks scoring below this are treated as "not related to the question".
DEFAULT_MIN_SCORE = 0.5
NO_CONTEXT_ANSWER = "I could not find relevant information in the document."


class RAGPipeline:
    """Full RAG: question -> find chunks -> build prompt -> LLM writes the answer."""

    def __init__(self, collection=DEFAULT_COLLECTION):
        self.retriever = Retriever(collection)
        self.llm = LLMClient()

    def ask(self, question, limit=5, min_score=DEFAULT_MIN_SCORE):
        # 1. Retrieve the most relevant chunks.
        chunks = self.retriever.retrieve(question, limit, min_score)

        # 2. Nothing relevant found: don't bother the LLM.
        if not chunks:
            return {"answer": NO_CONTEXT_ANSWER, "sources": []}

        # 3. Build the prompt and let the LLM answer using only those chunks.
        messages = build_messages(question, chunks)
        answer = self.llm.chat(messages)

        return {"answer": answer, "sources": chunks}


def main():
    # Command line usage:  python generator.py "your question" -k 5
    parser = argparse.ArgumentParser(description="Ask a question about the document.")
    parser.add_argument("question")
    parser.add_argument("-k", "--limit", type=int, default=5)
    parser.add_argument("--min-score", type=float, default=DEFAULT_MIN_SCORE)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    args = parser.parse_args()

    pipeline = RAGPipeline(args.collection)
    result = pipeline.ask(args.question, args.limit, args.min_score)

    print(f"\n{result['answer']}\n")
    if result["sources"]:
        print("Sources:")
        number = 1
        for chunk in result["sources"]:
            print(f"  [{number}] page {chunk['page_number']} - {chunk['heading']!r} (score {chunk['score']:.3f})")
            number += 1


if __name__ == "__main__":
    main()
