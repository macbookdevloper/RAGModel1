# The instructions we give the LLM before the question.
SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions using ONLY the provided context. "
    "If the context does not contain the answer, say you could not find it in the document. "
    "Cite the sources you used as [1], [2], ... matching the numbered context blocks."
)


def build_messages(question, chunks):
    """Put the retrieved chunks and the question into the chat format the LLM expects."""
    # Number each chunk so the LLM can cite it like [1], [2].
    blocks = []
    number = 1
    for chunk in chunks:
        heading = chunk["heading"] or "n/a"
        block = f"[{number}] (page {chunk['page_number']}, section: {heading})\n{chunk['text']}"
        blocks.append(block)
        number += 1
    context = "\n\n".join(blocks)

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"},
    ]
