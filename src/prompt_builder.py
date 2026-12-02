"""
Builds the prompt (the messages we send to the LLM) from the retrieved documents.

Works with any chat API: build_messages() returns the usual
    [{"role": "system", ...}, {"role": "user", ...}]
Only stdlib is used. Run this file for a quick self-test:  python src/prompt_builder.py
"""

# ---------------------------------------------------------------- constants
DOC_SEPARATOR = "\n\n---\n\n"  # line between two documents in the context

SYSTEM_PROMPT = """You are an assistant that answers questions about medical device regulation documents.

RULES:
1. Answer ONLY from the context below. Never use outside knowledge.
   If the answer is not in the context, say clearly that you could not find it in the documents.
2. Quote rule numbers and device classes exactly as written (for example "Rule 11", "Class IIb").
3. If several rules could apply, list each of them. The strictest (highest) class decides.
4. If the question asks to "list" something, list EVERY item. Do not summarise or shorten the list.
5. End every fact with its citation, copied EXACTLY as given in the context,
   for example: [mdcg_2021-24.pdf | 33–35 - Heading: Rule 6: Surgically invasive devices]
   Never invent, change or shorten a citation.
"""


def build_context(docs):
    # Turns the retrieved docs into one text block: "<citation>\n<text>" for each doc.
    # The citation goes first so the LLM can copy it after the facts it uses.
    blocks = []
    for doc in docs:
        blocks.append(doc["citation"] + "\n" + doc["text"])
    return DOC_SEPARATOR.join(blocks)


def build_messages(question, context):
    # Makes the two chat messages: the rules (system) and the context + question (user).
    user_text = f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
    ]


def self_test():
    # Builds a prompt from two fake docs and prints it.
    docs = [
        {"citation": "[mdcg_2021-24.pdf | 33–35 - Heading: Rule 6: Surgically invasive devices]",
         "text": "Class IIa: All surgically invasive devices intended for transient use."},
        {"citation": "[mdcg_2021-24.pdf | 4 - Heading: 1 Purpose]", "text": "Classification is risk based."},
    ]
    context = build_context(docs)
    messages = build_messages("What is the class of a scalpel?", context)
    for message in messages:
        print(f"--- {message['role']} ---")
        print(message["content"])
    assert len(messages) == 2 and messages[0]["role"] == "system"
    assert context.count(DOC_SEPARATOR) == 1
    print("\nSelf-test OK")


if __name__ == "__main__":
    self_test()
