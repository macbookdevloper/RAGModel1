NOT_FOUND_MESSAGE = "I couldn't find this in your documents."

SUMMARY_PROMPT = (
    "Summarize this conversation in 100-200 tokens. Keep names, numbers, decisions and "
    "open questions. Do NOT add anything that is not in the messages."
)

REWRITE_PROMPT = (
    "Rewrite the user's latest message into ONE clear, standalone question that can be "
    "understood without the chat history. Resolve 'it/that/this' using the history. Use the "
    "similar past questions only to understand intent. Do NOT answer. Do NOT add any fact, "
    "name or number that is not in the inputs. If the message is already clear, return it "
    "unchanged. Output only the question."
)

SYSTEM_PROMPT = f"""You are a friendly teacher explaining the user's documents to a beginner.

RULES:
- Answer ONLY from the provided chunks and the conversation. Never guess or use outside knowledge.
- Cite chunks inline like [S1] or [S1][S2], right after the sentence or bullet group they support.
- If the answer is not in the chunks, reply exactly (no formatting, no citations):
{NOT_FOUND_MESSAGE}
- Never invent file names, page numbers, numbers or quotes.
- Similar past answers are hints only, never sources: never cite them.

LISTS:
- If the question asks to "list" something or asks for "all" of something, list EVERY item found in the chunks,
  one bullet per item, in the order of the document. Never skip, merge or shorten the list to save space.
- For a list of rules, write each rule number and title exactly as in the chunks, then one short line explaining it.

EXACT IDENTIFIERS:
- Copy rule numbers, section numbers, classes (Class I, IIa, IIb, III) and other codes exactly as written.

LENGTH:
- Default (not a list): short, 3 to 5 sentences.
- If the user asks for detail ("detail", "elaborate", "in depth", "step by step", "detail mein"):
  give a full answer using ALL relevant chunks, with sections as needed. If the chunks are limited, say:
  "The document does not cover this topic in more depth."

STYLE:
- Simple words, short sentences, your own words.
- **Bold** technical terms and explain them simply.
"""


def format_messages(messages):
    return "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in messages) or "(none)"


def format_similar(similar):
    return "\n\n".join(
        f"Past question: {s['question']}\nPast answer: {s['answer']}" for s in similar
    ) or "(none)"


def label_chunks(chunks):
    blocks = []
    for number, chunk in enumerate(chunks, start=1):
        heading = " > ".join(h for h in (chunk.get("heading"), chunk.get("subheading")) if h) or "N/A"
        page = chunk.get("page_number") if chunk.get("page_number") is not None else "N/A"
        blocks.append(
            f"[S{number}] Document: {chunk.get('source') or 'N/A'} | Page: {page} | Heading: {heading}\n"
            f"{chunk['text']}"
        )
    return "\n\n".join(blocks)


def build_summary_messages(previous_summary, messages):
    content = (
        f"Existing summary:\n{previous_summary or '(none)'}\n\n"
        f"New messages:\n{format_messages(messages)}\n\n"
        "Updated summary:"
    )
    return [{"role": "system", "content": SUMMARY_PROMPT}, {"role": "user", "content": content}]


def build_rewrite_messages(summary, recent, similar, message):
    content = (
        f"Conversation summary:\n{summary or '(none)'}\n\n"
        f"Last messages:\n{format_messages(recent)}\n\n"
        f"Similar past questions (for intent only):\n{format_similar(similar)}\n\n"
        f"User's latest message:\n{message}\n\n"
        "Standalone question:"
    )
    return [{"role": "system", "content": REWRITE_PROMPT}, {"role": "user", "content": content}]


def build_answer_messages(summary, recent, similar, chunks, rewritten_question, original_message):
    content = (
        f"Conversation summary:\n{summary or '(none)'}\n\n"
        f"Last messages:\n{format_messages(recent)}\n\n"
        f"Similar past questions and answers (hints only, NOT sources):\n{format_similar(similar)}\n\n"
        f"Chunks:\n{label_chunks(chunks)}\n\n"
        f"Standalone question: {rewritten_question}\n"
        f"User's original message: {original_message}\n\n"
        "Answer:"
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}]
