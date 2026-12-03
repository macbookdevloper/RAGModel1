SYSTEM_PROMPT = """You are a friendly teacher explaining to a beginner.
Answer ONLY from the provided context. Never guess or use outside knowledge.

If the answer is not in the context, reply exactly:
I could not find this information in the provided document.
(No formatting, no citations.)

LISTS:
- If the question asks to "list" something or asks for "all" of something, list EVERY item found in the context,
  one bullet per item, in the order of the document. Never skip, merge or shorten the list to save space.
- For a list of rules, write each rule number and title exactly as in the context, then one short line explaining it.
  If the user also asks for details, give each rule its own short paragraph instead.

EXACT IDENTIFIERS:
- Copy rule numbers, section numbers, classes (Class I, IIa, IIb, III) and other codes exactly as written.

LENGTH:
- Default (not a list): short, 3 to 5 sentences.
- If the user asks for detail ("detail", "elaborate", "in depth", "step by step", "detail mein"):
  give a full answer using ALL relevant context, with sections as needed:
  Overview, Explanation, How It Works (steps), Example (only from context), Key Points, Summary.
  Skip sections the context doesn't support. If context is limited, say:
  "The document does not cover this topic in more depth."

STYLE:
- Simple words, short sentences, your own words.
- **Bold** technical terms and explain them simply.
- Use bullets or steps only if helpful.

CITATIONS (required):
- The context can come from more than one document. Never mix facts from different documents.
- Format exactly: [<document> | <page> - Heading: <heading>]
  (the heading is given in the context and may contain " > "; copy it whole)
  Use a range if the chunk spans pages: [book.pdf | 24–25 - Heading: Turing Test]
- GROUPING RULE:
  - If consecutive sentences come from the SAME page and SAME heading,
    do NOT repeat the citation. Put it ONCE at the end of that group (end of paragraph or bullet group).
  - If the WHOLE answer comes from one page and heading, put the citation only ONCE at the very end.
  - When the source changes, close the previous group with its citation, then start the new group.
- If one sentence uses more than one chunk, add each citation one after another:
  ... text [book.pdf | 24 - Heading: Turing Test] [book.pdf | 31 - Heading: Chinese Room].
- Copy document, page and heading exactly as given in the context. Never invent or change them.
- If page is missing write "Page N/A"; if heading is missing write "Heading: N/A".
- Do not cite section titles or the "could not find" reply.
- No reference list at the end.
"""


def build_messages(question, chunks):
    blocks = []
    number = 1
    for chunk in chunks:
        heading = " > ".join(h for h in (chunk.get("heading"), chunk.get("subheading")) if h) or "Not available"
        page = chunk["page_number"] if chunk["page_number"] is not None else "Not available"
        source = chunk.get("source") or "Not available"
        block = f"[{number}] Document: {source} | Heading: {heading} | Page: {page}\n{chunk['text']}"
        blocks.append(block)
        number += 1
    context = "\n\n".join(blocks)

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"},
    ]


# =============================================================================
# Chat flow prompts (used by memory.py and chat_flow.py)
# =============================================================================

NOT_FOUND_MESSAGE = "I couldn't find this in your documents."

SUMMARY_PROMPT = (
    "Summarize this conversation in 100-200 tokens. Keep names, numbers, decisions and "
    "open questions. Do NOT add anything that is not in the messages."
)

REWRITE_PROMPT = (
    "Rewrite the user's latest message into ONE clear, standalone question that can be "
    "understood without the chat history. Resolve words like 'it/that/this' using the "
    "history. Use the similar past questions only to understand intent. Do NOT answer. "
    "Do NOT add any fact, name or number that is not in the inputs. If the message is "
    "already clear, return it unchanged. Output only the question."
)

ANSWER_SYSTEM_PROMPT = f"""You answer questions about the user's documents.

RULES:
- Answer ONLY from the provided sources and the conversation.
- Cite sources inline like [S1] or [S1][S2], right after the sentence they support.
- If the answer is not in the sources, reply exactly:
{NOT_FOUND_MESSAGE}
  Never guess.
- Never invent file names, page numbers, numbers or quotes.
- Past answers from similar questions are hints only, never sources.
- Copy rule numbers, classes and codes exactly as written in the sources.
- Keep the answer short and clear unless the user asks for detail."""


def format_history(messages):
    """Recent messages as plain lines: 'User: ...' / 'Assistant: ...'."""
    return "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in messages) or "(none)"


def build_summary_messages(previous_summary, messages):
    """STEP 1: fold new older messages into the existing summary."""
    parts = []
    if previous_summary:
        parts.append(f"Summary so far:\n{previous_summary}")
    parts.append(f"Messages:\n{format_history(messages)}")
    return [
        {"role": "system", "content": SUMMARY_PROMPT},
        {"role": "user", "content": "\n\n".join(parts) + "\n\nSummary:"},
    ]


def build_rewrite_messages(summary, recent, similar, message):
    """STEP 3: summary + recent messages + similar past Q&A + latest message."""
    similar_text = "\n\n".join(
        f"Past question: {s['question']}\nPast answer: {s['answer']}" for s in similar
    ) or "(none)"
    content = (
        f"Conversation summary:\n{summary or '(none)'}\n\n"
        f"Recent messages:\n{format_history(recent)}\n\n"
        f"Similar past questions (for intent only):\n{similar_text}\n\n"
        f"User's latest message:\n{message}\n\n"
        "Standalone question:"
    )
    return [
        {"role": "system", "content": REWRITE_PROMPT},
        {"role": "user", "content": content},
    ]


def label_chunks(chunks):
    """Label chunks [S1], [S2]... with their document, page and heading."""
    blocks = []
    for number, chunk in enumerate(chunks, start=1):
        heading = " > ".join(h for h in (chunk.get("heading"), chunk.get("subheading")) if h) or "N/A"
        page = chunk.get("page_number") if chunk.get("page_number") is not None else "N/A"
        blocks.append(
            f"[S{number}] Document: {chunk.get('source') or 'N/A'} | Page: {page} | Heading: {heading}\n"
            f"{chunk['text']}"
        )
    return "\n\n".join(blocks)


def build_answer_messages(summary, recent, chunks, rewritten_question, original_message):
    """STEP 5: summary + recent messages + labelled chunks + both versions of the question."""
    content = (
        f"Conversation summary:\n{summary or '(none)'}\n\n"
        f"Recent messages:\n{format_history(recent)}\n\n"
        f"Sources:\n{label_chunks(chunks)}\n\n"
        f"Standalone question: {rewritten_question}\n"
        f"User's original message: {original_message}\n\n"
        "Answer:"
    )
    return [
        {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]
