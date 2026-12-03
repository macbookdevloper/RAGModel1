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


def build_messages(question, chunks, history=None):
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

    system = SYSTEM_PROMPT
    if history and history["summary"]:
        system += f"\nSummary of the earlier conversation:\n{history['summary']}\n"
    messages = [{"role": "system", "content": system}]
    if history:
        messages += history["messages"]
    messages.append({"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"})
    return messages
