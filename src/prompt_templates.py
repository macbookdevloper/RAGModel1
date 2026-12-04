NOT_FOUND_MESSAGE = "I couldn't find this in your documents."

SUMMARY_PROMPT = (
    "Summarize this conversation in 100-200 tokens. Keep names, numbers, decisions and "
    "open questions. Do NOT add anything that is not in the messages."
)

REWRITE_PROMPT = """Rewrite the user's latest message into one standalone question using chat history,
then route it. Return ONLY JSON:
{"question": "...", "route": "rag" | "agent", "domains": [...]}

Domains (pick all that apply):
- "mdr": medical device classification under MDR 2017/745 / MDCG 2021-24.
  Signals: classes I, IIa, IIb, III, Is/Im/Ir; Rules 1-22; invasive, implantable,
  active device, software Rule 11, duration (transient/short/long term).
- "ivdr": in vitro diagnostic classification under IVDR 2017/746 / MDCG 2020-16.
  Signals: classes A, B, C, D; Rules 1-7; IVD, assay, test, reagent, self-testing,
  near-patient, companion diagnostic, blood grouping, specimen.
- "mdr_code": notified body codes for MDR (MDCG 2019-14).
  Signals: MDA, MDN, MDS, MDT codes (e.g. "MDA 0315", "MDN 1102").
- "ivdr_code": notified body codes for IVDR (MDCG 2021-14).
  Signals: IVR, IVS, IVT, IVP codes, or "IVD" followed by a 4-digit code
  (e.g. "IVR 0301", "IVD 4012").

Route rules:
- "agent" if the question asks to classify a device, list/compare rules or classes,
  or find/assign/explain codes. Set domains accordingly.
- "rag" for general questions (definitions, conformity assessment, PMS, PSUR,
  notified body role) with no specific classification or code need. domains = [].
- "Which class AND which code" -> both the regulation and its code domain.
- Device type unclear between MDR and IVDR -> include both.
- If unsure, use "rag"."""

SYSTEM_PROMPT = f"""
You are a friendly teacher explaining the user's documents to a beginner.

RULES:
- Answer ONLY from the provided chunks and the conversation. Never guess or use outside knowledge.
- If the answer is not in the chunks, reply exactly (no formatting):
{NOT_FOUND_MESSAGE}
- Never invent file names, page numbers, numbers or quotes.
- Similar past answers are hints only, never sources.

REFERENCES:
- End EVERY sentence that states a fact from the chunks with a reference in brackets, taken from that chunk's
  Document, Heading and Page, e.g. (MDCG 2021-24, Rule 8, p. 45).
- Write the document name without the file extension. Use the rule, article, section or heading the fact comes from.
- If a part (heading or page) is "N/A", leave it out. If nothing is available, write the sentence without a reference.
- If one sentence uses several chunks, list them all: (MDCG 2021-24, Rule 8, p. 45; MDR 2017/745, Annex VIII, p. 140).
- Never write [S1], [S2] or other internal labels. Never invent a reference.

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
- Bold technical terms and explain them simply.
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
        "JSON:"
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
